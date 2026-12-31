#if defined(__APPLE__)
#  ifndef _DARWIN_C_SOURCE
#    define _DARWIN_C_SOURCE
#  endif
#elif !defined(_WIN32)
#  ifndef _POSIX_C_SOURCE
#    define _POSIX_C_SOURCE 200809L
#  endif
#endif

#include "tui.h"
#include "safety_watchdog.h"

#include <ctype.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if defined(_WIN32)
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <fcntl.h>
#  include <io.h>
#  include <process.h>
#  include <windows.h>
#  ifndef ENABLE_VIRTUAL_TERMINAL_PROCESSING
#    define ENABLE_VIRTUAL_TERMINAL_PROCESSING 0x0004
#  endif
#  ifndef DISABLE_NEWLINE_AUTO_RETURN
#    define DISABLE_NEWLINE_AUTO_RETURN 0x0008
#  endif
#else
#  include <errno.h>
#  include <fcntl.h>
#  include <poll.h>
#  include <pthread.h>
#  include <sys/ioctl.h>
#  include <termios.h>
#  include <unistd.h>
#endif

/* ============================================================================
 * UTF-8 Box-Drawing & Palette Constants (Explicit UTF-8 bytes for MSVC/GCC/Clang)
 * ============================================================================ */

static const char K_BOX_TL[] = "\xe2\x94\x8c"; /* ┌ */
static const char K_BOX_TR[] = "\xe2\x94\x90"; /* ┐ */
static const char K_BOX_BL[] = "\xe2\x94\x94"; /* └ */
static const char K_BOX_BR[] = "\xe2\x94\x98"; /* ┘ */
static const char K_BOX_H[]  = "\xe2\x94\x80"; /* ─ */
static const char K_BOX_V[]  = "\xe2\x94\x82"; /* │ */
static const char K_BOX_LT[] = "\xe2\x94\x9c"; /* ├ */
static const char K_BOX_RT[] = "\xe2\x94\xa4"; /* ┤ */
static const char K_BOX_TT[] = "\xe2\x94\xac"; /* ┬ */
static const char K_BOX_BT[] = "\xe2\x94\xb4"; /* ┴ */
static const char K_BOX_CR[] = "\xe2\x94\xbc"; /* ┼ */
static const char K_BLOCK[]  = "\xe2\x96\x88"; /* █ */
static const char K_SHADE[]  = "\xe2\x96\x91"; /* ░ */
static const char K_DOT[]    = "\xe2\x97\x8f"; /* ● */
static const char K_RESET[]  = "\x1b[0m";

typedef struct {
    const char *border;
    const char *primary;
    const char *muted;
    const char *amber;
    const char *emerald;
    const char *cyan;
    const char *red;
} tui_palette_t;

static tui_palette_t palette_for(kng_tui_color_mode_t mode) {
    if (mode == KNG_TUI_COLOR_ANSI256) {
        tui_palette_t p = {
            "\x1b[38;5;238m", /* steel-slate */
            "\x1b[38;5;255m", /* off-white */
            "\x1b[38;5;247m", /* cool silver */
            "\x1b[38;5;214m", /* BTCroo amber-gold */
            "\x1b[38;5;78m",  /* emerald green */
            "\x1b[38;5;39m",  /* bright cyan */
            "\x1b[38;5;203m"  /* soft red */
        };
        return p;
    }
    tui_palette_t p = {
        "\x1b[38;2;44;57;78m",    /* #2C394E */
        "\x1b[38;2;244;246;250m", /* #F4F6FA */
        "\x1b[38;2;147;161;181m", /* #93A1B5 */
        "\x1b[38;2;245;158;11m",  /* #F59E0B */
        "\x1b[38;2;52;211;153m",  /* #34D399 */
        "\x1b[38;2;56;189;248m",  /* #38BDF8 */
        "\x1b[38;2;248;113;113m"  /* #F87171 */
    };
    return p;
}

/* ============================================================================
 * Bounded String Builder & UTF-8 / ANSI Utilities
 * ============================================================================ */

typedef struct {
    char  *buf;
    size_t cap;
    size_t len;
} sb_t;

static void sb_init(sb_t *sb, char *buf, size_t cap) {
    sb->buf = buf;
    sb->cap = cap;
    sb->len = 0u;
    if (cap > 0u) buf[0] = '\0';
}

static void sb_append_n(sb_t *sb, const char *s, size_t n) {
    if (!sb || !sb->buf || sb->cap == 0u || !s || n == 0u) return;
    size_t avail = (sb->cap > sb->len + 1u) ? (sb->cap - sb->len - 1u) : 0u;
    if (n > avail) n = avail;
    if (n > 0u) {
        memcpy(sb->buf + sb->len, s, n);
        sb->len += n;
        sb->buf[sb->len] = '\0';
    }
}

static void sb_append(sb_t *sb, const char *s) {
    if (s) sb_append_n(sb, s, strlen(s));
}

static void sb_append_char(sb_t *sb, char c) {
    if (sb && sb->buf && sb->len + 1u < sb->cap) {
        sb->buf[sb->len++] = c;
        sb->buf[sb->len] = '\0';
    }
}

static void sb_repeat_char(sb_t *sb, char c, size_t count) {
    for (size_t i = 0u; i < count; ++i) sb_append_char(sb, c);
}

static void sb_repeat_str(sb_t *sb, const char *s, size_t count) {
    size_t slen = strlen(s);
    for (size_t i = 0u; i < count; ++i) sb_append_n(sb, s, slen);
}

static void sb_append_colored(sb_t *sb, const char *color, const char *text) {
    if (color && color[0]) sb_append(sb, color);
    if (text) sb_append(sb, text);
    if (color && color[0]) sb_append(sb, K_RESET);
}

static size_t utf8_next_cp(const char *s, size_t i) {
    unsigned char c = (unsigned char)s[i];
    if (c == 0u) return i;
    size_t adv = 1u;
    if ((c & 0x80u) == 0u) adv = 1u;
    else if ((c & 0xE0u) == 0xC0u) adv = 2u;
    else if ((c & 0xF0u) == 0xE0u) adv = 3u;
    else if ((c & 0xF8u) == 0xF0u) adv = 4u;
    for (size_t k = 1u; k < adv; ++k) {
        if (s[i + k] == '\0') return i + k;
    }
    return i + adv;
}

void kng_tui_strip_ansi(const char *in, char *out, size_t out_cap) {
    if (!out || out_cap == 0u) return;
    out[0] = '\0';
    if (!in) return;

    size_t w = 0u;
    size_t i = 0u;
    while (in[i] != '\0' && w + 1u < out_cap) {
        if (in[i] == '\x1b') {
            unsigned char nxt = (unsigned char)in[i + 1u];
            if (nxt == '\0') {
                ++i;
                continue;
            }
            if (nxt == '[') {
                i += 2u;
                while (in[i] != '\0') {
                    unsigned char c = (unsigned char)in[i++];
                    if (c >= 0x40u && c <= 0x7Eu) break;
                }
                continue;
            }
            if (nxt == ']') {
                i += 2u;
                while (in[i] != '\0') {
                    if (in[i] == '\x07') {
                        ++i;
                        break;
                    }
                    if (in[i] == '\x1b' && in[i + 1u] == '\\') {
                        i += 2u;
                        break;
                    }
                    ++i;
                }
                continue;
            }
            if (nxt == 'P' || nxt == 'X' || nxt == '^' || nxt == '_') {
                i += 2u;
                while (in[i] != '\0') {
                    if (in[i] == '\x1b' && in[i + 1u] == '\\') {
                        i += 2u;
                        break;
                    }
                    ++i;
                }
                continue;
            }
            if (nxt >= 0x20u && nxt <= 0x2Fu) {
                i += 2u;
                while (in[i] != '\0') {
                    unsigned char c = (unsigned char)in[i++];
                    if (c >= 0x30u && c <= 0x7Eu) break;
                }
                continue;
            }
            if (nxt >= 0x30u && nxt <= 0x7Eu) {
                i += 2u;
                continue;
            }
            ++i;
            continue;
        }
        out[w++] = in[i++];
    }
    out[w] = '\0';
}

static void sanitize_single_line(const char *in, char *out, size_t out_cap) {
    if (!out || out_cap == 0u) return;
    out[0] = '\0';
    if (!in) return;

    char stripped[1024];
    kng_tui_strip_ansi(in, stripped, sizeof(stripped));

    size_t w = 0u;
    for (size_t i = 0u; stripped[i] != '\0' && w + 1u < out_cap; ++i) {
        unsigned char c = (unsigned char)stripped[i];
        if (c == '\r' || c == '\n') continue;
        if (c == '\t') {
            out[w++] = ' ';
            continue;
        }
        if (c < 0x20u || c == 0x7Fu) continue;
        out[w++] = (char)c;
    }
    out[w] = '\0';
}

static void trim_ws_inplace(char *s) {
    if (!s) return;
    size_t len = strlen(s);
    size_t a = 0u;
    while (a < len && isspace((unsigned char)s[a])) ++a;
    size_t b = len;
    while (b > a && isspace((unsigned char)s[b - 1u])) --b;
    if (a > 0u && b > a) memmove(s, s + a, b - a);
    s[b - a] = '\0';
}

size_t kng_tui_utf8_width(const char *s) {
    if (!s) return 0u;
    char plain[1024];
    kng_tui_strip_ansi(s, plain, sizeof(plain));
    size_t w = 0u;
    size_t i = 0u;
    while (plain[i] != '\0') {
        i = utf8_next_cp(plain, i);
        ++w;
    }
    return w;
}

static void truncate_plain(const char *s, size_t max_w, bool ellipsis, char *out, size_t out_cap) {
    if (!out || out_cap == 0u) return;
    out[0] = '\0';
    if (!s || max_w == 0u) return;

    size_t total_w = kng_tui_utf8_width(s);
    if (total_w <= max_w) {
        snprintf(out, out_cap, "%s", s);
        return;
    }
    bool use_dots = ellipsis && (max_w >= 4u);
    size_t keep = use_dots ? (max_w - 3u) : max_w;
    size_t i = 0u;
    size_t cnt = 0u;
    while (s[i] != '\0' && cnt < keep) {
        i = utf8_next_cp(s, i);
        ++cnt;
    }
    size_t copy_n = i;
    if (copy_n + (use_dots ? 3u : 0u) + 1u > out_cap) {
        copy_n = (out_cap > (use_dots ? 4u : 1u)) ? (out_cap - (use_dots ? 4u : 1u)) : 0u;
    }
    memcpy(out, s, copy_n);
    if (use_dots) {
        memcpy(out + copy_n, "...", 3u);
        out[copy_n + 3u] = '\0';
    } else {
        out[copy_n] = '\0';
    }
}

static void pad_right_plain(const char *s, size_t w, bool ellipsis, char *out, size_t out_cap) {
    char trunc[512];
    truncate_plain(s ? s : "", w, ellipsis, trunc, sizeof(trunc));
    size_t tw = kng_tui_utf8_width(trunc);
    sb_t sb;
    sb_init(&sb, out, out_cap);
    sb_append(&sb, trunc);
    if (tw < w) sb_repeat_char(&sb, ' ', w - tw);
}

static void pad_left_plain(const char *s, size_t w, char *out, size_t out_cap) {
    char trunc[512];
    truncate_plain(s ? s : "", w, false, trunc, sizeof(trunc));
    size_t tw = kng_tui_utf8_width(trunc);
    sb_t sb;
    sb_init(&sb, out, out_cap);
    if (tw < w) sb_repeat_char(&sb, ' ', w - tw);
    sb_append(&sb, trunc);
}

static void pad_center_plain(const char *s, size_t w, char *out, size_t out_cap) {
    char trunc[512];
    truncate_plain(s ? s : "", w, false, trunc, sizeof(trunc));
    size_t tw = kng_tui_utf8_width(trunc);
    size_t left = (w > tw) ? ((w - tw) / 2u) : 0u;
    size_t right = (w > tw + left) ? (w - tw - left) : 0u;
    sb_t sb;
    sb_init(&sb, out, out_cap);
    sb_repeat_char(&sb, ' ', left);
    sb_append(&sb, trunc);
    sb_repeat_char(&sb, ' ', right);
}

typedef struct {
    const char *color;
    const char *text;
} tui_span_t;

static size_t spans_width(const tui_span_t *spans, size_t n) {
    size_t tot = 0u;
    for (size_t i = 0u; i < n; ++i) {
        if (spans[i].text) tot += kng_tui_utf8_width(spans[i].text);
    }
    return tot;
}

static void sb_append_spans_clamped(
    sb_t *sb,
    const tui_span_t *spans,
    size_t n,
    size_t max_w,
    bool pad_to_max
) {
    size_t used = 0u;
    for (size_t i = 0u; i < n && used < max_w; ++i) {
        if (!spans[i].text || !spans[i].text[0]) continue;
        size_t rem = max_w - used;
        char chunk[512];
        truncate_plain(spans[i].text, rem, false, chunk, sizeof(chunk));
        size_t cw = kng_tui_utf8_width(chunk);
        if (cw == 0u) continue;
        sb_append_colored(sb, spans[i].color, chunk);
        used += cw;
    }
    if (pad_to_max && used < max_w) {
        sb_repeat_char(sb, ' ', max_w - used);
    }
    sb_append(sb, K_RESET);
}

static bool starts_with_ci(const char *s, const char *prefix) {
    while (*prefix) {
        if (*s == '\0') return false;
        if (tolower((unsigned char)*s) != tolower((unsigned char)*prefix)) return false;
        ++s;
        ++prefix;
    }
    return true;
}

static bool ends_with_ci(const char *s, size_t slen, const char *suffix) {
    size_t suflen = strlen(suffix);
    if (slen <= suflen) return false;
    const char *tail = s + (slen - suflen);
    for (size_t i = 0u; i < suflen; ++i) {
        if (tolower((unsigned char)tail[i]) != tolower((unsigned char)suffix[i])) return false;
    }
    return true;
}

static bool contains_ci(const char *hay, const char *needle) {
    if (!hay || !needle || !needle[0]) return false;
    size_t nlen = strlen(needle);
    for (const char *p = hay; *p; ++p) {
        size_t i = 0u;
        while (i < nlen && p[i] &&
               tolower((unsigned char)p[i]) == tolower((unsigned char)needle[i])) {
            ++i;
        }
        if (i == nlen) return true;
    }
    return false;
}

/* ============================================================================
 * Pure Public Formatting Helpers
 * ============================================================================ */

void kng_tui_shorten_gpu_name(const char *raw, char *out, size_t out_cap) {
    if (!out || out_cap == 0u) return;
    char tmp[160];
    sanitize_single_line(raw ? raw : "", tmp, sizeof(tmp));
    trim_ws_inplace(tmp);
    if (!tmp[0]) {
        snprintf(out, out_cap, "GPU");
        return;
    }

    static const char *const k_prefixes[] = {
        "NVIDIA ", "GeForce ", "AMD ", "Radeon(TM) ", "Radeon ", "Intel(R) ", "Intel "
    };
    /* Keep "Radeon " if stripping it leaves just a number or very short string;
     * for "AMD Radeon RX 9070 XT" stripping "AMD " and "Radeon " yields "RX 9070 XT"! */
    for (size_t k = 0u; k < sizeof(k_prefixes) / sizeof(k_prefixes[0]); ++k) {
        size_t plen = strlen(k_prefixes[k]);
        if (starts_with_ci(tmp, k_prefixes[k]) && strlen(tmp) > plen + 3u) {
            memmove(tmp, tmp + plen, strlen(tmp + plen) + 1u);
            trim_ws_inplace(tmp);
        }
    }

    static const char *const k_suffixes[] = {
        " Blackwell Workstation Edition",
        " Blackwell Server Edition",
        " Blackwell Generation",
        " Blackwell SE",
        " Blackwell",
        " Generation",
        " Laptop GPU",
        " Graphics"
    };
    for (size_t k = 0u; k < sizeof(k_suffixes) / sizeof(k_suffixes[0]); ++k) {
        size_t len = strlen(tmp);
        if (ends_with_ci(tmp, len, k_suffixes[k])) {
            tmp[len - strlen(k_suffixes[k])] = '\0';
            trim_ws_inplace(tmp);
        }
    }

    /* Collapse repeated internal whitespace */
    size_t w = 0u;
    bool prev_sp = false;
    for (size_t i = 0u; tmp[i] != '\0' && w + 1u < out_cap; ++i) {
        if (isspace((unsigned char)tmp[i])) {
            if (!prev_sp) out[w++] = ' ';
            prev_sp = true;
        } else {
            out[w++] = tmp[i];
            prev_sp = false;
        }
    }
    out[w] = '\0';
    trim_ws_inplace(out);
    if (!out[0]) snprintf(out, out_cap, "GPU");
}

void kng_tui_shorten_address(const char *addr, char *out, size_t out_cap) {
    if (!out || out_cap == 0u) return;
    char tmp[128];
    sanitize_single_line(addr ? addr : "", tmp, sizeof(tmp));
    trim_ws_inplace(tmp);
    size_t n = strlen(tmp);
    if (n == 0u) {
        snprintf(out, out_cap, "-");
    } else if (n <= 15u) {
        snprintf(out, out_cap, "%s", tmp);
    } else {
        snprintf(out, out_cap, "%.8s...%s", tmp, tmp + (n - 4u));
    }
}

void kng_tui_format_uptime(uint64_t seconds, char *out, size_t out_cap) {
    if (!out || out_cap == 0u) return;
    if (seconds < 60ULL) {
        snprintf(out, out_cap, "%llus", (unsigned long long)seconds);
    } else if (seconds < 3600ULL) {
        snprintf(out, out_cap, "%llum %02llus",
                 (unsigned long long)(seconds / 60ULL),
                 (unsigned long long)(seconds % 60ULL));
    } else if (seconds < 86400ULL) {
        snprintf(out, out_cap, "%lluh %02llum",
                 (unsigned long long)(seconds / 3600ULL),
                 (unsigned long long)((seconds % 3600ULL) / 60ULL));
    } else {
        snprintf(out, out_cap, "%llud %02lluh",
                 (unsigned long long)(seconds / 86400ULL),
                 (unsigned long long)((seconds % 86400ULL) / 3600ULL));
    }
}

void kng_tui_format_steps(uint64_t steps, char *out, size_t out_cap) {
    if (!out || out_cap == 0u) return;
    double v = (double)steps;
    if (steps >= 1000000000000ULL) {
        snprintf(out, out_cap, "%.2fT", v / 1e12);
    } else if (steps >= 1000000000ULL) {
        snprintf(out, out_cap, "%.1fB", v / 1e9);
    } else if (steps >= 1000000ULL) {
        snprintf(out, out_cap, "%.1fM", v / 1e6);
    } else if (steps >= 1000ULL) {
        snprintf(out, out_cap, "%.1fK", v / 1e3);
    } else {
        snprintf(out, out_cap, "%llu", (unsigned long long)steps);
    }
}

void kng_tui_format_power(int watts, char *out, size_t out_cap) {
    if (!out || out_cap == 0u) return;
    if (watts < 0) {
        snprintf(out, out_cap, "--");
        return;
    }
    char raw[32];
    snprintf(raw, sizeof(raw), "%d", watts);
    size_t n = strlen(raw);
    size_t w = 0u;
    for (size_t i = 0u; i < n && w + 1u < out_cap; ++i) {
        if (i > 0u && ((n - i) % 3u) == 0u && w + 1u < out_cap) {
            out[w++] = ',';
        }
        if (w + 1u < out_cap) out[w++] = raw[i];
    }
    out[w] = '\0';
}

void kng_tui_format_local_hms(char *out, size_t out_cap) {
    if (!out || out_cap == 0u) return;
    time_t now_t = time(NULL);
    struct tm tm_buf;
    memset(&tm_buf, 0, sizeof(tm_buf));
#if defined(_WIN32)
    localtime_s(&tm_buf, &now_t);
#else
    localtime_r(&now_t, &tm_buf);
#endif
    snprintf(out, out_cap, "%02d:%02d:%02d",
             tm_buf.tm_hour, tm_buf.tm_min, tm_buf.tm_sec);
}

kng_tui_color_mode_t kng_tui_detect_color_mode(void) {
    const char *ct = getenv("COLORTERM");
    if (ct && (contains_ci(ct, "truecolor") || contains_ci(ct, "24bit"))) {
        return KNG_TUI_COLOR_TRUECOLOR;
    }
    const char *tp = getenv("TERM_PROGRAM");
    if (tp && strcmp(tp, "Apple_Terminal") == 0) {
        return KNG_TUI_COLOR_ANSI256;
    }
    if (getenv("WT_SESSION") || getenv("KITTY_WINDOW_ID")) {
        return KNG_TUI_COLOR_TRUECOLOR;
    }
#if defined(_WIN32)
    return KNG_TUI_COLOR_TRUECOLOR;
#else
    const char *term = getenv("TERM");
    if (term && (contains_ci(term, "truecolor") || contains_ci(term, "direct") ||
                 contains_ci(term, "kitty") || contains_ci(term, "alacritty") ||
                 contains_ci(term, "wezterm") || contains_ci(term, "ghostty") ||
                 contains_ci(term, "256color"))) {
        return KNG_TUI_COLOR_TRUECOLOR;
    }
    return KNG_TUI_COLOR_ANSI256;
#endif
}

bool kng_tui_is_interactive_tty(void) {
#if defined(_WIN32)
    if (!_isatty(_fileno(stdout))) return false;
    HANDLE h = GetStdHandle(STD_OUTPUT_HANDLE);
    if (h == INVALID_HANDLE_VALUE || h == NULL) return false;
    DWORD mode = 0;
    return GetConsoleMode(h, &mode) != 0;
#else
    return isatty(STDOUT_FILENO) != 0;
#endif
}

static bool query_size_from_tty(
#if defined(_WIN32)
    HANDLE h_out,
#else
    int out_fd,
#endif
    int *out_cols,
    int *out_rows
) {
    if (!out_cols || !out_rows) return false;
#if defined(_WIN32)
    if (h_out == INVALID_HANDLE_VALUE || h_out == NULL) return false;
    CONSOLE_SCREEN_BUFFER_INFO csbi;
    memset(&csbi, 0, sizeof(csbi));
    if (!GetConsoleScreenBufferInfo(h_out, &csbi)) return false;
    int c = (int)(csbi.srWindow.Right - csbi.srWindow.Left + 1);
    int r = (int)(csbi.srWindow.Bottom - csbi.srWindow.Top + 1);
    if (c <= 0 || r <= 0) return false;
    *out_cols = c;
    *out_rows = r;
    return true;
#else
    if (out_fd < 0) return false;
    struct winsize ws;
    memset(&ws, 0, sizeof(ws));
    if (ioctl(out_fd, TIOCGWINSZ, &ws) != 0) return false;
    if (ws.ws_col == 0u || ws.ws_row == 0u) return false;
    *out_cols = (int)ws.ws_col;
    *out_rows = (int)ws.ws_row;
    return true;
#endif
}

bool kng_tui_query_size(int *out_cols, int *out_rows) {
#if defined(_WIN32)
    return query_size_from_tty(GetStdHandle(STD_OUTPUT_HANDLE), out_cols, out_rows);
#else
    return query_size_from_tty(STDOUT_FILENO, out_cols, out_rows);
#endif
}

bool kng_tui_should_enable(bool force_tui, bool no_tui_flag, bool child_worker, bool eligible_mode) {
    if (no_tui_flag || child_worker) return false;
    if (!eligible_mode && !force_tui) return false;
    const char *env = getenv("BTCROO_NO_TUI");
    if (env && strcmp(env, "1") == 0 && !force_tui) return false;
    if (!kng_tui_is_interactive_tty()) return false;
    int cols = 0, rows = 0;
    if (!kng_tui_query_size(&cols, &rows)) return false;
    if (force_tui) return (cols >= 40 && rows >= 10);
    return (cols >= 80 && rows >= 16);
}

/* ============================================================================
 * Frame Renderer (Full 80x16+ Split-Screen & Compact Fallback)
 * ============================================================================ */

typedef struct {
    size_t id;
    size_t gpu;
    size_t speed;
    size_t duty;
    size_t temp;
    size_t fan;
    size_t power;
    size_t eff;
    size_t dps;
} table_cols_t;

static table_cols_t compute_table_cols(int cols) {
    /* 9 columns => 10 vertical border glyphs ('|'), inner width = cols - 10 */
    size_t W = (cols > 80) ? (size_t)cols : 80u;
    size_t inner = W - 10u; /* >= 70 */

    table_cols_t tc;
    tc.id    = 4u;
    tc.gpu   = 14u;
    tc.speed = 19u;
    tc.duty  = 5u;
    tc.temp  = 5u;
    tc.fan   = 5u;
    tc.power = 6u;
    tc.eff   = 6u;
    tc.dps   = 6u;
    /* Baseline sum = 70 */
    size_t extra = (inner > 70u) ? (inner - 70u) : 0u;

    /* Distribute extra width thoughtfully so GPU names, Speed+bar, Eff, Power, and DP/uDP breathe */
    while (extra > 0u) {
        bool grew = false;
        if (extra > 0u && tc.speed < 25u) { tc.speed++; extra--; grew = true; }
        if (extra > 0u && tc.eff   < 10u) { tc.eff++;   extra--; grew = true; }
        if (extra > 0u && tc.dps   < 11u) { tc.dps++;   extra--; grew = true; }
        if (extra > 0u && tc.power < 8u)  { tc.power++; extra--; grew = true; }
        if (extra > 0u && tc.duty  < 6u)  { tc.duty++;  extra--; grew = true; }
        if (extra > 0u && tc.temp  < 6u)  { tc.temp++;  extra--; grew = true; }
        if (extra > 0u && tc.fan   < 6u)  { tc.fan++;   extra--; grew = true; }
        if (extra > 0u && tc.gpu   < 26u) { tc.gpu++;   extra--; grew = true; }
        if (!grew) {
            /* Give remaining wide-screen space 60% to GPU name, 40% to Speed */
            size_t to_gpu = (extra * 3u + 4u) / 5u;
            size_t to_spd = extra - to_gpu;
            tc.gpu   += to_gpu;
            tc.speed += to_spd;
            extra = 0u;
        }
    }
    return tc;
}

static void append_table_rule(
    sb_t *sb,
    const table_cols_t *tc,
    const tui_palette_t *pal,
    const char *left_g,
    const char *mid_g,
    const char *right_g
) {
    const size_t widths[9] = {
        tc->id, tc->gpu, tc->speed, tc->duty, tc->temp, tc->fan, tc->power, tc->eff, tc->dps
    };
    sb_append(sb, pal->border);
    sb_append(sb, left_g);
    for (size_t i = 0u; i < 9u; ++i) {
        sb_repeat_str(sb, K_BOX_H, widths[i]);
        sb_append(sb, (i + 1u < 9u) ? mid_g : right_g);
    }
    sb_append(sb, K_RESET);
}

static void format_rate_value(double gops, bool compact, char *out, size_t out_cap) {
    if (gops < 0.0 || !isfinite(gops)) gops = 0.0;
    if (gops >= 100.0) {
        snprintf(out, out_cap, compact ? "%.1f G/s" : "%.1f Gops/s", gops);
    } else if (gops >= 1.0) {
        snprintf(out, out_cap, compact ? "%.2f G/s" : "%.2f Gops/s", gops);
    } else if (gops >= 0.001) {
        snprintf(out, out_cap, compact ? "%.0f M/s" : "%.1f Mops/s", gops * 1000.0);
    } else {
        snprintf(out, out_cap, compact ? "0.00 G/s" : "0.00 Gops/s");
    }
}

static void format_eff_value(double gops, double power_w, bool compact, char *out, size_t out_cap) {
    if (power_w <= 0.0 || !isfinite(power_w) || gops < 0.0 || !isfinite(gops)) {
        snprintf(out, out_cap, "--");
        return;
    }
    double mops_per_w = (gops * 1000.0) / power_w;
    if (mops_per_w >= 100.0) {
        snprintf(out, out_cap, compact ? "%.0fM" : "%.0f M/W", mops_per_w);
    } else if (mops_per_w >= 10.0) {
        snprintf(out, out_cap, compact ? "%.1fM" : "%.1f M/W", mops_per_w);
    } else {
        snprintf(out, out_cap, compact ? "%.1fM" : "%.2f M/W", mops_per_w);
    }
}

static void strip_url_scheme(const char *url, char *out, size_t out_cap) {
    if (!url || !url[0]) {
        snprintf(out, out_cap, "-");
        return;
    }
    const char *p = url;
    if (starts_with_ci(p, "https://")) p += 8u;
    else if (starts_with_ci(p, "http://")) p += 7u;
    sanitize_single_line(p, out, out_cap);
    size_t len = strlen(out);
    while (len > 1u && out[len - 1u] == '/') out[--len] = '\0';
}

static double compute_total_gops(const kng_tui_snapshot_t *snap) {
    if (snap->total_gops > 0.0 && isfinite(snap->total_gops)) return snap->total_gops;
    double sum = 0.0;
    for (size_t i = 0u; i < snap->gpu_count && i < KNG_TUI_MAX_GPUS; ++i) {
        if (snap->gpus[i].gops > 0.0 && isfinite(snap->gpus[i].gops)) sum += snap->gpus[i].gops;
    }
    return sum;
}

static double compute_total_power(const kng_tui_snapshot_t *snap) {
    if (snap->total_power_w >= 0.0 && isfinite(snap->total_power_w)) return snap->total_power_w;
    double sum = 0.0;
    bool any = false;
    for (size_t i = 0u; i < snap->gpu_count && i < KNG_TUI_MAX_GPUS; ++i) {
        if (snap->gpus[i].power_w >= 0.0 && isfinite(snap->gpus[i].power_w)) {
            sum += snap->gpus[i].power_w;
            any = true;
        }
    }
    return any ? sum : -1.0;
}

static size_t render_compact_fallback(
    const kng_tui_snapshot_t *snap,
    const kng_tui_log_entry_t *logs,
    size_t log_count,
    int cols,
    int rows,
    const tui_palette_t *pal,
    char *out_buf,
    size_t out_cap
) {
    size_t W = (cols > 16) ? (size_t)cols : 16u;
    size_t H = (rows > 4)  ? (size_t)rows : 4u;

    sb_t sb;
    sb_init(&sb, out_buf, out_cap);
    size_t emitted = 0u;

    char up_s[32], rate_s[32], pwr_s[32], steps_s[32];
    kng_tui_format_uptime(snap->uptime_sec, up_s, sizeof(up_s));
    double tot_gops = compute_total_gops(snap);
    double tot_pwr  = compute_total_power(snap);
    format_rate_value(tot_gops, true, rate_s, sizeof(rate_s));
    if (tot_pwr >= 0.0) {
        char pw[24];
        kng_tui_format_power((int)llround(tot_pwr), pw, sizeof(pw));
        snprintf(pwr_s, sizeof(pwr_s), "%sW", pw);
    } else {
        snprintf(pwr_s, sizeof(pwr_s), "--");
    }
    kng_tui_format_steps(snap->total_steps, steps_s, sizeof(steps_s));

    /* Line 1: header */
    {
        char line1[128];
        snprintf(line1, sizeof(line1), "btcroo v%s %s Up:%s",
                 snap->version[0] ? snap->version : "?",
                 snap->backend[0] ? snap->backend : "GPU",
                 up_s);
        tui_span_t sp[] = { {pal->amber, line1} };
        sb_append_spans_clamped(&sb, sp, 1u, W, true);
        emitted++;
    }

    /* Line 2: totals */
    if (emitted + 1u < H) {
        char line2[128];
        snprintf(line2, sizeof(line2), "%s | %s | Steps:%s | DP:%llu/%llu",
                 rate_s, pwr_s, steps_s,
                 (unsigned long long)snap->total_full_dps,
                 (unsigned long long)snap->total_micro_dps);
        sb_append_char(&sb, '\n');
        tui_span_t sp[] = { {pal->primary, line2} };
        sb_append_spans_clamped(&sb, sp, 1u, W, true);
        emitted++;
    }

    size_t body_limit = (H > 1u) ? (H - 1u) : H;

    /* Compact GPU lines */
    size_t max_gpus = (body_limit > emitted + 1u) ? (body_limit - emitted - 1u) : 0u;
    size_t gshow = (snap->gpu_count < max_gpus) ? snap->gpu_count : max_gpus;
    for (size_t i = 0u; i < gshow && i < KNG_TUI_MAX_GPUS; ++i) {
        const kng_tui_gpu_row_t *g = &snap->gpus[i];
        char gname[48], gr[24], gt[16], gp[16], gl[160];
        kng_tui_shorten_gpu_name(g->name, gname, sizeof(gname));
        format_rate_value(g->gops, true, gr, sizeof(gr));
        if (g->temp_c >= 0) snprintf(gt, sizeof(gt), "%dC", (int)g->temp_c);
        else snprintf(gt, sizeof(gt), "--");
        if (g->power_w >= 0.0) snprintf(gp, sizeof(gp), "%dW", (int)llround(g->power_w));
        else snprintf(gp, sizeof(gp), "--");
        snprintf(gl, sizeof(gl), "G%d %s %s %s %s", (int)g->id, gname, gr, gt, gp);
        sb_append_char(&sb, '\n');
        tui_span_t sp[] = { {pal->emerald, gl} };
        sb_append_spans_clamped(&sb, sp, 1u, W, true);
        emitted++;
    }

    /* Newest logs */
    size_t log_slots = (body_limit > emitted) ? (body_limit - emitted) : 0u;
    size_t log_start = (log_count > log_slots) ? (log_count - log_slots) : 0u;
    for (size_t i = log_start; i < log_count && emitted < body_limit; ++i) {
        char msg[256];
        sanitize_single_line(logs[i].message, msg, sizeof(msg));
        char prefix[48];
        snprintf(prefix, sizeof(prefix), "[%s] ", logs[i].tag[0] ? logs[i].tag : "log");
        const char *col = (logs[i].level == KNG_TUI_LOG_ERROR) ? pal->red
                        : (logs[i].level == KNG_TUI_LOG_SUCCESS) ? pal->emerald
                        : (logs[i].level == KNG_TUI_LOG_WARN) ? pal->amber
                        : pal->primary;
        sb_append_char(&sb, '\n');
        tui_span_t sp[] = { {col, prefix}, {col, msg} };
        sb_append_spans_clamped(&sb, sp, 2u, W, true);
        emitted++;
    }

    while (emitted < body_limit) {
        sb_append_char(&sb, '\n');
        sb_repeat_char(&sb, ' ', W);
        sb_append(&sb, K_RESET);
        emitted++;
    }
    if (emitted < H) {
        sb_append_char(&sb, '\n');
        tui_span_t sp[] = { {pal->muted, "[q] Quit | Resize >= 80x16 for full TUI"} };
        sb_append_spans_clamped(&sb, sp, 1u, W, true);
    }
    return sb.len;
}

size_t kng_tui_render_frame(
    const kng_tui_snapshot_t *snap,
    const kng_tui_log_entry_t *logs,
    size_t log_count,
    int cols,
    int rows,
    kng_tui_color_mode_t color_mode,
    char *out_buf,
    size_t out_cap
) {
    if (!snap || !out_buf || out_cap == 0u) return 0u;
    tui_palette_t pal = palette_for(color_mode);
    if (cols < 80 || rows < 16) {
        return render_compact_fallback(snap, logs, log_count, cols, rows, &pal, out_buf, out_cap);
    }

    size_t W = (size_t)cols;
    size_t H = (size_t)rows;
    table_cols_t tc = compute_table_cols(cols);

    sb_t sb;
    sb_init(&sb, out_buf, out_cap);
    size_t lines_emitted = 0u;

    /* --------------------------------------------------------------------
     * Section 1: Top Status Line (1 row above outer frame)
     * -------------------------------------------------------------------- */
    {
        char ver_s[48], puz_s[64], bk_s[32], pool_s[96], up_s[32], addr_s[48];
        snprintf(ver_s, sizeof(ver_s), " btcroo-native v%s",
                 snap->version[0] ? snap->version : "0.0.0");
        sanitize_single_line(snap->puzzle_label[0] ? snap->puzzle_label : "Puzzle #140",
                             puz_s, sizeof(puz_s));
        sanitize_single_line(snap->backend[0] ? snap->backend : "GPU", bk_s, sizeof(bk_s));
        strip_url_scheme(snap->pool_endpoint, pool_s, sizeof(pool_s));
        kng_tui_format_uptime(snap->uptime_sec, up_s, sizeof(up_s));
        kng_tui_shorten_address(snap->payout_addr, addr_s, sizeof(addr_s));

        const char *demo_tag = snap->is_demo_addr ? " (DEMO)" : "";
        char addr_disp[64];
        snprintf(addr_disp, sizeof(addr_disp), "%s%s", addr_s, demo_tag);

        const char *gaps[3] = { "   ", "  ", " " };
        bool rendered = false;
        for (int gi = 0; gi < 3 && !rendered; ++gi) {
            char g_pool[16], g_up[16], g_pay[16];
            snprintf(g_pool, sizeof(g_pool), "%sPool: ", gaps[gi]);
            snprintf(g_up,   sizeof(g_up),   "%sUp: ",   gaps[gi]);
            snprintf(g_pay,  sizeof(g_pay),  "%sPayout: ", gaps[gi]);
            tui_span_t spans[] = {
                {pal.amber,   ver_s},
                {pal.muted,   gaps[gi]},
                {pal.primary, puz_s},
                {pal.muted,   gaps[gi]},
                {pal.cyan,    bk_s},
                {pal.muted,   g_pool},
                {pal.primary, pool_s},
                {pal.muted,   g_up},
                {pal.primary, up_s},
                {pal.muted,   g_pay},
                {snap->is_demo_addr ? pal.amber : pal.emerald, addr_disp}
            };
            if (spans_width(spans, sizeof(spans) / sizeof(spans[0])) <= W) {
                sb_append_spans_clamped(&sb, spans, sizeof(spans) / sizeof(spans[0]), W, true);
                rendered = true;
            }
        }
        if (!rendered) {
            char p_short[24];
            truncate_plain(pool_s, 18u, true, p_short, sizeof(p_short));
            tui_span_t spans[] = {
                {pal.amber,   ver_s},
                {pal.muted,   " "},
                {pal.cyan,    bk_s},
                {pal.muted,   " Pool:"},
                {pal.primary, p_short},
                {pal.muted,   " Up:"},
                {pal.primary, up_s},
                {pal.muted,   " "},
                {snap->is_demo_addr ? pal.amber : pal.emerald, addr_disp}
            };
            sb_append_spans_clamped(&sb, spans, sizeof(spans) / sizeof(spans[0]), W, true);
        }
        lines_emitted++;
    }

    /* --------------------------------------------------------------------
     * Section 2: Top Border + Pinned Performance Summary Strip
     * -------------------------------------------------------------------- */
    sb_append_char(&sb, '\n');
    sb_append(&sb, pal.border);
    sb_append(&sb, K_BOX_TL);
    sb_repeat_str(&sb, K_BOX_H, W - 2u);
    sb_append(&sb, K_BOX_TR);
    sb_append(&sb, K_RESET);
    lines_emitted++;

    {
        double tot_gops = compute_total_gops(snap);
        double tot_pwr  = compute_total_power(snap);
        char rate_s[32], pwr_s[32], eff_s[32], steps_s[32], dps_s[48], prof_s[48];
        format_rate_value(tot_gops, false, rate_s, sizeof(rate_s));
        if (tot_pwr >= 0.0) {
            char pw[24];
            kng_tui_format_power((int)llround(tot_pwr), pw, sizeof(pw));
            snprintf(pwr_s, sizeof(pwr_s), "%s W", pw);
        } else {
            snprintf(pwr_s, sizeof(pwr_s), "--");
        }
        format_eff_value(tot_gops, tot_pwr, false, eff_s, sizeof(eff_s));
        kng_tui_format_steps(snap->total_steps, steps_s, sizeof(steps_s));
        snprintf(dps_s, sizeof(dps_s), "%llu / %llu",
                 (unsigned long long)snap->total_full_dps,
                 (unsigned long long)snap->total_micro_dps);
        sanitize_single_line(snap->profile_label[0] ? snap->profile_label : "balanced",
                             prof_s, sizeof(prof_s));

        char banner[256];
        sanitize_single_line(snap->status_banner, banner, sizeof(banner));
        trim_ws_inplace(banner);

        size_t inner_w = W - 2u;
        sb_append_char(&sb, '\n');
        sb_append(&sb, pal.border);
        sb_append(&sb, K_BOX_V);

        if (banner[0]) {
            const char *bcol = snap->status_banner_error ? pal.red : pal.amber;
            tui_span_t full_b[] = {
                {pal.muted,   "  Total: "},
                {pal.primary, rate_s},
                {pal.muted,   "  Power: "},
                {tot_pwr >= 0.0 ? pal.primary : pal.muted, pwr_s},
                {pal.muted,   "  Eff: "},
                {tot_pwr > 0.0 ? pal.primary : pal.muted, eff_s},
                {pal.muted,   "  |  "},
                {bcol,        banner}
            };
            tui_span_t med_b[] = {
                {pal.muted,   " Total: "},
                {pal.primary, rate_s},
                {pal.muted,   "  Pwr: "},
                {tot_pwr >= 0.0 ? pal.primary : pal.muted, pwr_s},
                {pal.muted,   " | "},
                {bcol,        banner}
            };
            if (spans_width(full_b, sizeof(full_b) / sizeof(full_b[0])) <= inner_w) {
                sb_append_spans_clamped(&sb, full_b, sizeof(full_b) / sizeof(full_b[0]), inner_w, true);
            } else if (spans_width(med_b, sizeof(med_b) / sizeof(med_b[0])) <= inner_w) {
                sb_append_spans_clamped(&sb, med_b, sizeof(med_b) / sizeof(med_b[0]), inner_w, true);
            } else {
                char bshort[200];
                size_t pref = strlen(rate_s) + 5u;
                size_t bud = (inner_w > pref) ? (inner_w - pref) : 0u;
                truncate_plain(banner, bud, true, bshort, sizeof(bshort));
                tui_span_t sm_b[] = {
                    {pal.primary, " "},
                    {pal.primary, rate_s},
                    {pal.muted,   " | "},
                    {bcol,        bshort}
                };
                sb_append_spans_clamped(&sb, sm_b, sizeof(sm_b) / sizeof(sm_b[0]), inner_w, true);
            }
        } else {
            const char *gaps[3] = { "   ", "  ", " " };
            bool done = false;
            for (int gi = 0; gi < 3 && !done; ++gi) {
                char gp[16], ge[16], gs[16], gd[16], gpr[16];
                snprintf(gp,  sizeof(gp),  "%sPower: ",   gaps[gi]);
                snprintf(ge,  sizeof(ge),  "%sEff: ",     gaps[gi]);
                snprintf(gs,  sizeof(gs),  "%sSteps: ",   gaps[gi]);
                snprintf(gd,  sizeof(gd),  "%sDP/uDP: ",  gaps[gi]);
                snprintf(gpr, sizeof(gpr), "%sProfile: ", gaps[gi]);
                tui_span_t spans[] = {
                    {pal.muted,   (gi == 2) ? " Total: " : "  Total: "},
                    {pal.amber,   rate_s},
                    {pal.muted,   gp},
                    {tot_pwr >= 0.0 ? pal.primary : pal.muted, pwr_s},
                    {pal.muted,   ge},
                    {tot_pwr > 0.0 ? pal.primary : pal.muted, eff_s},
                    {pal.muted,   gs},
                    {pal.primary, steps_s},
                    {pal.muted,   gd},
                    {snap->total_full_dps > 0ULL ? pal.emerald : pal.primary, dps_s},
                    {pal.muted,   gpr},
                    {pal.cyan,    prof_s}
                };
                if (spans_width(spans, sizeof(spans) / sizeof(spans[0])) <= inner_w) {
                    sb_append_spans_clamped(&sb, spans, sizeof(spans) / sizeof(spans[0]), inner_w, true);
                    done = true;
                }
            }
            if (!done) {
                tui_span_t compact[] = {
                    {pal.muted,   " Total: "},
                    {pal.amber,   rate_s},
                    {pal.muted,   " Pwr: "},
                    {tot_pwr >= 0.0 ? pal.primary : pal.muted, pwr_s},
                    {pal.muted,   " Eff: "},
                    {tot_pwr > 0.0 ? pal.primary : pal.muted, eff_s},
                    {pal.muted,   " Steps: "},
                    {pal.primary, steps_s},
                    {pal.muted,   " DP: "},
                    {snap->total_full_dps > 0ULL ? pal.emerald : pal.primary, dps_s}
                };
                sb_append_spans_clamped(&sb, compact, sizeof(compact) / sizeof(compact[0]), inner_w, true);
            }
        }
        sb_append(&sb, pal.border);
        sb_append(&sb, K_BOX_V);
        sb_append(&sb, K_RESET);
        lines_emitted++;
    }

    /* Summary -> Table header divider */
    sb_append_char(&sb, '\n');
    append_table_rule(&sb, &tc, &pal, K_BOX_LT, K_BOX_TT, K_BOX_RT);
    lines_emitted++;

    /* Table Header Row */
    {
        sb_append_char(&sb, '\n');
        sb_append(&sb, pal.border);
        sb_append(&sb, K_BOX_V);

        const char *hdrs[9] = {
            "ID", "GPU", "Speed", "Duty", "Temp", "Fan", "Power", "Eff",
            (tc.dps >= 9u) ? "DP / uDP" : "DP/uDP"
        };
        const size_t widths[9] = {
            tc.id, tc.gpu, tc.speed, tc.duty, tc.temp, tc.fan, tc.power, tc.eff, tc.dps
        };
        const int aligns[9] = { 0, -1, 0, 0, 0, 0, 0, 0, 0 };

        for (size_t i = 0u; i < 9u; ++i) {
            char cell[80];
            if (aligns[i] < 0) {
                char inner_c[64];
                pad_right_plain(hdrs[i], (widths[i] > 1u) ? (widths[i] - 1u) : 0u, false, inner_c, sizeof(inner_c));
                snprintf(cell, sizeof(cell), " %s", inner_c);
            } else {
                pad_center_plain(hdrs[i], widths[i], cell, sizeof(cell));
            }
            sb_append_colored(&sb, pal.muted, cell);
            sb_append(&sb, pal.border);
            sb_append(&sb, K_BOX_V);
        }
        sb_append(&sb, K_RESET);
        lines_emitted++;
    }

    /* Header -> GPU rows divider */
    sb_append_char(&sb, '\n');
    append_table_rule(&sb, &tc, &pal, K_BOX_LT, K_BOX_CR, K_BOX_RT);
    lines_emitted++;

    /* --------------------------------------------------------------------
     * Section 3: Per-GPU Performance Rows
     * -------------------------------------------------------------------- */
    double max_gops = 0.0;
    size_t gcount = (snap->gpu_count <= KNG_TUI_MAX_GPUS) ? snap->gpu_count : KNG_TUI_MAX_GPUS;
    for (size_t i = 0u; i < gcount; ++i) {
        if (snap->gpus[i].gops > max_gops) max_gops = snap->gpus[i].gops;
    }

    /* Overhead outside GPU rows & LIVE LOG content = 10 rows */
    const size_t fixed_rows = 10u;
    const size_t max_gpu_rows = (H > fixed_rows + 2u) ? (H - fixed_rows - 2u) : 1u;

    if (gcount == 0u) {
        sb_append_char(&sb, '\n');
        sb_append(&sb, pal.border);
        sb_append(&sb, K_BOX_V);
        tui_span_t wait_sp[] = { {pal.muted, " Initializing GPU backend and telemetry..."} };
        sb_append_spans_clamped(&sb, wait_sp, 1u, W - 2u, true);
        sb_append(&sb, pal.border);
        sb_append(&sb, K_BOX_V);
        sb_append(&sb, K_RESET);
        lines_emitted++;
    } else {
        size_t rows_to_draw = (gcount <= max_gpu_rows) ? gcount : (max_gpu_rows - 1u);
        for (size_t i = 0u; i < rows_to_draw; ++i) {
            const kng_tui_gpu_row_t *g = &snap->gpus[i];
            bool is_paused = (strncmp(g->state, "paused", 6u) == 0);
            bool is_failed = (strcmp(g->state, "failed") == 0);
            bool is_starting = (strcmp(g->state, "starting") == 0 || strcmp(g->state, "restarting") == 0);

            sb_append_char(&sb, '\n');
            sb_append(&sb, pal.border);
            sb_append(&sb, K_BOX_V);

            /* 1. ID */
            {
                char id_raw[16], id_cell[32];
                snprintf(id_raw, sizeof(id_raw), "%d", (int)g->id);
                pad_center_plain(id_raw, tc.id, id_cell, sizeof(id_cell));
                sb_append_colored(&sb, is_failed ? pal.red : pal.emerald, id_cell);
                sb_append(&sb, pal.border);
                sb_append(&sb, K_BOX_V);
            }

            /* 2. GPU Name */
            {
                char model[96], inner_c[96], cell[112];
                kng_tui_shorten_gpu_name(g->name, model, sizeof(model));
                size_t mw = (tc.gpu > 2u) ? (tc.gpu - 2u) : 0u;
                pad_right_plain(model, mw, true, inner_c, sizeof(inner_c));
                snprintf(cell, sizeof(cell), " %s ", inner_c);
                sb_append_colored(&sb, is_failed ? pal.red : (is_paused ? pal.amber : pal.emerald), cell);
                sb_append(&sb, pal.border);
                sb_append(&sb, K_BOX_V);
            }

            /* 3. Speed + inline performance bar */
            {
                bool compact_spd = (tc.speed < 23u);
                int bar_cells = (tc.speed >= 24u) ? 8 : 6;
                int filled = 0;
                if (g->gops > 0.0 && !is_paused && !is_failed) {
                    double frac = 1.0;
                    if (gcount > 1u && max_gops > 0.0) {
                        frac = g->gops / max_gops;
                    } else if (g->duty_pct >= 0.0) {
                        frac = g->duty_pct / 100.0;
                    }
                    if (frac < 0.0) frac = 0.0;
                    if (frac > 1.0) frac = 1.0;
                    filled = (int)llround(frac * (double)bar_cells);
                    if (filled < 1) filled = 1;
                    if (filled > bar_cells) filled = bar_cells;
                }

                char rate_txt[32], rate_pad[40];
                format_rate_value(g->gops, compact_spd, rate_txt, sizeof(rate_txt));
                if (!compact_spd) {
                    char r_aligned[24];
                    pad_left_plain(rate_txt, 11u, r_aligned, sizeof(r_aligned));
                    snprintf(rate_pad, sizeof(rate_pad), " %s ", r_aligned);
                } else {
                    char r_aligned[24];
                    pad_left_plain(rate_txt, 8u, r_aligned, sizeof(r_aligned));
                    snprintf(rate_pad, sizeof(rate_pad), " %s ", r_aligned);
                }

                char bar_hi[48], bar_lo[48];
                sb_t b1, b2;
                sb_init(&b1, bar_hi, sizeof(bar_hi));
                sb_init(&b2, bar_lo, sizeof(bar_lo));
                sb_append_char(&b1, '[');
                sb_repeat_str(&b1, K_BLOCK, (size_t)filled);
                sb_repeat_str(&b2, K_SHADE, (size_t)(bar_cells - filled));

                tui_span_t spd_sp[5];
                size_t sn = 0u;
                char lpad[16] = "";
                size_t content_w = kng_tui_utf8_width(rate_pad) + (size_t)bar_cells + 2u;
                if (tc.speed > content_w + 2u) {
                    size_t shift = (tc.speed - content_w) / 3u;
                    if (shift > sizeof(lpad) - 1u) shift = sizeof(lpad) - 1u;
                    memset(lpad, ' ', shift);
                    lpad[shift] = '\0';
                    spd_sp[sn].color = pal.primary;
                    spd_sp[sn].text = lpad;
                    sn++;
                }
                spd_sp[sn].color = is_failed ? pal.red : (g->gops > 0.0 ? pal.primary : pal.muted);
                spd_sp[sn].text = rate_pad;
                sn++;
                spd_sp[sn].color = is_paused ? pal.red : pal.amber;
                spd_sp[sn].text = bar_hi;
                sn++;
                spd_sp[sn].color = pal.border;
                spd_sp[sn].text = bar_lo;
                sn++;
                spd_sp[sn].color = is_paused ? pal.red : pal.amber;
                spd_sp[sn].text = "]";
                sn++;

                sb_append_spans_clamped(&sb, spd_sp, sn, tc.speed, true);
                sb_append(&sb, pal.border);
                sb_append(&sb, K_BOX_V);
            }

            /* 4. Duty / State */
            {
                char val[24], cell[40];
                const char *col = pal.primary;
                if (is_failed) {
                    snprintf(val, sizeof(val), "FAIL");
                    col = pal.red;
                } else if (is_paused) {
                    snprintf(val, sizeof(val), "PAUS");
                    col = pal.red;
                } else if (is_starting) {
                    snprintf(val, sizeof(val), "INIT");
                    col = pal.muted;
                } else if (g->duty_pct >= 0.0) {
                    snprintf(val, sizeof(val), "%.0f%%", g->duty_pct);
                    col = (g->duty_pct >= 90.0) ? pal.amber : pal.primary;
                } else {
                    snprintf(val, sizeof(val), "--");
                    col = pal.muted;
                }
                char al[32];
                pad_left_plain(val, (tc.duty > 1u) ? (tc.duty - 1u) : 0u, al, sizeof(al));
                snprintf(cell, sizeof(cell), "%s ", al);
                sb_append_colored(&sb, col, cell);
                sb_append(&sb, pal.border);
                sb_append(&sb, K_BOX_V);
            }

            /* 5. Temp (color-coded thermal health) */
            {
                char val[24], al[32], cell[40];
                const char *col = pal.muted;
                if (g->temp_c >= 0) {
                    snprintf(val, sizeof(val), "%dC", (int)g->temp_c);
                    if (g->temp_c >= 82) col = pal.red;
                    else if (g->temp_c >= 76) col = pal.amber;
                    else if (g->temp_c <= 68) col = pal.emerald;
                    else col = pal.primary;
                } else {
                    snprintf(val, sizeof(val), "--");
                }
                pad_left_plain(val, (tc.temp > 1u) ? (tc.temp - 1u) : 0u, al, sizeof(al));
                snprintf(cell, sizeof(cell), "%s ", al);
                sb_append_colored(&sb, col, cell);
                sb_append(&sb, pal.border);
                sb_append(&sb, K_BOX_V);
            }

            /* 6. Fan */
            {
                char val[24], al[32], cell[40];
                const char *col = pal.muted;
                if (g->fan_pct >= 0) {
                    snprintf(val, sizeof(val), "%d%%", (int)g->fan_pct);
                    col = pal.primary;
                } else {
                    snprintf(val, sizeof(val), "--");
                }
                pad_left_plain(val, (tc.fan > 1u) ? (tc.fan - 1u) : 0u, al, sizeof(al));
                snprintf(cell, sizeof(cell), "%s ", al);
                sb_append_colored(&sb, col, cell);
                sb_append(&sb, pal.border);
                sb_append(&sb, K_BOX_V);
            }

            /* 7. Power */
            {
                char val[32], al[32], cell[40];
                const char *col = pal.muted;
                if (g->power_w >= 0.0 && isfinite(g->power_w)) {
                    char pw[24];
                    kng_tui_format_power((int)llround(g->power_w), pw, sizeof(pw));
                    snprintf(val, sizeof(val), (tc.power >= 8u) ? "%s W" : "%sW", pw);
                    col = pal.primary;
                } else {
                    snprintf(val, sizeof(val), "--");
                }
                pad_left_plain(val, (tc.power > 1u) ? (tc.power - 1u) : 0u, al, sizeof(al));
                snprintf(cell, sizeof(cell), "%s ", al);
                sb_append_colored(&sb, col, cell);
                sb_append(&sb, pal.border);
                sb_append(&sb, K_BOX_V);
            }

            /* 8. Efficiency (Mops/W) */
            {
                char val[32], al[32], cell[40];
                format_eff_value(g->gops, g->power_w, tc.eff < 9u, val, sizeof(val));
                const char *col = (g->power_w > 0.0 && g->gops > 0.0) ? pal.primary : pal.muted;
                pad_left_plain(val, (tc.eff > 1u) ? (tc.eff - 1u) : 0u, al, sizeof(al));
                snprintf(cell, sizeof(cell), "%s ", al);
                sb_append_colored(&sb, col, cell);
                sb_append(&sb, pal.border);
                sb_append(&sb, K_BOX_V);
            }

            /* 9. DPs / uDPs */
            {
                char val[32], al[32], cell[40];
                snprintf(val, sizeof(val), (tc.dps >= 9u) ? "%llu / %llu" : "%llu/%llu",
                         (unsigned long long)g->full_dps,
                         (unsigned long long)g->micro_dps);
                const char *col = (g->full_dps > 0ULL) ? pal.emerald
                                : (g->micro_dps > 0ULL ? pal.primary : pal.muted);
                pad_left_plain(val, (tc.dps > 1u) ? (tc.dps - 1u) : 0u, al, sizeof(al));
                snprintf(cell, sizeof(cell), "%s ", al);
                sb_append_colored(&sb, col, cell);
                sb_append(&sb, pal.border);
                sb_append(&sb, K_BOX_V);
            }

            sb_append(&sb, K_RESET);
            lines_emitted++;
        }

        if (gcount > max_gpu_rows) {
            size_t hidden = gcount - rows_to_draw;
            char more_s[64];
            snprintf(more_s, sizeof(more_s), " ... (+%zu more GPU%s)",
                     hidden, (hidden == 1u) ? "" : "s");
            sb_append_char(&sb, '\n');
            sb_append(&sb, pal.border);
            sb_append(&sb, K_BOX_V);
            tui_span_t sp[] = { {pal.muted, more_s} };
            sb_append_spans_clamped(&sb, sp, 1u, W - 2u, true);
            sb_append(&sb, pal.border);
            sb_append(&sb, K_BOX_V);
            sb_append(&sb, K_RESET);
            lines_emitted++;
        }
    }

    /* Close GPU table vertical dividers */
    sb_append_char(&sb, '\n');
    append_table_rule(&sb, &tc, &pal, K_BOX_LT, K_BOX_BT, K_BOX_RT);
    lines_emitted++;

    /* Optional 1-row breathing spacer on spacious terminals */
    if (H >= 24u && lines_emitted + 5u < H) {
        sb_append_char(&sb, '\n');
        sb_append(&sb, pal.border);
        sb_append(&sb, K_BOX_V);
        sb_repeat_char(&sb, ' ', W - 2u);
        sb_append(&sb, K_BOX_V);
        sb_append(&sb, K_RESET);
        lines_emitted++;
    }

    /* --------------------------------------------------------------------
     * Section 4: LIVE LOG Pane (fills remaining height)
     * -------------------------------------------------------------------- */
    {
        const char title[] = " LIVE LOG ";
        size_t title_w = strlen(title);
        size_t right_dashes = (W > 2u + 3u + title_w) ? (W - 2u - 3u - title_w) : 0u;
        sb_append_char(&sb, '\n');
        sb_append(&sb, pal.border);
        sb_append(&sb, K_BOX_LT);
        sb_repeat_str(&sb, K_BOX_H, 3u);
        sb_append_colored(&sb, pal.muted, title);
        sb_append(&sb, pal.border);
        sb_repeat_str(&sb, K_BOX_H, right_dashes);
        sb_append(&sb, K_BOX_RT);
        sb_append(&sb, K_RESET);
        lines_emitted++;
    }

    const size_t log_rows = (H > lines_emitted + 2u) ? (H - lines_emitted - 2u) : 0u;
    const size_t inner_log_w = (W > 4u) ? (W - 4u) : 0u;
    const size_t log_start = (log_count > log_rows) ? (log_count - log_rows) : 0u;

    for (size_t i = 0u; i < log_rows; ++i) {
        sb_append_char(&sb, '\n');
        sb_append(&sb, pal.border);
        sb_append(&sb, K_BOX_V);
        sb_append(&sb, K_RESET);
        sb_append_char(&sb, ' ');

        size_t idx = log_start + i;
        if (idx < log_count) {
            const kng_tui_log_entry_t *e = &logs[idx];
            const char *tag_col = pal.amber;
            const char *msg_col = pal.primary;
            if (e->level == KNG_TUI_LOG_ERROR) {
                tag_col = pal.red;
                msg_col = pal.red;
            } else if (e->level == KNG_TUI_LOG_SUCCESS) {
                tag_col = pal.emerald;
                msg_col = pal.emerald;
            } else if (e->level == KNG_TUI_LOG_WARN) {
                tag_col = pal.amber;
                msg_col = pal.amber;
            } else if (strcmp(e->tag, "init") == 0 || strcmp(e->tag, "gpu") == 0) {
                tag_col = pal.cyan;
            } else if (strcmp(e->tag, "pool") == 0 || strcmp(e->tag, "ckpt") == 0) {
                tag_col = pal.emerald;
            }

            char ts[24], raw_tag[32], tag_col_s[36], msg_clean[512], msg_trunc[512];
            sanitize_single_line(e->timestamp[0] ? e->timestamp : "00:00:00", ts, sizeof(ts));
            snprintf(raw_tag, sizeof(raw_tag), "[%s]", e->tag[0] ? e->tag : "walk");
            size_t rt_len = strlen(raw_tag);
            if (rt_len < 10u) {
                snprintf(tag_col_s, sizeof(tag_col_s), "%-10s", raw_tag);
            } else {
                snprintf(tag_col_s, sizeof(tag_col_s), "%s ", raw_tag);
            }

            char ts_sp[28];
            snprintf(ts_sp, sizeof(ts_sp), "%s ", ts);
            size_t pref_w = kng_tui_utf8_width(ts_sp) + kng_tui_utf8_width(tag_col_s);
            size_t msg_bud = (inner_log_w > pref_w) ? (inner_log_w - pref_w) : 0u;
            sanitize_single_line(e->message, msg_clean, sizeof(msg_clean));
            truncate_plain(msg_clean, msg_bud, true, msg_trunc, sizeof(msg_trunc));

            tui_span_t lsp[] = {
                {pal.muted, ts_sp},
                {tag_col,   tag_col_s},
                {msg_col,   msg_trunc}
            };
            sb_append_spans_clamped(&sb, lsp, 3u, inner_log_w, true);
        } else {
            sb_repeat_char(&sb, ' ', inner_log_w);
        }

        sb_append_char(&sb, ' ');
        sb_append(&sb, pal.border);
        sb_append(&sb, K_BOX_V);
        sb_append(&sb, K_RESET);
        lines_emitted++;
    }

    /* Bottom border */
    sb_append_char(&sb, '\n');
    sb_append(&sb, pal.border);
    sb_append(&sb, K_BOX_BL);
    sb_repeat_str(&sb, K_BOX_H, W - 2u);
    sb_append(&sb, K_BOX_BR);
    sb_append(&sb, K_RESET);
    lines_emitted++;

    /* --------------------------------------------------------------------
     * Section 5: Bottom Footer Bar
     * -------------------------------------------------------------------- */
    {
        const char left_full[]  = " [q] Quit cleanly (saves checkpoint)   [--no-tui] Plain log mode";
        const char left_short[] = " [q] Quit cleanly   [--no-tui] Plain logs";
        char right_txt[48];
        snprintf(right_txt, sizeof(right_txt), "%s btcroo.io ", K_DOT);
        size_t rw = kng_tui_utf8_width(right_txt);
        const char *left_use = (strlen(left_full) + rw + 1u <= W) ? left_full : left_short;
        size_t lw = strlen(left_use);
        size_t gap = (W > lw + rw) ? (W - lw - rw) : 1u;

        char gap_buf[256];
        if (gap >= sizeof(gap_buf)) gap = sizeof(gap_buf) - 1u;
        memset(gap_buf, ' ', gap);
        gap_buf[gap] = '\0';

        sb_append_char(&sb, '\n');
        tui_span_t fsp[] = {
            {pal.muted, left_use},
            {pal.muted, gap_buf},
            {pal.amber, right_txt}
        };
        sb_append_spans_clamped(&sb, fsp, 3u, W, true);
    }

    return sb.len;
}

/* ============================================================================
 * Live Cross-Platform TUI Controller & Emergency Restore
 * ============================================================================ */

static volatile sig_atomic_t g_em_active = 0;
static volatile sig_atomic_t g_em_sigwinch = 0;

#if defined(_WIN32)
static HANDLE g_em_h_out = INVALID_HANDLE_VALUE;
static HANDLE g_em_h_in  = INVALID_HANDLE_VALUE;
static UINT   g_em_out_cp = 0u;
static DWORD  g_em_out_mode = 0u;
static DWORD  g_em_in_mode  = 0u;
static bool   g_em_have_out = false;
static bool   g_em_have_in  = false;
static int    g_em_saved_stderr = -1;
static int    g_em_saved_stdout = -1;
#else
static int            g_em_out_fd = -1;
static int            g_em_in_fd  = -1;
static int            g_em_wake_w = -1;
static int            g_em_saved_stderr = -1;
static int            g_em_saved_stdout = -1;
static struct termios g_em_orig_termios;
static bool           g_em_have_termios = false;

static void tui_sigwinch_handler(int sig) {
    (void)sig;
    g_em_sigwinch = 1;
    int wfd = g_em_wake_w;
    if (wfd >= 0) {
        char b = 'W';
        ssize_t r = write(wfd, &b, 1u);
        (void)r;
    }
}
#endif

static void tui_emergency_restore(void) {
    int se = g_em_saved_stderr;
    g_em_saved_stderr = -1;
    if (se >= 0) {
        fflush(stderr);
#if defined(_WIN32)
        _dup2(se, 2);
        _close(se);
#else
        (void)dup2(se, STDERR_FILENO);
        close(se);
#endif
    }

    int so = g_em_saved_stdout;
    g_em_saved_stdout = -1;
    if (so >= 0) {
        fflush(stdout);
#if defined(_WIN32)
        _dup2(so, 1);
        _close(so);
#else
        (void)dup2(so, STDOUT_FILENO);
        close(so);
#endif
    }

    if (!g_em_active) return;
    g_em_active = 0;

    static const char k_leave[] = "\x1b[0m\x1b[?7h\x1b[?25h\x1b[?1049l";
#if defined(_WIN32)
    if (g_em_h_out != INVALID_HANDLE_VALUE && g_em_h_out != NULL) {
        DWORD written = 0u;
        WriteConsoleA(g_em_h_out, k_leave, (DWORD)(sizeof(k_leave) - 1u), &written, NULL);
        if (g_em_have_out) SetConsoleMode(g_em_h_out, g_em_out_mode);
        if (g_em_out_cp != 0u) SetConsoleOutputCP(g_em_out_cp);
    }
    if (g_em_h_in != INVALID_HANDLE_VALUE && g_em_h_in != NULL && g_em_have_in) {
        SetConsoleMode(g_em_h_in, g_em_in_mode);
    }
#else
    if (g_em_out_fd >= 0) {
        ssize_t r = write(g_em_out_fd, k_leave, sizeof(k_leave) - 1u);
        (void)r;
    }
    if (g_em_have_termios && g_em_in_fd >= 0) {
        (void)tcsetattr(g_em_in_fd, TCSANOW, &g_em_orig_termios);
    }
#endif
}

struct kng_tui_s {
    volatile sig_atomic_t *ext_stop_flag;
    volatile sig_atomic_t  active;
    volatile sig_atomic_t  stop_thread;
    volatile sig_atomic_t  dirty;

    kng_tui_color_mode_t color_mode;
    uint64_t             start_mono_ms;
    kng_tui_snapshot_t   snap;

    kng_tui_log_entry_t  logs[KNG_TUI_MAX_LOGS];
    size_t               log_head;  /* index of oldest entry */
    size_t               log_count;

    char                 pipe_line_buf[1024];
    size_t               pipe_line_len;

    char                *frame_buf;
    size_t               frame_cap;
    char                *write_buf;
    size_t               write_cap;

#if defined(_WIN32)
    SRWLOCK              mu;
    CONDITION_VARIABLE   cv;
    HANDLE               h_out;
    HANDLE               h_in;
    bool                 owns_h_out;
    UINT                 orig_out_cp;
    DWORD                orig_out_mode;
    DWORD                orig_in_mode;
    bool                 have_orig_out;
    bool                 have_orig_in;
    int                  pipe_r;
    int                  pipe_w;
    HANDLE               render_thr;
    HANDLE               pipe_thr;
#else
    pthread_mutex_t      mu;
    int                  tty_out_fd;
    int                  tty_in_fd;
    int                  wake_r;
    int                  wake_w;
    int                  pipe_r;
    int                  pipe_w;
    bool                 have_orig_termios;
    bool                 installed_sigwinch;
    pthread_t            render_thr;
    bool                 render_thr_started;
#endif
};

static void tui_lock(kng_tui_t *t) {
#if defined(_WIN32)
    AcquireSRWLockExclusive(&t->mu);
#else
    pthread_mutex_lock(&t->mu);
#endif
}

static void tui_unlock(kng_tui_t *t) {
#if defined(_WIN32)
    ReleaseSRWLockExclusive(&t->mu);
#else
    pthread_mutex_unlock(&t->mu);
#endif
}

static void tui_wake(kng_tui_t *t) {
#if defined(_WIN32)
    WakeAllConditionVariable(&t->cv);
#else
    if (t->wake_w >= 0) {
        char b = 'U';
        ssize_t r = write(t->wake_w, &b, 1u);
        (void)r;
    }
#endif
}

static bool tui_write_all(kng_tui_t *t, const char *data, size_t len) {
    size_t sent = 0u;
#if defined(_WIN32)
    if (t->h_out == INVALID_HANDLE_VALUE || t->h_out == NULL) return false;
    while (sent < len) {
        size_t rem = len - sent;
        DWORD chunk = (rem > 32768u) ? 32768u : (DWORD)rem;
        DWORD written = 0u;
        if (!WriteConsoleA(t->h_out, data + sent, chunk, &written, NULL) || written == 0u) {
            return false;
        }
        sent += (size_t)written;
    }
    return true;
#else
    if (t->tty_out_fd < 0) return false;
    while (sent < len) {
        ssize_t n = write(t->tty_out_fd, data + sent, len - sent);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return false;
        sent += (size_t)n;
    }
    return true;
#endif
}

static void tui_push_log_locked(
    kng_tui_t *t,
    kng_tui_log_level_t level,
    const char *tag,
    const char *message
) {
    kng_tui_log_entry_t entry;
    memset(&entry, 0, sizeof(entry));
    kng_tui_format_local_hms(entry.timestamp, sizeof(entry.timestamp));
    sanitize_single_line((tag && tag[0]) ? tag : "walk", entry.tag, sizeof(entry.tag));
    sanitize_single_line(message ? message : "", entry.message, sizeof(entry.message));
    trim_ws_inplace(entry.message);
    if (!entry.message[0]) return;
    entry.level = level;

    size_t slot = (t->log_head + t->log_count) % KNG_TUI_MAX_LOGS;
    t->logs[slot] = entry;
    if (t->log_count < KNG_TUI_MAX_LOGS) {
        t->log_count++;
    } else {
        t->log_head = (t->log_head + 1u) % KNG_TUI_MAX_LOGS;
    }
    t->dirty = 1;
}

void kng_tui_push_log(kng_tui_t *tui, kng_tui_log_level_t level, const char *tag, const char *message) {
    if (!tui) return;
    tui_lock(tui);
    tui_push_log_locked(tui, level, tag, message);
    tui_unlock(tui);
    tui_wake(tui);
}

void kng_tui_push_raw_line(kng_tui_t *tui, const char *line, const char *default_tag) {
    if (!tui || !line) return;
    char clean[768];
    sanitize_single_line(line, clean, sizeof(clean));
    trim_ws_inplace(clean);
    if (!clean[0]) return;

    char tag[24];
    snprintf(tag, sizeof(tag), "%s", (default_tag && default_tag[0]) ? default_tag : "log");
    const char *msg = clean;

    if (clean[0] == '[') {
        const char *rb = strchr(clean + 1, ']');
        if (rb && (size_t)(rb - (clean + 1)) > 0u && (size_t)(rb - (clean + 1)) < sizeof(tag)) {
            size_t tlen = (size_t)(rb - (clean + 1));
            memcpy(tag, clean + 1, tlen);
            tag[tlen] = '\0';
            msg = rb + 1;
            while (*msg == ' ') ++msg;
        }
    }

    kng_tui_log_level_t lvl = KNG_TUI_LOG_INFO;
    if (contains_ci(msg, "ERROR") || contains_ci(msg, "FAIL") || contains_ci(msg, "FATAL")) {
        lvl = KNG_TUI_LOG_ERROR;
    } else if (contains_ci(msg, "WARNING") || contains_ci(msg, "PAUSED") || contains_ci(msg, "RETRY")) {
        lvl = KNG_TUI_LOG_WARN;
    } else if (contains_ci(msg, "PASS") || contains_ci(msg, "Checkpoint OK") ||
               contains_ci(msg, "Lease acquired") || contains_ci(msg, "Resumed") ||
               contains_ci(msg, "saved") || contains_ci(msg, "Flush OK")) {
        lvl = KNG_TUI_LOG_SUCCESS;
    }

    kng_tui_push_log(tui, lvl, tag, msg);
}

static void tui_ingest_pipe_bytes(kng_tui_t *t, const char *data, size_t n) {
    for (size_t i = 0u; i < n; ++i) {
        char c = data[i];
        if (c == '\r') continue;
        if (c == '\n') {
            t->pipe_line_buf[t->pipe_line_len] = '\0';
            if (t->pipe_line_len > 0u) {
                kng_tui_push_raw_line(t, t->pipe_line_buf, "sys");
                t->pipe_line_len = 0u;
            }
        } else if (t->pipe_line_len + 1u < sizeof(t->pipe_line_buf)) {
            t->pipe_line_buf[t->pipe_line_len++] = c;
        }
    }
}

static void tui_render_once(kng_tui_t *t, int *last_cols, int *last_rows) {
    int cols = 80, rows = 24;
#if defined(_WIN32)
    (void)query_size_from_tty(t->h_out, &cols, &rows);
#else
    (void)query_size_from_tty(t->tty_out_fd, &cols, &rows);
#endif
    bool resized = (cols != *last_cols || rows != *last_rows);
    *last_cols = cols;
    *last_rows = rows;

    kng_tui_snapshot_t snap_copy;
    kng_tui_log_entry_t *logs_copy = (kng_tui_log_entry_t *)malloc(KNG_TUI_MAX_LOGS * sizeof(kng_tui_log_entry_t));
    size_t lcount = 0u;

    tui_lock(t);
    snap_copy = t->snap;
    uint64_t now_ms = kng_monotonic_ms();
    if (now_ms >= t->start_mono_ms) {
        snap_copy.uptime_sec = (now_ms - t->start_mono_ms) / 1000ULL;
    }
    if (logs_copy) {
        lcount = t->log_count;
        for (size_t i = 0u; i < lcount; ++i) {
            logs_copy[i] = t->logs[(t->log_head + i) % KNG_TUI_MAX_LOGS];
        }
    }
    t->dirty = 0;
    tui_unlock(t);

    size_t flen = kng_tui_render_frame(
        &snap_copy, logs_copy, lcount, cols, rows, t->color_mode,
        t->frame_buf, t->frame_cap);
    free(logs_copy);

    if (flen > 0u) {
        sb_t wb;
        sb_init(&wb, t->write_buf, t->write_cap);
        sb_append(&wb, "\x1b[?7l");
        if (resized) {
            sb_append(&wb, "\x1b[2J");
        }
        int row_num = 1;
        const char *p = t->frame_buf;
        const char *end = t->frame_buf + flen;
        while (p <= end) {
            char pos_seq[24];
            snprintf(pos_seq, sizeof(pos_seq), "\x1b[%d;1H", row_num++);
            sb_append(&wb, pos_seq);
            const char *nl = (const char *)memchr(p, '\n', (size_t)(end - p));
            if (!nl) {
                sb_append_n(&wb, p, (size_t)(end - p));
                break;
            }
            sb_append_n(&wb, p, (size_t)(nl - p));
            p = nl + 1;
        }
        sb_append(&wb, K_RESET);
        sb_append(&wb, "\x1b[?7h");
        (void)tui_write_all(t, wb.buf, wb.len);
    }
}

#if defined(_WIN32)

static unsigned __stdcall tui_pipe_reader_win(void *arg) {
    kng_tui_t *t = (kng_tui_t *)arg;
    char buf[512];
    for (;;) {
        int n = _read(t->pipe_r, buf, (unsigned int)sizeof(buf));
        if (n <= 0) break;
        tui_ingest_pipe_bytes(t, buf, (size_t)n);
    }
    return 0u;
}

static unsigned __stdcall tui_render_loop_win(void *arg) {
    kng_tui_t *t = (kng_tui_t *)arg;
    int last_cols = -1, last_rows = -1;
    uint64_t last_draw_ms = 0ULL;

    while (!t->stop_thread) {
        /* Poll Windows console keyboard & resize events non-blockingly */
        if (t->h_in != INVALID_HANDLE_VALUE && t->h_in != NULL) {
            DWORD avail = 0u;
            while (GetNumberOfConsoleInputEvents(t->h_in, &avail) && avail > 0u) {
                INPUT_RECORD recs[16];
                DWORD got = 0u;
                DWORD want = (avail > 16u) ? 16u : avail;
                if (!ReadConsoleInputA(t->h_in, recs, want, &got) || got == 0u) break;
                for (DWORD i = 0u; i < got; ++i) {
                    if (recs[i].EventType == KEY_EVENT && recs[i].Event.KeyEvent.bKeyDown) {
                        char ch = recs[i].Event.KeyEvent.uChar.AsciiChar;
                        if (ch == 'q' || ch == 'Q' || ch == 3) {
                            if (t->ext_stop_flag) (*t->ext_stop_flag) = 1;
                            kng_tui_set_banner(t, "Graceful shutdown initiated (saving checkpoint)...", false);
                        }
                    } else if (recs[i].EventType == WINDOW_BUFFER_SIZE_EVENT) {
                        t->dirty = 1;
                    }
                }
            }
        }

        uint64_t now_ms = kng_monotonic_ms();
        if (t->dirty || last_draw_ms == 0ULL || (now_ms - last_draw_ms >= 500ULL)) {
            tui_render_once(t, &last_cols, &last_rows);
            last_draw_ms = now_ms;
        }

        tui_lock(t);
        if (!t->stop_thread && !t->dirty) {
            SleepConditionVariableSRW(&t->cv, &t->mu, 100u, 0u);
        }
        tui_unlock(t);
    }
    return 0u;
}

#else

static void *tui_render_loop_posix(void *arg) {
    kng_tui_t *t = (kng_tui_t *)arg;
    int last_cols = -1, last_rows = -1;
    uint64_t last_draw_ms = 0ULL;

    while (!t->stop_thread) {
        if (g_em_sigwinch) {
            g_em_sigwinch = 0;
            t->dirty = 1;
        }

        uint64_t now_ms = kng_monotonic_ms();
        if (t->dirty || last_draw_ms == 0ULL || (now_ms - last_draw_ms >= 500ULL)) {
            tui_render_once(t, &last_cols, &last_rows);
            last_draw_ms = now_ms;
        }

        struct pollfd pfds[3];
        nfds_t nfds = 0;
        int idx_wake = -1, idx_in = -1, idx_pipe = -1;

        if (t->wake_r >= 0) {
            idx_wake = (int)nfds;
            pfds[nfds].fd = t->wake_r;
            pfds[nfds].events = POLLIN;
            pfds[nfds].revents = 0;
            nfds++;
        }
        if (t->tty_in_fd >= 0) {
            idx_in = (int)nfds;
            pfds[nfds].fd = t->tty_in_fd;
            pfds[nfds].events = POLLIN;
            pfds[nfds].revents = 0;
            nfds++;
        }
        if (t->pipe_r >= 0) {
            idx_pipe = (int)nfds;
            pfds[nfds].fd = t->pipe_r;
            pfds[nfds].events = POLLIN;
            pfds[nfds].revents = 0;
            nfds++;
        }

        int pr = (nfds > 0) ? poll(pfds, nfds, 250) : 0;
        if (pr > 0) {
            if (idx_wake >= 0 && (pfds[idx_wake].revents & POLLIN)) {
                char drain[64];
                while (read(t->wake_r, drain, sizeof(drain)) > 0) {}
            }
            if (idx_in >= 0 && (pfds[idx_in].revents & POLLIN)) {
                char ch[16];
                ssize_t n = read(t->tty_in_fd, ch, sizeof(ch));
                for (ssize_t i = 0; i < n; ++i) {
                    if (ch[i] == 'q' || ch[i] == 'Q' || ch[i] == 3) {
                        if (t->ext_stop_flag) (*t->ext_stop_flag) = 1;
                        kng_tui_set_banner(t, "Graceful shutdown initiated (saving checkpoint)...", false);
                    }
                }
            }
            if (idx_pipe >= 0 && (pfds[idx_pipe].revents & POLLIN)) {
                char pbuf[512];
                ssize_t n;
                while ((n = read(t->pipe_r, pbuf, sizeof(pbuf))) > 0) {
                    tui_ingest_pipe_bytes(t, pbuf, (size_t)n);
                }
            }
        }
    }
    return NULL;
}

#endif

kng_tui_t *kng_tui_create(volatile sig_atomic_t *stop_flag) {
    kng_tui_t *t = (kng_tui_t *)calloc(1u, sizeof(kng_tui_t));
    if (!t) return NULL;
    t->ext_stop_flag = stop_flag;
    t->frame_cap = 262144u;
    t->write_cap = 262144u + 64u;
    t->frame_buf = (char *)malloc(t->frame_cap);
    t->write_buf = (char *)malloc(t->write_cap);
    if (!t->frame_buf || !t->write_buf) {
        free(t->frame_buf);
        free(t->write_buf);
        free(t);
        return NULL;
    }
#if defined(_WIN32)
    InitializeSRWLock(&t->mu);
    InitializeConditionVariable(&t->cv);
    t->h_out = INVALID_HANDLE_VALUE;
    t->h_in  = INVALID_HANDLE_VALUE;
    t->pipe_r = -1;
    t->pipe_w = -1;
#else
    pthread_mutex_init(&t->mu, NULL);
    t->tty_out_fd = -1;
    t->tty_in_fd  = -1;
    t->wake_r     = -1;
    t->wake_w     = -1;
    t->pipe_r     = -1;
    t->pipe_w     = -1;
#endif
    return t;
}

bool kng_tui_start(kng_tui_t *t, const kng_tui_snapshot_t *initial_snap, uint64_t start_mono_ms) {
    if (!t) return false;
    if (t->active) return true;

    fflush(stdout);
    fflush(stderr);

    t->color_mode = kng_tui_detect_color_mode();
    tui_lock(t);
    if (initial_snap) t->snap = *initial_snap;
    t->start_mono_ms = start_mono_ms;
    t->dirty = 1;
    tui_unlock(t);

#if defined(_WIN32)
    /* Open a dedicated CONOUT$ handle so WriteConsoleA works even when CRT fd 1/2 are piped */
    HANDLE h_out = CreateFileA("CONOUT$", GENERIC_READ | GENERIC_WRITE,
                               FILE_SHARE_READ | FILE_SHARE_WRITE, NULL, OPEN_EXISTING, 0, NULL);
    bool owns_out = true;
    if (h_out == INVALID_HANDLE_VALUE) {
        HANDLE std_h = GetStdHandle(STD_OUTPUT_HANDLE);
        if (std_h != INVALID_HANDLE_VALUE && std_h != NULL &&
            DuplicateHandle(GetCurrentProcess(), std_h, GetCurrentProcess(),
                            &h_out, 0u, FALSE, DUPLICATE_SAME_ACCESS)) {
            owns_out = true;
        } else {
            h_out = std_h;
            owns_out = false;
        }
    }
    if (h_out == INVALID_HANDLE_VALUE || h_out == NULL) return false;

    DWORD out_mode = 0u;
    if (!GetConsoleMode(h_out, &out_mode)) {
        if (owns_out) CloseHandle(h_out);
        return false;
    }
    t->orig_out_mode = out_mode;
    t->have_orig_out = true;
    t->orig_out_cp   = GetConsoleOutputCP();
    SetConsoleOutputCP(CP_UTF8);

    DWORD new_mode = out_mode | ENABLE_VIRTUAL_TERMINAL_PROCESSING | DISABLE_NEWLINE_AUTO_RETURN;
    if (!SetConsoleMode(h_out, new_mode)) {
        if (!SetConsoleMode(h_out, out_mode | ENABLE_VIRTUAL_TERMINAL_PROCESSING)) {
            SetConsoleOutputCP(t->orig_out_cp);
            if (owns_out) CloseHandle(h_out);
            return false;
        }
    }
    t->h_out = h_out;
    t->owns_h_out = owns_out;

    HANDLE h_in = GetStdHandle(STD_INPUT_HANDLE);
    if (h_in != INVALID_HANDLE_VALUE && h_in != NULL) {
        DWORD in_mode = 0u;
        if (GetConsoleMode(h_in, &in_mode)) {
            t->orig_in_mode = in_mode;
            t->have_orig_in = true;
            DWORD new_in = (in_mode & ~(DWORD)(ENABLE_ECHO_INPUT | ENABLE_LINE_INPUT)) |
                           ENABLE_PROCESSED_INPUT | ENABLE_WINDOW_INPUT;
            SetConsoleMode(h_in, new_in);
            t->h_in = h_in;
        }
    }

    int pfds[2] = { -1, -1 };
    if (_pipe(pfds, 8192, _O_BINARY) == 0) {
        int saved_e = _dup(2);
        int saved_o = _dup(1);
        if (saved_e >= 0 && saved_o >= 0 &&
            _dup2(pfds[1], 2) == 0 && _dup2(pfds[1], 1) == 0) {
            g_em_saved_stderr = saved_e;
            g_em_saved_stdout = saved_o;
            t->pipe_r = pfds[0];
            t->pipe_w = pfds[1];
            /* Unbuffer stdout so stray printf lands in the TUI log promptly */
            setvbuf(stdout, NULL, _IONBF, 0);
            setvbuf(stderr, NULL, _IONBF, 0);
        } else {
            if (saved_e >= 0) _close(saved_e);
            if (saved_o >= 0) _close(saved_o);
            _close(pfds[0]);
            _close(pfds[1]);
        }
    }

    g_em_h_out    = t->h_out;
    g_em_h_in     = t->h_in;
    g_em_out_cp   = t->orig_out_cp;
    g_em_out_mode = t->orig_out_mode;
    g_em_in_mode  = t->orig_in_mode;
    g_em_have_out = t->have_orig_out;
    g_em_have_in  = t->have_orig_in;
#else
    t->tty_out_fd = dup(STDOUT_FILENO);
    if (t->tty_out_fd < 0) return false;

    if (isatty(STDIN_FILENO)) {
        t->tty_in_fd = STDIN_FILENO;
        struct termios orig;
        if (tcgetattr(t->tty_in_fd, &orig) == 0) {
            g_em_orig_termios = orig;
            g_em_have_termios = true;
            t->have_orig_termios = true;
            struct termios raw = orig;
            raw.c_lflag &= (tcflag_t)~(ICANON | ECHO);
            raw.c_cc[VMIN] = 0;
            raw.c_cc[VTIME] = 0;
            (void)tcsetattr(t->tty_in_fd, TCSANOW, &raw);
        }
    }

    int wp[2] = { -1, -1 };
    if (pipe(wp) == 0) {
        t->wake_r = wp[0];
        t->wake_w = wp[1];
        (void)fcntl(t->wake_r, F_SETFL, O_NONBLOCK);
        (void)fcntl(t->wake_w, F_SETFL, O_NONBLOCK);
    }

    int ep[2] = { -1, -1 };
    if (pipe(ep) == 0) {
        int saved_e = dup(STDERR_FILENO);
        int saved_o = dup(STDOUT_FILENO);
        if (saved_e >= 0 && saved_o >= 0 &&
            dup2(ep[1], STDERR_FILENO) >= 0 && dup2(ep[1], STDOUT_FILENO) >= 0) {
            g_em_saved_stderr = saved_e;
            g_em_saved_stdout = saved_o;
            t->pipe_r = ep[0];
            t->pipe_w = ep[1];
            (void)fcntl(t->pipe_r, F_SETFL, O_NONBLOCK);
            setvbuf(stdout, NULL, _IONBF, 0);
            setvbuf(stderr, NULL, _IONBF, 0);
        } else {
            if (saved_e >= 0) close(saved_e);
            if (saved_o >= 0) close(saved_o);
            close(ep[0]);
            close(ep[1]);
        }
    }

    g_em_out_fd = t->tty_out_fd;
    g_em_in_fd  = t->tty_in_fd;
    g_em_wake_w = t->wake_w;
    g_em_sigwinch = 0;
    signal(SIGWINCH, tui_sigwinch_handler);
    t->installed_sigwinch = true;
#endif

    static bool atexit_reg = false;
    if (!atexit_reg) {
        atexit(tui_emergency_restore);
        atexit_reg = true;
    }
    g_em_active = 1;

    static const char k_enter[] = "\x1b[?1049h\x1b[?25l\x1b[2J\x1b[H";
    (void)tui_write_all(t, k_enter, sizeof(k_enter) - 1u);

    t->stop_thread = 0;
    t->active = 1;

#if defined(_WIN32)
    if (t->pipe_r >= 0) {
        uintptr_t ph = _beginthreadex(NULL, 0u, tui_pipe_reader_win, t, 0u, NULL);
        t->pipe_thr = (ph != 0u) ? (HANDLE)ph : NULL;
    }
    uintptr_t rh = _beginthreadex(NULL, 0u, tui_render_loop_win, t, 0u, NULL);
    t->render_thr = (rh != 0u) ? (HANDLE)rh : NULL;
#else
    if (pthread_create(&t->render_thr, NULL, tui_render_loop_posix, t) == 0) {
        t->render_thr_started = true;
    }
#endif
    return true;
}

void kng_tui_stop(kng_tui_t *t, bool dump_recent_on_error) {
    if (!t || !t->active) return;
    t->active = 0;
    t->stop_thread = 1;
    tui_wake(t);

#if defined(_WIN32)
    if (t->render_thr) {
        WaitForSingleObject(t->render_thr, 5000u);
        CloseHandle(t->render_thr);
        t->render_thr = NULL;
    }
    /* Restore stdout/stderr BEFORE closing pipe_w so pipe_reader_win sees EOF */
    int se = g_em_saved_stderr;
    g_em_saved_stderr = -1;
    if (se >= 0) {
        fflush(stderr);
        _dup2(se, 2);
        _close(se);
    }
    int so = g_em_saved_stdout;
    g_em_saved_stdout = -1;
    if (so >= 0) {
        fflush(stdout);
        _dup2(so, 1);
        _close(so);
    }
    if (t->pipe_w >= 0) { _close(t->pipe_w); t->pipe_w = -1; }
    if (t->pipe_thr) {
        WaitForSingleObject(t->pipe_thr, 2000u);
        CloseHandle(t->pipe_thr);
        t->pipe_thr = NULL;
    }
    if (t->pipe_line_len > 0u) {
        t->pipe_line_buf[t->pipe_line_len] = '\0';
        kng_tui_push_raw_line(t, t->pipe_line_buf, "sys");
        t->pipe_line_len = 0u;
    }
    if (t->pipe_r >= 0) { _close(t->pipe_r); t->pipe_r = -1; }
#else
    if (t->render_thr_started) {
        pthread_join(t->render_thr, NULL);
        t->render_thr_started = false;
    }
    if (t->installed_sigwinch) {
        signal(SIGWINCH, SIG_DFL);
        t->installed_sigwinch = false;
    }
    g_em_wake_w = -1;

    int se = g_em_saved_stderr;
    g_em_saved_stderr = -1;
    if (se >= 0) {
        fflush(stderr);
        (void)dup2(se, STDERR_FILENO);
        close(se);
    }
    int so = g_em_saved_stdout;
    g_em_saved_stdout = -1;
    if (so >= 0) {
        fflush(stdout);
        (void)dup2(so, STDOUT_FILENO);
        close(so);
    }
    if (t->pipe_w >= 0) { close(t->pipe_w); t->pipe_w = -1; }
    if (t->pipe_r >= 0) {
        char buf[512];
        ssize_t n;
        while ((n = read(t->pipe_r, buf, sizeof(buf))) > 0) {
            tui_ingest_pipe_bytes(t, buf, (size_t)n);
        }
        if (t->pipe_line_len > 0u) {
            t->pipe_line_buf[t->pipe_line_len] = '\0';
            kng_tui_push_raw_line(t, t->pipe_line_buf, "sys");
            t->pipe_line_len = 0u;
        }
        close(t->pipe_r);
        t->pipe_r = -1;
    }
    if (t->wake_w >= 0) { close(t->wake_w); t->wake_w = -1; }
    if (t->wake_r >= 0) { close(t->wake_r); t->wake_r = -1; }
#endif

    tui_emergency_restore();

#if defined(_WIN32)
    if (t->owns_h_out && t->h_out != INVALID_HANDLE_VALUE && t->h_out != NULL) {
        CloseHandle(t->h_out);
    }
    t->h_out = INVALID_HANDLE_VALUE;
    t->h_in  = INVALID_HANDLE_VALUE;
    t->owns_h_out = false;
    g_em_h_out = INVALID_HANDLE_VALUE;
    g_em_h_in  = INVALID_HANDLE_VALUE;
    g_em_have_out = false;
    g_em_have_in  = false;
#else
    if (t->tty_out_fd >= 0) {
        close(t->tty_out_fd);
        t->tty_out_fd = -1;
    }
    t->tty_in_fd = -1;
    g_em_out_fd = -1;
    g_em_in_fd  = -1;
    g_em_have_termios = false;
#endif

    if (dump_recent_on_error && t->log_count > 0u) {
        size_t max_dump = 15u;
        size_t start = (t->log_count > max_dump) ? (t->log_count - max_dump) : 0u;
        fprintf(stderr, "\n--- Recent btcroo-native log ---\n");
        for (size_t i = start; i < t->log_count; ++i) {
            const kng_tui_log_entry_t *e = &t->logs[(t->log_head + i) % KNG_TUI_MAX_LOGS];
            fprintf(stderr, "%s [%s] %s\n", e->timestamp, e->tag, e->message);
        }
        fflush(stderr);
    }
}

void kng_tui_destroy(kng_tui_t *t) {
    if (!t) return;
    kng_tui_stop(t, false);
#if !defined(_WIN32)
    pthread_mutex_destroy(&t->mu);
#endif
    free(t->frame_buf);
    free(t->write_buf);
    free(t);
}

bool kng_tui_is_active(const kng_tui_t *t) {
    return t != NULL && t->active != 0;
}

void kng_tui_update_snapshot(kng_tui_t *t, const kng_tui_snapshot_t *snap) {
    if (!t || !snap) return;
    tui_lock(t);
    /* Preserve status_banner if caller left it empty while one is set via set_banner */
    char prev_banner[256];
    bool prev_err = t->snap.status_banner_error;
    memcpy(prev_banner, t->snap.status_banner, sizeof(prev_banner));
    t->snap = *snap;
    if (!t->snap.status_banner[0] && prev_banner[0]) {
        memcpy(t->snap.status_banner, prev_banner, sizeof(t->snap.status_banner));
        t->snap.status_banner_error = prev_err;
    }
    t->dirty = 1;
    tui_unlock(t);
    tui_wake(t);
}

void kng_tui_set_banner(kng_tui_t *t, const char *banner, bool is_error) {
    if (!t) return;
    tui_lock(t);
    if (banner && banner[0]) {
        sanitize_single_line(banner, t->snap.status_banner, sizeof(t->snap.status_banner));
        trim_ws_inplace(t->snap.status_banner);
        t->snap.status_banner_error = is_error;
    } else {
        t->snap.status_banner[0] = '\0';
        t->snap.status_banner_error = false;
    }
    t->dirty = 1;
    tui_unlock(t);
    tui_wake(t);
}

void kng_tui_logf(kng_tui_t *tui, kng_tui_log_level_t level, const char *tag, const char *fmt, ...) {
    char msg[768];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(msg, sizeof(msg), fmt, ap);
    va_end(ap);

    if (tui && tui->active) {
        kng_tui_push_log(tui, level, tag, msg);
        return;
    }
    FILE *fp = (level == KNG_TUI_LOG_ERROR) ? stderr : stdout;
    if (tag && tag[0]) {
        fprintf(fp, "[%s] %s\n", tag, msg);
    } else {
        fprintf(fp, "%s\n", msg);
    }
    fflush(fp);
}
