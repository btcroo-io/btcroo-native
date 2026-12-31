#if defined(__APPLE__)
#  ifndef _DARWIN_C_SOURCE
#    define _DARWIN_C_SOURCE
#  endif
#elif !defined(_WIN32)
#  ifndef _POSIX_C_SOURCE
#    define _POSIX_C_SOURCE 200809L
#  endif
#endif

#include "supervisor.h"
#include "safety_watchdog.h"
#include "tui.h"
#include <ctype.h>
#include <errno.h>
#include <inttypes.h>
#include <limits.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
#  define WIN32_LEAN_AND_MEAN
#  include <windows.h>
#else
#  include <fcntl.h>
#  include <poll.h>
#  include <spawn.h>
#  include <sys/stat.h>
#  include <sys/types.h>
#  include <sys/wait.h>
#  include <unistd.h>
#  if defined(__APPLE__)
#    include <mach-o/dyld.h>
#  endif
extern char **environ;
#endif

/* ============================================================================
 * Pure Supervisor Helpers (Tested in verify_parity.c)
 * ============================================================================ */

static char *sup_strdup(const char *s) {
    if (!s) return NULL;
    size_t len = strlen(s) + 1u;
    char *copy = (char *)malloc(len);
    if (copy) memcpy(copy, s, len);
    return copy;
}

static bool sup_str_eq_ci(const char *a, const char *b) {
    if (!a || !b) return false;
    while (*a && *b) {
        if (tolower((unsigned char)*a) != tolower((unsigned char)*b)) return false;
        ++a;
        ++b;
    }
    return (*a == '\0' && *b == '\0');
}

static bool sup_str_contains_ci(const char *haystack, const char *needle) {
    if (!haystack || !needle || !needle[0]) return false;
    size_t nlen = strlen(needle);
    for (const char *h = haystack; *h; ++h) {
        size_t i = 0u;
        while (i < nlen && h[i] &&
               tolower((unsigned char)h[i]) == tolower((unsigned char)needle[i])) {
            ++i;
        }
        if (i == nlen) return true;
    }
    return false;
}

static bool sup_starts_with_ci(const char *s, const char *prefix) {
    if (!s || !prefix) return false;
    while (*prefix) {
        if (!*s || tolower((unsigned char)*s) != tolower((unsigned char)*prefix)) return false;
        ++s;
        ++prefix;
    }
    return true;
}

void kng_sup_sanitize_pci(char *dst, size_t dst_cap, const char *pci_bus_id) {
    if (!dst || dst_cap == 0u) return;
    size_t w = 0u;
    if (pci_bus_id) {
        for (const char *p = pci_bus_id; *p && w + 1u < dst_cap; ++p) {
            unsigned char c = (unsigned char)*p;
            dst[w++] = isalnum(c) ? (char)c : '_';
        }
    }
    dst[w] = '\0';
}

void kng_sup_short_gpu_name(char *dst, size_t dst_cap, const char *full_name) {
    if (!dst || dst_cap == 0u) return;
    if (!full_name || !full_name[0]) {
        snprintf(dst, dst_cap, "GPU");
        return;
    }
    const char *p = full_name;
    while (*p && isspace((unsigned char)*p)) ++p;
    if (sup_starts_with_ci(p, "NVIDIA ")) p += 7;
    if (sup_starts_with_ci(p, "GeForce ")) p += 8;
    if (sup_starts_with_ci(p, "AMD ")) p += 4;
    if (sup_starts_with_ci(p, "Radeon ")) p += 7;

    size_t w = 0u;
    size_t max_chars = (dst_cap - 1u < 16u) ? (dst_cap - 1u) : 16u;
    for (; *p && w < max_chars; ++p) {
        unsigned char c = (unsigned char)*p;
        if (isalnum(c) || c == '-' || c == '_') {
            dst[w++] = (char)c;
        }
    }
    if (w == 0u) {
        snprintf(dst, dst_cap, "GPU");
    } else {
        dst[w] = '\0';
    }
}

static bool sup_parse_nonneg_i32(const char *s, int32_t *out) {
    if (!s || !s[0]) return false;
    for (const char *p = s; *p; ++p) {
        if (!isdigit((unsigned char)*p)) return false;
    }
    char *endp = NULL;
    errno = 0;
    long v = strtol(s, &endp, 10);
    if (errno != 0 || !endp || *endp != '\0' || v < 0L || v > 1000000L) return false;
    *out = (int32_t)v;
    return true;
}

static bool sup_append_unique(int *out_indices, int *count, int max_out, int arr_idx) {
    for (int i = 0; i < *count; ++i) {
        if (out_indices[i] == arr_idx) return true;
    }
    if (*count >= max_out) return false;
    out_indices[(*count)++] = arr_idx;
    return true;
}

int kng_sup_parse_devices_spec(
    const char *spec,
    const kng_gpu_device_info_t *all_devs,
    int all_count,
    int *out_indices,
    int max_out,
    char *err_buf,
    size_t err_cap
) {
    if (err_buf && err_cap > 0u) err_buf[0] = '\0';
    if (!spec || !out_indices || max_out <= 0) {
        if (err_buf && err_cap > 0u) snprintf(err_buf, err_cap, "Invalid --devices argument");
        return -1;
    }
    if (!all_devs || all_count <= 0) {
        if (err_buf && err_cap > 0u) snprintf(err_buf, err_cap, "No GPUs detected for --devices \"%s\"", spec);
        return -1;
    }

    /* Trim outer whitespace */
    const char *s = spec;
    while (*s && isspace((unsigned char)*s)) ++s;
    size_t slen = strlen(s);
    while (slen > 0u && isspace((unsigned char)s[slen - 1u])) --slen;
    if (slen == 0u) {
        if (err_buf && err_cap > 0u) snprintf(err_buf, err_cap, "Empty --devices specification");
        return -1;
    }

    char trimmed[256];
    if (slen >= sizeof(trimmed)) {
        if (err_buf && err_cap > 0u) snprintf(err_buf, err_cap, "--devices specification too long");
        return -1;
    }
    memcpy(trimmed, s, slen);
    trimmed[slen] = '\0';

    if (sup_str_eq_ci(trimmed, "all")) {
        int n = (all_count < max_out) ? all_count : max_out;
        for (int i = 0; i < n; ++i) out_indices[i] = i;
        return n;
    }

    int out_count = 0;
    const char *p = trimmed;
    for (;;) {
        const char *comma = strchr(p, ',');
        const char *tok_start = p;
        const char *tok_end   = comma ? comma : (p + strlen(p));
        while (tok_start < tok_end && isspace((unsigned char)*tok_start)) ++tok_start;
        while (tok_end > tok_start && isspace((unsigned char)*(tok_end - 1))) --tok_end;

        size_t tlen = (size_t)(tok_end - tok_start);
        if (tlen == 0u) {
            if (err_buf && err_cap > 0u) {
                snprintf(err_buf, err_cap, "Empty token in --devices \"%s\"", spec);
            }
            return -1;
        }
        char tok[128];
        if (tlen >= sizeof(tok)) {
            if (err_buf && err_cap > 0u) {
                snprintf(err_buf, err_cap, "Device token too long in --devices");
            }
            return -1;
        }
        memcpy(tok, tok_start, tlen);
        tok[tlen] = '\0';

        int32_t dev_idx = -1;
        bool matched_index = false;
        if (sup_parse_nonneg_i32(tok, &dev_idx)) {
            for (int i = 0; i < all_count; ++i) {
                if (all_devs[i].device_index == dev_idx) {
                    if (!sup_append_unique(out_indices, &out_count, max_out, i)) {
                        if (err_buf && err_cap > 0u) {
                            snprintf(err_buf, err_cap, "Selected GPU count exceeds supervisor limit (%d)", max_out);
                        }
                        return -1;
                    }
                    matched_index = true;
                    break;
                }
            }
        }
        if (!matched_index) {
            /* Fall back to case-insensitive name substring (handles numeric model tokens like "1070", "2070", "4090") */
            int matched = 0;
            for (int i = 0; i < all_count; ++i) {
                if (sup_str_contains_ci(all_devs[i].name, tok)) {
                    if (!sup_append_unique(out_indices, &out_count, max_out, i)) {
                        if (err_buf && err_cap > 0u) {
                            snprintf(err_buf, err_cap, "Selected GPU count exceeds supervisor limit (%d)", max_out);
                        }
                        return -1;
                    }
                    matched++;
                }
            }
            if (matched == 0) {
                if (err_buf && err_cap > 0u) {
                    snprintf(err_buf, err_cap, "No GPU matched token \"%s\" in --devices \"%s\"", tok, spec);
                }
                return -1;
            }
        }

        if (!comma) break;
        p = comma + 1;
    }

    if (out_count <= 0) {
        if (err_buf && err_cap > 0u) snprintf(err_buf, err_cap, "No GPUs selected by --devices \"%s\"", spec);
        return -1;
    }
    return out_count;
}

bool kng_sup_derive_per_gpu_path(
    char *out,
    size_t out_cap,
    const char *base_dir,
    const char *explicit_path,
    const char *default_stem,
    const char *default_ext,
    const char *pci_bus_id,
    int32_t device_index
) {
    if (!out || out_cap == 0u || !default_stem || !default_ext) return false;

    char suffix[64];
    kng_sup_sanitize_pci(suffix, sizeof(suffix), pci_bus_id);
    if (!suffix[0]) {
        snprintf(suffix, sizeof(suffix), "dev%d", (int)device_index);
    }

    /* Strip trailing path separators on base_dir */
    size_t dir_len = (base_dir && base_dir[0]) ? strlen(base_dir) : 0u;
    while (dir_len > 1u && (base_dir[dir_len - 1u] == '/' || base_dir[dir_len - 1u] == '\\')) {
        --dir_len;
    }

    int n = -1;
    if (!explicit_path || !explicit_path[0]) {
        if (dir_len > 0u) {
            bool has_sep = (base_dir[dir_len - 1u] == '/' || base_dir[dir_len - 1u] == '\\');
            n = snprintf(out, out_cap, "%.*s%s%s_%s%s",
                         (int)dir_len, base_dir, has_sep ? "" : "/",
                         default_stem, suffix, default_ext);
        } else {
            n = snprintf(out, out_cap, "%s_%s%s", default_stem, suffix, default_ext);
        }
        return (n > 0 && (size_t)n < out_cap);
    }

    /* Split explicit_path into directory prefix and filename */
    const char *last_fwd  = strrchr(explicit_path, '/');
    const char *last_back = strrchr(explicit_path, '\\');
    const char *sep = last_fwd;
    if (last_back && (!sep || last_back > sep)) sep = last_back;

    const char *file_part = sep ? (sep + 1) : explicit_path;
    size_t prefix_len     = sep ? (size_t)(file_part - explicit_path) : 0u;
    if (!file_part[0]) return false;

    /* Split file_part into stem + ext (ignoring leading dot) */
    const char *dot = strrchr(file_part, '.');
    size_t stem_len = strlen(file_part);
    const char *ext = "";
    if (dot && dot > file_part) {
        stem_len = (size_t)(dot - file_part);
        ext = dot;
    }

    if (prefix_len == 0u && dir_len > 0u) {
        bool has_sep = (base_dir[dir_len - 1u] == '/' || base_dir[dir_len - 1u] == '\\');
        n = snprintf(out, out_cap, "%.*s%s%.*s_%s%s",
                     (int)dir_len, base_dir, has_sep ? "" : "/",
                     (int)stem_len, file_part, suffix, ext);
    } else {
        n = snprintf(out, out_cap, "%.*s%.*s_%s%s",
                     (int)prefix_len, explicit_path,
                     (int)stem_len, file_part, suffix, ext);
    }
    return (n > 0 && (size_t)n < out_cap);
}

uint64_t kng_sup_derive_child_seed(uint64_t base_seed, int32_t device_index) {
    uint64_t mult = (uint64_t)((uint32_t)device_index + 1u);
    return base_seed ^ (0x9e3779b97f4a7c15ULL * mult);
}

bool kng_sup_backoff_record_crash(
    kng_sup_backoff_t *b,
    uint64_t now_ms,
    uint64_t *out_delay_ms
) {
    static const uint64_t DELAYS_MS[KNG_SUP_MAX_RESTARTS_WINDOW] = {
        5000ULL, 15000ULL, 30000ULL, 60000ULL, 60000ULL
    };
    if (!b || !out_delay_ms) return false;

    /* Prune crash timestamps outside the 10-minute sliding window */
    uint32_t keep = 0u;
    for (uint32_t i = 0u; i < b->count && i < KNG_SUP_MAX_RESTARTS_WINDOW; ++i) {
        uint64_t ts = b->crash_timestamps_ms[i];
        if (now_ms < ts || (now_ms - ts) <= KNG_SUP_RESTART_WINDOW_MS) {
            b->crash_timestamps_ms[keep++] = ts;
        }
    }
    b->count = keep;
    if (b->count == 0u) {
        b->consecutive_failures = 0u;
    }

    if (b->count >= KNG_SUP_MAX_RESTARTS_WINDOW) {
        *out_delay_ms = 0ULL;
        return false;
    }

    b->crash_timestamps_ms[b->count++] = now_ms;
    uint32_t idx = (b->consecutive_failures < KNG_SUP_MAX_RESTARTS_WINDOW)
                 ? b->consecutive_failures
                 : (KNG_SUP_MAX_RESTARTS_WINDOW - 1u);
    b->consecutive_failures++;
    *out_delay_ms = DELAYS_MS[idx];
    return true;
}

static bool sup_extract_kv(const char *line, const char *key, char *val, size_t val_cap) {
    size_t klen = strlen(key);
    const char *p = line;
    while ((p = strstr(p, key)) != NULL) {
        if ((p == line || isspace((unsigned char)p[-1])) && p[klen] == '=') {
            const char *v = p + klen + 1;
            size_t w = 0u;
            while (v[w] && !isspace((unsigned char)v[w]) && w + 1u < val_cap) {
                val[w] = v[w];
                ++w;
            }
            val[w] = '\0';
            return w > 0u;
        }
        p += klen;
    }
    return false;
}

static const char *match_sup_ctrl_prefix(
    const char *line,
    const char *tag_base,
    const char *expected_token
) {
    if (!line || !tag_base) return NULL;
    size_t blen = strlen(tag_base);
    if (expected_token && expected_token[0]) {
        size_t tlen = strlen(expected_token);
        if (line[0] != '[' || strncmp(line + 1, tag_base, blen) != 0 || line[1 + blen] != ':') {
            return NULL;
        }
        if (strncmp(line + 2 + blen, expected_token, tlen) != 0 || line[2 + blen + tlen] != ']') {
            return NULL;
        }
        return line + 3 + blen + tlen;
    }
    if (line[0] != '[' || strncmp(line + 1, tag_base, blen) != 0 || line[1 + blen] != ']') {
        return NULL;
    }
    return line + 2 + blen;
}

bool kng_sup_parse_metric_line_auth(
    const char *line,
    const char *expected_token,
    kng_sup_metric_t *out
) {
    if (!line || !out) return false;
    const char *rest = match_sup_ctrl_prefix(line, "sup-metric", expected_token);
    if (!rest || *rest != ' ') return false;
    rest++;

    kng_sup_metric_t m;
    memset(&m, 0, sizeof(m));
    m.temp_c   = -1;
    m.fan_pct  = -1;
    m.power_w  = -1.0;
    m.vram_mib = 0.0;
    m.duty_pct = -1.0;
    m.slice_ms = -1.0;
    snprintf(m.state, sizeof(m.state), "running");

    char buf[64];
    if (!sup_extract_kv(rest, "gops", buf, sizeof(buf))) return false;
    m.gops = strtod(buf, NULL);
    if (sup_extract_kv(rest, "steps", buf, sizeof(buf))) {
        m.total_steps = strtoull(buf, NULL, 10);
    }
    if (sup_extract_kv(rest, "session_steps", buf, sizeof(buf))) {
        m.session_steps = strtoull(buf, NULL, 10);
    }
    if (sup_extract_kv(rest, "full_dp", buf, sizeof(buf))) {
        m.full_dps = strtoull(buf, NULL, 10);
    }
    if (sup_extract_kv(rest, "micro_dp", buf, sizeof(buf))) {
        m.micro_dps = strtoull(buf, NULL, 10);
    }
    if (sup_extract_kv(rest, "temp", buf, sizeof(buf))) {
        m.temp_c = (int32_t)strtol(buf, NULL, 10);
    }
    if (sup_extract_kv(rest, "fan", buf, sizeof(buf))) {
        m.fan_pct = (int32_t)strtol(buf, NULL, 10);
    }
    if (sup_extract_kv(rest, "power", buf, sizeof(buf))) {
        m.power_w = strtod(buf, NULL);
    }
    if (sup_extract_kv(rest, "vram_mib", buf, sizeof(buf))) {
        m.vram_mib = strtod(buf, NULL);
    }
    if (sup_extract_kv(rest, "duty", buf, sizeof(buf))) {
        m.duty_pct = strtod(buf, NULL);
    }
    if (sup_extract_kv(rest, "slice", buf, sizeof(buf))) {
        m.slice_ms = strtod(buf, NULL);
    }
    if (sup_extract_kv(rest, "state", buf, sizeof(buf))) {
        kng_sanitize_log_ascii(m.state, sizeof(m.state), buf, strlen(buf));
    }
    m.valid = true;
    *out = m;
    return true;
}

bool kng_sup_parse_metric_line(const char *line, kng_sup_metric_t *out) {
    return kng_sup_parse_metric_line_auth(line, NULL, out);
}

bool kng_sup_parse_halt_line_auth(
    const char *line,
    const char *expected_token,
    const char **out_reason
) {
    const char *rest = match_sup_ctrl_prefix(line, "sup-halt", expected_token);
    if (!rest) return false;
    if (*rest != '\0' && *rest != ' ') return false;
    while (*rest == ' ') rest++;
    if (out_reason) *out_reason = rest;
    return true;
}

bool kng_sup_append_win_quoted_arg(char *dst, size_t cap, size_t *pos, const char *arg) {
    if (!dst || !pos || !arg || *pos >= cap) return false;
    size_t start_pos = *pos;

    bool needs_quote = (arg[0] == '\0');
    for (const char *p = arg; *p; ++p) {
        if (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\v' || *p == '"') {
            needs_quote = true;
            break;
        }
    }

    if (*pos > 0u) {
        if (*pos + 1u >= cap) goto fail;
        dst[(*pos)++] = ' ';
    }
    if (!needs_quote) {
        size_t alen = strlen(arg);
        if (*pos + alen >= cap) goto fail;
        memcpy(dst + *pos, arg, alen);
        *pos += alen;
        dst[*pos] = '\0';
        return true;
    }

    if (*pos + 1u >= cap) goto fail;
    dst[(*pos)++] = '"';
    for (const char *p = arg; *p; ) {
        size_t bs = 0u;
        while (*p == '\\') {
            bs++;
            p++;
        }
        if (*p == '\0') {
            /* Backslashes immediately before the closing quote must be doubled (2*n). */
            if (bs > (cap - 1u - *pos) / 2u) goto fail;
            for (size_t k = 0u; k < bs * 2u; ++k) {
                dst[(*pos)++] = '\\';
            }
            break;
        }
        if (*p == '"') {
            /* Backslashes immediately before a literal '"' must be doubled (2*n) + '\"'. */
            if (bs > (cap - 1u - *pos) / 2u) goto fail;
            if (*pos + bs * 2u + 2u >= cap) goto fail;
            for (size_t k = 0u; k < bs * 2u + 1u; ++k) {
                dst[(*pos)++] = '\\';
            }
            dst[(*pos)++] = '"';
            p++;
        } else {
            /* Backslashes NOT preceding '"' are literal in CommandLineToArgvW (1*n). */
            if (*pos + bs + 1u >= cap) goto fail;
            for (size_t k = 0u; k < bs; ++k) {
                dst[(*pos)++] = '\\';
            }
            dst[(*pos)++] = *p++;
        }
    }
    if (*pos + 1u >= cap) goto fail;
    dst[(*pos)++] = '"';
    dst[*pos] = '\0';
    return true;

fail:
    *pos = start_pos;
    dst[start_pos] = '\0';
    return false;
}

void kng_sup_strip_arg_flag(char **argv, int *inout_argc, const char *flag) {
    if (!argv || !inout_argc || *inout_argc <= 0 || !flag || !flag[0]) return;
    int w = 0;
    int n = *inout_argc;
    for (int i = 0; i < n; ++i) {
        if (argv[i] && strcmp(argv[i], flag) == 0) {
            free(argv[i]);
            argv[i] = NULL;
        } else {
            argv[w++] = argv[i];
        }
    }
    argv[w] = NULL;
    *inout_argc = w;
}

bool kng_sup_ensure_dir(const char *dir_path) {
    if (!dir_path || !dir_path[0]) return false;
    char tmp[1024];
    size_t len = strlen(dir_path);
    if (len >= sizeof(tmp)) return false;
    memcpy(tmp, dir_path, len + 1u);

    while (len > 1u && (tmp[len - 1u] == '/' || tmp[len - 1u] == '\\')) {
        tmp[--len] = '\0';
    }

    for (size_t i = 1u; i <= len; ++i) {
        bool at_sep = (tmp[i] == '/' || tmp[i] == '\\' || tmp[i] == '\0');
        if (!at_sep) continue;
#if defined(_WIN32)
        if (i == 2u && tmp[1] == ':') continue;
#endif
        char saved = tmp[i];
        tmp[i] = '\0';
#if defined(_WIN32)
        DWORD attrs = GetFileAttributesA(tmp);
        if (attrs == INVALID_FILE_ATTRIBUTES) {
            if (!CreateDirectoryA(tmp, NULL) && GetLastError() != ERROR_ALREADY_EXISTS) {
                return false;
            }
        } else if ((attrs & FILE_ATTRIBUTE_DIRECTORY) == 0u) {
            return false;
        }
#else
        struct stat st;
        if (stat(tmp, &st) != 0) {
            if (mkdir(tmp, 0755) != 0 && errno != EEXIST) {
                return false;
            }
        } else if (!S_ISDIR(st.st_mode)) {
            return false;
        }
#endif
        tmp[i] = saved;
    }

#if defined(_WIN32)
    DWORD final_attrs = GetFileAttributesA(tmp);
    return (final_attrs != INVALID_FILE_ATTRIBUTES && (final_attrs & FILE_ATTRIBUTE_DIRECTORY) != 0u);
#else
    struct stat final_st;
    return (stat(tmp, &final_st) == 0 && S_ISDIR(final_st.st_mode));
#endif
}

void kng_sup_print_update_notice(const kng_client_version_info_t *vi) {
    if (!vi || !vi->available) return;
    if (!vi->update_available && !vi->below_minimum) return;

    char latest[32], min_v[32], url[256], notes[256];
    kng_sanitize_log_ascii(latest, sizeof(latest),
                           vi->latest_version[0] ? vi->latest_version : "unknown",
                           sizeof(vi->latest_version));
    kng_sanitize_log_ascii(min_v, sizeof(min_v),
                           vi->min_version[0] ? vi->min_version : "unknown",
                           sizeof(vi->min_version));
    kng_sanitize_log_ascii(url, sizeof(url),
                           vi->download_url[0] ? vi->download_url : "https://github.com/btcroo-io/btcroo-native/releases",
                           sizeof(vi->download_url));
    kng_sanitize_log_ascii(notes, sizeof(notes),
                           vi->release_notes,
                           sizeof(vi->release_notes));

    if (vi->below_minimum) {
        fprintf(stderr,
                "\n========================================================================\n"
                "[update] WARNING: Client v%s is BELOW minimum required v%s!\n"
                "[update] Latest version : v%s\n"
                "[update] Download URL   : %s\n",
                KNG_NATIVE_CLIENT_VERSION, min_v, latest, url);
        if (notes[0]) {
            fprintf(stderr, "[update] Release notes  : %s\n", notes);
        }
        fprintf(stderr,
                "[update] Please upgrade promptly to maintain pool compatibility.\n"
                "========================================================================\n\n");
    } else {
        fprintf(stderr,
                "\n------------------------------------------------------------------------\n"
                "[update] A newer BTCroo Native Client is available: v%s -> v%s\n"
                "[update] Download URL   : %s\n",
                KNG_NATIVE_CLIENT_VERSION, latest, url);
        if (notes[0]) {
            fprintf(stderr, "[update] Release notes  : %s\n", notes);
        }
        fprintf(stderr,
                "------------------------------------------------------------------------\n\n");
    }
    fflush(stderr);
}

/* ============================================================================
 * Multi-Process Supervisor Runtime
 * ============================================================================ */

static void resolve_self_exe(const char *argv0, char *out, size_t out_cap) {
    if (!out || out_cap == 0u) return;
    out[0] = '\0';
#if defined(_WIN32)
    DWORD n = GetModuleFileNameA(NULL, out, (DWORD)out_cap);
    if (n > 0u && n < (DWORD)out_cap) {
        out[n] = '\0';
        return;
    }
#elif defined(__linux__)
    ssize_t n = readlink("/proc/self/exe", out, out_cap - 1u);
    if (n > 0 && (size_t)n < out_cap) {
        out[n] = '\0';
        return;
    }
#elif defined(__APPLE__)
    uint32_t sz = (uint32_t)out_cap;
    char raw[4096];
    uint32_t raw_sz = (uint32_t)sizeof(raw);
    if (_NSGetExecutablePath(raw, &raw_sz) == 0) {
        char resolved[PATH_MAX];
        if (realpath(raw, resolved) && strlen(resolved) < out_cap) {
            snprintf(out, out_cap, "%s", resolved);
            return;
        }
        if (strlen(raw) < out_cap) {
            snprintf(out, out_cap, "%s", raw);
            return;
        }
    }
    (void)sz;
#endif
    snprintf(out, out_cap, "%s", (argv0 && argv0[0]) ? argv0 : "btcroo-native");
}

typedef enum {
    SUP_W_INIT         = 0,
    SUP_W_RUNNING      = 1,
    SUP_W_RESTART_WAIT = 2,
    SUP_W_EXITED_OK    = 3,
    SUP_W_FAILED       = 4
} sup_worker_state_t;

typedef struct {
    kng_gpu_device_info_t dev;
    char                  short_name[24];
    char                  tag[48];
    char                  ckpt_path[512];
    char                  receipts_path[512];
    char                **child_argv;
    int                   child_argc;
    sup_worker_state_t    state;
    int                   last_exit_code;
    kng_sup_backoff_t     backoff;
    uint64_t              next_restart_ms;
    kng_sup_metric_t      metric;
    uint64_t              last_metric_ms;

    char                  line_buf[4096];
    size_t                line_len;

#if defined(_WIN32)
    HANDLE                proc_handle;
    HANDLE                pipe_read;
    DWORD                 pid;
#else
    pid_t                 pid;
    int                   pipe_fd;
#endif
} sup_worker_t;

static volatile sig_atomic_t g_sup_sig_count = 0;

#if defined(_WIN32)
static BOOL WINAPI sup_win_ctrl_handler(DWORD ctrl_type) {
    if (ctrl_type == CTRL_C_EVENT || ctrl_type == CTRL_BREAK_EVENT || ctrl_type == CTRL_CLOSE_EVENT) {
        g_sup_sig_count++;
        return TRUE;
    }
    return FALSE;
}
#else
static void sup_posix_sig_handler(int sig) {
    (void)sig;
    g_sup_sig_count++;
}
#endif

static void free_child_argv(sup_worker_t *w) {
    if (!w->child_argv) return;
    for (int i = 0; i < w->child_argc; ++i) {
        free(w->child_argv[i]);
    }
    free(w->child_argv);
    w->child_argv = NULL;
    w->child_argc = 0;
}

static bool build_child_argv(
    sup_worker_t *w,
    const char *self_exe,
    int argc,
    char **argv,
    const kng_sup_config_t *cfg
) {
    int cap = argc + 20;
    char **out = (char **)calloc((size_t)cap, sizeof(char *));
    if (!out) return false;
    int n = 0;

    out[n++] = sup_strdup(self_exe);
    for (int i = 1; i < argc; ++i) {
        const char *arg = argv[i];
        if (strcmp(arg, "--devices") == 0 ||
            strcmp(arg, "--checkpoint") == 0 ||
            strcmp(arg, "--checkpoint-dir") == 0 ||
            strcmp(arg, "--receipts") == 0 ||
            strcmp(arg, "--seed") == 0) {
            if (i + 1 < argc) ++i;
            continue;
        }
        if (strcmp(arg, "--no-update-check") == 0 ||
            strcmp(arg, "--supervisor-child") == 0 ||
            strcmp(arg, "--tui") == 0 ||
            strcmp(arg, "--no-tui") == 0) {
            continue;
        }
        out[n++] = sup_strdup(arg);
    }

    char dev_str[32];
    snprintf(dev_str, sizeof(dev_str), "%d", (int)w->dev.device_index);

    out[n++] = sup_strdup("--supervisor-child");
    out[n++] = sup_strdup("--device");
    out[n++] = sup_strdup(dev_str);
    out[n++] = sup_strdup("--no-update-check");
    out[n++] = sup_strdup("--checkpoint");
    out[n++] = sup_strdup(w->ckpt_path);
    out[n++] = sup_strdup("--receipts");
    out[n++] = sup_strdup(w->receipts_path);

    if (cfg->seed_explicit) {
        uint64_t child_seed = kng_sup_derive_child_seed(cfg->rng_seed, w->dev.device_index);
        char seed_str[32];
        snprintf(seed_str, sizeof(seed_str), "%" PRIu64, child_seed);
        out[n++] = sup_strdup("--seed");
        out[n++] = sup_strdup(seed_str);
    }

    for (int i = 0; i < n; ++i) {
        if (!out[i]) {
            for (int j = 0; j < n; ++j) free(out[j]);
            free(out);
            return false;
        }
    }
    out[n] = NULL;
    w->child_argv = out;
    w->child_argc = n;
    return true;
}

static void generate_sup_token_hex(char out_hex[33]) {
    static const char HEX[] = "0123456789abcdef";
    uint8_t rnd[16];
    memset(rnd, 0, sizeof(rnd));
    bool got_os_rng = false;

#if defined(_WIN32)
    typedef BOOLEAN (WINAPI *pfn_rtl_gen_random_t)(PVOID, ULONG);
#  ifndef LOAD_LIBRARY_SEARCH_SYSTEM32
#    define LOAD_LIBRARY_SEARCH_SYSTEM32 0x00000800
#  endif
    HMODULE adv = LoadLibraryExA("advapi32.dll", NULL, LOAD_LIBRARY_SEARCH_SYSTEM32);
    if (adv) {
        void *sym = (void *)GetProcAddress(adv, "SystemFunction036");
        pfn_rtl_gen_random_t fn = NULL;
        memcpy(&fn, &sym, sizeof(sym));
        if (fn && fn(rnd, (ULONG)sizeof(rnd))) {
            got_os_rng = true;
        }
        FreeLibrary(adv);
    }
#else
    int ufd = open("/dev/urandom", O_RDONLY | O_NOFOLLOW);
    if (ufd >= 0) {
        size_t off = 0u;
        while (off < sizeof(rnd)) {
            ssize_t r = read(ufd, rnd + off, sizeof(rnd) - off);
            if (r > 0) {
                off += (size_t)r;
            } else if (r < 0 && errno == EINTR) {
                continue;
            } else {
                break;
            }
        }
        close(ufd);
        got_os_rng = (off == sizeof(rnd));
    }
#endif

    if (!got_os_rng) {
        uint64_t s = kng_monotonic_ms() ^ (uint64_t)(uintptr_t)out_hex;
#if defined(_WIN32)
        s ^= ((uint64_t)GetCurrentProcessId() << 32);
#else
        s ^= ((uint64_t)getpid() << 32);
#endif
        for (int k = 0; k < 2; ++k) {
            s += 0x9e3779b97f4a7c15ULL;
            uint64_t z = s;
            z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
            z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
            z ^= (z >> 31);
            memcpy(rnd + k * 8, &z, 8u);
        }
    }

    for (int i = 0; i < 16; ++i) {
        out_hex[i * 2]     = HEX[rnd[i] >> 4];
        out_hex[i * 2 + 1] = HEX[rnd[i] & 0xFu];
    }
    out_hex[32] = '\0';
}

static void handle_worker_line(
    sup_worker_t *w,
    const char *line,
    const char *sup_token,
    uint64_t now_ms,
    bool *out_fleet_halt
) {
    kng_sup_metric_t m;
    if (kng_sup_parse_metric_line_auth(line, sup_token, &m)) {
        w->metric = m;
        w->last_metric_ms = now_ms;
        return;
    }
    const char *halt_reason = NULL;
    if (kng_sup_parse_halt_line_auth(line, sup_token, &halt_reason)) {
        if (out_fleet_halt && !*out_fleet_halt) {
            char safe_reason[64];
            kng_sanitize_log_ascii(safe_reason, sizeof(safe_reason),
                                   (halt_reason && halt_reason[0]) ? halt_reason : "halt", 60u);
            *out_fleet_halt = true;
            printf("[supervisor] [%s] Fleet halt signaled (%s) — stopping all sibling GPUs cleanly.\n",
                   w->tag, safe_reason);
            fflush(stdout);
        }
        return;
    }
    char safe_line[4096];
    kng_sanitize_log_ascii(safe_line, sizeof(safe_line), line, strlen(line));
    printf("[%s] %s\n", w->tag, safe_line);
    fflush(stdout);
}

static void ingest_worker_bytes(
    sup_worker_t *w,
    const char *data,
    size_t len,
    const char *sup_token,
    uint64_t now_ms,
    bool *out_fleet_halt
) {
    for (size_t i = 0u; i < len; ++i) {
        char c = data[i];
        if (c == '\r') continue;
        if (c == '\n') {
            w->line_buf[w->line_len] = '\0';
            handle_worker_line(w, w->line_buf, sup_token, now_ms, out_fleet_halt);
            w->line_len = 0u;
        } else {
            if (w->line_len + 1u < sizeof(w->line_buf)) {
                w->line_buf[w->line_len++] = c;
            } else {
                w->line_buf[w->line_len] = '\0';
                handle_worker_line(w, w->line_buf, sup_token, now_ms, out_fleet_halt);
                w->line_len = 0u;
                w->line_buf[w->line_len++] = c;
            }
        }
    }
}

static void flush_worker_line_buf(
    sup_worker_t *w,
    const char *sup_token,
    uint64_t now_ms,
    bool *out_fleet_halt
) {
    if (w->line_len > 0u) {
        w->line_buf[w->line_len] = '\0';
        handle_worker_line(w, w->line_buf, sup_token, now_ms, out_fleet_halt);
        w->line_len = 0u;
    }
}

static void print_rig_summary(const sup_worker_t *workers, int num_workers) {
    double   total_gops   = 0.0;
    uint64_t total_steps  = 0ULL;
    uint64_t sess_steps   = 0ULL;
    uint64_t total_dps    = 0ULL;
    uint64_t total_udps   = 0ULL;
    int      n_active     = 0;
    int      n_restarting = 0;
    int      n_failed     = 0;

    char breakdown[2048];
    size_t pos = 0u;
    breakdown[0] = '\0';

    for (int i = 0; i < num_workers; ++i) {
        const sup_worker_t *w = &workers[i];
        if (w->state == SUP_W_RUNNING) n_active++;
        else if (w->state == SUP_W_RESTART_WAIT) n_restarting++;
        else if (w->state == SUP_W_FAILED) n_failed++;

        if (w->metric.valid) {
            if (w->state == SUP_W_RUNNING) total_gops += w->metric.gops;
            total_steps += w->metric.total_steps;
            sess_steps  += w->metric.session_steps;
            total_dps   += w->metric.full_dps;
            total_udps  += w->metric.micro_dps;
        }

        if (pos > 0u && pos + 3u < sizeof(breakdown)) {
            int n = snprintf(breakdown + pos, sizeof(breakdown) - pos, " | ");
            if (n > 0) pos += (size_t)n;
        }
        if (pos + 1u < sizeof(breakdown)) {
            int n = 0;
            if (w->state == SUP_W_RUNNING && w->metric.valid) {
                char temp_s[24] = "";
                char pwr_s[24]  = "";
                char st_s[40]   = "";
                if (w->metric.temp_c >= 0) snprintf(temp_s, sizeof(temp_s), " %dC", (int)w->metric.temp_c);
                if (w->metric.power_w >= 0.0 && w->metric.power_w < 100000.0) {
                    snprintf(pwr_s, sizeof(pwr_s), " %dW", (int)(w->metric.power_w + 0.5));
                }
                if (strncmp(w->metric.state, "paused", 6) == 0) {
                    snprintf(st_s, sizeof(st_s), " [%s]", w->metric.state);
                }
                n = snprintf(breakdown + pos, sizeof(breakdown) - pos,
                             "gpu%d: %.2f Gops/s%s%s%s",
                             (int)w->dev.device_index, w->metric.gops, temp_s, pwr_s, st_s);
            } else if (w->state == SUP_W_RUNNING) {
                n = snprintf(breakdown + pos, sizeof(breakdown) - pos,
                             "gpu%d: starting", (int)w->dev.device_index);
            } else if (w->state == SUP_W_RESTART_WAIT) {
                n = snprintf(breakdown + pos, sizeof(breakdown) - pos,
                             "gpu%d: restarting", (int)w->dev.device_index);
            } else if (w->state == SUP_W_FAILED) {
                n = snprintf(breakdown + pos, sizeof(breakdown) - pos,
                             "gpu%d: FAILED", (int)w->dev.device_index);
            } else {
                n = snprintf(breakdown + pos, sizeof(breakdown) - pos,
                             "gpu%d: done", (int)w->dev.device_index);
            }
            if (n > 0) {
                pos += ((size_t)n < sizeof(breakdown) - pos) ? (size_t)n : (sizeof(breakdown) - pos - 1u);
            }
        }
    }

    printf("[rig-summary] total=%.3f Gops/s | active=%d/%d (restarting=%d failed=%d) | "
           "steps=%" PRIu64 " (session=%" PRIu64 ") | DPs=%" PRIu64 " uDPs=%" PRIu64 " | %s\n",
           total_gops, n_active, num_workers, n_restarting, n_failed,
           total_steps, sess_steps, total_dps, total_udps, breakdown);
    fflush(stdout);
}

#if defined(_WIN32)

static bool spawn_worker_win(sup_worker_t *w, HANDLE job_handle) {
    SECURITY_ATTRIBUTES sa;
    memset(&sa, 0, sizeof(sa));
    sa.nLength = sizeof(sa);
    sa.bInheritHandle = TRUE;

    HANDLE rd = NULL, wr = NULL;
    if (!CreatePipe(&rd, &wr, &sa, 0)) return false;
    SetHandleInformation(rd, HANDLE_FLAG_INHERIT, 0);

    char cmdline[8192];
    size_t pos = 0u;
    cmdline[0] = '\0';
    for (int i = 0; i < w->child_argc; ++i) {
        if (!kng_sup_append_win_quoted_arg(cmdline, sizeof(cmdline), &pos, w->child_argv[i])) {
            CloseHandle(rd);
            CloseHandle(wr);
            return false;
        }
    }

    STARTUPINFOA si;
    PROCESS_INFORMATION pi;
    memset(&si, 0, sizeof(si));
    memset(&pi, 0, sizeof(pi));
    si.cb = sizeof(si);
    si.dwFlags = STARTF_USESTDHANDLES;
    si.hStdInput  = GetStdHandle(STD_INPUT_HANDLE);
    si.hStdOutput = wr;
    si.hStdError  = wr;

    BOOL ok = CreateProcessA(NULL, cmdline, NULL, NULL, TRUE,
                             CREATE_NEW_PROCESS_GROUP, NULL, NULL, &si, &pi);
    CloseHandle(wr);
    if (!ok) {
        CloseHandle(rd);
        return false;
    }
    if (job_handle) {
        AssignProcessToJobObject(job_handle, pi.hProcess);
    }
    CloseHandle(pi.hThread);

    w->proc_handle = pi.hProcess;
    w->pipe_read   = rd;
    w->pid         = pi.dwProcessId;
    w->state       = SUP_W_RUNNING;
    w->line_len    = 0u;
    memset(&w->metric, 0, sizeof(w->metric));
    printf("[supervisor] Started [%s] pid=%lu (device=%d, PCI=%s, ckpt=%s)\n",
           w->tag, (unsigned long)w->pid, (int)w->dev.device_index,
           w->dev.pci_bus_id, w->ckpt_path);
    fflush(stdout);
    return true;
}

static void drain_worker_pipe_win(
    sup_worker_t *w,
    const char *sup_token,
    uint64_t now_ms,
    bool *out_fleet_halt
) {
    if (!w->pipe_read) return;
    char buf[4096];
    for (;;) {
        DWORD avail = 0;
        if (!PeekNamedPipe(w->pipe_read, NULL, 0, NULL, &avail, NULL)) {
            flush_worker_line_buf(w, sup_token, now_ms, out_fleet_halt);
            CloseHandle(w->pipe_read);
            w->pipe_read = NULL;
            break;
        }
        if (avail == 0) break;
        DWORD to_read = (avail < sizeof(buf)) ? avail : (DWORD)sizeof(buf);
        DWORD got = 0;
        if (!ReadFile(w->pipe_read, buf, to_read, &got, NULL) || got == 0) {
            flush_worker_line_buf(w, sup_token, now_ms, out_fleet_halt);
            CloseHandle(w->pipe_read);
            w->pipe_read = NULL;
            break;
        }
        ingest_worker_bytes(w, buf, (size_t)got, sup_token, now_ms, out_fleet_halt);
    }
}

#else /* POSIX */

static bool set_fd_cloexec(int fd) {
    int flags = fcntl(fd, F_GETFD);
    if (flags < 0) return false;
    return fcntl(fd, F_SETFD, flags | FD_CLOEXEC) == 0;
}

static bool set_fd_nonblock(int fd) {
    int flags = fcntl(fd, F_GETFL);
    if (flags < 0) return false;
    return fcntl(fd, F_SETFL, flags | O_NONBLOCK) == 0;
}

static bool spawn_worker_posix(sup_worker_t *w, const char *self_exe) {
    int pfd[2];
    if (pipe(pfd) != 0) return false;
    (void)set_fd_cloexec(pfd[0]);
    (void)set_fd_cloexec(pfd[1]);

    posix_spawn_file_actions_t fa;
    if (posix_spawn_file_actions_init(&fa) != 0) {
        close(pfd[0]);
        close(pfd[1]);
        return false;
    }

    posix_spawnattr_t attr;
    if (posix_spawnattr_init(&attr) != 0) {
        posix_spawn_file_actions_destroy(&fa);
        close(pfd[0]);
        close(pfd[1]);
        return false;
    }

    bool setup_ok =
        (posix_spawn_file_actions_adddup2(&fa, pfd[1], STDOUT_FILENO) == 0) &&
        (posix_spawn_file_actions_adddup2(&fa, pfd[1], STDERR_FILENO) == 0);
    if (setup_ok && pfd[0] > STDERR_FILENO) {
        setup_ok = (posix_spawn_file_actions_addclose(&fa, pfd[0]) == 0);
    }
    if (setup_ok && pfd[1] > STDERR_FILENO) {
        setup_ok = (posix_spawn_file_actions_addclose(&fa, pfd[1]) == 0);
    }

    sigset_t def_sigs, empty_mask;
    sigemptyset(&def_sigs);
    sigaddset(&def_sigs, SIGINT);
    sigaddset(&def_sigs, SIGTERM);
    sigaddset(&def_sigs, SIGPIPE);
    sigemptyset(&empty_mask);
    if (setup_ok) {
        setup_ok =
            (posix_spawnattr_setsigdefault(&attr, &def_sigs) == 0) &&
            (posix_spawnattr_setsigmask(&attr, &empty_mask) == 0) &&
            (posix_spawnattr_setflags(&attr, POSIX_SPAWN_SETSIGDEF | POSIX_SPAWN_SETSIGMASK) == 0);
    }

    pid_t pid = -1;
    int spawn_rc = setup_ok
        ? posix_spawn(&pid, self_exe, &fa, &attr, w->child_argv, environ)
        : EINVAL;

    posix_spawnattr_destroy(&attr);
    posix_spawn_file_actions_destroy(&fa);
    close(pfd[1]);

    if (spawn_rc != 0 || pid <= 0) {
        close(pfd[0]);
        fprintf(stderr, "[supervisor] posix_spawn(\"%s\") failed: %s\n",
                self_exe, strerror(spawn_rc));
        return false;
    }

    (void)set_fd_nonblock(pfd[0]);

    w->pid      = pid;
    w->pipe_fd  = pfd[0];
    w->state    = SUP_W_RUNNING;
    w->line_len = 0u;
    memset(&w->metric, 0, sizeof(w->metric));
    printf("[supervisor] Started [%s] pid=%ld (device=%d, PCI=%s, ckpt=%s)\n",
           w->tag, (long)w->pid, (int)w->dev.device_index,
           w->dev.pci_bus_id, w->ckpt_path);
    fflush(stdout);
    return true;
}

static void drain_worker_pipe_posix(
    sup_worker_t *w,
    const char *sup_token,
    uint64_t now_ms,
    bool *out_fleet_halt
) {
    if (w->pipe_fd < 0) return;
    char buf[4096];
    for (;;) {
        ssize_t n = read(w->pipe_fd, buf, sizeof(buf));
        if (n > 0) {
            ingest_worker_bytes(w, buf, (size_t)n, sup_token, now_ms, out_fleet_halt);
        } else if (n == 0) {
            flush_worker_line_buf(w, sup_token, now_ms, out_fleet_halt);
            close(w->pipe_fd);
            w->pipe_fd = -1;
            break;
        } else {
            if (errno == EINTR) continue;
            if (errno == EAGAIN || errno == EWOULDBLOCK) break;
            flush_worker_line_buf(w, sup_token, now_ms, out_fleet_halt);
            close(w->pipe_fd);
            w->pipe_fd = -1;
            break;
        }
    }
}

#endif /* _WIN32 vs POSIX */

static void handle_worker_exit(
    sup_worker_t *w,
    int exit_code,
    int term_sig,
    bool shutting_down,
    bool one_shot_mode,
    uint64_t now_ms
) {
    w->last_exit_code = exit_code;
    if (shutting_down) {
        w->state = (exit_code == 0 && term_sig == 0) ? SUP_W_EXITED_OK : SUP_W_FAILED;
        printf("[supervisor] [%s] Exited during shutdown (code=%d, sig=%d).\n",
               w->tag, exit_code, term_sig);
        fflush(stdout);
        return;
    }

    if (one_shot_mode) {
        w->state = (exit_code == 0 && term_sig == 0) ? SUP_W_EXITED_OK : SUP_W_FAILED;
        if (w->state == SUP_W_EXITED_OK) {
            printf("[supervisor] [%s] Completed cleanly (exit 0).\n", w->tag);
        } else {
            fprintf(stderr, "[supervisor] [%s] Failed (code=%d, sig=%d).\n",
                    w->tag, exit_code, term_sig);
        }
        fflush(stdout);
        fflush(stderr);
        return;
    }

    /* Continuous mode (live pool or --dry-run) */
    if (exit_code == 0 && term_sig == 0) {
        w->state = SUP_W_EXITED_OK;
        printf("[supervisor] [%s] Exited cleanly (code 0).\n", w->tag);
        fflush(stdout);
        return;
    }

    if (exit_code == 2 && term_sig == 0) {
        w->state = SUP_W_FAILED;
        fprintf(stderr,
                "[supervisor] [%s] Fatal config/lock error (exit code 2) — will NOT auto-restart.\n",
                w->tag);
        fflush(stderr);
        return;
    }

    uint64_t delay_ms = 0ULL;
    if (kng_sup_backoff_record_crash(&w->backoff, now_ms, &delay_ms)) {
        w->state           = SUP_W_RESTART_WAIT;
        w->next_restart_ms = now_ms + delay_ms;
        fprintf(stderr,
                "[supervisor] [%s] Worker died (code=%d, sig=%d) — restarting ONLY this GPU in %.0fs "
                "(crash %u/%u in 10m window; sibling GPUs unaffected).\n",
                w->tag, exit_code, term_sig, (double)delay_ms / 1000.0,
                w->backoff.count, KNG_SUP_MAX_RESTARTS_WINDOW);
    } else {
        w->state = SUP_W_FAILED;
        fprintf(stderr,
                "[supervisor] [%s] Exceeded %u restarts in 10m window — marking GPU permanently FAILED.\n",
                w->tag, KNG_SUP_MAX_RESTARTS_WINDOW);
    }
    fflush(stderr);
}

static void sup_build_tui_snapshot(
    const kng_sup_config_t *cfg,
    const sup_worker_t *workers,
    int num_workers,
    kng_tui_snapshot_t *out
) {
    memset(out, 0, sizeof(*out));
    snprintf(out->version, sizeof(out->version), "%s", KNG_NATIVE_CLIENT_VERSION);
    snprintf(out->puzzle_label, sizeof(out->puzzle_label), "Puzzle #140 (%s)", KNG_EPOCH);

    const char *eng = (cfg->engine_name && cfg->engine_name[0]) ? cfg->engine_name : "gpu";
    for (size_t i = 0u; eng[i] && i + 1u < sizeof(out->backend); ++i) {
        out->backend[i] = (char)toupper((unsigned char)eng[i]);
    }
    snprintf(out->pool_endpoint, sizeof(out->pool_endpoint), "%s",
             cfg->dry_run ? "DRY-RUN" : (cfg->pool_url ? cfg->pool_url : KNG_DEFAULT_POOL_URL));
    snprintf(out->payout_addr, sizeof(out->payout_addr), "%s",
             cfg->owner_norm ? cfg->owner_norm : "");
    out->is_demo_addr = (cfg->owner_norm && strcmp(cfg->owner_norm, KNG_DEMO_BTC_ADDRESS) == 0);
    snprintf(out->profile_label, sizeof(out->profile_label), "%s",
             (cfg->profile_label && cfg->profile_label[0]) ? cfg->profile_label : "balanced");

    double total_gops = 0.0;
    double total_pwr  = 0.0;
    bool any_pwr      = false;
    uint64_t total_steps = 0ULL;
    uint64_t total_dps   = 0ULL;
    uint64_t total_udps  = 0ULL;

    int count = (num_workers > (int)KNG_TUI_MAX_GPUS) ? (int)KNG_TUI_MAX_GPUS : num_workers;
    out->gpu_count = (count > 0) ? (size_t)count : 0u;

    for (int i = 0; i < count; ++i) {
        const sup_worker_t *w = &workers[i];
        kng_tui_gpu_row_t *g = &out->gpus[i];
        g->id = w->dev.device_index;
        snprintf(g->name, sizeof(g->name), "%s", w->dev.name[0] ? w->dev.name : w->short_name);
        g->temp_c   = -1;
        g->fan_pct  = -1;
        g->power_w  = -1.0;
        g->duty_pct = -1.0;
        g->slice_ms = -1.0;

        if (w->state == SUP_W_RUNNING && w->metric.valid) {
            g->gops      = w->metric.gops;
            g->duty_pct  = w->metric.duty_pct;
            g->slice_ms  = w->metric.slice_ms;
            g->temp_c    = w->metric.temp_c;
            g->fan_pct   = w->metric.fan_pct;
            g->power_w   = w->metric.power_w;
            g->full_dps  = w->metric.full_dps;
            g->micro_dps = w->metric.micro_dps;
            g->steps     = w->metric.total_steps;
            snprintf(g->state, sizeof(g->state), "%s",
                     w->metric.state[0] ? w->metric.state : "running");
            total_gops += (w->metric.gops > 0.0) ? w->metric.gops : 0.0;
            if (w->metric.power_w >= 0.0 && w->metric.power_w < 100000.0) {
                total_pwr += w->metric.power_w;
                any_pwr = true;
            }
            total_steps += w->metric.total_steps;
            total_dps   += w->metric.full_dps;
            total_udps  += w->metric.micro_dps;
        } else if (w->state == SUP_W_RUNNING) {
            snprintf(g->state, sizeof(g->state), "starting");
        } else if (w->state == SUP_W_RESTART_WAIT) {
            snprintf(g->state, sizeof(g->state), "restarting");
        } else if (w->state == SUP_W_FAILED) {
            snprintf(g->state, sizeof(g->state), "failed");
        } else {
            snprintf(g->state, sizeof(g->state), "done");
            if (w->metric.valid) {
                g->full_dps  = w->metric.full_dps;
                g->micro_dps = w->metric.micro_dps;
                g->steps     = w->metric.total_steps;
                total_steps += w->metric.total_steps;
                total_dps   += w->metric.full_dps;
                total_udps  += w->metric.micro_dps;
            }
        }
    }

    out->total_gops      = total_gops;
    out->total_power_w   = any_pwr ? total_pwr : -1.0;
    out->total_steps     = total_steps;
    out->total_full_dps  = total_dps;
    out->total_micro_dps = total_udps;
}

int kng_supervisor_run(
    int argc,
    char **argv,
    const kng_sup_config_t *cfg,
    const kng_gpu_vtable_t *vt
) {
    if (!cfg || !vt || !cfg->devices_spec) return 2;

    if (cfg->checkpoint_dir && cfg->checkpoint_dir[0]) {
        if (!kng_sup_ensure_dir(cfg->checkpoint_dir)) {
            fprintf(stderr, "[supervisor] ERROR: Cannot create/access --checkpoint-dir \"%s\".\n",
                    cfg->checkpoint_dir);
            return 2;
        }
    }

    kng_gpu_device_info_t all_devs[KNG_SUP_MAX_WORKERS];
    int all_count = vt->list_devices(all_devs, KNG_SUP_MAX_WORKERS);
    if (all_count <= 0) {
        fprintf(stderr, "[supervisor] ERROR: No '%s' GPUs detected for --devices \"%s\".\n",
                vt->engine_name, cfg->devices_spec);
        return 2;
    }

    int selected[KNG_SUP_MAX_WORKERS];
    char err_buf[256];
    int num_workers = kng_sup_parse_devices_spec(
        cfg->devices_spec, all_devs, all_count, selected, KNG_SUP_MAX_WORKERS,
        err_buf, sizeof(err_buf));
    if (num_workers <= 0) {
        fprintf(stderr, "[supervisor] ERROR: %s\n", err_buf[0] ? err_buf : "Invalid --devices spec");
        return 2;
    }

    char self_exe[4096];
    resolve_self_exe((argc > 0) ? argv[0] : "btcroo-native", self_exe, sizeof(self_exe));

    printf("[supervisor] BTCroo Native Client v%s — managing %d '%s' GPU worker(s)\n",
           KNG_NATIVE_CLIENT_VERSION, num_workers, vt->engine_name);
    fflush(stdout);

    /* Centralized version check (runs ONCE in supervisor, suppressed in children via --no-update-check) */
    kng_pool_client_t sup_pool;
    bool version_check_enabled = (!cfg->dry_run && !cfg->offline_bench &&
                                  !cfg->gpu_verify && !cfg->no_update_check);
    uint64_t last_ver_check_ms = kng_monotonic_ms();
    uint64_t last_notice_ms    = 0ULL;
    if (version_check_enabled) {
        if (kng_pool_init_with_opts(&sup_pool, cfg->pool_url, cfg->owner_norm,
                                    cfg->engine_name, "", false, cfg->allow_insecure_http)) {
            if (kng_pool_check_client_version(&sup_pool) &&
                (sup_pool.version_info.update_available || sup_pool.version_info.below_minimum)) {
                kng_sup_print_update_notice(&sup_pool.version_info);
                last_notice_ms = last_ver_check_ms;
            }
        } else {
            version_check_enabled = false;
        }
    }

    sup_worker_t workers[KNG_SUP_MAX_WORKERS];
    memset(workers, 0, sizeof(workers));
    for (int i = 0; i < num_workers; ++i) {
        sup_worker_t *w = &workers[i];
        w->dev = all_devs[selected[i]];
        kng_sup_short_gpu_name(w->short_name, sizeof(w->short_name), w->dev.name);
        snprintf(w->tag, sizeof(w->tag), "gpu%d:%s", (int)w->dev.device_index, w->short_name);
#if !defined(_WIN32)
        w->pid     = -1;
        w->pipe_fd = -1;
#endif
        if (!kng_sup_derive_per_gpu_path(w->ckpt_path, sizeof(w->ckpt_path),
                                         cfg->checkpoint_dir, cfg->checkpoint_path,
                                         "checkpoint", ".bin",
                                         w->dev.pci_bus_id, w->dev.device_index) ||
            !kng_sup_derive_per_gpu_path(w->receipts_path, sizeof(w->receipts_path),
                                         cfg->checkpoint_dir, cfg->receipts_path,
                                         "receipts", ".jsonl",
                                         w->dev.pci_bus_id, w->dev.device_index) ||
            !build_child_argv(w, self_exe, argc, argv, cfg)) {
            fprintf(stderr, "[supervisor] ERROR: Failed to prepare child config for [%s].\n", w->tag);
            for (int j = 0; j <= i; ++j) free_child_argv(&workers[j]);
            return 2;
        }
    }

    char sup_token[33];
    generate_sup_token_hex(sup_token);
#if defined(_WIN32)
    (void)SetEnvironmentVariableA(KNG_SUP_TOKEN_ENV, sup_token);
#else
    (void)setenv(KNG_SUP_TOKEN_ENV, sup_token, 1);
#endif

    g_sup_sig_count = 0;
#if defined(_WIN32)
    SetConsoleCtrlHandler(sup_win_ctrl_handler, TRUE);
    HANDLE job = CreateJobObjectA(NULL, NULL);
    if (job) {
        JOBOBJECT_EXTENDED_LIMIT_INFORMATION jeli;
        memset(&jeli, 0, sizeof(jeli));
        jeli.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        SetInformationJobObject(job, JobObjectExtendedLimitInformation, &jeli, sizeof(jeli));
    }
#else
    struct sigaction sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_handler = sup_posix_sig_handler;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = 0; /* No SA_RESTART so poll() wakes promptly on SIGINT/SIGTERM */
    sigaction(SIGINT, &sa, NULL);
    sigaction(SIGTERM, &sa, NULL);
    signal(SIGPIPE, SIG_IGN);
#endif

    for (int i = 0; i < num_workers; ++i) {
#if defined(_WIN32)
        if (!spawn_worker_win(&workers[i], job)) {
            workers[i].state = SUP_W_FAILED;
            fprintf(stderr, "[supervisor] ERROR: Failed to spawn child for [%s].\n", workers[i].tag);
        }
#else
        if (!spawn_worker_posix(&workers[i], self_exe)) {
            workers[i].state = SUP_W_FAILED;
            fprintf(stderr, "[supervisor] ERROR: Failed to spawn child for [%s].\n", workers[i].tag);
        }
#endif
        /* Strip --reset-checkpoint after initial launch so auto-restart never wipes saved trails! */
        kng_sup_strip_arg_flag(workers[i].child_argv, &workers[i].child_argc, "--reset-checkpoint");
    }

    const bool one_shot_mode = (cfg->offline_bench || cfg->gpu_verify);
    bool fleet_halt_requested = false;
    int shutdown_stage = 0; /* 0=none, 1=SIGINT sent, 2=SIGTERM sent, 3=SIGKILL sent */
    uint64_t shutdown_stage_ms = 0ULL;
    uint64_t last_summary_ms = kng_monotonic_ms();
    uint64_t sup_start_ms    = last_summary_ms;
    uint64_t last_tui_ms     = 0ULL;

    kng_tui_t *tui = NULL;
    if (kng_tui_should_enable(cfg->force_tui, cfg->no_tui, false, !one_shot_mode)) {
        tui = kng_tui_create(&g_sup_sig_count);
        if (tui) {
            kng_tui_snapshot_t init_snap;
            sup_build_tui_snapshot(cfg, workers, num_workers, &init_snap);
            if (!kng_tui_start(tui, &init_snap, sup_start_ms)) {
                kng_tui_destroy(tui);
                tui = NULL;
            } else {
                kng_tui_logf(tui, KNG_TUI_LOG_INFO, "init",
                             "BTCroo Native Client v%s — managing %d '%s' GPU worker(s)",
                             KNG_NATIVE_CLIENT_VERSION, num_workers, vt->engine_name);
            }
        }
    }

    for (;;) {
        uint64_t now_ms = kng_monotonic_ms();

        /* 1. Check signal / fleet-halt shutdown escalation */
        bool want_shutdown = (g_sup_sig_count >= 1) || fleet_halt_requested;
        if (g_sup_sig_count >= 2 && shutdown_stage < 3) {
            fprintf(stderr, "[supervisor] Second signal received — forcing immediate SIGKILL on children!\n");
            fflush(stderr);
            for (int i = 0; i < num_workers; ++i) {
                if (workers[i].state == SUP_W_RUNNING) {
#if defined(_WIN32)
                    if (workers[i].proc_handle) TerminateProcess(workers[i].proc_handle, 137);
#else
                    if (workers[i].pid > 0) kill(workers[i].pid, SIGKILL);
#endif
                } else if (workers[i].state == SUP_W_RESTART_WAIT) {
                    workers[i].state = SUP_W_EXITED_OK;
                }
            }
            shutdown_stage = 3;
            shutdown_stage_ms = now_ms;
        } else if (want_shutdown && shutdown_stage == 0) {
            printf("[supervisor] Graceful shutdown initiated — forwarding SIGINT to active GPU worker(s)...\n");
            fflush(stdout);
            for (int i = 0; i < num_workers; ++i) {
                if (workers[i].state == SUP_W_RUNNING) {
#if defined(_WIN32)
                    if (workers[i].pid != 0u) {
                        (void)GenerateConsoleCtrlEvent(CTRL_BREAK_EVENT, workers[i].pid);
                    }
#else
                    if (workers[i].pid > 0) kill(workers[i].pid, SIGINT);
#endif
                } else if (workers[i].state == SUP_W_RESTART_WAIT) {
                    workers[i].state = SUP_W_EXITED_OK;
                }
            }
            shutdown_stage = 1;
            shutdown_stage_ms = now_ms;
        } else if (shutdown_stage == 1 && (now_ms - shutdown_stage_ms >= 45000ULL)) {
            fprintf(stderr, "[supervisor] Shutdown timeout (45s) — escalating to SIGTERM.\n");
            fflush(stderr);
            for (int i = 0; i < num_workers; ++i) {
                if (workers[i].state == SUP_W_RUNNING) {
#if defined(_WIN32)
                    if (workers[i].proc_handle) TerminateProcess(workers[i].proc_handle, 143);
#else
                    if (workers[i].pid > 0) kill(workers[i].pid, SIGTERM);
#endif
                }
            }
            shutdown_stage = 2;
            shutdown_stage_ms = now_ms;
        } else if (shutdown_stage == 2 && (now_ms - shutdown_stage_ms >= 5000ULL)) {
            fprintf(stderr, "[supervisor] SIGTERM timeout (5s) — escalating to SIGKILL.\n");
            fflush(stderr);
            for (int i = 0; i < num_workers; ++i) {
                if (workers[i].state == SUP_W_RUNNING) {
#if defined(_WIN32)
                    if (workers[i].proc_handle) TerminateProcess(workers[i].proc_handle, 137);
#else
                    if (workers[i].pid > 0) kill(workers[i].pid, SIGKILL);
#endif
                }
            }
            shutdown_stage = 3;
            shutdown_stage_ms = now_ms;
        }

        /* 2. Multiplex child pipes + reap exited children */
#if defined(_WIN32)
        for (int i = 0; i < num_workers; ++i) {
            if (workers[i].pipe_read) {
                drain_worker_pipe_win(&workers[i], sup_token, now_ms, &fleet_halt_requested);
            }
            if (workers[i].state == SUP_W_RUNNING && workers[i].proc_handle) {
                if (WaitForSingleObject(workers[i].proc_handle, 0) == WAIT_OBJECT_0) {
                    DWORD code = 1;
                    GetExitCodeProcess(workers[i].proc_handle, &code);
                    drain_worker_pipe_win(&workers[i], sup_token, now_ms, &fleet_halt_requested);
                    flush_worker_line_buf(&workers[i], sup_token, now_ms, &fleet_halt_requested);
                    if (workers[i].pipe_read) {
                        CloseHandle(workers[i].pipe_read);
                        workers[i].pipe_read = NULL;
                    }
                    CloseHandle(workers[i].proc_handle);
                    workers[i].proc_handle = NULL;
                    workers[i].pid         = 0u;
                    handle_worker_exit(&workers[i], (int)code, 0,
                                       (shutdown_stage > 0 || fleet_halt_requested),
                                       one_shot_mode, now_ms);
                }
            }
        }
        kng_sleep_ms(100u);
#else
        struct pollfd pfds[KNG_SUP_MAX_WORKERS];
        int pfd_map[KNG_SUP_MAX_WORKERS];
        nfds_t nfds = 0;
        for (int i = 0; i < num_workers; ++i) {
            if (workers[i].pipe_fd >= 0) {
                pfds[nfds].fd      = workers[i].pipe_fd;
                pfds[nfds].events  = POLLIN;
                pfds[nfds].revents = 0;
                pfd_map[nfds]      = i;
                nfds++;
            }
        }
        if (nfds > 0) {
            int pr = poll(pfds, nfds, 200);
            now_ms = kng_monotonic_ms();
            if (pr > 0) {
                for (nfds_t k = 0; k < nfds; ++k) {
                    if (pfds[k].revents & (POLLIN | POLLHUP | POLLERR)) {
                        drain_worker_pipe_posix(&workers[pfd_map[k]], sup_token, now_ms, &fleet_halt_requested);
                    }
                }
            }
        } else {
            kng_sleep_ms(100u);
            now_ms = kng_monotonic_ms();
        }

        for (;;) {
            int status = 0;
            pid_t pid = waitpid(-1, &status, WNOHANG);
            if (pid <= 0) break;
            for (int i = 0; i < num_workers; ++i) {
                if (workers[i].state == SUP_W_RUNNING && workers[i].pid == pid) {
                    drain_worker_pipe_posix(&workers[i], sup_token, now_ms, &fleet_halt_requested);
                    flush_worker_line_buf(&workers[i], sup_token, now_ms, &fleet_halt_requested);
                    if (workers[i].pipe_fd >= 0) {
                        close(workers[i].pipe_fd);
                        workers[i].pipe_fd = -1;
                    }
                    workers[i].pid = -1;
                    int exit_code = WIFEXITED(status) ? WEXITSTATUS(status) : 1;
                    int term_sig  = WIFSIGNALED(status) ? WTERMSIG(status) : 0;
                    handle_worker_exit(&workers[i], exit_code, term_sig,
                                       (shutdown_stage > 0 || fleet_halt_requested),
                                       one_shot_mode, now_ms);
                    break;
                }
            }
        }
#endif

        now_ms = kng_monotonic_ms();

        /* 3. Launch any workers whose restart backoff timer expired */
        if (shutdown_stage == 0 && !fleet_halt_requested && !one_shot_mode) {
            for (int i = 0; i < num_workers; ++i) {
                if (workers[i].state == SUP_W_RESTART_WAIT && now_ms >= workers[i].next_restart_ms) {
#if defined(_WIN32)
                    if (!spawn_worker_win(&workers[i], job)) {
                        workers[i].state = SUP_W_FAILED;
                    }
#else
                    if (!spawn_worker_posix(&workers[i], self_exe)) {
                        workers[i].state = SUP_W_FAILED;
                    }
#endif
                }
            }
        }

        /* 4. Periodic 1s TUI refresh, 30s aggregated [rig-summary], & hourly version check */
        if (tui && (last_tui_ms == 0ULL || (now_ms - last_tui_ms >= 500ULL))) {
            kng_tui_snapshot_t snap;
            sup_build_tui_snapshot(cfg, workers, num_workers, &snap);
            kng_tui_update_snapshot(tui, &snap);
            last_tui_ms = now_ms;
        }
        if (shutdown_stage == 0 && !cfg->gpu_verify && !tui &&
            (now_ms - last_summary_ms >= KNG_SUP_SUMMARY_INTERVAL_MS)) {
            print_rig_summary(workers, num_workers);
            last_summary_ms = now_ms;
        }

        if (shutdown_stage == 0 && version_check_enabled) {
            if (now_ms - last_ver_check_ms >= (uint64_t)KNG_VERSION_CHECK_INTERVAL_SEC * 1000ULL) {
                (void)kng_pool_check_client_version(&sup_pool);
                last_ver_check_ms = now_ms;
            }
            if (sup_pool.version_info.available &&
                (sup_pool.version_info.update_available || sup_pool.version_info.below_minimum)) {
                uint64_t notice_interval_ms = sup_pool.version_info.below_minimum
                    ? 300000ULL
                    : ((uint64_t)KNG_UPDATE_NOTICE_INTERVAL_SEC * 1000ULL);
                if (last_notice_ms == 0ULL || (now_ms - last_notice_ms >= notice_interval_ms)) {
                    kng_sup_print_update_notice(&sup_pool.version_info);
                    last_notice_ms = now_ms;
                }
            }
        }

        /* 5. Check exit condition: no running children and (shutting down or no pending restarts) */
        int n_running = 0, n_restarting = 0;
        for (int i = 0; i < num_workers; ++i) {
            if (workers[i].state == SUP_W_RUNNING) n_running++;
            else if (workers[i].state == SUP_W_RESTART_WAIT) n_restarting++;
        }
        if (n_running == 0 && (shutdown_stage > 0 || fleet_halt_requested || n_restarting == 0)) {
            break;
        }
    }

    int n_ok = 0, n_failed = 0;
    for (int i = 0; i < num_workers; ++i) {
        if (workers[i].state == SUP_W_EXITED_OK) n_ok++;
        else if (workers[i].state == SUP_W_FAILED) n_failed++;
#if defined(_WIN32)
        if (workers[i].pipe_read) CloseHandle(workers[i].pipe_read);
        if (workers[i].proc_handle) CloseHandle(workers[i].proc_handle);
#else
        if (workers[i].pipe_fd >= 0) close(workers[i].pipe_fd);
#endif
        free_child_argv(&workers[i]);
    }
#if defined(_WIN32)
    if (job) CloseHandle(job);
#endif

    if (tui) {
        kng_tui_stop(tui, n_failed > 0);
        kng_tui_destroy(tui);
        tui = NULL;
    }

    if (one_shot_mode) {
        if (n_failed == 0 && n_ok == num_workers) {
            printf("[supervisor] All %d GPU worker(s) passed/completed cleanly.\n", num_workers);
            return 0;
        }
        fprintf(stderr, "[supervisor] %d/%d GPU worker(s) failed.\n", n_failed, num_workers);
        return 1;
    }

    if (n_failed == num_workers && shutdown_stage == 0 && !fleet_halt_requested) {
        fprintf(stderr, "[supervisor] All %d GPU worker(s) permanently failed — exiting.\n", num_workers);
        return 1;
    }
    printf("[supervisor] Clean shutdown complete (%d/%d worker(s) exited cleanly).\n",
           n_ok, num_workers);
    return 0;
}
