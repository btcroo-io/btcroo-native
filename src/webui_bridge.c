#if defined(__APPLE__)
#  ifndef _DARWIN_C_SOURCE
#    define _DARWIN_C_SOURCE
#  endif
#elif !defined(_WIN32)
#  ifndef _POSIX_C_SOURCE
#    define _POSIX_C_SOURCE 200809L
#  endif
#endif

#include "webui_bridge.h"
#include "safety_watchdog.h"

#include <ctype.h>
#include <errno.h>
#include <inttypes.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <winsock2.h>
#  include <ws2tcpip.h>
#  include <windows.h>
#  include <direct.h>
#  include <io.h>
#  include <process.h>
#  include <shellapi.h>
#  include <sys/stat.h>
#  ifndef __MINGW32__
     /* SystemFunction036 (RtlGenRandom) exported by advapi32.dll */
     BOOLEAN NTAPI SystemFunction036(PVOID RandomBuffer, ULONG RandomBufferLength);
#  endif
typedef SOCKET br_sock_t;
#  define BR_INVALID_SOCK INVALID_SOCKET
#  define br_sock_valid(s) ((s) != INVALID_SOCKET)
static inline void br_sock_close(br_sock_t s) { if (s != INVALID_SOCKET) closesocket(s); }
static inline bool br_sock_is_eintr(void) { return WSAGetLastError() == WSAEINTR; }
static inline bool br_sock_is_wouldblock(void) {
    int e = WSAGetLastError();
    return e == WSAEWOULDBLOCK || e == WSAEINTR;
}
typedef SRWLOCK br_mutex_t;
static inline void br_mutex_init(br_mutex_t *m)    { InitializeSRWLock(m); }
static inline void br_mutex_destroy(br_mutex_t *m) { (void)m; }
static inline void br_mutex_lock(br_mutex_t *m)    { AcquireSRWLockExclusive(m); }
static inline void br_mutex_unlock(br_mutex_t *m)  { ReleaseSRWLockExclusive(m); }
typedef HANDLE br_thread_t;
#  define BR_THREAD_RET unsigned __stdcall
#  define BR_THREAD_RET_VAL 0u
#else /* POSIX (macOS & Linux) */
#  include <arpa/inet.h>
#  include <fcntl.h>
#  include <netinet/in.h>
#  include <netinet/tcp.h>
#  include <poll.h>
#  include <pthread.h>
#  include <signal.h>
#  include <spawn.h>
#  include <sys/socket.h>
#  include <sys/stat.h>
#  include <sys/time.h>
#  include <sys/types.h>
#  include <time.h>
#  include <unistd.h>
extern char **environ;
#  ifndef MSG_NOSIGNAL
#    define MSG_NOSIGNAL 0
#  endif
typedef int br_sock_t;
#  define BR_INVALID_SOCK (-1)
#  define br_sock_valid(s) ((s) >= 0)
static inline void br_sock_close(br_sock_t s) { if (s >= 0) close(s); }
static inline bool br_sock_is_eintr(void) { return errno == EINTR; }
static inline bool br_sock_is_wouldblock(void) { return errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR; }
typedef pthread_mutex_t br_mutex_t;
static inline void br_mutex_init(br_mutex_t *m)    { pthread_mutex_init(m, NULL); }
static inline void br_mutex_destroy(br_mutex_t *m) { pthread_mutex_destroy(m); }
static inline void br_mutex_lock(br_mutex_t *m)    { pthread_mutex_lock(m); }
static inline void br_mutex_unlock(br_mutex_t *m)  { pthread_mutex_unlock(m); }
typedef pthread_t br_thread_t;
#  define BR_THREAD_RET void *
#  define BR_THREAD_RET_VAL NULL
#endif

static inline void br_sock_set_timeouts(br_sock_t s, uint32_t rcv_ms, uint32_t snd_ms) {
#if defined(_WIN32)
    if (rcv_ms > 0u) {
        DWORD tv = (DWORD)rcv_ms;
        (void)setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, (const char *)&tv, (int)sizeof(tv));
    }
    if (snd_ms > 0u) {
        DWORD tv = (DWORD)snd_ms;
        (void)setsockopt(s, SOL_SOCKET, SO_SNDTIMEO, (const char *)&tv, (int)sizeof(tv));
    }
#else
    if (rcv_ms > 0u) {
        struct timeval tv;
        tv.tv_sec = (time_t)(rcv_ms / 1000u);
        tv.tv_usec = (suseconds_t)((rcv_ms % 1000u) * 1000u);
        (void)setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    }
    if (snd_ms > 0u) {
        struct timeval tv;
        tv.tv_sec = (time_t)(snd_ms / 1000u);
        tv.tv_usec = (suseconds_t)((snd_ms % 1000u) * 1000u);
        (void)setsockopt(s, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
    }
#endif
}

static inline void br_sock_set_int_opt(br_sock_t s, int level, int optname, int val) {
#if defined(_WIN32)
    (void)setsockopt(s, level, optname, (const char *)&val, (int)sizeof(val));
#else
    (void)setsockopt(s, level, optname, &val, sizeof(val));
#endif
}

static inline int br_recv_chunk(br_sock_t fd, char *buf, size_t cap, int flags) {
#if defined(_WIN32)
    int n = (cap > (size_t)INT_MAX) ? INT_MAX : (int)cap;
    return recv(fd, buf, n, flags);
#else
    ssize_t r = recv(fd, buf, cap, flags);
    if (r < 0) return -1;
    return (r > (ssize_t)INT_MAX) ? INT_MAX : (int)r;
#endif
}

#define KNG_BRIDGE_MAX_HEADER_BYTES  16384u
#define KNG_BRIDGE_MAX_PENDING_DPS   512u
#define KNG_BRIDGE_SSE_FLUSH_MS      250ULL
#define KNG_BRIDGE_SSE_PING_MS       2000ULL
#define KNG_BRIDGE_CKPT_COOLDOWN_MS  30000ULL

/* ============================================================================
 * Pure Utilities: PRNG, Hex, Constant-Time Auth, Host/Origin Guards
 * ============================================================================ */

static uint64_t br_splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

static size_t br_strnlen(const char *s, size_t max_len) {
    if (!s) return 0u;
    size_t n = 0u;
    while (n < max_len && s[n] != '\0') n++;
    return n;
}

static uint32_t br_fold_hex_lower(unsigned char c, uint32_t *out_is_hex) {
    uint32_t is_dig = (uint32_t)((c >= '0') & (c <= '9'));
    uint32_t is_lo  = (uint32_t)((c >= 'a') & (c <= 'f'));
    uint32_t is_up  = (uint32_t)((c >= 'A') & (c <= 'F'));
    *out_is_hex = is_dig | is_lo | is_up;
    return (uint32_t)c | (is_up * 0x20u);
}

bool kng_bridge_ct_token_eq(const char *expected_64hex, const char *provided) {
    if (!expected_64hex || !provided) return false;
    size_t elen = br_strnlen(expected_64hex, KNG_BRIDGE_TOKEN_HEX_LEN + 1u);
    size_t plen = br_strnlen(provided, KNG_BRIDGE_TOKEN_HEX_LEN + 1u);
    uint32_t diff = (uint32_t)(elen != KNG_BRIDGE_TOKEN_HEX_LEN)
                  | (uint32_t)(plen != KNG_BRIDGE_TOKEN_HEX_LEN);

    for (size_t i = 0u; i < KNG_BRIDGE_TOKEN_HEX_LEN; ++i) {
        unsigned char ec = (i < elen) ? (unsigned char)expected_64hex[i] : 0u;
        unsigned char pc = (i < plen) ? (unsigned char)provided[i] : 0u;
        uint32_t e_ok = 0u, p_ok = 0u;
        uint32_t e_lo = br_fold_hex_lower(ec, &e_ok);
        uint32_t p_lo = br_fold_hex_lower(pc, &p_ok);
        diff |= (e_lo ^ p_lo) | (e_ok ^ 1u) | (p_ok ^ 1u);
    }
    return diff == 0u;
}

static size_t br_trimmed_len(const char *s) {
    if (!s) return 0u;
    size_t n = strlen(s);
    while (n > 0u && (s[n - 1u] == ' ' || s[n - 1u] == '\t' || s[n - 1u] == '\r')) {
        n--;
    }
    return n;
}

bool kng_bridge_validate_host(const char *host_hdr, uint16_t bound_port) {
    if (!host_hdr || bound_port == 0u) return false;
    char expected[32];
    int n = snprintf(expected, sizeof(expected), "127.0.0.1:%u", (unsigned)bound_port);
    if (n <= 0 || (size_t)n >= sizeof(expected)) return false;
    size_t tlen = br_trimmed_len(host_hdr);
    return (tlen == (size_t)n) && (memcmp(host_hdr, expected, (size_t)n) == 0);
}

static bool br_is_valid_port_digits(const char *s, size_t len) {
    if (len == 0u || len > 5u) return false;
    uint32_t val = 0u;
    for (size_t i = 0u; i < len; ++i) {
        if (s[i] < '0' || s[i] > '9') return false;
        val = val * 10u + (uint32_t)(s[i] - '0');
    }
    return (val >= 1u && val <= 65535u);
}

bool kng_bridge_validate_origin(const char *origin_hdr, bool allow_dev_origin, bool require_origin) {
    if (!origin_hdr) return !require_origin;
    size_t len = br_trimmed_len(origin_hdr);
    if (len == 0u) return !require_origin;

    static const char k_prod_a[] = "https://btcroo.io";
    static const char k_prod_b[] = "https://www.btcroo.io";
    if (len == sizeof(k_prod_a) - 1u && memcmp(origin_hdr, k_prod_a, len) == 0) return true;
    if (len == sizeof(k_prod_b) - 1u && memcmp(origin_hdr, k_prod_b, len) == 0) return true;

    if (allow_dev_origin) {
        static const char k_dev_ip[] = "http://127.0.0.1:";
        static const char k_dev_lh[] = "http://localhost:";
        size_t ip_len = sizeof(k_dev_ip) - 1u;
        size_t lh_len = sizeof(k_dev_lh) - 1u;
        if (len > ip_len && memcmp(origin_hdr, k_dev_ip, ip_len) == 0) {
            return br_is_valid_port_digits(origin_hdr + ip_len, len - ip_len);
        }
        if (len > lh_len && memcmp(origin_hdr, k_dev_lh, lh_len) == 0) {
            return br_is_valid_port_digits(origin_hdr + lh_len, len - lh_len);
        }
    }
    return false;
}

static void br_map_backend_names(
    const char *raw_engine,
    const char **out_backend,
    const char **out_client_engine
) {
    if (raw_engine && strcmp(raw_engine, "metal") == 0) {
        *out_backend = "metal";
        *out_client_engine = "metal";
    } else if (raw_engine && strcmp(raw_engine, "cuda") == 0) {
        *out_backend = "cuda";
        *out_client_engine = "cuda";
    } else if (raw_engine && strcmp(raw_engine, "vulkan") == 0) {
        *out_backend = "vulkan";
        *out_client_engine = "vulkan";
    } else if (raw_engine && strcmp(raw_engine, "hip") == 0) {
        *out_backend = "hip";
        *out_client_engine = "hip";
    } else {
        *out_backend = "cpu";
        *out_client_engine = "worker-fallback";
    }
}

static bool br_species_valid(int32_t sp) {
    return sp == -9 || sp == -3 || sp == -1 || sp == 0 || sp == 1 || sp == 3 || sp == 9;
}

static bool br_read_urandom(uint8_t *out, size_t n) {
#if defined(_WIN32)
    if (n == 0u) return true;
    return SystemFunction036(out, (ULONG)n) != FALSE;
#else
    int fd = open("/dev/urandom", O_RDONLY);
    if (fd < 0) return false;
    size_t got = 0u;
    while (got < n) {
        ssize_t r = read(fd, out + got, n - got);
        if (r < 0) {
            if (errno == EINTR) continue;
            close(fd);
            return false;
        }
        if (r == 0) {
            close(fd);
            return false;
        }
        got += (size_t)r;
    }
    close(fd);
    return true;
#endif
}

static void br_bytes_to_hex_lower(const uint8_t *in, size_t n, char *out) {
    static const char k_hex[] = "0123456789abcdef";
    for (size_t i = 0u; i < n; ++i) {
        out[i * 2u]      = k_hex[(in[i] >> 4) & 0x0fu];
        out[i * 2u + 1u] = k_hex[in[i] & 0x0fu];
    }
    out[n * 2u] = '\0';
}

static bool br_is_valid_64hex(const char *s) {
    if (!s || br_strnlen(s, 65u) != 64u) return false;
    for (size_t i = 0u; i < 64u; ++i) {
        if (!isxdigit((unsigned char)s[i])) return false;
    }
    return true;
}

/* ============================================================================
 * Trail Seeding & Exporting (Canonical Wormhole V2 SoA Format)
 * ============================================================================ */

typedef struct {
    kng_fe256_t wx;
    kng_fe256_t wlam;
    kng_s192_t  s;
    int32_t     species;
    uint32_t    eps_neg;
    uint32_t    i_cur;
    uint32_t    j_next;
    uint64_t    trl_ticks;
} br_seeded_item_t;

static uint64_t br_compute_max_ticks(const kng_puzzle_config_t *puzzle, uint32_t *out_k_br) {
    uint32_t k_br = (puzzle->bit_width > 0u && puzzle->bit_width - 1u <= 48u) ? 8u : 16u;
    if (out_k_br) *out_k_br = k_br;
    double raw = ceil((24.0 * pow(2.0, puzzle->dp_shift)) / (double)k_br);
    if (raw < 2.0) return 2ULL;
    if (raw > (double)UINT64_MAX) return UINT64_MAX;
    return (uint64_t)raw;
}

static bool br_bootstrap_one_trail(
    const kng_tables_t *tables,
    const kng_puzzle_config_t *puzzle,
    const kng_affine_t *gen_g,
    uint32_t k_br,
    uint64_t max_ticks,
    const kng_bridge_trail_t *tr,
    br_seeded_item_t *out
) {
    if (!br_species_valid(tr->species)) return false;
    kng_s192_t s;
    if (!kng_s192_from_signed_hex(&s, tr->s_hex)) return false;

    kng_affine_t s_pt, comb;
    kng_scalar_mul_s192(&s_pt, &s, gen_g);
    if (tr->species == 0) {
        comb = s_pt;
    } else {
        int32_t abs_a = (tr->species < 0) ? -tr->species : tr->species;
        int idx = (abs_a == 1) ? 1 : (abs_a == 3 ? 2 : 3);
        kng_affine_t a_pt = tables->species_pts[idx];
        if (tr->species < 0 && !a_pt.inf) {
            kng_fe_neg(&a_pt.y, &a_pt.y);
        }
        kng_affine_add(&comb, &a_pt, &s_pt);
    }
    if (comb.inf) return false;

    kng_fe256_t wx, wlam;
    uint32_t eps_neg = 0u, i_cur = 0u, j_next = 0u;
    if (!kng_wh_bootstrap_affine(tables->lut_words, &comb.x, &comb.y,
                                 &wx, &wlam, &eps_neg, &i_cur, &j_next)) {
        return false;
    }

    uint64_t trl = tr->steps / (uint64_t)k_br;
    if (max_ticks > 1ULL && trl >= max_ticks) {
        trl = max_ticks - 1ULL;
    }
    (void)puzzle;
    out->wx = wx;
    out->wlam = wlam;
    out->s = s;
    out->species = tr->species;
    out->eps_neg = eps_neg;
    out->i_cur = i_cur;
    out->j_next = j_next;
    out->trl_ticks = trl;
    return true;
}

size_t kng_bridge_seed_trails(
    const kng_tables_t *tables,
    const kng_puzzle_config_t *puzzle,
    const kng_bridge_trail_t *trails,
    size_t trail_count,
    uint64_t rng_seed,
    uint32_t *out_pts_words,
    uint32_t *out_meta_words
) {
    if (!tables || !tables->lut_words || !puzzle || !trails ||
        !out_pts_words || !out_meta_words || trail_count == 0u) {
        return 0u;
    }
    if (trail_count > KNG_BRIDGE_MAX_TRAILS) {
        trail_count = KNG_BRIDGE_MAX_TRAILS;
    }

    br_seeded_item_t *items = (br_seeded_item_t *)calloc(trail_count, sizeof(br_seeded_item_t));
    if (!items) return 0u;

    kng_affine_t gen_g;
    kng_secp_gen_g(&gen_g);
    uint32_t k_br = 16u;
    uint64_t max_ticks = br_compute_max_ticks(puzzle, &k_br);

    size_t valid_n = 0u;
    for (size_t i = 0u; i < trail_count; ++i) {
        if (br_bootstrap_one_trail(tables, puzzle, &gen_g, k_br, max_ticks,
                                   &trails[i], &items[valid_n])) {
            valid_n++;
        }
    }

    if (valid_n == 0u) {
        free(items);
        return 0u;
    }

    /* Pack canonical SoA planes with exact stride = valid_n */
    memset(out_pts_words, 0, valid_n * KNG_WALKER_PTS_WORDS_PER_WALKER * sizeof(uint32_t));
    memset(out_meta_words, 0, valid_n * KNG_WALKER_META_WORDS * sizeof(uint32_t));

    for (size_t idx = 0u; idx < valid_n; ++idx) {
        const br_seeded_item_t *it = &items[idx];
        uint32_t *p0 = out_pts_words + (0u * valid_n + idx) * 4u;
        uint32_t *p1 = out_pts_words + (1u * valid_n + idx) * 4u;
        uint32_t *p2 = out_pts_words + (2u * valid_n + idx) * 4u;
        uint32_t *p3 = out_pts_words + (3u * valid_n + idx) * 4u;
        memcpy(p0, &it->wx.d[0], 16u);
        memcpy(p1, &it->wx.d[4], 16u);
        memcpy(p2, &it->wlam.d[0], 16u);
        memcpy(p3, &it->wlam.d[4], 16u);

        for (uint32_t w = 0u; w < 6u; ++w) {
            out_meta_words[(KNG_META_S0_0 + w) * valid_n + idx] = it->s.w[w];
        }
        uint32_t flags = kng_pack_flags_wh(
            KNG_MODE_NORM, 1u, it->eps_neg, it->species, 0u, it->i_cur, it->j_next, 0u);
        out_meta_words[KNG_META_FLAGS * valid_n + idx] = flags;

        uint64_t st64 = kng_wh_state64(it->wx.d[0], it->wx.d[1], it->j_next, 0u);
        uint32_t st_lo = (uint32_t)st64;
        uint32_t st_hi = (uint32_t)(st64 >> 32);
        out_meta_words[KNG_META_RARE_0 * valid_n + idx] = st_lo;
        out_meta_words[KNG_META_RARE_1 * valid_n + idx] = st_hi;
        out_meta_words[KNG_META_RARE_2 * valid_n + idx] = st_lo;
        out_meta_words[KNG_META_RARE_3 * valid_n + idx] = st_hi;
        out_meta_words[KNG_META_RARE_4 * valid_n + idx] = (1u << 27u);
        out_meta_words[KNG_META_RARE_5 * valid_n + idx] = (uint32_t)it->trl_ticks;
        out_meta_words[KNG_META_RARE_6 * valid_n + idx] = (uint32_t)(it->trl_ticks >> 32);

        uint64_t r64 = br_splitmix64(rng_seed ^ ((uint64_t)idx * 0x9E3779B97F4A7C15ULL + 1ULL));
        if (r64 == 0ULL) r64 = 1ULL;
        out_meta_words[KNG_META_RNG_LO * valid_n + idx] = (uint32_t)r64;
        out_meta_words[KNG_META_RNG_HI * valid_n + idx] = (uint32_t)(r64 >> 32);
    }

    free(items);
    return valid_n;
}

size_t kng_bridge_export_trails(
    const kng_tables_t *tables,
    const kng_puzzle_config_t *puzzle,
    const uint32_t *meta_words,
    uint32_t walker_count,
    kng_bridge_trail_t *out_trails,
    size_t max_out
) {
    if (!tables || !puzzle || !meta_words || !out_trails || walker_count == 0u || max_out == 0u) {
        return 0u;
    }
    uint32_t k_br = (puzzle->bit_width > 0u && puzzle->bit_width - 1u <= 48u) ? 8u : 16u;
    size_t out_n = 0u;
    for (uint32_t i = 0u; i < walker_count && out_n < max_out; ++i) {
        uint32_t flags = meta_words[(size_t)KNG_META_FLAGS * walker_count + i];
        if (kng_flag_mode(flags) == KNG_MODE_DEAD || kng_flag_needs_proj(flags) != 0u) {
            continue;
        }
        kng_s192_t s0, s_cur;
        kng_u128_t dl;
        for (uint32_t w = 0u; w < 6u; ++w) {
            s0.w[w] = meta_words[(size_t)(KNG_META_S0_0 + w) * walker_count + i];
        }
        for (uint32_t w = 0u; w < 4u; ++w) {
            dl.w[w] = meta_words[(size_t)(KNG_META_DL0 + w) * walker_count + i];
        }
        uint32_t eps_neg = kng_flag_eps_neg(flags);
        int32_t a0 = kng_flag_a0(flags);
        int32_t sp_cur = eps_neg ? -a0 : a0;
        if (!br_species_valid(sp_cur)) continue;

        kng_s192_reconstruct(&s_cur, &s0, eps_neg, &dl, tables->meta.L);
        kng_s192_to_signed_hex(out_trails[out_n].s_hex, &s_cur);
        out_trails[out_n].species = sp_cur;
        uint64_t trl = ((uint64_t)meta_words[(size_t)KNG_META_RARE_6 * walker_count + i] << 32)
                     | (uint64_t)meta_words[(size_t)KNG_META_RARE_5 * walker_count + i];
        out_trails[out_n].steps = trl * (uint64_t)k_br + 1ULL;
        out_n++;
    }
    return out_n;
}

/* ============================================================================
 * Token File & State Directory Management
 * ============================================================================ */

static bool br_resolve_state_dir(const kng_bridge_config_t *cfg, char *out_dir, size_t cap) {
    const char *dir = cfg->state_dir_override;
    if (dir && dir[0]) {
        int n = snprintf(out_dir, cap, "%s", dir);
        if (n <= 0 || (size_t)n >= cap) return false;
    } else {
#if defined(_WIN32)
        const char *home = getenv("USERPROFILE");
        if (home && home[0]) {
            int n = snprintf(out_dir, cap, "%s\\.btcroo", home);
            if (n <= 0 || (size_t)n >= cap) return false;
        } else {
            const char *app = getenv("LOCALAPPDATA");
            if (!app || !app[0]) return false;
            int n = snprintf(out_dir, cap, "%s\\btcroo", app);
            if (n <= 0 || (size_t)n >= cap) return false;
        }
#else
        const char *home = getenv("HOME");
        if (!home || !home[0]) return false;
        int n = snprintf(out_dir, cap, "%s/.btcroo", home);
        if (n <= 0 || (size_t)n >= cap) return false;
#endif
    }
#if defined(_WIN32)
    if (_mkdir(out_dir) != 0 && errno != EEXIST) {
        return false;
    }
#else
    if (mkdir(out_dir, 0700) != 0 && errno != EEXIST) {
        return false;
    }
    (void)chmod(out_dir, 0700);
#endif
    return true;
}

static bool br_load_or_create_token(
    const kng_bridge_config_t *cfg,
    const char *state_dir,
    char out_token[KNG_BRIDGE_TOKEN_HEX_LEN + 1u]
) {
    if (cfg->token_override_hex && cfg->token_override_hex[0]) {
        if (!br_is_valid_64hex(cfg->token_override_hex)) return false;
        for (size_t i = 0u; i < KNG_BRIDGE_TOKEN_HEX_LEN; ++i) {
            out_token[i] = (char)tolower((unsigned char)cfg->token_override_hex[i]);
        }
        out_token[KNG_BRIDGE_TOKEN_HEX_LEN] = '\0';
        return true;
    }

    char token_path[512];
#if defined(_WIN32)
    int pn = snprintf(token_path, sizeof(token_path), "%s\\bridge_token", state_dir);
#else
    int pn = snprintf(token_path, sizeof(token_path), "%s/bridge_token", state_dir);
#endif
    if (pn <= 0 || (size_t)pn >= sizeof(token_path)) return false;

#if defined(_WIN32)
    FILE *rfp = fopen(token_path, "rb");
    if (rfp) {
        char buf[128];
        size_t r = fread(buf, 1u, sizeof(buf) - 1u, rfp);
        fclose(rfp);
        if (r >= KNG_BRIDGE_TOKEN_HEX_LEN) {
            size_t len = r;
            while (len > 0u && (buf[len - 1u] == '\n' || buf[len - 1u] == '\r' ||
                                buf[len - 1u] == ' ' || buf[len - 1u] == '\t')) {
                len--;
            }
            buf[len] = '\0';
            if (len == KNG_BRIDGE_TOKEN_HEX_LEN && br_is_valid_64hex(buf)) {
                for (size_t i = 0u; i < KNG_BRIDGE_TOKEN_HEX_LEN; ++i) {
                    out_token[i] = (char)tolower((unsigned char)buf[i]);
                }
                out_token[KNG_BRIDGE_TOKEN_HEX_LEN] = '\0';
                return true;
            }
        }
    }

    uint8_t raw[KNG_BRIDGE_TOKEN_BYTES];
    if (!br_read_urandom(raw, sizeof(raw))) return false;
    br_bytes_to_hex_lower(raw, sizeof(raw), out_token);

    char tmp_path[560];
    int tn = snprintf(tmp_path, sizeof(tmp_path), "%s\\bridge_token.tmp.%lu",
                      state_dir, (unsigned long)GetCurrentProcessId());
    if (tn <= 0 || (size_t)tn >= sizeof(tmp_path)) return false;

    FILE *wfp = fopen(tmp_path, "wb");
    if (!wfp) return false;
    char token_buf[KNG_BRIDGE_TOKEN_HEX_LEN + 2u];
    memcpy(token_buf, out_token, KNG_BRIDGE_TOKEN_HEX_LEN);
    token_buf[KNG_BRIDGE_TOKEN_HEX_LEN] = '\n';
    size_t total = KNG_BRIDGE_TOKEN_HEX_LEN + 1u;
    bool wok = (fwrite(token_buf, 1u, total, wfp) == total) && (fflush(wfp) == 0);
    if (fclose(wfp) != 0) wok = false;
    if (!wok || !MoveFileExA(tmp_path, token_path, MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
        (void)_unlink(tmp_path);
        return false;
    }
    return true;
#else
    int fd = open(token_path, O_RDONLY);
    if (fd >= 0) {
        struct stat st;
        if (fstat(fd, &st) == 0 && S_ISREG(st.st_mode)) {
            if ((st.st_mode & 0077) != 0) {
                (void)fchmod(fd, 0600);
            }
            char buf[128];
            ssize_t r = read(fd, buf, sizeof(buf) - 1u);
            close(fd);
            if (r >= (ssize_t)KNG_BRIDGE_TOKEN_HEX_LEN) {
                size_t len = (size_t)r;
                while (len > 0u && (buf[len - 1u] == '\n' || buf[len - 1u] == '\r' ||
                                    buf[len - 1u] == ' ' || buf[len - 1u] == '\t')) {
                    len--;
                }
                buf[len] = '\0';
                if (len == KNG_BRIDGE_TOKEN_HEX_LEN && br_is_valid_64hex(buf)) {
                    for (size_t i = 0u; i < KNG_BRIDGE_TOKEN_HEX_LEN; ++i) {
                        out_token[i] = (char)tolower((unsigned char)buf[i]);
                    }
                    out_token[KNG_BRIDGE_TOKEN_HEX_LEN] = '\0';
                    return true;
                }
            }
        } else {
            close(fd);
        }
    }

    uint8_t raw[KNG_BRIDGE_TOKEN_BYTES];
    if (!br_read_urandom(raw, sizeof(raw))) return false;
    br_bytes_to_hex_lower(raw, sizeof(raw), out_token);

    char tmp_path[560];
    int tn = snprintf(tmp_path, sizeof(tmp_path), "%s/bridge_token.tmp.%ld",
                      state_dir, (long)getpid());
    if (tn <= 0 || (size_t)tn >= sizeof(tmp_path)) return false;

    (void)unlink(tmp_path);
    int wfd = open(tmp_path, O_WRONLY | O_CREAT | O_EXCL, 0600);
    if (wfd < 0) return false;
    char token_buf[KNG_BRIDGE_TOKEN_HEX_LEN + 2u];
    memcpy(token_buf, out_token, KNG_BRIDGE_TOKEN_HEX_LEN);
    token_buf[KNG_BRIDGE_TOKEN_HEX_LEN] = '\n';
    size_t written = 0u;
    size_t total = KNG_BRIDGE_TOKEN_HEX_LEN + 1u;
    while (written < total) {
        ssize_t w = write(wfd, token_buf + written, total - written);
        if (w < 0) {
            if (errno == EINTR) continue;
            close(wfd);
            (void)unlink(tmp_path);
            return false;
        }
        written += (size_t)w;
    }
    (void)fsync(wfd);
    if (close(wfd) != 0) {
        (void)unlink(tmp_path);
        return false;
    }
    if (rename(tmp_path, token_path) != 0) {
        (void)unlink(tmp_path);
        return false;
    }
    return true;
#endif
}

static void br_spawn_browser(const char *url) {
    if (!url || (strncmp(url, "https://", 8u) != 0 &&
                 strncmp(url, "http://127.0.0.1:", 17u) != 0 &&
                 strncmp(url, "http://localhost:", 17u) != 0)) {
        return;
    }
#if defined(_WIN32)
    (void)ShellExecuteA(NULL, "open", url, NULL, NULL, SW_SHOWNORMAL);
#else
#  if defined(__APPLE__)
    const char *opener = "open";
#  else
    const char *opener = "xdg-open";
#  endif
    char *const argv[] = { (char *)opener, (char *)url, NULL };
    pid_t pid = 0;
    (void)posix_spawnp(&pid, opener, NULL, NULL, argv, environ);
#endif
}

/* ============================================================================
 * Dynamic String Builder & JSON Helpers
 * ============================================================================ */

typedef struct {
    char  *data;
    size_t len;
    size_t cap;
} br_strbuf_t;

static bool br_sb_reserve(br_strbuf_t *sb, size_t extra) {
    if (sb->len + extra + 1u <= sb->cap) return true;
    size_t ncap = sb->cap ? sb->cap * 2u : 1024u;
    while (ncap < sb->len + extra + 1u) ncap *= 2u;
    char *nd = (char *)realloc(sb->data, ncap);
    if (!nd) return false;
    sb->data = nd;
    sb->cap = ncap;
    return true;
}

static bool br_sb_append_n(br_strbuf_t *sb, const char *s, size_t n) {
    if (!br_sb_reserve(sb, n)) return false;
    memcpy(sb->data + sb->len, s, n);
    sb->len += n;
    sb->data[sb->len] = '\0';
    return true;
}

static bool br_sb_append(br_strbuf_t *sb, const char *s) {
    return br_sb_append_n(sb, s, strlen(s));
}

static bool br_sb_append_json_str(br_strbuf_t *sb, const char *s) {
    if (!br_sb_append_n(sb, "\"", 1u)) return false;
    if (s) {
        for (const unsigned char *p = (const unsigned char *)s; *p; ++p) {
            if (*p == '"' || *p == '\\') {
                char esc[2] = { '\\', (char)*p };
                if (!br_sb_append_n(sb, esc, 2u)) return false;
            } else if (*p < 0x20u) {
                char esc[8];
                int n = snprintf(esc, sizeof(esc), "\\u%04x", (unsigned)*p);
                if (n > 0 && !br_sb_append_n(sb, esc, (size_t)n)) return false;
            } else {
                char c = (char)*p;
                if (!br_sb_append_n(sb, &c, 1u)) return false;
            }
        }
    }
    return br_sb_append_n(sb, "\"", 1u);
}

static void br_sb_free(br_strbuf_t *sb) {
    free(sb->data);
    sb->data = NULL;
    sb->len = 0u;
    sb->cap = 0u;
}

/* Minimal strict JSON scanner for bridge request payloads */
static const char *br_json_ws(const char *p) {
    while (p && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n')) p++;
    return p;
}

static bool br_json_parse_string(const char **io_p, char *out, size_t cap) {
    const char *p = br_json_ws(*io_p);
    if (!p || *p != '"') return false;
    p++;
    size_t len = 0u;
    while (*p && *p != '"') {
        char c = *p++;
        if (c == '\\') {
            if (!*p) return false;
            char e = *p++;
            switch (e) {
                case '"':  c = '"'; break;
                case '\\': c = '\\'; break;
                case '/':  c = '/'; break;
                case 'n':  c = '\n'; break;
                case 'r':  c = '\r'; break;
                case 't':  c = '\t'; break;
                default:   return false;
            }
        }
        if (len + 1u < cap) {
            out[len++] = c;
        } else {
            return false;
        }
    }
    if (*p != '"') return false;
    out[len] = '\0';
    *io_p = p + 1;
    return true;
}

static const char *br_json_skip_value(const char *p) {
    p = br_json_ws(p);
    if (!p || !*p) return NULL;
    if (*p == '"') {
        p++;
        while (*p && *p != '"') {
            if (*p == '\\') {
                p++;
                if (!*p) return NULL;
            }
            p++;
        }
        return (*p == '"') ? p + 1 : NULL;
    }
    if (*p == '{' || *p == '[') {
        char open_c = *p++;
        char close_c = (open_c == '{') ? '}' : ']';
        int depth = 1;
        while (*p && depth > 0) {
            if (*p == '"') {
                p = br_json_skip_value(p);
                if (!p) return NULL;
                continue;
            }
            if (*p == open_c) depth++;
            else if (*p == close_c) depth--;
            p++;
        }
        return (depth == 0) ? p : NULL;
    }
    while (*p && *p != ',' && *p != '}' && *p != ']' &&
           *p != ' ' && *p != '\t' && *p != '\r' && *p != '\n') {
        p++;
    }
    return p;
}

static const char *br_json_find_key(const char *obj, const char *key) {
    const char *p = br_json_ws(obj);
    if (!p || *p != '{') return NULL;
    p++;
    size_t klen = strlen(key);
    for (;;) {
        p = br_json_ws(p);
        if (!p || *p == '}') return NULL;
        char kbuf[64];
        if (!br_json_parse_string(&p, kbuf, sizeof(kbuf))) return NULL;
        p = br_json_ws(p);
        if (!p || *p != ':') return NULL;
        p = br_json_ws(p + 1);
        if (!p) return NULL;
        if (strlen(kbuf) == klen && memcmp(kbuf, key, klen) == 0) {
            return p;
        }
        p = br_json_skip_value(p);
        p = br_json_ws(p);
        if (!p) return NULL;
        if (*p == ',') { p++; continue; }
        return NULL;
    }
}

static bool br_json_get_str(const char *obj, const char *key, char *out, size_t cap) {
    const char *v = br_json_find_key(obj, key);
    if (!v || *v != '"') return false;
    return br_json_parse_string(&v, out, cap);
}

static bool br_json_get_u64(const char *obj, const char *key, uint64_t *out) {
    const char *v = br_json_find_key(obj, key);
    if (!v || !isdigit((unsigned char)*v)) return false;
    char *endp = NULL;
    errno = 0;
    unsigned long long val = strtoull(v, &endp, 10);
    if (errno != 0 || endp == v) return false;
    *out = (uint64_t)val;
    return true;
}

static bool br_json_get_i64(const char *obj, const char *key, int64_t *out) {
    const char *v = br_json_find_key(obj, key);
    if (!v || (!isdigit((unsigned char)*v) && *v != '-')) return false;
    char *endp = NULL;
    errno = 0;
    long long val = strtoll(v, &endp, 10);
    if (errno != 0 || endp == v) return false;
    *out = (int64_t)val;
    return true;
}

static bool br_json_get_double(const char *obj, const char *key, double *out) {
    const char *v = br_json_find_key(obj, key);
    if (!v || (!isdigit((unsigned char)*v) && *v != '-')) return false;
    char *endp = NULL;
    errno = 0;
    double val = strtod(v, &endp);
    if (errno != 0 || endp == v || !isfinite(val)) return false;
    *out = val;
    return true;
}

/* ============================================================================
 * Power Profile Table
 * ============================================================================ */

static void br_power_profile_params(
    const char *name,
    char out_norm[16],
    double *out_duty,
    double *out_slice_ms
) {
    if (name && strcmp(name, "low") == 0) {
        snprintf(out_norm, 16u, "low");
        *out_duty = 0.35;
        *out_slice_ms = 18.0;
    } else if (name && strcmp(name, "high") == 0) {
        snprintf(out_norm, 16u, "high");
        *out_duty = 0.80;
        *out_slice_ms = 26.0;
    } else if (name && strcmp(name, "max") == 0) {
        snprintf(out_norm, 16u, "max");
        *out_duty = 0.95;
        *out_slice_ms = 28.0;
    } else {
        snprintf(out_norm, 16u, "balanced");
        *out_duty = 0.65;
        *out_slice_ms = 24.0;
    }
}

/* ============================================================================
 * Bridge Server & Active Session State
 * ============================================================================ */

typedef struct {
    kng_bridge_config_t  cfg;
    char                 state_dir[512];
    char                 token[KNG_BRIDGE_TOKEN_HEX_LEN + 1u];
    uint16_t             bound_port;
    const char          *backend_label;
    const char          *client_engine_label;
    char                 device_name[128];
    int                  num_devices;
    uint32_t             recommended_walkers;

    br_mutex_t           mu;
    br_mutex_t           gpu_mu;

    bool                 session_active;
    bool                 thread_joined;
    bool                 session_stop_req;
    br_thread_t          compute_thread;

    char                 session_id[33];
    char                 owner_norm[128];
    char                 power_profile[16];
    double               duty;
    double               target_slice_ms;

    kng_puzzle_config_t  puzzle;
    kng_tables_t         tables;
    char                 ckpt_epoch[64];
    char                 ckpt_path[640];
    void                *gpu_ctx;
    uint32_t             num_walkers;
    size_t               pts_words;
    size_t               meta_words;
    uint64_t             total_steps;
    uint64_t             total_dps;
    uint64_t             total_micro_dps;
    uint64_t             batch_base;
    uint64_t             last_ckpt_save_ms;

    uint64_t             pending_steps;
    double               rolling_ops_per_sec;
    kng_dp_record_t      pending_dps[KNG_BRIDGE_MAX_PENDING_DPS];
    size_t               pending_dp_count;
    kng_dp_record_t      pending_micro[KNG_BRIDGE_MAX_PENDING_DPS];
    size_t               pending_micro_count;

    br_sock_t            sse_fd;
    uint64_t             last_sse_alive_ms;
    uint64_t             last_sse_flush_ms;
    uint64_t             last_sse_ping_ms;
} br_server_t;

static bool br_send_all(br_sock_t fd, const char *data, size_t len) {
    size_t off = 0u;
    while (off < len) {
#if defined(_WIN32)
        size_t rem = len - off;
        int chunk = (rem > (size_t)INT_MAX) ? INT_MAX : (int)rem;
        int s = send(fd, data + off, chunk, 0);
        if (s == SOCKET_ERROR) {
            if (br_sock_is_eintr()) continue;
            return false;
        }
        if (s == 0) return false;
        off += (size_t)s;
#else
        ssize_t s = send(fd, data + off, len - off, MSG_NOSIGNAL);
        if (s < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (s == 0) return false;
        off += (size_t)s;
#endif
    }
    return true;
}

static bool br_append_dp_json(br_strbuf_t *sb, const kng_dp_record_t *dp, const char *owner, bool is_micro) {
    char x_hex[65];
    char s_hex[64];
    kng_fe_to_hex(x_hex, &dp->x);
    kng_s192_to_signed_hex(s_hex, &dp->s);
    uint64_t steps = ((uint64_t)dp->steps_hi << 32) | (uint64_t)dp->steps_lo;
    char tail[256];
    int n = snprintf(tail, sizeof(tail),
                     ",\"species\":%d,\"steps\":%" PRIu64 "%s}",
                     (int)dp->a_cur, steps, is_micro ? ",\"tier\":\"native\"" : "");
    if (n <= 0 || (size_t)n >= sizeof(tail)) return false;

    return br_sb_append(sb, "{\"xHex\":")
        && br_sb_append_json_str(sb, x_hex)
        && br_sb_append(sb, ",\"sHex\":")
        && br_sb_append_json_str(sb, s_hex)
        && br_sb_append(sb, ",\"owner\":")
        && br_sb_append_json_str(sb, owner)
        && br_sb_append_n(sb, tail, (size_t)n);
}

static bool br_append_drained_payload(
    br_strbuf_t *sb,
    uint64_t steps_delta,
    double ops_per_sec,
    const char *owner,
    const kng_dp_record_t *dps,
    size_t dp_count,
    const kng_dp_record_t *micros,
    size_t micro_count
) {
    char hdr[160];
    int hn = snprintf(hdr, sizeof(hdr),
                      "{\"stepsDelta\":%" PRIu64 ",\"opsPerSec\":%.0f,\"dps\":[",
                      steps_delta, ops_per_sec);
    if (hn <= 0 || (size_t)hn >= sizeof(hdr)) return false;
    if (!br_sb_append_n(sb, hdr, (size_t)hn)) return false;

    for (size_t i = 0u; i < dp_count; ++i) {
        if (i > 0u && !br_sb_append_n(sb, ",", 1u)) return false;
        if (!br_append_dp_json(sb, &dps[i], owner, false)) return false;
    }
    if (!br_sb_append(sb, "],\"microDps\":[")) return false;
    for (size_t i = 0u; i < micro_count; ++i) {
        if (i > 0u && !br_sb_append_n(sb, ",", 1u)) return false;
        if (!br_append_dp_json(sb, &micros[i], owner, true)) return false;
    }
    return br_sb_append(sb, "]}");
}

static bool br_save_checkpoint_locked(br_server_t *srv) {
    if (!srv->gpu_ctx || srv->num_walkers == 0u) return false;
    const kng_gpu_vtable_t *vt = srv->cfg.vt;
    if (!vt->download_state) return false;

    uint32_t *pts = (uint32_t *)malloc(srv->pts_words * sizeof(uint32_t));
    uint32_t *meta = (uint32_t *)malloc(srv->meta_words * sizeof(uint32_t));
    if (!pts || !meta) {
        free(pts);
        free(meta);
        return false;
    }

    bool ok = false;
    uint64_t bb = srv->batch_base;
    if (vt->download_state(srv->gpu_ctx, pts, srv->pts_words, meta, srv->meta_words, &bb)) {
        kng_checkpoint_meta_t cm;
        memset(&cm, 0, sizeof(cm));
        snprintf(cm.puzzle_id, sizeof(cm.puzzle_id), "%s", srv->puzzle.puzzle_id);
        snprintf(cm.epoch, sizeof(cm.epoch), "%s", srv->ckpt_epoch);
        cm.num_walkers = srv->num_walkers;
        cm.batch_base = bb;
        cm.total_steps = srv->total_steps;
        cm.total_dps = srv->total_dps;
        cm.total_micro_dps = srv->total_micro_dps;
        ok = kng_checkpoint_save(srv->ckpt_path, &cm, pts, srv->pts_words, meta, srv->meta_words);
        if (ok) {
            srv->batch_base = bb;
            srv->last_ckpt_save_ms = kng_monotonic_ms();
        }
    }
    free(pts);
    free(meta);
    return ok;
}

static void br_sse_close_locked(br_server_t *srv) {
    if (br_sock_valid(srv->sse_fd)) {
        br_sock_close(srv->sse_fd);
        srv->sse_fd = BR_INVALID_SOCK;
    }
}

static bool br_sse_check_alive_locked(br_server_t *srv) {
    if (!br_sock_valid(srv->sse_fd)) return false;
#if defined(_WIN32)
    WSAPOLLFD pfd;
    pfd.fd = srv->sse_fd;
    pfd.events = POLLRDNORM;
    pfd.revents = 0;
    int pr = WSAPoll(&pfd, 1u, 0);
    if (pr < 0) {
        br_sse_close_locked(srv);
        return false;
    }
    if (pr == 0) return true;
    if (pfd.revents & (POLLERR | POLLHUP | POLLNVAL)) {
        br_sse_close_locked(srv);
        return false;
    }
    if (pfd.revents & POLLRDNORM) {
        char byte = 0;
        int r = recv(srv->sse_fd, &byte, 1, MSG_PEEK);
        if (r == 0 || (r == SOCKET_ERROR && !br_sock_is_wouldblock())) {
            br_sse_close_locked(srv);
            return false;
        }
    }
    return true;
#else
    char byte = 0;
    ssize_t r = recv(srv->sse_fd, &byte, 1u, MSG_PEEK | MSG_DONTWAIT);
    if (r == 0) {
        br_sse_close_locked(srv);
        return false;
    }
    if (r < 0 && errno != EAGAIN && errno != EWOULDBLOCK) {
        br_sse_close_locked(srv);
        return false;
    }
    return true;
#endif
}

static void br_flush_sse_locked(br_server_t *srv, uint64_t now_ms, bool force_flush) {
    if (!br_sse_check_alive_locked(srv)) return;
    srv->last_sse_alive_ms = now_ms;

    bool has_data = (srv->pending_steps > 0ULL) ||
                    (srv->pending_dp_count > 0u) ||
                    (srv->pending_micro_count > 0u);
    if (has_data && (force_flush || srv->pending_dp_count > 0u ||
                     now_ms - srv->last_sse_flush_ms >= KNG_BRIDGE_SSE_FLUSH_MS)) {
        br_strbuf_t sb = {0};
        if (br_sb_append(&sb, "event: progress\ndata: ") &&
            br_append_drained_payload(&sb, srv->pending_steps, srv->rolling_ops_per_sec,
                                      srv->owner_norm,
                                      srv->pending_dps, srv->pending_dp_count,
                                      srv->pending_micro, srv->pending_micro_count) &&
            br_sb_append(&sb, "\n\n")) {
            if (br_send_all(srv->sse_fd, sb.data, sb.len)) {
                srv->pending_steps = 0ULL;
                srv->pending_dp_count = 0u;
                srv->pending_micro_count = 0u;
                srv->last_sse_flush_ms = now_ms;
                srv->last_sse_ping_ms = now_ms;
                srv->last_sse_alive_ms = now_ms;
            } else {
                br_sse_close_locked(srv);
            }
        }
        br_sb_free(&sb);
        return;
    }

    if (now_ms - srv->last_sse_ping_ms >= KNG_BRIDGE_SSE_PING_MS) {
        static const char k_ping[] = ": ping\n\n";
        if (br_send_all(srv->sse_fd, k_ping, sizeof(k_ping) - 1u)) {
            srv->last_sse_ping_ms = now_ms;
            srv->last_sse_alive_ms = now_ms;
        } else {
            br_sse_close_locked(srv);
        }
    }
}

static bool br_external_stop_requested(const br_server_t *srv) {
    return srv->cfg.stop_flag && (*srv->cfg.stop_flag != 0);
}

static BR_THREAD_RET br_compute_main(void *arg) {
    br_server_t *srv = (br_server_t *)arg;
    const kng_gpu_vtable_t *vt = srv->cfg.vt;
    uint32_t steps_per_dispatch = 8u;
    uint32_t deadman_ms = srv->cfg.deadman_timeout_ms
        ? srv->cfg.deadman_timeout_ms
        : KNG_BRIDGE_DEADMAN_DEFAULT_MS;

    kng_dp_record_t *dps_buf = (kng_dp_record_t *)calloc(KNG_FULL_DP_RING_CAP, sizeof(kng_dp_record_t));
    kng_dp_record_t *micro_buf = (kng_dp_record_t *)calloc(KNG_MICRO_DP_RING_CAP, sizeof(kng_dp_record_t));
    if (!dps_buf || !micro_buf) {
        free(dps_buf);
        free(micro_buf);
        br_mutex_lock(&srv->mu);
        srv->session_active = false;
        br_mutex_unlock(&srv->mu);
        return BR_THREAD_RET_VAL;
    }

    bool deadman_triggered = false;
    double rest_debt_ms = 0.0;
    double prev_duty = -1.0;
    uint64_t rate_win_start_ms = kng_monotonic_ms();
    uint64_t rate_win_steps = 0ULL;

    for (;;) {
        uint64_t now_ms = kng_monotonic_ms();
        br_mutex_lock(&srv->mu);
        if (srv->session_stop_req || br_external_stop_requested(srv)) {
            br_mutex_unlock(&srv->mu);
            break;
        }
        bool alive = br_sse_check_alive_locked(srv);
        if (alive) {
            srv->last_sse_alive_ms = now_ms;
        } else if (now_ms >= srv->last_sse_alive_ms &&
                   (now_ms - srv->last_sse_alive_ms) >= (uint64_t)deadman_ms) {
            deadman_triggered = true;
            srv->session_stop_req = true;
            br_mutex_unlock(&srv->mu);
            break;
        }
        double duty = srv->duty;
        double target_slice_ms = srv->target_slice_ms;
        void *ctx = srv->gpu_ctx;
        br_mutex_unlock(&srv->mu);

        if (!ctx) break;

        kng_dispatch_stats_t stats;
        memset(&stats, 0, sizeof(stats));
        uint64_t t0 = kng_monotonic_ms();
        br_mutex_lock(&srv->gpu_mu);
        bool ok = vt->walk_slice(ctx, steps_per_dispatch, 0u,
                                 dps_buf, KNG_FULL_DP_RING_CAP,
                                 micro_buf, KNG_MICRO_DP_RING_CAP,
                                 &stats);
        br_mutex_unlock(&srv->gpu_mu);
        uint64_t t1 = kng_monotonic_ms();

        if (!ok) {
            br_mutex_lock(&srv->mu);
            srv->session_stop_req = true;
            srv->session_active = false;
            br_sse_close_locked(srv);
            br_mutex_unlock(&srv->mu);
            break;
        }

        double slice_ms = stats.slice_ms > 0.05 ? stats.slice_ms : (double)(t1 - t0);
        if (slice_ms < 0.1) slice_ms = 0.1;
        uint64_t step_sum = stats.ord_steps + stats.esc_steps + stats.brent_steps;

        if (slice_ms < target_slice_ms * 0.2 && steps_per_dispatch < 8192u) {
            steps_per_dispatch = (steps_per_dispatch > 8192u / 4u) ? 8192u : (steps_per_dispatch * 4u);
        } else if (slice_ms < target_slice_ms * 0.6 && steps_per_dispatch < 8192u) {
            steps_per_dispatch = (steps_per_dispatch > 8192u / 2u) ? 8192u : (steps_per_dispatch * 2u);
        } else if (slice_ms > 32.0 && steps_per_dispatch > 1u) {
            steps_per_dispatch = (steps_per_dispatch / 2u < 1u) ? 1u : (steps_per_dispatch / 2u);
        }

        if (duty != prev_duty) {
            rest_debt_ms = 0.0;
            prev_duty = duty;
        }
        double busy_ms = (double)(t1 - t0);
        if (busy_ms < 0.1) busy_ms = (stats.slice_ms > 0.1 ? stats.slice_ms : 0.1);
        double target_rest_ms = (duty < 0.995 && duty > 0.05) ? (busy_ms * (1.0 - duty) / duty) : 0.0;
        rest_debt_ms += target_rest_ms;
        if (rest_debt_ms > 250.0) rest_debt_ms = 250.0;

        if (rest_debt_ms >= 8.0) {
            uint64_t s0 = kng_monotonic_ms();
            kng_sleep_ms((uint32_t)rest_debt_ms);
            uint64_t s1 = kng_monotonic_ms();
            rest_debt_ms -= (double)(s1 - s0);
            if (rest_debt_ms < -20.0) rest_debt_ms = -20.0;
        }

        rate_win_steps += step_sum;
        uint64_t post_sleep_ms = kng_monotonic_ms();
        uint64_t win_dt = (post_sleep_ms > rate_win_start_ms) ? (post_sleep_ms - rate_win_start_ms) : 1ULL;
        double win_ops = ((double)rate_win_steps * 1000.0) / (double)win_dt;

        br_mutex_lock(&srv->mu);
        srv->total_steps += step_sum;
        srv->total_dps += stats.dp_count;
        srv->total_micro_dps += stats.micro_dp_count;
        srv->pending_steps += step_sum;

        if (srv->rolling_ops_per_sec <= 0.0) {
            srv->rolling_ops_per_sec = win_ops;
        } else {
            srv->rolling_ops_per_sec = 0.7 * srv->rolling_ops_per_sec + 0.3 * win_ops;
        }

        for (size_t i = 0u; i < stats.dp_count && srv->pending_dp_count < KNG_BRIDGE_MAX_PENDING_DPS; ++i) {
            srv->pending_dps[srv->pending_dp_count++] = dps_buf[i];
        }
        for (size_t i = 0u; i < stats.micro_dp_count && srv->pending_micro_count < KNG_BRIDGE_MAX_PENDING_DPS; ++i) {
            srv->pending_micro[srv->pending_micro_count++] = micro_buf[i];
        }
        br_flush_sse_locked(srv, post_sleep_ms, stats.dp_count > 0u);
        br_mutex_unlock(&srv->mu);

        if (win_dt >= 500ULL) {
            rate_win_steps /= 2ULL;
            rate_win_start_ms += win_dt / 2ULL;
        }
    }

    if (deadman_triggered) {
        br_mutex_lock(&srv->gpu_mu);
        br_mutex_lock(&srv->mu);
        (void)br_save_checkpoint_locked(srv);
        br_sse_close_locked(srv);
        void *ctx = srv->gpu_ctx;
        srv->gpu_ctx = NULL;
        srv->session_active = false;
        br_mutex_unlock(&srv->mu);
        if (ctx) vt->destroy(ctx);
        br_mutex_unlock(&srv->gpu_mu);
        fprintf(stderr, "[btcroo-bridge] Dead-man timeout (%u ms) — checkpoint saved and GPU stopped.\n",
                deadman_ms);
    }

    free(dps_buf);
    free(micro_buf);
    return BR_THREAD_RET_VAL;
}

static void br_stop_and_join_session(br_server_t *srv, bool save_ckpt, kng_bridge_trail_t *out_trails, size_t max_trails, size_t *out_trail_count) {
    if (out_trail_count) *out_trail_count = 0u;
    bool need_join = false;
    br_thread_t th;
    memset(&th, 0, sizeof(th));

    br_mutex_lock(&srv->mu);
    if (srv->session_active || !srv->thread_joined) {
        srv->session_stop_req = true;
        if (!srv->thread_joined) {
            th = srv->compute_thread;
            srv->thread_joined = true;
            need_join = true;
        }
    }
    br_mutex_unlock(&srv->mu);

    if (need_join) {
#if defined(_WIN32)
        if (th != NULL) {
            (void)WaitForSingleObject(th, INFINITE);
            CloseHandle(th);
        }
#else
        (void)pthread_join(th, NULL);
#endif
    }

    br_mutex_lock(&srv->gpu_mu);
    br_mutex_lock(&srv->mu);
    if (srv->gpu_ctx && out_trails && max_trails > 0u && srv->cfg.vt->download_state_range) {
        uint32_t fetch_n = (uint32_t)(max_trails * 2u);
        if (fetch_n < 2048u) fetch_n = 2048u;
        if (fetch_n > srv->num_walkers) fetch_n = srv->num_walkers;
        uint32_t *meta = (uint32_t *)malloc((size_t)fetch_n * KNG_WALKER_META_WORDS * sizeof(uint32_t));
        if (meta) {
            uint64_t bb = srv->batch_base;
            if (srv->cfg.vt->download_state_range(srv->gpu_ctx, 0u, fetch_n, NULL, meta, &bb)) {
                size_t got = kng_bridge_export_trails(&srv->tables, &srv->puzzle, meta, fetch_n, out_trails, max_trails);
                if (out_trail_count) *out_trail_count = got;
            }
            free(meta);
        }
    }
    if (save_ckpt && srv->gpu_ctx) {
        (void)br_save_checkpoint_locked(srv);
    }
    br_sse_close_locked(srv);
    void *ctx = srv->gpu_ctx;
    srv->gpu_ctx = NULL;
    srv->session_active = false;
    kng_free_tables(&srv->tables);
    memset(&srv->tables, 0, sizeof(srv->tables));
    br_mutex_unlock(&srv->mu);
    if (ctx) {
        srv->cfg.vt->destroy(ctx);
    }
    br_mutex_unlock(&srv->gpu_mu);
}

/* ============================================================================
 * HTTP/1.1 Request Parsing & Response Helpers
 * ============================================================================ */

typedef struct {
    char   method[16];
    char   target[512];
    char   path[256];
    char   query[256];
    char   host[128];
    char   origin[256];
    char   token[128];
    size_t content_length;
    char  *body;
    bool   header_too_large;
    bool   body_too_large;
} br_http_req_t;

static void br_free_req(br_http_req_t *req) {
    free(req->body);
    req->body = NULL;
}

static bool br_ci_prefix(const char *line, const char *name, const char **out_val) {
    size_t nlen = strlen(name);
    for (size_t i = 0u; i < nlen; ++i) {
        if (tolower((unsigned char)line[i]) != tolower((unsigned char)name[i])) {
            return false;
        }
    }
    if (line[nlen] != ':') return false;
    const char *v = line + nlen + 1u;
    while (*v == ' ' || *v == '\t') v++;
    *out_val = v;
    return true;
}

static void br_copy_hdr_val(char *dst, size_t cap, const char *src) {
    size_t len = br_trimmed_len(src);
    if (len >= cap) len = cap - 1u;
    memcpy(dst, src, len);
    dst[len] = '\0';
}

static bool br_read_http_req(br_sock_t fd, br_http_req_t *req) {
    memset(req, 0, sizeof(*req));
    char hdr[KNG_BRIDGE_MAX_HEADER_BYTES + 1u];
    size_t have = 0u;
    char *hdr_end = NULL;

    while (!hdr_end) {
        if (have >= KNG_BRIDGE_MAX_HEADER_BYTES) {
            req->header_too_large = true;
            return false;
        }
        int r = br_recv_chunk(fd, hdr + have, KNG_BRIDGE_MAX_HEADER_BYTES - have, 0);
        if (r < 0) {
            if (br_sock_is_eintr()) continue;
            return false;
        }
        if (r == 0) return false;
        have += (size_t)r;
        hdr[have] = '\0';
        hdr_end = strstr(hdr, "\r\n\r\n");
    }

    size_t hdr_len = (size_t)(hdr_end - hdr) + 4u;
    *hdr_end = '\0';

    char *line = hdr;
    char *eol = strstr(line, "\r\n");
    if (eol) *eol = '\0';

    if (sscanf(line, "%15s %511s", req->method, req->target) != 2) {
        return false;
    }
    const char *q = strchr(req->target, '?');
    if (q) {
        size_t plen = (size_t)(q - req->target);
        if (plen >= sizeof(req->path)) plen = sizeof(req->path) - 1u;
        memcpy(req->path, req->target, plen);
        req->path[plen] = '\0';
        size_t qlen = strlen(q + 1);
        if (qlen >= sizeof(req->query)) qlen = sizeof(req->query) - 1u;
        memcpy(req->query, q + 1, qlen);
        req->query[qlen] = '\0';
    } else {
        size_t tlen = strlen(req->target);
        if (tlen >= sizeof(req->path)) tlen = sizeof(req->path) - 1u;
        memcpy(req->path, req->target, tlen);
        req->path[tlen] = '\0';
    }

    bool seen_content_length = false;
    while (eol) {
        line = eol + 2;
        eol = strstr(line, "\r\n");
        if (eol) *eol = '\0';
        const char *val = NULL;
        if (br_ci_prefix(line, "Host", &val)) {
            br_copy_hdr_val(req->host, sizeof(req->host), val);
        } else if (br_ci_prefix(line, "Origin", &val)) {
            br_copy_hdr_val(req->origin, sizeof(req->origin), val);
        } else if (br_ci_prefix(line, "X-BtcRoo-Bridge-Token", &val)) {
            br_copy_hdr_val(req->token, sizeof(req->token), val);
        } else if (br_ci_prefix(line, "Content-Length", &val)) {
            if (seen_content_length || !isdigit((unsigned char)*val)) return false;
            seen_content_length = true;
            char *endp = NULL;
            errno = 0;
            unsigned long cl = strtoul(val, &endp, 10);
            if (errno != 0 || endp == val) return false;
            while (*endp == ' ' || *endp == '\t' || *endp == '\r') endp++;
            if (*endp != '\0') return false;
            if (cl > KNG_BRIDGE_MAX_HTTP_BODY) {
                req->body_too_large = true;
                return false;
            }
            req->content_length = (size_t)cl;
        }
    }

    if (req->content_length > 0u) {
        req->body = (char *)malloc(req->content_length + 1u);
        if (!req->body) return false;
        size_t pre = have - hdr_len;
        if (pre > req->content_length) pre = req->content_length;
        if (pre > 0u) memcpy(req->body, hdr + hdr_len, pre);
        size_t got = pre;
        while (got < req->content_length) {
            int r = br_recv_chunk(fd, req->body + got, req->content_length - got, 0);
            if (r < 0) {
                if (br_sock_is_eintr()) continue;
                br_free_req(req);
                return false;
            }
            if (r == 0) {
                br_free_req(req);
                return false;
            }
            got += (size_t)r;
        }
        req->body[req->content_length] = '\0';
    }
    return true;
}

static void br_send_http_json(
    br_sock_t fd,
    int status,
    const char *reason,
    const char *origin_hdr,
    bool send_cors,
    const char *json_body
) {
    size_t blen = json_body ? strlen(json_body) : 0u;
    char hdr[1024];
    int hn;
    if (send_cors && origin_hdr && origin_hdr[0]) {
        hn = snprintf(
            hdr, sizeof(hdr),
            "HTTP/1.1 %d %s\r\n"
            "Content-Type: application/json; charset=utf-8\r\n"
            "Cache-Control: no-store\r\n"
            "Access-Control-Allow-Origin: %s\r\n"
            "Access-Control-Allow-Private-Network: true\r\n"
            "Vary: Origin\r\n"
            "Content-Length: %zu\r\n"
            "Connection: close\r\n\r\n",
            status, reason, origin_hdr, blen);
    } else {
        hn = snprintf(
            hdr, sizeof(hdr),
            "HTTP/1.1 %d %s\r\n"
            "Content-Type: application/json; charset=utf-8\r\n"
            "Cache-Control: no-store\r\n"
            "Content-Length: %zu\r\n"
            "Connection: close\r\n\r\n",
            status, reason, blen);
    }
    if (hn > 0 && (size_t)hn < sizeof(hdr)) {
        (void)br_send_all(fd, hdr, (size_t)hn);
        if (blen > 0u) (void)br_send_all(fd, json_body, blen);
    }
}

static void br_send_options_204(br_sock_t fd, const char *origin_hdr) {
    char hdr[1024];
    int hn = snprintf(
        hdr, sizeof(hdr),
        "HTTP/1.1 204 No Content\r\n"
        "Access-Control-Allow-Origin: %s\r\n"
        "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
        "Access-Control-Allow-Headers: Content-Type, X-BtcRoo-Bridge-Token\r\n"
        "Access-Control-Allow-Private-Network: true\r\n"
        "Access-Control-Max-Age: 600\r\n"
        "Vary: Origin\r\n"
        "Content-Length: 0\r\n"
        "Connection: close\r\n\r\n",
        origin_hdr);
    if (hn > 0 && (size_t)hn < sizeof(hdr)) {
        (void)br_send_all(fd, hdr, (size_t)hn);
    }
}

static bool br_query_param(const char *query, const char *key, char *out, size_t cap) {
    if (!query || !key) return false;
    size_t klen = strlen(key);
    const char *p = query;
    while (*p) {
        if (strncmp(p, key, klen) == 0 && p[klen] == '=') {
            const char *v = p + klen + 1;
            const char *amp = strchr(v, '&');
            size_t len = amp ? (size_t)(amp - v) : strlen(v);
            if (len >= cap) return false;
            memcpy(out, v, len);
            out[len] = '\0';
            return true;
        }
        const char *amp = strchr(p, '&');
        if (!amp) break;
        p = amp + 1;
    }
    return false;
}

static void br_sanitize_filename_tag(const char *in, char *out, size_t cap) {
    size_t j = 0u;
    for (size_t i = 0u; in[i] && j + 1u < cap; ++i) {
        unsigned char c = (unsigned char)in[i];
        out[j++] = (isalnum(c) || c == '-' || c == '_') ? (char)c : '_';
    }
    out[j] = '\0';
}

/* ============================================================================
 * Endpoint Handlers
 * ============================================================================ */

static void br_handle_get_status(br_server_t *srv, br_sock_t fd, const char *origin, bool has_valid_origin) {
    br_strbuf_t sb = {0};
    br_mutex_lock(&srv->mu);
    bool running = srv->session_active;
    double ops = running ? srv->rolling_ops_per_sec : 0.0;
    char sid[33];
    snprintf(sid, sizeof(sid), "%s", srv->session_id);
    br_mutex_unlock(&srv->mu);

    char num_buf[160];
    snprintf(num_buf, sizeof(num_buf),
             ",\"numDevices\":%d,\"recommendedWalkers\":%u,\"running\":%s,\"opsPerSec\":%.0f",
             srv->num_devices, srv->recommended_walkers, running ? "true" : "false", ops);

    bool ok = br_sb_append(&sb, "{\"ok\":true,\"version\":")
           && br_sb_append_json_str(&sb, KNG_NATIVE_CLIENT_VERSION)
           && br_sb_append(&sb, ",\"backend\":")
           && br_sb_append_json_str(&sb, srv->backend_label)
           && br_sb_append(&sb, ",\"clientEngine\":")
           && br_sb_append_json_str(&sb, srv->client_engine_label)
           && br_sb_append(&sb, ",\"deviceName\":")
           && br_sb_append_json_str(&sb, srv->device_name)
           && br_sb_append(&sb, ",\"pinnedAddress\":");
    if (ok) {
        ok = srv->cfg.pinned_address[0]
            ? br_sb_append_json_str(&sb, srv->cfg.pinned_address)
            : br_sb_append(&sb, "null");
    }
    if (ok) {
        ok = br_sb_append(&sb, ",\"sessionId\":")
          && (running ? br_sb_append_json_str(&sb, sid) : br_sb_append(&sb, "null"))
          && br_sb_append(&sb, num_buf)
          && br_sb_append_n(&sb, "}", 1u);
    }
    br_send_http_json(fd, ok ? 200 : 500, ok ? "OK" : "Internal Server Error",
                      origin, has_valid_origin,
                      ok ? sb.data : "{\"ok\":false,\"error\":\"oom\"}");
    br_sb_free(&sb);
}

static size_t br_parse_trails_array(const char *body, kng_bridge_trail_t *out, size_t max_trails) {
    const char *arr = br_json_find_key(body, "trails");
    if (!arr || *arr != '[') return 0u;
    const char *p = br_json_ws(arr + 1);
    size_t count = 0u;
    while (p && *p == '{' && count < max_trails) {
        int64_t sp = 0;
        uint64_t steps = 0ULL;
        char shex[64];
        if (br_json_get_i64(p, "species", &sp) &&
            br_json_get_str(p, "sHex", shex, sizeof(shex)) &&
            br_species_valid((int32_t)sp)) {
            (void)br_json_get_u64(p, "steps", &steps);
            out[count].species = (int32_t)sp;
            snprintf(out[count].s_hex, sizeof(out[count].s_hex), "%s", shex);
            out[count].steps = steps;
            count++;
        }
        p = br_json_skip_value(p);
        p = br_json_ws(p);
        if (p && *p == ',') p = br_json_ws(p + 1);
        else break;
    }
    return count;
}

static bool br_parse_blinded_array(const char *body, char out[3][68]) {
    const char *arr = br_json_find_key(body, "blindedSpeciesHex");
    if (!arr || *arr != '[') return false;
    const char *p = br_json_ws(arr + 1);
    for (int i = 0; i < 3; ++i) {
        if (!br_json_parse_string(&p, out[i], 68u)) return false;
        p = br_json_ws(p);
        if (i < 2) {
            if (!p || *p != ',') return false;
            p = br_json_ws(p + 1);
        }
    }
    return p && *p == ']';
}

static void br_handle_session_start(br_server_t *srv, br_sock_t fd, const br_http_req_t *req, bool has_valid_origin) {
    if (!req->body || !req->body[0]) {
        br_send_http_json(fd, 400, "Bad Request", req->origin, has_valid_origin,
                          "{\"ok\":false,\"error\":\"empty_body\"}");
        return;
    }
    char owner_raw[128], owner_norm[128];
    if (!br_json_get_str(req->body, "owner", owner_raw, sizeof(owner_raw)) ||
        !kng_btc_address_normalize(owner_norm, sizeof(owner_norm), owner_raw)) {
        br_send_http_json(fd, 400, "Bad Request", req->origin, has_valid_origin,
                          "{\"ok\":false,\"error\":\"invalid_owner\"}");
        return;
    }
    if (srv->cfg.pinned_address[0] && strcmp(owner_norm, srv->cfg.pinned_address) != 0) {
        br_strbuf_t eb = {0};
        (void)(br_sb_append(&eb, "{\"ok\":false,\"error\":\"owner_mismatch\",\"pinnedAddress\":")
            && br_sb_append_json_str(&eb, srv->cfg.pinned_address)
            && br_sb_append_n(&eb, "}", 1u));
        br_send_http_json(fd, 409, "Conflict", req->origin, has_valid_origin,
                          eb.data ? eb.data : "{\"ok\":false,\"error\":\"owner_mismatch\"}");
        br_sb_free(&eb);
        return;
    }

    /* Stop any existing bridge session cleanly before replacing it */
    br_stop_and_join_session(srv, true, NULL, 0u, NULL);

    kng_puzzle_config_t puz;
    kng_puzzle_default_140(&puz);
    const char *pobj = br_json_find_key(req->body, "puzzle");
    if (pobj && *pobj == '{') {
        uint64_t uval = 0ULL;
        double dval = 0.0;
        (void)br_json_get_str(pobj, "puzzleId", puz.puzzle_id, sizeof(puz.puzzle_id));
        (void)br_json_get_str(pobj, "epoch", puz.epoch, sizeof(puz.epoch));
        (void)br_json_get_str(pobj, "address", puz.address, sizeof(puz.address));
        (void)br_json_get_str(pobj, "pubkeyCompressedHex", puz.pubkey_hex, sizeof(puz.pubkey_hex));
        if (br_json_get_u64(pobj, "bitWidth", &uval) && uval >= 16u && uval <= 255u) puz.bit_width = (uint32_t)uval;
        if (br_json_get_double(pobj, "dpShift", &dval) && dval > 0.0 && dval <= 128.0) puz.dp_shift = dval;
        if (br_json_get_u64(pobj, "dpThreshHi", &uval)) puz.dp_thresh_hi = (uint32_t)uval;
        if (br_json_get_u64(pobj, "dpThreshLo", &uval)) puz.dp_thresh_lo = (uint32_t)uval;
        if (br_json_get_u64(pobj, "microDpNativeThreshHi", &uval)) puz.micro_dp_hi = (uint32_t)uval;
        if (br_json_get_u64(pobj, "microDpNativeThreshLo", &uval)) puz.micro_dp_lo = (uint32_t)uval;
        if (br_json_get_u64(pobj, "modulusL", &uval) && uval >= 1u && uval <= 1000000u) puz.modulus_L = (uint32_t)uval;
    }

    char power_in[16] = "balanced";
    (void)br_json_get_str(req->body, "powerProfile", power_in, sizeof(power_in));
    char power_norm[16];
    double duty = 0.65, target_slice_ms = 24.0;
    br_power_profile_params(power_in, power_norm, &duty, &target_slice_ms);

    char species_policy[32] = "balanced";
    (void)br_json_get_str(req->body, "speciesPolicy", species_policy, sizeof(species_policy));

    uint64_t cohort_u64 = 0ULL;
    (void)br_json_get_u64(req->body, "cohortId", &cohort_u64);
    char blinded_hex[3][68];
    bool has_blinded = br_parse_blinded_array(req->body, blinded_hex);

    kng_tables_t tables;
    if (!kng_build_tables_from_file_with_blinded(
            &tables, &puz, NULL, species_policy,
            has_blinded ? (const char (*)[68])blinded_hex : NULL)) {
        br_send_http_json(fd, 400, "Bad Request", req->origin, has_valid_origin,
                          "{\"ok\":false,\"error\":\"table_build_failed\"}");
        return;
    }

    char eff_epoch[64];
    if (!kng_checkpoint_format_epoch(eff_epoch, sizeof(eff_epoch), puz.epoch,
                                     has_blinded, (uint32_t)cohort_u64,
                                     has_blinded ? (const char (*)[68])blinded_hex : NULL)) {
        snprintf(eff_epoch, sizeof(eff_epoch), "%s", puz.epoch);
    }

    char ep_tag[64];
    br_sanitize_filename_tag(eff_epoch, ep_tag, sizeof(ep_tag));
    char ckpt_path[640];
#if defined(_WIN32)
    snprintf(ckpt_path, sizeof(ckpt_path), "%s\\bridge_ckpt_%s.bin", srv->state_dir, ep_tag);
#else
    snprintf(ckpt_path, sizeof(ckpt_path), "%s/bridge_ckpt_%s.bin", srv->state_dir, ep_tag);
#endif

    kng_gpu_init_opts_t bopts;
    memset(&bopts, 0, sizeof(bopts));
    bopts.device_index = (int32_t)srv->cfg.device_index;
    bopts.num_walkers = srv->cfg.req_walkers;
    bopts.rng_seed = kng_monotonic_ms() ^ 0x9e3779b97f4a7c15ULL;
    bopts.enable_micro_dp = true;

    const kng_gpu_vtable_t *vt = srv->cfg.vt;
    kng_gpu_device_info_t dev_info;
    memset(&dev_info, 0, sizeof(dev_info));
    void *ctx = vt->create(&bopts, &puz, &tables, &dev_info);
    if (!ctx) {
        kng_free_tables(&tables);
        br_send_http_json(fd, 500, "Internal Server Error", req->origin, has_valid_origin,
                          "{\"ok\":false,\"error\":\"backend_create_failed\"}");
        return;
    }

    uint32_t num_walkers = 0u;
    size_t pts_words = 0u, meta_words = 0u;
    vt->get_layout(ctx, &num_walkers, &pts_words, &meta_words);

    bool resumed_ckpt = false;
    uint64_t total_steps = 0ULL, total_dps = 0ULL, total_micro = 0ULL, batch_base = 0ULL;
    size_t seeded_trails = 0u;

    kng_checkpoint_meta_t lmeta;
    uint32_t *lpts = NULL, *lmeta_w = NULL;
    size_t lpts_n = 0u, lmeta_n = 0u;
    if (vt->upload_state &&
        kng_checkpoint_load(ckpt_path, puz.puzzle_id, eff_epoch,
                            &lmeta, &lpts, &lpts_n, &lmeta_w, &lmeta_n) &&
        lmeta.num_walkers == num_walkers &&
        vt->upload_state(ctx, lpts, lpts_n, lmeta_w, lmeta_n, lmeta.batch_base)) {
        resumed_ckpt = true;
        total_steps = lmeta.total_steps;
        total_dps = lmeta.total_dps;
        total_micro = lmeta.total_micro_dps;
        batch_base = lmeta.batch_base;
    }
    free(lpts);
    free(lmeta_w);

    if (!resumed_ckpt) {
        kng_bridge_trail_t *in_trails = (kng_bridge_trail_t *)calloc(KNG_BRIDGE_MAX_TRAILS, sizeof(kng_bridge_trail_t));
        size_t in_count = in_trails ? br_parse_trails_array(req->body, in_trails, KNG_BRIDGE_MAX_TRAILS) : 0u;
        size_t seed_cap = in_count;
        if (seed_cap > num_walkers) seed_cap = num_walkers;

        if (vt->mark_range_dead) (void)vt->mark_range_dead(ctx, 0u, num_walkers);
        if (seed_cap > 0u && vt->upload_state_range) {
            uint32_t *s_pts = (uint32_t *)calloc(seed_cap * KNG_WALKER_PTS_WORDS_PER_WALKER, sizeof(uint32_t));
            uint32_t *s_meta = (uint32_t *)calloc(seed_cap * KNG_WALKER_META_WORDS, sizeof(uint32_t));
            if (s_pts && s_meta) {
                seeded_trails = kng_bridge_seed_trails(&tables, &puz, in_trails, seed_cap,
                                                       bopts.rng_seed, s_pts, s_meta);
                if (seeded_trails > 0u) {
                    (void)vt->upload_state_range(ctx, 0u, (uint32_t)seeded_trails, s_pts, s_meta, 0ULL);
                }
            }
            free(s_pts);
            free(s_meta);
        }
        free(in_trails);

        double spawn_ms = 0.0;
        if (vt->spawn_step) (void)vt->spawn_step(ctx, 0u, &spawn_ms);
    }

    uint8_t sid_raw[16];
    if (!br_read_urandom(sid_raw, sizeof(sid_raw))) {
        uint64_t r = br_splitmix64(kng_monotonic_ms() ^ (uint64_t)(uintptr_t)srv);
        memcpy(sid_raw, &r, 8u);
        r = br_splitmix64(r);
        memcpy(sid_raw + 8u, &r, 8u);
    }
    char sid_hex[33];
    br_bytes_to_hex_lower(sid_raw, sizeof(sid_raw), sid_hex);

    uint64_t now_ms = kng_monotonic_ms();
    br_mutex_lock(&srv->mu);
    snprintf(srv->session_id, sizeof(srv->session_id), "%s", sid_hex);
    snprintf(srv->owner_norm, sizeof(srv->owner_norm), "%s", owner_norm);
    snprintf(srv->power_profile, sizeof(srv->power_profile), "%s", power_norm);
    srv->duty = duty;
    srv->target_slice_ms = target_slice_ms;
    srv->puzzle = puz;
    srv->tables = tables;
    snprintf(srv->ckpt_epoch, sizeof(srv->ckpt_epoch), "%s", eff_epoch);
    snprintf(srv->ckpt_path, sizeof(srv->ckpt_path), "%s", ckpt_path);
    srv->gpu_ctx = ctx;
    srv->num_walkers = num_walkers;
    srv->pts_words = pts_words;
    srv->meta_words = meta_words;
    srv->total_steps = total_steps;
    srv->total_dps = total_dps;
    srv->total_micro_dps = total_micro;
    srv->batch_base = batch_base;
    srv->last_ckpt_save_ms = now_ms;
    srv->pending_steps = 0ULL;
    srv->rolling_ops_per_sec = 0.0;
    srv->pending_dp_count = 0u;
    srv->pending_micro_count = 0u;
    srv->last_sse_alive_ms = now_ms;
    srv->last_sse_flush_ms = now_ms;
    srv->last_sse_ping_ms = now_ms;
    srv->session_stop_req = false;
    srv->session_active = true;
    srv->thread_joined = false;
    if (dev_info.name[0]) {
        snprintf(srv->device_name, sizeof(srv->device_name), "%s", dev_info.name);
    }
#if defined(_WIN32)
    uintptr_t th_handle = _beginthreadex(NULL, 0u, br_compute_main, srv, 0u, NULL);
    bool th_ok = (th_handle != 0u);
    if (th_ok) srv->compute_thread = (HANDLE)th_handle;
#else
    bool th_ok = (pthread_create(&srv->compute_thread, NULL, br_compute_main, srv) == 0);
#endif
    if (!th_ok) {
        srv->session_active = false;
        srv->thread_joined = true;
        srv->gpu_ctx = NULL;
        kng_free_tables(&srv->tables);
        memset(&srv->tables, 0, sizeof(srv->tables));
        br_mutex_unlock(&srv->mu);
        vt->destroy(ctx);
        br_send_http_json(fd, 500, "Internal Server Error", req->origin, has_valid_origin,
                          "{\"ok\":false,\"error\":\"thread_create_failed\"}");
        return;
    }
    br_mutex_unlock(&srv->mu);

    br_strbuf_t sb = {0};
    char tail[160];
    snprintf(tail, sizeof(tail),
             ",\"walkers\":%u,\"seededTrails\":%zu,\"resumedLocalCheckpoint\":%s}",
             num_walkers, seeded_trails, resumed_ckpt ? "true" : "false");
    bool ok = br_sb_append(&sb, "{\"ok\":true,\"sessionId\":")
           && br_sb_append_json_str(&sb, sid_hex)
           && br_sb_append(&sb, ",\"backend\":")
           && br_sb_append_json_str(&sb, srv->backend_label)
           && br_sb_append(&sb, ",\"clientEngine\":")
           && br_sb_append_json_str(&sb, srv->client_engine_label)
           && br_sb_append(&sb, ",\"deviceName\":")
           && br_sb_append_json_str(&sb, srv->device_name)
           && br_sb_append(&sb, tail);
    br_send_http_json(fd, ok ? 200 : 500, ok ? "OK" : "Internal Server Error",
                      req->origin, has_valid_origin,
                      ok ? sb.data : "{\"ok\":false,\"error\":\"oom\"}");
    br_sb_free(&sb);
}

static bool br_handle_events(br_server_t *srv, br_sock_t fd, const br_http_req_t *req, bool has_valid_origin) {
    char qsid[64];
    if (!br_query_param(req->query, "sessionId", qsid, sizeof(qsid))) {
        br_send_http_json(fd, 400, "Bad Request", req->origin, has_valid_origin,
                          "{\"ok\":false,\"error\":\"missing_session_id\"}");
        return false;
    }

    br_mutex_lock(&srv->mu);
    if (!srv->session_active || strcmp(qsid, srv->session_id) != 0) {
        br_mutex_unlock(&srv->mu);
        br_send_http_json(fd, 404, "Not Found", req->origin, has_valid_origin,
                          "{\"ok\":false,\"error\":\"session_not_found\"}");
        return false;
    }

    br_sock_set_int_opt(fd, IPPROTO_TCP, TCP_NODELAY, 1);
    br_sock_set_timeouts(fd, 0u, 2000u);
#if defined(SO_NOSIGPIPE)
    br_sock_set_int_opt(fd, SOL_SOCKET, SO_NOSIGPIPE, 1);
#endif

    char hdr[1024];
    int hn = snprintf(
        hdr, sizeof(hdr),
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: text/event-stream; charset=utf-8\r\n"
        "Cache-Control: no-cache, no-transform\r\n"
        "Connection: keep-alive\r\n"
        "Access-Control-Allow-Origin: %s\r\n"
        "Access-Control-Allow-Private-Network: true\r\n"
        "Vary: Origin\r\n\r\n",
        req->origin);
    char hello[256];
    int hln = snprintf(hello, sizeof(hello),
                       "event: hello\ndata: {\"sessionId\":\"%s\",\"walkers\":%u}\n\n",
                       srv->session_id, srv->num_walkers);
    if (hn <= 0 || hln <= 0 || !br_send_all(fd, hdr, (size_t)hn) || !br_send_all(fd, hello, (size_t)hln)) {
        br_mutex_unlock(&srv->mu);
        return false;
    }

    br_sse_close_locked(srv);
    srv->sse_fd = fd;
    uint64_t now_ms = kng_monotonic_ms();
    srv->last_sse_alive_ms = now_ms;
    srv->last_sse_ping_ms = now_ms;
    srv->last_sse_flush_ms = now_ms;
    br_mutex_unlock(&srv->mu);
    return true; /* Caller must NOT close fd; ownership moved to srv->sse_fd */
}

static void br_handle_session_power(br_server_t *srv, br_sock_t fd, const br_http_req_t *req, bool has_valid_origin) {
    char sid[64] = "", pprof[16] = "";
    if (!req->body || !br_json_get_str(req->body, "sessionId", sid, sizeof(sid)) ||
        !br_json_get_str(req->body, "powerProfile", pprof, sizeof(pprof))) {
        br_send_http_json(fd, 400, "Bad Request", req->origin, has_valid_origin,
                          "{\"ok\":false,\"error\":\"invalid_body\"}");
        return;
    }
    char pnorm[16];
    double duty = 0.65, slice_ms = 24.0;
    br_power_profile_params(pprof, pnorm, &duty, &slice_ms);

    br_mutex_lock(&srv->mu);
    if (!srv->session_active || strcmp(sid, srv->session_id) != 0) {
        br_mutex_unlock(&srv->mu);
        br_send_http_json(fd, 404, "Not Found", req->origin, has_valid_origin,
                          "{\"ok\":false,\"error\":\"session_not_found\"}");
        return;
    }
    snprintf(srv->power_profile, sizeof(srv->power_profile), "%s", pnorm);
    srv->duty = duty;
    srv->target_slice_ms = slice_ms;
    br_mutex_unlock(&srv->mu);

    char resp[128];
    snprintf(resp, sizeof(resp), "{\"ok\":true,\"powerProfile\":\"%s\"}", pnorm);
    br_send_http_json(fd, 200, "OK", req->origin, has_valid_origin, resp);
}

static bool br_append_trails_json(br_strbuf_t *sb, const kng_bridge_trail_t *trails, size_t count) {
    if (!br_sb_append_n(sb, "[", 1u)) return false;
    for (size_t i = 0u; i < count; ++i) {
        char id_buf[32], tail[64];
        snprintf(id_buf, sizeof(id_buf), "native-%zu", i);
        snprintf(tail, sizeof(tail), ",\"steps\":%" PRIu64 ",\"resumed\":true}", trails[i].steps);
        if (i > 0u && !br_sb_append_n(sb, ",", 1u)) return false;
        char sp_buf[32];
        snprintf(sp_buf, sizeof(sp_buf), ",\"species\":%d,\"sHex\":", (int)trails[i].species);
        if (!(br_sb_append(sb, "{\"id\":") &&
              br_sb_append_json_str(sb, id_buf) &&
              br_sb_append(sb, sp_buf) &&
              br_sb_append_json_str(sb, trails[i].s_hex) &&
              br_sb_append(sb, tail))) {
            return false;
        }
    }
    return br_sb_append_n(sb, "]", 1u);
}

static void br_handle_session_snapshot(br_server_t *srv, br_sock_t fd, const br_http_req_t *req, bool has_valid_origin) {
    char sid[64] = "";
    uint64_t max_trails_u64 = 2048ULL;
    if (!req->body || !br_json_get_str(req->body, "sessionId", sid, sizeof(sid))) {
        br_send_http_json(fd, 400, "Bad Request", req->origin, has_valid_origin,
                          "{\"ok\":false,\"error\":\"invalid_body\"}");
        return;
    }
    (void)br_json_get_u64(req->body, "maxTrails", &max_trails_u64);
    if (max_trails_u64 > KNG_BRIDGE_MAX_TRAILS) max_trails_u64 = KNG_BRIDGE_MAX_TRAILS;
    size_t max_trails = (size_t)max_trails_u64;

    kng_bridge_trail_t *trails = (kng_bridge_trail_t *)calloc(max_trails ? max_trails : 1u, sizeof(kng_bridge_trail_t));
    size_t out_n = 0u;

    br_mutex_lock(&srv->gpu_mu);
    br_mutex_lock(&srv->mu);
    if (!srv->session_active || strcmp(sid, srv->session_id) != 0 || !srv->gpu_ctx) {
        br_mutex_unlock(&srv->mu);
        br_mutex_unlock(&srv->gpu_mu);
        free(trails);
        br_send_http_json(fd, 404, "Not Found", req->origin, has_valid_origin,
                          "{\"ok\":false,\"error\":\"session_not_found\"}");
        return;
    }
    if (trails && max_trails > 0u && srv->cfg.vt->download_state_range) {
        uint32_t fetch_n = (uint32_t)(max_trails * 2u);
        if (fetch_n < 2048u) fetch_n = 2048u;
        if (fetch_n > srv->num_walkers) fetch_n = srv->num_walkers;
        uint32_t *meta = (uint32_t *)malloc((size_t)fetch_n * KNG_WALKER_META_WORDS * sizeof(uint32_t));
        if (meta) {
            uint64_t bb = srv->batch_base;
            if (srv->cfg.vt->download_state_range(srv->gpu_ctx, 0u, fetch_n, NULL, meta, &bb)) {
                out_n = kng_bridge_export_trails(&srv->tables, &srv->puzzle, meta, fetch_n, trails, max_trails);
            }
            free(meta);
        }
    }
    uint64_t now_ms = kng_monotonic_ms();
    if (now_ms - srv->last_ckpt_save_ms >= KNG_BRIDGE_CKPT_COOLDOWN_MS) {
        (void)br_save_checkpoint_locked(srv);
    }
    br_mutex_unlock(&srv->mu);
    br_mutex_unlock(&srv->gpu_mu);

    br_strbuf_t sb = {0};
    bool ok = br_sb_append(&sb, "{\"ok\":true,\"trails\":")
           && br_append_trails_json(&sb, trails, out_n)
           && br_sb_append_n(&sb, "}", 1u);
    br_send_http_json(fd, ok ? 200 : 500, ok ? "OK" : "Internal Server Error",
                      req->origin, has_valid_origin,
                      ok ? sb.data : "{\"ok\":false,\"error\":\"oom\"}");
    br_sb_free(&sb);
    free(trails);
}

static void br_handle_session_stop(br_server_t *srv, br_sock_t fd, const br_http_req_t *req, bool has_valid_origin) {
    char sid[64] = "";
    uint64_t max_trails_u64 = 2048ULL;
    if (!req->body || !br_json_get_str(req->body, "sessionId", sid, sizeof(sid))) {
        br_send_http_json(fd, 400, "Bad Request", req->origin, has_valid_origin,
                          "{\"ok\":false,\"error\":\"invalid_body\"}");
        return;
    }
    (void)br_json_get_u64(req->body, "maxTrails", &max_trails_u64);
    if (max_trails_u64 > KNG_BRIDGE_MAX_TRAILS) max_trails_u64 = KNG_BRIDGE_MAX_TRAILS;
    size_t max_trails = (size_t)max_trails_u64;

    br_mutex_lock(&srv->mu);
    bool match = (srv->session_id[0] != '\0' && strcmp(sid, srv->session_id) == 0);
    br_mutex_unlock(&srv->mu);
    if (!match) {
        br_send_http_json(fd, 404, "Not Found", req->origin, has_valid_origin,
                          "{\"ok\":false,\"error\":\"session_not_found\"}");
        return;
    }

    kng_bridge_trail_t *trails = (kng_bridge_trail_t *)calloc(max_trails ? max_trails : 1u, sizeof(kng_bridge_trail_t));
    size_t out_n = 0u;
    br_stop_and_join_session(srv, true, trails, max_trails, &out_n);

    br_strbuf_t sb = {0};
    br_mutex_lock(&srv->mu);
    bool ok = br_sb_append(&sb, "{\"ok\":true,\"drained\":")
           && br_append_drained_payload(&sb, srv->pending_steps, srv->rolling_ops_per_sec,
                                        srv->owner_norm,
                                        srv->pending_dps, srv->pending_dp_count,
                                        srv->pending_micro, srv->pending_micro_count)
           && br_sb_append(&sb, ",\"trails\":")
           && br_append_trails_json(&sb, trails, out_n)
           && br_sb_append_n(&sb, "}", 1u);
    srv->pending_steps = 0ULL;
    srv->pending_dp_count = 0u;
    srv->pending_micro_count = 0u;
    br_mutex_unlock(&srv->mu);

    br_send_http_json(fd, ok ? 200 : 500, ok ? "OK" : "Internal Server Error",
                      req->origin, has_valid_origin,
                      ok ? sb.data : "{\"ok\":false,\"error\":\"oom\"}");
    br_sb_free(&sb);
    free(trails);
}

static bool br_dispatch_client(br_server_t *srv, br_sock_t fd) {
    br_sock_set_timeouts(fd, 5000u, 2000u);
#if defined(SO_NOSIGPIPE)
    br_sock_set_int_opt(fd, SOL_SOCKET, SO_NOSIGPIPE, 1);
#endif

    br_http_req_t req;
    if (!br_read_http_req(fd, &req)) {
        if (req.body_too_large) {
            br_send_http_json(fd, 413, "Payload Too Large", NULL, false,
                              "{\"ok\":false,\"error\":\"body_too_large\"}");
        } else if (req.header_too_large) {
            br_send_http_json(fd, 431, "Request Header Fields Too Large", NULL, false,
                              "{\"ok\":false,\"error\":\"header_too_large\"}");
        }
        br_free_req(&req);
        return false;
    }

    if (!kng_bridge_validate_host(req.host, srv->bound_port)) {
        br_send_http_json(fd, 403, "Forbidden", NULL, false,
                          "{\"ok\":false,\"error\":\"invalid_host\"}");
        br_free_req(&req);
        return false;
    }

    bool has_valid_origin = kng_bridge_validate_origin(req.origin, srv->cfg.allow_dev_origin, true);
    if (strcmp(req.method, "OPTIONS") == 0) {
        if (!has_valid_origin) {
            br_send_http_json(fd, 403, "Forbidden", NULL, false,
                              "{\"ok\":false,\"error\":\"invalid_origin\"}");
        } else {
            br_send_options_204(fd, req.origin);
        }
        br_free_req(&req);
        return false;
    }

    bool is_status = (strcmp(req.method, "GET") == 0 && strcmp(req.path, "/v1/status") == 0);
    if (!kng_bridge_validate_origin(req.origin, srv->cfg.allow_dev_origin, !is_status)) {
        br_send_http_json(fd, 403, "Forbidden", NULL, false,
                          "{\"ok\":false,\"error\":\"invalid_origin\"}");
        br_free_req(&req);
        return false;
    }

    if (!kng_bridge_ct_token_eq(srv->token, req.token)) {
        br_send_http_json(fd, 401, "Unauthorized", req.origin, has_valid_origin,
                          "{\"ok\":false,\"error\":\"unauthorized\"}");
        br_free_req(&req);
        return false;
    }

    bool kept_fd = false;
    if (is_status) {
        br_handle_get_status(srv, fd, req.origin, has_valid_origin);
    } else if (strcmp(req.method, "POST") == 0 && strcmp(req.path, "/v1/session/start") == 0) {
        br_handle_session_start(srv, fd, &req, has_valid_origin);
    } else if (strcmp(req.method, "GET") == 0 && strcmp(req.path, "/v1/events") == 0) {
        kept_fd = br_handle_events(srv, fd, &req, has_valid_origin);
    } else if (strcmp(req.method, "POST") == 0 && strcmp(req.path, "/v1/session/power") == 0) {
        br_handle_session_power(srv, fd, &req, has_valid_origin);
    } else if (strcmp(req.method, "POST") == 0 && strcmp(req.path, "/v1/session/snapshot") == 0) {
        br_handle_session_snapshot(srv, fd, &req, has_valid_origin);
    } else if (strcmp(req.method, "POST") == 0 && strcmp(req.path, "/v1/session/stop") == 0) {
        br_handle_session_stop(srv, fd, &req, has_valid_origin);
    } else {
        br_send_http_json(fd, 404, "Not Found", req.origin, has_valid_origin,
                          "{\"ok\":false,\"error\":\"not_found\"}");
    }

    br_free_req(&req);
    return kept_fd;
}

int kng_bridge_run(const kng_bridge_config_t *cfg) {
    if (!cfg || !cfg->vt) {
        fprintf(stderr, "[btcroo-bridge] Missing backend vtable configuration.\n");
        return 2;
    }

#if defined(_WIN32)
    WSADATA wsa;
    if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) {
        fprintf(stderr, "[btcroo-bridge] WSAStartup() failed.\n");
        return 1;
    }
#else
    (void)signal(SIGPIPE, SIG_IGN);
    (void)signal(SIGCHLD, SIG_IGN);
#endif

    br_server_t *srv = (br_server_t *)calloc(1u, sizeof(br_server_t));
    if (!srv) {
#if defined(_WIN32)
        WSACleanup();
#endif
        return 1;
    }
    srv->cfg = *cfg;
    if (!srv->cfg.webui_url[0]) {
        snprintf(srv->cfg.webui_url, sizeof(srv->cfg.webui_url), "https://btcroo.io");
    }
    if (srv->cfg.deadman_timeout_ms == 0u) {
        srv->cfg.deadman_timeout_ms = KNG_BRIDGE_DEADMAN_DEFAULT_MS;
    }
    srv->sse_fd = BR_INVALID_SOCK;
    srv->thread_joined = true;
    br_mutex_init(&srv->mu);
    br_mutex_init(&srv->gpu_mu);

    if (!br_resolve_state_dir(&srv->cfg, srv->state_dir, sizeof(srv->state_dir)) ||
        !br_load_or_create_token(&srv->cfg, srv->state_dir, srv->token)) {
        fprintf(stderr, "[btcroo-bridge] Failed to initialize state directory or bridge token.\n");
        br_mutex_destroy(&srv->mu);
        br_mutex_destroy(&srv->gpu_mu);
        free(srv);
#if defined(_WIN32)
        WSACleanup();
#endif
        return 1;
    }

    br_map_backend_names(srv->cfg.vt->engine_name, &srv->backend_label, &srv->client_engine_label);
    kng_gpu_device_info_t devs[8];
    memset(devs, 0, sizeof(devs));
    int nd = srv->cfg.vt->list_devices(devs, 8);
    srv->num_devices = nd > 0 ? nd : 1;
    if (nd > 0) {
        int sel = (int)srv->cfg.device_index < nd ? (int)srv->cfg.device_index : 0;
        snprintf(srv->device_name, sizeof(srv->device_name), "%s", devs[sel].name);
        srv->recommended_walkers = devs[sel].recommended_walkers;
    } else {
        snprintf(srv->device_name, sizeof(srv->device_name), "%s", srv->backend_label);
        srv->recommended_walkers = srv->cfg.req_walkers ? srv->cfg.req_walkers : 2048u;
    }

    br_sock_t listen_fd = socket(AF_INET, SOCK_STREAM, 0);
    if (!br_sock_valid(listen_fd)) {
        fprintf(stderr, "[btcroo-bridge] socket() failed.\n");
        br_mutex_destroy(&srv->mu);
        br_mutex_destroy(&srv->gpu_mu);
        free(srv);
#if defined(_WIN32)
        WSACleanup();
#endif
        return 1;
    }
    br_sock_set_int_opt(listen_fd, SOL_SOCKET, SO_REUSEADDR, 1);

    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = htons(srv->cfg.port);
    if (bind(listen_fd, (struct sockaddr *)&addr, (int)sizeof(addr)) != 0 ||
        listen(listen_fd, 16) != 0) {
        fprintf(stderr, "[btcroo-bridge] bind/listen on 127.0.0.1:%u failed.\n",
                (unsigned)srv->cfg.port);
        br_sock_close(listen_fd);
        br_mutex_destroy(&srv->mu);
        br_mutex_destroy(&srv->gpu_mu);
        free(srv);
#if defined(_WIN32)
        WSACleanup();
#endif
        return 1;
    }

    socklen_t alen = (socklen_t)sizeof(addr);
    if (getsockname(listen_fd, (struct sockaddr *)&addr, &alen) != 0) {
        br_sock_close(listen_fd);
        br_mutex_destroy(&srv->mu);
        br_mutex_destroy(&srv->gpu_mu);
        free(srv);
#if defined(_WIN32)
        WSACleanup();
#endif
        return 1;
    }
    srv->bound_port = ntohs(addr.sin_port);
    if (srv->cfg.out_bound_port) {
        *srv->cfg.out_bound_port = srv->bound_port;
    }

    char pair_url[512];
    snprintf(pair_url, sizeof(pair_url), "%s/#bridge=%u:%s",
             srv->cfg.webui_url, (unsigned)srv->bound_port, srv->token);

    if (!srv->cfg.token_override_hex) {
        printf("[btcroo-bridge] v%s listening on http://127.0.0.1:%u (%s: %s)\n",
               KNG_NATIVE_CLIENT_VERSION, (unsigned)srv->bound_port,
               srv->backend_label, srv->device_name);
        printf("[btcroo-bridge] Pair automatically by opening:\n  %s\n", pair_url);
        printf("[btcroo-bridge] Or paste pairing code in btcroo.io: %u:%s\n",
               (unsigned)srv->bound_port, srv->token);
        fflush(stdout);
    }

    if (srv->cfg.open_browser) {
        br_spawn_browser(pair_url);
    }

    while (!br_external_stop_requested(srv)) {
#if defined(_WIN32)
        WSAPOLLFD pfd;
        pfd.fd = listen_fd;
        pfd.events = POLLRDNORM;
        pfd.revents = 0;
        int pr = WSAPoll(&pfd, 1u, 100);
        if (pr < 0) {
            if (br_sock_is_eintr()) continue;
            break;
        }
        if (pr == 0 || !(pfd.revents & POLLRDNORM)) {
            continue;
        }
#else
        struct pollfd pfd = { .fd = listen_fd, .events = POLLIN, .revents = 0 };
        int pr = poll(&pfd, 1u, 100);
        if (pr < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (pr == 0 || !(pfd.revents & POLLIN)) {
            continue;
        }
#endif
        br_sock_t cfd = accept(listen_fd, NULL, NULL);
        if (!br_sock_valid(cfd)) {
            if (br_sock_is_wouldblock()) continue;
            break;
        }
        bool kept = br_dispatch_client(srv, cfd);
        if (!kept) {
            br_sock_close(cfd);
        }
    }

    br_sock_close(listen_fd);
    br_stop_and_join_session(srv, true, NULL, 0u, NULL);
    br_mutex_destroy(&srv->mu);
    br_mutex_destroy(&srv->gpu_mu);
    free(srv);
#if defined(_WIN32)
    WSACleanup();
#endif
    return 0;
}
