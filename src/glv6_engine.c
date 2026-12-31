#if defined(__APPLE__)
#  ifndef _DARWIN_C_SOURCE
#    define _DARWIN_C_SOURCE
#  endif
#elif !defined(_WIN32)
#  ifndef _POSIX_C_SOURCE
#    define _POSIX_C_SOURCE 200809L
#  endif
#endif

#include "glv6_engine.h"

#if defined(_MSC_VER) && !defined(__builtin_expect)
#define __builtin_expect(expr, val) (expr)
#endif
#include "p71_engine.h"
#include "protocol.h"

#include <inttypes.h>
#include <math.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
#  define WIN32_LEAN_AND_MEAN
#  include <windows.h>
typedef volatile int      glv6_atomic_int_t;
typedef volatile uint64_t glv6_atomic_u64_t;
#  define GLV6_ATOMIC_INIT(p, v)    (*(p) = (v))
#  define GLV6_ATOMIC_LOAD(p)       (*(p))
#  define GLV6_ATOMIC_STORE(p, v)   (*(p) = (v))
#  define GLV6_ATOMIC_ADD_U64(p, v) (*(p) += (v))
#else
#  include <pthread.h>
#  include <stdatomic.h>
#  include <time.h>
#  include <unistd.h>
typedef atomic_int           glv6_atomic_int_t;
typedef atomic_uint_fast64_t glv6_atomic_u64_t;
#  define GLV6_ATOMIC_INIT(p, v)    atomic_init((p), (v))
#  define GLV6_ATOMIC_LOAD(p)       atomic_load_explicit((p), memory_order_relaxed)
#  define GLV6_ATOMIC_STORE(p, v)   atomic_store_explicit((p), (v), memory_order_release)
#  define GLV6_ATOMIC_ADD_U64(p, v) atomic_fetch_add_explicit((p), (v), memory_order_relaxed)
#endif

/* ============================================================================
 * Global Stop Signal & OS Helpers
 * ============================================================================ */

static volatile sig_atomic_t g_glv6_stop = 0;

void glv6_request_stop(void) {
    g_glv6_stop = 1;
}

void glv6_clear_stop(void) {
    g_glv6_stop = 0;
}

bool glv6_stop_requested(void) {
    return g_glv6_stop != 0;
}

static double glv6_now_ms(void) {
#if defined(_WIN32)
    static LARGE_INTEGER freq = {0};
    LARGE_INTEGER now;
    if (freq.QuadPart == 0) QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&now);
    return ((double)now.QuadPart * 1000.0) / (double)freq.QuadPart;
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
#endif
}

static uint32_t glv6_detect_cpus(void) {
#if defined(_WIN32)
    SYSTEM_INFO si;
    GetSystemInfo(&si);
    uint32_t n = (uint32_t)si.dwNumberOfProcessors;
    if (n < 1u) n = 1u;
    if (n > 256u) n = 256u;
    return n;
#elif defined(_SC_NPROCESSORS_ONLN)
    long n = sysconf(_SC_NPROCESSORS_ONLN);
    if (n < 1L) return 1u;
    if (n > 256L) return 256u;
    return (uint32_t)n;
#else
    return 1u;
#endif
}

static uint64_t glv6_os_seed64(void) {
    uint64_t s = 0ULL;
#if !defined(_WIN32)
    FILE *f = fopen("/dev/urandom", "rb");
    if (f) {
        if (fread(&s, 1u, sizeof(s), f) == sizeof(s)) {
            fclose(f);
            if (s != 0ULL) return s;
        } else {
            fclose(f);
        }
    }
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    s = ((uint64_t)ts.tv_sec * 0x9e3779b97f4a7c15ULL) ^
        ((uint64_t)ts.tv_nsec * 0xbf58476d1ce4e5b9ULL) ^
        ((uint64_t)getpid() << 32);
#else
    s = (uint64_t)GetTickCount64() * 0x9e3779b97f4a7c15ULL;
#endif
    return (s != 0ULL) ? s : 0x6c763673656564ULL;
}

static inline uint64_t glv6_mix64(uint64_t x) {
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

/* ============================================================================
 * 4x64-Bit secp256k1 Field & Scalar Constants
 * ============================================================================ */

typedef struct {
    uint64_t v[4];
} fe64_t;

typedef struct {
    fe64_t   x;
    fe64_t   y;
    uint32_t inf;
} aff64_t;

typedef struct {
    fe64_t   x;
    fe64_t   y;
    fe64_t   z;
    uint32_t inf;
} jac64_t;

#define GLV6_SECP_C64  0x1000003D1ULL
#define GLV6_SECP_P0   0xFFFFFFFEFFFFFC2FULL

static const fe64_t GLV6_SECP_P = {{
    0xFFFFFFFEFFFFFC2FULL, 0xFFFFFFFFFFFFFFFFULL,
    0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL
}};

static const fe64_t GLV6_HALF_P = {{
    0x7FFFFFFF7FFFFE17ULL, 0xFFFFFFFFFFFFFFFFULL,
    0xFFFFFFFFFFFFFFFFULL, 0x7FFFFFFFFFFFFFFFULL
}};

static const fe64_t GLV6_SECP_N = {{
    0xBFD25E8CD0364141ULL, 0xBAAEDCE6AF48A03BULL,
    0xFFFFFFFFFFFFFFFEULL, 0xFFFFFFFFFFFFFFFFULL
}};

/* 2^256 - SECP_N */
static const uint64_t GLV6_SECP_NC[3] = {
    0x402DA1732FC9BEBFULL, 0x4551231950B75FC4ULL, 1ULL
};

static const fe64_t GLV6_SECP_BETA = {{
    0xc1396c28719501eeULL, 0x9cf0497512f58995ULL,
    0x6e64479eac3434e9ULL, 0x7ae96a2b657c0710ULL
}};

static const fe64_t GLV6_SECP_BETA2 = {{
    0x3ec693d68e6afa40ULL, 0x630fb68aed0a766aULL,
    0x919bb86153cbcb16ULL, 0x851695d49a83f8efULL
}};

static const fe64_t GLV6_SECP_LAMBDA = {{
    0xdf02967c1b23bd72ULL, 0x122e22ea20816678ULL,
    0xa5261c028812645aULL, 0x5363ad4cc05c30e0ULL
}};

static const fe64_t GLV6_SECP_LAMBDA2 = {{
    0xe0cfc810b51283ceULL, 0xa880b9fc8ec739c2ULL,
    0x5ad9e3fd77ed9ba4ULL, 0xac9c52b33fa3cf1fULL
}};

static const fe64_t GLV6_SECP_GX = {{
    0x59F2815B16F81798ULL, 0x029BFCDB2DCE28D9ULL,
    0x55A06295CE870B07ULL, 0x79BE667EF9DCBBACULL
}};

static const fe64_t GLV6_SECP_GY = {{
    0x9C47D08FFB10D4B8ULL, 0xFD17B448A6855419ULL,
    0x5DA4FBFC0E1108A8ULL, 0x483ADA7726A3C465ULL
}};

static inline fe64_t fe64_zero(void) { fe64_t r = {{ 0ULL, 0ULL, 0ULL, 0ULL }}; return r; }
static inline fe64_t fe64_one(void)  { fe64_t r = {{ 1ULL, 0ULL, 0ULL, 0ULL }}; return r; }

static inline bool fe64_is_zero(fe64_t a) {
    return (a.v[0] | a.v[1] | a.v[2] | a.v[3]) == 0ULL;
}

static inline bool fe64_eq(fe64_t a, fe64_t b) {
    return ((a.v[0] ^ b.v[0]) | (a.v[1] ^ b.v[1]) |
            (a.v[2] ^ b.v[2]) | (a.v[3] ^ b.v[3])) == 0ULL;
}

static inline int fe64_cmp(fe64_t a, fe64_t b) {
    for (int i = 3; i >= 0; --i) {
        if (a.v[i] < b.v[i]) return -1;
        if (a.v[i] > b.v[i]) return 1;
    }
    return 0;
}

static inline fe64_t fe64_from_kng(const kng_fe256_t *a) {
    fe64_t r;
    r.v[0] = ((uint64_t)a->d[1] << 32) | (uint64_t)a->d[0];
    r.v[1] = ((uint64_t)a->d[3] << 32) | (uint64_t)a->d[2];
    r.v[2] = ((uint64_t)a->d[5] << 32) | (uint64_t)a->d[4];
    r.v[3] = ((uint64_t)a->d[7] << 32) | (uint64_t)a->d[6];
    return r;
}

static inline kng_fe256_t fe64_to_kng(fe64_t a) {
    kng_fe256_t out;
    out.d[0] = (uint32_t)a.v[0]; out.d[1] = (uint32_t)(a.v[0] >> 32);
    out.d[2] = (uint32_t)a.v[1]; out.d[3] = (uint32_t)(a.v[1] >> 32);
    out.d[4] = (uint32_t)a.v[2]; out.d[5] = (uint32_t)(a.v[2] >> 32);
    out.d[6] = (uint32_t)a.v[3]; out.d[7] = (uint32_t)(a.v[3] >> 32);
    return out;
}

static inline aff64_t aff64_from_kng(const kng_affine_t *p) {
    aff64_t r;
    r.x   = fe64_from_kng(&p->x);
    r.y   = fe64_from_kng(&p->y);
    r.inf = p->inf;
    return r;
}

static inline kng_affine_t aff64_to_kng(aff64_t p) {
    kng_affine_t r;
    r.x   = fe64_to_kng(p.x);
    r.y   = fe64_to_kng(p.y);
    r.inf = p.inf;
    return r;
}

/* ============================================================================
 * Fast 4x64 Solinas Field Arithmetic & SafeGCD62 Inversion
 * ============================================================================ */

#if defined(__SIZEOF_INT128__)
__extension__ typedef unsigned __int128 glv6_u128_t;
__extension__ typedef __int128          glv6_s128_t;

static inline fe64_t fe64_norm(fe64_t r) {
    if (__builtin_expect((r.v[3] & r.v[2] & r.v[1]) != ~0ULL || r.v[0] < GLV6_SECP_P0, 1)) {
        return r;
    }
    fe64_t out = {{ r.v[0] - GLV6_SECP_P0, 0ULL, 0ULL, 0ULL }};
    return out;
}

static inline fe64_t fe64_add(fe64_t a, fe64_t b) {
    glv6_u128_t t = (glv6_u128_t)a.v[0] + b.v[0]; uint64_t s0 = (uint64_t)t; t >>= 64;
    t += (glv6_u128_t)a.v[1] + b.v[1];            uint64_t s1 = (uint64_t)t; t >>= 64;
    t += (glv6_u128_t)a.v[2] + b.v[2];            uint64_t s2 = (uint64_t)t; t >>= 64;
    t += (glv6_u128_t)a.v[3] + b.v[3];            uint64_t s3 = (uint64_t)t;
    uint64_t c1 = (uint64_t)(t >> 64);
    if (__builtin_expect(c1 != 0ULL, 0)) {
        t = (glv6_u128_t)s0 + GLV6_SECP_C64; s0 = (uint64_t)t; t >>= 64;
        t += s1; s1 = (uint64_t)t; t >>= 64;
        t += s2; s2 = (uint64_t)t; t >>= 64;
        t += s3; s3 = (uint64_t)t;
    }
    fe64_t out = {{ s0, s1, s2, s3 }};
    return fe64_norm(out);
}

static inline fe64_t fe64_sub(fe64_t a, fe64_t b) {
    uint64_t d0 = a.v[0] - b.v[0];
    uint64_t br = (a.v[0] < b.v[0]) ? 1ULL : 0ULL;
    uint64_t s1 = b.v[1] + br;
    uint64_t br1 = (a.v[1] < b.v[1]) || (br && a.v[1] == b.v[1]);
    uint64_t d1 = a.v[1] - s1;
    uint64_t s2 = b.v[2] + br1;
    uint64_t br2 = (a.v[2] < b.v[2]) || (br1 && a.v[2] == b.v[2]);
    uint64_t d2 = a.v[2] - s2;
    uint64_t s3 = b.v[3] + br2;
    uint64_t br3 = (a.v[3] < b.v[3]) || (br2 && a.v[3] == b.v[3]);
    uint64_t d3 = a.v[3] - s3;
    if (br3) {
        uint64_t nb = (d0 < GLV6_SECP_C64) ? 1ULL : 0ULL;
        d0 -= GLV6_SECP_C64;
        if (__builtin_expect(nb != 0ULL, 0)) {
            uint64_t nb1 = (d1 == 0ULL) ? 1ULL : 0ULL; d1 -= 1ULL;
            uint64_t nb2 = (nb1 && d2 == 0ULL) ? 1ULL : 0ULL; d2 -= nb1;
            d3 -= nb2;
        }
    }
    fe64_t out = {{ d0, d1, d2, d3 }};
    return fe64_norm(out);
}

static inline fe64_t fe64_neg(fe64_t a) {
    a = fe64_norm(a);
    if (fe64_is_zero(a)) return a;
    return fe64_sub(GLV6_SECP_P, a);
}

static inline fe64_t fe64_reduce512(const uint64_t t[8], bool do_norm) {
    glv6_u128_t acc;
    acc  = (glv6_u128_t)t[4] * GLV6_SECP_C64 + t[0]; uint64_t r0 = (uint64_t)acc; acc >>= 64;
    acc += (glv6_u128_t)t[5] * GLV6_SECP_C64 + t[1]; uint64_t r1 = (uint64_t)acc; acc >>= 64;
    acc += (glv6_u128_t)t[6] * GLV6_SECP_C64 + t[2]; uint64_t r2 = (uint64_t)acc; acc >>= 64;
    acc += (glv6_u128_t)t[7] * GLV6_SECP_C64 + t[3]; uint64_t r3 = (uint64_t)acc;
    uint64_t r4 = (uint64_t)(acc >> 64);

    glv6_u128_t fold = (glv6_u128_t)r4 * GLV6_SECP_C64 + r0;
    r0 = (uint64_t)fold; fold = (fold >> 64) + r1;
    r1 = (uint64_t)fold; fold = (fold >> 64) + r2;
    r2 = (uint64_t)fold; fold = (fold >> 64) + r3;
    r3 = (uint64_t)fold;
    if (__builtin_expect((fold >> 64) != 0, 0)) {
        glv6_u128_t w = (glv6_u128_t)r0 + GLV6_SECP_C64;
        r0 = (uint64_t)w; w = (w >> 64) + r1;
        r1 = (uint64_t)w; w = (w >> 64) + r2;
        r2 = (uint64_t)w; w = (w >> 64) + r3;
        r3 = (uint64_t)w;
    }
    fe64_t out = {{ r0, r1, r2, r3 }};
    return do_norm ? fe64_norm(out) : out;
}

static inline fe64_t fe64_mul_core(fe64_t a, fe64_t b, bool do_norm) {
    uint64_t t[8];
    glv6_u128_t c;
    c = (glv6_u128_t)a.v[0] * b.v[0];          t[0] = (uint64_t)c; c >>= 64;
    c += (glv6_u128_t)a.v[0] * b.v[1];         t[1] = (uint64_t)c; c >>= 64;
    c += (glv6_u128_t)a.v[0] * b.v[2];         t[2] = (uint64_t)c; c >>= 64;
    c += (glv6_u128_t)a.v[0] * b.v[3];         t[3] = (uint64_t)c; t[4] = (uint64_t)(c >> 64);

    c = (glv6_u128_t)a.v[1] * b.v[0] + t[1];   t[1] = (uint64_t)c; c >>= 64;
    c += (glv6_u128_t)a.v[1] * b.v[1] + t[2];  t[2] = (uint64_t)c; c >>= 64;
    c += (glv6_u128_t)a.v[1] * b.v[2] + t[3];  t[3] = (uint64_t)c; c >>= 64;
    c += (glv6_u128_t)a.v[1] * b.v[3] + t[4];  t[4] = (uint64_t)c; t[5] = (uint64_t)(c >> 64);

    c = (glv6_u128_t)a.v[2] * b.v[0] + t[2];   t[2] = (uint64_t)c; c >>= 64;
    c += (glv6_u128_t)a.v[2] * b.v[1] + t[3];  t[3] = (uint64_t)c; c >>= 64;
    c += (glv6_u128_t)a.v[2] * b.v[2] + t[4];  t[4] = (uint64_t)c; c >>= 64;
    c += (glv6_u128_t)a.v[2] * b.v[3] + t[5];  t[5] = (uint64_t)c; t[6] = (uint64_t)(c >> 64);

    c = (glv6_u128_t)a.v[3] * b.v[0] + t[3];   t[3] = (uint64_t)c; c >>= 64;
    c += (glv6_u128_t)a.v[3] * b.v[1] + t[4];  t[4] = (uint64_t)c; c >>= 64;
    c += (glv6_u128_t)a.v[3] * b.v[2] + t[5];  t[5] = (uint64_t)c; c >>= 64;
    c += (glv6_u128_t)a.v[3] * b.v[3] + t[6];  t[6] = (uint64_t)c; t[7] = (uint64_t)(c >> 64);
    return fe64_reduce512(t, do_norm);
}

static inline fe64_t fe64_mul(fe64_t a, fe64_t b)    { return fe64_mul_core(a, b, true); }
static inline fe64_t fe64_mul_nr(fe64_t a, fe64_t b) { return fe64_mul_core(a, b, false); }

static inline fe64_t fe64_sqr(fe64_t a) {
    uint64_t t[8];
    const uint64_t a0 = a.v[0], a1 = a.v[1], a2 = a.v[2], a3 = a.v[3];
    glv6_u128_t p, c;
    p = (glv6_u128_t)a0 * a1;            t[1] = (uint64_t)p; c = p >> 64;
    p = (glv6_u128_t)a0 * a2 + c;        t[2] = (uint64_t)p; c = p >> 64;
    p = (glv6_u128_t)a0 * a3 + c;        t[3] = (uint64_t)p; t[4] = (uint64_t)(p >> 64);
    p = (glv6_u128_t)a1 * a2 + t[3];     t[3] = (uint64_t)p; c = p >> 64;
    p = (glv6_u128_t)a1 * a3 + t[4] + c; t[4] = (uint64_t)p; t[5] = (uint64_t)(p >> 64);
    p = (glv6_u128_t)a2 * a3 + t[5];     t[5] = (uint64_t)p; t[6] = (uint64_t)(p >> 64);
    t[7] = t[6] >> 63;
    t[6] = (t[6] << 1) | (t[5] >> 63);
    t[5] = (t[5] << 1) | (t[4] >> 63);
    t[4] = (t[4] << 1) | (t[3] >> 63);
    t[3] = (t[3] << 1) | (t[2] >> 63);
    t[2] = (t[2] << 1) | (t[1] >> 63);
    t[1] = t[1] << 1;
    p = (glv6_u128_t)a0 * a0; t[0] = (uint64_t)p;
    p = (glv6_u128_t)t[1] + (p >> 64); t[1] = (uint64_t)p; c = p >> 64;
    p = (glv6_u128_t)a1 * a1;
    glv6_u128_t s = (glv6_u128_t)t[2] + (uint64_t)p + c; t[2] = (uint64_t)s; c = s >> 64;
    s = (glv6_u128_t)t[3] + (p >> 64) + c; t[3] = (uint64_t)s; c = s >> 64;
    p = (glv6_u128_t)a2 * a2;
    s = (glv6_u128_t)t[4] + (uint64_t)p + c; t[4] = (uint64_t)s; c = s >> 64;
    s = (glv6_u128_t)t[5] + (p >> 64) + c; t[5] = (uint64_t)s; c = s >> 64;
    p = (glv6_u128_t)a3 * a3;
    s = (glv6_u128_t)t[6] + (uint64_t)p + c; t[6] = (uint64_t)s; c = s >> 64;
    t[7] = t[7] + (uint64_t)(p >> 64) + (uint64_t)c;
    return fe64_reduce512(t, true);
}

#define GLV6_M62_MASK 0x3FFFFFFFFFFFFFFFULL
#define GLV6_P_INV62  0x1838091DD2253531ULL
typedef struct { int64_t v[5]; } glv6_fe62_t;
static const int64_t GLV6_P62[5] = {
    0x3FFFFFFEFFFFFC2FLL, 0x3FFFFFFFFFFFFFFFLL, 0x3FFFFFFFFFFFFFFFLL, 0x3FFFFFFFFFFFFFFFLL, 0xFFLL
};

static fe64_t fe64_inv(fe64_t a) {
    a = fe64_norm(a);
    if (fe64_is_zero(a)) return fe64_zero();
    glv6_fe62_t f = {{ GLV6_P62[0], GLV6_P62[1], GLV6_P62[2], GLV6_P62[3], GLV6_P62[4] }};
    glv6_fe62_t g = {{
        (int64_t)(a.v[0] & GLV6_M62_MASK),
        (int64_t)(((a.v[0] >> 62) | (a.v[1] << 2)) & GLV6_M62_MASK),
        (int64_t)(((a.v[1] >> 60) | (a.v[2] << 4)) & GLV6_M62_MASK),
        (int64_t)(((a.v[2] >> 58) | (a.v[3] << 6)) & GLV6_M62_MASK),
        (int64_t)(a.v[3] >> 56)
    }};
    glv6_fe62_t d = {{ 0, 0, 0, 0, 0 }};
    glv6_fe62_t e = {{ 1, 0, 0, 0, 0 }};
    int64_t eta = -1;
    while ((g.v[0] | g.v[1] | g.v[2] | g.v[3] | g.v[4]) != 0) {
        int64_t u = 1, v = 0, q = 0, r = 1;
        int i = 62;
        uint64_t f0 = (uint64_t)f.v[0] & GLV6_M62_MASK;
        uint64_t g0 = (uint64_t)g.v[0] & GLV6_M62_MASK;
        for (;;) {
            if (g0 == 0ULL) {
                u = (int64_t)((uint64_t)u << i);
                v = (int64_t)((uint64_t)v << i);
                eta -= i;
                break;
            }
            int z = __builtin_ctzll(g0);
            if (z > 0) {
                if (z > i) z = i;
                g0 >>= z;
                u = (int64_t)((uint64_t)u << z);
                v = (int64_t)((uint64_t)v << z);
                eta -= z;
                i -= z;
                if (i == 0) break;
            }
            if (eta < 0) {
                eta = -eta;
                uint64_t tf = f0; f0 = g0; g0 = tf;
                int64_t tu = u; u = q; q = tu;
                int64_t tv = v; v = r; r = tv;
            }
            if (((f0 ^ g0) & 2ULL) == 0ULL) {
                g0 = (g0 - f0) & GLV6_M62_MASK; q -= u; r -= v;
            } else {
                g0 = (g0 + f0) & GLV6_M62_MASK; q += u; r += v;
            }
            if (g0 == 0ULL) {
                u = (int64_t)((uint64_t)u << i);
                v = (int64_t)((uint64_t)v << i);
                eta -= i;
                break;
            }
            z = __builtin_ctzll(g0);
            if (z > i) z = i;
            g0 >>= z;
            u = (int64_t)((uint64_t)u << z);
            v = (int64_t)((uint64_t)v << z);
            eta -= z;
            i -= z;
            if (i == 0) break;
        }

        glv6_fe62_t nf, ng;
        glv6_s128_t cf = ((glv6_s128_t)u * f.v[0] + (glv6_s128_t)v * g.v[0]) >> 62;
        glv6_s128_t cg = ((glv6_s128_t)q * f.v[0] + (glv6_s128_t)r * g.v[0]) >> 62;
        for (int k = 1; k < 5; ++k) {
            cf += (glv6_s128_t)u * f.v[k] + (glv6_s128_t)v * g.v[k];
            cg += (glv6_s128_t)q * f.v[k] + (glv6_s128_t)r * g.v[k];
            uint64_t lf = (uint64_t)cf & GLV6_M62_MASK;
            uint64_t lg = (uint64_t)cg & GLV6_M62_MASK;
            nf.v[k - 1] = (int64_t)lf;
            ng.v[k - 1] = (int64_t)lg;
            cf = (cf - (glv6_s128_t)lf) >> 62;
            cg = (cg - (glv6_s128_t)lg) >> 62;
        }
        nf.v[4] = (int64_t)cf;
        ng.v[4] = (int64_t)cg;
        f = nf; g = ng;

        int64_t uu[2] = { u, q }, vv[2] = { v, r };
        glv6_fe62_t out_de[2];
        for (int s = 0; s < 2; ++s) {
            int64_t us = uu[s], vs = vv[s];
            glv6_s128_t c = (glv6_s128_t)us * d.v[0] + (glv6_s128_t)vs * e.v[0];
            int64_t S = ((d.v[4] < 0) ? us : 0) + ((e.v[4] < 0) ? vs : 0);
            int64_t U = ((us > 0) ? us : 0) + ((vs > 0) ? vs : 0);
            uint64_t m0  = (((uint64_t)c & GLV6_M62_MASK) * GLV6_P_INV62) & GLV6_M62_MASK;
            uint64_t m2u = (m0 - (uint64_t)S) & GLV6_M62_MASK;
            int64_t m2   = (m2u >= (uint64_t)((1LL << 62) - U))
                         ? ((int64_t)m2u - (1LL << 62)) : (int64_t)m2u;
            int64_t md   = m2 + S;
            c = (c + (glv6_s128_t)md * GLV6_P62[0]) >> 62;
            for (int k = 1; k < 5; ++k) {
                c += (glv6_s128_t)us * d.v[k] + (glv6_s128_t)vs * e.v[k] + (glv6_s128_t)md * GLV6_P62[k];
                uint64_t l = (uint64_t)c & GLV6_M62_MASK;
                out_de[s].v[k - 1] = (int64_t)l;
                c = (c - (glv6_s128_t)l) >> 62;
            }
            out_de[s].v[4] = (int64_t)c;
        }
        d = out_de[0]; e = out_de[1];
    }
    if (f.v[4] < 0) {
        int64_t borrow = 0;
        for (int k = 0; k < 4; ++k) {
            int64_t v = -d.v[k] - borrow;
            if (v < 0) { v += (1LL << 62); borrow = 1; } else { borrow = 0; }
            d.v[k] = v;
        }
        d.v[4] = -d.v[4] - borrow;
    }
    if (d.v[4] < 0) {
        int64_t carry = 0;
        for (int k = 0; k < 4; ++k) {
            int64_t v = d.v[k] + GLV6_P62[k] + carry;
            d.v[k] = (int64_t)((uint64_t)v & GLV6_M62_MASK);
            carry = v >> 62;
        }
        d.v[4] += GLV6_P62[4] + carry;
    }
    uint64_t a0 = (uint64_t)d.v[0], a1 = (uint64_t)d.v[1], a2 = (uint64_t)d.v[2];
    uint64_t a3 = (uint64_t)d.v[3], a4 = (uint64_t)d.v[4];
    fe64_t res = {{ a0 | (a1 << 62), (a1 >> 2) | (a2 << 60),
                    (a2 >> 4) | (a3 << 58), (a3 >> 6) | (a4 << 56) }};
    return fe64_norm(res);
}

static inline int fe64_solinas_msb_sign(fe64_t b_signed, fe64_t a, fe64_t b, uint64_t *fb_cnt) {
    glv6_u128_t p02 = (glv6_u128_t)a.v[0] * b.v[2];
    glv6_u128_t p11 = (glv6_u128_t)a.v[1] * b.v[1];
    glv6_u128_t p20 = (glv6_u128_t)a.v[2] * b.v[0];
    glv6_u128_t lo_uv2 = (glv6_u128_t)(uint64_t)p02 + (glv6_u128_t)(uint64_t)p11 + (glv6_u128_t)(uint64_t)p20;
    uint64_t c_uv2 = (uint64_t)((p02 >> 64) + (p11 >> 64) + (p20 >> 64) + (lo_uv2 >> 64));

    uint64_t s_uv3 = (uint64_t)((glv6_u128_t)a.v[0] * b.v[3])
                   + (uint64_t)((glv6_u128_t)a.v[1] * b.v[2])
                   + (uint64_t)((glv6_u128_t)a.v[2] * b.v[1])
                   + (uint64_t)((glv6_u128_t)a.v[3] * b.v[0]);

    glv6_u128_t p33 = (glv6_u128_t)a.v[3] * b.v[3];
    uint64_t p33_lo = (uint64_t)p33, p33_hi = (uint64_t)(p33 >> 64);
    glv6_u128_t csol_lo = ((glv6_u128_t)p33_lo << 32) + ((glv6_u128_t)p33_lo << 10)
                        - ((glv6_u128_t)p33_lo << 5)  - ((glv6_u128_t)p33_lo << 4) + p33_lo;
    uint64_t csol_hi = (p33_hi << 32) + (p33_hi << 10) - (p33_hi << 5) - (p33_hi << 4) + p33_hi;
    uint64_t w3_mod = b_signed.v[3] + c_uv2 + s_uv3 + (uint64_t)(csol_lo >> 64) + csol_hi;

    const uint64_t ERR = (1ULL << 36);
    const uint64_t HALF_W3 = (1ULL << 63);
    if (__builtin_expect(w3_mod < ERR || w3_mod > (UINT64_MAX - ERR) ||
                         (w3_mod >= (HALF_W3 - ERR) && w3_mod <= (HALF_W3 + ERR)), 0)) {
        if (fb_cnt) (*fb_cnt)++;
        fe64_t ab = fe64_mul(a, b);
        fe64_t u  = fe64_add(b_signed, ab);
        fe64_t y  = fe64_neg(u);
        if (fe64_is_zero(y)) return 0;
        return (fe64_cmp(y, GLV6_HALF_P) <= 0) ? 1 : -1;
    }
    return (w3_mod >= HALF_W3) ? 1 : -1;
}

static inline uint32_t fe64_solinas_glv3_argmin(
    fe64_t x,
    uint64_t *x_min_top16_out,
    uint64_t *fb_cnt
) {
    x = fe64_norm(x);
    const fe64_t *b = &GLV6_SECP_BETA;

    glv6_u128_t p02 = (glv6_u128_t)x.v[0] * b->v[2];
    glv6_u128_t p11 = (glv6_u128_t)x.v[1] * b->v[1];
    glv6_u128_t p20 = (glv6_u128_t)x.v[2] * b->v[0];
    glv6_u128_t lo_uv2 = (glv6_u128_t)(uint64_t)p02 + (glv6_u128_t)(uint64_t)p11 + (glv6_u128_t)(uint64_t)p20;
    uint64_t c_uv2 = (uint64_t)((p02 >> 64) + (p11 >> 64) + (p20 >> 64) + (lo_uv2 >> 64));

    uint64_t s_uv3 = (uint64_t)((glv6_u128_t)x.v[0] * b->v[3])
                   + (uint64_t)((glv6_u128_t)x.v[1] * b->v[2])
                   + (uint64_t)((glv6_u128_t)x.v[2] * b->v[1])
                   + (uint64_t)((glv6_u128_t)x.v[3] * b->v[0]);

    glv6_u128_t p33 = (glv6_u128_t)x.v[3] * b->v[3];
    uint64_t p33_lo = (uint64_t)p33, p33_hi = (uint64_t)(p33 >> 64);
    glv6_u128_t csol_lo = ((glv6_u128_t)p33_lo << 32) + ((glv6_u128_t)p33_lo << 10)
                        - ((glv6_u128_t)p33_lo << 5)  - ((glv6_u128_t)p33_lo << 4) + p33_lo;
    uint64_t csol_hi = (p33_hi << 32) + (p33_hi << 10) - (p33_hi << 5) - (p33_hi << 4) + p33_hi;
    uint64_t c_uv6 = (uint64_t)(csol_lo >> 64) + csol_hi;

    const uint64_t ERR = (1ULL << 36);
    uint64_t w1_lo = c_uv2 + s_uv3 + c_uv6;

    if (__builtin_expect(w1_lo < ERR || w1_lo > (UINT64_MAX - ERR - 4ULL), 0)) {
        goto exact_fallback;
    }
    {
        uint64_t w1_hi = w1_lo + ERR;
        glv6_u128_t s_lo = (glv6_u128_t)x.v[3] + w1_lo;
        glv6_u128_t s_hi = (glv6_u128_t)x.v[3] + w1_hi + 2ULL;
        if (__builtin_expect((s_lo >> 64) != (s_hi >> 64), 0)) {
            goto exact_fallback;
        }
        uint64_t sum_lo64 = (uint64_t)s_lo;
        uint64_t sum_hi64 = (uint64_t)s_hi;
        if (__builtin_expect(sum_hi64 >= UINT64_MAX - 4ULL || sum_hi64 < sum_lo64, 0)) {
            goto exact_fallback;
        }
        uint64_t w2_lo = UINT64_MAX - sum_hi64;
        uint64_t w2_hi = UINT64_MAX - sum_lo64;

        uint64_t lo[3] = { x.v[3], w1_lo, w2_lo };
        uint64_t hi[3] = { x.v[3], w1_hi, w2_hi };

        uint32_t best = 0u;
        if (lo[1] < lo[best]) best = 1u;
        if (lo[2] < lo[best]) best = 2u;

        for (uint32_t j = 0u; j < 3u; ++j) {
            if (j != best && hi[best] >= lo[j]) {
                goto exact_fallback;
            }
        }
        if (__builtin_expect((lo[best] >> 48) != (hi[best] >> 48), 0)) {
            goto exact_fallback;
        }
        if (x_min_top16_out) *x_min_top16_out = (lo[best] >> 48);
        return best;
    }

exact_fallback:
    if (fb_cnt) (*fb_cnt)++;
    {
        fe64_t x1 = fe64_mul(x, GLV6_SECP_BETA);
        fe64_t x2 = fe64_neg(fe64_add(x, x1));
        fe64_t xmin = x;
        uint32_t best = 0u;
        if (fe64_cmp(x1, xmin) < 0) { xmin = x1; best = 1u; }
        if (fe64_cmp(x2, xmin) < 0) { xmin = x2; best = 2u; }
        if (x_min_top16_out) *x_min_top16_out = (xmin.v[3] >> 48);
        return best;
    }
}

#else /* !defined(__SIZEOF_INT128__) */

static inline fe64_t fe64_norm(fe64_t r) {
    if (fe64_cmp(r, GLV6_SECP_P) < 0) return r;
    kng_fe256_t kr = fe64_to_kng(r), kp = fe64_to_kng(GLV6_SECP_P), out;
    kng_fe_sub(&out, &kr, &kp);
    return fe64_from_kng(&out);
}

static inline fe64_t fe64_add(fe64_t a, fe64_t b) {
    kng_fe256_t ka = fe64_to_kng(a), kb = fe64_to_kng(b), kr;
    kng_fe_add(&kr, &ka, &kb);
    return fe64_from_kng(&kr);
}

static inline fe64_t fe64_sub(fe64_t a, fe64_t b) {
    kng_fe256_t ka = fe64_to_kng(a), kb = fe64_to_kng(b), kr;
    kng_fe_sub(&kr, &ka, &kb);
    return fe64_from_kng(&kr);
}

static inline fe64_t fe64_neg(fe64_t a) {
    kng_fe256_t ka = fe64_to_kng(a), kr;
    kng_fe_neg(&kr, &ka);
    return fe64_from_kng(&kr);
}

static inline fe64_t fe64_mul(fe64_t a, fe64_t b) {
    kng_fe256_t ka = fe64_to_kng(a), kb = fe64_to_kng(b), kr;
    kng_fe_mul(&kr, &ka, &kb);
    return fe64_from_kng(&kr);
}

static inline fe64_t fe64_mul_nr(fe64_t a, fe64_t b) { return fe64_mul(a, b); }
static inline fe64_t fe64_sqr(fe64_t a) { return fe64_mul(a, a); }

static fe64_t fe64_inv(fe64_t a) {
    kng_fe256_t ka = fe64_to_kng(a), kr;
    kng_fe_inv(&kr, &ka);
    return fe64_from_kng(&kr);
}

static inline int fe64_solinas_msb_sign(fe64_t b_signed, fe64_t a, fe64_t b, uint64_t *fb_cnt) {
    if (fb_cnt) (*fb_cnt)++;
    fe64_t y = fe64_neg(fe64_add(b_signed, fe64_mul(a, b)));
    if (fe64_is_zero(y)) return 0;
    return (fe64_cmp(y, GLV6_HALF_P) <= 0) ? 1 : -1;
}

static inline uint32_t fe64_solinas_glv3_argmin(
    fe64_t x,
    uint64_t *x_min_top16_out,
    uint64_t *fb_cnt
) {
    if (fb_cnt) (*fb_cnt)++;
    x = fe64_norm(x);
    fe64_t x1 = fe64_mul(x, GLV6_SECP_BETA);
    fe64_t x2 = fe64_neg(fe64_add(x, x1));
    fe64_t xmin = x;
    uint32_t best = 0u;
    if (fe64_cmp(x1, xmin) < 0) { xmin = x1; best = 1u; }
    if (fe64_cmp(x2, xmin) < 0) { xmin = x2; best = 2u; }
    if (x_min_top16_out) *x_min_top16_out = (xmin.v[3] >> 48);
    return best;
}
#endif

static void fe64_batch_inv_scaled(
    fe64_t *out,
    const fe64_t *in,
    size_t n,
    const fe64_t *root_scale,
    fe64_t *pref
) {
    if (n == 0u) return;
    fe64_t acc = fe64_one();
    size_t first_nz = (size_t)-1;
    for (size_t i = 0u; i < n; ++i) {
        pref[i] = acc;
        if (__builtin_expect(!fe64_is_zero(in[i]), 1)) {
            if (first_nz == (size_t)-1) { acc = in[i]; first_nz = i; }
            else { acc = fe64_mul_nr(acc, in[i]); }
        }
    }
    if (first_nz == (size_t)-1) {
        for (size_t i = 0u; i < n; ++i) out[i] = fe64_zero();
        return;
    }
    fe64_t inv_acc = fe64_inv(acc);
    if (root_scale) inv_acc = fe64_mul_nr(inv_acc, *root_scale);
    for (size_t k = n; k > 0u; --k) {
        size_t i = k - 1u;
        if (__builtin_expect(fe64_is_zero(in[i]), 0)) {
            out[i] = fe64_zero();
        } else if (i == first_nz) {
            out[i] = fe64_norm(inv_acc);
        } else {
            out[i] = fe64_mul_nr(inv_acc, pref[i]);
            inv_acc = fe64_mul_nr(inv_acc, in[i]);
        }
    }
}

/* ============================================================================
 * 4x64-Bit Exact Scalar Arithmetic mod SECP_N
 * ============================================================================ */

static inline fe64_t sc64_norm(fe64_t a) {
    if (__builtin_expect(fe64_cmp(a, GLV6_SECP_N) < 0, 1)) return a;
    uint64_t br = 0ULL;
    fe64_t r;
    for (int i = 0; i < 4; ++i) {
        uint64_t sub = GLV6_SECP_N.v[i] + br;
        uint64_t nb = (a.v[i] < GLV6_SECP_N.v[i]) || (br && a.v[i] == GLV6_SECP_N.v[i]) ? 1ULL : 0ULL;
        r.v[i] = a.v[i] - sub;
        br = nb;
    }
    return r;
}

static inline fe64_t sc64_add(fe64_t a, fe64_t b) {
    uint64_t c = 0ULL;
    fe64_t t;
    for (int i = 0; i < 4; ++i) {
#if defined(__SIZEOF_INT128__)
        glv6_u128_t s = (glv6_u128_t)a.v[i] + b.v[i] + c;
        t.v[i] = (uint64_t)s;
        c = (uint64_t)(s >> 64);
#else
        uint64_t s1 = a.v[i] + b.v[i];
        uint64_t c1 = (s1 < a.v[i]) ? 1ULL : 0ULL;
        uint64_t s2 = s1 + c;
        uint64_t c2 = (s2 < s1) ? 1ULL : 0ULL;
        t.v[i] = s2;
        c = c1 + c2;
#endif
    }
    if (c || fe64_cmp(t, GLV6_SECP_N) >= 0) {
        uint64_t br = 0ULL;
        for (int i = 0; i < 4; ++i) {
            uint64_t sub = GLV6_SECP_N.v[i] + br;
            uint64_t nb = (t.v[i] < GLV6_SECP_N.v[i]) || (br && t.v[i] == GLV6_SECP_N.v[i]) ? 1ULL : 0ULL;
            t.v[i] -= sub;
            br = nb;
        }
    }
    return t;
}

static inline fe64_t sc64_neg(fe64_t a) {
    a = sc64_norm(a);
    if (fe64_is_zero(a)) return a;
    uint64_t br = 0ULL;
    fe64_t r;
    for (int i = 0; i < 4; ++i) {
        uint64_t sub = a.v[i] + br;
        uint64_t nb = (GLV6_SECP_N.v[i] < a.v[i]) || (br && GLV6_SECP_N.v[i] == a.v[i]) ? 1ULL : 0ULL;
        r.v[i] = GLV6_SECP_N.v[i] - sub;
        br = nb;
    }
    return r;
}

static inline fe64_t sc64_sub(fe64_t a, fe64_t b) {
    if (fe64_cmp(a, b) >= 0) {
        uint64_t br = 0ULL;
        fe64_t r;
        for (int i = 0; i < 4; ++i) {
            uint64_t sub = b.v[i] + br;
            uint64_t nb = (a.v[i] < b.v[i]) || (br && a.v[i] == b.v[i]) ? 1ULL : 0ULL;
            r.v[i] = a.v[i] - sub;
            br = nb;
        }
        return sc64_norm(r);
    }
    uint64_t br = 0ULL;
    fe64_t diff;
    for (int i = 0; i < 4; ++i) {
        uint64_t sub = a.v[i] + br;
        uint64_t nb = (b.v[i] < a.v[i]) || (br && b.v[i] == a.v[i]) ? 1ULL : 0ULL;
        diff.v[i] = b.v[i] - sub;
        br = nb;
    }
    return sc64_neg(diff);
}

static fe64_t sc64_mul(fe64_t a, fe64_t b) {
    a = sc64_norm(a);
    b = sc64_norm(b);
#if defined(__SIZEOF_INT128__)
    uint64_t t[8];
    glv6_u128_t c;
    c = (glv6_u128_t)a.v[0] * b.v[0];          t[0] = (uint64_t)c; c >>= 64;
    c += (glv6_u128_t)a.v[0] * b.v[1];         t[1] = (uint64_t)c; c >>= 64;
    c += (glv6_u128_t)a.v[0] * b.v[2];         t[2] = (uint64_t)c; c >>= 64;
    c += (glv6_u128_t)a.v[0] * b.v[3];         t[3] = (uint64_t)c; t[4] = (uint64_t)(c >> 64);

    c = (glv6_u128_t)a.v[1] * b.v[0] + t[1];   t[1] = (uint64_t)c; c >>= 64;
    c += (glv6_u128_t)a.v[1] * b.v[1] + t[2];  t[2] = (uint64_t)c; c >>= 64;
    c += (glv6_u128_t)a.v[1] * b.v[2] + t[3];  t[3] = (uint64_t)c; c >>= 64;
    c += (glv6_u128_t)a.v[1] * b.v[3] + t[4];  t[4] = (uint64_t)c; t[5] = (uint64_t)(c >> 64);

    c = (glv6_u128_t)a.v[2] * b.v[0] + t[2];   t[2] = (uint64_t)c; c >>= 64;
    c += (glv6_u128_t)a.v[2] * b.v[1] + t[3];  t[3] = (uint64_t)c; c >>= 64;
    c += (glv6_u128_t)a.v[2] * b.v[2] + t[4];  t[4] = (uint64_t)c; c >>= 64;
    c += (glv6_u128_t)a.v[2] * b.v[3] + t[5];  t[5] = (uint64_t)c; t[6] = (uint64_t)(c >> 64);

    c = (glv6_u128_t)a.v[3] * b.v[0] + t[3];   t[3] = (uint64_t)c; c >>= 64;
    c += (glv6_u128_t)a.v[3] * b.v[1] + t[4];  t[4] = (uint64_t)c; c >>= 64;
    c += (glv6_u128_t)a.v[3] * b.v[2] + t[5];  t[5] = (uint64_t)c; c >>= 64;
    c += (glv6_u128_t)a.v[3] * b.v[3] + t[6];  t[6] = (uint64_t)c; t[7] = (uint64_t)(c >> 64);

    /* Fold 1: u[0..6] = t[0..3] + t[4..7] * NC (2^256 === NC mod N, NC < 2^129) */
    uint64_t u[7] = { t[0], t[1], t[2], t[3], 0ULL, 0ULL, 0ULL };
    for (int i = 0; i < 4; ++i) {
        glv6_u128_t acc = (glv6_u128_t)u[i] + (glv6_u128_t)t[4 + i] * GLV6_SECP_NC[0];
        u[i] = (uint64_t)acc;
        acc = (acc >> 64) + (glv6_u128_t)u[i + 1] + (glv6_u128_t)t[4 + i] * GLV6_SECP_NC[1];
        u[i + 1] = (uint64_t)acc;
        acc = (acc >> 64) + (glv6_u128_t)u[i + 2] + (glv6_u128_t)t[4 + i]; /* NC[2] == 1 */
        u[i + 2] = (uint64_t)acc;
        uint64_t cy = (uint64_t)(acc >> 64);
        for (int j = i + 3; j < 7 && cy; ++j) {
            glv6_u128_t s = (glv6_u128_t)u[j] + cy;
            u[j] = (uint64_t)s;
            cy = (uint64_t)(s >> 64);
        }
    }

    /* Fold 2: v[0..4] = u[0..3] + u[4..6] * NC */
    uint64_t v[5] = { u[0], u[1], u[2], u[3], 0ULL };
    for (int i = 0; i < 3; ++i) {
        glv6_u128_t acc = (glv6_u128_t)v[i] + (glv6_u128_t)u[4 + i] * GLV6_SECP_NC[0];
        v[i] = (uint64_t)acc;
        acc = (acc >> 64) + (glv6_u128_t)v[i + 1] + (glv6_u128_t)u[4 + i] * GLV6_SECP_NC[1];
        v[i + 1] = (uint64_t)acc;
        acc = (acc >> 64) + (glv6_u128_t)v[i + 2] + (glv6_u128_t)u[4 + i];
        v[i + 2] = (uint64_t)acc;
        uint64_t cy = (uint64_t)(acc >> 64);
        for (int j = i + 3; j < 5 && cy; ++j) {
            glv6_u128_t s = (glv6_u128_t)v[j] + cy;
            v[j] = (uint64_t)s;
            cy = (uint64_t)(s >> 64);
        }
    }

    /* Fold 3: fold v[4] * NC into v[0..3] */
    if (v[4] != 0ULL) {
        glv6_u128_t acc = (glv6_u128_t)v[0] + (glv6_u128_t)v[4] * GLV6_SECP_NC[0];
        v[0] = (uint64_t)acc;
        acc = (acc >> 64) + (glv6_u128_t)v[1] + (glv6_u128_t)v[4] * GLV6_SECP_NC[1];
        v[1] = (uint64_t)acc;
        acc = (acc >> 64) + (glv6_u128_t)v[2] + (glv6_u128_t)v[4];
        v[2] = (uint64_t)acc;
        acc = (acc >> 64) + (glv6_u128_t)v[3];
        v[3] = (uint64_t)acc;
        uint64_t cy = (uint64_t)(acc >> 64);
        if (cy != 0ULL) {
            glv6_u128_t w = (glv6_u128_t)v[0] + (glv6_u128_t)cy * GLV6_SECP_NC[0];
            v[0] = (uint64_t)w;
            w = (w >> 64) + (glv6_u128_t)v[1] + (glv6_u128_t)cy * GLV6_SECP_NC[1];
            v[1] = (uint64_t)w;
            w = (w >> 64) + (glv6_u128_t)v[2] + (glv6_u128_t)cy;
            v[2] = (uint64_t)w;
            v[3] += (uint64_t)(w >> 64);
        }
    }

    fe64_t res = {{ v[0], v[1], v[2], v[3] }};
    return sc64_norm(res);
#else
    fe64_t acc = fe64_zero(), cur = a;
    for (int limb = 0; limb < 4; ++limb) {
        uint64_t w = b.v[limb];
        for (int bit = 0; bit < 64; ++bit) {
            if ((w >> bit) & 1ULL) acc = sc64_add(acc, cur);
            cur = sc64_add(cur, cur);
        }
    }
    return acc;
#endif
}

static bool sc64_inv(fe64_t *r, fe64_t a) {
    a = sc64_norm(a);
    if (fe64_is_zero(a)) {
        *r = fe64_zero();
        return false;
    }
    static const uint64_t N_MINUS_2[4] = {
        0xBFD25E8CD036413FULL, 0xBAAEDCE6AF48A03BULL,
        0xFFFFFFFFFFFFFFFEULL, 0xFFFFFFFFFFFFFFFFULL
    };
    fe64_t res = fe64_one();
    fe64_t base = a;
    for (int limb = 0; limb < 4; ++limb) {
        uint64_t w = N_MINUS_2[limb];
        for (int bit = 0; bit < 64; ++bit) {
            if ((w >> bit) & 1ULL) {
                res = sc64_mul(res, base);
            }
            if (!(limb == 3 && bit == 63)) {
                base = sc64_mul(base, base);
            }
        }
    }
    *r = sc64_norm(res);
    return true;
}

static inline fe64_t sc64_from_i64(int64_t v) {
    if (v >= 0) {
        fe64_t r = {{ (uint64_t)v, 0ULL, 0ULL, 0ULL }};
        return r;
    }
    uint64_t mag = (uint64_t)(-(v + 1)) + 1ULL;
    fe64_t r = {{ mag, 0ULL, 0ULL, 0ULL }};
    return sc64_neg(r);
}

/* ============================================================================
 * Public Constants, Scalar API & Strict Twist-Safe Pubkey Parser
 * ============================================================================ */

void glv6_get_beta(kng_fe256_t *beta1, kng_fe256_t *beta2) {
    if (beta1) *beta1 = fe64_to_kng(GLV6_SECP_BETA);
    if (beta2) *beta2 = fe64_to_kng(GLV6_SECP_BETA2);
}

void glv6_get_lambda(kng_fe256_t *lam1, kng_fe256_t *lam2) {
    if (lam1) *lam1 = fe64_to_kng(GLV6_SECP_LAMBDA);
    if (lam2) *lam2 = fe64_to_kng(GLV6_SECP_LAMBDA2);
}

void glv6_get_secp_n(kng_fe256_t *n_out) {
    if (n_out) *n_out = fe64_to_kng(GLV6_SECP_N);
}

void glv6_fe_to_fixed64_hex(char out65[65], const kng_fe256_t *a) {
    if (!out65) return;
    if (!a) {
        memset(out65, '0', 64u);
        out65[64] = '\0';
        return;
    }
    kng_fe_to_hex(out65, a);
}

void glv6_sc256_add(kng_fe256_t *r, const kng_fe256_t *a, const kng_fe256_t *b) {
    if (!r || !a || !b) return;
    *r = fe64_to_kng(sc64_add(sc64_norm(fe64_from_kng(a)), sc64_norm(fe64_from_kng(b))));
}

void glv6_sc256_sub(kng_fe256_t *r, const kng_fe256_t *a, const kng_fe256_t *b) {
    if (!r || !a || !b) return;
    *r = fe64_to_kng(sc64_sub(sc64_norm(fe64_from_kng(a)), sc64_norm(fe64_from_kng(b))));
}

void glv6_sc256_neg(kng_fe256_t *r, const kng_fe256_t *a) {
    if (!r || !a) return;
    *r = fe64_to_kng(sc64_neg(fe64_from_kng(a)));
}

void glv6_sc256_mul(kng_fe256_t *r, const kng_fe256_t *a, const kng_fe256_t *b) {
    if (!r || !a || !b) return;
    *r = fe64_to_kng(sc64_mul(fe64_from_kng(a), fe64_from_kng(b)));
}

bool glv6_sc256_inv(kng_fe256_t *r, const kng_fe256_t *a) {
    if (!r || !a) return false;
    fe64_t inv;
    if (!sc64_inv(&inv, fe64_from_kng(a))) {
        kng_fe_zero(r);
        return false;
    }
    *r = fe64_to_kng(inv);
    return true;
}

uint32_t glv6_fe_solinas_glv3_argmin(const kng_fe256_t *x, uint64_t *x_min_top16_out) {
    if (!x) {
        if (x_min_top16_out) *x_min_top16_out = 0ULL;
        return 0u;
    }
    return fe64_solinas_glv3_argmin(fe64_from_kng(x), x_min_top16_out, NULL);
}

bool glv6_is_on_secp256k1(const kng_affine_t *pt) {
    if (!pt || pt->inf) return false;
    fe64_t x = fe64_from_kng(&pt->x);
    fe64_t y = fe64_from_kng(&pt->y);
    if (fe64_cmp(x, GLV6_SECP_P) >= 0 || fe64_cmp(y, GLV6_SECP_P) >= 0) return false;
    fe64_t seven = {{ 7ULL, 0ULL, 0ULL, 0ULL }};
    fe64_t y2  = fe64_sqr(y);
    fe64_t x2  = fe64_sqr(x);
    fe64_t x3  = fe64_mul(x2, x);
    fe64_t rhs = fe64_add(x3, seven);
    return fe64_eq(y2, rhs);
}

bool glv6_parse_pubkey_strict(kng_affine_t *out, const char *hex) {
    if (!out) return false;
    kng_fe_zero(&out->x);
    kng_fe_zero(&out->y);
    out->inf = 1u;
    if (!hex) return false;
    if (hex[0] == '0' && (hex[1] == 'x' || hex[1] == 'X')) hex += 2;
    size_t len = strlen(hex);
    if (len == 66u) {
        if (hex[0] != '0' || (hex[1] != '2' && hex[1] != '3')) return false;
        kng_affine_t pt;
        if (!kng_decompress_pubkey(&pt, hex)) return false;
        if (!glv6_is_on_secp256k1(&pt)) return false;
        *out = pt;
        return true;
    }
    if (len == 130u) {
        if (hex[0] != '0' || hex[1] != '4') return false;
        char xbuf[65], ybuf[65];
        memcpy(xbuf, hex + 2, 64u);
        xbuf[64] = '\0';
        memcpy(ybuf, hex + 66, 64u);
        ybuf[64] = '\0';
        kng_affine_t pt;
        if (!kng_fe_from_hex(&pt.x, xbuf) || !kng_fe_from_hex(&pt.y, ybuf)) return false;
        pt.inf = 0u;
        if (!glv6_is_on_secp256k1(&pt)) return false;
        *out = pt;
        return true;
    }
    return false;
}

/* ============================================================================
 * Fast 4x64 Jacobian Arithmetic + Precomputed 4-Bit Comb for G / Q
 * ============================================================================ */

static jac64_t jac64_double(jac64_t p) {
    if (p.inf || fe64_is_zero(p.y)) {
        jac64_t inf = { fe64_zero(), fe64_zero(), fe64_one(), 1u };
        return inf;
    }
    fe64_t xx   = fe64_sqr(p.x);
    fe64_t yy   = fe64_sqr(p.y);
    fe64_t yyyy = fe64_sqr(yy);

    fe64_t t  = fe64_mul(p.x, yy);
    fe64_t s  = fe64_add(t, t);
    s = fe64_add(s, s);

    fe64_t m  = fe64_add(xx, xx);
    m = fe64_add(m, xx);

    fe64_t rx = fe64_sub(fe64_sub(fe64_sqr(m), s), s);
    fe64_t y8 = fe64_add(yyyy, yyyy);
    y8 = fe64_add(y8, y8);
    y8 = fe64_add(y8, y8);
    fe64_t ry = fe64_sub(fe64_mul(m, fe64_sub(s, rx)), y8);
    fe64_t rz = fe64_mul(p.y, p.z);
    rz = fe64_add(rz, rz);

    jac64_t r = { rx, ry, rz, 0u };
    return r;
}

static jac64_t jac64_madd(jac64_t p, aff64_t q) {
    if (q.inf) return p;
    if (p.inf) {
        jac64_t r = { q.x, q.y, fe64_one(), 0u };
        return r;
    }
    fe64_t z1z1 = fe64_sqr(p.z);
    fe64_t u2   = fe64_mul(q.x, z1z1);
    fe64_t s2   = fe64_mul(fe64_mul(q.y, p.z), z1z1);
    fe64_t h    = fe64_sub(u2, p.x);
    fe64_t rr   = fe64_sub(s2, p.y);

    if (fe64_is_zero(h)) {
        if (fe64_is_zero(rr)) return jac64_double(p);
        jac64_t inf = { fe64_zero(), fe64_zero(), fe64_one(), 1u };
        return inf;
    }

    fe64_t hh  = fe64_sqr(h);
    fe64_t hhh = fe64_mul(h, hh);
    fe64_t v   = fe64_mul(p.x, hh);
    fe64_t rx  = fe64_sub(fe64_sub(fe64_sub(fe64_sqr(rr), hhh), v), v);
    fe64_t ry  = fe64_sub(fe64_mul(rr, fe64_sub(v, rx)), fe64_mul(p.y, hhh));
    fe64_t rz  = fe64_mul(p.z, h);

    jac64_t r = { rx, ry, rz, 0u };
    return r;
}

static aff64_t aff64_add(aff64_t a, aff64_t b) {
    if (a.inf) return b;
    if (b.inf) return a;
    if (fe64_eq(a.x, b.x)) {
        if (fe64_is_zero(fe64_add(a.y, b.y))) {
            aff64_t inf = { fe64_zero(), fe64_zero(), 1u };
            return inf;
        }
        jac64_t jp = { a.x, a.y, fe64_one(), 0u };
        jac64_t jr = jac64_double(jp);
        if (jr.inf || fe64_is_zero(jr.z)) {
            aff64_t inf = { fe64_zero(), fe64_zero(), 1u };
            return inf;
        }
        fe64_t zi = fe64_inv(jr.z);
        fe64_t z2 = fe64_sqr(zi);
        fe64_t z3 = fe64_mul(z2, zi);
        aff64_t res = { fe64_mul(jr.x, z2), fe64_mul(jr.y, z3), 0u };
        return res;
    }
    fe64_t dx  = fe64_sub(b.x, a.x);
    fe64_t dy  = fe64_sub(b.y, a.y);
    fe64_t inv = fe64_inv(dx);
    fe64_t lam = fe64_mul(dy, inv);
    fe64_t x3  = fe64_sub(fe64_sub(fe64_sqr(lam), a.x), b.x);
    fe64_t y3  = fe64_sub(fe64_mul(lam, fe64_sub(a.x, x3)), a.y);
    aff64_t res = { x3, y3, 0u };
    return res;
}

/* Precomputed 64x15 4-bit comb table for arbitrary base P (zero doublings on mul!) */
typedef struct {
    aff64_t tbl[64][15]; /* tbl[i][d-1] = (d * 16^i) * P for d in [1..15] */
} glv6_comb4_t;

static void glv6_build_comb4(glv6_comb4_t *out, aff64_t base) {
    jac64_t *jpts = (jac64_t *)malloc(64u * 15u * sizeof(jac64_t));
    fe64_t  *zs   = (fe64_t *)malloc(64u * 15u * sizeof(fe64_t));
    fe64_t  *invs = (fe64_t *)malloc(64u * 15u * sizeof(fe64_t));
    fe64_t  *pref = (fe64_t *)malloc(64u * 15u * sizeof(fe64_t));
    if (!jpts || !zs || !invs || !pref) {
        free(jpts); free(zs); free(invs); free(pref);
        memset(out, 0, sizeof(*out));
        return;
    }

    aff64_t cur_base = base;
    for (uint32_t i = 0u; i < 64u; ++i) {
        jac64_t acc = { cur_base.x, cur_base.y, fe64_one(), cur_base.inf };
        jpts[i * 15u] = acc;
        zs[i * 15u]   = acc.inf ? fe64_zero() : acc.z;
        for (uint32_t d = 1u; d < 15u; ++d) {
            acc = jac64_madd(acc, cur_base);
            jpts[i * 15u + d] = acc;
            zs[i * 15u + d]   = acc.inf ? fe64_zero() : acc.z;
        }
        if (i + 1u < 64u) {
            /* 16 * cur_base = 15 * cur_base + cur_base */
            jac64_t next_b = jac64_madd(acc, cur_base);
            if (next_b.inf || fe64_is_zero(next_b.z)) {
                cur_base.inf = 1u;
            } else {
                fe64_t zi = fe64_inv(next_b.z);
                fe64_t z2 = fe64_sqr(zi);
                fe64_t z3 = fe64_mul(z2, zi);
                cur_base.x   = fe64_mul(next_b.x, z2);
                cur_base.y   = fe64_mul(next_b.y, z3);
                cur_base.inf = 0u;
            }
        }
    }

    fe64_batch_inv_scaled(invs, zs, 64u * 15u, NULL, pref);
    for (uint32_t i = 0u; i < 64u; ++i) {
        for (uint32_t d = 0u; d < 15u; ++d) {
            uint32_t idx = i * 15u + d;
            if (jpts[idx].inf || fe64_is_zero(invs[idx])) {
                out->tbl[i][d].x   = fe64_zero();
                out->tbl[i][d].y   = fe64_zero();
                out->tbl[i][d].inf = 1u;
            } else {
                fe64_t zi = invs[idx];
                fe64_t z2 = fe64_sqr(zi);
                fe64_t z3 = fe64_mul(z2, zi);
                out->tbl[i][d].x   = fe64_mul(jpts[idx].x, z2);
                out->tbl[i][d].y   = fe64_mul(jpts[idx].y, z3);
                out->tbl[i][d].inf = 0u;
            }
        }
    }

    free(jpts); free(zs); free(invs); free(pref);
}

static glv6_comb4_t g_comb_G;
#if !defined(_WIN32)
static pthread_once_t g_comb_G_once = PTHREAD_ONCE_INIT;
static void glv6_init_comb_G_impl(void) {
    aff64_t G = { GLV6_SECP_GX, GLV6_SECP_GY, 0u };
    glv6_build_comb4(&g_comb_G, G);
}
static const glv6_comb4_t *glv6_get_comb_G(void) {
    pthread_once(&g_comb_G_once, glv6_init_comb_G_impl);
    return &g_comb_G;
}
#else
static volatile LONG g_comb_G_done = 0;
static const glv6_comb4_t *glv6_get_comb_G(void) {
    if (InterlockedCompareExchange(&g_comb_G_done, 1, 0) == 0) {
        aff64_t G = { GLV6_SECP_GX, GLV6_SECP_GY, 0u };
        glv6_build_comb4(&g_comb_G, G);
        MemoryBarrier();
        g_comb_G_done = 2;
    } else {
        while (g_comb_G_done != 2) { Sleep(0); }
    }
    return &g_comb_G;
}
#endif

static jac64_t glv6_comb4_mul_jac(fe64_t k, const glv6_comb4_t *comb) {
    jac64_t acc = { fe64_zero(), fe64_zero(), fe64_one(), 1u };
    for (int limb = 0; limb < 4; ++limb) {
        uint64_t w = k.v[limb];
        for (int nib = 0; nib < 16; ++nib) {
            uint32_t d = (uint32_t)((w >> (nib * 4)) & 0xFULL);
            if (d != 0u) {
                acc = jac64_madd(acc, comb->tbl[limb * 16 + nib][d - 1u]);
            }
        }
    }
    return acc;
}

static jac64_t glv6_win4_mul_jac(fe64_t k, aff64_t base) {
    if (base.inf || fe64_is_zero(k)) {
        jac64_t inf = { fe64_zero(), fe64_zero(), fe64_one(), 1u };
        return inf;
    }
    jac64_t wjac[16];
    aff64_t waff[16];
    wjac[0] = (jac64_t){ fe64_zero(), fe64_zero(), fe64_one(), 1u };
    wjac[1] = (jac64_t){ base.x, base.y, fe64_one(), 0u };
    for (int i = 2; i < 16; ++i) wjac[i] = jac64_madd(wjac[i - 1], base);

    fe64_t zs[16], invs[16], pref[16];
    for (int i = 0; i < 16; ++i) zs[i] = wjac[i].inf ? fe64_zero() : wjac[i].z;
    fe64_batch_inv_scaled(invs, zs, 16u, NULL, pref);
    waff[0] = (aff64_t){ fe64_zero(), fe64_zero(), 1u };
    for (int i = 1; i < 16; ++i) {
        fe64_t zi = invs[i];
        fe64_t z2 = fe64_sqr(zi);
        fe64_t z3 = fe64_mul(z2, zi);
        waff[i] = (aff64_t){ fe64_mul(wjac[i].x, z2), fe64_mul(wjac[i].y, z3), 0u };
    }

    jac64_t acc = { fe64_zero(), fe64_zero(), fe64_one(), 1u };
    for (int limb = 3; limb >= 0; --limb) {
        uint64_t val = k.v[limb];
        for (int nib_idx = 15; nib_idx >= 0; --nib_idx) {
            if (!acc.inf) {
                acc = jac64_double(acc);
                acc = jac64_double(acc);
                acc = jac64_double(acc);
                acc = jac64_double(acc);
            }
            uint32_t nib = (uint32_t)((val >> (nib_idx * 4)) & 0xFULL);
            if (nib != 0u) acc = jac64_madd(acc, waff[nib]);
        }
    }
    return acc;
}

static aff64_t jac64_to_affine(jac64_t j) {
    if (j.inf || fe64_is_zero(j.z)) {
        aff64_t inf = { fe64_zero(), fe64_zero(), 1u };
        return inf;
    }
    fe64_t zi = fe64_inv(j.z);
    fe64_t z2 = fe64_sqr(zi);
    fe64_t z3 = fe64_mul(z2, zi);
    aff64_t r = { fe64_mul(j.x, z2), fe64_mul(j.y, z3), 0u };
    return r;
}

/* Fast [c0 + c1*lambda]G for signed |c0|, |c1| <= 2^32 using GLV-2 + comb_G */
static jac64_t glv6_eisenstein_mul_G_jac(int64_t c0, int64_t c1, const glv6_comb4_t *comb_G) {
    jac64_t acc = { fe64_zero(), fe64_zero(), fe64_one(), 1u };
    if (c0 != 0) {
        bool neg = (c0 < 0);
        uint64_t mag = neg ? (uint64_t)(-(c0 + 1)) + 1ULL : (uint64_t)c0;
        for (int nib = 0; nib < 16 && mag > 0ULL; ++nib) {
            uint32_t d = (uint32_t)(mag & 0xFULL);
            mag >>= 4;
            if (d != 0u) {
                aff64_t pt = comb_G->tbl[nib][d - 1u];
                if (neg) pt.y = fe64_neg(pt.y);
                acc = jac64_madd(acc, pt);
            }
        }
    }
    if (c1 != 0) {
        bool neg = (c1 < 0);
        uint64_t mag = neg ? (uint64_t)(-(c1 + 1)) + 1ULL : (uint64_t)c1;
        for (int nib = 0; nib < 16 && mag > 0ULL; ++nib) {
            uint32_t d = (uint32_t)(mag & 0xFULL);
            mag >>= 4;
            if (d != 0u) {
                aff64_t pt = comb_G->tbl[nib][d - 1u];
                pt.x = fe64_mul(pt.x, GLV6_SECP_BETA);
                if (neg) pt.y = fe64_neg(pt.y);
                acc = jac64_madd(acc, pt);
            }
        }
    }
    return acc;
}

/* ============================================================================
 * Jump Table, Spawner, DP Canonicalizer & Collision Solver
 * ============================================================================ */

static uint64_t eisenstein_radius(uint32_t eisenstein_bits) {
    if (eisenstein_bits == 0u) return 0ULL;
    if (eisenstein_bits >= 64u) return (1ULL << 32);
    if ((eisenstein_bits & 1u) == 0u) return (1ULL << (eisenstein_bits >> 1));
    double r = ldexp(1.0, (int)(eisenstein_bits >> 1)) * 1.4142135623730950488;
    uint64_t ru = (uint64_t)llround(r);
    return (ru > 0ULL) ? ru : 1ULL;
}

static fe64_t glv6_rand_scalar256(uint64_t *rng_state) {
    for (;;) {
        fe64_t s;
        for (int i = 0; i < 4; ++i) {
            *rng_state += 0x9e3779b97f4a7c15ULL;
            s.v[i] = glv6_mix64(*rng_state);
        }
        if (fe64_cmp(s, GLV6_SECP_N) < 0 && !fe64_is_zero(s)) {
            return s;
        }
    }
}

bool glv6_build_jump_table(
    glv6_jump_table_t *out,
    const kng_affine_t *target_Q,
    uint32_t eisenstein_bits,
    uint32_t planned_walkers,
    uint64_t seed
) {
    if (!out || !target_Q || !glv6_is_on_secp256k1(target_Q)) return false;
    memset(out, 0, sizeof(*out));

    uint64_t s = (seed != 0ULL) ? seed : 0x474C56364A554D50ULL;
    s = glv6_mix64(s ^ ((uint64_t)eisenstein_bits << 32) ^ 0x13579BDF2468ACE0ULL);

    const glv6_comb4_t *comb_G = glv6_get_comb_G();
    aff64_t q_aff = aff64_from_kng(target_Q);
    const fe64_t betas[3] = { fe64_one(), GLV6_SECP_BETA, GLV6_SECP_BETA2 };
    const fe64_t lams[3]  = { fe64_one(), GLV6_SECP_LAMBDA, GLV6_SECP_LAMBDA2 };

    uint64_t delta = 1ULL;
    if (eisenstein_bits > 0u) {
        uint64_t R = eisenstein_radius(eisenstein_bits);
        double R_d = (double)R;
        double w_d = (double)((planned_walkers > 0u) ? planned_walkers : 1u);
        double inner = (4.0 * R_d) / w_d;
        if (inner < 64.0) inner = 64.0;
        double d_dbl = R_d / sqrt(inner);
        delta = (d_dbl >= 1.0) ? (uint64_t)llround(d_dbl) : 1ULL;
        if (delta < 1ULL) delta = 1ULL;
    }

    for (uint32_t h = 0u; h < GLV6_MJ; ++h) {
        fe64_t ja0 = fe64_zero();
        fe64_t jb0 = fe64_zero();
        aff64_t jp = { fe64_zero(), fe64_zero(), 1u };

        for (uint32_t attempt = 0u; attempt < 256u; ++attempt) {
            if (eisenstein_bits == 0u) {
                if ((h & 1u) == 0u) {
                    ja0 = glv6_rand_scalar256(&s);
                    jb0 = fe64_zero();
                    jp  = jac64_to_affine(glv6_comb4_mul_jac(ja0, comb_G));
                } else {
                    ja0 = fe64_zero();
                    jb0 = glv6_rand_scalar256(&s);
                    jp  = jac64_to_affine(glv6_win4_mul_jac(jb0, q_aff));
                }
            } else {
                uint64_t span = delta + (uint64_t)(attempt / 4u);
                if (span < 1ULL) span = 1ULL;
                uint64_t r0 = glv6_mix64(s + (uint64_t)h * 131ULL + (uint64_t)attempt * 17ULL + 1ULL);
                uint64_t r1 = glv6_mix64(r0 ^ 0x9e3779b97f4a7c15ULL);
                s = r1;

                uint64_t lo_mag = (span >= 4u) ? (span / 4u) : 1ULL;
                uint64_t width  = (span >= lo_mag) ? (span - lo_mag + 1ULL) : 1ULL;
                int64_t  uh = (int64_t)(lo_mag + (r0 % width));
                int64_t  vh = (int64_t)(lo_mag + (r1 % width));
                if ((r0 >> 63) & 1ULL) uh = -uh;
                if ((r1 >> 63) & 1ULL) vh = -vh;
                /* Guarantee coprime generator mix on h == 0 */
                if (h == 0u && attempt == 0u && ((uh & 1LL) == 0LL)) {
                    uh += (uh >= 0) ? 1LL : -1LL;
                }

                fe64_t u_sc = sc64_from_i64(uh);
                fe64_t v_sc = sc64_from_i64(vh);
                ja0 = sc64_add(u_sc, sc64_mul(v_sc, GLV6_SECP_LAMBDA));
                jb0 = fe64_zero();
                if (fe64_is_zero(ja0)) continue;
                jp  = jac64_to_affine(glv6_eisenstein_mul_G_jac(uh, vh, comb_G));
            }

            if (jp.inf || fe64_is_zero(jp.x)) continue;
            bool dup = false;
            for (uint32_t hp = 0u; hp < h; ++hp) {
                for (uint32_t rp = 0u; rp < 3u; ++rp) {
                    if (fe64_eq(jp.x, fe64_from_kng(&out->j_rot[hp][rp].x))) {
                        dup = true;
                        break;
                    }
                }
                if (dup) break;
            }
            if (!dup) break;
        }

        if (jp.inf) return false;

        fe64_t neg_y = fe64_neg(jp.y);
        out->j_neg_y[h] = fe64_to_kng(neg_y);
        for (uint32_t r = 0u; r < 3u; ++r) {
            aff64_t jr = {
                (r == 0u) ? jp.x : fe64_mul(betas[r], jp.x),
                jp.y,
                0u
            };
            out->j_rot[h][r]  = aff64_to_kng(jr);
            out->ja_rot[h][r] = fe64_to_kng(sc64_mul(lams[r], ja0));
            out->jb_rot[h][r] = fe64_to_kng(sc64_mul(lams[r], jb0));
        }
    }
    return true;
}

static void glv6_derive_walker_scalars(
    fe64_t *wa_out,
    fe64_t *wb_out,
    int64_t *c0_out,
    int64_t *c1_out,
    uint32_t eisenstein_bits,
    uint32_t walker_idx,
    uint64_t seed
) {
    uint64_t s = (seed != 0ULL) ? seed : 0x535041574E36ULL;
    uint64_t r0 = glv6_mix64(s ^ ((uint64_t)walker_idx * 0x9e3779b97f4a7c15ULL) ^ 0xA5A5F0F012345678ULL);

    if (eisenstein_bits == 0u) {
        *wa_out = glv6_rand_scalar256(&r0);
        *wb_out = glv6_rand_scalar256(&r0);
        *c0_out = 0;
        *c1_out = 0;
        return;
    }

    uint64_t R = eisenstein_radius(eisenstein_bits);
    uint64_t half_R = R >> 1;
    if (half_R < 1ULL) half_R = 1ULL;
    uint64_t span = 2ULL * half_R + 1ULL;

    uint64_t r1 = glv6_mix64(r0 + 0xbf58476d1ce4e5b9ULL);
    int64_t c0 = (int64_t)(r0 % span) - (int64_t)half_R;
    int64_t c1 = (int64_t)(r1 % span) - (int64_t)half_R;
    if ((walker_idx & 1u) == 0u && c0 == 0 && c1 == 0) {
        c0 = 1;
    }

    fe64_t wa = sc64_add(sc64_from_i64(c0), sc64_mul(sc64_from_i64(c1), GLV6_SECP_LAMBDA));
    fe64_t wb = fe64_zero();
    if ((walker_idx & 1u) != 0u) {
        wb.v[0] = 1ULL;
    }
    *wa_out = wa;
    *wb_out = wb;
    *c0_out = c0;
    *c1_out = c1;
}

void glv6_spawn_walker_point(
    kng_affine_t *pt_out,
    kng_fe256_t *wa_out,
    kng_fe256_t *wb_out,
    const kng_affine_t *target_Q,
    uint32_t eisenstein_bits,
    uint32_t walker_idx,
    uint64_t seed
) {
    if (!pt_out || !wa_out || !wb_out || !target_Q) return;
    fe64_t wa, wb;
    int64_t c0 = 0, c1 = 0;
    glv6_derive_walker_scalars(&wa, &wb, &c0, &c1, eisenstein_bits, walker_idx, seed);

    const glv6_comb4_t *comb_G = glv6_get_comb_G();
    aff64_t q_aff = aff64_from_kng(target_Q);

    jac64_t jpt;
    if (eisenstein_bits == 0u) {
        jac64_t jg = glv6_comb4_mul_jac(wa, comb_G);
        jac64_t jq = glv6_win4_mul_jac(wb, q_aff);
        aff64_t pg = jac64_to_affine(jg);
        aff64_t pq = jac64_to_affine(jq);
        aff64_t pt = aff64_add(pg, pq);
        if (pt.inf) {
            fe64_t one = fe64_one();
            wa = sc64_add(wa, one);
            aff64_t G = { GLV6_SECP_GX, GLV6_SECP_GY, 0u };
            pt = aff64_add(pt, G);
        }
        *pt_out = aff64_to_kng(pt);
        *wa_out = fe64_to_kng(wa);
        *wb_out = fe64_to_kng(wb);
        return;
    }

    jpt = glv6_eisenstein_mul_G_jac(c0, c1, comb_G);
    if ((walker_idx & 1u) != 0u) {
        jpt = jac64_madd(jpt, q_aff);
    }
    aff64_t pt = jac64_to_affine(jpt);
    if (pt.inf) {
        fe64_t one = fe64_one();
        wa = sc64_add(wa, one);
        aff64_t G = { GLV6_SECP_GX, GLV6_SECP_GY, 0u };
        pt = aff64_add(pt, G);
    }
    *pt_out = aff64_to_kng(pt);
    *wa_out = fe64_to_kng(wa);
    *wb_out = fe64_to_kng(wb);
}

void glv6_canonicalize_dp(
    glv6_dp_t *dp_out,
    const kng_affine_t *pt,
    const kng_fe256_t *wa,
    const kng_fe256_t *wb
) {
    if (!dp_out || !pt || !wa || !wb) return;
    fe64_t x0 = fe64_norm(fe64_from_kng(&pt->x));
    fe64_t y  = fe64_norm(fe64_from_kng(&pt->y));
    fe64_t x1 = fe64_mul(GLV6_SECP_BETA, x0);
    fe64_t x2 = fe64_neg(fe64_add(x0, x1));

    fe64_t x_min = x0;
    uint32_t a_star = 0u;
    if (fe64_cmp(x1, x_min) < 0) { x_min = x1; a_star = 1u; }
    if (fe64_cmp(x2, x_min) < 0) { x_min = x2; a_star = 2u; }

    fe64_t wa64 = sc64_norm(fe64_from_kng(wa));
    fe64_t wb64 = sc64_norm(fe64_from_kng(wb));
    fe64_t ca, cb;
    if (a_star == 0u) {
        ca = wa64;
        cb = wb64;
    } else if (a_star == 1u) {
        ca = sc64_mul(GLV6_SECP_LAMBDA, wa64);
        cb = sc64_mul(GLV6_SECP_LAMBDA, wb64);
    } else {
        ca = sc64_mul(GLV6_SECP_LAMBDA2, wa64);
        cb = sc64_mul(GLV6_SECP_LAMBDA2, wb64);
    }

    if (fe64_cmp(y, GLV6_HALF_P) > 0) {
        ca = sc64_neg(ca);
        cb = sc64_neg(cb);
    }

    dp_out->x_min = fe64_to_kng(x_min);
    dp_out->ca    = fe64_to_kng(ca);
    dp_out->cb    = fe64_to_kng(cb);
}

bool glv6_solve_collision(
    kng_fe256_t *k_out,
    const glv6_dp_t *dp1,
    const glv6_dp_t *dp2,
    const kng_affine_t *target_Q
) {
    if (!k_out || !dp1 || !dp2 || !target_Q || target_Q->inf) return false;
    if (!kng_fe_eq(&dp1->x_min, &dp2->x_min)) return false;

    fe64_t ca1 = sc64_norm(fe64_from_kng(&dp1->ca));
    fe64_t cb1 = sc64_norm(fe64_from_kng(&dp1->cb));
    fe64_t ca2 = sc64_norm(fe64_from_kng(&dp2->ca));
    fe64_t cb2 = sc64_norm(fe64_from_kng(&dp2->cb));

    fe64_t db = sc64_sub(cb2, cb1);
    if (fe64_is_zero(db)) return false;
    fe64_t da = sc64_sub(ca1, ca2);
    fe64_t inv_db;
    if (!sc64_inv(&inv_db, db)) return false;

    fe64_t k_base = sc64_mul(da, inv_db);
    const glv6_comb4_t *comb_G = glv6_get_comb_G();
    const fe64_t lams[3] = { fe64_one(), GLV6_SECP_LAMBDA, GLV6_SECP_LAMBDA2 };
    aff64_t q_target = aff64_from_kng(target_Q);

    for (int r = 0; r < 3; ++r) {
        fe64_t k_pos = (r == 0) ? k_base : sc64_mul(lams[r], k_base);
        for (int s = 0; s < 2; ++s) {
            fe64_t k_cand = (s == 0) ? k_pos : sc64_neg(k_pos);
            if (fe64_is_zero(k_cand)) continue;
            aff64_t q_chk = jac64_to_affine(glv6_comb4_mul_jac(k_cand, comb_G));
            if (!q_chk.inf && fe64_eq(q_chk.x, q_target.x) && fe64_eq(q_chk.y, q_target.y)) {
                *k_out = fe64_to_kng(k_cand);
                return true;
            }
        }
    }
    return false;
}

/* ============================================================================
 * Multi-Threaded CPU Covariant GLV-6 + Multi-Root Tree-Batched Implicit-y Solver
 * ============================================================================ */

#define GLV6_DP_SHARDS          64u
#define GLV6_DP_SLOTS_PER_SHARD 4096u
#define GLV6_DP_PROBE_MAX       64u
#define GLV6_RING_SZ            32u

typedef struct {
    fe64_t   x_min;
    fe64_t   ca;
    fe64_t   cb;
    uint8_t  used;
} glv6_dp_slot_t;

typedef struct {
#if !defined(_WIN32)
    pthread_mutex_t mu;
#endif
    glv6_dp_slot_t *slots;
    uint32_t        evict_cursor;
} glv6_dp_shard_t;

typedef struct {
    fe64_t   x;
    fe64_t   y0;
    fe64_t   lam_prev;
    fe64_t   wa;
    fe64_t   wb;
    uint64_t top16;
    uint32_t a_star;
    uint32_t u_prev;
    uint32_t s_prev;
    uint32_t h;
    uint32_t rot;
    uint32_t s;
    uint32_t sj;
    uint8_t  has_lam;
} glv6_snap_t;

typedef struct {
    const glv6_config_t *cfg;
    kng_affine_t         target_Q;
    uint32_t             eisenstein_bits;
    uint32_t             dp_bits;
    uint64_t             dp_mask;
    uint32_t             nw_per_thread;
    bool                 use_implicit_y;
    bool                 bench_only;
    uint64_t             max_trail;
    uint64_t             max_steps;
    double               deadline_ms;
    uint32_t             n_threads;
    uint64_t             run_seed;

    /* Shared precomputed jump & multi-root tree tables */
    glv6_jump_table_t    jtbl;
    fe64_t               A[GLV6_U];
    fe64_t               B[GLV6_MJ];
    fe64_t               B_neg[GLV6_MJ];
    fe64_t               ja64[GLV6_MJ][3];
    fe64_t               jb64[GLV6_MJ][3];
    bool                 ja_zero[GLV6_MJ];
    bool                 jb_zero[GLV6_MJ];
    uint16_t             pair_bkt[GLV6_U][GLV6_U];
    fe64_t               S_b[GLV6_K_TOT];
    fe64_t               C_tbl[GLV6_SJ][GLV6_SJ];
    glv6_comb4_t        *comb_Q; /* only allocated when eisenstein_bits == 0 */

    /* Shared sharded DP hash table */
    glv6_dp_shard_t      shards[GLV6_DP_SHARDS];
    glv6_dp_slot_t      *dp_storage;

    /* Synchronization & result */
    glv6_atomic_int_t    stop_now;
    glv6_atomic_u64_t    total_steps;
    glv6_atomic_u64_t    dps_stored;
    glv6_atomic_u64_t    u64_muls;
    glv6_atomic_u64_t    spawn_seq;
#if !defined(_WIN32)
    pthread_mutex_t      result_mu;
#endif
    bool                 solved;
    kng_fe256_t          found_key;
} glv6_solve_ctx_t;

typedef struct {
    fe64_t     *W_x;
    fe64_t     *W_y0;
    fe64_t     *W_lam;
    fe64_t     *wa;
    fe64_t     *wb;
    uint64_t   *wlen;
    fe64_t     *brent_x;
    uint64_t   *brent_pwr;
    uint64_t   *brent_lam;
    fe64_t    (*ring_x)[GLV6_RING_SZ];
    uint32_t   *ring_pos;
    uint32_t   *ring_cnt;
    uint32_t   *W_u_prev;
    uint32_t   *W_s_prev;
    uint8_t    *W_has_lam;
    uint8_t    *W_inf;
    uint8_t    *has_prev;
    uint8_t    *brent_cycle;
    uint8_t    *force_resp;
    glv6_snap_t *prev;
    glv6_snap_t *prev2;
    glv6_snap_t *cur;

    uint32_t   *step_u;
    uint32_t   *step_s;
    uint32_t   *step_sj;
    uint8_t    *step_did_esc;
    uint8_t    *step_dx_zero;
    uint8_t    *step_inv_back;
    uint32_t   *flat_item;
    uint8_t    *resp_flag;
    uint32_t   *resp_slot;
    jac64_t    *resp_jac;

    fe64_t     *dx_arr;
    fe64_t     *pref_arr;
    fe64_t     *inv_arr;
    int32_t    *bkt_next;
    int32_t     bkt_head[GLV6_K_TOT];
    uint32_t    bkt_to_slot[GLV6_K_TOT];
    uint32_t    act_bkt_id[GLV6_K_TOT];
    fe64_t      bkt_prod[GLV6_K_TOT];
    fe64_t      bkt_inv[GLV6_K_TOT];
    fe64_t      bkt_pref[GLV6_K_TOT];
} glv6_thread_ws_t;

static bool glv6_ws_alloc(glv6_thread_ws_t *ws, uint32_t nw) {
    memset(ws, 0, sizeof(*ws));
    size_t n1 = (size_t)nw;
    size_t n2 = (size_t)nw * 2u;

    ws->W_x         = (fe64_t *)calloc(n1, sizeof(fe64_t));
    ws->W_y0        = (fe64_t *)calloc(n1, sizeof(fe64_t));
    ws->W_lam       = (fe64_t *)calloc(n1, sizeof(fe64_t));
    ws->wa          = (fe64_t *)calloc(n1, sizeof(fe64_t));
    ws->wb          = (fe64_t *)calloc(n1, sizeof(fe64_t));
    ws->wlen        = (uint64_t *)calloc(n1, sizeof(uint64_t));
    ws->brent_x     = (fe64_t *)calloc(n1, sizeof(fe64_t));
    ws->brent_pwr   = (uint64_t *)calloc(n1, sizeof(uint64_t));
    ws->brent_lam   = (uint64_t *)calloc(n1, sizeof(uint64_t));
    ws->ring_x      = (fe64_t (*)[GLV6_RING_SZ])calloc(n1, sizeof(fe64_t[GLV6_RING_SZ]));
    ws->ring_pos    = (uint32_t *)calloc(n1, sizeof(uint32_t));
    ws->ring_cnt    = (uint32_t *)calloc(n1, sizeof(uint32_t));
    ws->W_u_prev    = (uint32_t *)calloc(n1, sizeof(uint32_t));
    ws->W_s_prev    = (uint32_t *)calloc(n1, sizeof(uint32_t));
    ws->W_has_lam   = (uint8_t *)calloc(n1, sizeof(uint8_t));
    ws->W_inf       = (uint8_t *)calloc(n1, sizeof(uint8_t));
    ws->has_prev    = (uint8_t *)calloc(n1, sizeof(uint8_t));
    ws->brent_cycle = (uint8_t *)calloc(n1, sizeof(uint8_t));
    ws->force_resp  = (uint8_t *)calloc(n1, sizeof(uint8_t));
    ws->prev        = (glv6_snap_t *)calloc(n1, sizeof(glv6_snap_t));
    ws->prev2       = (glv6_snap_t *)calloc(n1, sizeof(glv6_snap_t));
    ws->cur         = (glv6_snap_t *)calloc(n1, sizeof(glv6_snap_t));

    ws->step_u        = (uint32_t *)calloc(n1, sizeof(uint32_t));
    ws->step_s        = (uint32_t *)calloc(n1, sizeof(uint32_t));
    ws->step_sj       = (uint32_t *)calloc(n1, sizeof(uint32_t));
    ws->step_did_esc  = (uint8_t *)calloc(n1, sizeof(uint8_t));
    ws->step_dx_zero  = (uint8_t *)calloc(n1, sizeof(uint8_t));
    ws->step_inv_back = (uint8_t *)calloc(n1, sizeof(uint8_t));
    ws->flat_item     = (uint32_t *)calloc(n1, sizeof(uint32_t));
    ws->resp_flag     = (uint8_t *)calloc(n1, sizeof(uint8_t));
    ws->resp_slot     = (uint32_t *)calloc(n1, sizeof(uint32_t));
    ws->resp_jac      = (jac64_t *)calloc(n1, sizeof(jac64_t));

    ws->dx_arr   = (fe64_t *)calloc(n2, sizeof(fe64_t));
    ws->pref_arr = (fe64_t *)calloc(n2, sizeof(fe64_t));
    ws->inv_arr  = (fe64_t *)calloc(n2, sizeof(fe64_t));
    ws->bkt_next = (int32_t *)calloc(n2, sizeof(int32_t));

    return ws->W_x && ws->W_y0 && ws->W_lam && ws->wa && ws->wb && ws->wlen &&
           ws->brent_x && ws->brent_pwr && ws->brent_lam && ws->ring_x &&
           ws->ring_pos && ws->ring_cnt && ws->W_u_prev && ws->W_s_prev &&
           ws->W_has_lam && ws->W_inf && ws->has_prev && ws->brent_cycle &&
           ws->force_resp && ws->prev && ws->prev2 && ws->cur && ws->step_u &&
           ws->step_s && ws->step_sj && ws->step_did_esc && ws->step_dx_zero &&
           ws->step_inv_back && ws->flat_item && ws->resp_flag && ws->resp_slot &&
           ws->resp_jac && ws->dx_arr && ws->pref_arr && ws->inv_arr && ws->bkt_next;
}

static void glv6_ws_free(glv6_thread_ws_t *ws) {
    free(ws->W_x); free(ws->W_y0); free(ws->W_lam); free(ws->wa); free(ws->wb);
    free(ws->wlen); free(ws->brent_x); free(ws->brent_pwr); free(ws->brent_lam);
    free(ws->ring_x); free(ws->ring_pos); free(ws->ring_cnt); free(ws->W_u_prev);
    free(ws->W_s_prev); free(ws->W_has_lam); free(ws->W_inf); free(ws->has_prev);
    free(ws->brent_cycle); free(ws->force_resp); free(ws->prev); free(ws->prev2);
    free(ws->cur); free(ws->step_u); free(ws->step_s); free(ws->step_sj);
    free(ws->step_did_esc); free(ws->step_dx_zero); free(ws->step_inv_back);
    free(ws->flat_item); free(ws->resp_flag); free(ws->resp_slot); free(ws->resp_jac);
    free(ws->dx_arr); free(ws->pref_arr); free(ws->inv_arr); free(ws->bkt_next);
}

static inline void restore_snap(glv6_thread_ws_t *ws, uint32_t w, const glv6_snap_t *sp) {
    ws->W_x[w]       = sp->x;
    ws->W_y0[w]      = sp->y0;
    ws->W_lam[w]     = sp->lam_prev;
    ws->wa[w]        = sp->wa;
    ws->wb[w]        = sp->wb;
    ws->W_u_prev[w]  = sp->u_prev;
    ws->W_s_prev[w]  = sp->s_prev;
    ws->W_has_lam[w] = sp->has_lam;
}

static inline void insert_bucket(
    glv6_thread_ws_t *ws,
    uint32_t item,
    uint32_t b,
    fe64_t dx_val,
    uint32_t *k_act_io,
    uint64_t *muls_u64_io
) {
    ws->dx_arr[item] = dx_val;
    if (ws->bkt_head[b] < 0) {
        uint32_t sl = (*k_act_io)++;
        ws->act_bkt_id[sl] = b;
        ws->bkt_to_slot[b] = sl;
        ws->bkt_prod[sl]   = dx_val;
        ws->bkt_next[item] = -1;
        ws->bkt_head[b]    = (int32_t)item;
    } else {
        uint32_t sl = ws->bkt_to_slot[b];
        ws->pref_arr[item] = ws->bkt_prod[sl];
        ws->bkt_prod[sl]   = fe64_mul_nr(ws->bkt_prod[sl], dx_val);
        *muls_u64_io      += 16ULL;
        ws->bkt_next[item] = ws->bkt_head[b];
        ws->bkt_head[b]    = (int32_t)item;
    }
}

/* Returns: 0 = inserted/stored, 1 = solved, -1 = same-herd collision (caller should respawn) */
static int glv6_dp_insert_or_collide(glv6_solve_ctx_t *ctx, const glv6_dp_t *dp) {
    fe64_t x_min = fe64_from_kng(&dp->x_min);
    fe64_t ca    = fe64_from_kng(&dp->ca);
    fe64_t cb    = fe64_from_kng(&dp->cb);

    uint64_t h = glv6_mix64(x_min.v[0] ^ glv6_mix64(x_min.v[1]));
    uint32_t shard_idx = (uint32_t)(h & (GLV6_DP_SHARDS - 1u));
    uint32_t base_slot = (uint32_t)((h >> 6) & (GLV6_DP_SLOTS_PER_SHARD - 1u));
    glv6_dp_shard_t *sh = &ctx->shards[shard_idx];

    glv6_dp_t existing;
    bool have_match = false;
    bool same_herd  = false;

#if !defined(_WIN32)
    pthread_mutex_lock(&sh->mu);
#endif
    for (uint32_t pr = 0u; pr < GLV6_DP_PROBE_MAX; ++pr) {
        glv6_dp_slot_t *sl = &sh->slots[(base_slot + pr) & (GLV6_DP_SLOTS_PER_SHARD - 1u)];
        if (!sl->used) {
            sl->used  = 1u;
            sl->x_min = x_min;
            sl->ca    = ca;
            sl->cb    = cb;
            GLV6_ATOMIC_ADD_U64(&ctx->dps_stored, 1ULL);
            break;
        }
        if (fe64_eq(sl->x_min, x_min)) {
            if (fe64_eq(sl->cb, cb)) {
                same_herd = true;
            } else {
                existing.x_min = fe64_to_kng(sl->x_min);
                existing.ca    = fe64_to_kng(sl->ca);
                existing.cb    = fe64_to_kng(sl->cb);
                have_match     = true;
            }
            break;
        }
        if (pr + 1u == GLV6_DP_PROBE_MAX) {
            uint32_t ev = (base_slot + (sh->evict_cursor++ & (GLV6_DP_PROBE_MAX - 1u))) &
                          (GLV6_DP_SLOTS_PER_SHARD - 1u);
            sh->slots[ev].used  = 1u;
            sh->slots[ev].x_min = x_min;
            sh->slots[ev].ca    = ca;
            sh->slots[ev].cb    = cb;
            GLV6_ATOMIC_ADD_U64(&ctx->dps_stored, 1ULL);
        }
    }
#if !defined(_WIN32)
    pthread_mutex_unlock(&sh->mu);
#endif

    if (same_herd) return -1;
    if (!have_match) return 0;

    kng_fe256_t k_cand;
    if (glv6_solve_collision(&k_cand, &existing, dp, &ctx->target_Q)) {
#if !defined(_WIN32)
        pthread_mutex_lock(&ctx->result_mu);
#endif
        if (!ctx->solved) {
            ctx->solved    = true;
            ctx->found_key = k_cand;
        }
#if !defined(_WIN32)
        pthread_mutex_unlock(&ctx->result_mu);
#endif
        GLV6_ATOMIC_STORE(&ctx->stop_now, 1);
        return 1;
    }
    return -1;
}

static jac64_t glv6_spawn_jac_fast(
    const glv6_solve_ctx_t *ctx,
    fe64_t *wa_out,
    fe64_t *wb_out,
    uint32_t walker_idx
) {
    fe64_t wa, wb;
    int64_t c0 = 0, c1 = 0;
    glv6_derive_walker_scalars(&wa, &wb, &c0, &c1, ctx->eisenstein_bits, walker_idx, ctx->run_seed);
    const glv6_comb4_t *comb_G = glv6_get_comb_G();
    aff64_t q_aff = aff64_from_kng(&ctx->target_Q);

    jac64_t jpt;
    if (ctx->eisenstein_bits == 0u) {
        jac64_t jg = glv6_comb4_mul_jac(wa, comb_G);
        jac64_t jq = ctx->comb_Q ? glv6_comb4_mul_jac(wb, ctx->comb_Q)
                                 : glv6_win4_mul_jac(wb, q_aff);
        /* Add jg + jq via converting jg/jq or if one is inf handle simply */
        if (jg.inf) {
            jpt = jq;
        } else if (jq.inf) {
            jpt = jg;
        } else {
            aff64_t pq = jac64_to_affine(jq);
            jpt = jac64_madd(jg, pq);
        }
    } else {
        jpt = glv6_eisenstein_mul_G_jac(c0, c1, comb_G);
        if ((walker_idx & 1u) != 0u) {
            jpt = jac64_madd(jpt, q_aff);
        }
    }

    if (jpt.inf || fe64_is_zero(jpt.z)) {
        aff64_t G = { GLV6_SECP_GX, GLV6_SECP_GY, 0u };
        fe64_t one = fe64_one();
        wa = sc64_add(wa, one);
        jpt = (jac64_t){ G.x, G.y, fe64_one(), 0u };
    }

    *wa_out = wa;
    *wb_out = wb;
    return jpt;
}

typedef struct {
    glv6_solve_ctx_t *ctx;
    uint32_t          tid;
} glv6_worker_arg_t;

static void *glv6_cpu_worker(void *raw) {
    glv6_worker_arg_t *warg = (glv6_worker_arg_t *)raw;
    glv6_solve_ctx_t *ctx = warg->ctx;
    const uint32_t nw = ctx->nw_per_thread;
    const bool use_implicit_y = ctx->use_implicit_y;
    const uint32_t unscaled_bkt = GLV6_K_OFF + GLV6_MJ;
    const fe64_t betas[3] = { fe64_one(), GLV6_SECP_BETA, GLV6_SECP_BETA2 };

    glv6_thread_ws_t ws;
    if (!glv6_ws_alloc(&ws, nw)) {
        glv6_ws_free(&ws);
        return NULL;
    }

    /* Initial batched spawn for all nw walkers on this thread */
    for (uint32_t w = 0u; w < nw; ++w) {
        uint32_t widx = (uint32_t)GLV6_ATOMIC_ADD_U64(&ctx->spawn_seq, 1ULL);
        ws.resp_jac[w] = glv6_spawn_jac_fast(ctx, &ws.wa[w], &ws.wb[w], widx);
        ws.dx_arr[w]   = ws.resp_jac[w].inf ? fe64_zero() : ws.resp_jac[w].z;
    }
    fe64_batch_inv_scaled(ws.inv_arr, ws.dx_arr, (size_t)nw, NULL, ws.pref_arr);
    for (uint32_t w = 0u; w < nw; ++w) {
        if (ws.resp_jac[w].inf || fe64_is_zero(ws.inv_arr[w])) {
            ws.W_x[w]   = fe64_zero();
            ws.W_y0[w]  = fe64_zero();
            ws.W_inf[w] = 1u;
        } else {
            fe64_t zi = ws.inv_arr[w];
            fe64_t z2 = fe64_sqr(zi);
            fe64_t z3 = fe64_mul(z2, zi);
            ws.W_x[w]   = fe64_mul(ws.resp_jac[w].x, z2);
            ws.W_y0[w]  = fe64_mul(ws.resp_jac[w].y, z3);
            ws.W_inf[w] = 0u;
        }
        ws.W_has_lam[w]   = 0u;
        ws.wlen[w]        = 0ULL;
        ws.has_prev[w]    = 0u;
        ws.brent_cycle[w] = 0u;
        ws.force_resp[w]  = 0u;
        ws.brent_x[w]     = ws.W_x[w];
        ws.brent_pwr[w]   = 4ULL;
        ws.brent_lam[w]   = 0ULL;
        ws.ring_pos[w]    = 0u;
        ws.ring_cnt[w]    = 0u;
    }

    uint64_t local_u64_muls = 0ULL;
    uint64_t local_fb       = 0ULL;
    const uint64_t dp_mask  = ctx->dp_mask;
    const uint64_t max_trail = ctx->max_trail;
    const bool bench_only   = ctx->bench_only;
    const bool check_deep_dp = (ctx->dp_bits > 16u);
    const uint32_t deep_shift = check_deep_dp ? (64u - ctx->dp_bits) : 0u;

    while (GLV6_ATOMIC_LOAD(&ctx->stop_now) == 0 && !glv6_stop_requested()) {
        if (ctx->deadline_ms > 0.0 && glv6_now_ms() >= ctx->deadline_ms) {
            GLV6_ATOMIC_STORE(&ctx->stop_now, 1);
            break;
        }
        if (ctx->max_steps > 0ULL && GLV6_ATOMIC_LOAD(&ctx->total_steps) >= ctx->max_steps) {
            GLV6_ATOMIC_STORE(&ctx->stop_now, 1);
            break;
        }

        if (use_implicit_y) {
            memset(ws.bkt_head, -1, GLV6_K_TOT * sizeof(int32_t));
        }
        uint32_t k_act    = 0u;
        uint32_t flat_cnt = 0u;
        uint32_t resp_cnt = 0u;

        /* Phase 1: Oracles, DP check, 2-cycle/3-cycle escape, and bucket insertion */
        for (uint32_t w = 0u; w < nw; ++w) {
            ws.resp_flag[w]     = 0u;
            ws.step_dx_zero[w]  = 0u;
            ws.step_inv_back[w] = 0u;
            bool need_resp = (ws.W_inf[w] != 0u) ||
                             (max_trail > 0ULL && ws.wlen[w] > max_trail) ||
                             (ws.brent_cycle[w] != 0u) ||
                             (ws.force_resp[w] != 0u);
            ws.force_resp[w] = 0u;

            if (!need_resp) {
                uint64_t top16_xmin = 0ULL;
                uint64_t fb_before = local_fb;
                uint32_t a_star = fe64_solinas_glv3_argmin(ws.W_x[w], &top16_xmin, &local_fb);
                local_u64_muls += 8ULL + (local_fb - fb_before) * 16ULL;

                bool neg_y = false;
                if (ws.W_has_lam[w]) {
                    fe64_t dx_prev = fe64_sub(ws.W_x[w], ctx->A[ws.W_u_prev[w]]);
                    fe64_t bp = ws.W_s_prev[w]
                              ? ctx->B_neg[ws.W_u_prev[w] / 3u]
                              : ctx->B[ws.W_u_prev[w] / 3u];
                    uint64_t fb2 = local_fb;
                    int sgn = fe64_solinas_msb_sign(bp, ws.W_lam[w], dx_prev, &local_fb);
                    local_u64_muls += 8ULL + (local_fb - fb2) * 16ULL;
                    neg_y = (sgn < 0);
                } else {
                    neg_y = (fe64_cmp(ws.W_y0[w], GLV6_HALF_P) > 0);
                }

                if (!bench_only && (top16_xmin & (dp_mask & 0xFFFFULL)) == 0ULL) {
                    bool is_dp = true;
                    fe64_t x_min_chk = ws.W_x[w];
                    if (check_deep_dp) {
                        if (a_star != 0u) x_min_chk = fe64_mul(betas[a_star], ws.W_x[w]);
                        if (((x_min_chk.v[3] >> deep_shift) & dp_mask) != 0ULL) {
                            is_dp = false;
                        }
                    }
                    if (is_dp) {
                        if (ctx->eisenstein_bits == 0u) ws.wlen[w] = 0ULL;
                        fe64_t yt = ws.W_y0[w];
                        if (ws.W_has_lam[w]) {
                            fe64_t dxp = fe64_sub(ws.W_x[w], ctx->A[ws.W_u_prev[w]]);
                            fe64_t bp  = ws.W_s_prev[w]
                                       ? ctx->B_neg[ws.W_u_prev[w] / 3u]
                                       : ctx->B[ws.W_u_prev[w] / 3u];
                            yt = fe64_neg(fe64_add(bp, fe64_mul(ws.W_lam[w], dxp)));
                            local_u64_muls += 16ULL;
                        }
                        kng_affine_t pt_kng = aff64_to_kng((aff64_t){ ws.W_x[w], yt, 0u });
                        kng_fe256_t  wa_kng = fe64_to_kng(ws.wa[w]);
                        kng_fe256_t  wb_kng = fe64_to_kng(ws.wb[w]);
                        glv6_dp_t dp;
                        glv6_canonicalize_dp(&dp, &pt_kng, &wa_kng, &wb_kng);
                        int rc = glv6_dp_insert_or_collide(ctx, &dp);
                        if (rc > 0) {
                            break;
                        }
                        if (rc < 0) {
                            need_resp = true;
                        }
                    }
                }

                if (!need_resp) {
                    uint32_t rot   = (3u - a_star) % 3u;
                    uint32_t h     = (uint32_t)(glv6_mix64(top16_xmin) % GLV6_MJ);
                    uint32_t s_bit = neg_y ? 1u : 0u;
                    uint32_t u     = h * 3u + rot;
                    uint32_t sj    = (u << 1) | s_bit;

                    glv6_snap_t snap;
                    snap.x        = ws.W_x[w];
                    snap.y0       = ws.W_y0[w];
                    snap.lam_prev = ws.W_lam[w];
                    snap.wa       = ws.wa[w];
                    snap.wb       = ws.wb[w];
                    snap.top16    = top16_xmin;
                    snap.a_star   = a_star;
                    snap.u_prev   = ws.W_u_prev[w];
                    snap.s_prev   = ws.W_s_prev[w];
                    snap.h        = h;
                    snap.rot      = rot;
                    snap.s        = s_bit;
                    snap.sj       = sj;
                    snap.has_lam  = ws.W_has_lam[w];

                    uint8_t did_escape = 0u;
                    if (ws.has_prev[w] >= 1u && sj == (ws.prev[w].sj ^ 1u)) {
                        bool pick_prev = false;
                        if (ws.prev[w].top16 < top16_xmin) {
                            pick_prev = true;
                        } else if (ws.prev[w].top16 == top16_xmin) {
                            fe64_t xm_prev = (ws.prev[w].a_star == 0u)
                                           ? ws.prev[w].x
                                           : fe64_mul(betas[ws.prev[w].a_star], ws.prev[w].x);
                            fe64_t xm_cur  = (a_star == 0u)
                                           ? ws.W_x[w]
                                           : fe64_mul(betas[a_star], ws.W_x[w]);
                            if (fe64_cmp(xm_prev, xm_cur) < 0) pick_prev = true;
                        }
                        if (pick_prev) {
                            restore_snap(&ws, w, &ws.prev[w]);
                            top16_xmin = ws.prev[w].top16;
                            rot        = ws.prev[w].rot;
                            s_bit      = ws.prev[w].s;
                        }
                        h  = ((uint32_t)(glv6_mix64(top16_xmin) % GLV6_MJ) + 1u) % GLV6_MJ;
                        u  = h * 3u + rot;
                        sj = (u << 1) | s_bit;
                        did_escape = 1u;
                    } else if (ws.has_prev[w] >= 2u &&
                               h == ws.prev[w].h && h == ws.prev2[w].h &&
                               s_bit == ws.prev[w].s && s_bit == ws.prev2[w].s &&
                               (((1u << rot) | (1u << ws.prev[w].rot) | (1u << ws.prev2[w].rot)) == 7u)) {
                        const glv6_snap_t *cands[3] = { &snap, &ws.prev[w], &ws.prev2[w] };
                        int best = 0;
                        for (int ci = 1; ci < 3; ++ci) {
                            if (cands[ci]->top16 < cands[best]->top16) {
                                best = ci;
                            } else if (cands[ci]->top16 == cands[best]->top16) {
                                fe64_t xci = (cands[ci]->a_star == 0u) ? cands[ci]->x
                                           : fe64_mul(betas[cands[ci]->a_star], cands[ci]->x);
                                fe64_t xbe = (cands[best]->a_star == 0u) ? cands[best]->x
                                           : fe64_mul(betas[cands[best]->a_star], cands[best]->x);
                                if (fe64_cmp(xci, xbe) < 0) best = ci;
                            }
                        }
                        if (best > 0) {
                            restore_snap(&ws, w, cands[best]);
                            top16_xmin = cands[best]->top16;
                            rot        = cands[best]->rot;
                            s_bit      = cands[best]->s;
                        }
                        h  = ((uint32_t)(glv6_mix64(top16_xmin) % GLV6_MJ) + 1u) % GLV6_MJ;
                        u  = h * 3u + rot;
                        sj = (u << 1) | s_bit;
                        did_escape = 1u;
                    }

                    if (did_escape && ws.W_has_lam[w] && u == ws.W_u_prev[w] && s_bit != ws.W_s_prev[w]) {
                        h  = (h + 1u) % GLV6_MJ;
                        u  = h * 3u + rot;
                        sj = (u << 1) | s_bit;
                    }

                    ws.step_u[w]       = u;
                    ws.step_s[w]       = s_bit;
                    ws.step_sj[w]      = sj;
                    ws.step_did_esc[w] = did_escape;
                    if (!did_escape) ws.cur[w] = snap;

                    fe64_t dx = fe64_sub(ctx->A[u], ws.W_x[w]);
                    if (fe64_is_zero(dx)) {
                        ws.step_dx_zero[w] = 1u;
                    } else if (!use_implicit_y) {
                        ws.dx_arr[flat_cnt] = dx;
                        ws.flat_item[w]     = flat_cnt++;
                    } else if (ws.W_has_lam[w] && u == ws.W_u_prev[w] && s_bit != ws.W_s_prev[w]) {
                        ws.step_inv_back[w] = 1u;
                    } else {
                        uint32_t bkt;
                        if (!ws.W_has_lam[w]) {
                            bkt = unscaled_bkt;
                        } else if (u == ws.W_u_prev[w]) {
                            bkt = GLV6_K_OFF + h;
                        } else {
                            bkt = ctx->pair_bkt[ws.W_u_prev[w]][u];
                        }
                        insert_bucket(&ws, w, bkt, dx, &k_act, &local_u64_muls);
                    }
                }
            }

            if (need_resp) {
                ws.resp_flag[w] = 1u;
                uint32_t widx = (uint32_t)GLV6_ATOMIC_ADD_U64(&ctx->spawn_seq, 1ULL);
                jac64_t jr = glv6_spawn_jac_fast(ctx, &ws.wa[w], &ws.wb[w], widx);
                ws.resp_jac[w] = jr;
                if (!jr.inf && !fe64_is_zero(jr.z)) {
                    if (!use_implicit_y) {
                        ws.dx_arr[flat_cnt] = jr.z;
                        ws.resp_slot[w]     = flat_cnt++;
                    } else {
                        uint32_t slot = nw + resp_cnt;
                        ws.resp_slot[w] = slot;
                        insert_bucket(&ws, slot, unscaled_bkt, jr.z, &k_act, &local_u64_muls);
                        resp_cnt++;
                    }
                } else {
                    ws.resp_slot[w] = UINT32_MAX;
                }
            }
        }

        if (GLV6_ATOMIC_LOAD(&ctx->stop_now) != 0) break;

        /* Phase 2: Single SafeGCD62 Multi-Root Tree Batch Inversion */
        if (!use_implicit_y) {
            if (flat_cnt > 0u) {
                fe64_batch_inv_scaled(ws.inv_arr, ws.dx_arr, (size_t)flat_cnt, NULL, ws.pref_arr);
                local_u64_muls += (uint64_t)((flat_cnt > 0u) ? (3u * (flat_cnt - 1u) + 22u) : 0u) * 16ULL;
            }
        } else if (k_act > 0u) {
            fe64_batch_inv_scaled(ws.bkt_inv, ws.bkt_prod, (size_t)k_act, NULL, ws.bkt_pref);
            local_u64_muls += (uint64_t)(3u * (k_act - 1u) + 22u) * 16ULL;
            for (uint32_t sl = 0u; sl < k_act; ++sl) {
                uint32_t b = ws.act_bkt_id[sl];
                fe64_t inv_acc = ws.bkt_inv[sl];
                if (b != unscaled_bkt) {
                    inv_acc = fe64_mul_nr(inv_acc, ctx->S_b[b]);
                    local_u64_muls += 16ULL;
                }
                int32_t c_idx = ws.bkt_head[b];
                while (c_idx >= 0) {
                    int32_t nxt = ws.bkt_next[c_idx];
                    if (nxt >= 0) {
                        ws.inv_arr[c_idx] = fe64_mul_nr(inv_acc, ws.pref_arr[c_idx]);
                        inv_acc           = fe64_mul_nr(inv_acc, ws.dx_arr[c_idx]);
                        local_u64_muls   += 32ULL;
                    } else {
                        ws.inv_arr[c_idx] = fe64_norm(inv_acc);
                    }
                    c_idx = nxt;
                }
            }
        }

        /* Phase 3: Fused Slope & Implicit-y Point Advance */
        uint64_t step_batch_cnt = 0ULL;
        for (uint32_t w = 0u; w < nw; ++w) {
            if (ws.resp_flag[w]) {
                uint32_t rslot = ws.resp_slot[w];
                if (ws.resp_jac[w].inf || rslot == UINT32_MAX) {
                    ws.W_x[w] = fe64_zero(); ws.W_y0[w] = fe64_zero(); ws.W_inf[w] = 1u;
                } else {
                    fe64_t zi = ws.inv_arr[rslot];
                    fe64_t z2 = fe64_sqr(zi);
                    fe64_t z3 = fe64_mul(z2, zi);
                    ws.W_x[w]   = fe64_mul(ws.resp_jac[w].x, z2);
                    ws.W_y0[w]  = fe64_mul(ws.resp_jac[w].y, z3);
                    ws.W_inf[w] = 0u;
                }
                ws.W_has_lam[w]   = 0u;
                ws.wlen[w]        = 0ULL;
                ws.has_prev[w]    = 0u;
                ws.brent_cycle[w] = 0u;
                ws.brent_x[w]     = ws.W_x[w];
                ws.brent_pwr[w]   = 4ULL;
                ws.brent_lam[w]   = 0ULL;
                ws.ring_pos[w]    = 0u;
                ws.ring_cnt[w]    = 0u;
                continue;
            }

            uint32_t u     = ws.step_u[w];
            uint32_t s_bit = ws.step_s[w];
            uint32_t h     = u / 3u;
            fe64_t   ax    = ctx->A[u];
            fe64_t   by    = s_bit ? ctx->B_neg[h] : ctx->B[h];

            if (ws.step_dx_zero[w]) {
                aff64_t cur_pt;
                if (ws.W_inf[w]) {
                    cur_pt = (aff64_t){ fe64_zero(), fe64_zero(), 1u };
                } else {
                    fe64_t yt = ws.W_y0[w];
                    if (ws.W_has_lam[w]) {
                        fe64_t dxp = fe64_sub(ws.W_x[w], ctx->A[ws.W_u_prev[w]]);
                        fe64_t bp  = ws.W_s_prev[w]
                                   ? ctx->B_neg[ws.W_u_prev[w] / 3u]
                                   : ctx->B[ws.W_u_prev[w] / 3u];
                        yt = fe64_neg(fe64_add(bp, fe64_mul(ws.W_lam[w], dxp)));
                        local_u64_muls += 16ULL;
                    }
                    cur_pt = (aff64_t){ ws.W_x[w], yt, 0u };
                }
                aff64_t res = aff64_add(cur_pt, (aff64_t){ ax, by, 0u });
                ws.W_x[w]       = res.x;
                ws.W_y0[w]      = res.y;
                ws.W_inf[w]     = (uint8_t)res.inf;
                ws.W_has_lam[w] = 0u;
            } else if (!use_implicit_y) {
                fe64_t inv_dx = ws.inv_arr[ws.flat_item[w]];
                fe64_t dy     = fe64_sub(by, ws.W_y0[w]);
                fe64_t lam_t  = fe64_mul(dy, inv_dx);
                fe64_t x_next = fe64_sub(fe64_sub(fe64_sqr(lam_t), ws.W_x[w]), ax);
                fe64_t y_next = fe64_sub(fe64_mul(lam_t, fe64_sub(ws.W_x[w], x_next)), ws.W_y0[w]);
                local_u64_muls += 42ULL; /* 2M + 1S */
                ws.W_x[w]       = x_next;
                ws.W_y0[w]      = y_next;
                ws.W_has_lam[w] = 0u;
                ws.W_inf[w]     = 0u;
            } else {
                fe64_t lam_t;
                if (ws.step_inv_back[w]) {
                    lam_t = fe64_neg(ws.W_lam[w]);
                } else if (!ws.W_has_lam[w]) {
                    fe64_t inv_s = ws.inv_arr[w];
                    fe64_t dy    = fe64_sub(by, ws.W_y0[w]);
                    lam_t = fe64_mul(dy, inv_s);
                    local_u64_muls += 16ULL;
                } else {
                    fe64_t   inv_s   = ws.inv_arr[w];
                    uint32_t u_prev  = ws.W_u_prev[w];
                    uint32_t sj_prev = (u_prev << 1) | ws.W_s_prev[w];
                    fe64_t   lp      = ws.W_lam[w];
                    if (u_prev == u) {
                        lam_t = s_bit ? fe64_neg(fe64_add(inv_s, lp))
                                      : fe64_sub(inv_s, lp);
                    } else {
                        fe64_t c_val = ctx->C_tbl[sj_prev][ws.step_sj[w]];
                        fe64_t prod  = fe64_mul_nr(fe64_add(lp, c_val), inv_s);
                        local_u64_muls += 16ULL;
                        lam_t = (u_prev < u)
                              ? fe64_sub(prod, lp)
                              : fe64_neg(fe64_add(prod, lp));
                    }
                }
                fe64_t x_next = fe64_sub(fe64_sub(fe64_sqr(lam_t), ws.W_x[w]), ax);
                local_u64_muls += 10ULL; /* 1S (10 u64muls = 0.625 M) */
                ws.W_x[w]       = x_next;
                ws.W_lam[w]     = lam_t;
                ws.W_u_prev[w]  = u;
                ws.W_s_prev[w]  = s_bit;
                ws.W_has_lam[w] = 1u;
                ws.W_inf[w]     = 0u;
            }

            uint32_t rot = u % 3u;
            if (!s_bit) {
                if (!ctx->ja_zero[h]) ws.wa[w] = sc64_add(ws.wa[w], ctx->ja64[h][rot]);
                if (!ctx->jb_zero[h]) ws.wb[w] = sc64_add(ws.wb[w], ctx->jb64[h][rot]);
            } else {
                if (!ctx->ja_zero[h]) ws.wa[w] = sc64_sub(ws.wa[w], ctx->ja64[h][rot]);
                if (!ctx->jb_zero[h]) ws.wb[w] = sc64_sub(ws.wb[w], ctx->jb64[h][rot]);
            }

            ws.wlen[w]++;
            step_batch_cnt++;

            if (ws.step_did_esc[w]) {
                ws.has_prev[w] = 0u;
                ws.ring_cnt[w] = 0u;
            } else {
                if (ws.has_prev[w] >= 1u) ws.prev2[w] = ws.prev[w];
                ws.prev[w] = ws.cur[w];
                if (ws.has_prev[w] < 2u) ws.has_prev[w]++;
            }

            if (!ws.W_inf[w]) {
                uint32_t lim = (ws.ring_cnt[w] < GLV6_RING_SZ) ? ws.ring_cnt[w] : GLV6_RING_SZ;
                for (uint32_t d = 3u; d <= lim; ++d) {
                    if (fe64_eq(ws.ring_x[w][(ws.ring_pos[w] - d) & (GLV6_RING_SZ - 1u)], ws.W_x[w])) {
                        ws.brent_cycle[w] = 1u;
                        break;
                    }
                }
                ws.ring_x[w][ws.ring_pos[w] & (GLV6_RING_SZ - 1u)] = ws.W_x[w];
                ws.ring_pos[w]++;
                ws.ring_cnt[w]++;
            }

            ws.brent_lam[w]++;
            if (!ws.W_inf[w] && fe64_eq(ws.W_x[w], ws.brent_x[w])) {
                ws.brent_cycle[w] = 1u;
            } else if (ws.brent_lam[w] >= ws.brent_pwr[w]) {
                ws.brent_x[w] = ws.W_x[w];
                if (ws.brent_pwr[w] < 128ULL) ws.brent_pwr[w] <<= 1;
                ws.brent_lam[w] = 0ULL;
            }
        }

        if (step_batch_cnt > 0ULL) {
            GLV6_ATOMIC_ADD_U64(&ctx->total_steps, step_batch_cnt);
        }
    }

    GLV6_ATOMIC_ADD_U64(&ctx->u64_muls, local_u64_muls);
    glv6_ws_free(&ws);
    return NULL;
}

bool glv6_solve_cpu(const glv6_config_t *cfg, glv6_result_t *out) {
    if (!cfg || !out) return false;
    memset(out, 0, sizeof(*out));

    kng_affine_t target_Q = cfg->target_pubkey;
    if (!glv6_is_on_secp256k1(&target_Q)) {
        if (cfg->bench_only) {
            kng_secp_gen_g(&target_Q);
        } else {
            snprintf(out->error_msg, sizeof(out->error_msg),
                     "invalid target public key (failed strict secp256k1 on-curve / twist check)");
            return false;
        }
    }

    uint32_t ebits = cfg->eisenstein_bits;
    if (ebits > 0u && (ebits < 16u || ebits > 64u)) {
        snprintf(out->error_msg, sizeof(out->error_msg),
                 "invalid eisenstein_bits=%u (must be 0 or in [16..64])", ebits);
        return false;
    }

    uint32_t nt = (cfg->threads > 0u) ? cfg->threads : glv6_detect_cpus();
    if (nt < 1u) nt = 1u;
    if (nt > 256u) nt = 256u;
#if defined(_WIN32)
    nt = 1u;
#endif

    uint32_t nw_per_thread = (ebits > 0u && ebits <= 26u) ? 64u : GLV6_CPU_BATCH;
    uint32_t total_walkers = nt * nw_per_thread;
    bool use_implicit_y    = (nw_per_thread >= 512u);

    uint32_t dp_bits = cfg->dp_bits;
    if (dp_bits == 0u) {
        if (ebits > 0u) {
            double R = (double)eisenstein_radius(ebits);
            dp_bits = 2u;
            while (dp_bits < 12u &&
                   ((double)total_walkers * (double)(1ULL << (dp_bits + 1u))) <= (0.04 * R)) {
                dp_bits++;
            }
        } else {
            dp_bits = 16u;
        }
    } else if (dp_bits > 24u) {
        dp_bits = 24u;
    }

    glv6_solve_ctx_t *ctx = (glv6_solve_ctx_t *)calloc(1u, sizeof(glv6_solve_ctx_t));
    if (!ctx) {
        snprintf(out->error_msg, sizeof(out->error_msg), "out of memory allocating glv6 context");
        return false;
    }

    ctx->cfg             = cfg;
    ctx->target_Q        = target_Q;
    ctx->eisenstein_bits = ebits;
    ctx->dp_bits         = dp_bits;
    ctx->dp_mask         = (dp_bits >= 64u) ? ~0ULL : ((1ULL << dp_bits) - 1ULL);
    ctx->nw_per_thread   = nw_per_thread;
    ctx->use_implicit_y  = use_implicit_y;
    ctx->bench_only      = cfg->bench_only;
    ctx->max_steps       = cfg->max_steps;
    ctx->n_threads       = nt;
    ctx->run_seed        = (cfg->seed != 0ULL) ? cfg->seed : glv6_os_seed64();

    if (ebits > 0u) {
        uint64_t R = eisenstein_radius(ebits);
        uint64_t mt = (6ULL * R) / (uint64_t)total_walkers;
        ctx->max_trail = (mt > 64ULL) ? mt : 64ULL;
    } else if (cfg->bench_only) {
        ctx->max_trail = 0ULL;
    } else {
        ctx->max_trail = (1ULL << dp_bits) * 32ULL;
    }

    if (!glv6_build_jump_table(&ctx->jtbl, &target_Q, ebits, total_walkers, ctx->run_seed)) {
        free(ctx);
        snprintf(out->error_msg, sizeof(out->error_msg), "failed to build GLV-6 jump table");
        return false;
    }

    for (uint32_t h = 0u; h < GLV6_MJ; ++h) {
        ctx->B[h]     = fe64_from_kng(&ctx->jtbl.j_rot[h][0].y);
        ctx->B_neg[h] = fe64_from_kng(&ctx->jtbl.j_neg_y[h]);
        ctx->ja_zero[h] = kng_fe_is_zero(&ctx->jtbl.ja_rot[h][0]);
        ctx->jb_zero[h] = kng_fe_is_zero(&ctx->jtbl.jb_rot[h][0]);
        for (uint32_t r = 0u; r < 3u; ++r) {
            ctx->A[h * 3u + r] = fe64_from_kng(&ctx->jtbl.j_rot[h][r].x);
            ctx->ja64[h][r]    = fe64_from_kng(&ctx->jtbl.ja_rot[h][r]);
            ctx->jb64[h][r]    = fe64_from_kng(&ctx->jtbl.jb_rot[h][r]);
        }
    }

    /* Precompute unordered-pair root scales S_b[285] & off-diagonal slope constants C_tbl[48][48] */
    const uint32_t unscaled_bkt = GLV6_K_OFF + GLV6_MJ;
    if (use_implicit_y) {
        fe64_t off_dx[GLV6_K_OFF], off_inv[GLV6_K_OFF], off_pref[GLV6_K_OFF];
        uint16_t b_idx = 0u;
        for (uint32_t u = 0u; u < GLV6_U; ++u) {
            for (uint32_t v = u + 1u; v < GLV6_U; ++v) {
                ctx->pair_bkt[u][v] = b_idx;
                ctx->pair_bkt[v][u] = b_idx;
                fe64_t dv = fe64_sub(ctx->A[v], ctx->A[u]);
                ctx->S_b[b_idx] = dv;
                off_dx[b_idx]   = dv;
                b_idx++;
            }
        }
        fe64_batch_inv_scaled(off_inv, off_dx, GLV6_K_OFF, NULL, off_pref);

        for (uint32_t u = 0u; u < GLV6_U; ++u) {
            fe64_t bu = ctx->B[u / 3u];
            for (uint32_t v = u + 1u; v < GLV6_U; ++v) {
                fe64_t bv  = ctx->B[v / 3u];
                fe64_t iv  = off_inv[ctx->pair_bkt[u][v]];
                fe64_t c00 = fe64_mul(fe64_add(bv, bu), iv);
                fe64_t c01 = fe64_mul(fe64_sub(bu, bv), iv);
                fe64_t c11 = fe64_neg(c00);
                fe64_t c10 = fe64_neg(c01);

                uint32_t u0 = (u << 1), u1 = u0 | 1u;
                uint32_t v0 = (v << 1), v1 = v0 | 1u;
                ctx->C_tbl[u0][v0] = c00; ctx->C_tbl[v0][u0] = c11;
                ctx->C_tbl[u1][v1] = c11; ctx->C_tbl[v1][u1] = c00;
                ctx->C_tbl[u0][v1] = c01; ctx->C_tbl[v1][u0] = c10;
                ctx->C_tbl[u1][v0] = c10; ctx->C_tbl[v0][u1] = c01;
            }
        }
        for (uint32_t h = 0u; h < GLV6_MJ; ++h) {
            ctx->S_b[GLV6_K_OFF + h] = fe64_add(ctx->B[h], ctx->B[h]);
        }
        ctx->S_b[unscaled_bkt] = fe64_one();
    }

    if (ebits == 0u) {
        ctx->comb_Q = (glv6_comb4_t *)malloc(sizeof(glv6_comb4_t));
        if (ctx->comb_Q) {
            glv6_build_comb4(ctx->comb_Q, aff64_from_kng(&target_Q));
        }
    }

    if (!cfg->bench_only) {
        size_t total_slots = (size_t)GLV6_DP_SHARDS * (size_t)GLV6_DP_SLOTS_PER_SHARD;
        ctx->dp_storage = (glv6_dp_slot_t *)calloc(total_slots, sizeof(glv6_dp_slot_t));
        if (!ctx->dp_storage) {
            free(ctx->comb_Q);
            free(ctx);
            snprintf(out->error_msg, sizeof(out->error_msg), "out of memory allocating DP table");
            return false;
        }
        for (uint32_t s = 0u; s < GLV6_DP_SHARDS; ++s) {
            ctx->shards[s].slots = ctx->dp_storage + (size_t)s * GLV6_DP_SLOTS_PER_SHARD;
            ctx->shards[s].evict_cursor = 0u;
#if !defined(_WIN32)
            pthread_mutex_init(&ctx->shards[s].mu, NULL);
#endif
        }
    }

    GLV6_ATOMIC_INIT(&ctx->stop_now, 0);
    GLV6_ATOMIC_INIT(&ctx->total_steps, 0ULL);
    GLV6_ATOMIC_INIT(&ctx->dps_stored, 0ULL);
    GLV6_ATOMIC_INIT(&ctx->u64_muls, 0ULL);
    GLV6_ATOMIC_INIT(&ctx->spawn_seq, 0ULL);
#if !defined(_WIN32)
    pthread_mutex_init(&ctx->result_mu, NULL);
#endif

    double t_start_ms = glv6_now_ms();
    ctx->deadline_ms = (cfg->duration_sec > 0.0) ? (t_start_ms + cfg->duration_sec * 1000.0) : 0.0;

    if (nt == 1u) {
        glv6_worker_arg_t arg = { ctx, 0u };
        glv6_cpu_worker(&arg);
    } else {
#if !defined(_WIN32)
        pthread_t *ths = (pthread_t *)malloc((size_t)nt * sizeof(pthread_t));
        glv6_worker_arg_t *args = (glv6_worker_arg_t *)malloc((size_t)nt * sizeof(glv6_worker_arg_t));
        if (ths && args) {
            for (uint32_t t = 0u; t < nt; ++t) {
                args[t].ctx = ctx;
                args[t].tid = t;
                pthread_create(&ths[t], NULL, glv6_cpu_worker, &args[t]);
            }
            for (uint32_t t = 0u; t < nt; ++t) {
                pthread_join(ths[t], NULL);
            }
        } else {
            glv6_worker_arg_t arg = { ctx, 0u };
            glv6_cpu_worker(&arg);
        }
        free(ths);
        free(args);
#endif
    }

    double elapsed_ms = glv6_now_ms() - t_start_ms;
    uint64_t steps_done = (uint64_t)GLV6_ATOMIC_LOAD(&ctx->total_steps);
    uint64_t dps_stored = (uint64_t)GLV6_ATOMIC_LOAD(&ctx->dps_stored);
    uint64_t muls_u64   = (uint64_t)GLV6_ATOMIC_LOAD(&ctx->u64_muls);

    out->found        = ctx->solved;
    out->interrupted  = glv6_stop_requested() && !ctx->solved;
    out->steps_done   = steps_done;
    out->dps_stored   = dps_stored;
    out->elapsed_ms   = elapsed_ms;
    out->mops_per_sec = (elapsed_ms > 0.0) ? ((double)steps_done / (elapsed_ms * 1000.0)) : 0.0;
    out->meq_per_step = (steps_done > 0ULL) ? (((double)muls_u64 / 16.0) / (double)steps_done) : 0.0;
    snprintf(out->backend_name, sizeof(out->backend_name),
             use_implicit_y ? "cpu-glv6-tree-implicify (%ut)" : "cpu-glv6-explicit (%ut)", nt);

    if (ctx->solved) {
        out->privkey = ctx->found_key;
        glv6_fe_to_fixed64_hex(out->privkey_hex, &ctx->found_key);
        p71_privkey_to_wif(out->wif, &ctx->found_key);
        uint8_t h160[20];
        p71_pubkey_to_hash160(h160, &target_Q);
        p71_encode_p2pkh_address(out->p2pkh_address, h160);
    }

#if !defined(_WIN32)
    pthread_mutex_destroy(&ctx->result_mu);
    if (ctx->dp_storage) {
        for (uint32_t s = 0u; s < GLV6_DP_SHARDS; ++s) {
            pthread_mutex_destroy(&ctx->shards[s].mu);
        }
    }
#endif
    free(ctx->dp_storage);
    free(ctx->comb_Q);
    free(ctx);
    return true;
}
