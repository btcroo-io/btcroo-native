#if defined(__APPLE__)
#  ifndef _DARWIN_C_SOURCE
#    define _DARWIN_C_SOURCE
#  endif
#elif !defined(_WIN32)
#  ifndef _POSIX_C_SOURCE
#    define _POSIX_C_SOURCE 200809L
#  endif
#endif

#include "bsgs_engine.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
#  define WIN32_LEAN_AND_MEAN
#  include <windows.h>
typedef volatile int      bsgs_atomic_int_t;
typedef volatile uint64_t bsgs_atomic_u64_t;
#  define BSGS_ATOMIC_INIT(p, v)      (*(p) = (v))
#  define BSGS_ATOMIC_LOAD(p)         (*(p))
#  define BSGS_ATOMIC_STORE(p, v)     (*(p) = (v))
#  define BSGS_ATOMIC_ADD_U64(p, v)   (*(p) += (v))
#else
#  include <pthread.h>
#  include <stdatomic.h>
#  include <time.h>
#  include <unistd.h>
typedef atomic_int           bsgs_atomic_int_t;
typedef atomic_uint_fast64_t bsgs_atomic_u64_t;
#  define BSGS_ATOMIC_INIT(p, v)      atomic_init((p), (v))
#  define BSGS_ATOMIC_LOAD(p)         atomic_load_explicit((p), memory_order_relaxed)
#  define BSGS_ATOMIC_STORE(p, v)     atomic_store_explicit((p), (v), memory_order_release)
#  define BSGS_ATOMIC_ADD_U64(p, v)   atomic_fetch_add_explicit((p), (v), memory_order_relaxed)
#endif

/* ============================================================================
 * Portable Timing, CPU Detection, and 128/256-Bit Unsigned Scalar Helpers
 * ============================================================================ */

static double bsgs_now_ms(void) {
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

static uint32_t bsgs_detect_cpus(void) {
#if defined(_WIN32)
    SYSTEM_INFO si;
    GetSystemInfo(&si);
    uint32_t n = (uint32_t)si.dwNumberOfProcessors;
    return (n > 0u) ? n : 1u;
#else
    long n = sysconf(_SC_NPROCESSORS_ONLN);
    if (n < 1L) return 1u;
    if (n > 256L) return 256u;
    return (uint32_t)n;
#endif
}

static inline void bsgs_mul64x64(uint64_t a, uint64_t b, uint64_t *hi, uint64_t *lo) {
#if defined(__SIZEOF_INT128__)
    unsigned __int128 p = (unsigned __int128)a * (unsigned __int128)b;
    *lo = (uint64_t)p;
    *hi = (uint64_t)(p >> 64);
#else
    uint64_t a_lo = (uint32_t)a, a_hi = a >> 32;
    uint64_t b_lo = (uint32_t)b, b_hi = b >> 32;
    uint64_t p00 = a_lo * b_lo;
    uint64_t p01 = a_lo * b_hi;
    uint64_t p10 = a_hi * b_lo;
    uint64_t p11 = a_hi * b_hi;
    uint64_t mid = (p00 >> 32) + (p01 & 0xFFFFFFFFULL) + (p10 & 0xFFFFFFFFULL);
    *lo = (p00 & 0xFFFFFFFFULL) | (mid << 32);
    *hi = p11 + (p01 >> 32) + (p10 >> 32) + (mid >> 32);
#endif
}

static inline uint64_t bsgs_mulhi64(uint64_t a, uint64_t b) {
    uint64_t hi = 0, lo = 0;
    bsgs_mul64x64(a, b, &hi, &lo);
    (void)lo;
    return hi;
}

typedef struct {
    uint64_t lo;
    uint64_t hi;
} bsgs_u128_t;

static inline int u128_cmp(bsgs_u128_t a, bsgs_u128_t b) {
    if (a.hi != b.hi) return (a.hi < b.hi) ? -1 : 1;
    if (a.lo != b.lo) return (a.lo < b.lo) ? -1 : 1;
    return 0;
}

static inline bsgs_u128_t u128_add(bsgs_u128_t a, bsgs_u128_t b) {
    bsgs_u128_t r;
    r.lo = a.lo + b.lo;
    r.hi = a.hi + b.hi + (r.lo < a.lo ? 1ULL : 0ULL);
    return r;
}

static inline bsgs_u128_t u128_sub(bsgs_u128_t a, bsgs_u128_t b) {
    bsgs_u128_t r;
    r.lo = a.lo - b.lo;
    r.hi = a.hi - b.hi - (a.lo < b.lo ? 1ULL : 0ULL);
    return r;
}

static inline bsgs_u128_t u128_pow2(uint32_t bit) {
    bsgs_u128_t r = {0ULL, 0ULL};
    if (bit < 64u) r.lo = 1ULL << bit;
    else if (bit < 128u) r.hi = 1ULL << (bit - 64u);
    return r;
}

/* Exact ceiling division ceil(num / den) for 128-bit num and nonzero 64-bit den */
static uint64_t u128_ceil_div_u64(bsgs_u128_t num, uint64_t den) {
    if (den == 0ULL) return 0ULL;
    bsgs_u128_t adj = { den - 1ULL, 0ULL };
    bsgs_u128_t n = u128_add(num, adj);
    bsgs_u128_t q = {0ULL, 0ULL};
    bsgs_u128_t rem = {0ULL, 0ULL};
    for (int bit = 127; bit >= 0; --bit) {
        rem.hi = (rem.hi << 1) | (rem.lo >> 63);
        rem.lo = (rem.lo << 1) | ((bit >= 64) ? ((n.hi >> (bit - 64)) & 1ULL)
                                              : ((n.lo >> bit) & 1ULL));
        q.hi = (q.hi << 1) | (q.lo >> 63);
        q.lo = (q.lo << 1);
        if (rem.hi > 0ULL || rem.lo >= den) {
            bsgs_u128_t d = { den, 0ULL };
            rem = u128_sub(rem, d);
            q.lo |= 1ULL;
        }
    }
    return q.lo;
}

static void u256_set_pow2(kng_fe256_t *out, uint32_t bit) {
    kng_fe_zero(out);
    if (bit < 256u) {
        out->d[bit / 32u] = 1u << (bit % 32u);
    }
}

static void u256_add_u128(kng_fe256_t *out, const kng_fe256_t *base, bsgs_u128_t addend) {
    uint32_t rhs[8] = {
        (uint32_t)(addend.lo & 0xFFFFFFFFULL),
        (uint32_t)(addend.lo >> 32),
        (uint32_t)(addend.hi & 0xFFFFFFFFULL),
        (uint32_t)(addend.hi >> 32),
        0u, 0u, 0u, 0u
    };
    uint64_t carry = 0ULL;
    for (int i = 0; i < 8; ++i) {
        uint64_t s = (uint64_t)base->d[i] + (uint64_t)rhs[i] + carry;
        out->d[i] = (uint32_t)(s & 0xFFFFFFFFULL);
        carry = s >> 32;
    }
}

static bool u256_sub_u64(kng_fe256_t *out, const kng_fe256_t *base, uint64_t v) {
    uint32_t rhs[8] = {
        (uint32_t)(v & 0xFFFFFFFFULL),
        (uint32_t)(v >> 32),
        0u, 0u, 0u, 0u, 0u, 0u
    };
    uint64_t borrow = 0ULL;
    for (int i = 0; i < 8; ++i) {
        uint64_t a = (uint64_t)base->d[i];
        uint64_t b = (uint64_t)rhs[i] + borrow;
        if (a < b) {
            out->d[i] = (uint32_t)((a + (1ULL << 32)) - b);
            borrow = 1ULL;
        } else {
            out->d[i] = (uint32_t)(a - b);
            borrow = 0ULL;
        }
    }
    return borrow == 0ULL;
}

static bool u256_sub(kng_fe256_t *out, const kng_fe256_t *a, const kng_fe256_t *b) {
    uint64_t borrow = 0ULL;
    for (int i = 0; i < 8; ++i) {
        uint64_t av = (uint64_t)a->d[i];
        uint64_t bv = (uint64_t)b->d[i] + borrow;
        if (av < bv) {
            out->d[i] = (uint32_t)((av + (1ULL << 32)) - bv);
            borrow = 1ULL;
        } else {
            out->d[i] = (uint32_t)(av - bv);
            borrow = 0ULL;
        }
    }
    return borrow == 0ULL;
}

void bsgs_u256_to_compact_hex(char out65[65], const kng_fe256_t *k) {
    char full[65];
    kng_fe_to_hex(full, k);
    const char *p = full;
    while (*p == '0' && p[1] != '\0') p++;
    snprintf(out65, 65, "%s", p);
}

/* ============================================================================
 * Native Inline 4x64-Bit secp256k1 Field Arithmetic (fe64_t) & SafeGCD62 Inv
 * ============================================================================ */

#define BSGS_SECP_C64 0x1000003D1ULL

typedef struct {
    uint64_t v[4];
} fe64_t;

typedef struct {
    fe64_t  x;
    fe64_t  y;
    uint8_t inf;
} aff64_t;

typedef struct {
    fe64_t  x;
    fe64_t  y;
    fe64_t  z;
    uint8_t inf;
} jac64_t;

typedef struct {
    aff64_t pt;
    int64_t idx;
} tree_node64_t;

typedef struct {
    aff64_t J;
    fe64_t  inv_gamma;
    fe64_t  a_tilde;
    fe64_t  C_tilde;
    fe64_t  D_tilde;
} bsgs_cubic_stride64_t;

static inline fe64_t fe64_from_fe256(const kng_fe256_t *a) {
    fe64_t r;
    r.v[0] = ((uint64_t)a->d[1] << 32) | (uint64_t)a->d[0];
    r.v[1] = ((uint64_t)a->d[3] << 32) | (uint64_t)a->d[2];
    r.v[2] = ((uint64_t)a->d[5] << 32) | (uint64_t)a->d[4];
    r.v[3] = ((uint64_t)a->d[7] << 32) | (uint64_t)a->d[6];
    return r;
}

static inline void fe64_to_fe256(kng_fe256_t *out, fe64_t a) {
    out->d[0] = (uint32_t)(a.v[0] & 0xFFFFFFFFULL);
    out->d[1] = (uint32_t)(a.v[0] >> 32);
    out->d[2] = (uint32_t)(a.v[1] & 0xFFFFFFFFULL);
    out->d[3] = (uint32_t)(a.v[1] >> 32);
    out->d[4] = (uint32_t)(a.v[2] & 0xFFFFFFFFULL);
    out->d[5] = (uint32_t)(a.v[2] >> 32);
    out->d[6] = (uint32_t)(a.v[3] & 0xFFFFFFFFULL);
    out->d[7] = (uint32_t)(a.v[3] >> 32);
}

static inline aff64_t aff64_from_kng(const kng_affine_t *p) {
    aff64_t r;
    r.x   = fe64_from_fe256(&p->x);
    r.y   = fe64_from_fe256(&p->y);
    r.inf = p->inf;
    return r;
}

static inline fe64_t fe64_zero(void) {
    fe64_t r = {{ 0ULL, 0ULL, 0ULL, 0ULL }};
    return r;
}

static inline fe64_t fe64_one(void) {
    fe64_t r = {{ 1ULL, 0ULL, 0ULL, 0ULL }};
    return r;
}

static inline bool fe64_is_zero(fe64_t a) {
    return (a.v[0] | a.v[1] | a.v[2] | a.v[3]) == 0ULL;
}

static inline bool fe64_eq(fe64_t a, fe64_t b) {
    return ((a.v[0] ^ b.v[0]) | (a.v[1] ^ b.v[1]) |
            (a.v[2] ^ b.v[2]) | (a.v[3] ^ b.v[3])) == 0ULL;
}

#if defined(__SIZEOF_INT128__)
typedef unsigned __int128 bsgs_u128_nat_t;
typedef __int128          bsgs_s128_nat_t;

static inline fe64_t fe64_norm(fe64_t r) {
#if defined(__aarch64__) && (defined(__clang__) || defined(__GNUC__))
    fe64_t out;
    uint64_t s0, s1, s2, s3;
    const uint64_t c64 = BSGS_SECP_C64;
    __asm__ (
        "adds  %[s0], %[r0], %[c64]\n\t"
        "adcs  %[s1], %[r1], xzr\n\t"
        "adcs  %[s2], %[r2], xzr\n\t"
        "adcs  %[s3], %[r3], xzr\n\t"
        "csel  %[o0], %[s0], %[r0], cs\n\t"
        "csel  %[o1], %[s1], %[r1], cs\n\t"
        "csel  %[o2], %[s2], %[r2], cs\n\t"
        "csel  %[o3], %[s3], %[r3], cs\n\t"
        : [o0] "=&r" (out.v[0]), [o1] "=&r" (out.v[1]),
          [o2] "=&r" (out.v[2]), [o3] "=&r" (out.v[3]),
          [s0] "=&r" (s0), [s1] "=&r" (s1),
          [s2] "=&r" (s2), [s3] "=&r" (s3)
        : [r0] "r" (r.v[0]), [r1] "r" (r.v[1]),
          [r2] "r" (r.v[2]), [r3] "r" (r.v[3]),
          [c64] "r" (c64)
        : "cc"
    );
    return out;
#else
    bsgs_u128_nat_t t = (bsgs_u128_nat_t)r.v[0] + BSGS_SECP_C64;
    uint64_t s0 = (uint64_t)t;
    t = (bsgs_u128_nat_t)r.v[1] + (t >> 64);
    uint64_t s1 = (uint64_t)t;
    t = (bsgs_u128_nat_t)r.v[2] + (t >> 64);
    uint64_t s2 = (uint64_t)t;
    t = (bsgs_u128_nat_t)r.v[3] + (t >> 64);
    uint64_t s3 = (uint64_t)t;
    uint64_t ge = (uint64_t)(t >> 64);
    fe64_t out;
    out.v[0] = ge ? s0 : r.v[0];
    out.v[1] = ge ? s1 : r.v[1];
    out.v[2] = ge ? s2 : r.v[2];
    out.v[3] = ge ? s3 : r.v[3];
    return out;
#endif
}

/* Lazy add: requires at least one operand < p, result exact mod p and < 2^256 */
static inline fe64_t fe64_add_nr(fe64_t a, fe64_t b) {
#if defined(__aarch64__) && (defined(__clang__) || defined(__GNUC__))
    fe64_t out;
    uint64_t lo;
    const uint64_t c64 = BSGS_SECP_C64;
    __asm__ (
        "adds  %[r0], %[a0], %[b0]\n\t"
        "adcs  %[r1], %[a1], %[b1]\n\t"
        "adcs  %[r2], %[a2], %[b2]\n\t"
        "adcs  %[r3], %[a3], %[b3]\n\t"
        "csel  %[lo], %[c64], xzr, cs\n\t"
        "adds  %[r0], %[r0], %[lo]\n\t"
        "adcs  %[r1], %[r1], xzr\n\t"
        "adcs  %[r2], %[r2], xzr\n\t"
        "adc   %[r3], %[r3], xzr\n\t"
        : [r0] "=&r" (out.v[0]), [r1] "=&r" (out.v[1]),
          [r2] "=&r" (out.v[2]), [r3] "=&r" (out.v[3]),
          [lo] "=&r" (lo)
        : [a0] "r" (a.v[0]), [a1] "r" (a.v[1]), [a2] "r" (a.v[2]), [a3] "r" (a.v[3]),
          [b0] "r" (b.v[0]), [b1] "r" (b.v[1]), [b2] "r" (b.v[2]), [b3] "r" (b.v[3]),
          [c64] "r" (c64)
        : "cc"
    );
    return out;
#else
    bsgs_u128_nat_t t;
    t = (bsgs_u128_nat_t)a.v[0] + b.v[0]; uint64_t s0 = (uint64_t)t; t >>= 64;
    t += (bsgs_u128_nat_t)a.v[1] + b.v[1]; uint64_t s1 = (uint64_t)t; t >>= 64;
    t += (bsgs_u128_nat_t)a.v[2] + b.v[2]; uint64_t s2 = (uint64_t)t; t >>= 64;
    t += (bsgs_u128_nat_t)a.v[3] + b.v[3]; uint64_t s3 = (uint64_t)t;
    if (t >> 64) {
        t = (bsgs_u128_nat_t)s0 + BSGS_SECP_C64; s0 = (uint64_t)t; t >>= 64;
        t += s1; s1 = (uint64_t)t; t >>= 64;
        t += s2; s2 = (uint64_t)t; t >>= 64;
        s3 += (uint64_t)t;
    }
    fe64_t out = {{ s0, s1, s2, s3 }};
    return out;
#endif
}

static inline fe64_t fe64_add(fe64_t a, fe64_t b) {
#if defined(__aarch64__) && (defined(__clang__) || defined(__GNUC__))
    fe64_t out;
    uint64_t t0, t1, t2, t3, c1;
    const uint64_t c64 = BSGS_SECP_C64;
    __asm__ (
        "adds  %[r0], %[a0], %[b0]\n\t"
        "adcs  %[r1], %[a1], %[b1]\n\t"
        "adcs  %[r2], %[a2], %[b2]\n\t"
        "adcs  %[r3], %[a3], %[b3]\n\t"
        "adc   %[c1], xzr, xzr\n\t"
        "adds  %[t0], %[r0], %[c64]\n\t"
        "adcs  %[t1], %[r1], xzr\n\t"
        "adcs  %[t2], %[r2], xzr\n\t"
        "adcs  %[t3], %[r3], xzr\n\t"
        "ccmp  %[c1], #0, #0, cc\n\t"
        "csel  %[r0], %[t0], %[r0], ne\n\t"
        "csel  %[r1], %[t1], %[r1], ne\n\t"
        "csel  %[r2], %[t2], %[r2], ne\n\t"
        "csel  %[r3], %[t3], %[r3], ne\n\t"
        : [r0] "=&r" (out.v[0]), [r1] "=&r" (out.v[1]),
          [r2] "=&r" (out.v[2]), [r3] "=&r" (out.v[3]),
          [t0] "=&r" (t0), [t1] "=&r" (t1),
          [t2] "=&r" (t2), [t3] "=&r" (t3),
          [c1] "=&r" (c1)
        : [a0] "r" (a.v[0]), [a1] "r" (a.v[1]), [a2] "r" (a.v[2]), [a3] "r" (a.v[3]),
          [b0] "r" (b.v[0]), [b1] "r" (b.v[1]), [b2] "r" (b.v[2]), [b3] "r" (b.v[3]),
          [c64] "r" (c64)
        : "cc"
    );
    return out;
#else
    bsgs_u128_nat_t t;
    t = (bsgs_u128_nat_t)a.v[0] + b.v[0]; uint64_t s0 = (uint64_t)t; t >>= 64;
    t += (bsgs_u128_nat_t)a.v[1] + b.v[1]; uint64_t s1 = (uint64_t)t; t >>= 64;
    t += (bsgs_u128_nat_t)a.v[2] + b.v[2]; uint64_t s2 = (uint64_t)t; t >>= 64;
    t += (bsgs_u128_nat_t)a.v[3] + b.v[3]; uint64_t s3 = (uint64_t)t;
    uint64_t c1 = (uint64_t)(t >> 64);

    t = (bsgs_u128_nat_t)s0 + BSGS_SECP_C64; uint64_t p0 = (uint64_t)t; t >>= 64;
    t += s1; uint64_t p1 = (uint64_t)t; t >>= 64;
    t += s2; uint64_t p2 = (uint64_t)t; t >>= 64;
    t += s3; uint64_t p3 = (uint64_t)t;
    uint64_t c2 = (uint64_t)(t >> 64);

    uint64_t ge = c1 | c2;
    fe64_t out;
    out.v[0] = ge ? p0 : s0;
    out.v[1] = ge ? p1 : s1;
    out.v[2] = ge ? p2 : s2;
    out.v[3] = ge ? p3 : s3;
    return out;
#endif
}

static inline fe64_t fe64_sub(fe64_t a, fe64_t b) {
#if defined(__aarch64__) && (defined(__clang__) || defined(__GNUC__))
    fe64_t out;
    uint64_t t0, t1, t2, t3, adj;
    const uint64_t c64 = BSGS_SECP_C64;
    __asm__ (
        "subs  %[t0], %[a0], %[b0]\n\t"
        "sbcs  %[t1], %[a1], %[b1]\n\t"
        "sbcs  %[t2], %[a2], %[b2]\n\t"
        "sbcs  %[t3], %[a3], %[b3]\n\t"
        "csel  %[adj], %[c64], xzr, cc\n\t"
        "subs  %[r0], %[t0], %[adj]\n\t"
        "sbcs  %[r1], %[t1], xzr\n\t"
        "sbcs  %[r2], %[t2], xzr\n\t"
        "sbc   %[r3], %[t3], xzr\n\t"
        : [r0] "=&r" (out.v[0]), [r1] "=&r" (out.v[1]),
          [r2] "=&r" (out.v[2]), [r3] "=&r" (out.v[3]),
          [t0] "=&r" (t0), [t1] "=&r" (t1),
          [t2] "=&r" (t2), [t3] "=&r" (t3),
          [adj] "=&r" (adj)
        : [a0] "r" (a.v[0]), [a1] "r" (a.v[1]), [a2] "r" (a.v[2]), [a3] "r" (a.v[3]),
          [b0] "r" (b.v[0]), [b1] "r" (b.v[1]), [b2] "r" (b.v[2]), [b3] "r" (b.v[3]),
          [c64] "r" (c64)
        : "cc"
    );
    return out;
#else
    uint64_t d0 = a.v[0] - b.v[0];
    uint64_t br = (a.v[0] < b.v[0]) ? 1ULL : 0ULL;
    uint64_t sub1 = b.v[1] + br;
    uint64_t br1 = (a.v[1] < b.v[1]) || (br && a.v[1] == b.v[1]) ? 1ULL : 0ULL;
    uint64_t d1 = a.v[1] - sub1;
    uint64_t sub2 = b.v[2] + br1;
    uint64_t br2 = (a.v[2] < b.v[2]) || (br1 && a.v[2] == b.v[2]) ? 1ULL : 0ULL;
    uint64_t d2 = a.v[2] - sub2;
    uint64_t sub3 = b.v[3] + br2;
    uint64_t br3 = (a.v[3] < b.v[3]) || (br2 && a.v[3] == b.v[3]) ? 1ULL : 0ULL;
    uint64_t d3 = a.v[3] - sub3;

    uint64_t p0 = d0 - BSGS_SECP_C64;
    uint64_t nb = (d0 < BSGS_SECP_C64) ? 1ULL : 0ULL;
    uint64_t p1 = d1 - nb; nb = (nb && d1 == 0ULL) ? 1ULL : 0ULL;
    uint64_t p2 = d2 - nb; nb = (nb && d2 == 0ULL) ? 1ULL : 0ULL;
    uint64_t p3 = d3 - nb;

    fe64_t out;
    out.v[0] = br3 ? p0 : d0;
    out.v[1] = br3 ? p1 : d1;
    out.v[2] = br3 ? p2 : d2;
    out.v[3] = br3 ? p3 : d3;
    return out;
#endif
}

static inline fe64_t fe64_neg(fe64_t a) {
    return fe64_sub(fe64_zero(), a);
}

#if defined(__aarch64__) && (defined(__clang__) || defined(__GNUC__))
#define BSGS_ARM64_REDUCE512_FOLD_ASM \
    "mul   %[lo], %[t4], %[c64]\n\t" \
    "mul   %[hi], %[t5], %[c64]\n\t" \
    "adds  %[t0], %[t0], %[lo]\n\t" \
    "adcs  %[t1], %[t1], %[hi]\n\t" \
    "mul   %[lo], %[t6], %[c64]\n\t" \
    "mul   %[hi], %[t7], %[c64]\n\t" \
    "adcs  %[t2], %[t2], %[lo]\n\t" \
    "adcs  %[t3], %[t3], %[hi]\n\t" \
    "adc   %[r4], xzr, xzr\n\t" \
    "umulh %[lo], %[t4], %[c64]\n\t" \
    "umulh %[hi], %[t5], %[c64]\n\t" \
    "adds  %[t1], %[t1], %[lo]\n\t" \
    "adcs  %[t2], %[t2], %[hi]\n\t" \
    "umulh %[lo], %[t6], %[c64]\n\t" \
    "umulh %[hi], %[t7], %[c64]\n\t" \
    "adcs  %[t3], %[t3], %[lo]\n\t" \
    "adc   %[r4], %[r4], %[hi]\n\t" \
    "mul   %[lo], %[r4], %[c64]\n\t" \
    "umulh %[hi], %[r4], %[c64]\n\t"

#define BSGS_ARM64_REDUCE512_ASM \
    BSGS_ARM64_REDUCE512_FOLD_ASM \
    "adds  %[t0], %[t0], %[lo]\n\t" \
    "adcs  %[t1], %[t1], %[hi]\n\t" \
    "adcs  %[t2], %[t2], xzr\n\t" \
    "adcs  %[t3], %[t3], xzr\n\t" \
    "adc   %[r4], xzr, xzr\n\t" \
    "adds  %[t4], %[t0], %[c64]\n\t" \
    "adcs  %[t5], %[t1], xzr\n\t" \
    "adcs  %[t6], %[t2], xzr\n\t" \
    "adcs  %[t7], %[t3], xzr\n\t" \
    "ccmp  %[r4], #0, #0, cc\n\t" \
    "csel  %[t0], %[t4], %[t0], ne\n\t" \
    "csel  %[t1], %[t5], %[t1], ne\n\t" \
    "csel  %[t2], %[t6], %[t2], ne\n\t" \
    "csel  %[t3], %[t7], %[t3], ne\n\t"

#define BSGS_ARM64_REDUCE512_NR_ASM \
    BSGS_ARM64_REDUCE512_FOLD_ASM \
    "adds  %[t0], %[t0], %[lo]\n\t" \
    "adcs  %[t1], %[t1], %[hi]\n\t" \
    "adcs  %[t2], %[t2], xzr\n\t" \
    "adcs  %[t3], %[t3], xzr\n\t" \
    "csel  %[lo], %[c64], xzr, cs\n\t" \
    "adds  %[t0], %[t0], %[lo]\n\t" \
    "adc   %[t1], %[t1], xzr\n\t"

#define BSGS_ARM64_MUL_BODY_ASM \
        "mul   %[t0], %[a0], %[b0]\n\t" \
        "mul   %[t1], %[a0], %[b1]\n\t" \
        "mul   %[t2], %[a0], %[b2]\n\t" \
        "mul   %[t3], %[a0], %[b3]\n\t" \
        "umulh %[lo], %[a0], %[b0]\n\t" \
        "umulh %[hi], %[a0], %[b1]\n\t" \
        "adds  %[t1], %[t1], %[lo]\n\t" \
        "adcs  %[t2], %[t2], %[hi]\n\t" \
        "umulh %[lo], %[a0], %[b2]\n\t" \
        "umulh %[hi], %[a0], %[b3]\n\t" \
        "adcs  %[t3], %[t3], %[lo]\n\t" \
        "adc   %[t4], %[hi], xzr\n\t" \
        "mul   %[lo], %[a1], %[b0]\n\t" \
        "mul   %[hi], %[a1], %[b1]\n\t" \
        "adds  %[t1], %[t1], %[lo]\n\t" \
        "adcs  %[t2], %[t2], %[hi]\n\t" \
        "mul   %[lo], %[a1], %[b2]\n\t" \
        "mul   %[hi], %[a1], %[b3]\n\t" \
        "adcs  %[t3], %[t3], %[lo]\n\t" \
        "adcs  %[t4], %[t4], %[hi]\n\t" \
        "adc   %[t5], xzr, xzr\n\t" \
        "umulh %[lo], %[a1], %[b0]\n\t" \
        "umulh %[hi], %[a1], %[b1]\n\t" \
        "adds  %[t2], %[t2], %[lo]\n\t" \
        "adcs  %[t3], %[t3], %[hi]\n\t" \
        "umulh %[lo], %[a1], %[b2]\n\t" \
        "umulh %[hi], %[a1], %[b3]\n\t" \
        "adcs  %[t4], %[t4], %[lo]\n\t" \
        "adc   %[t5], %[t5], %[hi]\n\t" \
        "mul   %[lo], %[a2], %[b0]\n\t" \
        "mul   %[hi], %[a2], %[b1]\n\t" \
        "adds  %[t2], %[t2], %[lo]\n\t" \
        "adcs  %[t3], %[t3], %[hi]\n\t" \
        "mul   %[lo], %[a2], %[b2]\n\t" \
        "mul   %[hi], %[a2], %[b3]\n\t" \
        "adcs  %[t4], %[t4], %[lo]\n\t" \
        "adcs  %[t5], %[t5], %[hi]\n\t" \
        "adc   %[t6], xzr, xzr\n\t" \
        "umulh %[lo], %[a2], %[b0]\n\t" \
        "umulh %[hi], %[a2], %[b1]\n\t" \
        "adds  %[t3], %[t3], %[lo]\n\t" \
        "adcs  %[t4], %[t4], %[hi]\n\t" \
        "umulh %[lo], %[a2], %[b2]\n\t" \
        "umulh %[hi], %[a2], %[b3]\n\t" \
        "adcs  %[t5], %[t5], %[lo]\n\t" \
        "adc   %[t6], %[t6], %[hi]\n\t" \
        "mul   %[lo], %[a3], %[b0]\n\t" \
        "mul   %[hi], %[a3], %[b1]\n\t" \
        "adds  %[t3], %[t3], %[lo]\n\t" \
        "adcs  %[t4], %[t4], %[hi]\n\t" \
        "mul   %[lo], %[a3], %[b2]\n\t" \
        "mul   %[hi], %[a3], %[b3]\n\t" \
        "adcs  %[t5], %[t5], %[lo]\n\t" \
        "adcs  %[t6], %[t6], %[hi]\n\t" \
        "adc   %[t7], xzr, xzr\n\t" \
        "umulh %[lo], %[a3], %[b0]\n\t" \
        "umulh %[hi], %[a3], %[b1]\n\t" \
        "adds  %[t4], %[t4], %[lo]\n\t" \
        "adcs  %[t5], %[t5], %[hi]\n\t" \
        "umulh %[lo], %[a3], %[b2]\n\t" \
        "umulh %[hi], %[a3], %[b3]\n\t" \
        "adcs  %[t6], %[t6], %[lo]\n\t" \
        "adc   %[t7], %[t7], %[hi]\n\t"

#define BSGS_ARM64_SQR_BODY_ASM \
        "mul   %[t1], %[a0], %[a1]\n\t" \
        "mul   %[t2], %[a0], %[a2]\n\t" \
        "mul   %[t3], %[a0], %[a3]\n\t" \
        "umulh %[lo], %[a0], %[a1]\n\t" \
        "umulh %[hi], %[a0], %[a2]\n\t" \
        "adds  %[t2], %[t2], %[lo]\n\t" \
        "adcs  %[t3], %[t3], %[hi]\n\t" \
        "umulh %[lo], %[a0], %[a3]\n\t" \
        "adc   %[t4], %[lo], xzr\n\t" \
        "mul   %[lo], %[a1], %[a2]\n\t" \
        "mul   %[hi], %[a1], %[a3]\n\t" \
        "adds  %[t3], %[t3], %[lo]\n\t" \
        "adcs  %[t4], %[t4], %[hi]\n\t" \
        "adc   %[t5], xzr, xzr\n\t" \
        "umulh %[lo], %[a1], %[a2]\n\t" \
        "umulh %[hi], %[a1], %[a3]\n\t" \
        "adds  %[t4], %[t4], %[lo]\n\t" \
        "adc   %[t5], %[t5], %[hi]\n\t" \
        "mul   %[lo], %[a2], %[a3]\n\t" \
        "umulh %[hi], %[a2], %[a3]\n\t" \
        "adds  %[t5], %[t5], %[lo]\n\t" \
        "adc   %[t6], %[hi], xzr\n\t" \
        "adds  %[t1], %[t1], %[t1]\n\t" \
        "adcs  %[t2], %[t2], %[t2]\n\t" \
        "adcs  %[t3], %[t3], %[t3]\n\t" \
        "adcs  %[t4], %[t4], %[t4]\n\t" \
        "adcs  %[t5], %[t5], %[t5]\n\t" \
        "adcs  %[t6], %[t6], %[t6]\n\t" \
        "adc   %[t7], xzr, xzr\n\t" \
        "mul   %[t0], %[a0], %[a0]\n\t" \
        "umulh %[lo], %[a0], %[a0]\n\t" \
        "mul   %[hi], %[a1], %[a1]\n\t" \
        "adds  %[t1], %[t1], %[lo]\n\t" \
        "adcs  %[t2], %[t2], %[hi]\n\t" \
        "umulh %[lo], %[a1], %[a1]\n\t" \
        "mul   %[hi], %[a2], %[a2]\n\t" \
        "adcs  %[t3], %[t3], %[lo]\n\t" \
        "adcs  %[t4], %[t4], %[hi]\n\t" \
        "umulh %[lo], %[a2], %[a2]\n\t" \
        "mul   %[hi], %[a3], %[a3]\n\t" \
        "adcs  %[t5], %[t5], %[lo]\n\t" \
        "adcs  %[t6], %[t6], %[hi]\n\t" \
        "umulh %[lo], %[a3], %[a3]\n\t" \
        "adc   %[t7], %[t7], %[lo]\n\t"

static inline fe64_t fe64_mul(fe64_t a, fe64_t b) {
    fe64_t out;
    uint64_t t4, t5, t6, t7, lo, hi, r4;
    const uint64_t c64 = BSGS_SECP_C64;
    __asm__ (
        BSGS_ARM64_MUL_BODY_ASM
        BSGS_ARM64_REDUCE512_ASM
        : [t0] "=&r" (out.v[0]), [t1] "=&r" (out.v[1]),
          [t2] "=&r" (out.v[2]), [t3] "=&r" (out.v[3]),
          [t4] "=&r" (t4), [t5] "=&r" (t5),
          [t6] "=&r" (t6), [t7] "=&r" (t7),
          [lo] "=&r" (lo), [hi] "=&r" (hi), [r4] "=&r" (r4)
        : [a0] "r" (a.v[0]), [a1] "r" (a.v[1]), [a2] "r" (a.v[2]), [a3] "r" (a.v[3]),
          [b0] "r" (b.v[0]), [b1] "r" (b.v[1]), [b2] "r" (b.v[2]), [b3] "r" (b.v[3]),
          [c64] "r" (c64)
        : "cc"
    );
    return out;
}

static inline fe64_t fe64_mul_nr(fe64_t a, fe64_t b) {
    fe64_t out;
    uint64_t t4, t5, t6, t7, lo, hi, r4;
    const uint64_t c64 = BSGS_SECP_C64;
    __asm__ (
        BSGS_ARM64_MUL_BODY_ASM
        BSGS_ARM64_REDUCE512_NR_ASM
        : [t0] "=&r" (out.v[0]), [t1] "=&r" (out.v[1]),
          [t2] "=&r" (out.v[2]), [t3] "=&r" (out.v[3]),
          [t4] "=&r" (t4), [t5] "=&r" (t5),
          [t6] "=&r" (t6), [t7] "=&r" (t7),
          [lo] "=&r" (lo), [hi] "=&r" (hi), [r4] "=&r" (r4)
        : [a0] "r" (a.v[0]), [a1] "r" (a.v[1]), [a2] "r" (a.v[2]), [a3] "r" (a.v[3]),
          [b0] "r" (b.v[0]), [b1] "r" (b.v[1]), [b2] "r" (b.v[2]), [b3] "r" (b.v[3]),
          [c64] "r" (c64)
        : "cc"
    );
    return out;
}

static inline fe64_t fe64_sqr(fe64_t a) {
    fe64_t out;
    uint64_t t4, t5, t6, t7, lo, hi, r4;
    const uint64_t c64 = BSGS_SECP_C64;
    __asm__ (
        BSGS_ARM64_SQR_BODY_ASM
        BSGS_ARM64_REDUCE512_ASM
        : [t0] "=&r" (out.v[0]), [t1] "=&r" (out.v[1]),
          [t2] "=&r" (out.v[2]), [t3] "=&r" (out.v[3]),
          [t4] "=&r" (t4), [t5] "=&r" (t5),
          [t6] "=&r" (t6), [t7] "=&r" (t7),
          [lo] "=&r" (lo), [hi] "=&r" (hi), [r4] "=&r" (r4)
        : [a0] "r" (a.v[0]), [a1] "r" (a.v[1]), [a2] "r" (a.v[2]), [a3] "r" (a.v[3]),
          [c64] "r" (c64)
        : "cc"
    );
    return out;
}

static inline fe64_t fe64_sqr_nr(fe64_t a) {
    fe64_t out;
    uint64_t t4, t5, t6, t7, lo, hi, r4;
    const uint64_t c64 = BSGS_SECP_C64;
    __asm__ (
        BSGS_ARM64_SQR_BODY_ASM
        BSGS_ARM64_REDUCE512_NR_ASM
        : [t0] "=&r" (out.v[0]), [t1] "=&r" (out.v[1]),
          [t2] "=&r" (out.v[2]), [t3] "=&r" (out.v[3]),
          [t4] "=&r" (t4), [t5] "=&r" (t5),
          [t6] "=&r" (t6), [t7] "=&r" (t7),
          [lo] "=&r" (lo), [hi] "=&r" (hi), [r4] "=&r" (r4)
        : [a0] "r" (a.v[0]), [a1] "r" (a.v[1]), [a2] "r" (a.v[2]), [a3] "r" (a.v[3]),
          [c64] "r" (c64)
        : "cc"
    );
    return out;
}
#else
static inline fe64_t fe64_reduce512(const uint64_t t[8]) {
    bsgs_u128_nat_t acc;
    acc  = (bsgs_u128_nat_t)t[4] * BSGS_SECP_C64 + t[0]; uint64_t r0 = (uint64_t)acc; acc >>= 64;
    acc += (bsgs_u128_nat_t)t[5] * BSGS_SECP_C64 + t[1]; uint64_t r1 = (uint64_t)acc; acc >>= 64;
    acc += (bsgs_u128_nat_t)t[6] * BSGS_SECP_C64 + t[2]; uint64_t r2 = (uint64_t)acc; acc >>= 64;
    acc += (bsgs_u128_nat_t)t[7] * BSGS_SECP_C64 + t[3]; uint64_t r3 = (uint64_t)acc;
    uint64_t r4 = (uint64_t)(acc >> 64);

    bsgs_u128_nat_t fold = (bsgs_u128_nat_t)r4 * BSGS_SECP_C64 + r0;
    r0 = (uint64_t)fold; fold = (fold >> 64) + r1;
    r1 = (uint64_t)fold; fold = (fold >> 64) + r2;
    r2 = (uint64_t)fold; fold = (fold >> 64) + r3;
    r3 = (uint64_t)fold;
    uint64_t wrap = ((uint64_t)(fold >> 64)) ? BSGS_SECP_C64 : 0ULL;

    bsgs_u128_nat_t w = (bsgs_u128_nat_t)r0 + wrap;
    fe64_t out;
    out.v[0] = (uint64_t)w; w = (w >> 64) + r1;
    out.v[1] = (uint64_t)w; w = (w >> 64) + r2;
    out.v[2] = (uint64_t)w; w = (w >> 64) + r3;
    out.v[3] = (uint64_t)w;
    return fe64_norm(out);
}

static inline fe64_t fe64_mul(fe64_t a, fe64_t b) {
    uint64_t t[8];
    bsgs_u128_nat_t c;

    c = (bsgs_u128_nat_t)a.v[0] * b.v[0];          t[0] = (uint64_t)c; c >>= 64;
    c += (bsgs_u128_nat_t)a.v[0] * b.v[1];         t[1] = (uint64_t)c; c >>= 64;
    c += (bsgs_u128_nat_t)a.v[0] * b.v[2];         t[2] = (uint64_t)c; c >>= 64;
    c += (bsgs_u128_nat_t)a.v[0] * b.v[3];         t[3] = (uint64_t)c; t[4] = (uint64_t)(c >> 64);

    c = (bsgs_u128_nat_t)a.v[1] * b.v[0] + t[1];   t[1] = (uint64_t)c; c >>= 64;
    c += (bsgs_u128_nat_t)a.v[1] * b.v[1] + t[2];  t[2] = (uint64_t)c; c >>= 64;
    c += (bsgs_u128_nat_t)a.v[1] * b.v[2] + t[3];  t[3] = (uint64_t)c; c >>= 64;
    c += (bsgs_u128_nat_t)a.v[1] * b.v[3] + t[4];  t[4] = (uint64_t)c; t[5] = (uint64_t)(c >> 64);

    c = (bsgs_u128_nat_t)a.v[2] * b.v[0] + t[2];   t[2] = (uint64_t)c; c >>= 64;
    c += (bsgs_u128_nat_t)a.v[2] * b.v[1] + t[3];  t[3] = (uint64_t)c; c >>= 64;
    c += (bsgs_u128_nat_t)a.v[2] * b.v[2] + t[4];  t[4] = (uint64_t)c; c >>= 64;
    c += (bsgs_u128_nat_t)a.v[2] * b.v[3] + t[5];  t[5] = (uint64_t)c; t[6] = (uint64_t)(c >> 64);

    c = (bsgs_u128_nat_t)a.v[3] * b.v[0] + t[3];   t[3] = (uint64_t)c; c >>= 64;
    c += (bsgs_u128_nat_t)a.v[3] * b.v[1] + t[4];  t[4] = (uint64_t)c; c >>= 64;
    c += (bsgs_u128_nat_t)a.v[3] * b.v[2] + t[5];  t[5] = (uint64_t)c; c >>= 64;
    c += (bsgs_u128_nat_t)a.v[3] * b.v[3] + t[6];  t[6] = (uint64_t)c; t[7] = (uint64_t)(c >> 64);

    return fe64_reduce512(t);
}

static inline fe64_t fe64_sqr(fe64_t a) {
    uint64_t t[8];
    const uint64_t a0 = a.v[0], a1 = a.v[1], a2 = a.v[2], a3 = a.v[3];
    bsgs_u128_nat_t p, c;

    /* 6 off-diagonal products */
    p = (bsgs_u128_nat_t)a0 * a1;        t[1] = (uint64_t)p; c = p >> 64;
    p = (bsgs_u128_nat_t)a0 * a2 + c;    t[2] = (uint64_t)p; c = p >> 64;
    p = (bsgs_u128_nat_t)a0 * a3 + c;    t[3] = (uint64_t)p; t[4] = (uint64_t)(p >> 64);

    p = (bsgs_u128_nat_t)a1 * a2 + t[3]; t[3] = (uint64_t)p; c = p >> 64;
    p = (bsgs_u128_nat_t)a1 * a3 + t[4] + c; t[4] = (uint64_t)p; t[5] = (uint64_t)(p >> 64);

    p = (bsgs_u128_nat_t)a2 * a3 + t[5]; t[5] = (uint64_t)p; t[6] = (uint64_t)(p >> 64);

    /* Double off-diagonal sum */
    t[7] = t[6] >> 63;
    t[6] = (t[6] << 1) | (t[5] >> 63);
    t[5] = (t[5] << 1) | (t[4] >> 63);
    t[4] = (t[4] << 1) | (t[3] >> 63);
    t[3] = (t[3] << 1) | (t[2] >> 63);
    t[2] = (t[2] << 1) | (t[1] >> 63);
    t[1] = t[1] << 1;

    /* Add 4 diagonal squares */
    p = (bsgs_u128_nat_t)a0 * a0;
    t[0] = (uint64_t)p;
    p = (bsgs_u128_nat_t)t[1] + (p >> 64); t[1] = (uint64_t)p; c = p >> 64;

    p = (bsgs_u128_nat_t)a1 * a1;
    bsgs_u128_nat_t s = (bsgs_u128_nat_t)t[2] + (uint64_t)p + c;
    t[2] = (uint64_t)s; c = s >> 64;
    s = (bsgs_u128_nat_t)t[3] + (p >> 64) + c;
    t[3] = (uint64_t)s; c = s >> 64;

    p = (bsgs_u128_nat_t)a2 * a2;
    s = (bsgs_u128_nat_t)t[4] + (uint64_t)p + c;
    t[4] = (uint64_t)s; c = s >> 64;
    s = (bsgs_u128_nat_t)t[5] + (p >> 64) + c;
    t[5] = (uint64_t)s; c = s >> 64;

    p = (bsgs_u128_nat_t)a3 * a3;
    s = (bsgs_u128_nat_t)t[6] + (uint64_t)p + c;
    t[6] = (uint64_t)s; c = s >> 64;
    t[7] = t[7] + (uint64_t)(p >> 64) + (uint64_t)c;

    return fe64_reduce512(t);
}
#define fe64_mul_nr fe64_mul
#define fe64_sqr_nr fe64_sqr
#endif

/* Bernstein-Yang SafeGCD62 variable-time modular inverse mod secp256k1 p */
#define BSGS_M62_MASK 0x3FFFFFFFFFFFFFFFULL
#define BSGS_P_INV62  0x1838091DD2253531ULL

typedef struct {
    int64_t v[5];
} bsgs_fe62_t;

typedef struct {
    int64_t u, v, q, r;
} bsgs_trans2x2_t;

static const int64_t BSGS_SECP_P62[5] = {
    0x3FFFFFFEFFFFFC2FLL,
    0x3FFFFFFFFFFFFFFFLL,
    0x3FFFFFFFFFFFFFFFLL,
    0x3FFFFFFFFFFFFFFFLL,
    0xFFLL
};

static inline bsgs_fe62_t bsgs_fe64_to_fe62(fe64_t a) {
    bsgs_fe62_t r;
    r.v[0] = (int64_t)(a.v[0] & BSGS_M62_MASK);
    r.v[1] = (int64_t)(((a.v[0] >> 62) | (a.v[1] << 2)) & BSGS_M62_MASK);
    r.v[2] = (int64_t)(((a.v[1] >> 60) | (a.v[2] << 4)) & BSGS_M62_MASK);
    r.v[3] = (int64_t)(((a.v[2] >> 58) | (a.v[3] << 6)) & BSGS_M62_MASK);
    r.v[4] = (int64_t)(a.v[3] >> 56);
    return r;
}

static inline fe64_t bsgs_fe62_to_fe64(bsgs_fe62_t a) {
    uint64_t a0 = (uint64_t)a.v[0];
    uint64_t a1 = (uint64_t)a.v[1];
    uint64_t a2 = (uint64_t)a.v[2];
    uint64_t a3 = (uint64_t)a.v[3];
    uint64_t a4 = (uint64_t)a.v[4];
    fe64_t r;
    r.v[0] = a0 | (a1 << 62);
    r.v[1] = (a1 >> 2) | (a2 << 60);
    r.v[2] = (a2 >> 4) | (a3 << 58);
    r.v[3] = (a3 >> 6) | (a4 << 56);
    return fe64_norm(r);
}

static inline int64_t bsgs_divsteps_62_var(
    int64_t eta,
    uint64_t f0,
    uint64_t g0,
    bsgs_trans2x2_t *t
) {
    int64_t u = 1, v = 0, q = 0, r = 1;
    int i = 62;
    f0 &= BSGS_M62_MASK;
    g0 &= BSGS_M62_MASK;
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
            g0 = (g0 - f0) & BSGS_M62_MASK;
            q -= u;
            r -= v;
        } else {
            g0 = (g0 + f0) & BSGS_M62_MASK;
            q += u;
            r += v;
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
    t->u = u;
    t->v = v;
    t->q = q;
    t->r = r;
    return eta;
}

static inline void bsgs_update_fg_62(
    bsgs_fe62_t *f,
    bsgs_fe62_t *g,
    const bsgs_trans2x2_t *t
) {
    const int64_t u = t->u, v = t->v, q = t->q, r = t->r;
    bsgs_fe62_t nf, ng;
    bsgs_s128_nat_t cf = (bsgs_s128_nat_t)u * f->v[0] + (bsgs_s128_nat_t)v * g->v[0];
    bsgs_s128_nat_t cg = (bsgs_s128_nat_t)q * f->v[0] + (bsgs_s128_nat_t)r * g->v[0];
    cf >>= 62;
    cg >>= 62;
    for (int i = 1; i < 5; ++i) {
        cf += (bsgs_s128_nat_t)u * f->v[i] + (bsgs_s128_nat_t)v * g->v[i];
        cg += (bsgs_s128_nat_t)q * f->v[i] + (bsgs_s128_nat_t)r * g->v[i];
        uint64_t lf = (uint64_t)cf & BSGS_M62_MASK;
        uint64_t lg = (uint64_t)cg & BSGS_M62_MASK;
        nf.v[i - 1] = (int64_t)lf;
        ng.v[i - 1] = (int64_t)lg;
        cf = (cf - (bsgs_s128_nat_t)lf) >> 62;
        cg = (cg - (bsgs_s128_nat_t)lg) >> 62;
    }
    nf.v[4] = (int64_t)cf;
    ng.v[4] = (int64_t)cg;
    *f = nf;
    *g = ng;
}

static inline bsgs_fe62_t bsgs_step_de_62(
    int64_t u,
    int64_t v,
    const bsgs_fe62_t *d,
    const bsgs_fe62_t *e
) {
    bsgs_s128_nat_t c = (bsgs_s128_nat_t)u * d->v[0] + (bsgs_s128_nat_t)v * e->v[0];
    int64_t sd = (d->v[4] < 0) ? 1 : 0;
    int64_t se = (e->v[4] < 0) ? 1 : 0;
    int64_t S  = (sd ? u : 0) + (se ? v : 0);
    int64_t U  = ((u > 0) ? u : 0) + ((v > 0) ? v : 0);
    uint64_t cd0 = (uint64_t)c & BSGS_M62_MASK;
    uint64_t m0  = (cd0 * BSGS_P_INV62) & BSGS_M62_MASK;
    uint64_t m2u = (m0 - (uint64_t)S) & BSGS_M62_MASK;
    int64_t m2   = (m2u >= (uint64_t)((1LL << 62) - U))
                 ? ((int64_t)m2u - (1LL << 62))
                 : (int64_t)m2u;
    int64_t md   = m2 + S;

    c += (bsgs_s128_nat_t)md * BSGS_SECP_P62[0];
    c >>= 62;
    bsgs_fe62_t out;
    for (int i = 1; i < 5; ++i) {
        c += (bsgs_s128_nat_t)u * d->v[i] + (bsgs_s128_nat_t)v * e->v[i]
           + (bsgs_s128_nat_t)md * BSGS_SECP_P62[i];
        uint64_t l = (uint64_t)c & BSGS_M62_MASK;
        out.v[i - 1] = (int64_t)l;
        c = (c - (bsgs_s128_nat_t)l) >> 62;
    }
    out.v[4] = (int64_t)c;
    return out;
}

static fe64_t fe64_inv(fe64_t x) {
    if (fe64_is_zero(x)) return fe64_zero();
    bsgs_fe62_t f = {{
        BSGS_SECP_P62[0], BSGS_SECP_P62[1], BSGS_SECP_P62[2], BSGS_SECP_P62[3], BSGS_SECP_P62[4]
    }};
    bsgs_fe62_t g = bsgs_fe64_to_fe62(x);
    bsgs_fe62_t d = {{ 0, 0, 0, 0, 0 }};
    bsgs_fe62_t e = {{ 1, 0, 0, 0, 0 }};
    int64_t eta = -1;
    bsgs_trans2x2_t t;

    while ((g.v[0] | g.v[1] | g.v[2] | g.v[3] | g.v[4]) != 0) {
        eta = bsgs_divsteps_62_var(eta, (uint64_t)f.v[0], (uint64_t)g.v[0], &t);
        bsgs_update_fg_62(&f, &g, &t);
        bsgs_fe62_t nd = bsgs_step_de_62(t.u, t.v, &d, &e);
        bsgs_fe62_t ne = bsgs_step_de_62(t.q, t.r, &d, &e);
        d = nd;
        e = ne;
    }

    if (f.v[4] < 0) {
        int64_t borrow = 0;
        for (int i = 0; i < 4; ++i) {
            int64_t v = -d.v[i] - borrow;
            if (v < 0) {
                v += (1LL << 62);
                borrow = 1;
            } else {
                borrow = 0;
            }
            d.v[i] = v;
        }
        d.v[4] = -d.v[4] - borrow;
    }
    if (d.v[4] < 0) {
        int64_t carry = 0;
        for (int i = 0; i < 4; ++i) {
            int64_t v = d.v[i] + BSGS_SECP_P62[i] + carry;
            d.v[i] = (int64_t)((uint64_t)v & BSGS_M62_MASK);
            carry = v >> 62;
        }
        d.v[4] += BSGS_SECP_P62[4] + carry;
    }
    return bsgs_fe62_to_fe64(d);
}

#else /* !__SIZEOF_INT128__: clean portable fallback via kng_fe_* */

static inline fe64_t fe64_add(fe64_t a, fe64_t b) {
    kng_fe256_t ka, kb, kr;
    fe64_to_fe256(&ka, a); fe64_to_fe256(&kb, b);
    kng_fe_add(&kr, &ka, &kb);
    return fe64_from_fe256(&kr);
}

static inline fe64_t fe64_sub(fe64_t a, fe64_t b) {
    kng_fe256_t ka, kb, kr;
    fe64_to_fe256(&ka, a); fe64_to_fe256(&kb, b);
    kng_fe_sub(&kr, &ka, &kb);
    return fe64_from_fe256(&kr);
}

static inline fe64_t fe64_neg(fe64_t a) {
    return fe64_sub(fe64_zero(), a);
}

static inline fe64_t fe64_mul(fe64_t a, fe64_t b) {
    kng_fe256_t ka, kb, kr;
    fe64_to_fe256(&ka, a); fe64_to_fe256(&kb, b);
    kng_fe_mul(&kr, &ka, &kb);
    return fe64_from_fe256(&kr);
}

static inline fe64_t fe64_sqr(fe64_t a) {
    return fe64_mul(a, a);
}

static fe64_t fe64_inv(fe64_t a) {
    kng_fe256_t ka, kr;
    fe64_to_fe256(&ka, a);
    kng_fe_inv(&kr, &ka);
    return fe64_from_fe256(&kr);
}

#define fe64_norm(x) (x)
#define fe64_add_nr  fe64_add
#define fe64_mul_nr  fe64_mul
#define fe64_sqr_nr  fe64_sqr

#endif /* __SIZEOF_INT128__ */

static fe64_t fe64_pow_u32x8(fe64_t base, const uint32_t exp[8]) {
    fe64_t acc = fe64_one();
    fe64_t cur = base;
    for (int w = 0; w < 8; ++w) {
        uint32_t bits = exp[w];
        for (int b = 0; b < 32; ++b) {
            if (bits & (1u << b)) {
                acc = fe64_mul(acc, cur);
            }
            cur = fe64_sqr(cur);
        }
    }
    return acc;
}

/* Native 4x64 Montgomery batch inversion with 4-way ILP zero-free fast path */
static inline void fe64_batch_inv_scratch(
    fe64_t *out,
    const fe64_t *in,
    fe64_t *pref,
    size_t n,
    bool has_zeros
) {
    if (n == 0u) return;
    if (!has_zeros) {
        if (n < 8u) {
            fe64_t acc = in[0];
            pref[0] = fe64_one();
            for (size_t i = 1u; i < n; ++i) {
                pref[i] = acc;
                acc = fe64_mul_nr(acc, in[i]);
            }
            fe64_t inv_acc = fe64_inv(fe64_norm(acc));
            for (size_t i = n - 1u; i > 0u; --i) {
                out[i] = fe64_mul_nr(inv_acc, pref[i]);
                inv_acc = fe64_mul_nr(inv_acc, in[i]);
            }
            out[0] = inv_acc;
            return;
        }

        const size_t m = n & ~(size_t)3u;
        fe64_t acc0 = in[0], acc1 = in[1], acc2 = in[2], acc3 = in[3];
        pref[0] = fe64_one();
        pref[1] = fe64_one();
        pref[2] = fe64_one();
        pref[3] = fe64_one();
        for (size_t i = 4u; i < m; i += 4u) {
            pref[i]      = acc0; acc0 = fe64_mul_nr(acc0, in[i]);
            pref[i + 1u] = acc1; acc1 = fe64_mul_nr(acc1, in[i + 1u]);
            pref[i + 2u] = acc2; acc2 = fe64_mul_nr(acc2, in[i + 2u]);
            pref[i + 3u] = acc3; acc3 = fe64_mul_nr(acc3, in[i + 3u]);
        }
        for (size_t i = m; i < n; ++i) {
            pref[i] = acc0;
            acc0 = fe64_mul_nr(acc0, in[i]);
        }

        fe64_t p01 = fe64_mul_nr(acc0, acc1);
        fe64_t p23 = fe64_mul_nr(acc2, acc3);
        fe64_t tot = fe64_mul_nr(p01, p23);
        fe64_t inv_tot = fe64_inv(fe64_norm(tot));
        fe64_t inv_01 = fe64_mul_nr(inv_tot, p23);
        fe64_t inv_23 = fe64_mul_nr(inv_tot, p01);
        fe64_t inv0 = fe64_mul_nr(inv_01, acc1);
        fe64_t inv1 = fe64_mul_nr(inv_01, acc0);
        fe64_t inv2 = fe64_mul_nr(inv_23, acc3);
        fe64_t inv3 = fe64_mul_nr(inv_23, acc2);

        for (size_t i = n; i > m; --i) {
            size_t idx = i - 1u;
            out[idx] = fe64_mul_nr(inv0, pref[idx]);
            inv0 = fe64_mul_nr(inv0, in[idx]);
        }
        for (size_t i = m; i > 4u; i -= 4u) {
            size_t k = i - 4u;
            out[k]      = fe64_mul_nr(inv0, pref[k]);      inv0 = fe64_mul_nr(inv0, in[k]);
            out[k + 1u] = fe64_mul_nr(inv1, pref[k + 1u]); inv1 = fe64_mul_nr(inv1, in[k + 1u]);
            out[k + 2u] = fe64_mul_nr(inv2, pref[k + 2u]); inv2 = fe64_mul_nr(inv2, in[k + 2u]);
            out[k + 3u] = fe64_mul_nr(inv3, pref[k + 3u]); inv3 = fe64_mul_nr(inv3, in[k + 3u]);
        }
        out[0] = inv0;
        out[1] = inv1;
        out[2] = inv2;
        out[3] = inv3;
        return;
    }

    fe64_t acc = fe64_one();
    size_t first_nz = (size_t)-1;
    for (size_t i = 0u; i < n; ++i) {
        pref[i] = acc;
        if (!fe64_is_zero(in[i])) {
            if (first_nz == (size_t)-1) {
                acc = in[i];
                first_nz = i;
            } else {
                acc = fe64_mul(acc, in[i]);
            }
        }
    }
    if (first_nz == (size_t)-1) {
        for (size_t i = 0u; i < n; ++i) out[i] = fe64_zero();
        return;
    }
    fe64_t inv_acc = fe64_inv(acc);
    for (size_t k = n; k > 0u; --k) {
        size_t i = k - 1u;
        if (fe64_is_zero(in[i])) {
            out[i] = fe64_zero();
        } else if (i == first_nz) {
            out[i] = inv_acc;
        } else {
            out[i] = fe64_mul(inv_acc, pref[i]);
            inv_acc = fe64_mul(inv_acc, in[i]);
        }
    }
}

static inline aff64_t aff64_add(aff64_t p, aff64_t q) {
    if (p.inf) return q;
    if (q.inf) return p;
    fe64_t lam;
    if (fe64_eq(p.x, q.x)) {
        if (!fe64_eq(p.y, q.y) || fe64_is_zero(p.y)) {
            aff64_t inf = { fe64_zero(), fe64_zero(), 1u };
            return inf;
        }
        fe64_t xx = fe64_sqr(p.x);
        fe64_t num = fe64_add(fe64_add(xx, xx), xx);
        fe64_t den = fe64_add(p.y, p.y);
        lam = fe64_mul(num, fe64_inv(den));
    } else {
        fe64_t dy = fe64_sub(q.y, p.y);
        fe64_t dx = fe64_sub(q.x, p.x);
        lam = fe64_mul(dy, fe64_inv(dx));
    }
    fe64_t x3 = fe64_sub(fe64_sub(fe64_sqr(lam), p.x), q.x);
    fe64_t y3 = fe64_sub(fe64_mul(lam, fe64_sub(p.x, x3)), p.y);
    aff64_t out = { x3, y3, 0u };
    return out;
}

static inline jac64_t jac64_double(jac64_t p) {
    if (p.inf || fe64_is_zero(p.y)) {
        jac64_t inf = { fe64_zero(), fe64_zero(), fe64_one(), 1u };
        return inf;
    }
    fe64_t xx   = fe64_sqr(p.x);
    fe64_t yy   = fe64_sqr(p.y);
    fe64_t yyyy = fe64_sqr(yy);
    fe64_t t    = fe64_mul(p.x, yy);
    fe64_t s    = fe64_add(t, t);
    s = fe64_add(s, s);
    fe64_t m    = fe64_add(fe64_add(xx, xx), xx);
    fe64_t rx   = fe64_sub(fe64_sub(fe64_sqr(m), s), s);
    fe64_t e8   = fe64_add(yyyy, yyyy);
    e8 = fe64_add(e8, e8);
    e8 = fe64_add(e8, e8);
    fe64_t ry   = fe64_sub(fe64_mul(m, fe64_sub(s, rx)), e8);
    fe64_t yz   = fe64_mul(p.y, p.z);
    fe64_t rz   = fe64_add(yz, yz);
    jac64_t out = { rx, ry, rz, 0u };
    return out;
}

static inline jac64_t jac64_madd(jac64_t p, aff64_t q) {
    if (q.inf) return p;
    if (p.inf) {
        jac64_t out = { q.x, q.y, fe64_one(), 0u };
        return out;
    }
    fe64_t z1z1 = fe64_sqr(p.z);
    fe64_t u2   = fe64_mul(q.x, z1z1);
    fe64_t s2   = fe64_mul(fe64_mul(q.y, p.z), z1z1);
    if (fe64_eq(p.x, u2)) {
        if (fe64_eq(p.y, s2)) return jac64_double(p);
        jac64_t inf = { fe64_zero(), fe64_zero(), fe64_one(), 1u };
        return inf;
    }
    fe64_t h   = fe64_sub(u2, p.x);
    fe64_t hh  = fe64_sqr(h);
    fe64_t i   = fe64_add(hh, hh);
    i = fe64_add(i, i);
    fe64_t j   = fe64_mul(h, i);
    fe64_t r   = fe64_sub(s2, p.y);
    r = fe64_add(r, r);
    fe64_t v   = fe64_mul(p.x, i);
    fe64_t rx  = fe64_sub(fe64_sub(fe64_sqr(r), j), fe64_add(v, v));
    fe64_t ry  = fe64_sub(fe64_mul(r, fe64_sub(v, rx)),
                          fe64_mul(fe64_add(p.y, p.y), j));
    fe64_t zph = fe64_add(p.z, h);
    fe64_t rz  = fe64_sub(fe64_sub(fe64_sqr(zph), z1z1), hh);
    jac64_t out = { rx, ry, rz, 0u };
    return out;
}

static void batch_jac64_to_aff64(aff64_t *out, const jac64_t *in, size_t n) {
    if (n == 0u) return;
    fe64_t *zs = (fe64_t *)malloc(n * sizeof(fe64_t));
    fe64_t *invs = (fe64_t *)malloc(n * sizeof(fe64_t));
    if (!zs || !invs) {
        free(zs); free(invs);
        for (size_t i = 0u; i < n; ++i) {
            if (in[i].inf || fe64_is_zero(in[i].z)) {
                out[i].x = fe64_zero(); out[i].y = fe64_zero(); out[i].inf = 1u;
            } else {
                fe64_t iz = fe64_inv(in[i].z);
                fe64_t iz2 = fe64_sqr(iz);
                fe64_t iz3 = fe64_mul(iz2, iz);
                out[i].x = fe64_mul(in[i].x, iz2);
                out[i].y = fe64_mul(in[i].y, iz3);
                out[i].inf = 0u;
            }
        }
        return;
    }
    bool has_z = false;
    for (size_t i = 0u; i < n; ++i) {
        if (in[i].inf) {
            zs[i] = fe64_zero();
            has_z = true;
        } else {
            zs[i] = in[i].z;
            if (fe64_is_zero(zs[i])) has_z = true;
        }
    }
    fe64_batch_inv_scratch(invs, zs, invs, n, has_z);
    for (size_t i = 0u; i < n; ++i) {
        if (in[i].inf || fe64_is_zero(invs[i])) {
            out[i].x = fe64_zero(); out[i].y = fe64_zero(); out[i].inf = 1u;
        } else {
            fe64_t iz2 = fe64_sqr(invs[i]);
            fe64_t iz3 = fe64_mul(iz2, invs[i]);
            out[i].x = fe64_mul(in[i].x, iz2);
            out[i].y = fe64_mul(in[i].y, iz3);
            out[i].inf = 0u;
        }
    }
    free(zs); free(invs);
}

static inline uint32_t bsgs_ctz64(uint64_t x) {
#if defined(__GNUC__) || defined(__clang__)
    return (uint32_t)__builtin_ctzll(x);
#else
    uint32_t c = 0u;
    while ((x & 1ULL) == 0ULL) { x >>= 1; ++c; }
    return c;
#endif
}

static inline jac64_t jac64_add_u64_pow(jac64_t acc, const aff64_t pow64[64], uint64_t mult) {
    while (mult != 0ULL) {
        uint32_t tz = bsgs_ctz64(mult);
        acc = jac64_madd(acc, pow64[tz]);
        mult &= (mult - 1ULL);
    }
    return acc;
}

static void build_pow64_table(aff64_t out[64], aff64_t base) {
    jac64_t jp[64];
    jp[0].x   = base.x;
    jp[0].y   = base.y;
    jp[0].z   = fe64_one();
    jp[0].inf = base.inf;
    for (uint32_t bit = 1u; bit < 64u; ++bit) {
        jp[bit] = jac64_double(jp[bit - 1u]);
    }
    batch_jac64_to_aff64(out, jp, 64u);
}

static aff64_t aff64_scalar_mul_u64(aff64_t base, uint64_t k) {
    if (k == 0ULL || base.inf) {
        aff64_t inf = { fe64_zero(), fe64_zero(), 1u };
        return inf;
    }
    if (k == 1ULL) return base;
    uint32_t top = 63u;
    while (top > 0u && ((k >> top) & 1ULL) == 0ULL) --top;
    jac64_t acc = { base.x, base.y, fe64_one(), 0u };
    for (int32_t bit = (int32_t)top - 1; bit >= 0; --bit) {
        acc = jac64_double(acc);
        if ((k >> (uint32_t)bit) & 1ULL) {
            acc = jac64_madd(acc, base);
        }
    }
    if (acc.inf || fe64_is_zero(acc.z)) {
        aff64_t inf = { fe64_zero(), fe64_zero(), 1u };
        return inf;
    }
    fe64_t iz  = fe64_inv(acc.z);
    fe64_t iz2 = fe64_sqr(iz);
    fe64_t iz3 = fe64_mul(iz2, iz);
    aff64_t out = { fe64_mul(acc.x, iz2), fe64_mul(acc.y, iz3), 0u };
    return out;
}

/* ============================================================================
 * Round 5 Theorem U3.1: Cubic-Rescaled Completed-Square Weierstrass x-Only
 * Differential Addition (3M + 1S = 3.8000 M-equiv/step)
 * ============================================================================ */

/* (p + 2) / 9 for secp256k1 p = 2^256 - 2^32 - 977 (exact since p == 7 mod 9) */
static const uint32_t SECP_EXP_CBRT[8] = {
    0x555554e9u, 0x1c71c71cu, 0xc71c71c7u, 0x71c71c71u,
    0x1c71c71cu, 0xc71c71c7u, 0x71c71c71u, 0x1c71c71cu
};

/* (p + 1) / 4 for secp256k1 (exact since p == 3 mod 4) */
static const uint32_t SECP_EXP_SQRT[8] = {
    0xbfffff0cu, 0xffffffffu, 0xffffffffu, 0xffffffffu,
    0xffffffffu, 0xffffffffu, 0xffffffffu, 0x3fffffffu
};

bool bsgs_cubic_stride_init(bsgs_cubic_stride_t *out, uint64_t stride_S, bool require_sigma) {
    if (!out || stride_S == 0ULL) return false;
    memset(out, 0, sizeof(*out));

    kng_affine_t G, J;
    kng_secp_gen_g(&G);
    aff64_t J64 = aff64_scalar_mul_u64(aff64_from_kng(&G), stride_S);
    if (J64.inf || fe64_is_zero(J64.y)) return false;

    J.inf = 0u;
    fe64_to_fe256(&J.x, J64.x);
    fe64_to_fe256(&J.y, J64.y);

    fe64_t jx = J64.x;
    fe64_t jy = J64.y;

    /* w = 4 * b^2 mod p */
    fe64_t b2 = fe64_sqr(jy);
    fe64_t two_b2 = fe64_add(b2, b2);
    fe64_t four_b2 = fe64_add(two_b2, two_b2);

    /* gamma = (4 * b^2)^((p + 2) / 9) mod p; valid cubic residue iff gamma^3 == 4 * b^2 */
    fe64_t gamma = fe64_pow_u32x8(four_b2, SECP_EXP_CBRT);
    fe64_t g3 = fe64_mul(fe64_sqr(gamma), gamma);
    if (!fe64_eq(g3, four_b2)) return false;

    fe64_t sigma = fe64_pow_u32x8(gamma, SECP_EXP_SQRT);
    fe64_t s2 = fe64_sqr(sigma);
    bool has_sigma = fe64_eq(s2, gamma);
    if (require_sigma && !has_sigma) return false;

    fe64_t inv_gamma, inv_sigma3 = fe64_zero();
    if (has_sigma) {
        fe64_t inv_sigma = fe64_inv(sigma);
        inv_gamma  = fe64_sqr(inv_sigma);
        inv_sigma3 = fe64_mul(inv_gamma, inv_sigma);
    } else {
        inv_gamma = fe64_inv(gamma);
    }

    /* a_tilde = a * gamma^{-1}
     * D_tilde = 3 * a_tilde^2 = 3 * a^2 * gamma^{-2}
     * C_tilde = 2 * a_tilde - D_tilde^2 = (2*a - 9*a^4/(4*b^2)) * gamma^{-1} */
    fe64_t a_tilde = fe64_mul(jx, inv_gamma);
    fe64_t at2     = fe64_sqr(a_tilde);
    fe64_t D_tilde = fe64_add(fe64_add(at2, at2), at2);
    fe64_t D2      = fe64_sqr(D_tilde);
    fe64_t two_a   = fe64_add(a_tilde, a_tilde);
    fe64_t C_tilde = fe64_sub(two_a, D2);

    out->stride_S  = stride_S;
    out->J         = J;
    out->has_sigma = has_sigma;
    fe64_to_fe256(&out->gamma, gamma);
    if (has_sigma) fe64_to_fe256(&out->sigma, sigma);
    fe64_to_fe256(&out->inv_gamma, inv_gamma);
    fe64_to_fe256(&out->inv_sigma3, inv_sigma3);
    fe64_to_fe256(&out->a_tilde, a_tilde);
    fe64_to_fe256(&out->C_tilde, C_tilde);
    fe64_to_fe256(&out->D_tilde, D_tilde);
    return true;
}

bool bsgs_cubic_stride_find(bsgs_cubic_stride_t *out, uint64_t max_S, bool require_sigma) {
    if (!out || max_S == 0ULL) return false;
    uint64_t limit = (max_S > 4096ULL) ? (max_S - 4096ULL) : 1ULL;
    for (uint64_t s = max_S; s >= limit; --s) {
        if (bsgs_cubic_stride_init(out, s, require_sigma)) {
            return true;
        }
        if (s == 1ULL) break;
    }
    return false;
}

static inline void bsgs_cubic_xonly_batch_step_fe64(
    fe64_t *z_prev,
    fe64_t *z_cur,
    size_t count,
    fe64_t a_tilde,
    fe64_t C_tilde,
    fe64_t D_tilde,
    fe64_t *dx_buf,
    fe64_t *inv_buf,
    fe64_t *pref_buf,
    size_t *zero_indices,
    size_t *out_zero_count
) {
    size_t nz_zeros = 0u;
    for (size_t i = 0u; i < count; ++i) {
        fe64_t dx = fe64_sub(z_cur[i], a_tilde);
        dx_buf[i] = dx;
        if (fe64_is_zero(dx)) {
            if (zero_indices) zero_indices[nz_zeros] = i;
            nz_zeros++;
        }
    }
    if (out_zero_count) *out_zero_count = nz_zeros;

    fe64_batch_inv_scratch(inv_buf, dx_buf, pref_buf, count, nz_zeros != 0u);

    if (nz_zeros == 0u) {
        size_t i = 0u;
        for (; i + 4u <= count; i += 4u) {
            fe64_t v0 = fe64_add_nr(inv_buf[i],      D_tilde);
            fe64_t v1 = fe64_add_nr(inv_buf[i + 1u], D_tilde);
            fe64_t v2 = fe64_add_nr(inv_buf[i + 2u], D_tilde);
            fe64_t v3 = fe64_add_nr(inv_buf[i + 3u], D_tilde);
            fe64_t s0 = fe64_sqr_nr(v0);
            fe64_t s1 = fe64_sqr_nr(v1);
            fe64_t s2 = fe64_sqr_nr(v2);
            fe64_t s3 = fe64_sqr_nr(v3);
            z_prev[i]      = fe64_norm(fe64_add_nr(fe64_sub(C_tilde, z_prev[i]),      s0));
            z_prev[i + 1u] = fe64_norm(fe64_add_nr(fe64_sub(C_tilde, z_prev[i + 1u]), s1));
            z_prev[i + 2u] = fe64_norm(fe64_add_nr(fe64_sub(C_tilde, z_prev[i + 2u]), s2));
            z_prev[i + 3u] = fe64_norm(fe64_add_nr(fe64_sub(C_tilde, z_prev[i + 3u]), s3));
        }
        for (; i < count; ++i) {
            fe64_t v = fe64_add_nr(inv_buf[i], D_tilde);
            fe64_t s = fe64_sqr_nr(v);
            z_prev[i] = fe64_norm(fe64_add_nr(fe64_sub(C_tilde, z_prev[i]), s));
        }
    } else {
        for (size_t i = 0u; i < count; ++i) {
            if (fe64_is_zero(dx_buf[i])) {
                z_prev[i] = z_cur[i];
                continue;
            }
            fe64_t v = fe64_add(inv_buf[i], D_tilde);
            fe64_t s = fe64_sqr(v);
            z_prev[i] = fe64_add(fe64_sub(C_tilde, z_prev[i]), s);
        }
    }
}

void bsgs_cubic_xonly_batch_step(
    kng_fe256_t *z_prev,
    kng_fe256_t *z_cur,
    size_t count,
    const bsgs_cubic_stride_t *stride,
    kng_fe256_t *dx_buf,
    kng_fe256_t *inv_buf,
    kng_fe256_t *pref_buf,
    size_t *zero_indices,
    size_t *out_zero_count
) {
    (void)dx_buf;
    (void)inv_buf;
    (void)pref_buf;
    if (count == 0u) {
        if (out_zero_count) *out_zero_count = 0u;
        return;
    }

    fe64_t a_tilde = fe64_from_fe256(&stride->a_tilde);
    fe64_t C_tilde = fe64_from_fe256(&stride->C_tilde);
    fe64_t D_tilde = fe64_from_fe256(&stride->D_tilde);

    fe64_t s_zp[256], s_zc[256], s_dx[256], s_inv[256], s_pref[256];
    fe64_t *zp = s_zp, *zc = s_zc, *dx = s_dx, *inv = s_inv, *pref = s_pref;
    bool heap = (count > 256u);
    if (heap) {
        zp   = (fe64_t *)malloc(count * sizeof(fe64_t));
        zc   = (fe64_t *)malloc(count * sizeof(fe64_t));
        dx   = (fe64_t *)malloc(count * sizeof(fe64_t));
        inv  = (fe64_t *)malloc(count * sizeof(fe64_t));
        pref = (fe64_t *)malloc(count * sizeof(fe64_t));
    }
    for (size_t i = 0u; i < count; ++i) {
        zp[i] = fe64_from_fe256(&z_prev[i]);
        zc[i] = fe64_from_fe256(&z_cur[i]);
    }
    bsgs_cubic_xonly_batch_step_fe64(
        zp, zc, count, a_tilde, C_tilde, D_tilde,
        dx, inv, pref, zero_indices, out_zero_count
    );
    for (size_t i = 0u; i < count; ++i) {
        fe64_to_fe256(&z_prev[i], zc[i]);
        fe64_to_fe256(&z_cur[i], zp[i]);
    }
    if (heap) {
        free(zp); free(zc); free(dx); free(inv); free(pref);
    }
}

/* ============================================================================
 * Ternary Signed-Digit Twin-Leaf Baby-Step Tree (17/6 M + 1S = 3.6333 M-eq/pt)
 * ============================================================================ */

enum {
    BSGS_EMIT_CALLBACK = 0,
    BSGS_EMIT_BABY     = 1,
    BSGS_EMIT_RESCAN   = 2
};

static inline bool bsgs_emit_point(
    int mode,
    fe64_t x,
    int64_t idx,
    bsgs_point_cb_t cb,
    void *user
);

static inline bool bsgs_ternary_expand_core(
    const tree_node64_t *roots,
    size_t m_roots,
    uint32_t d_tree,
    const aff64_t *steps_3r,
    const int64_t *pow3,
    tree_node64_t *cur_buf,
    tree_node64_t *nxt_buf,
    fe64_t *dx_buf,
    fe64_t *inv_buf,
    fe64_t *pref_buf,
    int emit_mode,
    bsgs_point_cb_t cb,
    void *user,
    uint64_t *out_points_emitted
) {
    uint64_t emitted = 0ULL;
    for (size_t i = 0u; i < m_roots; ++i) {
        cur_buf[i] = roots[i];
        if (!cur_buf[i].pt.inf) {
            emitted++;
            if (bsgs_emit_point(emit_mode, cur_buf[i].pt.x, cur_buf[i].idx, cb, user)) {
                if (out_points_emitted) *out_points_emitted += emitted;
                return true;
            }
        }
    }

    size_t cur_n = m_roots;
    for (int r = (int)d_tree - 1; r >= 0; --r) {
        const aff64_t J = steps_3r[r];
        const fe64_t neg_Jy = fe64_neg(J.y);
        const int64_t step_val = pow3[r];
        const bool is_leaf = (r == 0);

        size_t nz_zeros = 0u;
        if (J.inf) {
            for (size_t i = 0u; i < cur_n; ++i) {
                dx_buf[i] = fe64_zero();
            }
            nz_zeros = cur_n;
        } else {
            for (size_t i = 0u; i < cur_n; ++i) {
                if (cur_buf[i].pt.inf || fe64_eq(cur_buf[i].pt.x, J.x)) {
                    dx_buf[i] = fe64_zero();
                    nz_zeros++;
                } else {
                    dx_buf[i] = fe64_sub(J.x, cur_buf[i].pt.x);
                }
            }
        }

        fe64_batch_inv_scratch(inv_buf, dx_buf, pref_buf, cur_n, nz_zeros != 0u);

        if (is_leaf && nz_zeros == 0u) {
            for (size_t i = 0u; i < cur_n; ++i) {
                const aff64_t P = cur_buf[i].pt;
                const int64_t idx_p = cur_buf[i].idx + step_val;
                const int64_t idx_m = cur_buf[i].idx - step_val;
                const fe64_t inv = inv_buf[i];
                const fe64_t lam_p = fe64_mul_nr(fe64_sub(J.y, P.y), inv);
                const fe64_t xp = fe64_sub(fe64_sub(fe64_sqr(lam_p), P.x), J.x);
                const fe64_t lam_m = fe64_mul_nr(fe64_sub(neg_Jy, P.y), inv);
                const fe64_t xm = fe64_sub(fe64_sub(fe64_sqr(lam_m), P.x), J.x);
                emitted += 2ULL;
                if (bsgs_emit_point(emit_mode, xp, idx_p, cb, user)) {
                    if (out_points_emitted) *out_points_emitted += emitted - 1ULL;
                    return true;
                }
                if (bsgs_emit_point(emit_mode, xm, idx_m, cb, user)) {
                    if (out_points_emitted) *out_points_emitted += emitted;
                    return true;
                }
            }
            break;
        }

        size_t nxt_n = 0u;
        for (size_t i = 0u; i < cur_n; ++i) {
            const aff64_t P = cur_buf[i].pt;
            const int64_t idx_p = cur_buf[i].idx + step_val;
            const int64_t idx_m = cur_buf[i].idx - step_val;
            aff64_t child_p, child_m;

            if (nz_zeros != 0u && fe64_is_zero(dx_buf[i])) {
                aff64_t neg_J = J;
                neg_J.y = neg_Jy;
                child_p = aff64_add(P, J);
                child_m = aff64_add(P, neg_J);
            } else {
                const fe64_t inv = inv_buf[i];
                const fe64_t dy_p = fe64_sub(J.y, P.y);
                const fe64_t lam_p = fe64_mul(dy_p, inv);
                const fe64_t xp = fe64_sub(fe64_sub(fe64_sqr(lam_p), P.x), J.x);
                child_p.x = xp;
                child_p.inf = 0u;

                const fe64_t dy_m = fe64_sub(neg_Jy, P.y);
                const fe64_t lam_m = fe64_mul(dy_m, inv);
                const fe64_t xm = fe64_sub(fe64_sub(fe64_sqr(lam_m), P.x), J.x);
                child_m.x = xm;
                child_m.inf = 0u;

                if (!is_leaf) {
                    child_p.y = fe64_sub(fe64_mul(lam_p, fe64_sub(P.x, xp)), P.y);
                    child_m.y = fe64_sub(fe64_mul(lam_m, fe64_sub(P.x, xm)), P.y);
                } else {
                    child_p.y = fe64_zero();
                    child_m.y = fe64_zero();
                }
            }

            if (!child_p.inf) {
                emitted++;
                if (bsgs_emit_point(emit_mode, child_p.x, idx_p, cb, user)) {
                    if (out_points_emitted) *out_points_emitted += emitted;
                    return true;
                }
            }
            if (!child_m.inf) {
                emitted++;
                if (bsgs_emit_point(emit_mode, child_m.x, idx_m, cb, user)) {
                    if (out_points_emitted) *out_points_emitted += emitted;
                    return true;
                }
            }

            if (!is_leaf) {
                nxt_buf[nxt_n++] = cur_buf[i];
                nxt_buf[nxt_n].pt  = child_p;
                nxt_buf[nxt_n].idx = idx_p;
                nxt_n++;
                nxt_buf[nxt_n].pt  = child_m;
                nxt_buf[nxt_n].idx = idx_m;
                nxt_n++;
            }
        }
        if (!is_leaf) {
            tree_node64_t *tmp = cur_buf;
            cur_buf = nxt_buf;
            nxt_buf = tmp;
            cur_n = nxt_n;
        }
    }
    if (out_points_emitted) *out_points_emitted += emitted;
    return false;
}

bool bsgs_ternary_expand_batch(
    const bsgs_tree_node_t *roots,
    size_t m_roots,
    uint32_t d_tree,
    const kng_affine_t *steps_3r,
    const int64_t *pow3,
    bsgs_tree_node_t *cur_buf,
    bsgs_tree_node_t *nxt_buf,
    kng_fe256_t *dx_buf,
    kng_fe256_t *inv_buf,
    kng_fe256_t *pref_buf,
    bsgs_point_cb_t cb,
    void *user,
    uint64_t *out_points_emitted
) {
    (void)cur_buf; (void)nxt_buf; (void)dx_buf; (void)inv_buf; (void)pref_buf;
    if (m_roots == 0u) return false;
    size_t max_nodes = m_roots * (size_t)pow3[d_tree];
    tree_node64_t *r64  = (tree_node64_t *)malloc(m_roots * sizeof(tree_node64_t));
    tree_node64_t *c64  = (tree_node64_t *)malloc(max_nodes * sizeof(tree_node64_t));
    tree_node64_t *n64  = (tree_node64_t *)malloc(max_nodes * sizeof(tree_node64_t));
    fe64_t *dx64        = (fe64_t *)malloc(max_nodes * sizeof(fe64_t));
    fe64_t *inv64       = (fe64_t *)malloc(max_nodes * sizeof(fe64_t));
    fe64_t *pref64      = (fe64_t *)malloc(max_nodes * sizeof(fe64_t));
    aff64_t steps64[16];
    if (!r64 || !c64 || !n64 || !dx64 || !inv64 || !pref64 || d_tree > 16u) {
        free(r64); free(c64); free(n64); free(dx64); free(inv64); free(pref64);
        return false;
    }
    for (size_t i = 0u; i < m_roots; ++i) {
        r64[i].pt  = aff64_from_kng(&roots[i].pt);
        r64[i].idx = roots[i].idx;
    }
    for (uint32_t r = 0u; r < d_tree; ++r) {
        steps64[r] = aff64_from_kng(&steps_3r[r]);
    }
    bool hit = bsgs_ternary_expand_core(
        r64, m_roots, d_tree, steps64, pow3,
        c64, n64, dx64, inv64, pref64,
        BSGS_EMIT_CALLBACK, cb, user, out_points_emitted
    );
    free(r64); free(c64); free(n64); free(dx64); free(inv64); free(pref64);
    return hit;
}

/* ============================================================================
 * Compact Segmented Fingerprint Filter (16/24/32/40-bit slots, ~2.5-6.25 B/pt)
 * ============================================================================ */

static inline uint64_t bsgs_mix64(uint64_t x) {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return x;
}

#if defined(__GNUC__) || defined(__clang__)
#  define BSGS_PREFETCH_R(ptr) __builtin_prefetch((ptr), 0, 0)
#  define BSGS_PREFETCH_W(ptr) __builtin_prefetch((ptr), 1, 0)
#else
#  define BSGS_PREFETCH_R(ptr) ((void)(ptr))
#  define BSGS_PREFETCH_W(ptr) ((void)(ptr))
#endif

static inline void filter_hash_fe64(
    const bsgs_seg_filter_t *f,
    fe64_t z,
    size_t *out_shard,
    size_t *out_slot,
    uint64_t *out_fp
) {
    uint64_t lo0 = 0ULL, hi0 = 0ULL, lo1 = 0ULL, hi1 = 0ULL;
    bsgs_mul64x64(z.v[0] ^ 0x9e3779b97f4a7c15ULL, 0xbf58476d1ce4e5b9ULL, &hi0, &lo0);
    uint64_t mix0 = lo0 ^ hi0;
    bsgs_mul64x64(mix0 ^ z.v[1] ^ 0x517cc1b727220a95ULL, 0x94d049bb133111ebULL, &hi1, &lo1);
    uint64_t h_slot = lo1;
    uint64_t h_fp   = hi1 ^ (mix0 >> 27);
    size_t shard    = (size_t)((h_fp >> 32) & (uint64_t)f->shard_mask);
    size_t local    = (size_t)bsgs_mulhi64(h_slot, (uint64_t)f->shard_slots);
    *out_shard = shard;
    *out_slot  = shard * f->shard_slots + local;
    uint64_t fp = h_fp & f->fp_mask;
    if (fp == 0ULL) fp = 1ULL; /* 0 is reserved for empty slots */
    *out_fp = fp;
}

static inline uint64_t filter_read_slot(const bsgs_seg_filter_t *f, size_t idx) {
    const uint8_t *p = f->data + idx * (size_t)f->slot_bytes;
#if defined(__BYTE_ORDER__) && (__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__)
    switch (f->slot_bytes) {
        case 2u: {
            uint16_t v = 0;
            memcpy(&v, p, 2);
            return (uint64_t)v;
        }
        case 3u:
            return (uint64_t)p[0] | ((uint64_t)p[1] << 8) | ((uint64_t)p[2] << 16);
        case 4u: {
            uint32_t v = 0;
            memcpy(&v, p, 4);
            return (uint64_t)v;
        }
        default: {
            uint32_t lo = 0;
            memcpy(&lo, p, 4);
            return (uint64_t)lo | ((uint64_t)p[4] << 32);
        }
    }
#else
    switch (f->slot_bytes) {
        case 2u:
            return (uint64_t)p[0] | ((uint64_t)p[1] << 8);
        case 3u:
            return (uint64_t)p[0] | ((uint64_t)p[1] << 8) | ((uint64_t)p[2] << 16);
        case 4u:
            return (uint64_t)p[0] | ((uint64_t)p[1] << 8) | ((uint64_t)p[2] << 16)
                 | ((uint64_t)p[3] << 24);
        default:
            return (uint64_t)p[0] | ((uint64_t)p[1] << 8) | ((uint64_t)p[2] << 16)
                 | ((uint64_t)p[3] << 24) | ((uint64_t)p[4] << 32);
    }
#endif
}

static inline void filter_write_slot(bsgs_seg_filter_t *f, size_t idx, uint64_t val) {
    uint8_t *p = f->data + idx * (size_t)f->slot_bytes;
#if defined(__BYTE_ORDER__) && (__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__)
    switch (f->slot_bytes) {
        case 2u: {
            uint16_t v = (uint16_t)val;
            memcpy(p, &v, 2);
            break;
        }
        case 3u:
            p[0] = (uint8_t)(val & 0xFFu);
            p[1] = (uint8_t)((val >> 8) & 0xFFu);
            p[2] = (uint8_t)((val >> 16) & 0xFFu);
            break;
        case 4u: {
            uint32_t v = (uint32_t)val;
            memcpy(p, &v, 4);
            break;
        }
        default: {
            uint32_t lo = (uint32_t)val;
            memcpy(p, &lo, 4);
            p[4] = (uint8_t)((val >> 32) & 0xFFu);
            break;
        }
    }
#else
    p[0] = (uint8_t)(val & 0xFFu);
    p[1] = (uint8_t)((val >> 8) & 0xFFu);
    if (f->slot_bytes >= 3u) p[2] = (uint8_t)((val >> 16) & 0xFFu);
    if (f->slot_bytes >= 4u) p[3] = (uint8_t)((val >> 24) & 0xFFu);
    if (f->slot_bytes >= 5u) p[4] = (uint8_t)((val >> 32) & 0xFFu);
#endif
}

static void choose_filter_geometry(
    uint32_t bits_hint,
    uint32_t *out_slot_bytes,
    uint32_t *out_fp_bits,
    uint32_t *out_seg_bits
) {
    if (bits_hint <= 24u) {
        *out_slot_bytes = 2u;
        *out_fp_bits    = 10u;
        *out_seg_bits   = 6u;  /* up to 64 segments; 2.50 B/baby */
    } else if (bits_hint <= 38u) {
        *out_slot_bytes = 3u;
        *out_fp_bits    = 16u;
        *out_seg_bits   = 8u;  /* up to 256 segments; 3.75 B/baby */
    } else if (bits_hint <= 52u) {
        *out_slot_bytes = 4u;
        *out_fp_bits    = 22u;
        *out_seg_bits   = 10u; /* up to 1024 segments; 5.00 B/baby */
    } else {
        *out_slot_bytes = 5u;
        *out_fp_bits    = 28u;
        *out_seg_bits   = 12u; /* up to 4096 segments; 6.25 B/baby */
    }
}

bool bsgs_seg_filter_init(
    bsgs_seg_filter_t *f,
    uint64_t expected_items,
    uint32_t bits_hint,
    uint32_t n_segments
) {
    if (!f || expected_items == 0ULL || n_segments == 0u) return false;
    memset(f, 0, sizeof(*f));

    uint32_t slot_bytes = 0u, fp_bits = 0u, seg_bits = 0u;
    choose_filter_geometry(bits_hint, &slot_bytes, &fp_bits, &seg_bits);
    if (n_segments > (1u << seg_bits)) return false;

    /* 1.25x load factor (80% occupancy): radix-sharded for contention-free parallel build */
    uint32_t n_shards = 1u;
    if (expected_items >= 131072ULL) {
        n_shards = 64u;
    } else if (expected_items >= 8192ULL) {
        n_shards = 16u;
    }

    uint64_t slots64;
    if (bits_hint >= 53u && expected_items >= 131072ULL) {
        /* 1.12x load factor (89.3% occupancy, 5.60 B/baby): safe at >500k items/shard */
        slots64 = expected_items + (expected_items * 3ULL + 24ULL) / 25ULL + 64ULL;
    } else if (bits_hint <= 52u && expected_items >= 131072ULL) {
        /* 1.33x load factor (75% occupancy, ~6.5 miss probes in 1 cache line) */
        slots64 = expected_items + (expected_items + 2ULL) / 3ULL + 16ULL;
    } else {
        /* 1.25x load factor (80% occupancy): radix-sharded for contention-free parallel build */
        slots64 = expected_items + (expected_items + 3ULL) / 4ULL + 16ULL;
    }
    if (slots64 < 64ULL) slots64 = 64ULL;
    uint64_t shard_slots64 = (slots64 + (uint64_t)n_shards - 1ULL) / (uint64_t)n_shards;
    if (shard_slots64 < 16ULL) shard_slots64 = 16ULL;
    slots64 = shard_slots64 * (uint64_t)n_shards;
    if (slots64 > (uint64_t)(SIZE_MAX / (size_t)slot_bytes)) return false;

    size_t n_slots = (size_t)slots64;
    size_t total_bytes = n_slots * (size_t)slot_bytes;
    uint8_t *data = (uint8_t *)calloc(total_bytes, 1u);
    if (!data) return false;

    f->data        = data;
    f->n_slots     = n_slots;
    f->shard_slots = (size_t)shard_slots64;
    f->n_shards    = n_shards;
    f->shard_mask  = n_shards - 1u;
    f->slot_bytes  = slot_bytes;
    f->fp_bits     = fp_bits;
    f->seg_bits    = seg_bits;
    f->n_segments  = n_segments;
    f->fp_mask     = (1ULL << fp_bits) - 1ULL;
    f->seg_mask    = (1ULL << seg_bits) - 1ULL;
    f->inserted    = 0ULL;
    return true;
}

void bsgs_seg_filter_free(bsgs_seg_filter_t *f) {
    if (!f) return;
    free(f->data);
    memset(f, 0, sizeof(*f));
}

static inline bool filter_insert_sharded(
    bsgs_seg_filter_t *f,
    size_t shard_start,
    size_t slot,
    uint64_t entry
) {
    const size_t shard_end = shard_start + f->shard_slots;
    size_t pos = slot;
#if defined(__BYTE_ORDER__) && (__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__)
    if (f->slot_bytes == 4u) {
        uint32_t *data32 = (uint32_t *)f->data;
        const uint32_t e32 = (uint32_t)entry;
        for (size_t steps = 0u; steps < f->shard_slots; ++steps) {
            uint32_t cur = data32[pos];
            if (cur == 0u) {
                data32[pos] = e32;
                return true;
            }
            if (cur == e32) {
                return false;
            }
            pos++;
            if (pos == shard_end) pos = shard_start;
        }
        return false;
    }
#endif
    for (size_t steps = 0u; steps < f->shard_slots; ++steps) {
        uint64_t cur = filter_read_slot(f, pos);
        if (cur == 0ULL) {
            filter_write_slot(f, pos, entry);
            return true;
        }
        if (cur == entry) {
            return false;
        }
        pos++;
        if (pos == shard_end) pos = shard_start;
    }
    return false;
}

void bsgs_seg_filter_insert(bsgs_seg_filter_t *f, const kng_fe256_t *z, uint32_t seg_id) {
    size_t shard = 0u, slot = 0u;
    uint64_t fp = 0ULL;
    filter_hash_fe64(f, fe64_from_fe256(z), &shard, &slot, &fp);
    uint64_t entry = (fp << f->seg_bits) | ((uint64_t)seg_id & f->seg_mask);
    if (filter_insert_sharded(f, shard * f->shard_slots, slot, entry)) {
        f->inserted++;
    }
}

static inline size_t filter_query_prehashed(
    const bsgs_seg_filter_t *f,
    size_t shard,
    size_t slot,
    uint64_t fp,
    uint32_t *out_seg_ids,
    size_t max_out
) {
#if defined(__BYTE_ORDER__) && (__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__)
    if (f->slot_bytes == 4u) {
        const uint32_t *data32 = (const uint32_t *)f->data;
        uint32_t cur = data32[slot];
        if (cur == 0u) return 0u;
        const size_t shard_start = shard * f->shard_slots;
        const size_t shard_end   = shard_start + f->shard_slots;
        const uint32_t fp32      = (uint32_t)fp;
        const uint32_t seg_bits  = f->seg_bits;
        const uint32_t seg_mask  = (uint32_t)f->seg_mask;
        size_t hits = 0u;
        size_t pos = slot;
        for (size_t steps = 0u; steps < f->shard_slots; ++steps) {
            if (steps > 0u) {
                cur = data32[pos];
                if (cur == 0u) break;
            }
            if ((cur >> seg_bits) == fp32) {
                uint32_t sid = cur & seg_mask;
                bool dup = false;
                for (size_t j = 0u; j < hits; ++j) {
                    if (out_seg_ids[j] == sid) {
                        dup = true;
                        break;
                    }
                }
                if (!dup && hits < max_out) {
                    out_seg_ids[hits++] = sid;
                }
            }
            pos++;
            if (pos == shard_end) pos = shard_start;
        }
        return hits;
    }
#endif
    const size_t shard_start = shard * f->shard_slots;
    const size_t shard_end   = shard_start + f->shard_slots;
    size_t hits = 0u;
    size_t pos = slot;
    for (size_t steps = 0u; steps < f->shard_slots; ++steps) {
        uint64_t cur = filter_read_slot(f, pos);
        if (cur == 0ULL) break;
        if ((cur >> f->seg_bits) == fp) {
            uint32_t sid = (uint32_t)(cur & f->seg_mask);
            bool dup = false;
            for (size_t j = 0u; j < hits; ++j) {
                if (out_seg_ids[j] == sid) {
                    dup = true;
                    break;
                }
            }
            if (!dup && hits < max_out) {
                out_seg_ids[hits++] = sid;
            }
        }
        pos++;
        if (pos == shard_end) pos = shard_start;
    }
    return hits;
}

size_t bsgs_seg_filter_query(
    const bsgs_seg_filter_t *f,
    const kng_fe256_t *z,
    uint32_t *out_seg_ids,
    size_t max_out
) {
    size_t shard = 0u, slot = 0u;
    uint64_t fp = 0ULL;
    filter_hash_fe64(f, fe64_from_fe256(z), &shard, &slot, &fp);
    return filter_query_prehashed(f, shard, slot, fp, out_seg_ids, max_out);
}

/* ============================================================================
 * Multi-Threaded Production Sub-70-Bit BSGS Solver Context & Workers
 * ============================================================================ */

#define BSGS_MAX_TREE_DEPTH   6u
#define BSGS_BABY_CHUNK       16u
#define BSGS_GIANT_LANES      512u
#define BSGS_GIANT_CHUNK_DIV  4u
#define BSGS_MAX_SHARDS       64u
#define BSGS_SHARD_FLUSH_CAP  64u
#define BSGS_GIANT_PREFETCH_D 48u

typedef struct {
    size_t   slot;
    uint64_t entry;
} bsgs_pending_ins_t;

typedef struct {
    kng_affine_t        G;
    kng_affine_t        Q;
    kng_affine_t        P_base;      /* (start + L) * G - Q */
    kng_fe256_t         start_key;
    kng_fe256_t         width_N;     /* 2^(bits - 1) */
    uint32_t            bits;
    uint32_t            d_tree;
    int64_t             pow3[BSGS_MAX_TREE_DEPTH + 1u];
    int64_t             W_block;
    int64_t             half_blk;
    uint64_t            n_blocks;
    uint64_t            L;
    uint32_t            n_segments;
    uint64_t              *seg_blk_start;
    uint64_t              *seg_blk_end;
    aff64_t               *seg_roots_zw64;
    aff64_t                steps_zw64[BSGS_MAX_TREE_DEPTH];
    aff64_t                block_step_zw64;
    aff64_t                block_mult_zw64[BSGS_BABY_CHUNK];
    bsgs_cubic_stride_t    stride;
    bsgs_cubic_stride64_t  stride64;
    bsgs_seg_filter_t      filter;
    uint64_t            n_giant;
    uint32_t            n_threads;
    uint32_t            g_threads;
    double              t_baby1;

    bsgs_atomic_int_t   found;
    bsgs_atomic_u64_t   total_baby_pts;
    bsgs_atomic_u64_t   total_giant_steps;
    bsgs_atomic_u64_t   total_filter_hits;
    bsgs_atomic_u64_t   total_rescan_pts;
    bsgs_atomic_u64_t   next_baby_seg;
    bsgs_atomic_u64_t   giant_slice_next[256];

    bool                solved;
    kng_fe256_t         privkey;
#if !defined(_WIN32)
    pthread_mutex_t     shard_mu[BSGS_MAX_SHARDS];
    pthread_mutex_t     result_mu;
    pthread_mutex_t     barrier_mu;
    pthread_cond_t      barrier_cv;
    uint32_t            barrier_cnt;
    uint32_t            barrier_gen;
    uint32_t            barrier_total;
#endif
    aff64_t             j_pow64[64];
    uint64_t            epoch_begin;
    uint64_t            epoch_end;
    bsgs_atomic_u64_t   next_rescan_seg;
    struct bsgs_cuckoo_s    *cuckoo;
    struct bsgs_cuckoo40_s  *cuckoo40;
    struct bsgs_hit_buf_s   *thread_hits;
    struct bsgs_hit_table_s *hit_table;
} bsgs_ctx_t;

static inline aff64_t rescale_aff64_to_zw64(
    aff64_t in,
    fe64_t inv_gamma,
    fe64_t inv_sigma3
) {
    if (in.inf) {
        aff64_t inf = { fe64_zero(), fe64_zero(), 1u };
        return inf;
    }
    aff64_t out;
    out.x   = fe64_mul(in.x, inv_gamma);
    out.y   = fe64_mul(in.y, inv_sigma3);
    out.inf = 0u;
    return out;
}

static bool bsgs_verify_candidate(const bsgs_ctx_t *ctx, const kng_fe256_t *cand) {
    /* Range check: start_key <= cand < start_key + width_N */
    if (kng_fe_cmp(cand, &ctx->start_key) < 0) return false;
    kng_fe256_t diff;
    if (!u256_sub(&diff, cand, &ctx->start_key)) return false;
    if (kng_fe_cmp(&diff, &ctx->width_N) >= 0) return false;

    kng_affine_t pt;
    kng_scalar_mul_u256(&pt, cand, &ctx->G);
    return !pt.inf && kng_fe_eq(&pt.x, &ctx->Q.x) && kng_fe_eq(&pt.y, &ctx->Q.y);
}

static void bsgs_record_solution(bsgs_ctx_t *ctx, const kng_fe256_t *key) {
#if !defined(_WIN32)
    if (ctx->n_threads > 1u) pthread_mutex_lock(&ctx->result_mu);
#endif
    if (!ctx->solved) {
        ctx->privkey = *key;
        ctx->solved  = true;
        BSGS_ATOMIC_STORE(&ctx->found, 1);
    }
#if !defined(_WIN32)
    if (ctx->n_threads > 1u) pthread_mutex_unlock(&ctx->result_mu);
#endif
}

/* Compute exact center scalar c_j = start_key + L + j * S */
static void bsgs_center_scalar(kng_fe256_t *out, const bsgs_ctx_t *ctx, uint64_t j) {
    uint64_t p_hi = 0ULL, p_lo = 0ULL;
    bsgs_mul64x64(j, ctx->stride.stride_S, &p_hi, &p_lo);
    bsgs_u128_t prod = { p_lo, p_hi };
    bsgs_u128_t l128 = { ctx->L, 0ULL };
    bsgs_u128_t off  = u128_add(prod, l128);
    u256_add_u128(out, &ctx->start_key, off);
}

/* Batch-compute up to cnt consecutive block roots from cur_root using precomputed
 * block_mult_zw64[0..cnt-1] in a single Montgomery batch inversion. */
static void bsgs_build_chunk_roots(
    tree_node64_t *out_roots,
    aff64_t *io_cur_pt,
    int64_t *io_cur_idx,
    size_t cnt,
    const bsgs_ctx_t *ctx,
    fe64_t *dx_buf,
    fe64_t *inv_buf,
    fe64_t *pref_buf
) {
    if (cnt == 0u) return;
    const aff64_t base_pt = *io_cur_pt;
    const int64_t base_idx = *io_cur_idx;

    out_roots[0].pt  = base_pt;
    out_roots[0].idx = base_idx;

    if (cnt == 1u) {
        *io_cur_pt  = aff64_add(base_pt, ctx->block_step_zw64);
        *io_cur_idx = base_idx + ctx->W_block;
        return;
    }

    size_t nz_zeros = 0u;
    for (size_t k = 0u; k < cnt; ++k) {
        const aff64_t step = ctx->block_mult_zw64[k];
        if (base_pt.inf || step.inf || fe64_eq(base_pt.x, step.x)) {
            dx_buf[k] = fe64_zero();
            nz_zeros++;
        } else {
            dx_buf[k] = fe64_sub(step.x, base_pt.x);
        }
    }
    fe64_batch_inv_scratch(inv_buf, dx_buf, pref_buf, cnt, nz_zeros != 0u);

    for (size_t k = 0u; k < cnt; ++k) {
        const aff64_t step = ctx->block_mult_zw64[k];
        aff64_t sum;
        if (nz_zeros != 0u && fe64_is_zero(dx_buf[k])) {
            sum = aff64_add(base_pt, step);
        } else {
            fe64_t dy  = fe64_sub(step.y, base_pt.y);
            fe64_t lam = fe64_mul(dy, inv_buf[k]);
            fe64_t x3  = fe64_sub(fe64_sub(fe64_sqr(lam), base_pt.x), step.x);
            fe64_t y3  = fe64_sub(fe64_mul(lam, fe64_sub(base_pt.x, x3)), base_pt.y);
            sum.x   = x3;
            sum.y   = y3;
            sum.inf = 0u;
        }
        if (k + 1u < cnt) {
            out_roots[k + 1u].pt  = sum;
            out_roots[k + 1u].idx = base_idx + (int64_t)(k + 1u) * ctx->W_block;
        } else {
            *io_cur_pt  = sum;
            *io_cur_idx = base_idx + (int64_t)cnt * ctx->W_block;
        }
    }
}

/* -------------------- Pass 1: Baby-Step Build Worker -------------------- */

typedef struct {
    bsgs_ctx_t         *ctx;
    uint32_t            seg_id;
    bsgs_pending_ins_t *buf;
    size_t              buf_counts[BSGS_MAX_SHARDS];
} baby_cb_state_t;

static void flush_shard_inserts(baby_cb_state_t *st, size_t shard) {
    size_t cnt = st->buf_counts[shard];
    if (cnt == 0u) return;
    bsgs_ctx_t *ctx = st->ctx;
    bsgs_seg_filter_t *f = &ctx->filter;
    const size_t base_idx = shard * BSGS_SHARD_FLUSH_CAP;
    const size_t shard_start = shard * f->shard_slots;
    const size_t sb = (size_t)f->slot_bytes;
    for (size_t i = 0u; i < cnt; ++i) {
        BSGS_PREFETCH_W(f->data + st->buf[base_idx + i].slot * sb);
    }
#if !defined(_WIN32)
    if (ctx->n_threads > 1u) pthread_mutex_lock(&ctx->shard_mu[shard]);
#endif
    for (size_t i = 0u; i < cnt; ++i) {
        filter_insert_sharded(f, shard_start, st->buf[base_idx + i].slot, st->buf[base_idx + i].entry);
    }
#if !defined(_WIN32)
    if (ctx->n_threads > 1u) pthread_mutex_unlock(&ctx->shard_mu[shard]);
#endif
    st->buf_counts[shard] = 0u;
}

static void flush_all_shards(baby_cb_state_t *st) {
    uint32_t n_shards = st->ctx->filter.n_shards;
    for (uint32_t sh = 0u; sh < n_shards; ++sh) {
        if (st->buf_counts[sh] > 0u) {
            flush_shard_inserts(st, (size_t)sh);
        }
    }
}

static inline void baby_emit_fe64(baby_cb_state_t *st, fe64_t z) {
    bsgs_ctx_t *ctx = st->ctx;
    size_t shard = 0u, slot = 0u;
    uint64_t fp = 0ULL;
    filter_hash_fe64(&ctx->filter, z, &shard, &slot, &fp);
    uint64_t entry = (fp << ctx->filter.seg_bits)
                   | ((uint64_t)st->seg_id & ctx->filter.seg_mask);
    if (ctx->n_threads == 1u) {
        filter_insert_sharded(&ctx->filter, shard * ctx->filter.shard_slots, slot, entry);
        return;
    }
    size_t cnt = st->buf_counts[shard];
    size_t idx = shard * BSGS_SHARD_FLUSH_CAP + cnt;
    st->buf[idx].slot  = slot;
    st->buf[idx].entry = entry;
    cnt++;
    st->buf_counts[shard] = cnt;
    if (cnt == BSGS_SHARD_FLUSH_CAP) {
        flush_shard_inserts(st, shard);
    }
}

typedef struct {
    bsgs_ctx_t *ctx;
    uint32_t    tid;
} bsgs_worker_arg_t;

static void baby_build_chunk_roots(
    aff64_t *out_pts,
    aff64_t *io_cur_pt,
    size_t cnt,
    const bsgs_ctx_t *ctx,
    fe64_t *dx_buf,
    fe64_t *inv_buf
) {
    if (cnt == 0u) return;
    const aff64_t base_pt = *io_cur_pt;
    out_pts[0] = base_pt;
    if (cnt == 1u) {
        *io_cur_pt = aff64_add(base_pt, ctx->block_step_zw64);
        return;
    }

    size_t nz_zeros = 0u;
    for (size_t k = 0u; k < cnt; ++k) {
        const aff64_t step = ctx->block_mult_zw64[k];
        if (base_pt.inf || step.inf || fe64_eq(base_pt.x, step.x)) {
            dx_buf[k] = fe64_zero();
            nz_zeros++;
        } else {
            dx_buf[k] = fe64_sub(step.x, base_pt.x);
        }
    }
    fe64_batch_inv_scratch(inv_buf, dx_buf, inv_buf, cnt, nz_zeros != 0u);

    for (size_t k = 0u; k < cnt; ++k) {
        const aff64_t step = ctx->block_mult_zw64[k];
        aff64_t sum;
        if (nz_zeros != 0u && fe64_is_zero(dx_buf[k])) {
            sum = aff64_add(base_pt, step);
        } else {
            fe64_t dy  = fe64_sub(step.y, base_pt.y);
            fe64_t lam = fe64_mul(dy, inv_buf[k]);
            fe64_t x3  = fe64_sub(fe64_sub(fe64_sqr(lam), base_pt.x), step.x);
            fe64_t y3  = fe64_sub(fe64_mul(lam, fe64_sub(base_pt.x, x3)), base_pt.y);
            sum.x   = x3;
            sum.y   = y3;
            sum.inf = 0u;
        }
        if (k + 1u < cnt) {
            out_pts[k + 1u] = sum;
        } else {
            *io_cur_pt = sum;
        }
    }
}

static inline uint64_t baby_expand_and_emit(
    aff64_t *cur_buf,
    aff64_t *nxt_buf,
    size_t m_roots,
    uint32_t d_tree,
    const aff64_t *steps_3r,
    fe64_t *dx_buf,
    fe64_t *inv_buf,
    baby_cb_state_t *cb_st
) {
    uint64_t emitted = 0ULL;
    for (size_t i = 0u; i < m_roots; ++i) {
        if (!cur_buf[i].inf) {
            emitted++;
            baby_emit_fe64(cb_st, cur_buf[i].x);
        }
    }

    size_t cur_n = m_roots;
    for (int r = (int)d_tree - 1; r >= 0; --r) {
        const aff64_t J = steps_3r[r];
        const fe64_t neg_Jy = fe64_neg(J.y);
        const bool is_leaf = (r == 0);

        size_t nz_zeros = 0u;
        if (J.inf) {
            for (size_t i = 0u; i < cur_n; ++i) dx_buf[i] = fe64_zero();
            nz_zeros = cur_n;
        } else {
            for (size_t i = 0u; i < cur_n; ++i) {
                if (cur_buf[i].inf || fe64_eq(cur_buf[i].x, J.x)) {
                    dx_buf[i] = fe64_zero();
                    nz_zeros++;
                } else {
                    dx_buf[i] = fe64_sub(J.x, cur_buf[i].x);
                }
            }
        }

        fe64_batch_inv_scratch(inv_buf, dx_buf, inv_buf, cur_n, nz_zeros != 0u);

        if (is_leaf && nz_zeros == 0u) {
            fe64_t lx[8];
            size_t i = 0u;
            for (; i + 4u <= cur_n; i += 4u) {
                const aff64_t P0 = cur_buf[i],      P1 = cur_buf[i + 1u];
                const aff64_t P2 = cur_buf[i + 2u], P3 = cur_buf[i + 3u];
                const fe64_t iv0 = inv_buf[i],      iv1 = inv_buf[i + 1u];
                const fe64_t iv2 = inv_buf[i + 2u], iv3 = inv_buf[i + 3u];
                const fe64_t lp0 = fe64_mul_nr(fe64_sub(J.y, P0.y), iv0);
                const fe64_t lm0 = fe64_mul_nr(fe64_sub(neg_Jy, P0.y), iv0);
                const fe64_t lp1 = fe64_mul_nr(fe64_sub(J.y, P1.y), iv1);
                const fe64_t lm1 = fe64_mul_nr(fe64_sub(neg_Jy, P1.y), iv1);
                const fe64_t lp2 = fe64_mul_nr(fe64_sub(J.y, P2.y), iv2);
                const fe64_t lm2 = fe64_mul_nr(fe64_sub(neg_Jy, P2.y), iv2);
                const fe64_t lp3 = fe64_mul_nr(fe64_sub(J.y, P3.y), iv3);
                const fe64_t lm3 = fe64_mul_nr(fe64_sub(neg_Jy, P3.y), iv3);
                const fe64_t s0  = fe64_add(P0.x, J.x);
                const fe64_t s1  = fe64_add(P1.x, J.x);
                const fe64_t s2  = fe64_add(P2.x, J.x);
                const fe64_t s3  = fe64_add(P3.x, J.x);
                lx[0] = fe64_sub(fe64_sqr(lp0), s0);
                lx[1] = fe64_sub(fe64_sqr(lm0), s0);
                lx[2] = fe64_sub(fe64_sqr(lp1), s1);
                lx[3] = fe64_sub(fe64_sqr(lm1), s1);
                lx[4] = fe64_sub(fe64_sqr(lp2), s2);
                lx[5] = fe64_sub(fe64_sqr(lm2), s2);
                lx[6] = fe64_sub(fe64_sqr(lp3), s3);
                lx[7] = fe64_sub(fe64_sqr(lm3), s3);
                for (size_t k = 0u; k < 8u; ++k) {
                    baby_emit_fe64(cb_st, lx[k]);
                }
                emitted += 8ULL;
            }
            for (; i < cur_n; ++i) {
                const aff64_t P = cur_buf[i];
                const fe64_t inv = inv_buf[i];
                const fe64_t lp = fe64_mul_nr(fe64_sub(J.y, P.y), inv);
                const fe64_t lm = fe64_mul_nr(fe64_sub(neg_Jy, P.y), inv);
                const fe64_t s  = fe64_add(P.x, J.x);
                const fe64_t xp = fe64_sub(fe64_sqr(lp), s);
                const fe64_t xm = fe64_sub(fe64_sqr(lm), s);
                baby_emit_fe64(cb_st, xp);
                baby_emit_fe64(cb_st, xm);
                emitted += 2ULL;
            }
            break;
        }

        size_t nxt_n = 0u;
        for (size_t i = 0u; i < cur_n; ++i) {
            const aff64_t P = cur_buf[i];
            aff64_t child_p, child_m;

            if (nz_zeros != 0u && fe64_is_zero(dx_buf[i])) {
                aff64_t neg_J = J;
                neg_J.y = neg_Jy;
                child_p = aff64_add(P, J);
                child_m = aff64_add(P, neg_J);
            } else {
                const fe64_t inv = inv_buf[i];
                const fe64_t lam_p = fe64_mul_nr(fe64_sub(J.y, P.y), inv);
                const fe64_t lam_m = fe64_mul_nr(fe64_sub(neg_Jy, P.y), inv);
                const fe64_t sx    = fe64_add(P.x, J.x);
                const fe64_t xp    = fe64_sub(fe64_sqr(lam_p), sx);
                const fe64_t xm    = fe64_sub(fe64_sqr(lam_m), sx);
                child_p.x = xp; child_p.inf = 0u;
                child_m.x = xm; child_m.inf = 0u;
                if (!is_leaf) {
                    child_p.y = fe64_sub(fe64_mul(lam_p, fe64_sub(P.x, xp)), P.y);
                    child_m.y = fe64_sub(fe64_mul(lam_m, fe64_sub(P.x, xm)), P.y);
                } else {
                    child_p.y = fe64_zero();
                    child_m.y = fe64_zero();
                }
            }

            if (!child_p.inf) {
                emitted++;
                baby_emit_fe64(cb_st, child_p.x);
            }
            if (!child_m.inf) {
                emitted++;
                baby_emit_fe64(cb_st, child_m.x);
            }
            if (!is_leaf) {
                nxt_buf[nxt_n++] = P;
                nxt_buf[nxt_n++] = child_p;
                nxt_buf[nxt_n++] = child_m;
            }
        }
        if (!is_leaf) {
            aff64_t *tmp = cur_buf;
            cur_buf = nxt_buf;
            nxt_buf = tmp;
            cur_n = nxt_n;
        }
    }
    return emitted;
}

static void *baby_worker_fn(void *arg_ptr) {
    bsgs_worker_arg_t *arg = (bsgs_worker_arg_t *)arg_ptr;
    bsgs_ctx_t *ctx = arg->ctx;
    (void)arg->tid;

    uint32_t seg_chunk = ctx->n_segments / (ctx->n_threads * 8u);
    if (seg_chunk < 1u) seg_chunk = 1u;
    if (seg_chunk > 8u) seg_chunk = 8u;

    size_t max_nodes = (size_t)BSGS_BABY_CHUNK * (size_t)ctx->W_block;
    size_t pbuf_cap  = (size_t)ctx->filter.n_shards * (size_t)BSGS_SHARD_FLUSH_CAP;
    aff64_t *cur_buf = (aff64_t *)malloc(max_nodes * sizeof(aff64_t));
    aff64_t *nxt_buf = (aff64_t *)malloc(max_nodes * sizeof(aff64_t));
    fe64_t  *dx_buf  = (fe64_t *)malloc(max_nodes * sizeof(fe64_t));
    fe64_t  *inv_buf = (fe64_t *)malloc(max_nodes * sizeof(fe64_t));
    bsgs_pending_ins_t *pbuf = (bsgs_pending_ins_t *)malloc(pbuf_cap * sizeof(bsgs_pending_ins_t));

    if (!cur_buf || !nxt_buf || !dx_buf || !inv_buf || !pbuf) {
        free(cur_buf); free(nxt_buf);
        free(dx_buf); free(inv_buf); free(pbuf);
        return NULL;
    }

    baby_cb_state_t cb_st;
    memset(&cb_st, 0, sizeof(cb_st));
    cb_st.ctx = ctx;
    cb_st.buf = pbuf;
    uint64_t local_pts = 0ULL;

    for (;;) {
        uint64_t sb0 = BSGS_ATOMIC_ADD_U64(&ctx->next_baby_seg, (uint64_t)seg_chunk);
        if (sb0 >= (uint64_t)ctx->n_segments) break;
        uint32_t sb1 = (sb0 + (uint64_t)seg_chunk > (uint64_t)ctx->n_segments)
            ? ctx->n_segments
            : (uint32_t)(sb0 + (uint64_t)seg_chunk);
        for (uint32_t s = (uint32_t)sb0; s < sb1; ++s) {
            cb_st.seg_id = s;
            uint64_t b_start = ctx->seg_blk_start[s];
            uint64_t b_end   = ctx->seg_blk_end[s];
            aff64_t cur_pt = ctx->seg_roots_zw64[s];

            uint64_t rem = b_end - b_start;
            while (rem > 0ULL) {
                size_t cnt = (rem > (uint64_t)BSGS_BABY_CHUNK) ? (size_t)BSGS_BABY_CHUNK : (size_t)rem;
                baby_build_chunk_roots(cur_buf, &cur_pt, cnt, ctx, dx_buf, inv_buf);
                local_pts += baby_expand_and_emit(
                    cur_buf, nxt_buf, cnt, ctx->d_tree, ctx->steps_zw64,
                    dx_buf, inv_buf, &cb_st
                );
                rem -= (uint64_t)cnt;
            }
            flush_all_shards(&cb_st);
        }
    }

    BSGS_ATOMIC_ADD_U64(&ctx->total_baby_pts, local_pts);

    free(cur_buf); free(nxt_buf);
    free(dx_buf); free(inv_buf); free(pbuf);
    return NULL;
}

/* -------------------- Pass 3: Exact Segment Rescan on Filter Hit -------------------- */

typedef struct {
    const bsgs_ctx_t *ctx;
    fe64_t            target_z;
    uint64_t          giant_j;
    bool              matched;
    kng_fe256_t       recovered_k;
} rescan_cb_state_t;

static inline bool rescan_check_fe64(rescan_cb_state_t *st, fe64_t z, int64_t idx) {
    if (!fe64_eq(z, st->target_z)) return false;

    /* Exact z match: P_j = (c_j - k)*G has x(P_j) == x(idx * G) => k = c_j +- idx */
    kng_fe256_t c_j, cand1, cand2;
    bsgs_center_scalar(&c_j, st->ctx, st->giant_j);

    if (idx >= 0 && u256_sub_u64(&cand1, &c_j, (uint64_t)idx)) {
        if (bsgs_verify_candidate(st->ctx, &cand1)) {
            st->recovered_k = cand1;
            st->matched = true;
            return true;
        }
    }
    if (idx >= 0) {
        bsgs_u128_t add_a = { (uint64_t)idx, 0ULL };
        u256_add_u128(&cand2, &c_j, add_a);
        if (bsgs_verify_candidate(st->ctx, &cand2)) {
            st->recovered_k = cand2;
            st->matched = true;
            return true;
        }
    }
    return false;
}

static inline bool bsgs_emit_point(
    int mode,
    fe64_t x,
    int64_t idx,
    bsgs_point_cb_t cb,
    void *user
) {
    if (mode == BSGS_EMIT_BABY) {
        baby_emit_fe64((baby_cb_state_t *)user, x);
        return false;
    }
    if (mode == BSGS_EMIT_RESCAN) {
        return rescan_check_fe64((rescan_cb_state_t *)user, x, idx);
    }
    if (!cb) return false;
    kng_fe256_t fx;
    fe64_to_fe256(&fx, x);
    return cb(&fx, idx, user);
}

typedef struct {
    tree_node64_t *cur_buf;
    tree_node64_t *nxt_buf;
    tree_node64_t *roots;
    fe64_t        *dx_buf;
    fe64_t        *inv_buf;
    fe64_t        *pref_buf;
} rescan_scratch_t;

static bool rescan_segment_for_hit(
    bsgs_ctx_t *ctx,
    uint32_t seg_id,
    fe64_t target_z,
    uint64_t giant_j,
    rescan_scratch_t *sc,
    uint64_t *io_rescan_pts
) {
    if (seg_id >= ctx->n_segments) return false;
    rescan_cb_state_t cb_st;
    cb_st.ctx      = ctx;
    cb_st.target_z = target_z;
    cb_st.giant_j  = giant_j;
    cb_st.matched  = false;
    kng_fe_zero(&cb_st.recovered_k);

    uint64_t b_start = ctx->seg_blk_start[seg_id];
    uint64_t b_end   = ctx->seg_blk_end[seg_id];
    aff64_t cur_pt   = ctx->seg_roots_zw64[seg_id];
    int64_t cur_idx  = 1LL + ctx->half_blk + (int64_t)b_start * ctx->W_block;

    uint64_t rem = b_end - b_start;
    while (rem > 0ULL) {
        if (BSGS_ATOMIC_LOAD(&ctx->found)) return false;
        size_t cnt = (rem > (uint64_t)BSGS_BABY_CHUNK) ? (size_t)BSGS_BABY_CHUNK : (size_t)rem;
        bsgs_build_chunk_roots(sc->roots, &cur_pt, &cur_idx, cnt, ctx, sc->dx_buf, sc->inv_buf, sc->pref_buf);
        if (bsgs_ternary_expand_core(
                sc->roots, cnt, ctx->d_tree, ctx->steps_zw64, ctx->pow3,
                sc->cur_buf, sc->nxt_buf, sc->dx_buf, sc->inv_buf, sc->pref_buf,
                BSGS_EMIT_RESCAN, NULL, &cb_st, io_rescan_pts)) {
            if (cb_st.matched) {
                bsgs_record_solution(ctx, &cb_st.recovered_k);
                return true;
            }
        }
        rem -= (uint64_t)cnt;
    }
    return false;
}

static inline bool probe_giant_prehashed(
    bsgs_ctx_t *ctx,
    fe64_t z,
    size_t shard,
    size_t slot,
    uint64_t fp,
    uint64_t giant_j,
    rescan_scratch_t *sc,
    uint64_t *io_hits,
    uint64_t *io_rescan_pts
) {
    uint32_t seg_ids[64];
    size_t n_hits = filter_query_prehashed(&ctx->filter, shard, slot, fp, seg_ids, 64u);
    if (n_hits == 0u) return false;
    *io_hits += (uint64_t)n_hits;
    for (size_t h = 0u; h < n_hits; ++h) {
        if (rescan_segment_for_hit(ctx, seg_ids[h], z, giant_j, sc, io_rescan_pts)) {
            return true;
        }
    }
    return false;
}

static bool probe_giant_z(
    bsgs_ctx_t *ctx,
    fe64_t z,
    uint64_t giant_j,
    rescan_scratch_t *sc,
    uint64_t *io_hits,
    uint64_t *io_rescan_pts
) {
    size_t shard = 0u, slot = 0u;
    uint64_t fp = 0ULL;
    filter_hash_fe64(&ctx->filter, z, &shard, &slot, &fp);
    return probe_giant_prehashed(ctx, z, shard, slot, fp, giant_j, sc, io_hits, io_rescan_pts);
}

static bool check_exact_center_j(bsgs_ctx_t *ctx, uint64_t j) {
    kng_fe256_t cand;
    bsgs_center_scalar(&cand, ctx, j);
    if (bsgs_verify_candidate(ctx, &cand)) {
        bsgs_record_solution(ctx, &cand);
        return true;
    }
    return false;
}

/* -------------------- Pass 2: Cubic-Rescaled 3M+1S Giant-Step Worker -------------------- */

static void *giant_worker_fn(void *arg_ptr) {
    bsgs_worker_arg_t *arg = (bsgs_worker_arg_t *)arg_ptr;
    bsgs_ctx_t *ctx = arg->ctx;
    uint32_t tid = arg->tid;

    if (ctx->n_giant == 0ULL) return NULL;

    const size_t max_B = (size_t)BSGS_GIANT_LANES;
    uint64_t K = (uint64_t)BSGS_GIANT_CHUNK_DIV;
    if (ctx->n_giant < (uint64_t)ctx->n_threads * (uint64_t)max_B * 16ULL) {
        K = 1ULL;
    }

    size_t max_nodes = (size_t)BSGS_BABY_CHUNK * (size_t)ctx->W_block;
    rescan_scratch_t sc;
    sc.cur_buf  = (tree_node64_t *)malloc(max_nodes * sizeof(tree_node64_t));
    sc.nxt_buf  = (tree_node64_t *)malloc(max_nodes * sizeof(tree_node64_t));
    sc.roots    = (tree_node64_t *)malloc(BSGS_BABY_CHUNK * sizeof(tree_node64_t));
    sc.dx_buf   = (fe64_t *)malloc(max_nodes * sizeof(fe64_t));
    sc.inv_buf  = (fe64_t *)malloc(max_nodes * sizeof(fe64_t));
    sc.pref_buf = sc.inv_buf;

    uint64_t *lane_j0     = (uint64_t *)malloc(max_B * sizeof(uint64_t));
    uint64_t *lane_len    = (uint64_t *)malloc(max_B * sizeof(uint64_t));
    uint8_t  *lane_active = (uint8_t *)malloc(max_B * sizeof(uint8_t));
    fe64_t   *z_prev      = (fe64_t *)malloc(max_B * sizeof(fe64_t));
    fe64_t   *z_cur       = (fe64_t *)malloc(max_B * sizeof(fe64_t));
    fe64_t   *g_dx        = (fe64_t *)malloc(max_B * sizeof(fe64_t));
    fe64_t   *g_pref      = (fe64_t *)malloc(max_B * sizeof(fe64_t));
    size_t   *zero_idx    = (size_t *)malloc(max_B * sizeof(size_t));
    uint8_t  *g_shard8    = (uint8_t *)malloc(max_B * sizeof(uint8_t));
    uint32_t *g_slot32    = (uint32_t *)malloc(max_B * sizeof(uint32_t));
    uint32_t *g_fp32      = (uint32_t *)malloc(max_B * sizeof(uint32_t));
    size_t   *g_shard     = (size_t *)malloc(max_B * sizeof(size_t));
    size_t   *g_slot      = (size_t *)malloc(max_B * sizeof(size_t));
    uint64_t *g_fp        = (uint64_t *)malloc(max_B * sizeof(uint64_t));
    jac64_t  *init_jacs   = (jac64_t *)malloc(max_B * sizeof(jac64_t));
    aff64_t  *init_affs   = (aff64_t *)malloc(max_B * sizeof(aff64_t));

    if (!sc.cur_buf || !sc.nxt_buf || !sc.roots || !sc.dx_buf || !sc.inv_buf ||
        !lane_j0 || !lane_len || !lane_active || !z_prev || !z_cur ||
        !g_dx || !g_pref || !zero_idx || !g_shard8 || !g_slot32 || !g_fp32 ||
        !g_shard || !g_slot || !g_fp || !init_jacs || !init_affs) {
        free(sc.cur_buf); free(sc.nxt_buf); free(sc.roots);
        free(sc.dx_buf); free(sc.inv_buf);
        free(lane_j0); free(lane_len); free(lane_active);
        free(z_prev); free(z_cur); free(g_dx); free(g_pref);
        free(zero_idx); free(g_shard8); free(g_slot32); free(g_fp32);
        free(g_shard); free(g_slot); free(g_fp);
        free(init_jacs); free(init_affs);
        return NULL;
    }

    const bsgs_cubic_stride64_t st64 = ctx->stride64;
    const aff64_t p_base64 = aff64_from_kng(&ctx->P_base);
    jac64_t inf_jac = { fe64_zero(), fe64_zero(), fe64_one(), 1u };
    jac64_t base_jac = inf_jac;
    if (!p_base64.inf) {
        base_jac.x = p_base64.x;
        base_jac.y = p_base64.y;
        base_jac.inf = 0u;
    }

    uint64_t cached_lane_q = (uint64_t)-1;
    aff64_t  cached_step_q = { fe64_zero(), fe64_zero(), 1u };
    aff64_t  cached_step_q1 = { fe64_zero(), fe64_zero(), 1u };

    uint64_t local_steps = 0ULL;
    uint64_t local_hits  = 0ULL;
    uint64_t local_resc  = 0ULL;

    uint32_t cur_slice = tid;
    for (;;) {
        if (BSGS_ATOMIC_LOAD(&ctx->found)) break;
        uint64_t k_idx = BSGS_ATOMIC_ADD_U64(&ctx->giant_slice_next[cur_slice], 1ULL);
        if (k_idx >= K) {
            bool found_work = false;
            for (uint32_t off = 1u; off < ctx->n_threads; ++off) {
                uint32_t cand = (cur_slice + off) % ctx->n_threads;
                if (BSGS_ATOMIC_LOAD(&ctx->giant_slice_next[cand]) < K) {
                    cur_slice = cand;
                    found_work = true;
                    break;
                }
            }
            if (!found_work) break;
            continue;
        }
        uint64_t s_begin = ((uint64_t)cur_slice * ctx->n_giant) / (uint64_t)ctx->n_threads;
        uint64_t s_end   = ((uint64_t)(cur_slice + 1u) * ctx->n_giant) / (uint64_t)ctx->n_threads;
        uint64_t s_len   = s_end - s_begin;
        uint64_t j_begin = s_begin + (k_idx * s_len) / K;
        uint64_t j_end   = s_begin + ((k_idx + 1ULL) * s_len) / K;
        if (j_begin >= j_end) continue;
        uint64_t my_giants = j_end - j_begin;

        size_t B = max_B;
        if (my_giants < 2ULL * (uint64_t)B) {
            B = (size_t)(my_giants / 2ULL);
            if (B < 1u) B = 1u;
        }
        memset(lane_active, 0, B * sizeof(uint8_t));

        /* Partition [j_begin, j_end) across B parallel lanes */
        uint64_t max_steps = 0ULL;
        for (size_t i = 0u; i < B; ++i) {
            uint64_t a = j_begin + ((uint64_t)i * my_giants) / (uint64_t)B;
            uint64_t b = j_begin + ((uint64_t)(i + 1u) * my_giants) / (uint64_t)B;
            lane_j0[i]  = a;
            lane_len[i] = b - a;
            if (lane_len[i] > max_steps) max_steps = lane_len[i];
        }

        const uint64_t lane_q = my_giants / (uint64_t)B;
        if (lane_q != cached_lane_q) {
            jac64_t qjac[2];
            aff64_t qaff[2];
            qjac[0] = (lane_q > 0ULL) ? jac64_add_u64_pow(inf_jac, ctx->j_pow64, lane_q) : inf_jac;
            if (lane_q > 0ULL) {
                qjac[1] = jac64_madd(qjac[0], st64.J);
            } else {
                qjac[1].x = st64.J.x;
                qjac[1].y = st64.J.y;
                qjac[1].z = fe64_one();
                qjac[1].inf = st64.J.inf;
            }
            batch_jac64_to_aff64(qaff, qjac, 2u);
            cached_lane_q  = lane_q;
            cached_step_q  = qaff[0];
            cached_step_q1 = qaff[1];
        }

        jac64_t cur = jac64_add_u64_pow(base_jac, ctx->j_pow64, lane_j0[0]);
        for (size_t i = 0u; i < B; ++i) {
            if (i > 0u) {
                uint64_t delta = lane_j0[i] - lane_j0[i - 1u];
                if (delta == lane_q) {
                    if (lane_q > 0ULL) cur = jac64_madd(cur, cached_step_q);
                } else {
                    cur = jac64_madd(cur, cached_step_q1);
                }
            }
            init_jacs[i] = cur;
        }
        batch_jac64_to_aff64(init_affs, init_jacs, B);

        /* Compute P_{i, 1} = P_{i, 0} + J for all B lanes in one batch inversion */
        size_t init_nz = 0u;
        for (size_t i = 0u; i < B; ++i) {
            if (lane_len[i] <= 1ULL || init_affs[i].inf || fe64_eq(init_affs[i].x, st64.J.x)) {
                g_dx[i] = fe64_zero();
                init_nz++;
            } else {
                g_dx[i] = fe64_sub(st64.J.x, init_affs[i].x);
            }
        }
        fe64_batch_inv_scratch(g_pref, g_dx, g_pref, B, init_nz != 0u);

        /* Probe initial steps 0 and 1 across all B lanes */
        for (size_t i = 0u; i < B; ++i) {
            if (BSGS_ATOMIC_LOAD(&ctx->found)) break;
            if (lane_len[i] == 0ULL) continue;

            /* Step 0 */
            local_steps++;
            if (init_affs[i].inf) {
                if (check_exact_center_j(ctx, lane_j0[i])) break;
            } else {
                z_prev[i] = fe64_mul(init_affs[i].x, st64.inv_gamma);
                if (probe_giant_z(ctx, z_prev[i], lane_j0[i], &sc, &local_hits, &local_resc)) break;
            }

            if (lane_len[i] == 1ULL) continue;

            /* Step 1 */
            aff64_t p1_aff;
            if (init_nz != 0u && fe64_is_zero(g_dx[i])) {
                p1_aff = aff64_add(init_affs[i], st64.J);
            } else {
                fe64_t dy  = fe64_sub(st64.J.y, init_affs[i].y);
                fe64_t lam = fe64_mul(dy, g_pref[i]);
                fe64_t x1  = fe64_sub(fe64_sub(fe64_sqr(lam), init_affs[i].x), st64.J.x);
                p1_aff.x   = x1;
                p1_aff.y   = fe64_zero();
                p1_aff.inf = 0u;
            }

            local_steps++;
            if (p1_aff.inf) {
                if (check_exact_center_j(ctx, lane_j0[i] + 1ULL)) break;
            } else {
                z_cur[i] = fe64_mul(p1_aff.x, st64.inv_gamma);
                if (probe_giant_z(ctx, z_cur[i], lane_j0[i] + 1ULL, &sc, &local_hits, &local_resc)) break;
            }

            if (lane_len[i] > 2ULL && !init_affs[i].inf && !p1_aff.inf) {
                lane_active[i] = 1u;
            } else if (lane_len[i] > 2ULL) {
                /* Rare case where P_{i,0} or P_{i,1} was infinity (key outside range): fallback affine */
                aff64_t cur_pt = p1_aff;
                for (uint64_t st = 2ULL; st < lane_len[i]; ++st) {
                    if (BSGS_ATOMIC_LOAD(&ctx->found)) break;
                    cur_pt = aff64_add(cur_pt, st64.J);
                    local_steps++;
                    if (cur_pt.inf) {
                        if (check_exact_center_j(ctx, lane_j0[i] + st)) break;
                    } else {
                        fe64_t z = fe64_mul(cur_pt.x, st64.inv_gamma);
                        if (probe_giant_z(ctx, z, lane_j0[i] + st, &sc, &local_hits, &local_resc)) break;
                    }
                }
            }
        }

        /* Hot vectorized Round 5 3M + 1S = 3.8000 M-equiv/step Giant-Step Loop */
        for (uint64_t step = 2ULL; step < max_steps; ++step) {
            if (BSGS_ATOMIC_LOAD(&ctx->found)) break;

            /* Compact active lane count (almost always full B until the very last iteration) */
            bool all_active = true;
            for (size_t i = 0u; i < B; ++i) {
                if (!lane_active[i] || step >= lane_len[i]) {
                    all_active = false;
                    break;
                }
            }

            if (all_active) {
                size_t n_zeros = 0u;
                bsgs_cubic_xonly_batch_step_fe64(
                    z_prev, z_cur, B, st64.a_tilde, st64.C_tilde, st64.D_tilde,
                    g_dx, g_pref, g_pref, zero_idx, &n_zeros
                );
                {
                    fe64_t *tmp_z = z_prev;
                    z_prev = z_cur;
                    z_cur  = tmp_z;
                }

                /* Handle any zero denominators (x(P_{j-1}) == x(J) => P_j == O or P_{j-2} == O) */
                for (size_t zi = 0u; zi < n_zeros; ++zi) {
                    size_t i = zero_idx[zi];
                    uint64_t j_cur = lane_j0[i] + step;
                    if (check_exact_center_j(ctx, j_cur)) break;
                    if (check_exact_center_j(ctx, j_cur - 2ULL)) break;
                    /* If neither was inside [start, start+N-1], retire lane via affine recovery */
                    lane_active[i] = 0u;
                }
                if (BSGS_ATOMIC_LOAD(&ctx->found)) break;

                if (n_zeros == 0u && ctx->filter.slot_bytes == 4u &&
                    ctx->filter.n_slots <= 0xFFFFFFFFULL) {
                    const bsgs_seg_filter_t *flt = &ctx->filter;
                    const uint32_t *fdata32 = (const uint32_t *)flt->data;
                    const size_t shard_slots = flt->shard_slots;
                    const uint32_t seg_bits  = flt->seg_bits;
                    const uint32_t seg_mask  = (uint32_t)flt->seg_mask;

                    for (size_t i = 0u; i < B; ++i) {
                        size_t sh, sl; uint64_t fp;
                        filter_hash_fe64(flt, z_cur[i], &sh, &sl, &fp);
                        g_shard8[i] = (uint8_t)sh;
                        g_slot32[i] = (uint32_t)sl;
                        g_fp32[i]   = (uint32_t)fp;
                    }
                    size_t pf_init = (B < (size_t)BSGS_GIANT_PREFETCH_D) ? B : (size_t)BSGS_GIANT_PREFETCH_D;
                    for (size_t i = 0u; i < pf_init; ++i) {
                        BSGS_PREFETCH_R(fdata32 + g_slot32[i]);
                    }
                    bool hit_found = false;
                    for (size_t i = 0u; i < B; ++i) {
                        size_t pf = i + (size_t)BSGS_GIANT_PREFETCH_D;
                        if (pf < B) {
                            BSGS_PREFETCH_R(fdata32 + g_slot32[pf]);
                        }
                        local_steps++;
                        size_t pos = (size_t)g_slot32[i];
                        uint32_t cur_v = fdata32[pos];
                        if (cur_v == 0u) continue;
                        const uint32_t fp32 = g_fp32[i];
                        const size_t shard_start = (size_t)g_shard8[i] * shard_slots;
                        const size_t shard_end   = shard_start + shard_slots;
                        uint32_t seg_ids[64];
                        size_t n_hits = 0u;
                        for (size_t steps = 0u; steps < shard_slots; ++steps) {
                            if (steps > 0u) {
                                cur_v = fdata32[pos];
                                if (cur_v == 0u) break;
                            }
                            if ((cur_v >> seg_bits) == fp32) {
                                uint32_t sid = cur_v & seg_mask;
                                bool dup = false;
                                for (size_t j = 0u; j < n_hits; ++j) {
                                    if (seg_ids[j] == sid) { dup = true; break; }
                                }
                                if (!dup && n_hits < 64u) seg_ids[n_hits++] = sid;
                            }
                            pos++;
                            if (pos == shard_end) pos = shard_start;
                        }
                        if (n_hits > 0u) {
                            local_hits += (uint64_t)n_hits;
                            for (size_t h = 0u; h < n_hits; ++h) {
                                if (rescan_segment_for_hit(ctx, seg_ids[h], z_cur[i],
                                                           lane_j0[i] + step, &sc, &local_resc)) {
                                    hit_found = true;
                                    break;
                                }
                            }
                            if (hit_found) break;
                        }
                    }
                    if (hit_found) break;
                } else {
                    const uint8_t *fdata = ctx->filter.data;
                    const size_t sb = (size_t)ctx->filter.slot_bytes;
                    for (size_t i = 0u; i < B; ++i) {
                        if (!lane_active[i]) continue;
                        filter_hash_fe64(&ctx->filter, z_cur[i], &g_shard[i], &g_slot[i], &g_fp[i]);
                    }
                    size_t pf_init = (B < (size_t)BSGS_GIANT_PREFETCH_D) ? B : (size_t)BSGS_GIANT_PREFETCH_D;
                    for (size_t i = 0u; i < pf_init; ++i) {
                        if (lane_active[i]) BSGS_PREFETCH_R(fdata + g_slot[i] * sb);
                    }
                    for (size_t i = 0u; i < B; ++i) {
                        size_t pf = i + (size_t)BSGS_GIANT_PREFETCH_D;
                        if (pf < B && lane_active[pf]) {
                            BSGS_PREFETCH_R(fdata + g_slot[pf] * sb);
                        }
                        if (!lane_active[i]) continue;
                        local_steps++;
                        if (probe_giant_prehashed(
                                ctx, z_cur[i], g_shard[i], g_slot[i], g_fp[i],
                                lane_j0[i] + step, &sc, &local_hits, &local_resc)) {
                            break;
                        }
                    }
                }
            } else {
                /* Tail iteration when a subset of lanes remains active */
                size_t act_cnt = 0u;
                size_t nz_zeros = 0u;
                for (size_t i = 0u; i < B; ++i) {
                    if (lane_active[i] && step < lane_len[i]) {
                        fe64_t dx = fe64_sub(z_cur[i], st64.a_tilde);
                        g_dx[act_cnt] = dx;
                        if (fe64_is_zero(dx)) nz_zeros++;
                        zero_idx[act_cnt] = i;
                        act_cnt++;
                    }
                }
                if (act_cnt == 0u) break;

                fe64_batch_inv_scratch(g_pref, g_dx, g_pref, act_cnt, nz_zeros != 0u);
                for (size_t k = 0u; k < act_cnt; ++k) {
                    size_t i = zero_idx[k];
                    uint64_t j_cur = lane_j0[i] + step;
                    if (nz_zeros != 0u && fe64_is_zero(g_dx[k])) {
                        if (check_exact_center_j(ctx, j_cur) || check_exact_center_j(ctx, j_cur - 2ULL)) {
                            break;
                        }
                        lane_active[i] = 0u;
                        continue;
                    }
                    fe64_t v = fe64_add(g_pref[k], st64.D_tilde);
                    fe64_t s = fe64_sqr(v);
                    fe64_t z_nxt = fe64_add(fe64_sub(st64.C_tilde, z_prev[i]), s);
                    z_prev[i] = z_cur[i];
                    z_cur[i]  = z_nxt;
                    local_steps++;
                    if (probe_giant_z(ctx, z_cur[i], j_cur, &sc, &local_hits, &local_resc)) {
                        break;
                    }
                }
            }
        }
    }

    BSGS_ATOMIC_ADD_U64(&ctx->total_giant_steps, local_steps);
    BSGS_ATOMIC_ADD_U64(&ctx->total_filter_hits, local_hits);
    BSGS_ATOMIC_ADD_U64(&ctx->total_rescan_pts, local_resc);

    free(sc.cur_buf); free(sc.nxt_buf); free(sc.roots);
    free(sc.dx_buf); free(sc.inv_buf);
    free(lane_j0); free(lane_len); free(lane_active);
    free(z_prev); free(z_cur); free(g_dx); free(g_pref);
    free(zero_idx); free(g_shard8); free(g_slot32); free(g_fp32);
    free(g_shard); free(g_slot); free(g_fp);
    free(init_jacs); free(init_affs);
    return NULL;
}

#if !defined(_WIN32)
static void *unified_worker_fn(void *arg_ptr) {
    bsgs_worker_arg_t *arg = (bsgs_worker_arg_t *)arg_ptr;
    bsgs_ctx_t *ctx = arg->ctx;
    baby_worker_fn(arg_ptr);

    pthread_mutex_lock(&ctx->barrier_mu);
    uint32_t gen = ctx->barrier_gen;
    ctx->barrier_cnt++;
    if (ctx->barrier_cnt == ctx->barrier_total) {
        ctx->filter.inserted = (uint64_t)BSGS_ATOMIC_LOAD(&ctx->total_baby_pts);
        ctx->t_baby1 = bsgs_now_ms();
        ctx->n_threads = ctx->g_threads;
        ctx->barrier_cnt = 0u;
        ctx->barrier_gen++;
        pthread_cond_broadcast(&ctx->barrier_cv);
    } else {
        while (ctx->barrier_gen == gen) {
            pthread_cond_wait(&ctx->barrier_cv, &ctx->barrier_mu);
        }
    }
    pthread_mutex_unlock(&ctx->barrier_mu);

    if (arg->tid < ctx->g_threads) {
        giant_worker_fn(arg_ptr);
    }
    return NULL;
}
#endif

/* ============================================================================
 * Public Entrypoint: bsgs_plan & bsgs_solve
 * ============================================================================ */

#if defined(__GNUC__) || defined(__clang__)
#  define BSGS_NOINLINE __attribute__((noinline))
#else
#  define BSGS_NOINLINE
#endif

#define BSGS_CUCKOO_BUCKET_SLOTS 8u
#define BSGS_CUCKOO_MAX_KICKS    512u

typedef struct {
    uint16_t slots[BSGS_CUCKOO_BUCKET_SLOTS]; /* 16 bytes; 0 = empty */
} bsgs_cuckoo_bucket_t;

static uint64_t compute_cuckoo_buckets(uint64_t expected_items, uint32_t *out_n_shards, size_t *out_bps) {
    uint32_t n_shards = 1u;
    if (expected_items >= 131072ULL) {
        n_shards = 64u;
    } else if (expected_items >= 8192ULL) {
        n_shards = 16u;
    }
    uint64_t min_slots = expected_items + (expected_items * 5ULL + 99ULL) / 100ULL + 16ULL;
    uint64_t per_shard = (min_slots + (uint64_t)n_shards - 1ULL) / (uint64_t)n_shards;
    uint64_t bps = (per_shard + (uint64_t)BSGS_CUCKOO_BUCKET_SLOTS - 1ULL) / (uint64_t)BSGS_CUCKOO_BUCKET_SLOTS;
    if (bps < 2ULL) bps = 2ULL;
    if (bps & 1ULL) bps++;
    if (out_n_shards) *out_n_shards = n_shards;
    if (out_bps) *out_bps = (size_t)bps;
    return (uint64_t)n_shards * bps;
}

typedef struct {
    uint8_t raw[40]; /* 8 x 40-bit slots; 0 = empty */
} bsgs_cuckoo40_bucket_t;

static uint64_t compute_cuckoo40_buckets(uint64_t expected_items, uint32_t *out_n_shards, size_t *out_bps) {
    uint32_t n_shards = 1u;
    if (expected_items >= 131072ULL) {
        n_shards = 64u;
    } else if (expected_items >= 8192ULL) {
        n_shards = 16u;
    }
    uint64_t min_slots = expected_items + (expected_items * 6ULL + 99ULL) / 100ULL + 16ULL;
    uint64_t per_shard = (min_slots + (uint64_t)n_shards - 1ULL) / (uint64_t)n_shards;
    uint64_t bps = (per_shard + (uint64_t)BSGS_CUCKOO_BUCKET_SLOTS - 1ULL) / (uint64_t)BSGS_CUCKOO_BUCKET_SLOTS;
    if (bps < 2ULL) bps = 2ULL;
    if (bps & 1ULL) bps++;
    if (out_n_shards) *out_n_shards = n_shards;
    if (out_bps) *out_bps = (size_t)bps;
    return (uint64_t)n_shards * bps;
}

typedef struct {
    bool     use_streaming;
    uint32_t d_tree;
    uint64_t W_block;
    uint32_t slot_bytes;
    uint32_t fp_bits;
    uint32_t seg_bits;
    uint64_t n_blocks;
    uint64_t L;
    uint32_t n_segments;
    uint64_t filter_bytes;
    double   c_B_unit;
    double   baby_mult;
    double   giant_mult;
    double   c_G;
} bsgs_sizing_t;

static uint64_t compute_2pass_filter_bytes(uint32_t bits, uint64_t L, uint32_t slot_bytes) {
    if (bits >= 53u && L >= 131072ULL) {
        return compute_cuckoo40_buckets(L, NULL, NULL) * (uint64_t)sizeof(bsgs_cuckoo40_bucket_t);
    }
    uint64_t slots64;
    if (bits <= 52u && L >= 131072ULL) {
        slots64 = L + (L + 2ULL) / 3ULL + 16ULL;          /* 1.33x */
    } else {
        slots64 = L + (L + 3ULL) / 4ULL + 16ULL;          /* 1.25x */
    }
    if (slots64 < 64ULL) slots64 = 64ULL;
    return slots64 * (uint64_t)slot_bytes;
}

static uint64_t compute_stream_filter_bytes(uint64_t L) {
    return compute_cuckoo_buckets(L, NULL, NULL) * (uint64_t)sizeof(bsgs_cuckoo_bucket_t);
}

static void bsgs_compute_sizing(
    uint32_t bits,
    uint64_t max_ram_mb,
    bool force_streaming,
    bsgs_sizing_t *s
) {
    memset(s, 0, sizeof(*s));
    uint32_t n_bits = bits - 1u;
    s->d_tree = (bits <= 24u) ? 4u : 5u;
    s->W_block = 1ULL;
    for (uint32_t r = 0u; r < s->d_tree; ++r) s->W_block *= 3ULL;

    uint32_t sb_2p = 0u, fp_2p = 0u, seg_2p = 0u;
    choose_filter_geometry(bits, &sb_2p, &fp_2p, &seg_2p);
    double c_B = 17.0 / 6.0 + 0.8;
    double c_G = 3.0 + 0.8;
    double sqrt_N = ldexp(1.0, (int)(n_bits / 2u)) * ((n_bits & 1u) ? sqrt(2.0) : 1.0);

    double opt_L_2p_d = ceil(sqrt(c_G / (4.0 * c_B)) * sqrt_N);
    uint64_t opt_L_2p = (opt_L_2p_d < (double)s->W_block) ? s->W_block : (uint64_t)opt_L_2p_d;
    uint64_t opt_blocks_2p = (opt_L_2p + s->W_block - 1ULL) / s->W_block;
    uint64_t opt_bytes_2p = compute_2pass_filter_bytes(bits, opt_blocks_2p * s->W_block, sb_2p);

    bool use_stream = force_streaming;
    if (!use_stream && bits >= 53u && max_ram_mb > 0ULL) {
        double max_bytes = (double)max_ram_mb * 1024.0 * 1024.0;
        if ((double)opt_bytes_2p > max_bytes) {
            double N_d = sqrt_N * sqrt_N;
            double cap_L_2p = floor(max_bytes / 5.30);
            if (cap_L_2p < (double)s->W_block) cap_L_2p = (double)s->W_block;
            double L_2p_d = ((double)opt_L_2p < cap_L_2p) ? (double)opt_L_2p : cap_L_2p;
            double cost_2p = L_2p_d * c_B + 0.50 * (N_d / (2.0 * L_2p_d)) * c_G;

            double opt_L_st = ceil(sqrt((0.75 * c_G) / (4.0 * c_B)) * sqrt_N);
            double cap_L_st = floor(max_bytes / 2.10);
            if (cap_L_st < (double)s->W_block) cap_L_st = (double)s->W_block;
            double L_st_d = (opt_L_st < cap_L_st) ? opt_L_st : cap_L_st;
            double cost_st = 2.00 * L_st_d * c_B + 0.75 * (N_d / (2.0 * L_st_d)) * c_G;

            use_stream = (cost_st < cost_2p);
        }
    }

    s->use_streaming = use_stream;
    s->c_B_unit      = c_B;
    s->c_G           = c_G;

    if (use_stream) {
        s->slot_bytes = 2u;
        s->fp_bits    = 16u;
        s->seg_bits   = 8u;
        s->baby_mult  = 2.00;
        s->giant_mult = 0.75;
    } else {
        s->slot_bytes = sb_2p;
        s->fp_bits    = fp_2p;
        s->seg_bits   = seg_2p;
        s->baby_mult  = 1.00;
        s->giant_mult = 0.50;
    }

    double target_L_d = ceil(sqrt((s->giant_mult * c_G) / (2.0 * s->baby_mult * c_B)) * sqrt_N);
    uint64_t target_L = (target_L_d < (double)s->W_block) ? s->W_block : (uint64_t)target_L_d;

    if (max_ram_mb > 0ULL) {
        double max_bytes = (double)max_ram_mb * 1024.0 * 1024.0;
        double est_bpb = use_stream ? 2.10 : ((bits >= 53u) ? 5.30 : (1.3334 * (double)s->slot_bytes));
        uint64_t cap_L = (uint64_t)floor(max_bytes / est_bpb);
        if (cap_L < s->W_block) cap_L = s->W_block;
        if (target_L > cap_L) target_L = cap_L;
    }

    s->n_blocks = (target_L + s->W_block - 1ULL) / s->W_block;
    if (s->n_blocks < 1ULL) s->n_blocks = 1ULL;
    if (max_ram_mb > 0ULL && s->n_blocks > 1ULL) {
        double max_bytes = (double)max_ram_mb * 1024.0 * 1024.0;
        while (s->n_blocks > 1ULL) {
            uint64_t cand_L = s->n_blocks * s->W_block;
            uint64_t cand_bytes = use_stream
                ? compute_stream_filter_bytes(cand_L)
                : compute_2pass_filter_bytes(bits, cand_L, s->slot_bytes);
            if ((double)cand_bytes <= max_bytes) break;
            s->n_blocks--;
        }
    }
    s->L = s->n_blocks * s->W_block;
    s->filter_bytes = use_stream
        ? compute_stream_filter_bytes(s->L)
        : compute_2pass_filter_bytes(bits, s->L, s->slot_bytes);

    uint32_t max_segs = 1u << s->seg_bits;
    s->n_segments = (s->n_blocks < (uint64_t)max_segs) ? (uint32_t)s->n_blocks : max_segs;
    if (s->n_segments < 1u) s->n_segments = 1u;
}

static BSGS_NOINLINE bool bsgs_solve_streaming(
    bsgs_ctx_t *ctx,
    uint32_t n_threads,
    double t_total0,
    const bsgs_config_t *cfg,
    bsgs_result_t *out
);

static BSGS_NOINLINE bool bsgs_solve_cuckoo40(
    bsgs_ctx_t *ctx,
    uint32_t n_threads,
    double t_total0,
    const bsgs_config_t *cfg,
    bsgs_result_t *out
);

bool bsgs_plan(const bsgs_config_t *cfg, bsgs_plan_t *out) {
    if (!cfg || !out) return false;
    memset(out, 0, sizeof(*out));
    if (cfg->bits > BSGS_MAX_BITS) {
        snprintf(out->error_msg, sizeof(out->error_msg),
                 "interval bit-width b=%u exceeds BSGS limit (%u). "
                 "For b > %u (e.g. Puzzle #75..#140), use btcroo-native (Design XIII Kangaroo).",
                 cfg->bits, BSGS_MAX_BITS, BSGS_MAX_BITS);
        return false;
    }
    if (cfg->bits < BSGS_MIN_BITS) {
        snprintf(out->error_msg, sizeof(out->error_msg),
                 "interval bit-width b=%u is below minimum supported width (%u).",
                 cfg->bits, BSGS_MIN_BITS);
        return false;
    }

    uint32_t n_bits = cfg->bits - 1u;
    bsgs_sizing_t sz;
    bsgs_compute_sizing(cfg->bits, cfg->max_ram_mb, cfg->force_streaming, &sz);

    uint64_t L = sz.L;
    uint64_t approx_S = 2ULL * L + 1ULL;
    bsgs_u128_t N128 = u128_pow2(n_bits);
    bsgs_u128_t one128 = { 1ULL, 0ULL };
    bsgs_u128_t max_off = u128_sub(N128, one128);
    bsgs_u128_t twoL128 = { 2ULL * L, 0ULL };
    uint64_t j_max = 0ULL;
    if (u128_cmp(max_off, twoL128) > 0) {
        bsgs_u128_t rem_span = u128_sub(max_off, twoL128);
        j_max = u128_ceil_div_u64(rem_span, approx_S);
    }
    uint64_t max_giants = j_max + 1ULL;
    double exp_giants = sz.giant_mult * (double)max_giants;

    out->bits                   = cfg->bits;
    out->d_tree                 = sz.d_tree;
    out->slot_bits              = sz.slot_bytes * 8u;
    out->n_segments             = sz.n_segments;
    out->baby_L                 = L;
    out->giant_stride_S         = approx_S;
    out->max_giants             = max_giants;
    out->filter_bytes           = sz.filter_bytes;
    out->bytes_per_baby         = (double)sz.filter_bytes / (double)L;
    out->baby_m_equiv_per_pt    = sz.baby_mult * sz.c_B_unit;
    out->giant_m_equiv_per_step = sz.c_G;
    out->expected_ops           = sz.baby_mult * (double)L + exp_giants;
    out->expected_m_equiv       = sz.baby_mult * (double)L * sz.c_B_unit + exp_giants * sz.c_G;
    return true;
}

bool bsgs_solve(const bsgs_config_t *cfg, bsgs_result_t *out) {
    if (!cfg || !out) return false;
    memset(out, 0, sizeof(*out));
    double t_total0 = bsgs_now_ms();

    if (cfg->bits > BSGS_MAX_BITS) {
        snprintf(out->error_msg, sizeof(out->error_msg),
                 "interval bit-width b=%u exceeds BSGS limit (%u). "
                 "For b > %u (e.g. Puzzle #75..#140), use btcroo-native (Design XIII Kangaroo).",
                 cfg->bits, BSGS_MAX_BITS, BSGS_MAX_BITS);
        return false;
    }
    if (cfg->bits < BSGS_MIN_BITS) {
        snprintf(out->error_msg, sizeof(out->error_msg),
                 "interval bit-width b=%u is below minimum supported width (%u).",
                 cfg->bits, BSGS_MIN_BITS);
        return false;
    }

    bsgs_ctx_t ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.bits = cfg->bits;
    kng_secp_gen_g(&ctx.G);
    if (!kng_decompress_pubkey(&ctx.Q, cfg->pubkey_hex)) {
        snprintf(out->error_msg, sizeof(out->error_msg),
                 "invalid compressed secp256k1 pubkey hex (expected 66 hex chars starting with 02/03)");
        return false;
    }

    uint32_t n_bits = cfg->bits - 1u;
    u256_set_pow2(&ctx.width_N, n_bits);
    if (cfg->has_start) {
        ctx.start_key = cfg->start_key;
    } else {
        u256_set_pow2(&ctx.start_key, n_bits);
    }

    bsgs_sizing_t sz;
    bsgs_compute_sizing(cfg->bits, cfg->max_ram_mb, cfg->force_streaming, &sz);

    ctx.d_tree = sz.d_tree;
    ctx.pow3[0] = 1LL;
    for (uint32_t r = 1u; r <= ctx.d_tree; ++r) {
        ctx.pow3[r] = ctx.pow3[r - 1u] * 3LL;
    }
    ctx.W_block    = (int64_t)sz.W_block;
    ctx.half_blk   = (ctx.W_block - 1LL) / 2LL;
    ctx.n_blocks   = sz.n_blocks;
    ctx.L          = sz.L;
    ctx.n_segments = sz.n_segments;

    /* Find largest 6th-power giant stride S <= 2*L + 1 so both:
     *   - giant steps run at exact 3M + 1S = 3.8000 M-equiv/step
     *   - baby trees run directly on isomorphic E' : w^2 = z^3 + 7*gamma^{-3} at 3.6333 M-equiv/pt */
    uint64_t max_S = 2ULL * ctx.L + 1ULL;
    if (!bsgs_cubic_stride_find(&ctx.stride, max_S, true)) {
        snprintf(out->error_msg, sizeof(out->error_msg),
                 "failed to find 6th-power cubic-rescaled giant stride near S=%llu",
                 (unsigned long long)max_S);
        return false;
    }

    /* Exact giant step count covering [start, start + N - 1] with zero gaps */
    bsgs_u128_t N128 = u128_pow2(n_bits);
    bsgs_u128_t one128 = { 1ULL, 0ULL };
    bsgs_u128_t max_off = u128_sub(N128, one128);
    bsgs_u128_t twoL128 = { 2ULL * ctx.L, 0ULL };
    uint64_t j_max = 0ULL;
    if (u128_cmp(max_off, twoL128) > 0) {
        bsgs_u128_t rem_span = u128_sub(max_off, twoL128);
        j_max = u128_ceil_div_u64(rem_span, ctx.stride.stride_S);
    }
    ctx.n_giant = j_max + 1ULL;

    bool use_cuckoo40 = (!sz.use_streaming && cfg->bits >= 53u && ctx.L >= 131072ULL);

    /* Allocate compact segmented fingerprint filter (unless streaming or 40-bit Cuckoo handles it) */
    if (!sz.use_streaming && !use_cuckoo40) {
        if (!bsgs_seg_filter_init(&ctx.filter, ctx.L, cfg->bits, ctx.n_segments)) {
            snprintf(out->error_msg, sizeof(out->error_msg),
                     "out of memory allocating %.2f MiB segmented fingerprint filter for L=%llu babies",
                     ((double)sz.filter_bytes) / (1024.0 * 1024.0),
                     (unsigned long long)ctx.L);
            return false;
        }
    }

    /* Precompute native 64-bit stride constants & rescaled ternary steps phi(3^r * G) */
    ctx.stride64.J         = aff64_from_kng(&ctx.stride.J);
    ctx.stride64.inv_gamma = fe64_from_fe256(&ctx.stride.inv_gamma);
    ctx.stride64.a_tilde   = fe64_from_fe256(&ctx.stride.a_tilde);
    ctx.stride64.C_tilde   = fe64_from_fe256(&ctx.stride.C_tilde);
    ctx.stride64.D_tilde   = fe64_from_fe256(&ctx.stride.D_tilde);
    const fe64_t inv_gamma64  = ctx.stride64.inv_gamma;
    const fe64_t inv_sigma364 = fe64_from_fe256(&ctx.stride.inv_sigma3);

    /* Precompute shared doubling tables and segment boundaries & roots in batched Jacobian ops */
    build_pow64_table(ctx.j_pow64, ctx.stride64.J);
    ctx.seg_blk_start  = (uint64_t *)malloc((size_t)ctx.n_segments * sizeof(uint64_t));
    ctx.seg_blk_end    = (uint64_t *)malloc((size_t)ctx.n_segments * sizeof(uint64_t));
    ctx.seg_roots_zw64 = (aff64_t *)malloc((size_t)ctx.n_segments * sizeof(aff64_t));
    if (!ctx.seg_blk_start || !ctx.seg_blk_end || !ctx.seg_roots_zw64) {
        free(ctx.seg_blk_start);
        free(ctx.seg_blk_end);
        free(ctx.seg_roots_zw64);
        bsgs_seg_filter_free(&ctx.filter);
        snprintf(out->error_msg, sizeof(out->error_msg), "out of memory allocating segment table");
        return false;
    }

    {
        aff64_t g_pow[64];
        build_pow64_table(g_pow, aff64_from_kng(&ctx.G));

        const uint64_t blk_q = ctx.n_blocks / (uint64_t)ctx.n_segments;
        jac64_t inf_jac = { fe64_zero(), fe64_zero(), fe64_one(), 1u };
        jac64_t pre_jacs[BSGS_MAX_TREE_DEPTH + 4u];
        aff64_t pre_affs[BSGS_MAX_TREE_DEPTH + 4u];
        const size_t idx_block = (size_t)ctx.d_tree;
        const size_t idx_base0 = (size_t)ctx.d_tree + 1u;
        const size_t idx_step0 = (size_t)ctx.d_tree + 2u;
        const size_t idx_step1 = (size_t)ctx.d_tree + 3u;

        for (uint32_t r = 0u; r < ctx.d_tree; ++r) {
            pre_jacs[r] = jac64_add_u64_pow(inf_jac, g_pow, (uint64_t)ctx.pow3[r]);
        }
        pre_jacs[idx_block] = jac64_add_u64_pow(inf_jac, g_pow, (uint64_t)ctx.W_block);
        pre_jacs[idx_base0] = jac64_add_u64_pow(inf_jac, g_pow, 1ULL + (uint64_t)ctx.half_blk);
        pre_jacs[idx_step0] = (blk_q > 0ULL)
            ? jac64_add_u64_pow(inf_jac, g_pow, blk_q * (uint64_t)ctx.W_block)
            : inf_jac;
        pre_jacs[idx_step1] = jac64_add_u64_pow(inf_jac, g_pow, (blk_q + 1ULL) * (uint64_t)ctx.W_block);
        batch_jac64_to_aff64(pre_affs, pre_jacs, (size_t)ctx.d_tree + 4u);

        for (uint32_t r = 0u; r < ctx.d_tree; ++r) {
            ctx.steps_zw64[r] = rescale_aff64_to_zw64(pre_affs[r], inv_gamma64, inv_sigma364);
        }
        ctx.block_step_zw64 = rescale_aff64_to_zw64(pre_affs[idx_block], inv_gamma64, inv_sigma364);

        jac64_t bjac[BSGS_BABY_CHUNK];
        aff64_t baff[BSGS_BABY_CHUNK];
        bjac[0].x   = ctx.block_step_zw64.x;
        bjac[0].y   = ctx.block_step_zw64.y;
        bjac[0].z   = fe64_one();
        bjac[0].inf = ctx.block_step_zw64.inf;
        for (uint32_t k = 1u; k < BSGS_BABY_CHUNK; ++k) {
            bjac[k] = jac64_madd(bjac[k - 1u], ctx.block_step_zw64);
        }
        batch_jac64_to_aff64(baff, bjac, BSGS_BABY_CHUNK);
        for (uint32_t k = 0u; k < BSGS_BABY_CHUNK; ++k) {
            ctx.block_mult_zw64[k] = baff[k];
        }

        jac64_t *sjac = (jac64_t *)malloc((size_t)ctx.n_segments * sizeof(jac64_t));
        aff64_t *saff = (aff64_t *)malloc((size_t)ctx.n_segments * sizeof(aff64_t));
        if (!sjac || !saff) {
            free(sjac); free(saff);
            free(ctx.seg_blk_start); free(ctx.seg_blk_end); free(ctx.seg_roots_zw64);
            bsgs_seg_filter_free(&ctx.filter);
            snprintf(out->error_msg, sizeof(out->error_msg), "out of memory computing segment roots");
            return false;
        }
        jac64_t s_cur = inf_jac;
        if (!pre_affs[idx_base0].inf) {
            s_cur.x = pre_affs[idx_base0].x;
            s_cur.y = pre_affs[idx_base0].y;
            s_cur.inf = 0u;
        }
        for (uint32_t s = 0u; s < ctx.n_segments; ++s) {
            ctx.seg_blk_start[s] = ((uint64_t)s * ctx.n_blocks) / (uint64_t)ctx.n_segments;
            ctx.seg_blk_end[s]   = ((uint64_t)(s + 1u) * ctx.n_blocks) / (uint64_t)ctx.n_segments;
            if (s > 0u) {
                uint64_t delta = ctx.seg_blk_start[s] - ctx.seg_blk_start[s - 1u];
                if (delta == blk_q) {
                    if (blk_q > 0ULL) s_cur = jac64_madd(s_cur, pre_affs[idx_step0]);
                } else {
                    s_cur = jac64_madd(s_cur, pre_affs[idx_step1]);
                }
            }
            sjac[s] = s_cur;
        }
        batch_jac64_to_aff64(saff, sjac, (size_t)ctx.n_segments);
        for (uint32_t s = 0u; s < ctx.n_segments; ++s) {
            ctx.seg_roots_zw64[s] = rescale_aff64_to_zw64(saff[s], inv_gamma64, inv_sigma364);
        }
        free(sjac);
        free(saff);
    }

    /* Compute P_base = (start_key + L) * G - Q */
    {
        kng_fe256_t start_plus_L;
        bsgs_u128_t l128 = { ctx.L, 0ULL };
        u256_add_u128(&start_plus_L, &ctx.start_key, l128);
        kng_affine_t p_start, neg_Q;
        kng_scalar_mul_u256(&p_start, &start_plus_L, &ctx.G);
        neg_Q = ctx.Q;
        kng_fe_neg(&neg_Q.y, &neg_Q.y);
        kng_affine_add(&ctx.P_base, &p_start, &neg_Q);
    }

    /* Choose thread count */
    uint32_t n_threads = (cfg->threads > 0u) ? cfg->threads : bsgs_detect_cpus();
    if (cfg->bits <= 24u) n_threads = 1u;
    if (n_threads > ctx.n_segments) n_threads = ctx.n_segments;
    if (n_threads > 256u) n_threads = 256u;
    if (n_threads < 1u) n_threads = 1u;
#if defined(_WIN32)
    n_threads = 1u;
#endif
    ctx.n_threads = n_threads;

    BSGS_ATOMIC_INIT(&ctx.found, 0);
    BSGS_ATOMIC_INIT(&ctx.total_baby_pts, 0ULL);
    BSGS_ATOMIC_INIT(&ctx.total_giant_steps, 0ULL);
    BSGS_ATOMIC_INIT(&ctx.total_filter_hits, 0ULL);
    BSGS_ATOMIC_INIT(&ctx.total_rescan_pts, 0ULL);
    BSGS_ATOMIC_INIT(&ctx.next_baby_seg, 0ULL);
    for (uint32_t t = 0u; t < 256u; ++t) {
        BSGS_ATOMIC_INIT(&ctx.giant_slice_next[t], 0ULL);
    }
    BSGS_ATOMIC_INIT(&ctx.next_rescan_seg, 0ULL);

    if (sz.use_streaming) {
        return bsgs_solve_streaming(&ctx, n_threads, t_total0, cfg, out);
    }
    if (use_cuckoo40) {
        return bsgs_solve_cuckoo40(&ctx, n_threads, t_total0, cfg, out);
    }

#if !defined(_WIN32)
    for (uint32_t sh = 0u; sh < ctx.filter.n_shards; ++sh) {
        pthread_mutex_init(&ctx.shard_mu[sh], NULL);
    }
    pthread_mutex_init(&ctx.result_mu, NULL);
    pthread_mutex_init(&ctx.barrier_mu, NULL);
    pthread_cond_init(&ctx.barrier_cv, NULL);
#endif

    uint32_t g_threads = n_threads;
    if ((uint64_t)g_threads > ctx.n_giant) g_threads = (uint32_t)ctx.n_giant;
    if (g_threads < 1u) g_threads = 1u;
    ctx.g_threads = g_threads;

    /* -------------------- Pass 1 + Pass 2: Single Thread-Pool Spawn -------------------- */
    double t_baby0 = bsgs_now_ms();
    double t_baby1 = t_baby0;
    double t_giant0 = t_baby0;
    if (n_threads == 1u) {
        bsgs_worker_arg_t arg = { &ctx, 0u };
        baby_worker_fn(&arg);
        t_baby1 = bsgs_now_ms();
        ctx.filter.inserted = (uint64_t)BSGS_ATOMIC_LOAD(&ctx.total_baby_pts);
        t_giant0 = t_baby1;
        ctx.n_threads = g_threads;
        giant_worker_fn(&arg);
    } else {
#if !defined(_WIN32)
        pthread_t *ths = (pthread_t *)malloc((size_t)n_threads * sizeof(pthread_t));
        bsgs_worker_arg_t *args = (bsgs_worker_arg_t *)malloc((size_t)n_threads * sizeof(bsgs_worker_arg_t));
        if (ths && args) {
            ctx.barrier_cnt   = 0u;
            ctx.barrier_gen   = 0u;
            ctx.barrier_total = n_threads;
            for (uint32_t t = 0u; t < n_threads; ++t) {
                args[t].ctx = &ctx;
                args[t].tid = t;
                pthread_create(&ths[t], NULL, unified_worker_fn, &args[t]);
            }
            for (uint32_t t = 0u; t < n_threads; ++t) {
                pthread_join(ths[t], NULL);
            }
            t_baby1  = ctx.t_baby1;
            t_giant0 = t_baby1;
        } else {
            ctx.n_threads = 1u;
            ctx.g_threads = 1u;
            bsgs_worker_arg_t arg = { &ctx, 0u };
            baby_worker_fn(&arg);
            t_baby1 = bsgs_now_ms();
            ctx.filter.inserted = (uint64_t)BSGS_ATOMIC_LOAD(&ctx.total_baby_pts);
            t_giant0 = t_baby1;
            giant_worker_fn(&arg);
        }
        free(ths);
        free(args);
#endif
    }
    double t_giant1 = bsgs_now_ms();

#if !defined(_WIN32)
    for (uint32_t sh = 0u; sh < ctx.filter.n_shards; ++sh) {
        pthread_mutex_destroy(&ctx.shard_mu[sh]);
    }
    pthread_mutex_destroy(&ctx.result_mu);
    pthread_mutex_destroy(&ctx.barrier_mu);
    pthread_cond_destroy(&ctx.barrier_cv);
#endif

    out->solved                 = ctx.solved;
    out->privkey                = ctx.privkey;
    if (ctx.solved) {
        bsgs_u256_to_compact_hex(out->privkey_hex, &ctx.privkey);
    }
    out->bits                   = cfg->bits;
    out->threads_used           = n_threads;
    out->d_tree                 = ctx.d_tree;
    out->slot_bits              = ctx.filter.slot_bytes * 8u;
    out->n_segments             = ctx.n_segments;
    out->baby_L                 = ctx.L;
    out->giant_stride_S         = ctx.stride.stride_S;
    out->max_giants             = ctx.n_giant;
    out->baby_points            = (uint64_t)BSGS_ATOMIC_LOAD(&ctx.total_baby_pts);
    out->giant_steps            = (uint64_t)BSGS_ATOMIC_LOAD(&ctx.total_giant_steps);
    out->filter_hits            = (uint64_t)BSGS_ATOMIC_LOAD(&ctx.total_filter_hits);
    out->rescan_points          = (uint64_t)BSGS_ATOMIC_LOAD(&ctx.total_rescan_pts);
    out->filter_bytes           = (uint64_t)ctx.filter.n_slots * (uint64_t)ctx.filter.slot_bytes;
    out->bytes_per_baby         = (ctx.L > 0ULL) ? ((double)out->filter_bytes / (double)ctx.L) : 0.0;
    out->baby_ms                = t_baby1 - t_baby0;
    out->giant_ms               = t_giant1 - t_giant0;
    out->total_ms               = bsgs_now_ms() - t_total0;
    out->baby_m_equiv_per_pt    = 17.0 / 6.0 + 0.8; /* 3.6333 M-equiv/pt asymptotic */
    out->giant_m_equiv_per_step = 3.0 + 0.8;        /* 3.8000 M-equiv/step asymptotic */

    free(ctx.seg_blk_start);
    free(ctx.seg_blk_end);
    free(ctx.seg_roots_zw64);
    bsgs_seg_filter_free(&ctx.filter);

    if (!out->solved) {
        snprintf(out->error_msg, sizeof(out->error_msg),
                 "target key not found in interval (exhausted %llu giant steps x +-L=%llu)",
                 (unsigned long long)out->max_giants, (unsigned long long)out->baby_L);
    }
    return out->solved;
}

/* ============================================================================
 * Cold 2-Epoch Streaming 16-Bit 2-Choice Cuckoo Mode (b >= 53 w/ Tight RAM Cap)
 * Placed at bottom of TU & marked noinline to keep b <= 52 hot code untouched.
 * ============================================================================ */

typedef struct bsgs_cuckoo_s {
    bsgs_cuckoo_bucket_t *buckets;
    size_t                total_buckets;
    size_t                shard_buckets;
    uint32_t              n_shards;
    uint32_t              shard_mask;
    uint64_t             *stash_sigs;
    size_t                stash_len;
    size_t                stash_cap;
} bsgs_cuckoo_t;

typedef struct {
    size_t   b1;
    size_t   b2;
    uint64_t sig64;
    uint16_t fp;
} bsgs_cuckoo_ins_t;

typedef struct {
    uint64_t sig64; /* 0 = empty */
    uint64_t giant_j;
} bsgs_hit_entry_t;

typedef struct bsgs_hit_buf_s {
    bsgs_hit_entry_t *entries;
    size_t            count;
    size_t            cap;
} bsgs_hit_buf_t;

typedef struct bsgs_hit_table_s {
    bsgs_hit_entry_t *entries;
    size_t            cap_mask;
    uint64_t         *bitset;
    size_t            bitset_mask;
    size_t            count;
} bsgs_hit_table_t;

static inline uint64_t fe64_sig64(fe64_t z) {
    uint64_t h = bsgs_mix64(z.v[0] ^ 0x9E3779B97F4A7C15ULL);
    h = bsgs_mix64(h ^ z.v[1]);
    h = bsgs_mix64(h ^ z.v[2]);
    h = bsgs_mix64(h ^ z.v[3]);
    return (h == 0ULL) ? 1ULL : h;
}

static BSGS_NOINLINE bool cuckoo_init(bsgs_cuckoo_t *c, uint64_t expected_items) {
    memset(c, 0, sizeof(*c));
    uint32_t n_shards = 1u;
    size_t bps = 2u;
    uint64_t total = compute_cuckoo_buckets(expected_items, &n_shards, &bps);
    if (total > (uint64_t)(SIZE_MAX / sizeof(bsgs_cuckoo_bucket_t))) return false;
    c->buckets = (bsgs_cuckoo_bucket_t *)calloc((size_t)total, sizeof(bsgs_cuckoo_bucket_t));
    if (!c->buckets) return false;
    c->total_buckets = (size_t)total;
    c->shard_buckets = bps;
    c->n_shards      = n_shards;
    c->shard_mask    = n_shards - 1u;
    return true;
}

static BSGS_NOINLINE void cuckoo_free(bsgs_cuckoo_t *c) {
    if (!c) return;
    free(c->buckets);
    free(c->stash_sigs);
    memset(c, 0, sizeof(*c));
}

static inline size_t cuckoo_partner_local(size_t b_local, size_t shard_buckets, uint16_t fp) {
    uint64_t half = (uint64_t)(shard_buckets >> 1);
    uint64_t fmix = (uint64_t)fp * 0x9E3779B185EBCA87ULL;
    uint64_t off  = (bsgs_mulhi64(fmix, half) << 1) | 1ULL;
    return (off >= (uint64_t)b_local)
        ? (size_t)(off - (uint64_t)b_local)
        : (shard_buckets + (size_t)off - b_local);
}

static inline void cuckoo_hash_fe64(
    const bsgs_cuckoo_t *c,
    fe64_t z,
    size_t *out_shard,
    size_t *out_b1,
    size_t *out_b2,
    uint16_t *out_fp,
    uint64_t *out_sig64
) {
    uint64_t sig    = fe64_sig64(z);
    uint64_t h_fp   = bsgs_mix64(sig ^ 0xBF58476D1CE4E5B9ULL);
    uint16_t fp     = (uint16_t)(h_fp & 0xFFFFu);
    if (fp == 0u) fp = 1u;
    size_t shard    = (size_t)((h_fp >> 58) & (uint64_t)c->shard_mask);
    uint64_t h_slot = bsgs_mix64(sig ^ 0x94D049BB133111EBULL);
    size_t b1_loc   = (size_t)bsgs_mulhi64(h_slot, (uint64_t)c->shard_buckets);
    size_t b2_loc   = cuckoo_partner_local(b1_loc, c->shard_buckets, fp);
    size_t base     = shard * c->shard_buckets;
    *out_shard = shard;
    *out_b1    = base + b1_loc;
    *out_b2    = base + b2_loc;
    *out_fp    = fp;
    if (out_sig64) *out_sig64 = sig;
}

static inline bool cuckoo_word_has_fp(uint64_t w, uint16_t fp) {
    uint64_t b = (uint64_t)fp * 0x0001000100010001ULL;
    uint64_t x = w ^ b;
    return (((x - 0x0001000100010001ULL) & ~x) & 0x8000800080008000ULL) != 0ULL;
}

static inline bool cuckoo_bucket_has_fp(const bsgs_cuckoo_bucket_t *b, uint16_t fp) {
    uint64_t w0 = 0ULL, w1 = 0ULL;
    memcpy(&w0, &b->slots[0], 8);
    memcpy(&w1, &b->slots[4], 8);
    return cuckoo_word_has_fp(w0, fp) || cuckoo_word_has_fp(w1, fp);
}

static inline bool cuckoo_bucket_try_append(bsgs_cuckoo_bucket_t *b, uint16_t fp) {
    for (uint32_t i = 0u; i < BSGS_CUCKOO_BUCKET_SLOTS; ++i) {
        if (b->slots[i] == 0u) {
            b->slots[i] = fp;
            return true;
        }
    }
    return false;
}

static bool cuckoo_insert_sharded(
    bsgs_cuckoo_t *c,
    size_t shard,
    size_t b1,
    size_t b2,
    uint16_t fp
) {
    if (cuckoo_bucket_has_fp(&c->buckets[b1], fp) ||
        cuckoo_bucket_has_fp(&c->buckets[b2], fp)) {
        return true;
    }
    if (cuckoo_bucket_try_append(&c->buckets[b1], fp)) return true;
    if (cuckoo_bucket_try_append(&c->buckets[b2], fp)) return true;

    const size_t base = shard * c->shard_buckets;
    size_t cur_b = (fp & 1u) ? b2 : b1;
    uint16_t cur_fp = fp;
    for (uint32_t k = 0u; k < BSGS_CUCKOO_MAX_KICKS; ++k) {
        uint32_t victim_idx = (k * 3u + (uint32_t)cur_fp) & (BSGS_CUCKOO_BUCKET_SLOTS - 1u);
        uint16_t ev = c->buckets[cur_b].slots[victim_idx];
        c->buckets[cur_b].slots[victim_idx] = cur_fp;
        cur_fp = ev;
        size_t next_loc = cuckoo_partner_local(cur_b - base, c->shard_buckets, cur_fp);
        cur_b = base + next_loc;
        if (cuckoo_bucket_try_append(&c->buckets[cur_b], cur_fp)) {
            return true;
        }
    }
    return false;
}

static void cuckoo_push_stash(bsgs_ctx_t *ctx, uint64_t sig64) {
#if !defined(_WIN32)
    if (ctx->n_threads > 1u) pthread_mutex_lock(&ctx->result_mu);
#endif
    bsgs_cuckoo_t *c = ctx->cuckoo;
    if (c->stash_len == c->stash_cap) {
        size_t ncap = (c->stash_cap == 0u) ? 64u : (c->stash_cap * 2u);
        uint64_t *np = (uint64_t *)realloc(c->stash_sigs, ncap * sizeof(uint64_t));
        if (np) {
            c->stash_sigs = np;
            c->stash_cap  = ncap;
        }
    }
    if (c->stash_len < c->stash_cap) {
        c->stash_sigs[c->stash_len++] = sig64;
    }
#if !defined(_WIN32)
    if (ctx->n_threads > 1u) pthread_mutex_unlock(&ctx->result_mu);
#endif
}

static inline bool cuckoo_query_prehashed(
    const bsgs_cuckoo_t *c,
    size_t b1,
    size_t b2,
    uint16_t fp,
    uint64_t sig64
) {
    if (cuckoo_bucket_has_fp(&c->buckets[b1], fp) ||
        cuckoo_bucket_has_fp(&c->buckets[b2], fp)) {
        return true;
    }
    for (size_t i = 0u; i < c->stash_len; ++i) {
        if (c->stash_sigs[i] == sig64) return true;
    }
    return false;
}

static inline void hit_buf_push(bsgs_hit_buf_t *hb, uint64_t sig64, uint64_t giant_j) {
    if (hb->count == hb->cap) {
        size_t ncap = (hb->cap == 0u) ? 1024u : (hb->cap * 2u);
        bsgs_hit_entry_t *np = (bsgs_hit_entry_t *)realloc(hb->entries, ncap * sizeof(bsgs_hit_entry_t));
        if (!np) return;
        hb->entries = np;
        hb->cap = ncap;
    }
    hb->entries[hb->count].sig64   = sig64;
    hb->entries[hb->count].giant_j = giant_j;
    hb->count++;
}

static BSGS_NOINLINE bool hit_table_init(bsgs_hit_table_t *ht, size_t total_hits) {
    memset(ht, 0, sizeof(*ht));
    size_t min_cap = (total_hits * 3u) / 2u + 16u;
    size_t cap = 64u;
    while (cap < min_cap) cap <<= 1;

    size_t min_bits = total_hits * 16u;
    size_t n_bits = 4096u;
    while (n_bits < min_bits && n_bits < (1ULL << 27)) n_bits <<= 1;

    ht->entries = (bsgs_hit_entry_t *)calloc(cap, sizeof(bsgs_hit_entry_t));
    ht->bitset  = (uint64_t *)calloc(n_bits >> 6, sizeof(uint64_t));
    if (!ht->entries || !ht->bitset) {
        free(ht->entries);
        free(ht->bitset);
        memset(ht, 0, sizeof(*ht));
        return false;
    }
    ht->cap_mask    = cap - 1u;
    ht->bitset_mask = n_bits - 1u;
    ht->count       = total_hits;
    return true;
}

static BSGS_NOINLINE void hit_table_free(bsgs_hit_table_t *ht) {
    if (!ht) return;
    free(ht->entries);
    free(ht->bitset);
    memset(ht, 0, sizeof(*ht));
}

static inline void hit_table_insert(bsgs_hit_table_t *ht, bsgs_hit_entry_t e) {
    size_t bit0 = (size_t)(e.sig64 & ht->bitset_mask);
    size_t bit1 = (size_t)((e.sig64 >> 27) & ht->bitset_mask);
    ht->bitset[bit0 >> 6] |= (1ULL << (bit0 & 63u));
    ht->bitset[bit1 >> 6] |= (1ULL << (bit1 & 63u));

    size_t pos = (size_t)(e.sig64 & ht->cap_mask);
    while (ht->entries[pos].sig64 != 0ULL) {
        pos = (pos + 1u) & ht->cap_mask;
    }
    ht->entries[pos] = e;
}

typedef struct {
    bsgs_ctx_t        *ctx;
    bsgs_cuckoo_ins_t *buf;
    size_t             buf_counts[BSGS_MAX_SHARDS];
} stream_baby_cb_state_t;

static void stream_flush_shard_inserts(stream_baby_cb_state_t *st, size_t shard) {
    size_t cnt = st->buf_counts[shard];
    if (cnt == 0u) return;
    bsgs_ctx_t *ctx = st->ctx;
    bsgs_cuckoo_t *c = ctx->cuckoo;
    const size_t base_idx = shard * BSGS_SHARD_FLUSH_CAP;
    for (size_t i = 0u; i < cnt; ++i) {
        BSGS_PREFETCH_W(&c->buckets[st->buf[base_idx + i].b1]);
        BSGS_PREFETCH_W(&c->buckets[st->buf[base_idx + i].b2]);
    }
#if !defined(_WIN32)
    if (ctx->n_threads > 1u) pthread_mutex_lock(&ctx->shard_mu[shard]);
#endif
    for (size_t i = 0u; i < cnt; ++i) {
        const bsgs_cuckoo_ins_t p = st->buf[base_idx + i];
        if (!cuckoo_insert_sharded(c, shard, p.b1, p.b2, p.fp)) {
            cuckoo_push_stash(ctx, p.sig64);
        }
    }
#if !defined(_WIN32)
    if (ctx->n_threads > 1u) pthread_mutex_unlock(&ctx->shard_mu[shard]);
#endif
    st->buf_counts[shard] = 0u;
}

static bool stream_baby_cb(const kng_fe256_t *x_coord, int64_t idx, void *user) {
    (void)idx;
    stream_baby_cb_state_t *st = (stream_baby_cb_state_t *)user;
    bsgs_ctx_t *ctx = st->ctx;
    size_t shard = 0u, b1 = 0u, b2 = 0u;
    uint16_t fp = 0u;
    uint64_t sig64 = 0ULL;
    cuckoo_hash_fe64(ctx->cuckoo, fe64_from_fe256(x_coord), &shard, &b1, &b2, &fp, &sig64);
    if (ctx->n_threads == 1u) {
        if (!cuckoo_insert_sharded(ctx->cuckoo, shard, b1, b2, fp)) {
            cuckoo_push_stash(ctx, sig64);
        }
        return false;
    }
    size_t cnt = st->buf_counts[shard];
    size_t slot = shard * BSGS_SHARD_FLUSH_CAP + cnt;
    st->buf[slot].b1    = b1;
    st->buf[slot].b2    = b2;
    st->buf[slot].fp    = fp;
    st->buf[slot].sig64 = sig64;
    cnt++;
    st->buf_counts[shard] = cnt;
    if (cnt == BSGS_SHARD_FLUSH_CAP) {
        stream_flush_shard_inserts(st, shard);
    }
    return false;
}

static void kng_steps_from_ctx(kng_affine_t steps_kng[BSGS_MAX_TREE_DEPTH], const bsgs_ctx_t *ctx) {
    for (uint32_t r = 0u; r < ctx->d_tree; ++r) {
        steps_kng[r].inf = ctx->steps_zw64[r].inf;
        fe64_to_fe256(&steps_kng[r].x, ctx->steps_zw64[r].x);
        fe64_to_fe256(&steps_kng[r].y, ctx->steps_zw64[r].y);
    }
}

static BSGS_NOINLINE void *stream_baby_worker_fn(void *arg_ptr) {
    bsgs_worker_arg_t *arg = (bsgs_worker_arg_t *)arg_ptr;
    bsgs_ctx_t *ctx = arg->ctx;
    (void)arg->tid;

    size_t max_nodes = (size_t)BSGS_BABY_CHUNK * (size_t)ctx->W_block;
    size_t pbuf_cap  = (size_t)ctx->cuckoo->n_shards * (size_t)BSGS_SHARD_FLUSH_CAP;
    tree_node64_t *r64 = (tree_node64_t *)malloc(BSGS_BABY_CHUNK * sizeof(tree_node64_t));
    bsgs_tree_node_t *rk = (bsgs_tree_node_t *)malloc(BSGS_BABY_CHUNK * sizeof(bsgs_tree_node_t));
    fe64_t *dx_buf   = (fe64_t *)malloc(max_nodes * sizeof(fe64_t));
    fe64_t *inv_buf  = (fe64_t *)malloc(max_nodes * sizeof(fe64_t));
    fe64_t *pref_buf = (fe64_t *)malloc(max_nodes * sizeof(fe64_t));
    bsgs_cuckoo_ins_t *pbuf = (bsgs_cuckoo_ins_t *)malloc(pbuf_cap * sizeof(bsgs_cuckoo_ins_t));
    if (!r64 || !rk || !dx_buf || !inv_buf || !pref_buf || !pbuf) {
        free(r64); free(rk); free(dx_buf); free(inv_buf); free(pref_buf); free(pbuf);
        return NULL;
    }

    kng_affine_t steps_kng[BSGS_MAX_TREE_DEPTH];
    kng_steps_from_ctx(steps_kng, ctx);

    stream_baby_cb_state_t cb_st;
    memset(&cb_st, 0, sizeof(cb_st));
    cb_st.ctx = ctx;
    cb_st.buf = pbuf;
    uint64_t local_pts = 0ULL;

    for (;;) {
        uint64_t s0 = BSGS_ATOMIC_ADD_U64(&ctx->next_baby_seg, 1ULL);
        if (s0 >= (uint64_t)ctx->n_segments) break;
        uint32_t s = (uint32_t)s0;
        uint64_t b_start = ctx->seg_blk_start[s];
        uint64_t b_end   = ctx->seg_blk_end[s];
        aff64_t cur_pt   = ctx->seg_roots_zw64[s];
        int64_t cur_idx  = 1LL + ctx->half_blk + (int64_t)b_start * ctx->W_block;

        uint64_t rem = b_end - b_start;
        while (rem > 0ULL) {
            size_t cnt = (rem > (uint64_t)BSGS_BABY_CHUNK) ? (size_t)BSGS_BABY_CHUNK : (size_t)rem;
            bsgs_build_chunk_roots(r64, &cur_pt, &cur_idx, cnt, ctx, dx_buf, inv_buf, pref_buf);
            for (size_t i = 0u; i < cnt; ++i) {
                rk[i].pt.inf = r64[i].pt.inf;
                fe64_to_fe256(&rk[i].pt.x, r64[i].pt.x);
                fe64_to_fe256(&rk[i].pt.y, r64[i].pt.y);
                rk[i].idx = r64[i].idx;
            }
            bsgs_ternary_expand_batch(rk, cnt, ctx->d_tree, steps_kng, ctx->pow3,
                                      NULL, NULL, NULL, NULL, NULL,
                                      stream_baby_cb, &cb_st, &local_pts);
            rem -= (uint64_t)cnt;
        }
        for (uint32_t sh = 0u; sh < ctx->cuckoo->n_shards; ++sh) {
            if (cb_st.buf_counts[sh] > 0u) stream_flush_shard_inserts(&cb_st, (size_t)sh);
        }
    }

    BSGS_ATOMIC_ADD_U64(&ctx->total_baby_pts, local_pts);
    free(r64); free(rk); free(dx_buf); free(inv_buf); free(pref_buf); free(pbuf);
    return NULL;
}

static inline void stream_probe_giant_z(
    bsgs_ctx_t *ctx,
    fe64_t z,
    uint64_t giant_j,
    bsgs_hit_buf_t *hb,
    uint64_t *io_hits
) {
    size_t shard = 0u, b1 = 0u, b2 = 0u;
    uint16_t fp = 0u;
    uint64_t sig64 = 0ULL;
    cuckoo_hash_fe64(ctx->cuckoo, z, &shard, &b1, &b2, &fp, &sig64);
    if (cuckoo_query_prehashed(ctx->cuckoo, b1, b2, fp, sig64)) {
        (*io_hits)++;
        hit_buf_push(hb, sig64, giant_j);
    }
}

static BSGS_NOINLINE void *stream_giant_worker_fn(void *arg_ptr) {
    bsgs_worker_arg_t *arg = (bsgs_worker_arg_t *)arg_ptr;
    bsgs_ctx_t *ctx = arg->ctx;
    uint32_t tid = arg->tid;

    uint64_t ep_span = ctx->epoch_end - ctx->epoch_begin;
    uint64_t j_begin = ctx->epoch_begin + ((uint64_t)tid * ep_span) / (uint64_t)ctx->n_threads;
    uint64_t j_end   = ctx->epoch_begin + ((uint64_t)(tid + 1u) * ep_span) / (uint64_t)ctx->n_threads;
    if (j_begin >= j_end) return NULL;
    uint64_t my_giants = j_end - j_begin;

    size_t B = (size_t)BSGS_GIANT_LANES;
    if (my_giants < 2ULL * (uint64_t)B) {
        B = (size_t)(my_giants / 2ULL);
        if (B < 1u) B = 1u;
    }

    uint64_t *lane_j0     = (uint64_t *)malloc(B * sizeof(uint64_t));
    uint64_t *lane_len    = (uint64_t *)malloc(B * sizeof(uint64_t));
    uint8_t  *lane_active = (uint8_t *)calloc(B, sizeof(uint8_t));
    fe64_t   *z_prev      = (fe64_t *)malloc(B * sizeof(fe64_t));
    fe64_t   *z_cur       = (fe64_t *)malloc(B * sizeof(fe64_t));
    fe64_t   *g_dx        = (fe64_t *)malloc(B * sizeof(fe64_t));
    fe64_t   *g_inv       = (fe64_t *)malloc(B * sizeof(fe64_t));
    fe64_t   *g_pref      = (fe64_t *)malloc(B * sizeof(fe64_t));
    size_t   *zero_idx    = (size_t *)malloc(B * sizeof(size_t));
    size_t   *g_b1        = (size_t *)malloc(B * sizeof(size_t));
    size_t   *g_b2        = (size_t *)malloc(B * sizeof(size_t));
    uint16_t *g_fp        = (uint16_t *)malloc(B * sizeof(uint16_t));
    uint64_t *g_sig       = (uint64_t *)malloc(B * sizeof(uint64_t));
    jac64_t  *init_jacs   = (jac64_t *)malloc(2u * B * sizeof(jac64_t));
    aff64_t  *init_affs   = (aff64_t *)malloc(2u * B * sizeof(aff64_t));

    if (!lane_j0 || !lane_len || !lane_active || !z_prev || !z_cur ||
        !g_dx || !g_inv || !g_pref || !zero_idx || !g_b1 || !g_b2 || !g_fp || !g_sig ||
        !init_jacs || !init_affs) {
        free(lane_j0); free(lane_len); free(lane_active);
        free(z_prev); free(z_cur); free(g_dx); free(g_inv); free(g_pref);
        free(zero_idx); free(g_b1); free(g_b2); free(g_fp); free(g_sig);
        free(init_jacs); free(init_affs);
        return NULL;
    }

    uint64_t max_steps = 0ULL;
    for (size_t i = 0u; i < B; ++i) {
        uint64_t a = j_begin + ((uint64_t)i * my_giants) / (uint64_t)B;
        uint64_t b = j_begin + ((uint64_t)(i + 1u) * my_giants) / (uint64_t)B;
        lane_j0[i]  = a;
        lane_len[i] = b - a;
        if (lane_len[i] > max_steps) max_steps = lane_len[i];
    }

    const bsgs_cubic_stride64_t st64 = ctx->stride64;
    const aff64_t p_base64 = aff64_from_kng(&ctx->P_base);
    const uint64_t lane_q = my_giants / (uint64_t)B;
    jac64_t inf_jac = { fe64_zero(), fe64_zero(), fe64_one(), 1u };
    jac64_t base_jac = inf_jac;
    if (!p_base64.inf) {
        base_jac.x = p_base64.x;
        base_jac.y = p_base64.y;
        base_jac.inf = 0u;
    }
    jac64_t step_jacs[3];
    aff64_t step_affs[3];
    step_jacs[0] = jac64_add_u64_pow(base_jac, ctx->j_pow64, lane_j0[0]);
    step_jacs[1] = (lane_q > 0ULL) ? jac64_add_u64_pow(inf_jac, ctx->j_pow64, lane_q) : inf_jac;
    if (lane_q > 0ULL) {
        step_jacs[2] = jac64_madd(step_jacs[1], st64.J);
    } else {
        step_jacs[2].x = st64.J.x;
        step_jacs[2].y = st64.J.y;
        step_jacs[2].z = fe64_one();
        step_jacs[2].inf = st64.J.inf;
    }
    batch_jac64_to_aff64(step_affs, step_jacs, 3u);

    jac64_t cur = inf_jac;
    if (!step_affs[0].inf) {
        cur.x = step_affs[0].x;
        cur.y = step_affs[0].y;
        cur.inf = 0u;
    }
    for (size_t i = 0u; i < B; ++i) {
        if (i > 0u) {
            uint64_t delta = lane_j0[i] - lane_j0[i - 1u];
            if (delta == lane_q) {
                if (lane_q > 0ULL) cur = jac64_madd(cur, step_affs[1]);
            } else {
                cur = jac64_madd(cur, step_affs[2]);
            }
        }
        init_jacs[2u * i] = cur;
        init_jacs[2u * i + 1u] = jac64_madd(cur, st64.J);
    }
    batch_jac64_to_aff64(init_affs, init_jacs, 2u * B);

    uint64_t local_steps = 0ULL;
    uint64_t local_hits  = 0ULL;
    bsgs_hit_buf_t hit_buf = { NULL, 0u, 0u };

    for (size_t i = 0u; i < B; ++i) {
        if (BSGS_ATOMIC_LOAD(&ctx->found)) break;
        if (lane_len[i] == 0ULL) continue;
        local_steps++;
        if (init_affs[2u * i].inf) {
            if (check_exact_center_j(ctx, lane_j0[i])) break;
        } else {
            z_prev[i] = fe64_mul(init_affs[2u * i].x, st64.inv_gamma);
            stream_probe_giant_z(ctx, z_prev[i], lane_j0[i], &hit_buf, &local_hits);
        }
        if (lane_len[i] == 1ULL) continue;
        local_steps++;
        if (init_affs[2u * i + 1u].inf) {
            if (check_exact_center_j(ctx, lane_j0[i] + 1ULL)) break;
        } else {
            z_cur[i] = fe64_mul(init_affs[2u * i + 1u].x, st64.inv_gamma);
            stream_probe_giant_z(ctx, z_cur[i], lane_j0[i] + 1ULL, &hit_buf, &local_hits);
        }
        if (lane_len[i] > 2ULL && !init_affs[2u * i].inf && !init_affs[2u * i + 1u].inf) {
            lane_active[i] = 1u;
        } else if (lane_len[i] > 2ULL) {
            aff64_t cur_pt = init_affs[2u * i + 1u];
            for (uint64_t st = 2ULL; st < lane_len[i]; ++st) {
                if (BSGS_ATOMIC_LOAD(&ctx->found)) break;
                cur_pt = aff64_add(cur_pt, st64.J);
                local_steps++;
                if (cur_pt.inf) {
                    if (check_exact_center_j(ctx, lane_j0[i] + st)) break;
                } else {
                    fe64_t z = fe64_mul(cur_pt.x, st64.inv_gamma);
                    stream_probe_giant_z(ctx, z, lane_j0[i] + st, &hit_buf, &local_hits);
                }
            }
        }
    }

    for (uint64_t step = 2ULL; step < max_steps; ++step) {
        if (BSGS_ATOMIC_LOAD(&ctx->found)) break;
        bool all_active = true;
        for (size_t i = 0u; i < B; ++i) {
            if (!lane_active[i] || step >= lane_len[i]) {
                all_active = false;
                break;
            }
        }
        if (all_active) {
            size_t n_zeros = 0u;
            bsgs_cubic_xonly_batch_step_fe64(
                z_prev, z_cur, B, st64.a_tilde, st64.C_tilde, st64.D_tilde,
                g_dx, g_inv, g_pref, zero_idx, &n_zeros
            );
            {
                fe64_t *tmp_z = z_prev;
                z_prev = z_cur;
                z_cur  = tmp_z;
            }
            for (size_t zi = 0u; zi < n_zeros; ++zi) {
                size_t i = zero_idx[zi];
                uint64_t j_cur = lane_j0[i] + step;
                if (check_exact_center_j(ctx, j_cur)) break;
                if (check_exact_center_j(ctx, j_cur - 2ULL)) break;
                lane_active[i] = 0u;
            }
            if (BSGS_ATOMIC_LOAD(&ctx->found)) break;

            const bsgs_cuckoo_bucket_t *cbuck = ctx->cuckoo->buckets;
            size_t dummy_sh = 0u;
            for (size_t i = 0u; i < B; ++i) {
                if (!lane_active[i]) continue;
                cuckoo_hash_fe64(ctx->cuckoo, z_cur[i], &dummy_sh, &g_b1[i], &g_b2[i], &g_fp[i], &g_sig[i]);
            }
            size_t pf_init = (B < (size_t)BSGS_GIANT_PREFETCH_D) ? B : (size_t)BSGS_GIANT_PREFETCH_D;
            for (size_t i = 0u; i < pf_init; ++i) {
                if (lane_active[i]) {
                    BSGS_PREFETCH_R(&cbuck[g_b1[i]]);
                    BSGS_PREFETCH_R(&cbuck[g_b2[i]]);
                }
            }
            for (size_t i = 0u; i < B; ++i) {
                size_t pf = i + (size_t)BSGS_GIANT_PREFETCH_D;
                if (pf < B && lane_active[pf]) {
                    BSGS_PREFETCH_R(&cbuck[g_b1[pf]]);
                    BSGS_PREFETCH_R(&cbuck[g_b2[pf]]);
                }
                if (!lane_active[i]) continue;
                local_steps++;
                if (cuckoo_query_prehashed(ctx->cuckoo, g_b1[i], g_b2[i], g_fp[i], g_sig[i])) {
                    local_hits++;
                    hit_buf_push(&hit_buf, g_sig[i], lane_j0[i] + step);
                }
            }
        } else {
            size_t act_cnt = 0u, nz_zeros = 0u;
            for (size_t i = 0u; i < B; ++i) {
                if (lane_active[i] && step < lane_len[i]) {
                    fe64_t dx = fe64_sub(z_cur[i], st64.a_tilde);
                    g_dx[act_cnt] = dx;
                    if (fe64_is_zero(dx)) nz_zeros++;
                    zero_idx[act_cnt] = i;
                    act_cnt++;
                }
            }
            if (act_cnt == 0u) break;
            fe64_batch_inv_scratch(g_inv, g_dx, g_pref, act_cnt, nz_zeros != 0u);
            for (size_t k = 0u; k < act_cnt; ++k) {
                size_t i = zero_idx[k];
                uint64_t j_cur = lane_j0[i] + step;
                if (nz_zeros != 0u && fe64_is_zero(g_dx[k])) {
                    if (check_exact_center_j(ctx, j_cur) || check_exact_center_j(ctx, j_cur - 2ULL)) break;
                    lane_active[i] = 0u;
                    continue;
                }
                fe64_t v = fe64_add(g_inv[k], st64.D_tilde);
                fe64_t s = fe64_sqr(v);
                fe64_t z_nxt = fe64_add(fe64_sub(st64.C_tilde, z_prev[i]), s);
                z_prev[i] = z_cur[i];
                z_cur[i]  = z_nxt;
                local_steps++;
                stream_probe_giant_z(ctx, z_cur[i], j_cur, &hit_buf, &local_hits);
            }
        }
    }

    ctx->thread_hits[tid] = hit_buf;
    BSGS_ATOMIC_ADD_U64(&ctx->total_giant_steps, local_steps);
    BSGS_ATOMIC_ADD_U64(&ctx->total_filter_hits, local_hits);

    free(lane_j0); free(lane_len); free(lane_active);
    free(z_prev); free(z_cur); free(g_dx); free(g_inv); free(g_pref);
    free(zero_idx); free(g_b1); free(g_b2); free(g_fp); free(g_sig);
    free(init_jacs); free(init_affs);
    return NULL;
}

static bool stream_rescan_cb(const kng_fe256_t *x_coord, int64_t idx, void *user) {
    bsgs_ctx_t *ctx = (bsgs_ctx_t *)user;
    if (idx < 0) return false;
    fe64_t z = fe64_from_fe256(x_coord);
    uint64_t sig = fe64_sig64(z);
    const bsgs_hit_table_t *ht = ctx->hit_table;
    size_t bit0 = (size_t)(sig & ht->bitset_mask);
    if ((ht->bitset[bit0 >> 6] & (1ULL << (bit0 & 63u))) == 0ULL) return false;
    size_t bit1 = (size_t)((sig >> 27) & ht->bitset_mask);
    if ((ht->bitset[bit1 >> 6] & (1ULL << (bit1 & 63u))) == 0ULL) return false;

    size_t pos = (size_t)(sig & ht->cap_mask);
    for (;;) {
        bsgs_hit_entry_t e = ht->entries[pos];
        if (e.sig64 == 0ULL) break;
        if (e.sig64 == sig) {
            kng_fe256_t c_j, cand1, cand2;
            bsgs_center_scalar(&c_j, ctx, e.giant_j);
            if (u256_sub_u64(&cand1, &c_j, (uint64_t)idx) && bsgs_verify_candidate(ctx, &cand1)) {
                bsgs_record_solution(ctx, &cand1);
                return true;
            }
            bsgs_u128_t add_a = { (uint64_t)idx, 0ULL };
            u256_add_u128(&cand2, &c_j, add_a);
            if (bsgs_verify_candidate(ctx, &cand2)) {
                bsgs_record_solution(ctx, &cand2);
                return true;
            }
        }
        pos = (pos + 1u) & ht->cap_mask;
    }
    return false;
}

static BSGS_NOINLINE void *stream_rescan_worker_fn(void *arg_ptr) {
    bsgs_worker_arg_t *arg = (bsgs_worker_arg_t *)arg_ptr;
    bsgs_ctx_t *ctx = arg->ctx;
    (void)arg->tid;

    size_t max_nodes = (size_t)BSGS_BABY_CHUNK * (size_t)ctx->W_block;
    tree_node64_t *r64 = (tree_node64_t *)malloc(BSGS_BABY_CHUNK * sizeof(tree_node64_t));
    bsgs_tree_node_t *rk = (bsgs_tree_node_t *)malloc(BSGS_BABY_CHUNK * sizeof(bsgs_tree_node_t));
    fe64_t *dx_buf   = (fe64_t *)malloc(max_nodes * sizeof(fe64_t));
    fe64_t *inv_buf  = (fe64_t *)malloc(max_nodes * sizeof(fe64_t));
    fe64_t *pref_buf = (fe64_t *)malloc(max_nodes * sizeof(fe64_t));
    if (!r64 || !rk || !dx_buf || !inv_buf || !pref_buf) {
        free(r64); free(rk); free(dx_buf); free(inv_buf); free(pref_buf);
        return NULL;
    }

    kng_affine_t steps_kng[BSGS_MAX_TREE_DEPTH];
    kng_steps_from_ctx(steps_kng, ctx);
    uint64_t local_resc = 0ULL;

    for (;;) {
        if (BSGS_ATOMIC_LOAD(&ctx->found)) break;
        uint64_t s0 = BSGS_ATOMIC_ADD_U64(&ctx->next_rescan_seg, 1ULL);
        if (s0 >= (uint64_t)ctx->n_segments) break;
        uint32_t s = (uint32_t)s0;
        uint64_t b_start = ctx->seg_blk_start[s];
        uint64_t b_end   = ctx->seg_blk_end[s];
        aff64_t cur_pt   = ctx->seg_roots_zw64[s];
        int64_t cur_idx  = 1LL + ctx->half_blk + (int64_t)b_start * ctx->W_block;

        uint64_t rem = b_end - b_start;
        while (rem > 0ULL) {
            if (BSGS_ATOMIC_LOAD(&ctx->found)) break;
            size_t cnt = (rem > (uint64_t)BSGS_BABY_CHUNK) ? (size_t)BSGS_BABY_CHUNK : (size_t)rem;
            bsgs_build_chunk_roots(r64, &cur_pt, &cur_idx, cnt, ctx, dx_buf, inv_buf, pref_buf);
            for (size_t i = 0u; i < cnt; ++i) {
                rk[i].pt.inf = r64[i].pt.inf;
                fe64_to_fe256(&rk[i].pt.x, r64[i].pt.x);
                fe64_to_fe256(&rk[i].pt.y, r64[i].pt.y);
                rk[i].idx = r64[i].idx;
            }
            if (bsgs_ternary_expand_batch(rk, cnt, ctx->d_tree, steps_kng, ctx->pow3,
                                          NULL, NULL, NULL, NULL, NULL,
                                          stream_rescan_cb, ctx, &local_resc)) {
                break;
            }
            rem -= (uint64_t)cnt;
        }
    }

    BSGS_ATOMIC_ADD_U64(&ctx->total_rescan_pts, local_resc);
    free(r64); free(rk); free(dx_buf); free(inv_buf); free(pref_buf);
    return NULL;
}

static void run_worker_pool_gen(bsgs_ctx_t *ctx, uint32_t n_threads, void *(*fn)(void *)) {
    ctx->n_threads = n_threads;
    if (n_threads == 1u) {
        bsgs_worker_arg_t arg = { ctx, 0u };
        fn(&arg);
        return;
    }
#if !defined(_WIN32)
    pthread_t *ths = (pthread_t *)malloc((size_t)n_threads * sizeof(pthread_t));
    bsgs_worker_arg_t *args = (bsgs_worker_arg_t *)malloc((size_t)n_threads * sizeof(bsgs_worker_arg_t));
    if (ths && args) {
        for (uint32_t t = 0u; t < n_threads; ++t) {
            args[t].ctx = ctx;
            args[t].tid = t;
            pthread_create(&ths[t], NULL, fn, &args[t]);
        }
        for (uint32_t t = 0u; t < n_threads; ++t) {
            pthread_join(ths[t], NULL);
        }
    } else {
        ctx->n_threads = 1u;
        bsgs_worker_arg_t arg = { ctx, 0u };
        fn(&arg);
    }
    free(ths);
    free(args);
#else
    ctx->n_threads = 1u;
    bsgs_worker_arg_t arg = { ctx, 0u };
    fn(&arg);
#endif
}

static BSGS_NOINLINE bool run_streaming_epoch_rescan(
    bsgs_ctx_t *ctx,
    uint32_t baby_threads,
    uint32_t g_threads,
    double *io_rescan_ms
) {
    size_t total_hits = 0u;
    for (uint32_t t = 0u; t < g_threads; ++t) {
        total_hits += ctx->thread_hits[t].count;
    }
    if (ctx->solved || total_hits == 0u) {
        for (uint32_t t = 0u; t < g_threads; ++t) {
            free(ctx->thread_hits[t].entries);
            ctx->thread_hits[t].entries = NULL;
            ctx->thread_hits[t].count = 0u;
            ctx->thread_hits[t].cap = 0u;
        }
        return true;
    }

    bsgs_hit_table_t ht;
    if (!hit_table_init(&ht, total_hits)) {
        for (uint32_t t = 0u; t < g_threads; ++t) free(ctx->thread_hits[t].entries);
        return false;
    }
    for (uint32_t t = 0u; t < g_threads; ++t) {
        const bsgs_hit_buf_t hb = ctx->thread_hits[t];
        for (size_t k = 0u; k < hb.count; ++k) {
            hit_table_insert(&ht, hb.entries[k]);
        }
        free(hb.entries);
        ctx->thread_hits[t].entries = NULL;
        ctx->thread_hits[t].count = 0u;
        ctx->thread_hits[t].cap = 0u;
    }
    ctx->hit_table = &ht;
    BSGS_ATOMIC_INIT(&ctx->next_rescan_seg, 0ULL);
    double r0 = bsgs_now_ms();
    run_worker_pool_gen(ctx, baby_threads, stream_rescan_worker_fn);
    *io_rescan_ms += (bsgs_now_ms() - r0);
    hit_table_free(&ht);
    ctx->hit_table = NULL;
    return true;
}

static BSGS_NOINLINE bool bsgs_solve_streaming(
    bsgs_ctx_t *ctx,
    uint32_t n_threads,
    double t_total0,
    const bsgs_config_t *cfg,
    bsgs_result_t *out
) {
    bsgs_cuckoo_t cuckoo;
    if (!cuckoo_init(&cuckoo, ctx->L)) {
        free(ctx->seg_blk_start); free(ctx->seg_blk_end); free(ctx->seg_roots_zw64);
        snprintf(out->error_msg, sizeof(out->error_msg),
                 "out of memory allocating 16-bit Cuckoo filter for L=%llu babies",
                 (unsigned long long)ctx->L);
        return false;
    }
    ctx->cuckoo = &cuckoo;
    uint64_t cuckoo_bytes = (uint64_t)cuckoo.total_buckets * (uint64_t)sizeof(bsgs_cuckoo_bucket_t);

    uint32_t g_threads = n_threads;
    if ((uint64_t)g_threads > ctx->n_giant) g_threads = (uint32_t)ctx->n_giant;
    if (g_threads < 1u) g_threads = 1u;

    bsgs_hit_buf_t *thits = (bsgs_hit_buf_t *)calloc((size_t)g_threads, sizeof(bsgs_hit_buf_t));
    if (!thits) {
        cuckoo_free(&cuckoo);
        free(ctx->seg_blk_start); free(ctx->seg_blk_end); free(ctx->seg_roots_zw64);
        snprintf(out->error_msg, sizeof(out->error_msg), "out of memory allocating streaming hit buffers");
        return false;
    }
    ctx->thread_hits = thits;

#if !defined(_WIN32)
    for (uint32_t sh = 0u; sh < cuckoo.n_shards; ++sh) {
        pthread_mutex_init(&ctx->shard_mu[sh], NULL);
    }
    pthread_mutex_init(&ctx->result_mu, NULL);
#endif

    double t_baby0 = bsgs_now_ms();
    run_worker_pool_gen(ctx, n_threads, stream_baby_worker_fn);
    double t_baby1 = bsgs_now_ms();

    uint64_t ep1_end = (ctx->n_giant + 1ULL) / 2ULL;
    double giant_ms = 0.0, rescan_ms = 0.0;

    ctx->epoch_begin = 0ULL;
    ctx->epoch_end   = ep1_end;
    double g0 = bsgs_now_ms();
    run_worker_pool_gen(ctx, g_threads, stream_giant_worker_fn);
    giant_ms += (bsgs_now_ms() - g0);

    bool ok_mem = run_streaming_epoch_rescan(ctx, n_threads, g_threads, &rescan_ms);
    if (ok_mem && !ctx->solved && ep1_end < ctx->n_giant) {
        uint32_t g2_threads = n_threads;
        uint64_t ep2_span = ctx->n_giant - ep1_end;
        if ((uint64_t)g2_threads > ep2_span) g2_threads = (uint32_t)ep2_span;
        if (g2_threads < 1u) g2_threads = 1u;
        ctx->epoch_begin = ep1_end;
        ctx->epoch_end   = ctx->n_giant;
        double g1 = bsgs_now_ms();
        run_worker_pool_gen(ctx, g2_threads, stream_giant_worker_fn);
        giant_ms += (bsgs_now_ms() - g1);
        cuckoo_free(&cuckoo);
        ok_mem = run_streaming_epoch_rescan(ctx, n_threads, g2_threads, &rescan_ms);
    } else {
        cuckoo_free(&cuckoo);
    }

#if !defined(_WIN32)
    for (uint32_t sh = 0u; sh < cuckoo.n_shards; ++sh) {
        pthread_mutex_destroy(&ctx->shard_mu[sh]);
    }
    pthread_mutex_destroy(&ctx->result_mu);
#endif

    free(thits);
    ctx->thread_hits = NULL;
    ctx->cuckoo = NULL;

    if (!ok_mem) {
        free(ctx->seg_blk_start); free(ctx->seg_blk_end); free(ctx->seg_roots_zw64);
        snprintf(out->error_msg, sizeof(out->error_msg), "out of memory allocating candidate-hit table");
        return false;
    }

    out->solved                 = ctx->solved;
    out->privkey                = ctx->privkey;
    if (ctx->solved) bsgs_u256_to_compact_hex(out->privkey_hex, &ctx->privkey);
    out->bits                   = cfg->bits;
    out->threads_used           = n_threads;
    out->d_tree                 = ctx->d_tree;
    out->slot_bits              = 16u;
    out->n_segments             = ctx->n_segments;
    out->baby_L                 = ctx->L;
    out->giant_stride_S         = ctx->stride.stride_S;
    out->max_giants             = ctx->n_giant;
    out->baby_points            = (uint64_t)BSGS_ATOMIC_LOAD(&ctx->total_baby_pts);
    out->giant_steps            = (uint64_t)BSGS_ATOMIC_LOAD(&ctx->total_giant_steps);
    out->filter_hits            = (uint64_t)BSGS_ATOMIC_LOAD(&ctx->total_filter_hits);
    out->rescan_points          = (uint64_t)BSGS_ATOMIC_LOAD(&ctx->total_rescan_pts);
    out->filter_bytes           = cuckoo_bytes;
    out->bytes_per_baby         = (ctx->L > 0ULL) ? ((double)out->filter_bytes / (double)ctx->L) : 0.0;
    out->baby_ms                = (t_baby1 - t_baby0) + rescan_ms;
    out->giant_ms               = giant_ms;
    out->total_ms               = bsgs_now_ms() - t_total0;
    out->baby_m_equiv_per_pt    = 2.0 * (17.0 / 6.0 + 0.8);
    out->giant_m_equiv_per_step = 3.0 + 0.8;

    free(ctx->seg_blk_start);
    free(ctx->seg_blk_end);
    free(ctx->seg_roots_zw64);

    if (!out->solved) {
        snprintf(out->error_msg, sizeof(out->error_msg),
                 "target key not found in interval (exhausted %llu giant steps x +-L=%llu)",
                 (unsigned long long)out->max_giants, (unsigned long long)out->baby_L);
    }
    return out->solved;
}

/* ============================================================================
 * Cold 40-Bit 8-Slot 2-Choice Cuckoo Mode (b >= 53 unconstrained: 5.30 B/pt)
 * Placed at bottom of TU & marked noinline to keep b <= 52 hot code untouched.
 * ============================================================================ */

typedef struct {
    uint64_t sig64;
    uint32_t seg_id;
} bsgs_cuckoo40_stash_t;

typedef struct bsgs_cuckoo40_s {
    bsgs_cuckoo40_bucket_t *buckets;
    size_t                  total_buckets;
    size_t                  shard_buckets;
    uint32_t                n_shards;
    uint32_t                shard_mask;
    bsgs_cuckoo40_stash_t  *stash;
    size_t                  stash_len;
    size_t                  stash_cap;
} bsgs_cuckoo40_t;

typedef struct {
    size_t   b1;
    size_t   b2;
    uint64_t entry;
    uint64_t sig64;
    uint32_t seg_id;
} bsgs_cuckoo40_ins_t;

static inline uint64_t cuckoo40_get_slot(const bsgs_cuckoo40_bucket_t *b, uint32_t idx) {
    const uint8_t *p = b->raw + (size_t)idx * 5u;
    uint32_t lo = 0;
    memcpy(&lo, p, 4);
    return (uint64_t)lo | ((uint64_t)p[4] << 32);
}

static inline void cuckoo40_set_slot(bsgs_cuckoo40_bucket_t *b, uint32_t idx, uint64_t val) {
    uint8_t *p = b->raw + (size_t)idx * 5u;
    uint32_t lo = (uint32_t)val;
    memcpy(p, &lo, 4);
    p[4] = (uint8_t)((val >> 32) & 0xFFu);
}

static BSGS_NOINLINE bool cuckoo40_init(bsgs_cuckoo40_t *c, uint64_t expected_items) {
    memset(c, 0, sizeof(*c));
    uint32_t n_shards = 1u;
    size_t bps = 2u;
    uint64_t total = compute_cuckoo40_buckets(expected_items, &n_shards, &bps);
    if (total > (uint64_t)(SIZE_MAX / sizeof(bsgs_cuckoo40_bucket_t))) return false;
    c->buckets = (bsgs_cuckoo40_bucket_t *)calloc((size_t)total, sizeof(bsgs_cuckoo40_bucket_t));
    if (!c->buckets) return false;
    c->total_buckets = (size_t)total;
    c->shard_buckets = bps;
    c->n_shards      = n_shards;
    c->shard_mask    = n_shards - 1u;
    return true;
}

static BSGS_NOINLINE void cuckoo40_free(bsgs_cuckoo40_t *c) {
    if (!c) return;
    free(c->buckets);
    free(c->stash);
    memset(c, 0, sizeof(*c));
}

static inline size_t cuckoo40_partner_local(size_t b_local, size_t shard_buckets, uint64_t fp) {
    uint64_t half = (uint64_t)(shard_buckets >> 1);
    uint64_t fmix = fp * 0x9E3779B185EBCA87ULL;
    uint64_t off  = (bsgs_mulhi64(fmix, half) << 1) | 1ULL;
    return (off >= (uint64_t)b_local)
        ? (size_t)(off - (uint64_t)b_local)
        : (shard_buckets + (size_t)off - b_local);
}

static inline void cuckoo40_hash_fe64(
    const bsgs_cuckoo40_t *c,
    fe64_t z,
    size_t *out_shard,
    size_t *out_b1,
    size_t *out_b2,
    uint64_t *out_fp,
    uint64_t *out_sig64
) {
    uint64_t sig    = fe64_sig64(z);
    uint64_t h_fp   = bsgs_mix64(sig ^ 0xBF58476D1CE4E5B9ULL);
    uint64_t fp     = h_fp & 0xFFFFFFFULL;
    if (fp == 0ULL) fp = 1ULL;
    size_t shard    = (size_t)((h_fp >> 58) & (uint64_t)c->shard_mask);
    uint64_t h_slot = bsgs_mix64(sig ^ 0x94D049BB133111EBULL);
    size_t b1_loc   = (size_t)bsgs_mulhi64(h_slot, (uint64_t)c->shard_buckets);
    size_t b2_loc   = cuckoo40_partner_local(b1_loc, c->shard_buckets, fp);
    size_t base     = shard * c->shard_buckets;
    *out_shard = shard;
    *out_b1    = base + b1_loc;
    *out_b2    = base + b2_loc;
    *out_fp    = fp;
    if (out_sig64) *out_sig64 = sig;
}

static inline bool cuckoo40_bucket_has_entry(const bsgs_cuckoo40_bucket_t *b, uint64_t entry) {
    for (uint32_t i = 0u; i < BSGS_CUCKOO_BUCKET_SLOTS; ++i) {
        if (cuckoo40_get_slot(b, i) == entry) return true;
    }
    return false;
}

static inline bool cuckoo40_bucket_try_append(bsgs_cuckoo40_bucket_t *b, uint64_t entry) {
    for (uint32_t i = 0u; i < BSGS_CUCKOO_BUCKET_SLOTS; ++i) {
        if (cuckoo40_get_slot(b, i) == 0ULL) {
            cuckoo40_set_slot(b, i, entry);
            return true;
        }
    }
    return false;
}

static bool cuckoo40_insert_sharded(
    bsgs_cuckoo40_t *c,
    size_t shard,
    size_t b1,
    size_t b2,
    uint64_t entry
) {
    if (cuckoo40_bucket_has_entry(&c->buckets[b1], entry) ||
        cuckoo40_bucket_has_entry(&c->buckets[b2], entry)) {
        return true;
    }
    if (cuckoo40_bucket_try_append(&c->buckets[b1], entry)) return true;
    if (cuckoo40_bucket_try_append(&c->buckets[b2], entry)) return true;

    const size_t base = shard * c->shard_buckets;
    size_t cur_b = (entry & 1ULL) ? b2 : b1;
    uint64_t cur_e = entry;
    for (uint32_t k = 0u; k < BSGS_CUCKOO_MAX_KICKS; ++k) {
        uint32_t victim_idx = (k * 3u + (uint32_t)(cur_e >> 12)) & (BSGS_CUCKOO_BUCKET_SLOTS - 1u);
        uint64_t ev = cuckoo40_get_slot(&c->buckets[cur_b], victim_idx);
        cuckoo40_set_slot(&c->buckets[cur_b], victim_idx, cur_e);
        cur_e = ev;
        size_t next_loc = cuckoo40_partner_local(cur_b - base, c->shard_buckets, cur_e >> 12);
        cur_b = base + next_loc;
        if (cuckoo40_bucket_try_append(&c->buckets[cur_b], cur_e)) return true;
    }
    return false;
}

static void cuckoo40_push_stash(bsgs_ctx_t *ctx, uint64_t sig64, uint32_t seg_id) {
#if !defined(_WIN32)
    if (ctx->n_threads > 1u) pthread_mutex_lock(&ctx->result_mu);
#endif
    bsgs_cuckoo40_t *c = ctx->cuckoo40;
    if (c->stash_len == c->stash_cap) {
        size_t ncap = (c->stash_cap == 0u) ? 64u : (c->stash_cap * 2u);
        bsgs_cuckoo40_stash_t *np = (bsgs_cuckoo40_stash_t *)realloc(
            c->stash, ncap * sizeof(bsgs_cuckoo40_stash_t));
        if (np) {
            c->stash     = np;
            c->stash_cap = ncap;
        }
    }
    if (c->stash_len < c->stash_cap) {
        c->stash[c->stash_len].sig64  = sig64;
        c->stash[c->stash_len].seg_id = seg_id;
        c->stash_len++;
    }
#if !defined(_WIN32)
    if (ctx->n_threads > 1u) pthread_mutex_unlock(&ctx->result_mu);
#endif
}

static inline size_t cuckoo40_query_prehashed(
    const bsgs_cuckoo40_t *c,
    size_t b1,
    size_t b2,
    uint64_t fp,
    uint64_t sig64,
    uint32_t *out_seg_ids,
    size_t max_out
) {
    size_t hits = 0u;
    const bsgs_cuckoo40_bucket_t *bks[2] = { &c->buckets[b1], &c->buckets[b2] };
    for (int k = 0; k < 2; ++k) {
        for (uint32_t i = 0u; i < BSGS_CUCKOO_BUCKET_SLOTS; ++i) {
            uint64_t val = cuckoo40_get_slot(bks[k], i);
            if (val == 0ULL) break;
            if ((val >> 12) == fp) {
                uint32_t sid = (uint32_t)(val & 0xFFFu);
                bool dup = false;
                for (size_t j = 0u; j < hits; ++j) {
                    if (out_seg_ids[j] == sid) { dup = true; break; }
                }
                if (!dup && hits < max_out) out_seg_ids[hits++] = sid;
            }
        }
    }
    for (size_t i = 0u; i < c->stash_len; ++i) {
        if (c->stash[i].sig64 == sig64) {
            uint32_t sid = c->stash[i].seg_id;
            bool dup = false;
            for (size_t j = 0u; j < hits; ++j) {
                if (out_seg_ids[j] == sid) { dup = true; break; }
            }
            if (!dup && hits < max_out) out_seg_ids[hits++] = sid;
        }
    }
    return hits;
}

typedef struct {
    bsgs_ctx_t          *ctx;
    uint32_t             seg_id;
    bsgs_cuckoo40_ins_t *buf;
    size_t               buf_counts[BSGS_MAX_SHARDS];
} cuckoo40_baby_cb_state_t;

static void cuckoo40_flush_shard_inserts(cuckoo40_baby_cb_state_t *st, size_t shard) {
    size_t cnt = st->buf_counts[shard];
    if (cnt == 0u) return;
    bsgs_ctx_t *ctx = st->ctx;
    bsgs_cuckoo40_t *c = ctx->cuckoo40;
    const size_t base_idx = shard * BSGS_SHARD_FLUSH_CAP;
    for (size_t i = 0u; i < cnt; ++i) {
        BSGS_PREFETCH_W(&c->buckets[st->buf[base_idx + i].b1]);
        BSGS_PREFETCH_W(&c->buckets[st->buf[base_idx + i].b2]);
    }
#if !defined(_WIN32)
    if (ctx->n_threads > 1u) pthread_mutex_lock(&ctx->shard_mu[shard]);
#endif
    for (size_t i = 0u; i < cnt; ++i) {
        const bsgs_cuckoo40_ins_t p = st->buf[base_idx + i];
        if (!cuckoo40_insert_sharded(c, shard, p.b1, p.b2, p.entry)) {
            cuckoo40_push_stash(ctx, p.sig64, p.seg_id);
        }
    }
#if !defined(_WIN32)
    if (ctx->n_threads > 1u) pthread_mutex_unlock(&ctx->shard_mu[shard]);
#endif
    st->buf_counts[shard] = 0u;
}

static bool cuckoo40_baby_cb(const kng_fe256_t *x_coord, int64_t idx, void *user) {
    (void)idx;
    cuckoo40_baby_cb_state_t *st = (cuckoo40_baby_cb_state_t *)user;
    bsgs_ctx_t *ctx = st->ctx;
    size_t shard = 0u, b1 = 0u, b2 = 0u;
    uint64_t fp = 0ULL, sig64 = 0ULL;
    cuckoo40_hash_fe64(ctx->cuckoo40, fe64_from_fe256(x_coord), &shard, &b1, &b2, &fp, &sig64);
    uint64_t entry = (fp << 12) | ((uint64_t)st->seg_id & 0xFFFULL);
    if (ctx->n_threads == 1u) {
        if (!cuckoo40_insert_sharded(ctx->cuckoo40, shard, b1, b2, entry)) {
            cuckoo40_push_stash(ctx, sig64, st->seg_id);
        }
        return false;
    }
    size_t cnt = st->buf_counts[shard];
    size_t slot = shard * BSGS_SHARD_FLUSH_CAP + cnt;
    st->buf[slot].b1     = b1;
    st->buf[slot].b2     = b2;
    st->buf[slot].entry  = entry;
    st->buf[slot].sig64  = sig64;
    st->buf[slot].seg_id = st->seg_id;
    cnt++;
    st->buf_counts[shard] = cnt;
    if (cnt == BSGS_SHARD_FLUSH_CAP) {
        cuckoo40_flush_shard_inserts(st, shard);
    }
    return false;
}

static BSGS_NOINLINE void *cuckoo40_baby_worker_fn(void *arg_ptr) {
    bsgs_worker_arg_t *arg = (bsgs_worker_arg_t *)arg_ptr;
    bsgs_ctx_t *ctx = arg->ctx;
    (void)arg->tid;

    size_t max_nodes = (size_t)BSGS_BABY_CHUNK * (size_t)ctx->W_block;
    size_t pbuf_cap  = (size_t)ctx->cuckoo40->n_shards * (size_t)BSGS_SHARD_FLUSH_CAP;
    tree_node64_t *r64 = (tree_node64_t *)malloc(BSGS_BABY_CHUNK * sizeof(tree_node64_t));
    bsgs_tree_node_t *rk = (bsgs_tree_node_t *)malloc(BSGS_BABY_CHUNK * sizeof(bsgs_tree_node_t));
    fe64_t *dx_buf   = (fe64_t *)malloc(max_nodes * sizeof(fe64_t));
    fe64_t *inv_buf  = (fe64_t *)malloc(max_nodes * sizeof(fe64_t));
    fe64_t *pref_buf = (fe64_t *)malloc(max_nodes * sizeof(fe64_t));
    bsgs_cuckoo40_ins_t *pbuf = (bsgs_cuckoo40_ins_t *)malloc(pbuf_cap * sizeof(bsgs_cuckoo40_ins_t));
    if (!r64 || !rk || !dx_buf || !inv_buf || !pref_buf || !pbuf) {
        free(r64); free(rk); free(dx_buf); free(inv_buf); free(pref_buf); free(pbuf);
        return NULL;
    }

    kng_affine_t steps_kng[BSGS_MAX_TREE_DEPTH];
    kng_steps_from_ctx(steps_kng, ctx);

    cuckoo40_baby_cb_state_t cb_st;
    memset(&cb_st, 0, sizeof(cb_st));
    cb_st.ctx = ctx;
    cb_st.buf = pbuf;
    uint64_t local_pts = 0ULL;

    for (;;) {
        uint64_t s0 = BSGS_ATOMIC_ADD_U64(&ctx->next_baby_seg, 1ULL);
        if (s0 >= (uint64_t)ctx->n_segments) break;
        uint32_t s = (uint32_t)s0;
        cb_st.seg_id = s;
        uint64_t b_start = ctx->seg_blk_start[s];
        uint64_t b_end   = ctx->seg_blk_end[s];
        aff64_t cur_pt   = ctx->seg_roots_zw64[s];
        int64_t cur_idx  = 1LL + ctx->half_blk + (int64_t)b_start * ctx->W_block;

        uint64_t rem = b_end - b_start;
        while (rem > 0ULL) {
            size_t cnt = (rem > (uint64_t)BSGS_BABY_CHUNK) ? (size_t)BSGS_BABY_CHUNK : (size_t)rem;
            bsgs_build_chunk_roots(r64, &cur_pt, &cur_idx, cnt, ctx, dx_buf, inv_buf, pref_buf);
            for (size_t i = 0u; i < cnt; ++i) {
                rk[i].pt.inf = r64[i].pt.inf;
                fe64_to_fe256(&rk[i].pt.x, r64[i].pt.x);
                fe64_to_fe256(&rk[i].pt.y, r64[i].pt.y);
                rk[i].idx = r64[i].idx;
            }
            bsgs_ternary_expand_batch(rk, cnt, ctx->d_tree, steps_kng, ctx->pow3,
                                      NULL, NULL, NULL, NULL, NULL,
                                      cuckoo40_baby_cb, &cb_st, &local_pts);
            rem -= (uint64_t)cnt;
        }
        for (uint32_t sh = 0u; sh < ctx->cuckoo40->n_shards; ++sh) {
            if (cb_st.buf_counts[sh] > 0u) cuckoo40_flush_shard_inserts(&cb_st, (size_t)sh);
        }
    }

    BSGS_ATOMIC_ADD_U64(&ctx->total_baby_pts, local_pts);
    free(r64); free(rk); free(dx_buf); free(inv_buf); free(pref_buf); free(pbuf);
    return NULL;
}

static inline bool cuckoo40_probe_giant_z(
    bsgs_ctx_t *ctx,
    fe64_t z,
    uint64_t giant_j,
    rescan_scratch_t *sc,
    uint64_t *io_hits,
    uint64_t *io_rescan_pts
) {
    size_t shard = 0u, b1 = 0u, b2 = 0u;
    uint64_t fp = 0ULL, sig64 = 0ULL;
    cuckoo40_hash_fe64(ctx->cuckoo40, z, &shard, &b1, &b2, &fp, &sig64);
    uint32_t seg_ids[64];
    size_t n_hits = cuckoo40_query_prehashed(ctx->cuckoo40, b1, b2, fp, sig64, seg_ids, 64u);
    if (n_hits == 0u) return false;
    *io_hits += (uint64_t)n_hits;
    for (size_t h = 0u; h < n_hits; ++h) {
        if (rescan_segment_for_hit(ctx, seg_ids[h], z, giant_j, sc, io_rescan_pts)) {
            return true;
        }
    }
    return false;
}

static BSGS_NOINLINE void *cuckoo40_giant_worker_fn(void *arg_ptr) {
    bsgs_worker_arg_t *arg = (bsgs_worker_arg_t *)arg_ptr;
    bsgs_ctx_t *ctx = arg->ctx;
    uint32_t tid = arg->tid;

    uint64_t j_begin = ((uint64_t)tid * ctx->n_giant) / (uint64_t)ctx->n_threads;
    uint64_t j_end   = ((uint64_t)(tid + 1u) * ctx->n_giant) / (uint64_t)ctx->n_threads;
    if (j_begin >= j_end) return NULL;
    uint64_t my_giants = j_end - j_begin;

    size_t B = (size_t)BSGS_GIANT_LANES;
    if (my_giants < 2ULL * (uint64_t)B) {
        B = (size_t)(my_giants / 2ULL);
        if (B < 1u) B = 1u;
    }

    size_t max_nodes = (size_t)BSGS_BABY_CHUNK * (size_t)ctx->W_block;
    rescan_scratch_t sc;
    sc.cur_buf  = (tree_node64_t *)malloc(max_nodes * sizeof(tree_node64_t));
    sc.nxt_buf  = (tree_node64_t *)malloc(max_nodes * sizeof(tree_node64_t));
    sc.roots    = (tree_node64_t *)malloc(BSGS_BABY_CHUNK * sizeof(tree_node64_t));
    sc.dx_buf   = (fe64_t *)malloc(max_nodes * sizeof(fe64_t));
    sc.inv_buf  = (fe64_t *)malloc(max_nodes * sizeof(fe64_t));
    sc.pref_buf = (fe64_t *)malloc(max_nodes * sizeof(fe64_t));

    uint64_t *lane_j0     = (uint64_t *)malloc(B * sizeof(uint64_t));
    uint64_t *lane_len    = (uint64_t *)malloc(B * sizeof(uint64_t));
    uint8_t  *lane_active = (uint8_t *)calloc(B, sizeof(uint8_t));
    fe64_t   *z_prev      = (fe64_t *)malloc(B * sizeof(fe64_t));
    fe64_t   *z_cur       = (fe64_t *)malloc(B * sizeof(fe64_t));
    fe64_t   *g_dx        = (fe64_t *)malloc(B * sizeof(fe64_t));
    fe64_t   *g_inv       = (fe64_t *)malloc(B * sizeof(fe64_t));
    fe64_t   *g_pref      = (fe64_t *)malloc(B * sizeof(fe64_t));
    size_t   *zero_idx    = (size_t *)malloc(B * sizeof(size_t));
    size_t   *g_b1        = (size_t *)malloc(B * sizeof(size_t));
    size_t   *g_b2        = (size_t *)malloc(B * sizeof(size_t));
    uint64_t *g_fp        = (uint64_t *)malloc(B * sizeof(uint64_t));
    uint64_t *g_sig       = (uint64_t *)malloc(B * sizeof(uint64_t));
    jac64_t  *init_jacs   = (jac64_t *)malloc(2u * B * sizeof(jac64_t));
    aff64_t  *init_affs   = (aff64_t *)malloc(2u * B * sizeof(aff64_t));

    if (!sc.cur_buf || !sc.nxt_buf || !sc.roots || !sc.dx_buf || !sc.inv_buf || !sc.pref_buf ||
        !lane_j0 || !lane_len || !lane_active || !z_prev || !z_cur ||
        !g_dx || !g_inv || !g_pref || !zero_idx || !g_b1 || !g_b2 || !g_fp || !g_sig ||
        !init_jacs || !init_affs) {
        free(sc.cur_buf); free(sc.nxt_buf); free(sc.roots);
        free(sc.dx_buf); free(sc.inv_buf); free(sc.pref_buf);
        free(lane_j0); free(lane_len); free(lane_active);
        free(z_prev); free(z_cur); free(g_dx); free(g_inv); free(g_pref);
        free(zero_idx); free(g_b1); free(g_b2); free(g_fp); free(g_sig);
        free(init_jacs); free(init_affs);
        return NULL;
    }

    uint64_t max_steps = 0ULL;
    for (size_t i = 0u; i < B; ++i) {
        uint64_t a = j_begin + ((uint64_t)i * my_giants) / (uint64_t)B;
        uint64_t b = j_begin + ((uint64_t)(i + 1u) * my_giants) / (uint64_t)B;
        lane_j0[i]  = a;
        lane_len[i] = b - a;
        if (lane_len[i] > max_steps) max_steps = lane_len[i];
    }

    const bsgs_cubic_stride64_t st64 = ctx->stride64;
    const aff64_t p_base64 = aff64_from_kng(&ctx->P_base);
    const uint64_t lane_q = my_giants / (uint64_t)B;
    jac64_t inf_jac = { fe64_zero(), fe64_zero(), fe64_one(), 1u };
    jac64_t base_jac = inf_jac;
    if (!p_base64.inf) {
        base_jac.x = p_base64.x;
        base_jac.y = p_base64.y;
        base_jac.inf = 0u;
    }
    jac64_t step_jacs[3];
    aff64_t step_affs[3];
    step_jacs[0] = jac64_add_u64_pow(base_jac, ctx->j_pow64, lane_j0[0]);
    step_jacs[1] = (lane_q > 0ULL) ? jac64_add_u64_pow(inf_jac, ctx->j_pow64, lane_q) : inf_jac;
    if (lane_q > 0ULL) {
        step_jacs[2] = jac64_madd(step_jacs[1], st64.J);
    } else {
        step_jacs[2].x = st64.J.x;
        step_jacs[2].y = st64.J.y;
        step_jacs[2].z = fe64_one();
        step_jacs[2].inf = st64.J.inf;
    }
    batch_jac64_to_aff64(step_affs, step_jacs, 3u);

    jac64_t cur = inf_jac;
    if (!step_affs[0].inf) {
        cur.x = step_affs[0].x;
        cur.y = step_affs[0].y;
        cur.inf = 0u;
    }
    for (size_t i = 0u; i < B; ++i) {
        if (i > 0u) {
            uint64_t delta = lane_j0[i] - lane_j0[i - 1u];
            if (delta == lane_q) {
                if (lane_q > 0ULL) cur = jac64_madd(cur, step_affs[1]);
            } else {
                cur = jac64_madd(cur, step_affs[2]);
            }
        }
        init_jacs[2u * i] = cur;
        init_jacs[2u * i + 1u] = jac64_madd(cur, st64.J);
    }
    batch_jac64_to_aff64(init_affs, init_jacs, 2u * B);

    uint64_t local_steps = 0ULL;
    uint64_t local_hits  = 0ULL;
    uint64_t local_resc  = 0ULL;

    for (size_t i = 0u; i < B; ++i) {
        if (BSGS_ATOMIC_LOAD(&ctx->found)) break;
        if (lane_len[i] == 0ULL) continue;
        local_steps++;
        if (init_affs[2u * i].inf) {
            if (check_exact_center_j(ctx, lane_j0[i])) break;
        } else {
            z_prev[i] = fe64_mul(init_affs[2u * i].x, st64.inv_gamma);
            if (cuckoo40_probe_giant_z(ctx, z_prev[i], lane_j0[i], &sc, &local_hits, &local_resc)) break;
        }
        if (lane_len[i] == 1ULL) continue;
        local_steps++;
        if (init_affs[2u * i + 1u].inf) {
            if (check_exact_center_j(ctx, lane_j0[i] + 1ULL)) break;
        } else {
            z_cur[i] = fe64_mul(init_affs[2u * i + 1u].x, st64.inv_gamma);
            if (cuckoo40_probe_giant_z(ctx, z_cur[i], lane_j0[i] + 1ULL, &sc, &local_hits, &local_resc)) break;
        }
        if (lane_len[i] > 2ULL && !init_affs[2u * i].inf && !init_affs[2u * i + 1u].inf) {
            lane_active[i] = 1u;
        } else if (lane_len[i] > 2ULL) {
            aff64_t cur_pt = init_affs[2u * i + 1u];
            for (uint64_t st = 2ULL; st < lane_len[i]; ++st) {
                if (BSGS_ATOMIC_LOAD(&ctx->found)) break;
                cur_pt = aff64_add(cur_pt, st64.J);
                local_steps++;
                if (cur_pt.inf) {
                    if (check_exact_center_j(ctx, lane_j0[i] + st)) break;
                } else {
                    fe64_t z = fe64_mul(cur_pt.x, st64.inv_gamma);
                    if (cuckoo40_probe_giant_z(ctx, z, lane_j0[i] + st, &sc, &local_hits, &local_resc)) break;
                }
            }
        }
    }

    for (uint64_t step = 2ULL; step < max_steps; ++step) {
        if (BSGS_ATOMIC_LOAD(&ctx->found)) break;
        bool all_active = true;
        for (size_t i = 0u; i < B; ++i) {
            if (!lane_active[i] || step >= lane_len[i]) {
                all_active = false;
                break;
            }
        }
        if (all_active) {
            size_t n_zeros = 0u;
            bsgs_cubic_xonly_batch_step_fe64(
                z_prev, z_cur, B, st64.a_tilde, st64.C_tilde, st64.D_tilde,
                g_dx, g_inv, g_pref, zero_idx, &n_zeros
            );
            {
                fe64_t *tmp_z = z_prev;
                z_prev = z_cur;
                z_cur  = tmp_z;
            }
            for (size_t zi = 0u; zi < n_zeros; ++zi) {
                size_t i = zero_idx[zi];
                uint64_t j_cur = lane_j0[i] + step;
                if (check_exact_center_j(ctx, j_cur)) break;
                if (check_exact_center_j(ctx, j_cur - 2ULL)) break;
                lane_active[i] = 0u;
            }
            if (BSGS_ATOMIC_LOAD(&ctx->found)) break;

            const bsgs_cuckoo40_bucket_t *cbuck = ctx->cuckoo40->buckets;
            size_t dummy_sh = 0u;
            for (size_t i = 0u; i < B; ++i) {
                if (!lane_active[i]) continue;
                cuckoo40_hash_fe64(ctx->cuckoo40, z_cur[i], &dummy_sh, &g_b1[i], &g_b2[i], &g_fp[i], &g_sig[i]);
            }
            size_t pf_init = (B < (size_t)BSGS_GIANT_PREFETCH_D) ? B : (size_t)BSGS_GIANT_PREFETCH_D;
            for (size_t i = 0u; i < pf_init; ++i) {
                if (lane_active[i]) {
                    BSGS_PREFETCH_R(&cbuck[g_b1[i]]);
                    BSGS_PREFETCH_R(&cbuck[g_b2[i]]);
                }
            }
            for (size_t i = 0u; i < B; ++i) {
                size_t pf = i + (size_t)BSGS_GIANT_PREFETCH_D;
                if (pf < B && lane_active[pf]) {
                    BSGS_PREFETCH_R(&cbuck[g_b1[pf]]);
                    BSGS_PREFETCH_R(&cbuck[g_b2[pf]]);
                }
                if (!lane_active[i]) continue;
                local_steps++;
                uint32_t seg_ids[64];
                size_t n_hits = cuckoo40_query_prehashed(
                    ctx->cuckoo40, g_b1[i], g_b2[i], g_fp[i], g_sig[i], seg_ids, 64u);
                if (n_hits > 0u) {
                    local_hits += (uint64_t)n_hits;
                    bool hit_found = false;
                    for (size_t h = 0u; h < n_hits; ++h) {
                        if (rescan_segment_for_hit(ctx, seg_ids[h], z_cur[i],
                                                   lane_j0[i] + step, &sc, &local_resc)) {
                            hit_found = true;
                            break;
                        }
                    }
                    if (hit_found) break;
                }
            }
        } else {
            size_t act_cnt = 0u, nz_zeros = 0u;
            for (size_t i = 0u; i < B; ++i) {
                if (lane_active[i] && step < lane_len[i]) {
                    fe64_t dx = fe64_sub(z_cur[i], st64.a_tilde);
                    g_dx[act_cnt] = dx;
                    if (fe64_is_zero(dx)) nz_zeros++;
                    zero_idx[act_cnt] = i;
                    act_cnt++;
                }
            }
            if (act_cnt == 0u) break;
            fe64_batch_inv_scratch(g_inv, g_dx, g_pref, act_cnt, nz_zeros != 0u);
            for (size_t k = 0u; k < act_cnt; ++k) {
                size_t i = zero_idx[k];
                uint64_t j_cur = lane_j0[i] + step;
                if (nz_zeros != 0u && fe64_is_zero(g_dx[k])) {
                    if (check_exact_center_j(ctx, j_cur) || check_exact_center_j(ctx, j_cur - 2ULL)) break;
                    lane_active[i] = 0u;
                    continue;
                }
                fe64_t v = fe64_add(g_inv[k], st64.D_tilde);
                fe64_t s = fe64_sqr(v);
                fe64_t z_nxt = fe64_add(fe64_sub(st64.C_tilde, z_prev[i]), s);
                z_prev[i] = z_cur[i];
                z_cur[i]  = z_nxt;
                local_steps++;
                if (cuckoo40_probe_giant_z(ctx, z_cur[i], j_cur, &sc, &local_hits, &local_resc)) break;
            }
        }
    }

    BSGS_ATOMIC_ADD_U64(&ctx->total_giant_steps, local_steps);
    BSGS_ATOMIC_ADD_U64(&ctx->total_filter_hits, local_hits);
    BSGS_ATOMIC_ADD_U64(&ctx->total_rescan_pts, local_resc);

    free(sc.cur_buf); free(sc.nxt_buf); free(sc.roots);
    free(sc.dx_buf); free(sc.inv_buf); free(sc.pref_buf);
    free(lane_j0); free(lane_len); free(lane_active);
    free(z_prev); free(z_cur); free(g_dx); free(g_inv); free(g_pref);
    free(zero_idx); free(g_b1); free(g_b2); free(g_fp); free(g_sig);
    free(init_jacs); free(init_affs);
    return NULL;
}

static BSGS_NOINLINE bool bsgs_solve_cuckoo40(
    bsgs_ctx_t *ctx,
    uint32_t n_threads,
    double t_total0,
    const bsgs_config_t *cfg,
    bsgs_result_t *out
) {
    bsgs_cuckoo40_t cuckoo40;
    if (!cuckoo40_init(&cuckoo40, ctx->L)) {
        free(ctx->seg_blk_start); free(ctx->seg_blk_end); free(ctx->seg_roots_zw64);
        snprintf(out->error_msg, sizeof(out->error_msg),
                 "out of memory allocating 40-bit Cuckoo filter for L=%llu babies",
                 (unsigned long long)ctx->L);
        return false;
    }
    ctx->cuckoo40 = &cuckoo40;
    uint64_t cuckoo_bytes = (uint64_t)cuckoo40.total_buckets * (uint64_t)sizeof(bsgs_cuckoo40_bucket_t);

#if !defined(_WIN32)
    for (uint32_t sh = 0u; sh < cuckoo40.n_shards; ++sh) {
        pthread_mutex_init(&ctx->shard_mu[sh], NULL);
    }
    pthread_mutex_init(&ctx->result_mu, NULL);
#endif

    double t_baby0 = bsgs_now_ms();
    run_worker_pool_gen(ctx, n_threads, cuckoo40_baby_worker_fn);
    double t_baby1 = bsgs_now_ms();

    uint32_t g_threads = n_threads;
    if ((uint64_t)g_threads > ctx->n_giant) g_threads = (uint32_t)ctx->n_giant;
    if (g_threads < 1u) g_threads = 1u;

    double t_giant0 = bsgs_now_ms();
    run_worker_pool_gen(ctx, g_threads, cuckoo40_giant_worker_fn);
    double t_giant1 = bsgs_now_ms();

    uint32_t cuckoo_shards = cuckoo40.n_shards;
    cuckoo40_free(&cuckoo40);
    ctx->cuckoo40 = NULL;

#if !defined(_WIN32)
    for (uint32_t sh = 0u; sh < cuckoo_shards; ++sh) {
        pthread_mutex_destroy(&ctx->shard_mu[sh]);
    }
    pthread_mutex_destroy(&ctx->result_mu);
#endif

    out->solved                 = ctx->solved;
    out->privkey                = ctx->privkey;
    if (ctx->solved) bsgs_u256_to_compact_hex(out->privkey_hex, &ctx->privkey);
    out->bits                   = cfg->bits;
    out->threads_used           = n_threads;
    out->d_tree                 = ctx->d_tree;
    out->slot_bits              = 40u;
    out->n_segments             = ctx->n_segments;
    out->baby_L                 = ctx->L;
    out->giant_stride_S         = ctx->stride.stride_S;
    out->max_giants             = ctx->n_giant;
    out->baby_points            = (uint64_t)BSGS_ATOMIC_LOAD(&ctx->total_baby_pts);
    out->giant_steps            = (uint64_t)BSGS_ATOMIC_LOAD(&ctx->total_giant_steps);
    out->filter_hits            = (uint64_t)BSGS_ATOMIC_LOAD(&ctx->total_filter_hits);
    out->rescan_points          = (uint64_t)BSGS_ATOMIC_LOAD(&ctx->total_rescan_pts);
    out->filter_bytes           = cuckoo_bytes;
    out->bytes_per_baby         = (ctx->L > 0ULL) ? ((double)out->filter_bytes / (double)ctx->L) : 0.0;
    out->baby_ms                = t_baby1 - t_baby0;
    out->giant_ms               = t_giant1 - t_giant0;
    out->total_ms               = bsgs_now_ms() - t_total0;
    out->baby_m_equiv_per_pt    = 17.0 / 6.0 + 0.8;
    out->giant_m_equiv_per_step = 3.0 + 0.8;

    free(ctx->seg_blk_start);
    free(ctx->seg_blk_end);
    free(ctx->seg_roots_zw64);

    if (!out->solved) {
        snprintf(out->error_msg, sizeof(out->error_msg),
                 "target key not found in interval (exhausted %llu giant steps x +-L=%llu)",
                 (unsigned long long)out->max_giants, (unsigned long long)out->baby_L);
    }
    return out->solved;
}
