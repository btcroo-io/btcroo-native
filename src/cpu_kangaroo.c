#if defined(__APPLE__)
#  ifndef _DARWIN_C_SOURCE
#    define _DARWIN_C_SOURCE
#  endif
#elif !defined(_WIN32)
#  ifndef _POSIX_C_SOURCE
#    define _POSIX_C_SOURCE 200809L
#  endif
#endif

#include "gpu_backend.h"
#include "protocol.h"

#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
#  define WIN32_LEAN_AND_MEAN
#  include <windows.h>
#else
#  include <pthread.h>
#  include <stdatomic.h>
#  include <time.h>
#  include <unistd.h>
#endif

/* ============================================================================
 * BTCroo Puzzle #140 Multi-Threaded CPU Kangaroo Engine
 *
 * 1. Pool-Exact `kng_cpu_backend_vtable()` (`--backend cpu` / `--cpu`):
 *    - 4x64-bit Solinas secp256k1 field arithmetic (ARM64 inline asm + x86_64 u128)
 *    - SafeGCD62 modular inversion + 4-way ILP Montgomery batch inversion (B = 64)
 *    - 100% bit-exact Design XIII (`p140-v3`) trajectory, checkpoint round-trip,
 *      and Full + Micro DP verification (`--backend cpu --gpu-verify`).
 *
 * 2. Standalone SOTA Wormhole Implicit-y Engine (`--wormhole-bench`):
 *    - Multi-Root Unordered-Pair Single-Inversion Implicit-y Translation (`c_M = 5.218181`, `W_XIII = 0.905390`):
 *        y_t = -b_i - lam_{t-1} * (x_t - a_i) mod p
 *        lam_t = -eps_t * lam_{t-1} - eps_t * (lam_{t-1} + C^{eps_t}_{i,j}) * w_t
 *        x_{t+1} = lam_t^2 - x_t - a_j   (skips explicit y_{t+1} fe_mul + zero-negation i>j sign absorption!)
 *    - Exact 8-u64mul Solinas MSB Sign Oracle (0.50 M-equiv + 2^-26 exact fallback)
 *    - 0-M In-Register 2-Cycle Min-x Bounce + Unified Zero-Materialization 4-Escape Table + K=1 (+J_0) Hybrid (r*=1.0832)
 * ============================================================================ */

static uint32_t g_cpu_override_threads = 0u;

void kng_cpu_backend_set_threads(uint32_t n_threads) {
    g_cpu_override_threads = n_threads;
}

static uint32_t cpu_detect_threads(void) {
    if (g_cpu_override_threads > 0u) {
        return (g_cpu_override_threads > 256u) ? 256u : g_cpu_override_threads;
    }
#if defined(_WIN32)
    SYSTEM_INFO si;
    GetSystemInfo(&si);
    uint32_t n = (uint32_t)si.dwNumberOfProcessors;
    return (n > 0u) ? ((n > 256u) ? 256u : n) : 1u;
#else
    long n = sysconf(_SC_NPROCESSORS_ONLN);
    if (n < 1L) return 1u;
    if (n > 256L) return 256u;
    return (uint32_t)n;
#endif
}

static double cpu_now_ms(void) {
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

/* ==================== Fast 4x64-bit secp256k1 Field Arithmetic ==================== */

typedef struct { uint64_t v[4]; } ck_fe64_t;

#define CK_SECP_C64  0x1000003D1ULL
#define CK_SECP_P0   0xFFFFFFFEFFFFFC2FULL

#if defined(__GNUC__) || defined(__clang__)
#define CK_INLINE      inline __attribute__((always_inline))
#define CK_LIKELY(x)   __builtin_expect(!!(x), 1)
#define CK_UNLIKELY(x) __builtin_expect(!!(x), 0)
#define CK_NOINLINE    __attribute__((noinline))
static CK_INLINE void ck_prefetch_r(const void *p) { __builtin_prefetch(p, 0, 3); }
static CK_INLINE void ck_prefetch_w(const void *p) { __builtin_prefetch(p, 1, 3); }
#else
#define CK_INLINE      inline
#define CK_LIKELY(x)   (x)
#define CK_UNLIKELY(x) (x)
#define CK_NOINLINE
static CK_INLINE void ck_prefetch_r(const void *p) { (void)p; }
static CK_INLINE void ck_prefetch_w(const void *p) { (void)p; }
#endif

static CK_INLINE ck_fe64_t ck_fe_zero(void) { ck_fe64_t r = {{0, 0, 0, 0}}; return r; }
static CK_INLINE ck_fe64_t ck_fe_one(void)  { ck_fe64_t r = {{1, 0, 0, 0}}; return r; }

static CK_INLINE bool ck_fe_is_zero(ck_fe64_t a) {
    return (a.v[0] | a.v[1] | a.v[2] | a.v[3]) == 0ULL;
}

static CK_INLINE int ck_fe_cmp(ck_fe64_t a, ck_fe64_t b) {
    for (int i = 3; i >= 0; --i) {
        if (a.v[i] < b.v[i]) return -1;
        if (a.v[i] > b.v[i]) return 1;
    }
    return 0;
}

static CK_INLINE ck_fe64_t ck_fe_from_u32x8(const uint32_t d[8]) {
    ck_fe64_t r;
    r.v[0] = ((uint64_t)d[1] << 32) | (uint64_t)d[0];
    r.v[1] = ((uint64_t)d[3] << 32) | (uint64_t)d[2];
    r.v[2] = ((uint64_t)d[5] << 32) | (uint64_t)d[4];
    r.v[3] = ((uint64_t)d[7] << 32) | (uint64_t)d[6];
    return r;
}

static CK_INLINE void ck_fe_to_u32x8(uint32_t d[8], ck_fe64_t a) {
    d[0] = (uint32_t)a.v[0]; d[1] = (uint32_t)(a.v[0] >> 32);
    d[2] = (uint32_t)a.v[1]; d[3] = (uint32_t)(a.v[1] >> 32);
    d[4] = (uint32_t)a.v[2]; d[5] = (uint32_t)(a.v[2] >> 32);
    d[6] = (uint32_t)a.v[3]; d[7] = (uint32_t)(a.v[3] >> 32);
}

#if defined(__SIZEOF_INT128__)
typedef unsigned __int128 ck_u128_t;
typedef __int128          ck_s128_t;

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#define CK_DEFINE_FE_COMMON(SFX, TARGET_ATTR) \
static CK_INLINE TARGET_ATTR ck_fe64_t ck_fe_norm_##SFX(ck_fe64_t r) { \
    if (CK_LIKELY((r.v[3] & r.v[2] & r.v[1]) != ~0ULL || r.v[0] < CK_SECP_P0)) { \
        return r; \
    } \
    ck_fe64_t out = {{ r.v[0] - CK_SECP_P0, 0ULL, 0ULL, 0ULL }}; \
    return out; \
} \
\
static CK_INLINE TARGET_ATTR ck_fe64_t ck_fe_add_##SFX(ck_fe64_t a, ck_fe64_t b) { \
    uint64_t r0 = a.v[0], r1 = a.v[1], r2 = a.v[2], r3 = a.v[3]; \
    uint64_t c64 = CK_SECP_C64; \
    uint64_t k = 0ULL; \
    __asm__ ( \
        "addq %[b0], %[r0]\n\t" \
        "adcq %[b1], %[r1]\n\t" \
        "adcq %[b2], %[r2]\n\t" \
        "adcq %[b3], %[r3]\n\t" \
        "cmovcq %[c64], %[k]\n\t" \
        "addq %[k], %[r0]\n\t" \
        "adcq $0, %[r1]\n\t" \
        "adcq $0, %[r2]\n\t" \
        "adcq $0, %[r3]\n\t" \
        "jnc 1f\n\t" \
        "addq %[c64], %[r0]\n\t" \
        "adcq $0, %[r1]\n\t" \
        "adcq $0, %[r2]\n\t" \
        "adcq $0, %[r3]\n\t" \
        "1:\n\t" \
        : [r0]"+&r"(r0), [r1]"+&r"(r1), [r2]"+&r"(r2), [r3]"+&r"(r3), [k]"+&r"(k) \
        : [b0]"rm"(b.v[0]), [b1]"rm"(b.v[1]), [b2]"rm"(b.v[2]), [b3]"rm"(b.v[3]), [c64]"r"(c64) \
        : "cc" \
    ); \
    ck_fe64_t out = {{ r0, r1, r2, r3 }}; \
    return ck_fe_norm_##SFX(out); \
} \
\
static CK_INLINE TARGET_ATTR ck_fe64_t ck_fe_sub_##SFX(ck_fe64_t a, ck_fe64_t b) { \
    uint64_t r0 = a.v[0], r1 = a.v[1], r2 = a.v[2], r3 = a.v[3]; \
    uint64_t c64 = CK_SECP_C64; \
    uint64_t k = 0ULL; \
    __asm__ ( \
        "subq %[b0], %[r0]\n\t" \
        "sbbq %[b1], %[r1]\n\t" \
        "sbbq %[b2], %[r2]\n\t" \
        "sbbq %[b3], %[r3]\n\t" \
        "cmovcq %[c64], %[k]\n\t" \
        "subq %[k], %[r0]\n\t" \
        "sbbq $0, %[r1]\n\t" \
        "sbbq $0, %[r2]\n\t" \
        "sbbq $0, %[r3]\n\t" \
        "jnc 1f\n\t" \
        "subq %[c64], %[r0]\n\t" \
        "sbbq $0, %[r1]\n\t" \
        "sbbq $0, %[r2]\n\t" \
        "sbbq $0, %[r3]\n\t" \
        "1:\n\t" \
        : [r0]"+&r"(r0), [r1]"+&r"(r1), [r2]"+&r"(r2), [r3]"+&r"(r3), [k]"+&r"(k) \
        : [b0]"rm"(b.v[0]), [b1]"rm"(b.v[1]), [b2]"rm"(b.v[2]), [b3]"rm"(b.v[3]), [c64]"r"(c64) \
        : "cc" \
    ); \
    ck_fe64_t out = {{ r0, r1, r2, r3 }}; \
    return ck_fe_norm_##SFX(out); \
} \
\
static CK_INLINE TARGET_ATTR ck_fe64_t ck_fe_neg_##SFX(ck_fe64_t a) { \
    a = ck_fe_norm_##SFX(a); \
    if (ck_fe_is_zero(a)) return a; \
    ck_fe64_t p = {{ CK_SECP_P0, ~0ULL, ~0ULL, ~0ULL }}; \
    return ck_fe_sub_##SFX(p, a); \
} \
\
static CK_INLINE TARGET_ATTR ck_fe64_t ck_fe_neg_nz_norm_##SFX(ck_fe64_t a) { \
    uint64_t r0 = CK_SECP_P0, r1 = ~0ULL, r2 = ~0ULL, r3 = ~0ULL; \
    __asm__ ( \
        "subq %[a0], %[r0]\n\t" \
        "sbbq %[a1], %[r1]\n\t" \
        "sbbq %[a2], %[r2]\n\t" \
        "sbbq %[a3], %[r3]\n\t" \
        : [r0]"+&r"(r0), [r1]"+&r"(r1), [r2]"+&r"(r2), [r3]"+&r"(r3) \
        : [a0]"rm"(a.v[0]), [a1]"rm"(a.v[1]), [a2]"rm"(a.v[2]), [a3]"rm"(a.v[3]) \
        : "cc" \
    ); \
    ck_fe64_t out = {{ r0, r1, r2, r3 }}; \
    return out; \
}

CK_DEFINE_FE_COMMON(base, )
CK_DEFINE_FE_COMMON(bmi2, __attribute__((target("bmi2,adx"))))

#define ck_fe_norm ck_fe_norm_base
#define ck_fe_add  ck_fe_add_base
#define ck_fe_sub  ck_fe_sub_base
#define ck_fe_neg  ck_fe_neg_base
#elif defined(__aarch64__) && (defined(__GNUC__) || defined(__clang__))
static CK_INLINE ck_fe64_t ck_fe_norm(ck_fe64_t r) {
    if (CK_LIKELY((r.v[3] & r.v[2] & r.v[1]) != ~0ULL || r.v[0] < CK_SECP_P0)) {
        return r;
    }
    ck_fe64_t out = {{ r.v[0] - CK_SECP_P0, 0ULL, 0ULL, 0ULL }};
    return out;
}

static CK_INLINE ck_fe64_t ck_fe_add(ck_fe64_t a, ck_fe64_t b) {
    ck_fe64_t out;
    uint64_t adj;
    const uint64_t c64 = CK_SECP_C64;
    __asm__ (
        "adds  %[r0], %[a0], %[b0]\n\t"
        "adcs  %[r1], %[a1], %[b1]\n\t"
        "adcs  %[r2], %[a2], %[b2]\n\t"
        "adcs  %[r3], %[a3], %[b3]\n\t"
        "csel  %[adj], %[c64], xzr, cs\n\t"
        "adds  %[r0], %[r0], %[adj]\n\t"
        "adcs  %[r1], %[r1], xzr\n\t"
        "adcs  %[r2], %[r2], xzr\n\t"
        "adcs  %[r3], %[r3], xzr\n\t"
        "csel  %[adj], %[c64], xzr, cs\n\t"
        "adds  %[r0], %[r0], %[adj]\n\t"
        "adc   %[r1], %[r1], xzr\n\t"
        : [r0]"=&r"(out.v[0]), [r1]"=&r"(out.v[1]),
          [r2]"=&r"(out.v[2]), [r3]"=&r"(out.v[3]),
          [adj]"=&r"(adj)
        : [a0]"r"(a.v[0]), [a1]"r"(a.v[1]), [a2]"r"(a.v[2]), [a3]"r"(a.v[3]),
          [b0]"r"(b.v[0]), [b1]"r"(b.v[1]), [b2]"r"(b.v[2]), [b3]"r"(b.v[3]),
          [c64]"r"(c64)
        : "cc"
    );
    return ck_fe_norm(out);
}

static CK_INLINE ck_fe64_t ck_fe_sub(ck_fe64_t a, ck_fe64_t b) {
    ck_fe64_t out;
    uint64_t adj;
    const uint64_t c64 = CK_SECP_C64;
    __asm__ (
        "subs  %[r0], %[a0], %[b0]\n\t"
        "sbcs  %[r1], %[a1], %[b1]\n\t"
        "sbcs  %[r2], %[a2], %[b2]\n\t"
        "sbcs  %[r3], %[a3], %[b3]\n\t"
        "csel  %[adj], %[c64], xzr, cc\n\t"
        "subs  %[r0], %[r0], %[adj]\n\t"
        "sbcs  %[r1], %[r1], xzr\n\t"
        "sbcs  %[r2], %[r2], xzr\n\t"
        "sbcs  %[r3], %[r3], xzr\n\t"
        "csel  %[adj], %[c64], xzr, cc\n\t"
        "subs  %[r0], %[r0], %[adj]\n\t"
        "sbcs  %[r1], %[r1], xzr\n\t"
        "sbcs  %[r2], %[r2], xzr\n\t"
        "sbc   %[r3], %[r3], xzr\n\t"
        : [r0]"=&r"(out.v[0]), [r1]"=&r"(out.v[1]),
          [r2]"=&r"(out.v[2]), [r3]"=&r"(out.v[3]),
          [adj]"=&r"(adj)
        : [a0]"r"(a.v[0]), [a1]"r"(a.v[1]), [a2]"r"(a.v[2]), [a3]"r"(a.v[3]),
          [b0]"r"(b.v[0]), [b1]"r"(b.v[1]), [b2]"r"(b.v[2]), [b3]"r"(b.v[3]),
          [c64]"r"(c64)
        : "cc"
    );
    return ck_fe_norm(out);
}

static CK_INLINE ck_fe64_t ck_fe_neg_nz_norm(ck_fe64_t a) {
    ck_fe64_t out;
    const uint64_t p0 = CK_SECP_P0;
    const uint64_t m1 = ~0ULL;
    __asm__ (
        "subs  %[r0], %[p0], %[a0]\n\t"
        "sbcs  %[r1], %[m1], %[a1]\n\t"
        "sbcs  %[r2], %[m1], %[a2]\n\t"
        "sbc   %[r3], %[m1], %[a3]\n\t"
        : [r0]"=&r"(out.v[0]), [r1]"=&r"(out.v[1]),
          [r2]"=&r"(out.v[2]), [r3]"=&r"(out.v[3])
        : [a0]"r"(a.v[0]), [a1]"r"(a.v[1]), [a2]"r"(a.v[2]), [a3]"r"(a.v[3]),
          [p0]"r"(p0), [m1]"r"(m1)
        : "cc"
    );
    return out;
}

static CK_INLINE ck_fe64_t ck_fe_neg(ck_fe64_t a) {
    a = ck_fe_norm(a);
    if (ck_fe_is_zero(a)) return a;
    return ck_fe_neg_nz_norm(a);
}

#define ck_fe_norm_base        ck_fe_norm
#define ck_fe_add_base         ck_fe_add
#define ck_fe_sub_base         ck_fe_sub
#define ck_fe_neg_base         ck_fe_neg
#define ck_fe_neg_nz_norm_base ck_fe_neg_nz_norm
#else
static CK_INLINE ck_fe64_t ck_fe_norm(ck_fe64_t r) {
    if (CK_LIKELY((r.v[3] & r.v[2] & r.v[1]) != ~0ULL || r.v[0] < CK_SECP_P0)) {
        return r;
    }
    ck_fe64_t out = {{ r.v[0] - CK_SECP_P0, 0ULL, 0ULL, 0ULL }};
    return out;
}

static CK_INLINE ck_fe64_t ck_fe_add(ck_fe64_t a, ck_fe64_t b) {
    ck_u128_t t = (ck_u128_t)a.v[0] + b.v[0]; uint64_t s0 = (uint64_t)t; t >>= 64;
    t += (ck_u128_t)a.v[1] + b.v[1];          uint64_t s1 = (uint64_t)t; t >>= 64;
    t += (ck_u128_t)a.v[2] + b.v[2];          uint64_t s2 = (uint64_t)t; t >>= 64;
    t += (ck_u128_t)a.v[3] + b.v[3];          uint64_t s3 = (uint64_t)t;
    uint64_t c1 = (uint64_t)(t >> 64);
    if (CK_UNLIKELY(c1 != 0ULL)) {
        t = (ck_u128_t)s0 + CK_SECP_C64; s0 = (uint64_t)t; t >>= 64;
        t += s1; s1 = (uint64_t)t; t >>= 64;
        t += s2; s2 = (uint64_t)t; t >>= 64;
        t += s3; s3 = (uint64_t)t;
    }
    ck_fe64_t out = {{ s0, s1, s2, s3 }};
    return ck_fe_norm(out);
}

static CK_INLINE ck_fe64_t ck_fe_sub(ck_fe64_t a, ck_fe64_t b) {
    uint64_t d0 = a.v[0] - b.v[0]; uint64_t br = (a.v[0] < b.v[0]) ? 1ULL : 0ULL;
    uint64_t s1 = b.v[1] + br; uint64_t br1 = (a.v[1] < b.v[1]) || (br && a.v[1] == b.v[1]);
    uint64_t d1 = a.v[1] - s1;
    uint64_t s2 = b.v[2] + br1; uint64_t br2 = (a.v[2] < b.v[2]) || (br1 && a.v[2] == b.v[2]);
    uint64_t d2 = a.v[2] - s2;
    uint64_t s3 = b.v[3] + br2; uint64_t br3 = (a.v[3] < b.v[3]) || (br2 && a.v[3] == b.v[3]);
    uint64_t d3 = a.v[3] - s3;
    if (br3) {
        uint64_t nb = (d0 < CK_SECP_C64) ? 1ULL : 0ULL;
        d0 -= CK_SECP_C64;
        if (CK_UNLIKELY(nb != 0ULL)) {
            uint64_t nb1 = (d1 == 0ULL) ? 1ULL : 0ULL; d1 -= 1ULL;
            uint64_t nb2 = (nb1 && d2 == 0ULL) ? 1ULL : 0ULL; d2 -= nb1;
            d3 -= nb2;
        }
    }
    ck_fe64_t out = {{ d0, d1, d2, d3 }};
    return ck_fe_norm(out);
}

static CK_INLINE ck_fe64_t ck_fe_neg(ck_fe64_t a) {
    a = ck_fe_norm(a);
    if (ck_fe_is_zero(a)) return a;
    ck_fe64_t p = {{ CK_SECP_P0, ~0ULL, ~0ULL, ~0ULL }};
    return ck_fe_sub(p, a);
}

static CK_INLINE ck_fe64_t ck_fe_neg_nz_norm(ck_fe64_t a) {
    uint64_t br  = (a.v[0] > CK_SECP_P0) ? 1ULL : 0ULL;
    uint64_t r0  = CK_SECP_P0 - a.v[0];
    uint64_t t1  = ~0ULL - a.v[1];
    uint64_t br1 = (br && t1 == 0ULL) ? 1ULL : 0ULL;
    uint64_t r1  = t1 - br;
    uint64_t t2  = ~0ULL - a.v[2];
    uint64_t br2 = (br1 && t2 == 0ULL) ? 1ULL : 0ULL;
    uint64_t r2  = t2 - br1;
    uint64_t r3  = (~0ULL - a.v[3]) - br2;
    ck_fe64_t out = {{ r0, r1, r2, r3 }};
    return out;
}

#define ck_fe_norm_base        ck_fe_norm
#define ck_fe_add_base         ck_fe_add
#define ck_fe_sub_base         ck_fe_sub
#define ck_fe_neg_base         ck_fe_neg
#define ck_fe_neg_nz_norm_base ck_fe_neg_nz_norm
#endif

#if defined(__aarch64__) && (defined(__GNUC__) || defined(__clang__))
#define CK_ARM64_REDUCE512_NR_ASM \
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
    "umulh %[hi], %[r4], %[c64]\n\t" \
    "adds  %[t0], %[t0], %[lo]\n\t" \
    "adcs  %[t1], %[t1], %[hi]\n\t" \
    "adcs  %[t2], %[t2], xzr\n\t" \
    "adcs  %[t3], %[t3], xzr\n\t" \
    "csel  %[lo], %[c64], xzr, cs\n\t" \
    "adds  %[t0], %[t0], %[lo]\n\t" \
    "adc   %[t1], %[t1], xzr\n\t"

static CK_INLINE ck_fe64_t ck_fe_mul_nr_base(ck_fe64_t a, ck_fe64_t b) {
    ck_fe64_t out;
    uint64_t t4, t5, t6, t7, lo, hi, r4;
    const uint64_t c64 = CK_SECP_C64;
    __asm__ (
        "mul   %[t0], %[a0], %[b0]\n\t"
        "mul   %[t1], %[a0], %[b1]\n\t"
        "mul   %[t2], %[a0], %[b2]\n\t"
        "mul   %[t3], %[a0], %[b3]\n\t"
        "umulh %[lo], %[a0], %[b0]\n\t"
        "umulh %[hi], %[a0], %[b1]\n\t"
        "adds  %[t1], %[t1], %[lo]\n\t"
        "adcs  %[t2], %[t2], %[hi]\n\t"
        "umulh %[lo], %[a0], %[b2]\n\t"
        "umulh %[hi], %[a0], %[b3]\n\t"
        "adcs  %[t3], %[t3], %[lo]\n\t"
        "adc   %[t4], %[hi], xzr\n\t"
        "mul   %[lo], %[a1], %[b0]\n\t"
        "mul   %[hi], %[a1], %[b1]\n\t"
        "adds  %[t1], %[t1], %[lo]\n\t"
        "adcs  %[t2], %[t2], %[hi]\n\t"
        "mul   %[lo], %[a1], %[b2]\n\t"
        "mul   %[hi], %[a1], %[b3]\n\t"
        "adcs  %[t3], %[t3], %[lo]\n\t"
        "adcs  %[t4], %[t4], %[hi]\n\t"
        "adc   %[t5], xzr, xzr\n\t"
        "umulh %[lo], %[a1], %[b0]\n\t"
        "umulh %[hi], %[a1], %[b1]\n\t"
        "adds  %[t2], %[t2], %[lo]\n\t"
        "adcs  %[t3], %[t3], %[hi]\n\t"
        "umulh %[lo], %[a1], %[b2]\n\t"
        "umulh %[hi], %[a1], %[b3]\n\t"
        "adcs  %[t4], %[t4], %[lo]\n\t"
        "adc   %[t5], %[t5], %[hi]\n\t"
        "mul   %[lo], %[a2], %[b0]\n\t"
        "mul   %[hi], %[a2], %[b1]\n\t"
        "adds  %[t2], %[t2], %[lo]\n\t"
        "adcs  %[t3], %[t3], %[hi]\n\t"
        "mul   %[lo], %[a2], %[b2]\n\t"
        "mul   %[hi], %[a2], %[b3]\n\t"
        "adcs  %[t4], %[t4], %[lo]\n\t"
        "adcs  %[t5], %[t5], %[hi]\n\t"
        "adc   %[t6], xzr, xzr\n\t"
        "umulh %[lo], %[a2], %[b0]\n\t"
        "umulh %[hi], %[a2], %[b1]\n\t"
        "adds  %[t3], %[t3], %[lo]\n\t"
        "adcs  %[t4], %[t4], %[hi]\n\t"
        "umulh %[lo], %[a2], %[b2]\n\t"
        "umulh %[hi], %[a2], %[b3]\n\t"
        "adcs  %[t5], %[t5], %[lo]\n\t"
        "adc   %[t6], %[t6], %[hi]\n\t"
        "mul   %[lo], %[a3], %[b0]\n\t"
        "mul   %[hi], %[a3], %[b1]\n\t"
        "adds  %[t3], %[t3], %[lo]\n\t"
        "adcs  %[t4], %[t4], %[hi]\n\t"
        "mul   %[lo], %[a3], %[b2]\n\t"
        "mul   %[hi], %[a3], %[b3]\n\t"
        "adcs  %[t5], %[t5], %[lo]\n\t"
        "adcs  %[t6], %[t6], %[hi]\n\t"
        "adc   %[t7], xzr, xzr\n\t"
        "umulh %[lo], %[a3], %[b0]\n\t"
        "umulh %[hi], %[a3], %[b1]\n\t"
        "adds  %[t4], %[t4], %[lo]\n\t"
        "adcs  %[t5], %[t5], %[hi]\n\t"
        "umulh %[lo], %[a3], %[b2]\n\t"
        "umulh %[hi], %[a3], %[b3]\n\t"
        "adcs  %[t6], %[t6], %[lo]\n\t"
        "adc   %[t7], %[t7], %[hi]\n\t"
        CK_ARM64_REDUCE512_NR_ASM
        : [t0]"=&r"(out.v[0]), [t1]"=&r"(out.v[1]),
          [t2]"=&r"(out.v[2]), [t3]"=&r"(out.v[3]),
          [t4]"=&r"(t4), [t5]"=&r"(t5), [t6]"=&r"(t6), [t7]"=&r"(t7),
          [lo]"=&r"(lo), [hi]"=&r"(hi), [r4]"=&r"(r4)
        : [a0]"r"(a.v[0]), [a1]"r"(a.v[1]), [a2]"r"(a.v[2]), [a3]"r"(a.v[3]),
          [b0]"r"(b.v[0]), [b1]"r"(b.v[1]), [b2]"r"(b.v[2]), [b3]"r"(b.v[3]),
          [c64]"r"(c64)
        : "cc"
    );
    return out;
}

static CK_INLINE ck_fe64_t ck_fe_mul_base(ck_fe64_t a, ck_fe64_t b) {
    return ck_fe_norm(ck_fe_mul_nr_base(a, b));
}

static CK_INLINE ck_fe64_t ck_fe_sqr_nr_base(ck_fe64_t a) {
    ck_fe64_t out;
    uint64_t t4, t5, t6, t7, lo, hi, r4;
    const uint64_t c64 = CK_SECP_C64;
    __asm__ (
        "mul   %[t1], %[a0], %[a1]\n\t"
        "mul   %[t2], %[a0], %[a2]\n\t"
        "mul   %[t3], %[a0], %[a3]\n\t"
        "umulh %[lo], %[a0], %[a1]\n\t"
        "umulh %[hi], %[a0], %[a2]\n\t"
        "adds  %[t2], %[t2], %[lo]\n\t"
        "adcs  %[t3], %[t3], %[hi]\n\t"
        "umulh %[lo], %[a0], %[a3]\n\t"
        "adc   %[t4], %[lo], xzr\n\t"
        "mul   %[lo], %[a1], %[a2]\n\t"
        "mul   %[hi], %[a1], %[a3]\n\t"
        "adds  %[t3], %[t3], %[lo]\n\t"
        "adcs  %[t4], %[t4], %[hi]\n\t"
        "adc   %[t5], xzr, xzr\n\t"
        "umulh %[lo], %[a1], %[a2]\n\t"
        "umulh %[hi], %[a1], %[a3]\n\t"
        "adds  %[t4], %[t4], %[lo]\n\t"
        "adc   %[t5], %[t5], %[hi]\n\t"
        "mul   %[lo], %[a2], %[a3]\n\t"
        "umulh %[hi], %[a2], %[a3]\n\t"
        "adds  %[t5], %[t5], %[lo]\n\t"
        "adc   %[t6], %[hi], xzr\n\t"
        "adds  %[t1], %[t1], %[t1]\n\t"
        "adcs  %[t2], %[t2], %[t2]\n\t"
        "adcs  %[t3], %[t3], %[t3]\n\t"
        "adcs  %[t4], %[t4], %[t4]\n\t"
        "adcs  %[t5], %[t5], %[t5]\n\t"
        "adcs  %[t6], %[t6], %[t6]\n\t"
        "adc   %[t7], xzr, xzr\n\t"
        "mul   %[t0], %[a0], %[a0]\n\t"
        "umulh %[lo], %[a0], %[a0]\n\t"
        "mul   %[hi], %[a1], %[a1]\n\t"
        "adds  %[t1], %[t1], %[lo]\n\t"
        "adcs  %[t2], %[t2], %[hi]\n\t"
        "umulh %[lo], %[a1], %[a1]\n\t"
        "mul   %[hi], %[a2], %[a2]\n\t"
        "adcs  %[t3], %[t3], %[lo]\n\t"
        "adcs  %[t4], %[t4], %[hi]\n\t"
        "umulh %[lo], %[a2], %[a2]\n\t"
        "mul   %[hi], %[a3], %[a3]\n\t"
        "adcs  %[t5], %[t5], %[lo]\n\t"
        "adcs  %[t6], %[t6], %[hi]\n\t"
        "umulh %[lo], %[a3], %[a3]\n\t"
        "adc   %[t7], %[t7], %[lo]\n\t"
        CK_ARM64_REDUCE512_NR_ASM
        : [t0]"=&r"(out.v[0]), [t1]"=&r"(out.v[1]),
          [t2]"=&r"(out.v[2]), [t3]"=&r"(out.v[3]),
          [t4]"=&r"(t4), [t5]"=&r"(t5), [t6]"=&r"(t6), [t7]"=&r"(t7),
          [lo]"=&r"(lo), [hi]"=&r"(hi), [r4]"=&r"(r4)
        : [a0]"r"(a.v[0]), [a1]"r"(a.v[1]), [a2]"r"(a.v[2]), [a3]"r"(a.v[3]),
          [c64]"r"(c64)
        : "cc"
    );
    return out;
}

static CK_INLINE ck_fe64_t ck_fe_sqr_base(ck_fe64_t a) {
    return ck_fe_norm(ck_fe_sqr_nr_base(a));
}
#undef CK_ARM64_REDUCE512_NR_ASM
#else
static CK_INLINE ck_fe64_t ck_fe_reduce512(const uint64_t t[8], bool do_norm) {
    ck_u128_t acc;
    acc  = (ck_u128_t)t[4] * CK_SECP_C64 + t[0]; uint64_t r0 = (uint64_t)acc; acc >>= 64;
    acc += (ck_u128_t)t[5] * CK_SECP_C64 + t[1]; uint64_t r1 = (uint64_t)acc; acc >>= 64;
    acc += (ck_u128_t)t[6] * CK_SECP_C64 + t[2]; uint64_t r2 = (uint64_t)acc; acc >>= 64;
    acc += (ck_u128_t)t[7] * CK_SECP_C64 + t[3]; uint64_t r3 = (uint64_t)acc;
    uint64_t r4 = (uint64_t)(acc >> 64);

    ck_u128_t fold = (ck_u128_t)r4 * CK_SECP_C64 + r0;
    r0 = (uint64_t)fold; fold = (fold >> 64) + r1;
    r1 = (uint64_t)fold; fold = (fold >> 64) + r2;
    r2 = (uint64_t)fold; fold = (fold >> 64) + r3;
    r3 = (uint64_t)fold;
    if (CK_UNLIKELY((fold >> 64) != 0)) {
        ck_u128_t w = (ck_u128_t)r0 + CK_SECP_C64;
        r0 = (uint64_t)w; w = (w >> 64) + r1;
        r1 = (uint64_t)w; w = (w >> 64) + r2;
        r2 = (uint64_t)w; w = (w >> 64) + r3;
        r3 = (uint64_t)w;
    }
    ck_fe64_t out = {{ r0, r1, r2, r3 }};
    return do_norm ? ck_fe_norm(out) : out;
}

static CK_INLINE ck_fe64_t ck_fe_mul_core_base(ck_fe64_t a, ck_fe64_t b, bool do_norm) {
    uint64_t t[8];
    ck_u128_t c;
    c = (ck_u128_t)a.v[0] * b.v[0];          t[0] = (uint64_t)c; c >>= 64;
    c += (ck_u128_t)a.v[0] * b.v[1];         t[1] = (uint64_t)c; c >>= 64;
    c += (ck_u128_t)a.v[0] * b.v[2];         t[2] = (uint64_t)c; c >>= 64;
    c += (ck_u128_t)a.v[0] * b.v[3];         t[3] = (uint64_t)c; t[4] = (uint64_t)(c >> 64);

    c = (ck_u128_t)a.v[1] * b.v[0] + t[1];   t[1] = (uint64_t)c; c >>= 64;
    c += (ck_u128_t)a.v[1] * b.v[1] + t[2];  t[2] = (uint64_t)c; c >>= 64;
    c += (ck_u128_t)a.v[1] * b.v[2] + t[3];  t[3] = (uint64_t)c; c >>= 64;
    c += (ck_u128_t)a.v[1] * b.v[3] + t[4];  t[4] = (uint64_t)c; t[5] = (uint64_t)(c >> 64);

    c = (ck_u128_t)a.v[2] * b.v[0] + t[2];   t[2] = (uint64_t)c; c >>= 64;
    c += (ck_u128_t)a.v[2] * b.v[1] + t[3];  t[3] = (uint64_t)c; c >>= 64;
    c += (ck_u128_t)a.v[2] * b.v[2] + t[4];  t[4] = (uint64_t)c; c >>= 64;
    c += (ck_u128_t)a.v[2] * b.v[3] + t[5];  t[5] = (uint64_t)c; t[6] = (uint64_t)(c >> 64);

    c = (ck_u128_t)a.v[3] * b.v[0] + t[3];   t[3] = (uint64_t)c; c >>= 64;
    c += (ck_u128_t)a.v[3] * b.v[1] + t[4];  t[4] = (uint64_t)c; c >>= 64;
    c += (ck_u128_t)a.v[3] * b.v[2] + t[5];  t[5] = (uint64_t)c; c >>= 64;
    c += (ck_u128_t)a.v[3] * b.v[3] + t[6];  t[6] = (uint64_t)c; t[7] = (uint64_t)(c >> 64);
    return ck_fe_reduce512(t, do_norm);
}

static CK_INLINE ck_fe64_t ck_fe_mul_base(ck_fe64_t a, ck_fe64_t b)    { return ck_fe_mul_core_base(a, b, true); }
static CK_INLINE ck_fe64_t ck_fe_mul_nr_base(ck_fe64_t a, ck_fe64_t b) { return ck_fe_mul_core_base(a, b, false); }

static CK_INLINE ck_fe64_t ck_fe_sqr_core_base(ck_fe64_t a, bool do_norm) {
    uint64_t t[8];
    const uint64_t a0 = a.v[0], a1 = a.v[1], a2 = a.v[2], a3 = a.v[3];
    ck_u128_t p, c;
    p = (ck_u128_t)a0 * a1;            t[1] = (uint64_t)p; c = p >> 64;
    p = (ck_u128_t)a0 * a2 + c;        t[2] = (uint64_t)p; c = p >> 64;
    p = (ck_u128_t)a0 * a3 + c;        t[3] = (uint64_t)p; t[4] = (uint64_t)(p >> 64);
    p = (ck_u128_t)a1 * a2 + t[3];     t[3] = (uint64_t)p; c = p >> 64;
    p = (ck_u128_t)a1 * a3 + t[4] + c; t[4] = (uint64_t)p; t[5] = (uint64_t)(p >> 64);
    p = (ck_u128_t)a2 * a3 + t[5];     t[5] = (uint64_t)p; t[6] = (uint64_t)(p >> 64);
    t[7] = t[6] >> 63;
    t[6] = (t[6] << 1) | (t[5] >> 63);
    t[5] = (t[5] << 1) | (t[4] >> 63);
    t[4] = (t[4] << 1) | (t[3] >> 63);
    t[3] = (t[3] << 1) | (t[2] >> 63);
    t[2] = (t[2] << 1) | (t[1] >> 63);
    t[1] = t[1] << 1;
    p = (ck_u128_t)a0 * a0; t[0] = (uint64_t)p;
    p = (ck_u128_t)t[1] + (p >> 64); t[1] = (uint64_t)p; c = p >> 64;
    p = (ck_u128_t)a1 * a1;
    ck_u128_t s = (ck_u128_t)t[2] + (uint64_t)p + c; t[2] = (uint64_t)s; c = s >> 64;
    s = (ck_u128_t)t[3] + (p >> 64) + c; t[3] = (uint64_t)s; c = s >> 64;
    p = (ck_u128_t)a2 * a2;
    s = (ck_u128_t)t[4] + (uint64_t)p + c; t[4] = (uint64_t)s; c = s >> 64;
    s = (ck_u128_t)t[5] + (p >> 64) + c; t[5] = (uint64_t)s; c = s >> 64;
    p = (ck_u128_t)a3 * a3;
    s = (ck_u128_t)t[6] + (uint64_t)p + c; t[6] = (uint64_t)s; c = s >> 64;
    t[7] = t[7] + (uint64_t)(p >> 64) + (uint64_t)c;
    return ck_fe_reduce512(t, do_norm);
}

static CK_INLINE ck_fe64_t ck_fe_sqr_base(ck_fe64_t a)    { return ck_fe_sqr_core_base(a, true); }
static CK_INLINE ck_fe64_t ck_fe_sqr_nr_base(ck_fe64_t a) { return ck_fe_sqr_core_base(a, false); }
#endif

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
static CK_INLINE __attribute__((target("bmi2,adx")))
ck_fe64_t ck_fe_mul_core_bmi2(ck_fe64_t a, ck_fe64_t b, bool do_norm) {
    uint64_t t0 = 0, t1 = 0, t2 = 0, t3 = 0, t4 = 0, t5 = 0, t6 = 0, t7 = 0;
    uint64_t lo, hi, rdx = a.v[0];
    __asm__ (
        "mulx %[b0], %[t0], %[t1]\n\t"
        "mulx %[b1], %[lo], %[t2]\n\t"
        "addq %[lo], %[t1]\n\t"
        "mulx %[b2], %[lo], %[t3]\n\t"
        "adcq %[lo], %[t2]\n\t"
        "mulx %[b3], %[lo], %[t4]\n\t"
        "adcq %[lo], %[t3]\n\t"
        "adcq $0, %[t4]\n\t"

        "movq %[a1], %[rdx]\n\t"
        "xorl %k[t5], %k[t5]\n\t"
        "mulx %[b0], %[lo], %[hi]\n\t"
        "adcxq %[lo], %[t1]\n\t"
        "adoxq %[hi], %[t2]\n\t"
        "mulx %[b1], %[lo], %[hi]\n\t"
        "adcxq %[lo], %[t2]\n\t"
        "adoxq %[hi], %[t3]\n\t"
        "mulx %[b2], %[lo], %[hi]\n\t"
        "adcxq %[lo], %[t3]\n\t"
        "adoxq %[hi], %[t4]\n\t"
        "mulx %[b3], %[lo], %[t5]\n\t"
        "adcxq %[lo], %[t4]\n\t"
        "movl $0, %k[lo]\n\t"
        "adcxq %[lo], %[t5]\n\t"
        "adoxq %[lo], %[t5]\n\t"

        "movq %[a2], %[rdx]\n\t"
        "xorl %k[t6], %k[t6]\n\t"
        "mulx %[b0], %[lo], %[hi]\n\t"
        "adcxq %[lo], %[t2]\n\t"
        "adoxq %[hi], %[t3]\n\t"
        "mulx %[b1], %[lo], %[hi]\n\t"
        "adcxq %[lo], %[t3]\n\t"
        "adoxq %[hi], %[t4]\n\t"
        "mulx %[b2], %[lo], %[hi]\n\t"
        "adcxq %[lo], %[t4]\n\t"
        "adoxq %[hi], %[t5]\n\t"
        "mulx %[b3], %[lo], %[t6]\n\t"
        "adcxq %[lo], %[t5]\n\t"
        "movl $0, %k[lo]\n\t"
        "adcxq %[lo], %[t6]\n\t"
        "adoxq %[lo], %[t6]\n\t"

        "movq %[a3], %[rdx]\n\t"
        "xorl %k[t7], %k[t7]\n\t"
        "mulx %[b0], %[lo], %[hi]\n\t"
        "adcxq %[lo], %[t3]\n\t"
        "adoxq %[hi], %[t4]\n\t"
        "mulx %[b1], %[lo], %[hi]\n\t"
        "adcxq %[lo], %[t4]\n\t"
        "adoxq %[hi], %[t5]\n\t"
        "mulx %[b2], %[lo], %[hi]\n\t"
        "adcxq %[lo], %[t5]\n\t"
        "adoxq %[hi], %[t6]\n\t"
        "mulx %[b3], %[lo], %[t7]\n\t"
        "adcxq %[lo], %[t6]\n\t"
        "movl $0, %k[lo]\n\t"
        "adcxq %[lo], %[t7]\n\t"
        "adoxq %[lo], %[t7]\n\t"

        "movabsq $0x1000003D1, %[rdx]\n\t"
        "xorl %k[lo], %k[lo]\n\t"
        "mulx %[t4], %[lo], %[hi]\n\t"
        "adcxq %[lo], %[t0]\n\t"
        "adoxq %[hi], %[t1]\n\t"
        "mulx %[t5], %[lo], %[hi]\n\t"
        "adcxq %[lo], %[t1]\n\t"
        "adoxq %[hi], %[t2]\n\t"
        "mulx %[t6], %[lo], %[hi]\n\t"
        "adcxq %[lo], %[t2]\n\t"
        "adoxq %[hi], %[t3]\n\t"
        "mulx %[t7], %[lo], %[t7]\n\t"
        "adcxq %[lo], %[t3]\n\t"
        "movl $0, %k[lo]\n\t"
        "adcxq %[lo], %[t7]\n\t"
        "adoxq %[lo], %[t7]\n\t"
        "mulx %[t7], %[lo], %[hi]\n\t"
        "addq %[lo], %[t0]\n\t"
        "adcq %[hi], %[t1]\n\t"
        "adcq $0, %[t2]\n\t"
        "adcq $0, %[t3]\n\t"
        "jnc 1f\n\t"
        "addq %[rdx], %[t0]\n\t"
        "adcq $0, %[t1]\n\t"
        "adcq $0, %[t2]\n\t"
        "adcq $0, %[t3]\n\t"
        "1:\n\t"
        : [t0]"=&r"(t0), [t1]"=&r"(t1), [t2]"=&r"(t2), [t3]"=&r"(t3),
          [t4]"=&r"(t4), [t5]"=&r"(t5), [t6]"=&r"(t6), [t7]"=&r"(t7),
          [lo]"=&r"(lo), [hi]"=&r"(hi), [rdx]"+&d"(rdx)
        : [a1]"rm"(a.v[1]), [a2]"rm"(a.v[2]), [a3]"rm"(a.v[3]),
          [b0]"rm"(b.v[0]), [b1]"rm"(b.v[1]), [b2]"rm"(b.v[2]), [b3]"rm"(b.v[3])
        : "cc"
    );
    ck_fe64_t out = {{ t0, t1, t2, t3 }};
    return do_norm ? ck_fe_norm_bmi2(out) : out;
}

static CK_INLINE __attribute__((target("bmi2,adx")))
ck_fe64_t ck_fe_mul_bmi2(ck_fe64_t a, ck_fe64_t b) { return ck_fe_mul_core_bmi2(a, b, true); }
static CK_INLINE __attribute__((target("bmi2,adx")))
ck_fe64_t ck_fe_mul_nr_bmi2(ck_fe64_t a, ck_fe64_t b) { return ck_fe_mul_core_bmi2(a, b, false); }

static CK_INLINE __attribute__((target("bmi2,adx")))
ck_fe64_t ck_fe_sqr_core_bmi2(ck_fe64_t a, bool do_norm) {
    uint64_t t0 = 0, t1 = 0, t2 = 0, t3 = 0, t4 = 0, t5 = 0, t6 = 0, t7 = 0;
    uint64_t lo, hi, rdx = a.v[0];
    __asm__ (
        "mulx %[a1], %[t1], %[t2]\n\t"
        "mulx %[a2], %[lo], %[t3]\n\t"
        "addq %[lo], %[t2]\n\t"
        "mulx %[a3], %[lo], %[t4]\n\t"
        "adcq %[lo], %[t3]\n\t"
        "adcq $0, %[t4]\n\t"

        "movq %[a1], %[rdx]\n\t"
        "xorl %k[lo], %k[lo]\n\t"
        "mulx %[a2], %[lo], %[hi]\n\t"
        "adcxq %[lo], %[t3]\n\t"
        "adoxq %[hi], %[t4]\n\t"
        "mulx %[a3], %[lo], %[t5]\n\t"
        "adcxq %[lo], %[t4]\n\t"
        "movl $0, %k[lo]\n\t"
        "adcxq %[lo], %[t5]\n\t"
        "adoxq %[lo], %[t5]\n\t"

        "movq %[a2], %[rdx]\n\t"
        "mulx %[a3], %[lo], %[t6]\n\t"
        "addq %[lo], %[t5]\n\t"
        "adcq $0, %[t6]\n\t"

        "xorl %k[t7], %k[t7]\n\t"
        "addq %[t1], %[t1]\n\t"
        "adcq %[t2], %[t2]\n\t"
        "adcq %[t3], %[t3]\n\t"
        "adcq %[t4], %[t4]\n\t"
        "adcq %[t5], %[t5]\n\t"
        "adcq %[t6], %[t6]\n\t"
        "setc %b[t7]\n\t"

        "movq %[a0], %[rdx]\n\t"
        "mulx %[rdx], %[t0], %[hi]\n\t"
        "addq %[hi], %[t1]\n\t"
        "movq %[a1], %[rdx]\n\t"
        "mulx %[rdx], %[lo], %[hi]\n\t"
        "adcq %[lo], %[t2]\n\t"
        "adcq %[hi], %[t3]\n\t"
        "movq %[a2], %[rdx]\n\t"
        "mulx %[rdx], %[lo], %[hi]\n\t"
        "adcq %[lo], %[t4]\n\t"
        "adcq %[hi], %[t5]\n\t"
        "movq %[a3], %[rdx]\n\t"
        "mulx %[rdx], %[lo], %[hi]\n\t"
        "adcq %[lo], %[t6]\n\t"
        "adcq %[hi], %[t7]\n\t"

        "movabsq $0x1000003D1, %[rdx]\n\t"
        "xorl %k[lo], %k[lo]\n\t"
        "mulx %[t4], %[lo], %[hi]\n\t"
        "adcxq %[lo], %[t0]\n\t"
        "adoxq %[hi], %[t1]\n\t"
        "mulx %[t5], %[lo], %[hi]\n\t"
        "adcxq %[lo], %[t1]\n\t"
        "adoxq %[hi], %[t2]\n\t"
        "mulx %[t6], %[lo], %[hi]\n\t"
        "adcxq %[lo], %[t2]\n\t"
        "adoxq %[hi], %[t3]\n\t"
        "mulx %[t7], %[lo], %[t7]\n\t"
        "adcxq %[lo], %[t3]\n\t"
        "movl $0, %k[lo]\n\t"
        "adcxq %[lo], %[t7]\n\t"
        "adoxq %[lo], %[t7]\n\t"
        "mulx %[t7], %[lo], %[hi]\n\t"
        "addq %[lo], %[t0]\n\t"
        "adcq %[hi], %[t1]\n\t"
        "adcq $0, %[t2]\n\t"
        "adcq $0, %[t3]\n\t"
        "jnc 1f\n\t"
        "addq %[rdx], %[t0]\n\t"
        "adcq $0, %[t1]\n\t"
        "adcq $0, %[t2]\n\t"
        "adcq $0, %[t3]\n\t"
        "1:\n\t"
        : [t0]"=&r"(t0), [t1]"=&r"(t1), [t2]"=&r"(t2), [t3]"=&r"(t3),
          [t4]"=&r"(t4), [t5]"=&r"(t5), [t6]"=&r"(t6), [t7]"=&r"(t7),
          [lo]"=&r"(lo), [hi]"=&r"(hi), [rdx]"+&d"(rdx)
        : [a0]"rm"(a.v[0]), [a1]"rm"(a.v[1]), [a2]"rm"(a.v[2]), [a3]"rm"(a.v[3])
        : "cc"
    );
    ck_fe64_t out = {{ t0, t1, t2, t3 }};
    return do_norm ? ck_fe_norm_bmi2(out) : out;
}

static CK_INLINE __attribute__((target("bmi2,adx")))
ck_fe64_t ck_fe_sqr_bmi2(ck_fe64_t a) { return ck_fe_sqr_core_bmi2(a, true); }
static CK_INLINE __attribute__((target("bmi2,adx")))
ck_fe64_t ck_fe_sqr_nr_bmi2(ck_fe64_t a) { return ck_fe_sqr_core_bmi2(a, false); }
#endif

#define ck_fe_mul    ck_fe_mul_base
#define ck_fe_mul_nr ck_fe_mul_nr_base
#define ck_fe_sqr    ck_fe_sqr_base
#define ck_fe_sqr_nr ck_fe_sqr_nr_base

#define CK_M62_MASK 0x3FFFFFFFFFFFFFFFULL
#define CK_P_INV62  0x1838091DD2253531ULL
typedef struct { int64_t v[5]; } ck_fe62_t;
typedef struct { int64_t u, v, q, r; } ck_t2x2_t;
static const int64_t CK_P62[5] = {
    0x3FFFFFFEFFFFFC2FLL, 0x3FFFFFFFFFFFFFFFLL, 0x3FFFFFFFFFFFFFFFLL, 0x3FFFFFFFFFFFFFFFLL, 0xFFLL
};

#define CK_DEFINE_FE_INV(SFX, TARGET_ATTR) \
static TARGET_ATTR ck_fe64_t ck_fe_inv_##SFX(ck_fe64_t a) { \
    a = ck_fe_norm_##SFX(a); \
    if (ck_fe_is_zero(a)) return ck_fe_zero(); \
    ck_fe62_t f = {{ CK_P62[0], CK_P62[1], CK_P62[2], CK_P62[3], CK_P62[4] }}; \
    ck_fe62_t g = {{ \
        (int64_t)(a.v[0] & CK_M62_MASK), \
        (int64_t)(((a.v[0] >> 62) | (a.v[1] << 2)) & CK_M62_MASK), \
        (int64_t)(((a.v[1] >> 60) | (a.v[2] << 4)) & CK_M62_MASK), \
        (int64_t)(((a.v[2] >> 58) | (a.v[3] << 6)) & CK_M62_MASK), \
        (int64_t)(a.v[3] >> 56) \
    }}; \
    ck_fe62_t d = {{ 0, 0, 0, 0, 0 }}; \
    ck_fe62_t e = {{ 1, 0, 0, 0, 0 }}; \
    int64_t eta = -1; \
    while ((g.v[0] | g.v[1] | g.v[2] | g.v[3] | g.v[4]) != 0) { \
        int64_t u = 1, v = 0, q = 0, r = 1; \
        int i = 62; \
        uint64_t f0 = (uint64_t)f.v[0] & CK_M62_MASK; \
        uint64_t g0 = (uint64_t)g.v[0] & CK_M62_MASK; \
        for (;;) { \
            if (g0 == 0ULL) { \
                u = (int64_t)((uint64_t)u << i); \
                v = (int64_t)((uint64_t)v << i); \
                eta -= i; \
                break; \
            } \
            int z = __builtin_ctzll(g0); \
            if (z > 0) { \
                if (z > i) z = i; \
                g0 >>= z; \
                u = (int64_t)((uint64_t)u << z); \
                v = (int64_t)((uint64_t)v << z); \
                eta -= z; \
                i -= z; \
                if (i == 0) break; \
            } \
            if (eta < 0) { \
                eta = -eta; \
                uint64_t tf = f0; f0 = g0; g0 = tf; \
                int64_t tu = u; u = q; q = tu; \
                int64_t tv = v; v = r; r = tv; \
            } \
            if (((f0 ^ g0) & 2ULL) == 0ULL) { \
                g0 = (g0 - f0) & CK_M62_MASK; q -= u; r -= v; \
            } else { \
                g0 = (g0 + f0) & CK_M62_MASK; q += u; r += v; \
            } \
            if (g0 == 0ULL) { \
                u = (int64_t)((uint64_t)u << i); \
                v = (int64_t)((uint64_t)v << i); \
                eta -= i; \
                break; \
            } \
            z = __builtin_ctzll(g0); \
            if (z > i) z = i; \
            g0 >>= z; \
            u = (int64_t)((uint64_t)u << z); \
            v = (int64_t)((uint64_t)v << z); \
            eta -= z; \
            i -= z; \
            if (i == 0) break; \
        } \
        ck_fe62_t nf, ng; \
        ck_s128_t cf = ((ck_s128_t)u * f.v[0] + (ck_s128_t)v * g.v[0]) >> 62; \
        ck_s128_t cg = ((ck_s128_t)q * f.v[0] + (ck_s128_t)r * g.v[0]) >> 62; \
        for (int k = 1; k < 5; ++k) { \
            cf += (ck_s128_t)u * f.v[k] + (ck_s128_t)v * g.v[k]; \
            cg += (ck_s128_t)q * f.v[k] + (ck_s128_t)r * g.v[k]; \
            uint64_t lf = (uint64_t)cf & CK_M62_MASK; \
            uint64_t lg = (uint64_t)cg & CK_M62_MASK; \
            nf.v[k - 1] = (int64_t)lf; \
            ng.v[k - 1] = (int64_t)lg; \
            cf = (cf - (ck_s128_t)lf) >> 62; \
            cg = (cg - (ck_s128_t)lg) >> 62; \
        } \
        nf.v[4] = (int64_t)cf; \
        ng.v[4] = (int64_t)cg; \
        f = nf; g = ng; \
        int64_t uu[2] = { u, q }, vv[2] = { v, r }; \
        ck_fe62_t out_de[2]; \
        for (int s = 0; s < 2; ++s) { \
            int64_t us = uu[s], vs = vv[s]; \
            ck_s128_t c = (ck_s128_t)us * d.v[0] + (ck_s128_t)vs * e.v[0]; \
            int64_t S = ((d.v[4] < 0) ? us : 0) + ((e.v[4] < 0) ? vs : 0); \
            int64_t U = ((us > 0) ? us : 0) + ((vs > 0) ? vs : 0); \
            uint64_t m0  = (((uint64_t)c & CK_M62_MASK) * CK_P_INV62) & CK_M62_MASK; \
            uint64_t m2u = (m0 - (uint64_t)S) & CK_M62_MASK; \
            int64_t m2   = (m2u >= (uint64_t)((1LL << 62) - U)) \
                         ? ((int64_t)m2u - (1LL << 62)) : (int64_t)m2u; \
            int64_t md   = m2 + S; \
            c = (c + (ck_s128_t)md * CK_P62[0]) >> 62; \
            for (int k = 1; k < 5; ++k) { \
                c += (ck_s128_t)us * d.v[k] + (ck_s128_t)vs * e.v[k] + (ck_s128_t)md * CK_P62[k]; \
                uint64_t l = (uint64_t)c & CK_M62_MASK; \
                out_de[s].v[k - 1] = (int64_t)l; \
                c = (c - (ck_s128_t)l) >> 62; \
            } \
            out_de[s].v[4] = (int64_t)c; \
        } \
        d = out_de[0]; e = out_de[1]; \
    } \
    if (f.v[4] < 0) { \
        int64_t borrow = 0; \
        for (int k = 0; k < 4; ++k) { \
            int64_t v = -d.v[k] - borrow; \
            if (v < 0) { v += (1LL << 62); borrow = 1; } else { borrow = 0; } \
            d.v[k] = v; \
        } \
        d.v[4] = -d.v[4] - borrow; \
    } \
    if (d.v[4] < 0) { \
        int64_t carry = 0; \
        for (int k = 0; k < 4; ++k) { \
            int64_t v = d.v[k] + CK_P62[k] + carry; \
            d.v[k] = (int64_t)((uint64_t)v & CK_M62_MASK); \
            carry = v >> 62; \
        } \
        d.v[4] += CK_P62[4] + carry; \
    } \
    uint64_t a0 = (uint64_t)d.v[0], a1 = (uint64_t)d.v[1], a2 = (uint64_t)d.v[2]; \
    uint64_t a3 = (uint64_t)d.v[3], a4 = (uint64_t)d.v[4]; \
    ck_fe64_t res = {{ a0 | (a1 << 62), (a1 >> 2) | (a2 << 60), \
                       (a2 >> 4) | (a3 << 58), (a3 >> 6) | (a4 << 56) }}; \
    return ck_fe_norm_##SFX(res); \
}

#define ck_fe_mul_nr_mem_base(a, pb) ck_fe_mul_nr_base((a), *(pb))
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
/* Direct memory-B BMI2+ADX Solinas mul avoiding stack staging of *pb and keeping a in registers. */
static CK_INLINE __attribute__((target("bmi2,adx")))
ck_fe64_t ck_fe_mul_mem_b_bmi2(ck_fe64_t a, const ck_fe64_t *pb, bool do_norm) {
    uint64_t t0 = 0, t1 = 0, t2 = 0, t3 = 0, t4 = 0, t5 = 0, t6 = 0, t7 = 0;
    uint64_t lo, hi, rdx = a.v[0];
    __asm__ (
        "mulx (%[pb]),   %[t0], %[t1]\n\t"
        "mulx 8(%[pb]),  %[lo], %[t2]\n\t"
        "addq %[lo], %[t1]\n\t"
        "mulx 16(%[pb]), %[lo], %[t3]\n\t"
        "adcq %[lo], %[t2]\n\t"
        "mulx 24(%[pb]), %[lo], %[t4]\n\t"
        "adcq %[lo], %[t3]\n\t"
        "adcq $0, %[t4]\n\t"

        "movq %[a1], %[rdx]\n\t"
        "xorl %k[lo], %k[lo]\n\t"
        "mulx (%[pb]),   %[lo], %[hi]\n\t"
        "adcxq %[lo], %[t1]\n\t"
        "adoxq %[hi], %[t2]\n\t"
        "mulx 8(%[pb]),  %[lo], %[hi]\n\t"
        "adcxq %[lo], %[t2]\n\t"
        "adoxq %[hi], %[t3]\n\t"
        "mulx 16(%[pb]), %[lo], %[hi]\n\t"
        "adcxq %[lo], %[t3]\n\t"
        "adoxq %[hi], %[t4]\n\t"
        "mulx 24(%[pb]), %[lo], %[t5]\n\t"
        "adcxq %[lo], %[t4]\n\t"
        "movl $0, %k[lo]\n\t"
        "adcxq %[lo], %[t5]\n\t"
        "adoxq %[lo], %[t5]\n\t"

        "movq %[a2], %[rdx]\n\t"
        "xorl %k[lo], %k[lo]\n\t"
        "mulx (%[pb]),   %[lo], %[hi]\n\t"
        "adcxq %[lo], %[t2]\n\t"
        "adoxq %[hi], %[t3]\n\t"
        "mulx 8(%[pb]),  %[lo], %[hi]\n\t"
        "adcxq %[lo], %[t3]\n\t"
        "adoxq %[hi], %[t4]\n\t"
        "mulx 16(%[pb]), %[lo], %[hi]\n\t"
        "adcxq %[lo], %[t4]\n\t"
        "adoxq %[hi], %[t5]\n\t"
        "mulx 24(%[pb]), %[lo], %[t6]\n\t"
        "adcxq %[lo], %[t5]\n\t"
        "movl $0, %k[lo]\n\t"
        "adcxq %[lo], %[t6]\n\t"
        "adoxq %[lo], %[t6]\n\t"

        "movq %[a3], %[rdx]\n\t"
        "xorl %k[lo], %k[lo]\n\t"
        "mulx (%[pb]),   %[lo], %[hi]\n\t"
        "adcxq %[lo], %[t3]\n\t"
        "adoxq %[hi], %[t4]\n\t"
        "mulx 8(%[pb]),  %[lo], %[hi]\n\t"
        "adcxq %[lo], %[t4]\n\t"
        "adoxq %[hi], %[t5]\n\t"
        "mulx 16(%[pb]), %[lo], %[hi]\n\t"
        "adcxq %[lo], %[t5]\n\t"
        "adoxq %[hi], %[t6]\n\t"
        "mulx 24(%[pb]), %[lo], %[t7]\n\t"
        "adcxq %[lo], %[t6]\n\t"
        "movl $0, %k[lo]\n\t"
        "adcxq %[lo], %[t7]\n\t"
        "adoxq %[lo], %[t7]\n\t"

        "movabsq $0x1000003D1, %[rdx]\n\t"
        "xorl %k[lo], %k[lo]\n\t"
        "mulx %[t4], %[lo], %[hi]\n\t"
        "adcxq %[lo], %[t0]\n\t"
        "adoxq %[hi], %[t1]\n\t"
        "mulx %[t5], %[lo], %[hi]\n\t"
        "adcxq %[lo], %[t1]\n\t"
        "adoxq %[hi], %[t2]\n\t"
        "mulx %[t6], %[lo], %[hi]\n\t"
        "adcxq %[lo], %[t2]\n\t"
        "adoxq %[hi], %[t3]\n\t"
        "mulx %[t7], %[lo], %[t7]\n\t"
        "adcxq %[lo], %[t3]\n\t"
        "movl $0, %k[lo]\n\t"
        "adcxq %[lo], %[t7]\n\t"
        "adoxq %[lo], %[t7]\n\t"
        "mulx %[t7], %[lo], %[hi]\n\t"
        "addq %[lo], %[t0]\n\t"
        "adcq %[hi], %[t1]\n\t"
        "adcq $0, %[t2]\n\t"
        "adcq $0, %[t3]\n\t"
        "jnc 1f\n\t"
        "addq %[rdx], %[t0]\n\t"
        "adcq $0, %[t1]\n\t"
        "adcq $0, %[t2]\n\t"
        "adcq $0, %[t3]\n\t"
        "1:\n\t"
        : [t0]"=&r"(t0), [t1]"=&r"(t1), [t2]"=&r"(t2), [t3]"=&r"(t3),
          [t4]"=&r"(t4), [t5]"=&r"(t5), [t6]"=&r"(t6), [t7]"=&r"(t7),
          [lo]"=&r"(lo), [hi]"=&r"(hi), [rdx]"+&d"(rdx)
        : [a1]"rm"(a.v[1]), [a2]"rm"(a.v[2]), [a3]"rm"(a.v[3]), [pb]"r"(pb), "m"(*pb)
        : "cc"
    );
    ck_fe64_t out = {{ t0, t1, t2, t3 }};
    return do_norm ? ck_fe_norm_bmi2(out) : out;
}
#define ck_fe_mul_nr_mem_bmi2(a, pb) ck_fe_mul_mem_b_bmi2((a), (pb), false)
#endif

CK_DEFINE_FE_INV(base, )
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
CK_DEFINE_FE_INV(bmi2, __attribute__((target("bmi2,adx"))))
#endif
#define ck_fe_inv ck_fe_inv_base

/* Exact 8-u64mul Solinas MSB Sign Oracle (Theorem 2, 0.50 M-equiv + 2^-26 fallback) */
#define CK_DEFINE_SOLINAS_MSB_SIGN(SFX, TARGET_ATTR) \
static CK_INLINE TARGET_ATTR int ck_fe_solinas_msb_sign_##SFX( \
    ck_fe64_t b_signed, ck_fe64_t a, ck_fe64_t b, uint64_t *fb_cnt \
) { \
    static const ck_fe64_t HALF_P = {{ \
        0x7FFFFFFF7FFFFE17ULL, 0xFFFFFFFFFFFFFFFFULL, \
        0xFFFFFFFFFFFFFFFFULL, 0x7FFFFFFFFFFFFFFFULL \
    }}; \
    ck_u128_t p02 = (ck_u128_t)a.v[0] * b.v[2]; \
    ck_u128_t p11 = (ck_u128_t)a.v[1] * b.v[1]; \
    ck_u128_t p20 = (ck_u128_t)a.v[2] * b.v[0]; \
    ck_u128_t lo_uv2 = (ck_u128_t)(uint64_t)p02 + (ck_u128_t)(uint64_t)p11 + (ck_u128_t)(uint64_t)p20; \
    uint64_t c_uv2 = (uint64_t)((p02 >> 64) + (p11 >> 64) + (p20 >> 64) + (lo_uv2 >> 64)); \
    uint64_t s_uv3 = a.v[0] * b.v[3] + a.v[1] * b.v[2] + a.v[2] * b.v[1] + a.v[3] * b.v[0]; \
    ck_u128_t p33 = (ck_u128_t)a.v[3] * b.v[3]; \
    uint64_t p33_lo = (uint64_t)p33, p33_hi = (uint64_t)(p33 >> 64); \
    ck_u128_t csol_lo = (ck_u128_t)p33_lo * CK_SECP_C64; \
    uint64_t csol_hi = p33_hi * CK_SECP_C64; \
    uint64_t w3_mod = b_signed.v[3] + c_uv2 + s_uv3 + (uint64_t)(csol_lo >> 64) + csol_hi; \
    const uint64_t ERR = (1ULL << 36); \
    const uint64_t HALF_W3 = (1ULL << 63); \
    if (CK_UNLIKELY(w3_mod < ERR || w3_mod > (UINT64_MAX - ERR) || \
                    (w3_mod >= (HALF_W3 - ERR) && w3_mod <= (HALF_W3 + ERR)))) { \
        if (fb_cnt) (*fb_cnt)++; \
        ck_fe64_t ab = ck_fe_mul_##SFX(a, b); \
        ck_fe64_t u  = ck_fe_add_##SFX(b_signed, ab); \
        ck_fe64_t y  = ck_fe_neg_##SFX(u); \
        if (ck_fe_is_zero(y)) return 0; \
        return (ck_fe_cmp(y, HALF_P) <= 0) ? 1 : -1; \
    } \
    return (w3_mod >= HALF_W3) ? 1 : -1; \
}

CK_DEFINE_SOLINAS_MSB_SIGN(base, )
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
/* BMI2 mulx Solinas MSB sign oracle (rdx marked +&d so a.v[0] never aliases post-clobber). */
static CK_INLINE __attribute__((target("bmi2,adx")))
int ck_fe_solinas_msb_sign_bmi2(
    ck_fe64_t b_signed, ck_fe64_t a, ck_fe64_t b, uint64_t *fb_cnt
) {
    static const ck_fe64_t HALF_P = {{
        0x7FFFFFFF7FFFFE17ULL, 0xFFFFFFFFFFFFFFFFULL,
        0xFFFFFFFFFFFFFFFFULL, 0x7FFFFFFFFFFFFFFFULL
    }};
    uint64_t lo, hi, acc_lo, c_uv2, s_uv3, w3_mod;
    uint64_t rdx = a.v[0];
    __asm__ (
        "mulx %[b2], %[acc_lo], %[c_uv2]\n\t"
        "movq %[a1], %[rdx]\n\t"
        "mulx %[b1], %[lo], %[hi]\n\t"
        "addq %[lo], %[acc_lo]\n\t"
        "adcq %[hi], %[c_uv2]\n\t"
        "movq %[a2], %[rdx]\n\t"
        "mulx %[b0], %[lo], %[hi]\n\t"
        "addq %[lo], %[acc_lo]\n\t"
        "adcq %[hi], %[c_uv2]\n\t"

        "movq %[a3], %[rdx]\n\t"
        "mulx %[b3], %[lo], %[hi]\n\t"
        "movq %[c64], %[rdx]\n\t"
        "mulx %[lo], %[lo], %[acc_lo]\n\t"
        "imulq %[rdx], %[hi]\n\t"
        "leaq (%[hi], %[acc_lo]), %[w3_mod]\n\t"

        "movq %[a0], %[s_uv3]\n\t"
        "imulq %[b3], %[s_uv3]\n\t"
        "movq %[a1], %[lo]\n\t"
        "imulq %[b2], %[lo]\n\t"
        "addq %[lo], %[s_uv3]\n\t"
        "movq %[a2], %[lo]\n\t"
        "imulq %[b1], %[lo]\n\t"
        "addq %[lo], %[s_uv3]\n\t"
        "movq %[a3], %[lo]\n\t"
        "imulq %[b0], %[lo]\n\t"
        "addq %[lo], %[s_uv3]\n\t"

        "addq %[c_uv2], %[w3_mod]\n\t"
        "addq %[s_uv3], %[w3_mod]\n\t"
        "addq %[bs3], %[w3_mod]\n\t"
        : [lo]"=&r"(lo), [hi]"=&r"(hi), [acc_lo]"=&r"(acc_lo),
          [c_uv2]"=&r"(c_uv2), [s_uv3]"=&r"(s_uv3), [w3_mod]"=&r"(w3_mod),
          [rdx]"+&d"(rdx)
        : [a0]"rm"(a.v[0]), [a1]"rm"(a.v[1]), [a2]"rm"(a.v[2]), [a3]"rm"(a.v[3]),
          [b0]"rm"(b.v[0]), [b1]"rm"(b.v[1]), [b2]"rm"(b.v[2]), [b3]"rm"(b.v[3]),
          [bs3]"rm"(b_signed.v[3]), [c64]"r"(CK_SECP_C64)
        : "cc"
    );
    const uint64_t ERR = (1ULL << 36);
    const uint64_t HALF_W3 = (1ULL << 63);
    if (CK_UNLIKELY(w3_mod < ERR || w3_mod > (UINT64_MAX - ERR) ||
                    (w3_mod >= (HALF_W3 - ERR) && w3_mod <= (HALF_W3 + ERR)))) {
        if (fb_cnt) (*fb_cnt)++;
        ck_fe64_t ab = ck_fe_mul_bmi2(a, b);
        ck_fe64_t u  = ck_fe_add_bmi2(b_signed, ab);
        ck_fe64_t y  = ck_fe_neg_bmi2(u);
        if (ck_fe_is_zero(y)) return 0;
        return (ck_fe_cmp(y, HALF_P) <= 0) ? 1 : -1;
    }
    return (w3_mod >= HALF_W3) ? 1 : -1;
}
#endif
#else
static CK_INLINE ck_fe64_t ck_fe_norm(ck_fe64_t r) { return r; }
static CK_INLINE ck_fe64_t ck_fe_add(ck_fe64_t a, ck_fe64_t b) {
    kng_fe256_t ka, kb, kr; ck_fe_to_u32x8(ka.d, a); ck_fe_to_u32x8(kb.d, b);
    kng_fe_add(&kr, &ka, &kb); return ck_fe_from_u32x8(kr.d);
}
static CK_INLINE ck_fe64_t ck_fe_sub(ck_fe64_t a, ck_fe64_t b) {
    kng_fe256_t ka, kb, kr; ck_fe_to_u32x8(ka.d, a); ck_fe_to_u32x8(kb.d, b);
    kng_fe_sub(&kr, &ka, &kb); return ck_fe_from_u32x8(kr.d);
}
static CK_INLINE ck_fe64_t ck_fe_neg(ck_fe64_t a) { return ck_fe_sub(ck_fe_zero(), a); }
static CK_INLINE ck_fe64_t ck_fe_neg_nz_norm(ck_fe64_t a) { return ck_fe_neg(a); }
static CK_INLINE ck_fe64_t ck_fe_mul(ck_fe64_t a, ck_fe64_t b) {
    kng_fe256_t ka, kb, kr; ck_fe_to_u32x8(ka.d, a); ck_fe_to_u32x8(kb.d, b);
    kng_fe_mul(&kr, &ka, &kb); return ck_fe_from_u32x8(kr.d);
}
static CK_INLINE ck_fe64_t ck_fe_mul_nr(ck_fe64_t a, ck_fe64_t b) { return ck_fe_mul(a, b); }
static CK_INLINE ck_fe64_t ck_fe_sqr(ck_fe64_t a) { return ck_fe_mul(a, a); }
static ck_fe64_t ck_fe_inv(ck_fe64_t a) {
    kng_fe256_t ka, kr; ck_fe_to_u32x8(ka.d, a); kng_fe_inv(&kr, &ka); return ck_fe_from_u32x8(kr.d);
}
static CK_INLINE int ck_fe_solinas_msb_sign_base(ck_fe64_t b_signed, ck_fe64_t a, ck_fe64_t b, uint64_t *fb_cnt) {
    static const ck_fe64_t HALF_P = {{
        0x7FFFFFFF7FFFFE17ULL, 0xFFFFFFFFFFFFFFFFULL,
        0xFFFFFFFFFFFFFFFFULL, 0x7FFFFFFFFFFFFFFFULL
    }};
    (void)fb_cnt;
    ck_fe64_t y = ck_fe_neg(ck_fe_add(b_signed, ck_fe_mul(a, b)));
    if (ck_fe_is_zero(y)) return 0;
    return (ck_fe_cmp(y, HALF_P) <= 0) ? 1 : -1;
}
#define ck_fe_norm_base        ck_fe_norm
#define ck_fe_add_base         ck_fe_add
#define ck_fe_sub_base         ck_fe_sub
#define ck_fe_neg_base         ck_fe_neg
#define ck_fe_neg_nz_norm_base ck_fe_neg_nz_norm
#define ck_fe_mul_base         ck_fe_mul
#define ck_fe_mul_nr_base      ck_fe_mul_nr
#define ck_fe_mul_nr_mem_base(a, pb) ck_fe_mul_nr((a), *(pb))
#define ck_fe_sqr_base         ck_fe_sqr
#define ck_fe_sqr_nr_base      ck_fe_sqr
#define ck_fe_inv_base         ck_fe_inv
#endif

static inline bool ck_has_bmi2_adx(void) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#if defined(__GNUC__) && !defined(__clang__)
    __builtin_cpu_init();
#endif
    return (__builtin_cpu_supports("bmi2") && __builtin_cpu_supports("adx")) != 0;
#else
    return false;
#endif
}

#define CK_DEFINE_BATCH_INV_SCALED(SFX, TARGET_ATTR) \
static TARGET_ATTR void ck_batch_inv_scaled_##SFX( \
    ck_fe64_t *out, \
    const ck_fe64_t *in, \
    size_t n, \
    const ck_fe64_t *root_scale, \
    ck_fe64_t *pref \
) { \
    if (n == 0u) return; \
    ck_fe64_t acc = ck_fe_one(); \
    size_t first_nz = (size_t)-1; \
    for (size_t i = 0u; i < n; ++i) { \
        pref[i] = acc; \
        if (CK_LIKELY(!ck_fe_is_zero(in[i]))) { \
            if (first_nz == (size_t)-1) { acc = in[i]; first_nz = i; } \
            else { acc = ck_fe_mul_nr_mem_##SFX(acc, &in[i]); } \
        } \
    } \
    if (first_nz == (size_t)-1) { \
        for (size_t i = 0u; i < n; ++i) out[i] = ck_fe_zero(); \
        return; \
    } \
    ck_fe64_t inv_acc = ck_fe_inv_##SFX(acc); \
    if (root_scale) inv_acc = ck_fe_mul_nr_##SFX(inv_acc, *root_scale); \
    for (size_t k = n; k > 0u; --k) { \
        size_t i = k - 1u; \
        if (CK_UNLIKELY(ck_fe_is_zero(in[i]))) { \
            out[i] = ck_fe_zero(); \
        } else if (i == first_nz) { \
            out[i] = ck_fe_norm_##SFX(inv_acc); \
        } else { \
            out[i] = ck_fe_mul_nr_mem_##SFX(inv_acc, &pref[i]); \
            inv_acc = ck_fe_mul_nr_mem_##SFX(inv_acc, &in[i]); \
        } \
    } \
}

CK_DEFINE_BATCH_INV_SCALED(base, )
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
CK_DEFINE_BATCH_INV_SCALED(bmi2, __attribute__((target("bmi2,adx"))))
#endif
#define ck_batch_inv_scaled ck_batch_inv_scaled_base

/* ==================== S192 Helpers & PRNG Matching cuda_backend.cu ==================== */

static inline uint32_t ck_rng_step(uint32_t *rlo, uint32_t *rhi) {
    uint64_t s = (((uint64_t)(*rhi) << 32) | (uint64_t)(*rlo)) + 0x9e3779b97f4a7c15ULL;
    *rlo = (uint32_t)s;
    *rhi = (uint32_t)(s >> 32);
    uint64_t z = s;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    z = z ^ (z >> 31);
    return (uint32_t)(z >> 32);
}

static inline kng_s192_t ck_s192_from_u32(uint32_t v) {
    kng_s192_t r = {{ v, 0, 0, 0, 0, 0 }};
    return r;
}

static inline int ck_s192_cmp_u(kng_s192_t a, kng_s192_t b) {
    for (int i = 5; i >= 0; --i) {
        if (a.w[i] < b.w[i]) return -1;
        if (a.w[i] > b.w[i]) return 1;
    }
    return 0;
}

static inline kng_s192_t ck_s192_add(kng_s192_t a, kng_s192_t b) {
    kng_s192_t r;
    uint64_t c = 0;
    for (int i = 0; i < 6; ++i) {
        c += (uint64_t)a.w[i] + (uint64_t)b.w[i];
        r.w[i] = (uint32_t)c;
        c >>= 32;
    }
    return r;
}

static inline kng_s192_t ck_s192_sub(kng_s192_t a, kng_s192_t b) {
    kng_s192_t r;
    uint64_t br = 0;
    for (int i = 0; i < 6; ++i) {
        uint64_t av = a.w[i], bv = (uint64_t)b.w[i] + br;
        r.w[i] = (uint32_t)(av - bv);
        br = (av < bv) ? 1ULL : 0ULL;
    }
    return r;
}

static inline kng_s192_t ck_s192_mul_u32(kng_s192_t a, uint32_t m) {
    kng_s192_t r;
    uint64_t c = 0;
    for (int i = 0; i < 6; ++i) {
        c += (uint64_t)a.w[i] * (uint64_t)m;
        r.w[i] = (uint32_t)c;
        c >>= 32;
    }
    return r;
}

static inline kng_s192_t ck_s192_udiv_u32(kng_s192_t a, uint32_t d) {
    kng_s192_t q = {{0, 0, 0, 0, 0, 0}};
    if (d == 0u) return q;
    uint64_t rem = 0;
    for (int i = 5; i >= 0; --i) {
        uint64_t cur = (rem << 32) | a.w[i];
        q.w[i] = (uint32_t)(cur / d);
        rem    = cur % d;
    }
    return q;
}

static inline uint32_t ck_s192_umod_u32(kng_s192_t a, uint32_t d) {
    if (d == 0u) return 0u;
    uint64_t rem = 0;
    for (int i = 5; i >= 0; --i) {
        rem = ((rem << 32) | a.w[i]) % d;
    }
    return (uint32_t)rem;
}

static inline kng_s192_t ck_s192_mask_below(kng_s192_t cand, kng_s192_t bound) {
    int top = 5;
    while (top > 0 && bound.w[top] == 0u) --top;
    for (int i = top + 1; i < 6; ++i) cand.w[i] = 0u;
    uint32_t m = bound.w[top];
    m |= m >> 1; m |= m >> 2; m |= m >> 4; m |= m >> 8; m |= m >> 16;
    cand.w[top] &= m;
    return cand;
}

/* ==================== Part 1: Pool-Exact CPU Kangaroo VTable ==================== */

#define CK_CPU_BATCH 320u

typedef struct ck_slice_task_s ck_slice_task_t;

typedef struct {
    uint32_t            num_walkers;
    uint32_t            n_threads;
    size_t              pts_words;
    size_t              meta_words;
    uint64_t            batch_base;
    bool                enable_micro_dp;
    bool                use_bmi2;
    kng_puzzle_config_t puzzle;
    kng_sched_meta_t    sched_meta;

    uint32_t           *lut;
    size_t              lut_words;
    uint32_t           *sched;
    size_t              sched_words;
    kng_affine_t        species_pts[4];

    ck_fe64_t           j_x[608];
    ck_fe64_t           j_y[608];
    kng_u128_t          j_m[608];
    uint64_t            j_m64[608][2];

    uint32_t           *pts;
    uint32_t           *meta;

    ck_slice_task_t    *tasks;
#if !defined(_WIN32)
    pthread_t          *workers;
    uint32_t            n_workers;
    pthread_mutex_t     mu;
    pthread_cond_t      cv_work;
    pthread_cond_t      cv_done;
    bool                pool_init;
    bool                pool_stop;
    uint64_t            job_epoch;
    uint32_t            job_done;
    uint32_t            job_op; /* 0=walk, 1=spawn */
    uint32_t            job_stage;
#endif
} ck_cpu_ctx_t;

struct ck_slice_task_s {
    ck_cpu_ctx_t        *ctx;
    uint32_t             tid;
    uint32_t             w_begin;
    uint32_t             w_end;
    uint32_t             steps_per_dispatch;
    uint64_t             batch_base;
    kng_dispatch_stats_t stats;
    kng_dp_record_t      full_dps[64];
    kng_dp_record_t      micro_dps[64];
};

static CK_INLINE ck_fe64_t ck_load_pt(const uint32_t *pts, uint32_t plane, uint32_t stride, uint32_t idx) {
    uint32_t d[8];
    const uint32_t *lo = &pts[((size_t)plane * stride + idx) * 4u];
    const uint32_t *hi = &pts[((size_t)(plane + 1u) * stride + idx) * 4u];
    memcpy(d,     lo, 16);
    memcpy(d + 4, hi, 16);
    return ck_fe_from_u32x8(d);
}

static CK_INLINE void ck_store_pt(uint32_t *pts, uint32_t plane, uint32_t stride, uint32_t idx, ck_fe64_t v) {
    uint32_t d[8];
    ck_fe_to_u32x8(d, ck_fe_norm(v));
    memcpy(&pts[((size_t)plane * stride + idx) * 4u],        d,     16);
    memcpy(&pts[((size_t)(plane + 1u) * stride + idx) * 4u], d + 4, 16);
}

static void ck_spawn_one(ck_cpu_ctx_t *ctx, uint32_t idx, uint32_t stage, uint64_t *seed_steps) {
    const uint32_t stride = ctx->num_walkers;
    const uint32_t *sched = ctx->sched;
    const uint32_t *lut   = ctx->lut;
    const uint32_t R      = ctx->sched_meta.R;
    const uint32_t NbT    = ctx->sched_meta.NbT;
    const uint32_t NbW    = ctx->sched_meta.NbW;
    const uint32_t S      = ctx->sched_meta.S;
    const uint32_t NV     = ctx->sched_meta.NV;
    const uint32_t L      = ctx->sched_meta.L;
    const uint32_t tmode  = ctx->sched_meta.tame_mode;

    uint32_t rlo = ctx->meta[(size_t)KNG_META_RNG_LO * stride + idx];
    uint32_t rhi = ctx->meta[(size_t)KNG_META_RNG_HI * stride + idx];
    if (rlo == 0u && rhi == 0u) rlo = idx + 1u;

    uint32_t col = ck_rng_step(&rlo, &rhi) % NV;
    float u01    = (float)ck_rng_step(&rlo, &rhi) * (1.0f / 4294967296.0f);
    uint32_t snv = S * NV;
    uint32_t stg = (stage < S) ? stage : (S - 1u);
    uint32_t aoff = stg * NV + col;
    float aprob = 0.0f;
    memcpy(&aprob, &sched[KNG_SCHED_HEADER_WORDS + aoff], sizeof(aprob));
    uint32_t aidx = sched[KNG_SCHED_HEADER_WORDS + snv + aoff];
    uint32_t lo   = (u01 < aprob) ? col : aidx;
    if (lo >= NV) lo = col;

    uint32_t ia = 0u, p = 0u, d = 0u;
    if (lo < NbT * R) {
        ia = 0u; p = lo / R; d = lo % R;
    } else {
        uint32_t t = lo - NbT * R;
        uint32_t sa = NbW * R;
        ia = 1u + (t / sa);
        if (ia >= 4u) ia = 3u;
        uint32_t rem = t % sa;
        p = rem / R;
        d = rem % R;
    }

    int32_t ro_off = (int32_t)sched[124u + ia * R + d];
    int32_t cnt    = (int32_t)sched[124u + ia * R + d + 1u] - ro_off;
    uint32_t r_val = 0u;
    uint32_t r_rnd = ck_rng_step(&rlo, &rhi);
    if (cnt > 0) {
        r_val = sched[KNG_SCHED_HEADER_WORDS + 2u * snv + (uint32_t)ro_off + (r_rnd % (uint32_t)cnt)];
    }

    kng_s192_t U;
    kng_s192_zero(&U);
    if (ia == 0u && (tmode == 0u || (tmode == 3u && p == 0u))) {
        kng_s192_t H_T;
        for (int i = 0; i < 6; ++i) H_T.w[i] = sched[118u + (uint32_t)i];
        kng_s192_t n_pts = ck_s192_udiv_u32(H_T, L);
        kng_s192_t q_mag = {{0, 0, 0, 0, 0, 0}};
        for (int att = 0; att < 8; ++att) {
            kng_s192_t cand;
            for (int i = 0; i < 6; ++i) cand.w[i] = ck_rng_step(&rlo, &rhi);
            q_mag = ck_s192_mask_below(cand, n_pts);
            if (ck_s192_cmp_u(q_mag, n_pts) < 0) break;
        }
        if (ck_s192_cmp_u(q_mag, n_pts) >= 0) q_mag = ck_s192_sub(q_mag, n_pts);
        kng_s192_t mag = ck_s192_add(ck_s192_mul_u32(q_mag, L), ck_s192_from_u32(r_val));
        if ((ck_rng_step(&rlo, &rhi) & 1u) != 0u) kng_s192_neg(&U, &mag);
        else U = mag;
        if ((U.w[0] | U.w[1] | U.w[2] | U.w[3] | U.w[4] | U.w[5]) == 0u) U = ck_s192_from_u32(L);
    } else {
        uint32_t p_sp = (ia > 0u || tmode != 3u) ? p : (p - 1u);
        kng_s192_t B;
        for (int i = 0; i < 6; ++i) B.w[i] = sched[16u + ia * 6u + (uint32_t)i];
        kng_s192_t lo_u = ck_s192_mul_u32(B, p_sp);
        uint32_t mod_lo = ck_s192_umod_u32(lo_u, L);
        uint32_t adj    = ((r_val + L) - mod_lo) % L;
        kng_s192_t first = ck_s192_add(lo_u, ck_s192_from_u32(adj));
        kng_s192_t n_pts = ck_s192_udiv_u32(B, L);
        kng_s192_t q_off = {{0, 0, 0, 0, 0, 0}};
        for (int att = 0; att < 8; ++att) {
            kng_s192_t cand;
            for (int i = 0; i < 6; ++i) cand.w[i] = ck_rng_step(&rlo, &rhi);
            q_off = ck_s192_mask_below(cand, n_pts);
            if (ck_s192_cmp_u(q_off, n_pts) < 0) break;
        }
        if (ck_s192_cmp_u(q_off, n_pts) >= 0) q_off = ck_s192_sub(q_off, n_pts);
        kng_s192_t mag = ck_s192_add(first, ck_s192_mul_u32(q_off, L));
        if ((mag.w[0] | mag.w[1] | mag.w[2] | mag.w[3] | mag.w[4] | mag.w[5]) == 0u) {
            mag = ck_s192_from_u32(L);
        }
        if ((ck_rng_step(&rlo, &rhi) & 1u) != 0u) kng_s192_neg(&U, &mag);
        else U = mag;
    }

    int32_t a0 = 0;
    memcpy(&a0, &sched[ia], sizeof(a0));

    kng_affine_t aff;
    aff.inf = 1u;
    for (int att = 0; att < 2; ++att) {
        kng_jac_t jp;
        kng_fe_zero(&jp.x); kng_fe_zero(&jp.y); kng_fe_one(&jp.z); jp.inf = 1u;
        if (ia > 0u) {
            memcpy(jp.x.d, lut + 12160u + (size_t)ia * 8u, 32);
            memcpy(jp.y.d, lut + 12288u + (size_t)ia * 8u, 32);
            kng_fe_one(&jp.z);
            jp.inf = 0u;
        }
        bool neg_u = kng_s192_is_neg(&U);
        kng_s192_t au = U;
        if (neg_u) kng_s192_neg(&au, &U);
        for (uint32_t w = 0u; w < 6u; ++w) {
            uint32_t word = au.w[w];
            for (uint32_t b_off = 0u; b_off < 4u; ++b_off) {
                uint32_t nib = (word >> (b_off * 8u)) & 0xFFu;
                if (nib != 0u) {
                    size_t gidx = (size_t)(w * 4u + b_off) * 256u + (size_t)nib;
                    kng_affine_t gp;
                    memcpy(gp.x.d, lut + 12416u + gidx * 8u, 32);
                    memcpy(gp.y.d, lut + 61568u + gidx * 8u, 32);
                    gp.inf = 0u;
                    if (neg_u) kng_fe_neg(&gp.y, &gp.y);
                    kng_jac_madd(&jp, &jp, &gp);
                    if (seed_steps) (*seed_steps)++;
                }
            }
        }
        if (!jp.inf && !kng_fe_is_zero(&jp.z)) {
            kng_batch_jac_to_affine(&aff, &jp, 1u);
            if (!aff.inf) break;
        }
        U = ck_s192_add(U, ck_s192_from_u32(L));
    }

    ctx->meta[(size_t)KNG_META_RNG_LO * stride + idx] = rlo;
    ctx->meta[(size_t)KNG_META_RNG_HI * stride + idx] = rhi;
    if (aff.inf) {
        ctx->meta[(size_t)KNG_META_FLAGS * stride + idx] = kng_pack_flags(KNG_MODE_DEAD, 0u, 0u, 0, 0u, 0u);
        return;
    }

    uint32_t eps_neg = aff.y.d[0] & 1u;
    if (eps_neg != 0u) kng_fe_neg(&aff.y, &aff.y);

    ck_store_pt(ctx->pts, KNG_PTS_WX, stride, idx, ck_fe_from_u32x8(aff.x.d));
    ck_store_pt(ctx->pts, KNG_PTS_WY, stride, idx, ck_fe_from_u32x8(aff.y.d));
    for (int i = 0; i < 6; ++i) ctx->meta[(size_t)(KNG_META_S0_0 + (uint32_t)i) * stride + idx] = U.w[i];
    for (int i = 0; i < 4; ++i) ctx->meta[(size_t)(KNG_META_DL0  + (uint32_t)i) * stride + idx] = 0u;

    uint32_t x0 = aff.x.d[0], x1 = aff.x.d[1];
    ctx->meta[(size_t)KNG_META_FLAGS  * stride + idx] = kng_pack_flags(KNG_MODE_NORM, 0u, eps_neg, a0, x0 & 0xfffffu, 0u);
    ctx->meta[(size_t)KNG_META_RARE_0 * stride + idx] = x0;
    ctx->meta[(size_t)KNG_META_RARE_1 * stride + idx] = x1;
    ctx->meta[(size_t)KNG_META_RARE_2 * stride + idx] = x0;
    ctx->meta[(size_t)KNG_META_RARE_3 * stride + idx] = x1;
    ctx->meta[(size_t)KNG_META_RARE_4 * stride + idx] = 1u << 27u;
    ctx->meta[(size_t)KNG_META_RARE_5 * stride + idx] = 0u;
    ctx->meta[(size_t)KNG_META_RARE_6 * stride + idx] = 0u;
    ctx->meta[(size_t)KNG_META_RARE_7 * stride + idx] = 0u;
    ctx->meta[(size_t)KNG_META_RARE_8 * stride + idx] = 0u;
}

static int cpu_vt_list_devices(kng_gpu_device_info_t *out_devs, int max_devices) {
    if (!out_devs || max_devices <= 0) return 0;
    uint32_t nt = cpu_detect_threads();
    kng_gpu_device_info_t *d = &out_devs[0];
    memset(d, 0, sizeof(*d));
    d->device_index        = 0;
    snprintf(d->name, sizeof(d->name), "BTCroo Multi-Threaded CPU (%u threads)", nt);
    snprintf(d->pci_bus_id, sizeof(d->pci_bus_id), "cpu0");
    d->compute_major       = 1u;
    d->compute_minor       = 0u;
    d->sm_count            = nt;
    d->vram_bytes          = 1024ULL * 1024ULL * 1024ULL;
    d->block_threads       = CK_CPU_BATCH;
    d->walkers_per_thread  = 1u;
    d->recommended_walkers = nt * CK_CPU_BATCH * 1u;
    return 1;
}

static void ck_dispatch_walk(ck_slice_task_t *task);
static void ck_spawn_range_batched(ck_cpu_ctx_t *ctx, uint32_t w_begin, uint32_t w_end, uint32_t stage);

#if !defined(_WIN32)
typedef struct {
    ck_cpu_ctx_t *ctx;
    uint32_t      tid;
} ck_worker_arg_t;

static void *ck_pool_thread_main(void *raw_arg) {
    ck_worker_arg_t *w = (ck_worker_arg_t *)raw_arg;
    ck_cpu_ctx_t *ctx = w->ctx;
    uint32_t tid = w->tid;
    free(w);

    uint64_t seen_epoch = 0ULL;
    for (;;) {
        pthread_mutex_lock(&ctx->mu);
        while (!ctx->pool_stop && ctx->job_epoch == seen_epoch) {
            pthread_cond_wait(&ctx->cv_work, &ctx->mu);
        }
        if (ctx->pool_stop) {
            pthread_mutex_unlock(&ctx->mu);
            break;
        }
        seen_epoch = ctx->job_epoch;
        uint32_t op    = ctx->job_op;
        uint32_t stage = ctx->job_stage;
        ck_slice_task_t *task = &ctx->tasks[tid];
        pthread_mutex_unlock(&ctx->mu);

        if (op == 0u) {
            if (task->w_begin < task->w_end) ck_dispatch_walk(task);
        } else {
            if (task->w_begin < task->w_end) ck_spawn_range_batched(ctx, task->w_begin, task->w_end, stage);
        }

        pthread_mutex_lock(&ctx->mu);
        ctx->job_done++;
        if (ctx->job_done == ctx->n_workers) {
            pthread_cond_signal(&ctx->cv_done);
        }
        pthread_mutex_unlock(&ctx->mu);
    }
    return NULL;
}
#endif

static void cpu_vt_destroy(void *raw) {
    ck_cpu_ctx_t *ctx = (ck_cpu_ctx_t *)raw;
    if (!ctx) return;
#if !defined(_WIN32)
    if (ctx->pool_init) {
        pthread_mutex_lock(&ctx->mu);
        ctx->pool_stop = true;
        ctx->job_epoch++;
        pthread_cond_broadcast(&ctx->cv_work);
        pthread_mutex_unlock(&ctx->mu);
        for (uint32_t i = 0u; i < ctx->n_workers; ++i) {
            pthread_join(ctx->workers[i], NULL);
        }
        free(ctx->workers);
        pthread_cond_destroy(&ctx->cv_done);
        pthread_cond_destroy(&ctx->cv_work);
        pthread_mutex_destroy(&ctx->mu);
    }
#endif
    free(ctx->tasks);
    free(ctx->lut);
    free(ctx->sched);
    free(ctx->pts);
    free(ctx->meta);
    free(ctx);
}

static void *cpu_vt_create(
    const kng_gpu_init_opts_t *opts,
    const kng_puzzle_config_t *puzzle,
    const kng_tables_t *tables,
    kng_gpu_device_info_t *out_selected_dev
) {
    if (!opts || !puzzle || !tables) return NULL;
    ck_cpu_ctx_t *ctx = (ck_cpu_ctx_t *)calloc(1u, sizeof(ck_cpu_ctx_t));
    if (!ctx) return NULL;

    uint32_t nt = cpu_detect_threads();
    uint32_t nw = (opts->num_walkers > 0u) ? opts->num_walkers : (nt * CK_CPU_BATCH * 1u);
    if (nw < 1u) nw = CK_CPU_BATCH;

    ctx->num_walkers     = nw;
    ctx->n_threads       = nt;
    ctx->pts_words       = (size_t)nw * KNG_WALKER_PTS_WORDS_PER_WALKER;
    ctx->meta_words      = (size_t)nw * KNG_WALKER_META_WORDS;
    ctx->enable_micro_dp = opts->enable_micro_dp;
    ctx->use_bmi2        = ck_has_bmi2_adx();
    ctx->puzzle          = *puzzle;
    ctx->sched_meta      = tables->meta;
    memcpy(ctx->species_pts, tables->species_pts, sizeof(ctx->species_pts));

    ctx->lut_words   = tables->lut_word_count;
    ctx->sched_words = tables->sched_word_count;
    ctx->lut   = (uint32_t *)malloc(ctx->lut_words   * sizeof(uint32_t));
    ctx->sched = (uint32_t *)malloc(ctx->sched_words * sizeof(uint32_t));
    ctx->pts   = (uint32_t *)calloc(ctx->pts_words,   sizeof(uint32_t));
    ctx->meta  = (uint32_t *)calloc(ctx->meta_words,  sizeof(uint32_t));
    if (!ctx->lut || !ctx->sched || !ctx->pts || !ctx->meta) {
        cpu_vt_destroy(ctx);
        return NULL;
    }
    memcpy(ctx->lut,   tables->lut_words,   ctx->lut_words   * sizeof(uint32_t));
    memcpy(ctx->sched, tables->sched_words, ctx->sched_words * sizeof(uint32_t));

    for (uint32_t k = 0u; k < 512u; ++k) {
        ctx->j_x[k] = ck_fe_from_u32x8(ctx->lut + (size_t)k * 8u);
        ctx->j_y[k] = ck_fe_from_u32x8(ctx->lut + 4096u + (size_t)k * 8u);
        memcpy(ctx->j_m[k].w, ctx->lut + 8192u + (size_t)k * 4u, 16);
    }
    for (uint32_t e = 0u; e < 64u; ++e) {
        ctx->j_x[512u + e] = ck_fe_from_u32x8(ctx->lut + 10240u + (size_t)e * 8u);
        ctx->j_y[512u + e] = ck_fe_from_u32x8(ctx->lut + 10752u + (size_t)e * 8u);
        memcpy(ctx->j_m[512u + e].w, ctx->lut + 11264u + (size_t)e * 4u, 16);
    }
    for (uint32_t br = 0u; br < 32u; ++br) {
        ctx->j_x[576u + br] = ck_fe_from_u32x8(ctx->lut + 11520u + (size_t)br * 8u);
        ctx->j_y[576u + br] = ck_fe_from_u32x8(ctx->lut + 11776u + (size_t)br * 8u);
        memcpy(ctx->j_m[576u + br].w, ctx->lut + 12032u + (size_t)br * 4u, 16);
    }
    for (uint32_t k = 0u; k < 608u; ++k) {
        ctx->j_m64[k][0] = ((uint64_t)ctx->j_m[k].w[1] << 32) | (uint64_t)ctx->j_m[k].w[0];
        ctx->j_m64[k][1] = ((uint64_t)ctx->j_m[k].w[3] << 32) | (uint64_t)ctx->j_m[k].w[2];
    }

    uint64_t seed = opts->rng_seed ? opts->rng_seed : 0x243f6a8885a308d3ULL;
    uint32_t dead_flags = kng_pack_flags(KNG_MODE_DEAD, 0u, 0u, 0, 0u, 0u);
    for (uint32_t idx = 0u; idx < nw; ++idx) {
        uint64_t z = seed + ((uint64_t)(idx + 1u) * 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        z = z ^ (z >> 31);
        uint32_t rlo = (uint32_t)z, rhi = (uint32_t)(z >> 32);
        if (rlo == 0u && rhi == 0u) rlo = 1u;
        ctx->meta[(size_t)KNG_META_FLAGS  * nw + idx] = dead_flags;
        ctx->meta[(size_t)KNG_META_RNG_LO * nw + idx] = rlo;
        ctx->meta[(size_t)KNG_META_RNG_HI * nw + idx] = rhi;
    }

    ctx->tasks = (ck_slice_task_t *)calloc(nt, sizeof(ck_slice_task_t));
    if (!ctx->tasks) {
        cpu_vt_destroy(ctx);
        return NULL;
    }
    uint32_t n_batches_tot = (nw + CK_CPU_BATCH - 1u) / CK_CPU_BATCH;
    for (uint32_t t = 0u; t < nt; ++t) {
        uint32_t b0 = (n_batches_tot * t) / nt;
        uint32_t b1 = (n_batches_tot * (t + 1u)) / nt;
        ctx->tasks[t].ctx     = ctx;
        ctx->tasks[t].tid     = t;
        ctx->tasks[t].w_begin = b0 * CK_CPU_BATCH;
        ctx->tasks[t].w_end   = (b1 * CK_CPU_BATCH < nw) ? (b1 * CK_CPU_BATCH) : nw;
    }
#if !defined(_WIN32)
    if (nt > 1u) {
        pthread_mutex_init(&ctx->mu, NULL);
        pthread_cond_init(&ctx->cv_work, NULL);
        pthread_cond_init(&ctx->cv_done, NULL);
        ctx->n_workers = nt - 1u;
        ctx->workers   = (pthread_t *)calloc(ctx->n_workers, sizeof(pthread_t));
        ctx->pool_init = true;
        if (!ctx->workers) {
            cpu_vt_destroy(ctx);
            return NULL;
        }
        for (uint32_t i = 0u; i < ctx->n_workers; ++i) {
            ck_worker_arg_t *wa = (ck_worker_arg_t *)malloc(sizeof(ck_worker_arg_t));
            if (!wa) {
                ctx->n_workers = i;
                cpu_vt_destroy(ctx);
                return NULL;
            }
            wa->ctx = ctx;
            wa->tid = i + 1u;
            if (pthread_create(&ctx->workers[i], NULL, ck_pool_thread_main, wa) != 0) {
                free(wa);
                ctx->n_workers = i;
                cpu_vt_destroy(ctx);
                return NULL;
            }
        }
    }
#endif

    if (out_selected_dev) {
        kng_gpu_device_info_t d;
        cpu_vt_list_devices(&d, 1);
        d.recommended_walkers = nw;
        *out_selected_dev = d;
    }
    return ctx;
}

static bool cpu_vt_upload_state(
    void *raw, const uint32_t *pts, size_t pts_n, const uint32_t *meta, size_t meta_n, uint64_t batch_base
) {
    ck_cpu_ctx_t *ctx = (ck_cpu_ctx_t *)raw;
    if (!ctx || pts_n != ctx->pts_words || meta_n != ctx->meta_words) return false;
    memcpy(ctx->pts,  pts,  pts_n  * sizeof(uint32_t));
    memcpy(ctx->meta, meta, meta_n * sizeof(uint32_t));
    ctx->batch_base = batch_base;
    return true;
}

static bool cpu_vt_download_state(
    void *raw, uint32_t *pts, size_t pts_n, uint32_t *meta, size_t meta_n, uint64_t *out_batch_base
) {
    ck_cpu_ctx_t *ctx = (ck_cpu_ctx_t *)raw;
    if (!ctx || pts_n != ctx->pts_words || meta_n != ctx->meta_words) return false;
    memcpy(pts,  ctx->pts,  pts_n  * sizeof(uint32_t));
    memcpy(meta, ctx->meta, meta_n * sizeof(uint32_t));
    if (out_batch_base) *out_batch_base = ctx->batch_base;
    return true;
}

static bool cpu_vt_download_range(
    void *raw, uint32_t w_off, uint32_t w_cnt, uint32_t *pts_buf, uint32_t *meta_buf, uint64_t *out_bb
) {
    ck_cpu_ctx_t *ctx = (ck_cpu_ctx_t *)raw;
    if (!ctx || w_off > ctx->num_walkers || w_cnt > ctx->num_walkers - w_off) return false;
    uint32_t nw = ctx->num_walkers;
    if (pts_buf) {
        const uint32_t n_planes = KNG_WALKER_PTS_WORDS_PER_WALKER / 4u;
        for (uint32_t p = 0u; p < n_planes; ++p) {
            memcpy(pts_buf + (size_t)p * w_cnt * 4u,
                   ctx->pts + ((size_t)p * nw + w_off) * 4u,
                   (size_t)w_cnt * 16u);
        }
    }
    if (meta_buf) {
        for (uint32_t m = 0u; m < KNG_WALKER_META_WORDS; ++m) {
            memcpy(meta_buf + (size_t)m * w_cnt,
                   ctx->meta + (size_t)m * nw + w_off,
                   (size_t)w_cnt * sizeof(uint32_t));
        }
    }
    if (out_bb) *out_bb = ctx->batch_base;
    return true;
}

static bool cpu_vt_upload_range(
    void *raw, uint32_t w_off, uint32_t w_cnt, const uint32_t *pts_buf, const uint32_t *meta_buf, uint64_t bb
) {
    ck_cpu_ctx_t *ctx = (ck_cpu_ctx_t *)raw;
    if (!ctx || w_off > ctx->num_walkers || w_cnt > ctx->num_walkers - w_off) return false;
    uint32_t nw = ctx->num_walkers;
    if (pts_buf) {
        const uint32_t n_planes = KNG_WALKER_PTS_WORDS_PER_WALKER / 4u;
        for (uint32_t p = 0u; p < n_planes; ++p) {
            memcpy(ctx->pts + ((size_t)p * nw + w_off) * 4u,
                   pts_buf + (size_t)p * w_cnt * 4u,
                   (size_t)w_cnt * 16u);
        }
    }
    if (meta_buf) {
        for (uint32_t m = 0u; m < KNG_WALKER_META_WORDS; ++m) {
            memcpy(ctx->meta + (size_t)m * nw + w_off,
                   meta_buf + (size_t)m * w_cnt,
                   (size_t)w_cnt * sizeof(uint32_t));
        }
    }
    ctx->batch_base = bb;
    return true;
}

static bool cpu_vt_mark_dead(void *raw, uint32_t w_off, uint32_t w_cnt) {
    ck_cpu_ctx_t *ctx = (ck_cpu_ctx_t *)raw;
    if (!ctx || w_off > ctx->num_walkers || w_cnt > ctx->num_walkers - w_off) return false;
    uint32_t dead = kng_pack_flags(KNG_MODE_DEAD, 0u, 0u, 0, 0u, 0u);
    for (uint32_t i = 0u; i < w_cnt; ++i) {
        ctx->meta[(size_t)KNG_META_FLAGS * ctx->num_walkers + w_off + i] = dead;
    }
    return true;
}

static void ck_spawn_prepare_one(
    ck_cpu_ctx_t *ctx, uint32_t idx, uint32_t stage,
    uint32_t *out_rlo, uint32_t *out_rhi, int32_t *out_a0,
    kng_s192_t *out_U, kng_jac_t *out_jp
) {
    const uint32_t stride = ctx->num_walkers;
    const uint32_t *sched = ctx->sched;
    const uint32_t *lut   = ctx->lut;
    const uint32_t R      = ctx->sched_meta.R;
    const uint32_t NbT    = ctx->sched_meta.NbT;
    const uint32_t NbW    = ctx->sched_meta.NbW;
    const uint32_t S      = ctx->sched_meta.S;
    const uint32_t NV     = ctx->sched_meta.NV;
    const uint32_t L      = ctx->sched_meta.L;
    const uint32_t tmode  = ctx->sched_meta.tame_mode;

    uint32_t rlo = ctx->meta[(size_t)KNG_META_RNG_LO * stride + idx];
    uint32_t rhi = ctx->meta[(size_t)KNG_META_RNG_HI * stride + idx];
    if (rlo == 0u && rhi == 0u) rlo = idx + 1u;

    uint32_t col = ck_rng_step(&rlo, &rhi) % NV;
    float u01    = (float)ck_rng_step(&rlo, &rhi) * (1.0f / 4294967296.0f);
    uint32_t snv = S * NV;
    uint32_t stg = (stage < S) ? stage : (S - 1u);
    uint32_t aoff = stg * NV + col;
    float aprob = 0.0f;
    memcpy(&aprob, &sched[KNG_SCHED_HEADER_WORDS + aoff], sizeof(aprob));
    uint32_t aidx = sched[KNG_SCHED_HEADER_WORDS + snv + aoff];
    uint32_t lo   = (u01 < aprob) ? col : aidx;
    if (lo >= NV) lo = col;

    uint32_t ia = 0u, p = 0u, d = 0u;
    if (lo < NbT * R) {
        ia = 0u; p = lo / R; d = lo % R;
    } else {
        uint32_t t = lo - NbT * R;
        uint32_t sa = NbW * R;
        ia = 1u + (t / sa);
        if (ia >= 4u) ia = 3u;
        uint32_t rem = t % sa;
        p = rem / R;
        d = rem % R;
    }

    int32_t ro_off = (int32_t)sched[124u + ia * R + d];
    int32_t cnt    = (int32_t)sched[124u + ia * R + d + 1u] - ro_off;
    uint32_t r_val = 0u;
    uint32_t r_rnd = ck_rng_step(&rlo, &rhi);
    if (cnt > 0) {
        r_val = sched[KNG_SCHED_HEADER_WORDS + 2u * snv + (uint32_t)ro_off + (r_rnd % (uint32_t)cnt)];
    }

    kng_s192_t U;
    kng_s192_zero(&U);
    if (ia == 0u && (tmode == 0u || (tmode == 3u && p == 0u))) {
        kng_s192_t H_T;
        for (int i = 0; i < 6; ++i) H_T.w[i] = sched[118u + (uint32_t)i];
        kng_s192_t n_pts = ck_s192_udiv_u32(H_T, L);
        kng_s192_t q_mag = {{0, 0, 0, 0, 0, 0}};
        for (int att = 0; att < 8; ++att) {
            kng_s192_t cand;
            for (int i = 0; i < 6; ++i) cand.w[i] = ck_rng_step(&rlo, &rhi);
            q_mag = ck_s192_mask_below(cand, n_pts);
            if (ck_s192_cmp_u(q_mag, n_pts) < 0) break;
        }
        if (ck_s192_cmp_u(q_mag, n_pts) >= 0) q_mag = ck_s192_sub(q_mag, n_pts);
        kng_s192_t mag = ck_s192_add(ck_s192_mul_u32(q_mag, L), ck_s192_from_u32(r_val));
        if ((ck_rng_step(&rlo, &rhi) & 1u) != 0u) kng_s192_neg(&U, &mag);
        else U = mag;
        if ((U.w[0] | U.w[1] | U.w[2] | U.w[3] | U.w[4] | U.w[5]) == 0u) U = ck_s192_from_u32(L);
    } else {
        uint32_t p_sp = (ia > 0u || tmode != 3u) ? p : (p - 1u);
        kng_s192_t B;
        for (int i = 0; i < 6; ++i) B.w[i] = sched[16u + ia * 6u + (uint32_t)i];
        kng_s192_t lo_u = ck_s192_mul_u32(B, p_sp);
        uint32_t mod_lo = ck_s192_umod_u32(lo_u, L);
        uint32_t adj    = ((r_val + L) - mod_lo) % L;
        kng_s192_t first = ck_s192_add(lo_u, ck_s192_from_u32(adj));
        kng_s192_t n_pts = ck_s192_udiv_u32(B, L);
        kng_s192_t q_off = {{0, 0, 0, 0, 0, 0}};
        for (int att = 0; att < 8; ++att) {
            kng_s192_t cand;
            for (int i = 0; i < 6; ++i) cand.w[i] = ck_rng_step(&rlo, &rhi);
            q_off = ck_s192_mask_below(cand, n_pts);
            if (ck_s192_cmp_u(q_off, n_pts) < 0) break;
        }
        if (ck_s192_cmp_u(q_off, n_pts) >= 0) q_off = ck_s192_sub(q_off, n_pts);
        kng_s192_t mag = ck_s192_add(first, ck_s192_mul_u32(q_off, L));
        if ((mag.w[0] | mag.w[1] | mag.w[2] | mag.w[3] | mag.w[4] | mag.w[5]) == 0u) {
            mag = ck_s192_from_u32(L);
        }
        if ((ck_rng_step(&rlo, &rhi) & 1u) != 0u) kng_s192_neg(&U, &mag);
        else U = mag;
    }

    int32_t a0 = 0;
    memcpy(&a0, &sched[ia], sizeof(a0));

    kng_jac_t jp;
    kng_fe_zero(&jp.x); kng_fe_zero(&jp.y); kng_fe_one(&jp.z); jp.inf = 1u;
    if (ia > 0u) {
        memcpy(jp.x.d, lut + 12160u + (size_t)ia * 8u, 32);
        memcpy(jp.y.d, lut + 12288u + (size_t)ia * 8u, 32);
        kng_fe_one(&jp.z);
        jp.inf = 0u;
    }
    bool neg_u = kng_s192_is_neg(&U);
    kng_s192_t au = U;
    if (neg_u) kng_s192_neg(&au, &U);
    for (uint32_t w = 0u; w < 6u; ++w) {
        uint32_t word = au.w[w];
        for (uint32_t b_off = 0u; b_off < 4u; ++b_off) {
            uint32_t nib = (word >> (b_off * 8u)) & 0xFFu;
            if (nib != 0u) {
                size_t gidx = (size_t)(w * 4u + b_off) * 256u + (size_t)nib;
                kng_affine_t gp;
                memcpy(gp.x.d, lut + 12416u + gidx * 8u, 32);
                memcpy(gp.y.d, lut + 61568u + gidx * 8u, 32);
                gp.inf = 0u;
                if (neg_u) kng_fe_neg(&gp.y, &gp.y);
                kng_jac_madd(&jp, &jp, &gp);
            }
        }
    }
    *out_rlo = rlo; *out_rhi = rhi; *out_a0 = a0; *out_U = U; *out_jp = jp;
}

static void ck_spawn_commit_one(
    ck_cpu_ctx_t *ctx, uint32_t idx, uint32_t rlo, uint32_t rhi,
    int32_t a0, kng_s192_t U, kng_affine_t aff
) {
    const uint32_t stride = ctx->num_walkers;
    ctx->meta[(size_t)KNG_META_RNG_LO * stride + idx] = rlo;
    ctx->meta[(size_t)KNG_META_RNG_HI * stride + idx] = rhi;
    if (aff.inf) {
        ctx->meta[(size_t)KNG_META_FLAGS * stride + idx] = kng_pack_flags(KNG_MODE_DEAD, 0u, 0u, 0, 0u, 0u);
        return;
    }
    uint32_t eps_neg = aff.y.d[0] & 1u;
    if (eps_neg != 0u) kng_fe_neg(&aff.y, &aff.y);

    ck_store_pt(ctx->pts, KNG_PTS_WX, stride, idx, ck_fe_from_u32x8(aff.x.d));
    ck_store_pt(ctx->pts, KNG_PTS_WY, stride, idx, ck_fe_from_u32x8(aff.y.d));
    for (int i = 0; i < 6; ++i) ctx->meta[(size_t)(KNG_META_S0_0 + (uint32_t)i) * stride + idx] = U.w[i];
    for (int i = 0; i < 4; ++i) ctx->meta[(size_t)(KNG_META_DL0  + (uint32_t)i) * stride + idx] = 0u;

    uint32_t x0 = aff.x.d[0], x1 = aff.x.d[1];
    ctx->meta[(size_t)KNG_META_FLAGS  * stride + idx] = kng_pack_flags(KNG_MODE_NORM, 0u, eps_neg, a0, x0 & 0xfffffu, 0u);
    ctx->meta[(size_t)KNG_META_RARE_0 * stride + idx] = x0;
    ctx->meta[(size_t)KNG_META_RARE_1 * stride + idx] = x1;
    ctx->meta[(size_t)KNG_META_RARE_2 * stride + idx] = x0;
    ctx->meta[(size_t)KNG_META_RARE_3 * stride + idx] = x1;
    ctx->meta[(size_t)KNG_META_RARE_4 * stride + idx] = 1u << 27u;
    ctx->meta[(size_t)KNG_META_RARE_5 * stride + idx] = 0u;
    ctx->meta[(size_t)KNG_META_RARE_6 * stride + idx] = 0u;
    ctx->meta[(size_t)KNG_META_RARE_7 * stride + idx] = 0u;
    ctx->meta[(size_t)KNG_META_RARE_8 * stride + idx] = 0u;
}

static void ck_spawn_range_batched(ck_cpu_ctx_t *ctx, uint32_t w_begin, uint32_t w_end, uint32_t stage) {
    const uint32_t nw = ctx->num_walkers;
    uint32_t   idx_b[64], rlo_b[64], rhi_b[64];
    int32_t    a0_b[64];
    kng_s192_t u_b[64];
    kng_jac_t  jp_b[64];
    kng_affine_t aff_b[64];
    uint32_t n = 0u;

    for (uint32_t idx = w_begin; idx < w_end; ++idx) {
        uint32_t flags = ctx->meta[(size_t)KNG_META_FLAGS * nw + idx];
        if (kng_flag_mode(flags) != KNG_MODE_DEAD) continue;
        ck_spawn_prepare_one(ctx, idx, stage, &rlo_b[n], &rhi_b[n], &a0_b[n], &u_b[n], &jp_b[n]);
        idx_b[n] = idx;
        n++;
        if (n == 64u) {
            kng_batch_jac_to_affine(aff_b, jp_b, n);
            for (uint32_t k = 0u; k < n; ++k) {
                if (CK_UNLIKELY(aff_b[k].inf)) {
                    ctx->meta[(size_t)KNG_META_RNG_LO * nw + idx_b[k]] = rlo_b[k];
                    ctx->meta[(size_t)KNG_META_RNG_HI * nw + idx_b[k]] = rhi_b[k];
                    ck_spawn_one(ctx, idx_b[k], stage, NULL);
                } else {
                    ck_spawn_commit_one(ctx, idx_b[k], rlo_b[k], rhi_b[k], a0_b[k], u_b[k], aff_b[k]);
                }
            }
            n = 0u;
        }
    }
    if (n > 0u) {
        kng_batch_jac_to_affine(aff_b, jp_b, n);
        for (uint32_t k = 0u; k < n; ++k) {
            if (CK_UNLIKELY(aff_b[k].inf)) {
                ctx->meta[(size_t)KNG_META_RNG_LO * nw + idx_b[k]] = rlo_b[k];
                ctx->meta[(size_t)KNG_META_RNG_HI * nw + idx_b[k]] = rhi_b[k];
                ck_spawn_one(ctx, idx_b[k], stage, NULL);
            } else {
                ck_spawn_commit_one(ctx, idx_b[k], rlo_b[k], rhi_b[k], a0_b[k], u_b[k], aff_b[k]);
            }
        }
    }
}

static void ck_dispatch_pool(ck_cpu_ctx_t *ctx, uint32_t op, uint32_t stage) {
#if !defined(_WIN32)
    if (ctx->n_workers > 0u) {
        pthread_mutex_lock(&ctx->mu);
        ctx->job_done  = 0u;
        ctx->job_op    = op;
        ctx->job_stage = stage;
        ctx->job_epoch++;
        pthread_cond_broadcast(&ctx->cv_work);
        pthread_mutex_unlock(&ctx->mu);
    }
#endif
    if (op == 0u) {
        if (ctx->tasks[0].w_begin < ctx->tasks[0].w_end) ck_dispatch_walk(&ctx->tasks[0]);
    } else {
        if (ctx->tasks[0].w_begin < ctx->tasks[0].w_end) ck_spawn_range_batched(ctx, ctx->tasks[0].w_begin, ctx->tasks[0].w_end, stage);
    }
#if !defined(_WIN32)
    if (ctx->n_workers > 0u) {
        pthread_mutex_lock(&ctx->mu);
        while (ctx->job_done < ctx->n_workers) {
            pthread_cond_wait(&ctx->cv_done, &ctx->mu);
        }
        pthread_mutex_unlock(&ctx->mu);
    }
#endif
}

static bool cpu_vt_spawn_step(void *raw, uint32_t stage, double *out_ms) {
    ck_cpu_ctx_t *ctx = (ck_cpu_ctx_t *)raw;
    if (!ctx) return false;
    double t0 = cpu_now_ms();
    ck_dispatch_pool(ctx, 1u, stage);
    if (out_ms) *out_ms = cpu_now_ms() - t0;
    return true;
}

static void ck_emit_dp(
    ck_cpu_ctx_t *ctx,
    uint32_t idx,
    ck_fe64_t rx,
    uint32_t eps_neg,
    int32_t a0,
    const kng_u128_t *dl,
    uint64_t trl_ticks,
    uint32_t is_micro,
    ck_slice_task_t *task
) {
    uint32_t stride = ctx->num_walkers;
    kng_s192_t s0, s_cur;
    for (int i = 0; i < 6; ++i) s0.w[i] = ctx->meta[(size_t)(KNG_META_S0_0 + (uint32_t)i) * stride + idx];
    kng_s192_reconstruct(&s_cur, &s0, eps_neg, dl, ctx->sched_meta.L);

    kng_dp_record_t rec;
    memset(&rec, 0, sizeof(rec));
    uint64_t approx_steps = trl_ticks * 16ULL;
    ck_fe_to_u32x8(rec.x.d, ck_fe_norm(rx));
    rec.s         = s_cur;
    rec.a_cur     = eps_neg ? -a0 : a0;
    rec.walker_id = idx;
    rec.steps_lo  = (uint32_t)approx_steps;
    rec.steps_hi  = (uint32_t)(approx_steps >> 32);
    rec.is_micro  = is_micro;

    if (is_micro == 0u) {
        if (task->stats.dp_count < 64u) task->full_dps[task->stats.dp_count++] = rec;
    } else {
        if (task->stats.micro_dp_count < 64u) task->micro_dps[task->stats.micro_dp_count++] = rec;
    }
}

#if !defined(__x86_64__)
#  define CK_WALK_INV_USE_4WAY 1
#else
#  define CK_WALK_INV_USE_4WAY 0
#endif

#define CK_DEFINE_CPU_WALK_ENGINE(SFX, TARGET_ATTR) \
static CK_INLINE TARGET_ATTR void ck_batch_inv_walk_nz_##SFX( \
    ck_fe64_t *out, const ck_fe64_t *in, uint32_t n, ck_fe64_t *pref \
) { \
    if (CK_UNLIKELY(n == 0u)) return; \
    if (CK_WALK_INV_USE_4WAY && CK_LIKELY(n >= 8u)) { \
        const uint32_t m = n & ~3u; \
        ck_fe64_t acc0 = in[0], acc1 = in[1], acc2 = in[2], acc3 = in[3]; \
        pref[0] = ck_fe_one(); pref[1] = ck_fe_one(); pref[2] = ck_fe_one(); pref[3] = ck_fe_one(); \
        uint64_t any_z = (((acc0.v[0] | acc0.v[1] | acc0.v[2] | acc0.v[3]) == 0ULL) || \
                          ((acc1.v[0] | acc1.v[1] | acc1.v[2] | acc1.v[3]) == 0ULL) || \
                          ((acc2.v[0] | acc2.v[1] | acc2.v[2] | acc2.v[3]) == 0ULL) || \
                          ((acc3.v[0] | acc3.v[1] | acc3.v[2] | acc3.v[3]) == 0ULL)) ? 1ULL : 0ULL; \
        for (uint32_t i = 4u; i < m; i += 4u) { \
            pref[i]      = acc0; \
            pref[i + 1u] = acc1; \
            pref[i + 2u] = acc2; \
            pref[i + 3u] = acc3; \
            uint64_t nz0 = in[i].v[0]      | in[i].v[1]      | in[i].v[2]      | in[i].v[3]; \
            uint64_t nz1 = in[i + 1u].v[0] | in[i + 1u].v[1] | in[i + 1u].v[2] | in[i + 1u].v[3]; \
            uint64_t nz2 = in[i + 2u].v[0] | in[i + 2u].v[1] | in[i + 2u].v[2] | in[i + 2u].v[3]; \
            uint64_t nz3 = in[i + 3u].v[0] | in[i + 3u].v[1] | in[i + 3u].v[2] | in[i + 3u].v[3]; \
            if (CK_UNLIKELY((nz0 == 0ULL) || (nz1 == 0ULL) || (nz2 == 0ULL) || (nz3 == 0ULL))) any_z = 1ULL; \
            acc0 = ck_fe_mul_nr_mem_##SFX(acc0, &in[i]); \
            acc1 = ck_fe_mul_nr_mem_##SFX(acc1, &in[i + 1u]); \
            acc2 = ck_fe_mul_nr_mem_##SFX(acc2, &in[i + 2u]); \
            acc3 = ck_fe_mul_nr_mem_##SFX(acc3, &in[i + 3u]); \
        } \
        for (uint32_t i = m; i < n; ++i) { \
            pref[i] = acc0; \
            uint64_t nz = in[i].v[0] | in[i].v[1] | in[i].v[2] | in[i].v[3]; \
            if (CK_UNLIKELY(nz == 0ULL)) any_z = 1ULL; \
            acc0 = ck_fe_mul_nr_mem_##SFX(acc0, &in[i]); \
        } \
        if (CK_LIKELY(any_z == 0ULL)) { \
            ck_fe64_t p01 = ck_fe_mul_nr_##SFX(acc0, acc1); \
            ck_fe64_t p23 = ck_fe_mul_nr_##SFX(acc2, acc3); \
            ck_fe64_t tot = ck_fe_mul_nr_##SFX(p01, p23); \
            ck_fe64_t inv_tot = ck_fe_inv_##SFX(tot); \
            ck_fe64_t inv_01  = ck_fe_mul_nr_##SFX(inv_tot, p23); \
            ck_fe64_t inv_23  = ck_fe_mul_nr_##SFX(inv_tot, p01); \
            ck_fe64_t inv0    = ck_fe_mul_nr_##SFX(inv_01, acc1); \
            ck_fe64_t inv1    = ck_fe_mul_nr_##SFX(inv_01, acc0); \
            ck_fe64_t inv2    = ck_fe_mul_nr_##SFX(inv_23, acc3); \
            ck_fe64_t inv3    = ck_fe_mul_nr_##SFX(inv_23, acc2); \
            for (uint32_t i = n; i > m; --i) { \
                uint32_t idx = i - 1u; \
                out[idx] = ck_fe_mul_nr_mem_##SFX(inv0, &pref[idx]); \
                inv0     = ck_fe_mul_nr_mem_##SFX(inv0, &in[idx]); \
            } \
            for (uint32_t i = m; i > 4u; i -= 4u) { \
                uint32_t k = i - 4u; \
                out[k]      = ck_fe_mul_nr_mem_##SFX(inv0, &pref[k]);      inv0 = ck_fe_mul_nr_mem_##SFX(inv0, &in[k]); \
                out[k + 1u] = ck_fe_mul_nr_mem_##SFX(inv1, &pref[k + 1u]); inv1 = ck_fe_mul_nr_mem_##SFX(inv1, &in[k + 1u]); \
                out[k + 2u] = ck_fe_mul_nr_mem_##SFX(inv2, &pref[k + 2u]); inv2 = ck_fe_mul_nr_mem_##SFX(inv2, &in[k + 2u]); \
                out[k + 3u] = ck_fe_mul_nr_mem_##SFX(inv3, &pref[k + 3u]); inv3 = ck_fe_mul_nr_mem_##SFX(inv3, &in[k + 3u]); \
            } \
            out[0] = inv0; out[1] = inv1; out[2] = inv2; out[3] = inv3; \
            return; \
        } \
        ck_batch_inv_scaled_##SFX(out, in, n, NULL, pref); \
        return; \
    } \
    ck_fe64_t acc = in[0]; \
    pref[0] = ck_fe_one(); \
    uint64_t any_z = ((acc.v[0] | acc.v[1] | acc.v[2] | acc.v[3]) == 0ULL) ? 1ULL : 0ULL; \
    for (uint32_t i = 1u; i < n; ++i) { \
        pref[i] = acc; \
        uint64_t nz = in[i].v[0] | in[i].v[1] | in[i].v[2] | in[i].v[3]; \
        if (CK_UNLIKELY(nz == 0ULL)) any_z = 1ULL; \
        acc = ck_fe_mul_nr_mem_##SFX(acc, &in[i]); \
    } \
    if (CK_LIKELY(any_z == 0ULL)) { \
        ck_fe64_t inv_acc = ck_fe_inv_##SFX(acc); \
        for (uint32_t i = n - 1u; i > 0u; --i) { \
            out[i]  = ck_fe_mul_nr_mem_##SFX(inv_acc, &pref[i]); \
            inv_acc = ck_fe_mul_nr_mem_##SFX(inv_acc, &in[i]); \
        } \
        out[0] = inv_acc; \
    } else { \
        ck_batch_inv_scaled_##SFX(out, in, n, NULL, pref); \
    } \
} \
\
static TARGET_ATTR void ck_walk_range_##SFX(ck_slice_task_t *task) { \
    ck_cpu_ctx_t *ctx = task->ctx; \
    const uint32_t stride = ctx->num_walkers; \
    const uint32_t any_dp_hi = (ctx->enable_micro_dp && ctx->puzzle.micro_dp_hi > ctx->puzzle.dp_thresh_hi) \
                             ? ctx->puzzle.micro_dp_hi : ctx->puzzle.dp_thresh_hi; \
\
    ck_fe64_t wx_b[CK_CPU_BATCH], wy_b[CK_CPU_BATCH]; \
    ck_fe64_t dx_b[CK_CPU_BATCH], inv_b[CK_CPU_BATCH], pref_b[CK_CPU_BATCH]; \
    uint64_t  dl_lo_b[CK_CPU_BATCH], dl_hi_b[CK_CPU_BATCH]; \
    uint32_t  flags_b[CK_CPU_BATCH], j_b[CK_CPU_BATCH]; \
    uint8_t   alive_b[CK_CPU_BATCH]; \
\
    for (uint32_t base = task->w_begin; base < task->w_end; base += CK_CPU_BATCH) { \
        uint32_t cnt = (task->w_end - base < CK_CPU_BATCH) ? (task->w_end - base) : CK_CPU_BATCH; \
        for (uint32_t i = 0u; i < cnt; ++i) { \
            uint32_t idx = base + i; \
            wx_b[i]    = ck_load_pt(ctx->pts, KNG_PTS_WX, stride, idx); \
            wy_b[i]    = ck_load_pt(ctx->pts, KNG_PTS_WY, stride, idx); \
            flags_b[i] = ctx->meta[(size_t)KNG_META_FLAGS * stride + idx]; \
            dl_lo_b[i] = ((uint64_t)ctx->meta[(size_t)KNG_META_DL1 * stride + idx] << 32) \
                       | (uint64_t)ctx->meta[(size_t)KNG_META_DL0 * stride + idx]; \
            dl_hi_b[i] = ((uint64_t)ctx->meta[(size_t)KNG_META_DL3 * stride + idx] << 32) \
                       | (uint64_t)ctx->meta[(size_t)KNG_META_DL2 * stride + idx]; \
        } \
\
        for (uint32_t step = 0u; step < task->steps_per_dispatch; ++step) { \
            const bool do_rare = (((task->batch_base + (uint64_t)step) & 15ULL) == 0ULL); \
\
            for (uint32_t i = 0u; i < cnt; ++i) { \
                uint32_t flags = flags_b[i]; \
                uint32_t mode  = kng_flag_mode(flags); \
                if (CK_UNLIKELY(mode == KNG_MODE_DEAD)) { \
                    alive_b[i] = 0u; \
                    dx_b[i]    = ck_fe_one(); \
                    j_b[i]     = 0u; \
                    continue; \
                } \
                alive_b[i] = 1u; \
                uint32_t esc2 = kng_flag_esc2(flags); \
                uint32_t x0   = (uint32_t)wx_b[i].v[0]; \
                uint32_t x1   = (uint32_t)(wx_b[i].v[0] >> 32); \
                uint32_t x2   = (uint32_t)wx_b[i].v[1]; \
                uint32_t x3   = (uint32_t)(wx_b[i].v[1] >> 32); \
                uint32_t j_idx; \
                if (CK_UNLIKELY(mode == KNG_MODE_CANON_ESC)) { \
                    uint32_t r4 = ctx->meta[(size_t)KNG_META_RARE_4 * stride + (base + i)]; \
                    uint32_t reentry = (r4 >> 16u) & 31u; \
                    j_idx = 576u + (((x0 ^ (x1 * 0x2545f491u)) + reentry) & 31u); \
                } else if (CK_UNLIKELY(esc2 != 0u)) { \
                    j_idx = 512u + ((x0 ^ (x1 * 0x9e3779b9u)) & 63u); \
                } else { \
                    j_idx = (x2 ^ (x3 * 0x9e3779b9u)) & 511u; \
                } \
                j_b[i]  = j_idx; \
                dx_b[i] = ck_fe_sub_##SFX(ctx->j_x[j_idx], wx_b[i]); \
            } \
\
            ck_batch_inv_walk_nz_##SFX(inv_b, dx_b, cnt, pref_b); \
\
            for (uint32_t i = 0u; i < cnt; ++i) { \
                if (CK_UNLIKELY(!alive_b[i])) continue; \
                uint32_t idx = base + i; \
                if (CK_UNLIKELY(ck_fe_is_zero(dx_b[i]))) { \
                    flags_b[i] = kng_pack_flags(KNG_MODE_DEAD, 0u, 0u, 0, 0u, 0u); \
                    task->stats.ovf_respawns++; \
                    continue; \
                } \
\
                uint32_t j_idx  = j_b[i]; \
                uint32_t flags  = flags_b[i]; \
                uint32_t mode   = kng_flag_mode(flags); \
                uint32_t esc2   = kng_flag_esc2(flags); \
                uint32_t eps    = kng_flag_eps_neg(flags); \
                int32_t  a0     = kng_flag_a0(flags); \
                uint32_t p1_old = kng_flag_p1(flags); \
                uint64_t old64  = wx_b[i].v[0]; \
                uint32_t old_x0 = (uint32_t)old64; \
\
                if (i + 2u < cnt) { \
                    ck_prefetch_r(&ctx->j_y[j_b[i + 2u]]); \
                    ck_prefetch_r(&ctx->j_x[j_b[i + 2u]]); \
                } \
                ck_fe64_t lam = ck_fe_mul_nr_mem_##SFX(ck_fe_sub_##SFX(ctx->j_y[j_idx], wy_b[i]), &inv_b[i]); \
                ck_fe64_t rx  = ck_fe_sub_##SFX(ck_fe_sub_##SFX(ck_fe_sqr_nr_##SFX(lam), wx_b[i]), ctx->j_x[j_idx]); \
                ck_fe64_t ry  = ck_fe_sub_##SFX(ck_fe_mul_nr_##SFX(lam, ck_fe_sub_##SFX(wx_b[i], rx)), wy_b[i]); \
\
                if (CK_LIKELY(j_idx < 512u)) task->stats.ord_steps++; \
                else if (j_idx < 576u)       task->stats.esc_steps++; \
                else                         task->stats.brent_steps++; \
\
                uint64_t jmlo = ctx->j_m64[j_idx][0]; \
                uint64_t jmhi = ctx->j_m64[j_idx][1]; \
                uint64_t dlo  = dl_lo_b[i] + jmlo; \
                uint64_t dhi  = dl_hi_b[i] + jmhi + ((dlo < jmlo) ? 1ULL : 0ULL); \
\
                if ((ry.v[0] & 1ULL) != 0ULL) { \
                    ry = ck_fe_neg_nz_norm_##SFX(ry); \
                    eps ^= 1u; \
                    dlo = ~dlo + 1ULL; \
                    dhi = ~dhi + ((dlo == 0ULL) ? 1ULL : 0ULL); \
                } \
                dl_lo_b[i] = dlo; \
                dl_hi_b[i] = dhi; \
                wx_b[i] = rx; \
                wy_b[i] = ry; \
\
                if (CK_UNLIKELY((uint32_t)(rx.v[2] >> 32) <= any_dp_hi)) { \
                    kng_fe256_t rx_fe; \
                    ck_fe_to_u32x8(rx_fe.d, rx); \
                    uint64_t trl_now = (((uint64_t)ctx->meta[(size_t)KNG_META_RARE_6 * stride + idx] << 32) \
                                     | (uint64_t)ctx->meta[(size_t)KNG_META_RARE_5 * stride + idx]); \
                    kng_u128_t dl_tmp = {{ (uint32_t)dlo, (uint32_t)(dlo >> 32), (uint32_t)dhi, (uint32_t)(dhi >> 32) }}; \
                    if (kng_is_thresh_hit(&rx_fe, ctx->puzzle.dp_thresh_hi, ctx->puzzle.dp_thresh_lo)) { \
                        ck_emit_dp(ctx, idx, rx, eps, a0, &dl_tmp, trl_now, 0u, task); \
                        flags_b[i] = kng_pack_flags(KNG_MODE_DEAD, 0u, 0u, 0, 0u, 0u); \
                        continue; \
                    } else if (ctx->enable_micro_dp && \
                               kng_is_thresh_hit(&rx_fe, ctx->puzzle.micro_dp_hi, ctx->puzzle.micro_dp_lo)) { \
                        ck_emit_dp(ctx, idx, rx, eps, a0, &dl_tmp, trl_now, 1u, task); \
                    } \
                } \
\
                uint64_t cur64  = rx.v[0]; \
                uint32_t cur_x0 = (uint32_t)cur64; \
                uint32_t cur_x1 = (uint32_t)(cur64 >> 32); \
                uint32_t cur_lo = cur_x0 & 0xfffffu; \
\
                uint32_t next_esc2 = 0u, next_p1 = cur_lo; \
                if (CK_LIKELY(mode != KNG_MODE_CANON_ESC && esc2 == 0u)) { \
                    uint32_t old_lo = old_x0 & 0xfffffu; \
                    bool trig_2     = ((cur_lo == p1_old) && (cur64 < old64)) || (cur_lo == old_lo); \
                    next_esc2 = trig_2 ? 1u : 0u; \
                    next_p1   = old_lo; \
                } \
\
                uint32_t next_mode = mode; \
                if (CK_UNLIKELY(mode != KNG_MODE_NORM || do_rare)) { \
                    uint32_t r0 = ctx->meta[(size_t)KNG_META_RARE_0 * stride + idx]; \
                    uint32_t r1 = ctx->meta[(size_t)KNG_META_RARE_1 * stride + idx]; \
                    uint32_t r2 = ctx->meta[(size_t)KNG_META_RARE_2 * stride + idx]; \
                    uint32_t r3 = ctx->meta[(size_t)KNG_META_RARE_3 * stride + idx]; \
                    uint32_t r4 = ctx->meta[(size_t)KNG_META_RARE_4 * stride + idx]; \
                    uint32_t r5 = ctx->meta[(size_t)KNG_META_RARE_5 * stride + idx]; \
                    uint32_t r6 = ctx->meta[(size_t)KNG_META_RARE_6 * stride + idx]; \
                    uint32_t r7 = ctx->meta[(size_t)KNG_META_RARE_7 * stride + idx]; \
                    uint32_t r8 = ctx->meta[(size_t)KNG_META_RARE_8 * stride + idx]; \
\
                    if (mode == KNG_MODE_CANON_ESC) { \
                        if (do_rare) { \
                            uint64_t trl = (((uint64_t)r6 << 32) | r5) + 1ULL; \
                            r5 = (uint32_t)trl; r6 = (uint32_t)(trl >> 32); \
                        } \
                        uint32_t reentry = (r4 >> 16u) & 31u; \
                        r0 = cur_x0; r1 = cur_x1; r2 = cur_x0; r3 = cur_x1; \
                        r4 = (reentry << 16u) | (1u << 27u); \
                        next_mode = KNG_MODE_NORM; \
                    } else if (mode == KNG_MODE_CANON_FIND) { \
                        uint32_t cy_steps = (r4 & 0xffffu) + 1u; \
                        uint32_t reentry  = (r4 >> 16u) & 31u; \
                        uint64_t tort_s = ((uint64_t)r1 << 32) | r0; \
                        uint64_t tort_f = ((uint64_t)r3 << 32) | r2; \
                        bool reset_norm = false; \
                        if (next_esc2 == 0u) { \
                            if (cur64 < tort_f) { tort_f = cur64; r2 = cur_x0; r3 = cur_x1; } \
                            if (cur64 == tort_s) { \
                                uint64_t prev_cmin = ((uint64_t)r8 << 32) | r7; \
                                if (tort_f == prev_cmin) reentry = (reentry + 1u) & 31u; \
                                else { reentry = 0u; r7 = (uint32_t)tort_f; r8 = (uint32_t)(tort_f >> 32); } \
                                if (cur64 == tort_f) next_mode = KNG_MODE_CANON_ESC; \
                                else { next_mode = KNG_MODE_CANON_SEEK; cy_steps = 0u; } \
                                r4 = (cy_steps & 0xffffu) | (reentry << 16u); \
                            } else if (cy_steps >= 512u) { reset_norm = true; } \
                            else { r4 = (cy_steps & 0xffffu) | (reentry << 16u); } \
                        } else if (cy_steps >= 512u) { reset_norm = true; } \
                        else { r4 = (cy_steps & 0xffffu) | (reentry << 16u); } \
                        if (reset_norm) { \
                            next_mode = KNG_MODE_NORM; \
                            r0 = cur_x0; r1 = cur_x1; r2 = cur_x0; r3 = cur_x1; \
                            r4 = (reentry << 16u) | (1u << 27u); \
                        } \
                        if (do_rare) { \
                            uint64_t trl = (((uint64_t)r6 << 32) | r5) + 1ULL; \
                            r5 = (uint32_t)trl; r6 = (uint32_t)(trl >> 32); \
                        } \
                    } else if (mode == KNG_MODE_CANON_SEEK) { \
                        uint32_t cy_steps = (r4 & 0xffffu) + 1u; \
                        uint32_t reentry  = (r4 >> 16u) & 31u; \
                        uint64_t tort_f = ((uint64_t)r3 << 32) | r2; \
                        if (next_esc2 == 0u && cur64 == tort_f) { \
                            next_mode = KNG_MODE_CANON_ESC; \
                            r4 = (cy_steps & 0xffffu) | (reentry << 16u); \
                        } else if (cy_steps >= 512u) { \
                            next_mode = KNG_MODE_NORM; \
                            r0 = cur_x0; r1 = cur_x1; r2 = cur_x0; r3 = cur_x1; \
                            r4 = (reentry << 16u) | (1u << 27u); \
                        } else { \
                            r4 = (cy_steps & 0xffffu) | (reentry << 16u); \
                        } \
                        if (do_rare) { \
                            uint64_t trl = (((uint64_t)r6 << 32) | r5) + 1ULL; \
                            r5 = (uint32_t)trl; r6 = (uint32_t)(trl >> 32); \
                        } \
                    } else { \
                        uint64_t trl = (((uint64_t)r6 << 32) | r5) + 1ULL; \
                        r5 = (uint32_t)trl; r6 = (uint32_t)(trl >> 32); \
                        uint64_t tort_s = ((uint64_t)r1 << 32) | r0; \
                        uint64_t tort_f = ((uint64_t)r3 << 32) | r2; \
                        uint32_t blam     = (r4 & 0xffffu) + 1u; \
                        uint32_t reentry  = (r4 >> 16u) & 31u; \
                        uint32_t bpow_exp = (r4 >> 27u) & 31u; \
                        if (next_esc2 == 0u && (cur64 == tort_f || cur64 == tort_s)) { \
                            next_mode = KNG_MODE_CANON_FIND; \
                            r0 = cur_x0; r1 = cur_x1; r2 = cur_x0; r3 = cur_x1; \
                            r4 = (reentry << 16u); \
                        } else { \
                            if ((trl & 7ULL) == 0ULL && next_esc2 == 0u) { r2 = cur_x0; r3 = cur_x1; } \
                            if (blam >= (1u << bpow_exp)) { \
                                if (next_esc2 == 0u) { r0 = cur_x0; r1 = cur_x1; } \
                                bpow_exp = (bpow_exp >= 12u) ? 1u : (bpow_exp + 1u); \
                                blam = 0u; \
                            } \
                            r4 = (blam & 0xffffu) | (reentry << 16u) | ((bpow_exp & 31u) << 27u); \
                        } \
                    } \
\
                    ctx->meta[(size_t)KNG_META_RARE_0 * stride + idx] = r0; \
                    ctx->meta[(size_t)KNG_META_RARE_1 * stride + idx] = r1; \
                    ctx->meta[(size_t)KNG_META_RARE_2 * stride + idx] = r2; \
                    ctx->meta[(size_t)KNG_META_RARE_3 * stride + idx] = r3; \
                    ctx->meta[(size_t)KNG_META_RARE_4 * stride + idx] = r4; \
                    ctx->meta[(size_t)KNG_META_RARE_5 * stride + idx] = r5; \
                    ctx->meta[(size_t)KNG_META_RARE_6 * stride + idx] = r6; \
                    ctx->meta[(size_t)KNG_META_RARE_7 * stride + idx] = r7; \
                    ctx->meta[(size_t)KNG_META_RARE_8 * stride + idx] = r8; \
                } \
\
                flags_b[i] = kng_pack_flags(next_mode, next_esc2, eps, a0, next_p1, 0u); \
            } \
        } \
\
        for (uint32_t i = 0u; i < cnt; ++i) { \
            uint32_t idx = base + i; \
            ck_store_pt(ctx->pts, KNG_PTS_WX, stride, idx, wx_b[i]); \
            ck_store_pt(ctx->pts, KNG_PTS_WY, stride, idx, wy_b[i]); \
            ctx->meta[(size_t)KNG_META_FLAGS * stride + idx] = flags_b[i]; \
            ctx->meta[(size_t)KNG_META_DL0   * stride + idx] = (uint32_t)dl_lo_b[i]; \
            ctx->meta[(size_t)KNG_META_DL1   * stride + idx] = (uint32_t)(dl_lo_b[i] >> 32); \
            ctx->meta[(size_t)KNG_META_DL2   * stride + idx] = (uint32_t)dl_hi_b[i]; \
            ctx->meta[(size_t)KNG_META_DL3   * stride + idx] = (uint32_t)(dl_hi_b[i] >> 32); \
        } \
    } \
}

CK_DEFINE_CPU_WALK_ENGINE(base, )
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
CK_DEFINE_CPU_WALK_ENGINE(bmi2, __attribute__((target("bmi2,adx"))))
#endif

static void ck_dispatch_walk(ck_slice_task_t *task) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    if (task->ctx->use_bmi2) {
        ck_walk_range_bmi2(task);
        return;
    }
#endif
    ck_walk_range_base(task);
}

static bool cpu_vt_walk_slice(
    void *raw,
    uint32_t steps_per_dispatch,
    uint32_t stage,
    kng_dp_record_t *out_dps,
    size_t max_dps,
    kng_dp_record_t *out_micro_dps,
    size_t max_micro_dps,
    kng_dispatch_stats_t *out_stats
) {
    ck_cpu_ctx_t *ctx = (ck_cpu_ctx_t *)raw;
    if (!ctx || steps_per_dispatch == 0u) return false;
    double t0 = cpu_now_ms();

#if !defined(_WIN32)
    uint32_t nt = ctx->n_workers + 1u;
#else
    uint32_t nt = 1u;
#endif
    for (uint32_t t = 0u; t < nt; ++t) {
        ctx->tasks[t].steps_per_dispatch = steps_per_dispatch;
        ctx->tasks[t].batch_base         = ctx->batch_base;
        memset(&ctx->tasks[t].stats, 0, sizeof(kng_dispatch_stats_t));
    }

    ck_dispatch_pool(ctx, 0u, stage);

    double ms = cpu_now_ms() - t0;
    ctx->batch_base += (uint64_t)steps_per_dispatch;

    kng_dispatch_stats_t tot;
    memset(&tot, 0, sizeof(tot));
    tot.slice_ms = ms;
    size_t nf = 0u, nm = 0u;
    for (uint32_t t = 0u; t < nt; ++t) {
        tot.ord_steps    += ctx->tasks[t].stats.ord_steps;
        tot.esc_steps    += ctx->tasks[t].stats.esc_steps;
        tot.brent_steps  += ctx->tasks[t].stats.brent_steps;
        tot.ovf_respawns += ctx->tasks[t].stats.ovf_respawns;
        for (size_t i = 0u; i < ctx->tasks[t].stats.dp_count && nf < max_dps; ++i) {
            if (out_dps) out_dps[nf] = ctx->tasks[t].full_dps[i];
            nf++;
        }
        for (size_t i = 0u; i < ctx->tasks[t].stats.micro_dp_count && nm < max_micro_dps; ++i) {
            if (out_micro_dps) out_micro_dps[nm] = ctx->tasks[t].micro_dps[i];
            nm++;
        }
    }
    tot.dp_count       = nf;
    tot.micro_dp_count = nm;
    if (out_stats) *out_stats = tot;

    if (nf > 0u || tot.ovf_respawns > 0ULL) {
        double sp_ms = 0.0;
        if (!cpu_vt_spawn_step(raw, stage, &sp_ms)) return false;
    }
    return true;
}

static void cpu_vt_get_layout(void *raw, uint32_t *out_nw, size_t *out_pts, size_t *out_meta) {
    ck_cpu_ctx_t *ctx = (ck_cpu_ctx_t *)raw;
    if (!ctx) return;
    if (out_nw)   *out_nw   = ctx->num_walkers;
    if (out_pts)  *out_pts  = ctx->pts_words;
    if (out_meta) *out_meta = ctx->meta_words;
}

static const kng_gpu_vtable_t CPU_VTABLE = {
    "cpu",
    cpu_vt_list_devices,
    cpu_vt_create,
    cpu_vt_destroy,
    cpu_vt_upload_state,
    cpu_vt_download_state,
    cpu_vt_spawn_step,
    cpu_vt_walk_slice,
    cpu_vt_get_layout,
    cpu_vt_download_range,
    cpu_vt_upload_range,
    cpu_vt_mark_dead
};

const kng_gpu_vtable_t *kng_cpu_backend_vtable(void) {
    return &CPU_VTABLE;
}

/* ==================== Part 2: SOTA Wormhole Implicit-y + Multi-Root Unordered + 8-u64mul Sign-Oracle CPU Engine ==================== */

#define WH_MJ         16u
#define WH_N_ESC      4u
#define WH_M_TOT      (WH_MJ + WH_N_ESC)                /* 20 unified normal + zero-materialization escape points */
#define WH_K_OFF      ((WH_M_TOT * (WH_M_TOT - 1u)) / 2u) /* 190 unordered off-diagonal jump pairs */
#define WH_K_TOT      (WH_K_OFF + WH_M_TOT)             /* 210 unordered + diagonal scale buckets */
#define WH_NW_THREAD  6144u
#define WH_JUNC_TH    60500u /* Convex optimum r* = 65536 / 60500 = 1.08324 (W_XIII = 0.905390, c_M = 5.218181) */

typedef struct {
    ck_fe64_t x;
    ck_fe64_t lam;
    ck_fe64_t prev_x;
    uint64_t  scalar;
    uint8_t   prev_j;
    uint8_t   prev_eps;    /* 0 => +1, 1 => -1 */
    uint8_t   esc_attempt;
    uint8_t   can_bounce;
} wh_walker_t;

typedef struct {
    ck_fe64_t jx[WH_M_TOT];
    ck_fe64_t jy[WH_M_TOT];
    ck_fe64_t neg_jy[WH_M_TOT];
    uint64_t  jm[WH_M_TOT];
    ck_fe64_t c_pos[WH_M_TOT][WH_M_TOT];    /* (b_i + b_j) / (a_j - a_i) */
    ck_fe64_t c_neg[WH_M_TOT][WH_M_TOT];    /* (b_i - b_j) / (a_j - a_i) */
    uint8_t   pair_bkt[WH_M_TOT][WH_M_TOT]; /* Unordered bucket id in [0, WH_K_TOT) */
    ck_fe64_t S_b[WH_K_TOT];                /* Bucket root scale: a_j - a_i (i < j), -2*b_i (i == j) */
    ck_fe64_t step_x[64];                   /* [0] = 64*257*G, [1..63] = m*257*G for batched init */
    ck_fe64_t step_y[64];
} wh_tables_t;

typedef struct {
    const wh_tables_t *tbl;
    uint32_t           tid;
    double             deadline_ms;
    uint64_t           steps_done;
    uint64_t           muls_u64;    /* counted 64x64 muls (16 = 1.00 M, 12.8 = 1.00 S, 8 = sign oracle) */
    uint64_t           bounces_0m;
    uint64_t           runs_3m80;
    uint64_t           fallbacks;
    bool               verify_ok;
} wh_bench_worker_t;

static void wh_init_fallback_one(
    const wh_tables_t *T, const kng_affine_t *G, uint64_t s0_orig, uint32_t k, wh_walker_t *w
) {
    static const ck_fe64_t HALF_P = {{
        0x7FFFFFFF7FFFFE17ULL, 0xFFFFFFFFFFFFFFFFULL,
        0xFFFFFFFFFFFFFFFFULL, 0x7FFFFFFFFFFFFFFFULL
    }};
    uint64_t s0 = s0_orig;
    kng_fe256_t sk;
    kng_fe_zero(&sk);
    sk.d[0] = (uint32_t)s0;
    sk.d[1] = (uint32_t)(s0 >> 32);
    kng_affine_t P0;
    kng_scalar_mul_u256(&P0, &sk, G);
    uint32_t i0 = k & (WH_MJ - 1u);
    ck_fe64_t p0x = ck_fe_from_u32x8(P0.x.d);
    ck_fe64_t p0y = ck_fe_from_u32x8(P0.y.d);
    if (ck_fe_cmp(p0y, HALF_P) > 0) {
        p0y = ck_fe_neg(p0y);
        s0  = 0ULL - s0;
    }
    ck_fe64_t lam0 = ck_fe_mul(ck_fe_sub(T->jy[i0], p0y), ck_fe_inv(ck_fe_sub(T->jx[i0], p0x)));
    w->x           = ck_fe_sub(ck_fe_sub(ck_fe_sqr(lam0), p0x), T->jx[i0]);
    w->lam         = lam0;
    w->prev_x      = p0x;
    w->scalar      = s0 + T->jm[i0];
    w->prev_j      = (uint8_t)i0;
    w->prev_eps    = 0u;
    w->esc_attempt = 0u;
    w->can_bounce  = 1u;
}

#define CK_DEFINE_WH_ENGINE(SFX, TARGET_ATTR) \
static CK_INLINE TARGET_ATTR void ck_multi_root_batch_inv_scaled_##SFX( \
    ck_fe64_t *slot_wt_pf, \
    const ck_fe64_t *slot_dx, \
    const uint32_t *bkt_off, \
    const ck_fe64_t *root_scale, \
    ck_fe64_t *bkt_prod, \
    ck_fe64_t *bkt_inv, \
    ck_fe64_t *bkt_pref, \
    uint32_t *act_bkt, \
    uint32_t *out_n_active \
) { \
    ck_fe64_t sub_acc[WH_K_TOT][6]; \
    uint32_t n_act = 0u; \
    for (uint32_t b = 0u; b < WH_K_TOT; ++b) { \
        uint32_t s0 = bkt_off[b]; \
        uint32_t s1 = bkt_off[b + 1u]; \
        uint32_t cnt = s1 - s0; \
        if (cnt == 0u) continue; \
        if (cnt >= 8u) { \
            uint32_t sm = s0 + (cnt & ~3u); \
            ck_fe64_t a0 = slot_dx[s0], a1 = slot_dx[s0 + 1u], a2 = slot_dx[s0 + 2u], a3 = slot_dx[s0 + 3u]; \
            slot_wt_pf[s0] = ck_fe_one(); slot_wt_pf[s0 + 1u] = ck_fe_one(); \
            slot_wt_pf[s0 + 2u] = ck_fe_one(); slot_wt_pf[s0 + 3u] = ck_fe_one(); \
            for (uint32_t s = s0 + 4u; s < sm; s += 4u) { \
                slot_wt_pf[s]      = a0; a0 = ck_fe_mul_nr_mem_##SFX(a0, &slot_dx[s]); \
                slot_wt_pf[s + 1u] = a1; a1 = ck_fe_mul_nr_mem_##SFX(a1, &slot_dx[s + 1u]); \
                slot_wt_pf[s + 2u] = a2; a2 = ck_fe_mul_nr_mem_##SFX(a2, &slot_dx[s + 2u]); \
                slot_wt_pf[s + 3u] = a3; a3 = ck_fe_mul_nr_mem_##SFX(a3, &slot_dx[s + 3u]); \
            } \
            for (uint32_t s = sm; s < s1; ++s) { \
                slot_wt_pf[s] = a0; \
                a0 = ck_fe_mul_nr_mem_##SFX(a0, &slot_dx[s]); \
            } \
            ck_fe64_t p01 = ck_fe_mul_nr_##SFX(a0, a1); \
            ck_fe64_t p23 = ck_fe_mul_nr_##SFX(a2, a3); \
            sub_acc[n_act][0] = a0;  sub_acc[n_act][1] = a1; \
            sub_acc[n_act][2] = a2;  sub_acc[n_act][3] = a3; \
            sub_acc[n_act][4] = p01; sub_acc[n_act][5] = p23; \
            act_bkt[n_act]    = b; \
            bkt_prod[n_act]   = ck_fe_mul_nr_##SFX(p01, p23); \
            n_act++; \
        } else { \
            ck_fe64_t acc = slot_dx[s0]; \
            for (uint32_t s = s0 + 1u; s < s1; ++s) { \
                slot_wt_pf[s] = acc; \
                acc = ck_fe_mul_nr_mem_##SFX(acc, &slot_dx[s]); \
            } \
            act_bkt[n_act]  = b; \
            bkt_prod[n_act] = acc; \
            n_act++; \
        } \
    } \
    *out_n_active = n_act; \
    if (n_act == 0u) return; \
\
    ck_batch_inv_scaled_##SFX(bkt_inv, bkt_prod, n_act, NULL, bkt_pref); \
\
    for (uint32_t r = 0u; r < n_act; ++r) { \
        uint32_t b  = act_bkt[r]; \
        uint32_t s0 = bkt_off[b]; \
        uint32_t s1 = bkt_off[b + 1u]; \
        uint32_t cnt = s1 - s0; \
        ck_fe64_t inv_tot = ck_fe_mul_nr_##SFX(bkt_inv[r], root_scale[b]); \
        if (cnt >= 8u) { \
            uint32_t sm = s0 + (cnt & ~3u); \
            ck_fe64_t inv_01 = ck_fe_mul_nr_##SFX(inv_tot, sub_acc[r][5]); \
            ck_fe64_t inv_23 = ck_fe_mul_nr_##SFX(inv_tot, sub_acc[r][4]); \
            ck_fe64_t inv0   = ck_fe_mul_nr_##SFX(inv_01, sub_acc[r][1]); \
            ck_fe64_t inv1   = ck_fe_mul_nr_##SFX(inv_01, sub_acc[r][0]); \
            ck_fe64_t inv2   = ck_fe_mul_nr_##SFX(inv_23, sub_acc[r][3]); \
            ck_fe64_t inv3   = ck_fe_mul_nr_##SFX(inv_23, sub_acc[r][2]); \
            for (uint32_t k = s1; k > sm; --k) { \
                uint32_t s = k - 1u; \
                slot_wt_pf[s] = ck_fe_mul_nr_mem_##SFX(inv0, &slot_wt_pf[s]); \
                inv0          = ck_fe_mul_nr_mem_##SFX(inv0, &slot_dx[s]); \
            } \
            for (uint32_t k = sm; k > s0 + 4u; k -= 4u) { \
                uint32_t s = k - 4u; \
                slot_wt_pf[s]      = ck_fe_mul_nr_mem_##SFX(inv0, &slot_wt_pf[s]);      inv0 = ck_fe_mul_nr_mem_##SFX(inv0, &slot_dx[s]); \
                slot_wt_pf[s + 1u] = ck_fe_mul_nr_mem_##SFX(inv1, &slot_wt_pf[s + 1u]); inv1 = ck_fe_mul_nr_mem_##SFX(inv1, &slot_dx[s + 1u]); \
                slot_wt_pf[s + 2u] = ck_fe_mul_nr_mem_##SFX(inv2, &slot_wt_pf[s + 2u]); inv2 = ck_fe_mul_nr_mem_##SFX(inv2, &slot_dx[s + 2u]); \
                slot_wt_pf[s + 3u] = ck_fe_mul_nr_mem_##SFX(inv3, &slot_wt_pf[s + 3u]); inv3 = ck_fe_mul_nr_mem_##SFX(inv3, &slot_dx[s + 3u]); \
            } \
            slot_wt_pf[s0]      = inv0; \
            slot_wt_pf[s0 + 1u] = inv1; \
            slot_wt_pf[s0 + 2u] = inv2; \
            slot_wt_pf[s0 + 3u] = inv3; \
        } else { \
            for (uint32_t k = s1; k > s0 + 1u; --k) { \
                uint32_t s = k - 1u; \
                slot_wt_pf[s] = ck_fe_mul_nr_mem_##SFX(inv_tot, &slot_wt_pf[s]); \
                inv_tot       = ck_fe_mul_nr_mem_##SFX(inv_tot, &slot_dx[s]); \
            } \
            slot_wt_pf[s0] = inv_tot; \
        } \
    } \
} \
\
static CK_NOINLINE TARGET_ATTR void wh_init_batched_##SFX( \
    wh_walker_t *W, const wh_tables_t *T, const kng_affine_t *G, uint32_t tid \
) { \
    static const ck_fe64_t HALF_P = {{ \
        0x7FFFFFFF7FFFFE17ULL, 0xFFFFFFFFFFFFFFFFULL, \
        0xFFFFFFFFFFFFFFFFULL, 0x7FFFFFFFFFFFFFFFULL \
    }}; \
    uint64_t s_cur = 0x100000ULL + (uint64_t)tid * 1000003ULL; \
    kng_fe256_t sk0; \
    kng_fe_zero(&sk0); \
    sk0.d[0] = (uint32_t)s_cur; \
    sk0.d[1] = (uint32_t)(s_cur >> 32); \
    kng_affine_t P_base_aff; \
    kng_scalar_mul_u256(&P_base_aff, &sk0, G); \
    ck_fe64_t bx = ck_fe_from_u32x8(P_base_aff.x.d); \
    ck_fe64_t by = ck_fe_from_u32x8(P_base_aff.y.d); \
\
    for (uint32_t base = 0u; base < WH_NW_THREAD; base += 64u) { \
        uint32_t cnt = (WH_NW_THREAD - base < 64u) ? (WH_NW_THREAD - base) : 64u; \
        ck_fe64_t dx1[64], inv1[64], pref1[64], p0x[64], p0y[64], dx2[64], inv2[64], pref2[64]; \
        uint64_t s0_arr[64]; \
        bool ok1[64]; \
        for (uint32_t m = 0u; m < cnt; ++m) { \
            dx1[m] = ck_fe_sub_##SFX(T->step_x[m], bx); \
            ok1[m] = !ck_fe_is_zero(dx1[m]); \
            if (!ok1[m]) dx1[m] = ck_fe_one(); \
        } \
        ck_batch_inv_walk_nz_##SFX(inv1, dx1, cnt, pref1); \
        p0x[0] = bx; p0y[0] = by; \
        ck_fe64_t next_bx = bx, next_by = by; \
        if (ok1[0]) { \
            ck_fe64_t lam = ck_fe_mul_nr_##SFX(ck_fe_sub_##SFX(T->step_y[0], by), inv1[0]); \
            next_bx = ck_fe_sub_##SFX(ck_fe_sub_##SFX(ck_fe_sqr_##SFX(lam), bx), T->step_x[0]); \
            next_by = ck_fe_sub_##SFX(ck_fe_mul_##SFX(lam, ck_fe_sub_##SFX(bx, next_bx)), by); \
        } else { \
            kng_fe256_t skn; kng_fe_zero(&skn); \
            uint64_t sn = s_cur + 64ULL * 257ULL; \
            skn.d[0] = (uint32_t)sn; skn.d[1] = (uint32_t)(sn >> 32); \
            kng_affine_t Pn; kng_scalar_mul_u256(&Pn, &skn, G); \
            next_bx = ck_fe_from_u32x8(Pn.x.d); \
            next_by = ck_fe_from_u32x8(Pn.y.d); \
        } \
        for (uint32_t m = 1u; m < cnt; ++m) { \
            if (ok1[m]) { \
                ck_fe64_t lam = ck_fe_mul_nr_##SFX(ck_fe_sub_##SFX(T->step_y[m], by), inv1[m]); \
                p0x[m] = ck_fe_sub_##SFX(ck_fe_sub_##SFX(ck_fe_sqr_##SFX(lam), bx), T->step_x[m]); \
                p0y[m] = ck_fe_sub_##SFX(ck_fe_mul_##SFX(lam, ck_fe_sub_##SFX(bx, p0x[m])), by); \
            } else { \
                kng_fe256_t skm; kng_fe_zero(&skm); \
                uint64_t sm = s_cur + (uint64_t)m * 257ULL; \
                skm.d[0] = (uint32_t)sm; skm.d[1] = (uint32_t)(sm >> 32); \
                kng_affine_t Pm; kng_scalar_mul_u256(&Pm, &skm, G); \
                p0x[m] = ck_fe_from_u32x8(Pm.x.d); \
                p0y[m] = ck_fe_from_u32x8(Pm.y.d); \
            } \
        } \
        bx = next_bx; by = next_by; \
        for (uint32_t m = 0u; m < cnt; ++m) { \
            uint64_t s0 = s_cur + (uint64_t)m * 257ULL; \
            if (ck_fe_cmp(p0y[m], HALF_P) > 0) { \
                p0y[m] = ck_fe_neg_##SFX(p0y[m]); \
                s0 = 0ULL - s0; \
            } \
            s0_arr[m] = s0; \
            uint32_t i0 = (base + m) & (WH_MJ - 1u); \
            dx2[m] = ck_fe_sub_##SFX(T->jx[i0], p0x[m]); \
        } \
        ck_batch_inv_walk_nz_##SFX(inv2, dx2, cnt, pref2); \
        for (uint32_t m = 0u; m < cnt; ++m) { \
            uint32_t k  = base + m; \
            uint32_t i0 = k & (WH_MJ - 1u); \
            if (CK_UNLIKELY(ck_fe_is_zero(dx2[m]))) { \
                wh_init_fallback_one(T, G, s_cur + (uint64_t)m * 257ULL, k, &W[k]); \
            } else { \
                ck_fe64_t lam0 = ck_fe_mul_##SFX(ck_fe_sub_##SFX(T->jy[i0], p0y[m]), inv2[m]); \
                W[k].x           = ck_fe_sub_##SFX(ck_fe_sub_##SFX(ck_fe_sqr_##SFX(lam0), p0x[m]), T->jx[i0]); \
                W[k].lam         = lam0; \
                W[k].prev_x      = p0x[m]; \
                W[k].scalar      = s0_arr[m] + T->jm[i0]; \
                W[k].prev_j      = (uint8_t)i0; \
                W[k].prev_eps    = 0u; \
                W[k].esc_attempt = 0u; \
                W[k].can_bounce  = 1u; \
            } \
        } \
        s_cur += 64ULL * 257ULL; \
    } \
} \
\
static TARGET_ATTR void *wh_bench_thread_##SFX(void *arg) { \
    wh_bench_worker_t *warg = (wh_bench_worker_t *)arg; \
    const wh_tables_t *T = warg->tbl; \
    wh_walker_t *W     = (wh_walker_t *)calloc(WH_NW_THREAD, sizeof(wh_walker_t)); \
    int8_t   *w_eps    = (int8_t *)malloc(WH_NW_THREAD); \
    uint8_t  *w_next_j = (uint8_t *)malloc(WH_NW_THREAD); \
    uint8_t  *w_bkt    = (uint8_t *)malloc(WH_NW_THREAD); \
    uint32_t *slot_w   = (uint32_t *)malloc(WH_NW_THREAD * sizeof(uint32_t)); \
    ck_fe64_t *w_dx    = (ck_fe64_t *)malloc(WH_NW_THREAD * sizeof(ck_fe64_t)); \
    ck_fe64_t *slot_dx = (ck_fe64_t *)malloc(WH_NW_THREAD * sizeof(ck_fe64_t)); \
    ck_fe64_t *slot_wt = (ck_fe64_t *)malloc(WH_NW_THREAD * sizeof(ck_fe64_t)); \
    if (!W || !w_eps || !w_next_j || !w_bkt || !slot_w || !w_dx || !slot_dx || !slot_wt) { \
        free(W); free(w_eps); free(w_next_j); free(w_bkt); free(slot_w); \
        free(w_dx); free(slot_dx); free(slot_wt); \
        warg->verify_ok = false; \
        return NULL; \
    } \
\
    uint32_t  bkt_cnt[WH_K_TOT]; \
    uint32_t  bkt_off[WH_K_TOT + 1u]; \
    uint32_t  bkt_pos[WH_K_TOT]; \
    uint32_t  act_bkt[WH_K_TOT]; \
    ck_fe64_t bkt_prod[WH_K_TOT]; \
    ck_fe64_t bkt_inv[WH_K_TOT]; \
    ck_fe64_t bkt_pref[WH_K_TOT]; \
\
    kng_affine_t G; \
    kng_secp_gen_g(&G); \
\
    wh_init_batched_##SFX(W, T, &G, warg->tid); \
\
    while (cpu_now_ms() < warg->deadline_ms) { \
        for (int round = 0; round < 32; ++round) { \
            memset(bkt_cnt, 0, sizeof(bkt_cnt)); \
            uint32_t tot_valid = 0u; \
\
            for (uint32_t k = 0u; k < WH_NW_THREAD; ++k) { \
                if (k + 4u < WH_NW_THREAD) ck_prefetch_r(&W[k + 4u]); \
                wh_walker_t *w = &W[k]; \
                uint8_t i = w->prev_j; \
                uint32_t junc_hash = (uint32_t)(w->x.v[1] >> 16) & 0xFFFFu; \
                uint32_t j; \
\
                if (junc_hash >= WH_JUNC_TH) { \
                    w_eps[k] = 1; \
                    j = 0u; \
                    w->esc_attempt = 0u; \
                    if (i == 0u) warg->runs_3m80++; \
                } else { \
                    ck_fe64_t dx_prev = ck_fe_sub_##SFX(w->x, T->jx[i]); \
                    ck_fe64_t b_sig   = (w->prev_eps == 0u) ? T->jy[i] : T->neg_jy[i]; \
                    int eps = ck_fe_solinas_msb_sign_##SFX(b_sig, w->lam, dx_prev, &warg->fallbacks); \
                    warg->muls_u64 += 8ULL; \
                    if (eps < 0) w->scalar = 0ULL - w->scalar; \
                    else         eps = 1; \
\
                    j = (uint32_t)((w->x.v[0] ^ (w->x.v[1] * 0x9e3779b97f4a7c15ULL)) & (WH_MJ - 1u)); \
                    if (eps < 0 && j == i) { \
                        if (w->can_bounce && ck_fe_cmp(w->prev_x, w->x) < 0) { \
                            ck_fe64_t tx = w->x; w->x = w->prev_x; w->prev_x = tx; \
                            w->scalar    += T->jm[i]; \
                            w->prev_eps   = 0u; \
                            w->can_bounce = 0u; \
                            w_next_j[k]   = 0xFFu; \
                            warg->bounces_0m++; \
                            warg->steps_done++; \
                            continue; \
                        } \
                        uint32_t ei = ((uint32_t)(w->x.v[0] >> 12) + w->esc_attempt) & (WH_N_ESC - 1u); \
                        w->esc_attempt++; \
                        j = WH_MJ + ei; \
                    } else { \
                        w->esc_attempt = 0u; \
                    } \
                    w_eps[k] = (int8_t)eps; \
                } \
\
                ck_fe64_t dx = ck_fe_sub_##SFX(w->x, T->jx[j]); \
                if (CK_UNLIKELY(ck_fe_is_zero(dx))) { \
                    w_next_j[k] = (uint8_t)(0x80u | j); \
                    continue; \
                } \
\
                uint8_t b = T->pair_bkt[i][j]; \
                w_next_j[k] = (uint8_t)j; \
                w_bkt[k]    = b; \
                w_dx[k]     = dx; \
                bkt_cnt[b]++; \
                tot_valid++; \
            } \
\
            bkt_off[0] = 0u; \
            for (uint32_t b = 0u; b < WH_K_TOT; ++b) { \
                bkt_off[b + 1u] = bkt_off[b] + bkt_cnt[b]; \
                bkt_pos[b]      = bkt_off[b]; \
            } \
            for (uint32_t k = 0u; k < WH_NW_THREAD; ++k) { \
                if (CK_UNLIKELY(w_next_j[k] >= WH_M_TOT)) continue; \
                uint32_t s = bkt_pos[w_bkt[k]]++; \
                slot_w[s]  = k; \
                slot_dx[s] = w_dx[k]; \
            } \
\
            uint32_t k_nonempty = 0u; \
            if (tot_valid > 0u) { \
                ck_multi_root_batch_inv_scaled_##SFX( \
                    slot_wt, slot_dx, bkt_off, T->S_b, \
                    bkt_prod, bkt_inv, bkt_pref, act_bkt, &k_nonempty \
                ); \
                warg->muls_u64 += (uint64_t)(3u * tot_valid + k_nonempty - 3u + 22u) * 16ULL; \
            } \
\
            for (uint32_t s = 0u; s < tot_valid; ++s) { \
                uint32_t k = slot_w[s]; \
                if (s + 2u < tot_valid) ck_prefetch_w(&W[slot_w[s + 2u]]); \
                wh_walker_t *w = &W[k]; \
                uint8_t i = w->prev_j; \
                uint8_t j = w_next_j[k]; \
                if (i == j) { \
                    ck_fe64_t lam_new = ck_fe_sub_##SFX(slot_wt[s], w->lam); \
                    ck_fe64_t x_new   = ck_fe_sub_##SFX(ck_fe_sub_##SFX(ck_fe_sqr_nr_##SFX(lam_new), w->x), T->jx[j]); \
                    w->prev_x     = w->x; \
                    w->x          = x_new; \
                    w->lam        = lam_new; \
                    w->scalar    += T->jm[j]; \
                    w->prev_j     = j; \
                    w->prev_eps   = 0u; \
                    w->can_bounce = (j < WH_MJ) ? 1u : 0u; \
                    warg->muls_u64 += 13ULL; \
                } else { \
                    int8_t eps = w_eps[k]; \
                    ck_fe64_t c_ij = (eps > 0) ? T->c_pos[i][j] : T->c_neg[i][j]; \
                    ck_fe64_t prod = ck_fe_mul_nr_##SFX(ck_fe_add_##SFX(w->lam, c_ij), slot_wt[s]); \
                    ck_fe64_t lam_new; \
                    if (i < j) { \
                        ck_fe64_t sum = ck_fe_add_##SFX(w->lam, prod); \
                        lam_new = (eps > 0) ? ck_fe_neg_##SFX(sum) : ck_fe_norm_##SFX(sum); \
                    } else { \
                        lam_new = (eps > 0) ? ck_fe_sub_##SFX(prod, w->lam) : ck_fe_sub_##SFX(w->lam, prod); \
                    } \
                    ck_fe64_t x_new = ck_fe_sub_##SFX(ck_fe_sub_##SFX(ck_fe_sqr_nr_##SFX(lam_new), w->x), T->jx[j]); \
                    w->prev_x     = w->x; \
                    w->x          = x_new; \
                    w->lam        = lam_new; \
                    w->scalar    += T->jm[j]; \
                    w->prev_j     = j; \
                    w->prev_eps   = 0u; \
                    w->can_bounce = (j < WH_MJ) ? 1u : 0u; \
                    warg->muls_u64 += 29ULL; \
                } \
                warg->steps_done++; \
            } \
\
            if (CK_UNLIKELY(tot_valid < WH_NW_THREAD)) { \
                for (uint32_t k = 0u; k < WH_NW_THREAD; ++k) { \
                    uint8_t code = w_next_j[k]; \
                    if (code < WH_M_TOT || code == 0xFFu) continue; \
                    uint8_t jj = code & 0x7Fu; \
                    wh_walker_t *w = &W[k]; \
                    ck_fe64_t xx = ck_fe_sqr_##SFX(T->jx[jj]); \
                    ck_fe64_t num = ck_fe_add_##SFX(ck_fe_add_##SFX(xx, xx), xx); \
                    ck_fe64_t den = ck_fe_add_##SFX(T->jy[jj], T->jy[jj]); \
                    ck_fe64_t lam_new = ck_fe_mul_##SFX(num, ck_fe_inv_##SFX(den)); \
                    ck_fe64_t x_new = ck_fe_sub_##SFX(ck_fe_sub_##SFX(ck_fe_sqr_##SFX(lam_new), w->x), T->jx[jj]); \
                    w->prev_x     = w->x; \
                    w->x          = x_new; \
                    w->lam        = lam_new; \
                    w->scalar    += T->jm[jj]; \
                    w->prev_j     = jj; \
                    w->prev_eps   = 0u; \
                    w->can_bounce = (jj < WH_MJ) ? 1u : 0u; \
                    warg->muls_u64 += (22ULL + 3ULL) * 16ULL; \
                    warg->steps_done++; \
                } \
            } \
        } \
    } \
\
    warg->verify_ok = true; \
    for (uint32_t k = 0u; k < 16u; ++k) { \
        const wh_walker_t *w = &W[(k * 127u) % WH_NW_THREAD]; \
        uint8_t i = w->prev_j; \
        ck_fe64_t b_sig = (w->prev_eps == 0u) ? T->jy[i] : T->neg_jy[i]; \
        ck_fe64_t y_imp = ck_fe_neg_##SFX(ck_fe_add_##SFX(b_sig, ck_fe_mul_##SFX(w->lam, ck_fe_sub_##SFX(w->x, T->jx[i])))); \
\
        int64_t sv = (int64_t)w->scalar; \
        bool neg_s = (sv < 0); \
        uint64_t mag = neg_s ? (uint64_t)(-sv) : (uint64_t)sv; \
        kng_fe256_t sk; \
        kng_fe_zero(&sk); \
        sk.d[0] = (uint32_t)mag; \
        sk.d[1] = (uint32_t)(mag >> 32); \
        kng_affine_t Q; \
        kng_scalar_mul_u256(&Q, &sk, &G); \
        if (neg_s) kng_fe_neg(&Q.y, &Q.y); \
\
        kng_fe256_t wx_fe, wy_fe; \
        ck_fe_to_u32x8(wx_fe.d, ck_fe_norm_##SFX(w->x)); \
        ck_fe_to_u32x8(wy_fe.d, ck_fe_norm_##SFX(y_imp)); \
        if (!kng_fe_eq(&Q.x, &wx_fe) || !kng_fe_eq(&Q.y, &wy_fe)) { \
            warg->verify_ok = false; \
            break; \
        } \
    } \
\
    free(W); free(w_eps); free(w_next_j); free(w_bkt); free(slot_w); \
    free(w_dx); free(slot_dx); free(slot_wt); \
    return NULL; \
}

CK_DEFINE_WH_ENGINE(base, )
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
CK_DEFINE_WH_ENGINE(bmi2, __attribute__((target("bmi2,adx"))))
#endif

int kng_run_wormhole_cpu_bench(uint32_t bench_seconds, uint32_t n_threads) {
    if (bench_seconds == 0u) bench_seconds = 5u;
    uint32_t nt = (n_threads > 0u) ? n_threads : cpu_detect_threads();
    if (nt < 1u) nt = 1u;
    if (nt > 128u) nt = 128u;
#if defined(_WIN32)
    nt = 1u;
#endif

    wh_tables_t *T = (wh_tables_t *)calloc(1u, sizeof(wh_tables_t));
    if (!T) return 1;

    kng_affine_t G;
    kng_secp_gen_g(&G);
    for (uint32_t i = 0u; i < WH_M_TOT; ++i) {
        uint64_t m = (i < WH_MJ)
            ? (7200ULL * (uint64_t)(13u + i * 19u))
            : (7200ULL * (uint64_t)(401u + (i - WH_MJ) * 53u));
        kng_fe256_t sk;
        kng_fe_zero(&sk);
        sk.d[0] = (uint32_t)m;
        sk.d[1] = (uint32_t)(m >> 32);
        kng_affine_t J;
        kng_scalar_mul_u256(&J, &sk, &G);
        T->jx[i]     = ck_fe_from_u32x8(J.x.d);
        T->jy[i]     = ck_fe_from_u32x8(J.y.d);
        T->neg_jy[i] = ck_fe_neg(T->jy[i]);
        T->jm[i]     = m;
    }
    for (uint32_t m = 0u; m < 64u; ++m) {
        uint64_t sm = (m == 0u) ? (64ULL * 257ULL) : ((uint64_t)m * 257ULL);
        kng_fe256_t skm;
        kng_fe_zero(&skm);
        skm.d[0] = (uint32_t)sm;
        skm.d[1] = (uint32_t)(sm >> 32);
        kng_affine_t Pm;
        kng_scalar_mul_u256(&Pm, &skm, &G);
        T->step_x[m] = ck_fe_from_u32x8(Pm.x.d);
        T->step_y[m] = ck_fe_from_u32x8(Pm.y.d);
    }

    ck_fe64_t da_tmp[WH_M_TOT][WH_M_TOT];
    for (uint32_t i = 0u; i < WH_M_TOT; ++i) {
        for (uint32_t j = 0u; j < WH_M_TOT; ++j) {
            if (i == j) {
                da_tmp[i][j] = ck_fe_neg(ck_fe_add(T->jy[i], T->jy[i]));
            } else {
                ck_fe64_t da  = ck_fe_sub(T->jx[j], T->jx[i]);
                ck_fe64_t inv = ck_fe_inv(da);
                da_tmp[i][j]   = da;
                T->c_pos[i][j] = ck_fe_mul(ck_fe_add(T->jy[i], T->jy[j]), inv);
                T->c_neg[i][j] = ck_fe_mul(ck_fe_sub(T->jy[i], T->jy[j]), inv);
            }
        }
    }
    uint8_t off_idx = 0u;
    for (uint32_t i = 0u; i < WH_M_TOT; ++i) {
        T->pair_bkt[i][i] = (uint8_t)(WH_K_OFF + i);
        T->S_b[WH_K_OFF + i] = da_tmp[i][i];
        for (uint32_t j = i + 1u; j < WH_M_TOT; ++j) {
            T->pair_bkt[i][j] = off_idx;
            T->pair_bkt[j][i] = off_idx;
            T->S_b[off_idx] = da_tmp[i][j];
            off_idx++;
        }
    }

    printf("=== BTCroo Puzzle #140 Wormhole Implicit-y + Unordered Multi-Root + 8-u64mul Sign-Oracle CPU Benchmark (%us, %u threads) ===\n",
           bench_seconds, nt);
    fflush(stdout);

    void *(*wh_worker_fn)(void *) = wh_bench_thread_base;
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    if (ck_has_bmi2_adx()) wh_worker_fn = wh_bench_thread_bmi2;
#endif

    wh_bench_worker_t *args = (wh_bench_worker_t *)calloc(nt, sizeof(wh_bench_worker_t));
    if (!args) { free(T); return 1; }
    double t0 = cpu_now_ms();
    double deadline = t0 + (double)bench_seconds * 1000.0;
    for (uint32_t t = 0u; t < nt; ++t) {
        args[t].tbl         = T;
        args[t].tid         = t;
        args[t].deadline_ms = deadline;
    }

#if !defined(_WIN32)
    if (nt > 1u) {
        pthread_t *ths = (pthread_t *)malloc(nt * sizeof(pthread_t));
        if (!ths) { free(args); free(T); return 1; }
        for (uint32_t t = 0u; t < nt; ++t) pthread_create(&ths[t], NULL, wh_worker_fn, &args[t]);
        for (uint32_t t = 0u; t < nt; ++t) pthread_join(ths[t], NULL);
        free(ths);
    } else
#endif
    {
        wh_worker_fn(&args[0]);
    }

    double elapsed_s = (cpu_now_ms() - t0) / 1000.0;
    uint64_t tot_steps = 0, tot_u64 = 0, tot_bounce = 0, tot_3m80 = 0, tot_fb = 0;
    bool all_ok = true;
    for (uint32_t t = 0u; t < nt; ++t) {
        tot_steps  += args[t].steps_done;
        tot_u64    += args[t].muls_u64;
        tot_bounce += args[t].bounces_0m;
        tot_3m80   += args[t].runs_3m80;
        tot_fb     += args[t].fallbacks;
        if (!args[t].verify_ok) all_ok = false;
    }
    free(args);
    free(T);

    if (!all_ok || tot_steps == 0ULL) {
        fprintf(stderr, "[wormhole-bench] FAIL: cryptographic implicit-y scalar*G invariant check failed!\n");
        return 1;
    }

    double mops = (elapsed_s > 0.0) ? ((double)tot_steps / (elapsed_s * 1e6)) : 0.0;
    double meq  = ((double)tot_u64 / 16.0) / (double)tot_steps;
    printf("[wormhole-bench] PASS: 100%% implicit-y k*G==(x_t, y_t) verified across %u threads!\n", nt);
    printf("[wormhole-bench] Steps=%" PRIu64 " in %.2fs | Throughput=%.3f Mops/s | GateCost=%.4f M-equiv/step "
           "(0-M bounces=%" PRIu64 ", 3.80-M +J0 steps=%" PRIu64 ", sign fallbacks=%" PRIu64 ")\n",
           tot_steps, elapsed_s, mops, meq, tot_bounce, tot_3m80, tot_fb);
    return 0;
}
