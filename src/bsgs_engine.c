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

static void u256_set_u64(kng_fe256_t *out, uint64_t v) {
    kng_fe_zero(out);
    out->d[0] = (uint32_t)(v & 0xFFFFFFFFULL);
    out->d[1] = (uint32_t)(v >> 32);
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
 * Field Exponentiation & Scratch-Buffered Montgomery Batch Inversion
 * ============================================================================ */

static void bsgs_fe_pow_u32x8(kng_fe256_t *r, const kng_fe256_t *base, const uint32_t exp[8]) {
    kng_fe256_t acc, cur = *base;
    kng_fe_one(&acc);
    for (int w = 0; w < 8; ++w) {
        uint32_t bits = exp[w];
        for (int b = 0; b < 32; ++b) {
            if (bits & (1u << b)) {
                kng_fe_mul(&acc, &acc, &cur);
            }
            kng_fe_sqr(&cur, &cur);
        }
    }
    *r = acc;
}

/* Exact Montgomery batch inversion with caller-provided scratch buffer (zero mallocs):
 * 3*(n_nz - 1) M + 1 I. Leaves zero entries mapped to zero. */
static void bsgs_fe_batch_inv_scratch(
    kng_fe256_t *out,
    const kng_fe256_t *in,
    kng_fe256_t *pref,
    size_t n
) {
    if (n == 0u) return;
    kng_fe256_t acc;
    kng_fe_one(&acc);
    size_t first_nz = (size_t)-1;
    for (size_t i = 0; i < n; ++i) {
        pref[i] = acc;
        if (!kng_fe_is_zero(&in[i])) {
            if (first_nz == (size_t)-1) {
                acc = in[i];
                first_nz = i;
            } else {
                kng_fe_mul(&acc, &acc, &in[i]);
            }
        }
    }
    if (first_nz == (size_t)-1) {
        for (size_t i = 0; i < n; ++i) kng_fe_zero(&out[i]);
        return;
    }
    kng_fe256_t inv_acc;
    kng_fe_inv(&inv_acc, &acc);
    for (size_t k = n; k > 0u; --k) {
        size_t i = k - 1u;
        if (kng_fe_is_zero(&in[i])) {
            kng_fe_zero(&out[i]);
        } else if (i == first_nz) {
            out[i] = inv_acc;
        } else {
            kng_fe_mul(&out[i], &inv_acc, &pref[i]);
            kng_fe_mul(&inv_acc, &inv_acc, &in[i]);
        }
    }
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
    kng_fe256_t s_fe;
    kng_secp_gen_g(&G);
    u256_set_u64(&s_fe, stride_S);
    kng_scalar_mul_u256(&J, &s_fe, &G);
    if (J.inf || kng_fe_is_zero(&J.y)) return false;

    /* w = 4 * b^2 mod p */
    kng_fe256_t b2, two_b2, four_b2;
    kng_fe_sqr(&b2, &J.y);
    kng_fe_add(&two_b2, &b2, &b2);
    kng_fe_add(&four_b2, &two_b2, &two_b2);

    /* gamma = (4 * b^2)^((p + 2) / 9) mod p; valid cubic residue iff gamma^3 == 4 * b^2 */
    kng_fe256_t gamma, g2, g3;
    bsgs_fe_pow_u32x8(&gamma, &four_b2, SECP_EXP_CBRT);
    kng_fe_sqr(&g2, &gamma);
    kng_fe_mul(&g3, &g2, &gamma);
    if (!kng_fe_eq(&g3, &four_b2)) return false;

    /* Optional quadratic residue check sigma^2 == gamma (density 1/2 -> total 1/6)
     * so E : y^2 = x^3 + 7 maps isomorphically to E' : w^2 = z^3 + 7*gamma^{-3}
     * via (z, w) = (sigma^{-2}*x, sigma^{-3}*y)! */
    kng_fe256_t sigma, s2;
    bsgs_fe_pow_u32x8(&sigma, &gamma, SECP_EXP_SQRT);
    kng_fe_sqr(&s2, &sigma);
    bool has_sigma = kng_fe_eq(&s2, &gamma);
    if (require_sigma && !has_sigma) return false;

    kng_fe256_t inv_gamma, inv_sigma3;
    kng_fe_zero(&inv_sigma3);
    if (has_sigma) {
        kng_fe256_t inv_sigma;
        kng_fe_inv(&inv_sigma, &sigma);
        kng_fe_sqr(&inv_gamma, &inv_sigma);
        kng_fe_mul(&inv_sigma3, &inv_gamma, &inv_sigma);
    } else {
        kng_fe_inv(&inv_gamma, &gamma);
    }

    /* a_tilde = a * gamma^{-1}
     * D_tilde = 3 * a_tilde^2 = 3 * a^2 * gamma^{-2}
     * C_tilde = 2 * a_tilde - D_tilde^2 = (2*a - 9*a^4/(4*b^2)) * gamma^{-1} */
    kng_fe256_t a_tilde, at2, D_tilde, D2, two_a, C_tilde;
    kng_fe_mul(&a_tilde, &J.x, &inv_gamma);
    kng_fe_sqr(&at2, &a_tilde);
    kng_fe_add(&D_tilde, &at2, &at2);
    kng_fe_add(&D_tilde, &D_tilde, &at2);
    kng_fe_sqr(&D2, &D_tilde);
    kng_fe_add(&two_a, &a_tilde, &a_tilde);
    kng_fe_sub(&C_tilde, &two_a, &D2);

    out->stride_S   = stride_S;
    out->J          = J;
    out->gamma      = gamma;
    out->sigma      = has_sigma ? sigma : (kng_fe256_t){{0}};
    out->inv_gamma  = inv_gamma;
    out->inv_sigma3 = inv_sigma3;
    out->a_tilde    = a_tilde;
    out->C_tilde    = C_tilde;
    out->D_tilde    = D_tilde;
    out->has_sigma  = has_sigma;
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
    size_t nz_zeros = 0u;
    for (size_t i = 0; i < count; ++i) {
        kng_fe_sub(&dx_buf[i], &z_cur[i], &stride->a_tilde);
        if (kng_fe_is_zero(&dx_buf[i])) {
            if (zero_indices) zero_indices[nz_zeros] = i;
            nz_zeros++;
        }
    }
    if (out_zero_count) *out_zero_count = nz_zeros;

    /* 3*(count-1)/count M + 1/count I */
    bsgs_fe_batch_inv_scratch(inv_buf, dx_buf, pref_buf, count);

    /* 1S + 3A per lane: z_{k+1} = C_tilde - z_{k-1} + ((z_k - a_tilde)^{-1} + D_tilde)^2 */
    for (size_t i = 0; i < count; ++i) {
        if (kng_fe_is_zero(&dx_buf[i])) continue;
        kng_fe256_t v, s, tmp, z_nxt;
        kng_fe_add(&v, &inv_buf[i], &stride->D_tilde);
        kng_fe_sqr(&s, &v);
        kng_fe_sub(&tmp, &stride->C_tilde, &z_prev[i]);
        kng_fe_add(&z_nxt, &tmp, &s);
        z_prev[i] = z_cur[i];
        z_cur[i]  = z_nxt;
    }
}

/* ============================================================================
 * Ternary Signed-Digit Twin-Leaf Baby-Step Tree (17/6 M + 1S = 3.6333 M-eq/pt)
 * ============================================================================ */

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
    uint64_t emitted = 0ULL;
    for (size_t i = 0; i < m_roots; ++i) {
        cur_buf[i] = roots[i];
        if (!cur_buf[i].pt.inf) {
            emitted++;
            if (cb && cb(&cur_buf[i].pt.x, cur_buf[i].idx, user)) {
                if (out_points_emitted) *out_points_emitted += emitted;
                return true;
            }
        }
    }

    size_t cur_n = m_roots;
    for (int r = (int)d_tree - 1; r >= 0; --r) {
        const kng_affine_t J = steps_3r[r];
        kng_fe256_t neg_Jy;
        kng_fe_neg(&neg_Jy, &J.y);
        const int64_t step_val = pow3[r];
        const bool is_leaf = (r == 0);

        for (size_t i = 0; i < cur_n; ++i) {
            if (cur_buf[i].pt.inf || J.inf || kng_fe_eq(&cur_buf[i].pt.x, &J.x)) {
                kng_fe_zero(&dx_buf[i]);
            } else {
                kng_fe_sub(&dx_buf[i], &J.x, &cur_buf[i].pt.x);
            }
        }

        bsgs_fe_batch_inv_scratch(inv_buf, dx_buf, pref_buf, cur_n);

        size_t nxt_n = 0u;
        for (size_t i = 0; i < cur_n; ++i) {
            const kng_affine_t P = cur_buf[i].pt;
            const int64_t idx_p = cur_buf[i].idx + step_val;
            const int64_t idx_m = cur_buf[i].idx - step_val;
            kng_affine_t child_p, child_m;

            if (kng_fe_is_zero(&dx_buf[i])) {
                kng_affine_t neg_J = J;
                neg_J.y = neg_Jy;
                kng_affine_add(&child_p, &P, &J);
                kng_affine_add(&child_m, &P, &neg_J);
            } else {
                kng_fe256_t dy_p, lam_p, xp, dy_m, lam_m, xm;
                /* +3^r * G */
                kng_fe_sub(&dy_p, &J.y, &P.y);
                kng_fe_mul(&lam_p, &dy_p, &inv_buf[i]);
                kng_fe_sqr(&xp, &lam_p);
                kng_fe_sub(&xp, &xp, &P.x);
                kng_fe_sub(&xp, &xp, &J.x);
                child_p.x = xp;
                child_p.inf = 0u;

                /* -3^r * G reusing identical denominator inv_buf[i] */
                kng_fe_sub(&dy_m, &neg_Jy, &P.y);
                kng_fe_mul(&lam_m, &dy_m, &inv_buf[i]);
                kng_fe_sqr(&xm, &lam_m);
                kng_fe_sub(&xm, &xm, &P.x);
                kng_fe_sub(&xm, &xm, &J.x);
                child_m.x = xm;
                child_m.inf = 0u;

                if (!is_leaf) {
                    kng_fe256_t t_p, yp, t_m, ym;
                    kng_fe_sub(&t_p, &P.x, &xp);
                    kng_fe_mul(&yp, &lam_p, &t_p);
                    kng_fe_sub(&yp, &yp, &P.y);
                    child_p.y = yp;

                    kng_fe_sub(&t_m, &P.x, &xm);
                    kng_fe_mul(&ym, &lam_m, &t_m);
                    kng_fe_sub(&ym, &ym, &P.y);
                    child_m.y = ym;
                } else {
                    kng_fe_zero(&child_p.y);
                    kng_fe_zero(&child_m.y);
                }
            }

            if (!child_p.inf) {
                emitted++;
                if (cb && cb(&child_p.x, idx_p, user)) {
                    if (out_points_emitted) *out_points_emitted += emitted;
                    return true;
                }
            }
            if (!child_m.inf) {
                emitted++;
                if (cb && cb(&child_m.x, idx_m, user)) {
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
            memcpy(cur_buf, nxt_buf, nxt_n * sizeof(bsgs_tree_node_t));
            cur_n = nxt_n;
        }
    }
    if (out_points_emitted) *out_points_emitted += emitted;
    return false;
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

static inline void filter_hash_z(
    const bsgs_seg_filter_t *f,
    const kng_fe256_t *z,
    size_t *out_slot,
    uint64_t *out_fp
) {
    uint64_t lo = ((uint64_t)z->d[1] << 32) | (uint64_t)z->d[0];
    uint64_t hi = ((uint64_t)z->d[3] << 32) | (uint64_t)z->d[2];
    uint64_t h_slot = bsgs_mix64(lo ^ (hi * 0x9e3779b97f4a7c15ULL));
    uint64_t h_fp   = bsgs_mix64(hi ^ (lo * 0x94d049bb133111ebULL) ^ 0x517cc1b727220a95ULL);
    *out_slot = (size_t)bsgs_mulhi64(h_slot, (uint64_t)f->n_slots);
    uint64_t fp = h_fp & f->fp_mask;
    if (fp == 0ULL) fp = 1ULL; /* 0 is reserved for empty slots */
    *out_fp = fp;
}

static inline uint64_t filter_read_slot(const bsgs_seg_filter_t *f, size_t idx) {
    const uint8_t *p = f->data + idx * (size_t)f->slot_bytes;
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
}

static inline void filter_write_slot(bsgs_seg_filter_t *f, size_t idx, uint64_t val) {
    uint8_t *p = f->data + idx * (size_t)f->slot_bytes;
    p[0] = (uint8_t)(val & 0xFFu);
    p[1] = (uint8_t)((val >> 8) & 0xFFu);
    if (f->slot_bytes >= 3u) p[2] = (uint8_t)((val >> 16) & 0xFFu);
    if (f->slot_bytes >= 4u) p[3] = (uint8_t)((val >> 24) & 0xFFu);
    if (f->slot_bytes >= 5u) p[4] = (uint8_t)((val >> 32) & 0xFFu);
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

    /* 1.25x load factor (80% occupancy): 1 cache-line probe, 2.50-6.25 B/baby */
    uint64_t slots64 = expected_items + (expected_items + 3ULL) / 4ULL + 16ULL;
    if (slots64 < 64ULL) slots64 = 64ULL;
    if (slots64 > (uint64_t)(SIZE_MAX / (size_t)slot_bytes)) return false;

    size_t n_slots = (size_t)slots64;
    size_t total_bytes = n_slots * (size_t)slot_bytes;
    uint8_t *data = (uint8_t *)calloc(total_bytes, 1u);
    if (!data) return false;

    f->data       = data;
    f->n_slots    = n_slots;
    f->slot_bytes = slot_bytes;
    f->fp_bits    = fp_bits;
    f->seg_bits   = seg_bits;
    f->n_segments = n_segments;
    f->fp_mask    = (1ULL << fp_bits) - 1ULL;
    f->seg_mask   = (1ULL << seg_bits) - 1ULL;
    f->inserted   = 0ULL;
    return true;
}

void bsgs_seg_filter_free(bsgs_seg_filter_t *f) {
    if (!f) return;
    free(f->data);
    memset(f, 0, sizeof(*f));
}

static inline void filter_insert_prehashed(bsgs_seg_filter_t *f, size_t slot, uint64_t entry) {
    size_t pos = slot;
    for (size_t steps = 0u; steps < f->n_slots; ++steps) {
        uint64_t cur = filter_read_slot(f, pos);
        if (cur == 0ULL) {
            filter_write_slot(f, pos, entry);
            f->inserted++;
            return;
        }
        if (cur == entry) {
            return;
        }
        pos++;
        if (pos == f->n_slots) pos = 0u;
    }
}

void bsgs_seg_filter_insert(bsgs_seg_filter_t *f, const kng_fe256_t *z, uint32_t seg_id) {
    size_t slot = 0u;
    uint64_t fp = 0ULL;
    filter_hash_z(f, z, &slot, &fp);
    uint64_t entry = (fp << f->seg_bits) | ((uint64_t)seg_id & f->seg_mask);
    filter_insert_prehashed(f, slot, entry);
}

size_t bsgs_seg_filter_query(
    const bsgs_seg_filter_t *f,
    const kng_fe256_t *z,
    uint32_t *out_seg_ids,
    size_t max_out
) {
    size_t slot = 0u;
    uint64_t fp = 0ULL;
    filter_hash_z(f, z, &slot, &fp);

    size_t hits = 0u;
    size_t pos = slot;
    for (size_t steps = 0u; steps < f->n_slots; ++steps) {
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
        if (pos == f->n_slots) pos = 0u;
    }
    return hits;
}

/* ============================================================================
 * Multi-Threaded Production Sub-70-Bit BSGS Solver Context & Workers
 * ============================================================================ */

#define BSGS_MAX_TREE_DEPTH 6u
#define BSGS_BABY_CHUNK     16u
#define BSGS_GIANT_LANES    256u
#define BSGS_FLUSH_CAP      4096u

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
    uint64_t           *seg_blk_start;
    uint64_t           *seg_blk_end;
    kng_affine_t       *seg_roots_zw;   /* Rescaled (z, w) starting root per segment */
    kng_affine_t        steps_zw[BSGS_MAX_TREE_DEPTH];
    kng_affine_t        block_step_zw;  /* phi(W_block * G) */
    kng_affine_t        block_mult_zw[BSGS_BABY_CHUNK]; /* phi((k+1)*W_block*G) */
    bsgs_cubic_stride_t stride;
    bsgs_seg_filter_t   filter;
    uint64_t            n_giant;
    uint32_t            n_threads;

    bsgs_atomic_int_t   found;
    bsgs_atomic_u64_t   total_baby_pts;
    bsgs_atomic_u64_t   total_giant_steps;
    bsgs_atomic_u64_t   total_filter_hits;
    bsgs_atomic_u64_t   total_rescan_pts;

    bool                solved;
    kng_fe256_t         privkey;
#if !defined(_WIN32)
    pthread_mutex_t     filter_mu;
    pthread_mutex_t     result_mu;
#endif
} bsgs_ctx_t;

static inline void rescale_point_to_zw(
    kng_affine_t *out,
    const kng_affine_t *in,
    const bsgs_cubic_stride_t *st
) {
    if (in->inf) {
        *out = *in;
        return;
    }
    kng_fe_mul(&out->x, &in->x, &st->inv_gamma);
    kng_fe_mul(&out->y, &in->y, &st->inv_sigma3);
    out->inf = 0u;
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
 * block_mult_zw[0..cnt-2] in a single Montgomery batch inversion. */
static void bsgs_build_chunk_roots(
    bsgs_tree_node_t *out_roots,
    kng_affine_t *io_cur_pt,
    int64_t *io_cur_idx,
    size_t cnt,
    const bsgs_ctx_t *ctx,
    kng_fe256_t *dx_buf,
    kng_fe256_t *inv_buf,
    kng_fe256_t *pref_buf
) {
    if (cnt == 0u) return;
    const kng_affine_t base_pt = *io_cur_pt;
    const int64_t base_idx = *io_cur_idx;

    out_roots[0].pt  = base_pt;
    out_roots[0].idx = base_idx;

    if (cnt == 1u) {
        kng_affine_t nxt;
        kng_affine_add(&nxt, &base_pt, &ctx->block_step_zw);
        *io_cur_pt = nxt;
        *io_cur_idx = base_idx + ctx->W_block;
        return;
    }

    /* Compute base_pt + block_mult_zw[k] for k = 0 .. cnt-1 (cnt points, last advances io_cur_pt) */
    for (size_t k = 0u; k < cnt; ++k) {
        const kng_affine_t *step = &ctx->block_mult_zw[k];
        if (base_pt.inf || step->inf || kng_fe_eq(&base_pt.x, &step->x)) {
            kng_fe_zero(&dx_buf[k]);
        } else {
            kng_fe_sub(&dx_buf[k], &step->x, &base_pt.x);
        }
    }
    bsgs_fe_batch_inv_scratch(inv_buf, dx_buf, pref_buf, cnt);

    for (size_t k = 0u; k < cnt; ++k) {
        const kng_affine_t *step = &ctx->block_mult_zw[k];
        kng_affine_t sum;
        if (kng_fe_is_zero(&dx_buf[k])) {
            kng_affine_add(&sum, &base_pt, step);
        } else {
            kng_fe256_t dy, lam, x3, t, y3;
            kng_fe_sub(&dy, &step->y, &base_pt.y);
            kng_fe_mul(&lam, &dy, &inv_buf[k]);
            kng_fe_sqr(&x3, &lam);
            kng_fe_sub(&x3, &x3, &base_pt.x);
            kng_fe_sub(&x3, &x3, &step->x);
            kng_fe_sub(&t, &base_pt.x, &x3);
            kng_fe_mul(&y3, &lam, &t);
            kng_fe_sub(&y3, &y3, &base_pt.y);
            sum.x = x3;
            sum.y = y3;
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
    size_t              buf_count;
} baby_cb_state_t;

static void flush_pending_inserts(baby_cb_state_t *st) {
    if (st->buf_count == 0u) return;
    bsgs_ctx_t *ctx = st->ctx;
#if !defined(_WIN32)
    if (ctx->n_threads > 1u) pthread_mutex_lock(&ctx->filter_mu);
#endif
    for (size_t i = 0u; i < st->buf_count; ++i) {
        filter_insert_prehashed(&ctx->filter, st->buf[i].slot, st->buf[i].entry);
    }
#if !defined(_WIN32)
    if (ctx->n_threads > 1u) pthread_mutex_unlock(&ctx->filter_mu);
#endif
    st->buf_count = 0u;
}

static bool on_baby_point(const kng_fe256_t *z, int64_t idx, void *user) {
    (void)idx;
    baby_cb_state_t *st = (baby_cb_state_t *)user;
    bsgs_ctx_t *ctx = st->ctx;
    if (ctx->n_threads == 1u) {
        bsgs_seg_filter_insert(&ctx->filter, z, st->seg_id);
        return false;
    }
    size_t slot = 0u;
    uint64_t fp = 0ULL;
    filter_hash_z(&ctx->filter, z, &slot, &fp);
    st->buf[st->buf_count].slot  = slot;
    st->buf[st->buf_count].entry = (fp << ctx->filter.seg_bits)
                                 | ((uint64_t)st->seg_id & ctx->filter.seg_mask);
    st->buf_count++;
    if (st->buf_count == BSGS_FLUSH_CAP) {
        flush_pending_inserts(st);
    }
    return false;
}

typedef struct {
    bsgs_ctx_t *ctx;
    uint32_t    tid;
} bsgs_worker_arg_t;

static void *baby_worker_fn(void *arg_ptr) {
    bsgs_worker_arg_t *arg = (bsgs_worker_arg_t *)arg_ptr;
    bsgs_ctx_t *ctx = arg->ctx;
    uint32_t tid = arg->tid;

    uint32_t seg_begin = (uint32_t)(((uint64_t)tid * (uint64_t)ctx->n_segments) / (uint64_t)ctx->n_threads);
    uint32_t seg_end   = (uint32_t)(((uint64_t)(tid + 1u) * (uint64_t)ctx->n_segments) / (uint64_t)ctx->n_threads);
    if (seg_begin >= seg_end) return NULL;

    size_t max_nodes = (size_t)BSGS_BABY_CHUNK * (size_t)ctx->W_block;
    bsgs_tree_node_t *cur_buf = (bsgs_tree_node_t *)malloc(max_nodes * sizeof(bsgs_tree_node_t));
    bsgs_tree_node_t *nxt_buf = (bsgs_tree_node_t *)malloc(max_nodes * sizeof(bsgs_tree_node_t));
    bsgs_tree_node_t *roots   = (bsgs_tree_node_t *)malloc(BSGS_BABY_CHUNK * sizeof(bsgs_tree_node_t));
    kng_fe256_t *dx_buf       = (kng_fe256_t *)malloc(max_nodes * sizeof(kng_fe256_t));
    kng_fe256_t *inv_buf      = (kng_fe256_t *)malloc(max_nodes * sizeof(kng_fe256_t));
    kng_fe256_t *pref_buf     = (kng_fe256_t *)malloc(max_nodes * sizeof(kng_fe256_t));
    bsgs_pending_ins_t *pbuf  = (bsgs_pending_ins_t *)malloc(BSGS_FLUSH_CAP * sizeof(bsgs_pending_ins_t));

    if (!cur_buf || !nxt_buf || !roots || !dx_buf || !inv_buf || !pref_buf || !pbuf) {
        free(cur_buf); free(nxt_buf); free(roots);
        free(dx_buf); free(inv_buf); free(pref_buf); free(pbuf);
        return NULL;
    }

    baby_cb_state_t cb_st = { ctx, 0u, pbuf, 0u };
    uint64_t local_pts = 0ULL;

    for (uint32_t s = seg_begin; s < seg_end; ++s) {
        cb_st.seg_id = s;
        uint64_t b_start = ctx->seg_blk_start[s];
        uint64_t b_end   = ctx->seg_blk_end[s];
        kng_affine_t cur_pt = ctx->seg_roots_zw[s];
        int64_t cur_idx = 1LL + ctx->half_blk + (int64_t)b_start * ctx->W_block;

        uint64_t rem = b_end - b_start;
        while (rem > 0ULL) {
            size_t cnt = (rem > (uint64_t)BSGS_BABY_CHUNK) ? (size_t)BSGS_BABY_CHUNK : (size_t)rem;
            bsgs_build_chunk_roots(roots, &cur_pt, &cur_idx, cnt, ctx, dx_buf, inv_buf, pref_buf);
            bsgs_ternary_expand_batch(
                roots, cnt, ctx->d_tree, ctx->steps_zw, ctx->pow3,
                cur_buf, nxt_buf, dx_buf, inv_buf, pref_buf,
                on_baby_point, &cb_st, &local_pts
            );
            rem -= (uint64_t)cnt;
        }
        flush_pending_inserts(&cb_st);
    }

    BSGS_ATOMIC_ADD_U64(&ctx->total_baby_pts, local_pts);

    free(cur_buf); free(nxt_buf); free(roots);
    free(dx_buf); free(inv_buf); free(pref_buf); free(pbuf);
    return NULL;
}

/* -------------------- Pass 3: Exact Segment Rescan on Filter Hit -------------------- */

typedef struct {
    const bsgs_ctx_t *ctx;
    kng_fe256_t       target_z;
    uint64_t          giant_j;
    bool              matched;
    kng_fe256_t       recovered_k;
} rescan_cb_state_t;

static bool on_rescan_point(const kng_fe256_t *z, int64_t idx, void *user) {
    rescan_cb_state_t *st = (rescan_cb_state_t *)user;
    if (!kng_fe_eq(z, &st->target_z)) return false;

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

typedef struct {
    bsgs_tree_node_t *cur_buf;
    bsgs_tree_node_t *nxt_buf;
    bsgs_tree_node_t *roots;
    kng_fe256_t      *dx_buf;
    kng_fe256_t      *inv_buf;
    kng_fe256_t      *pref_buf;
} rescan_scratch_t;

static bool rescan_segment_for_hit(
    bsgs_ctx_t *ctx,
    uint32_t seg_id,
    const kng_fe256_t *target_z,
    uint64_t giant_j,
    rescan_scratch_t *sc,
    uint64_t *io_rescan_pts
) {
    if (seg_id >= ctx->n_segments) return false;
    rescan_cb_state_t cb_st;
    cb_st.ctx      = ctx;
    cb_st.target_z = *target_z;
    cb_st.giant_j  = giant_j;
    cb_st.matched  = false;
    kng_fe_zero(&cb_st.recovered_k);

    uint64_t b_start = ctx->seg_blk_start[seg_id];
    uint64_t b_end   = ctx->seg_blk_end[seg_id];
    kng_affine_t cur_pt = ctx->seg_roots_zw[seg_id];
    int64_t cur_idx = 1LL + ctx->half_blk + (int64_t)b_start * ctx->W_block;

    uint64_t rem = b_end - b_start;
    while (rem > 0ULL) {
        if (BSGS_ATOMIC_LOAD(&ctx->found)) return false;
        size_t cnt = (rem > (uint64_t)BSGS_BABY_CHUNK) ? (size_t)BSGS_BABY_CHUNK : (size_t)rem;
        bsgs_build_chunk_roots(sc->roots, &cur_pt, &cur_idx, cnt, ctx, sc->dx_buf, sc->inv_buf, sc->pref_buf);
        if (bsgs_ternary_expand_batch(
                sc->roots, cnt, ctx->d_tree, ctx->steps_zw, ctx->pow3,
                sc->cur_buf, sc->nxt_buf, sc->dx_buf, sc->inv_buf, sc->pref_buf,
                on_rescan_point, &cb_st, io_rescan_pts)) {
            if (cb_st.matched) {
                bsgs_record_solution(ctx, &cb_st.recovered_k);
                return true;
            }
        }
        rem -= (uint64_t)cnt;
    }
    return false;
}

static bool probe_giant_z(
    bsgs_ctx_t *ctx,
    const kng_fe256_t *z,
    uint64_t giant_j,
    rescan_scratch_t *sc,
    uint64_t *io_hits,
    uint64_t *io_rescan_pts
) {
    uint32_t seg_ids[64];
    size_t n_hits = bsgs_seg_filter_query(&ctx->filter, z, seg_ids, 64u);
    if (n_hits == 0u) return false;
    *io_hits += (uint64_t)n_hits;
    for (size_t h = 0u; h < n_hits; ++h) {
        if (rescan_segment_for_hit(ctx, seg_ids[h], z, giant_j, sc, io_rescan_pts)) {
            return true;
        }
    }
    return false;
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
    sc.cur_buf  = (bsgs_tree_node_t *)malloc(max_nodes * sizeof(bsgs_tree_node_t));
    sc.nxt_buf  = (bsgs_tree_node_t *)malloc(max_nodes * sizeof(bsgs_tree_node_t));
    sc.roots    = (bsgs_tree_node_t *)malloc(BSGS_BABY_CHUNK * sizeof(bsgs_tree_node_t));
    sc.dx_buf   = (kng_fe256_t *)malloc(max_nodes * sizeof(kng_fe256_t));
    sc.inv_buf  = (kng_fe256_t *)malloc(max_nodes * sizeof(kng_fe256_t));
    sc.pref_buf = (kng_fe256_t *)malloc(max_nodes * sizeof(kng_fe256_t));

    uint64_t    *lane_j0     = (uint64_t *)malloc(B * sizeof(uint64_t));
    uint64_t    *lane_len    = (uint64_t *)malloc(B * sizeof(uint64_t));
    uint8_t     *lane_active = (uint8_t *)calloc(B, sizeof(uint8_t));
    kng_fe256_t *z_prev      = (kng_fe256_t *)malloc(B * sizeof(kng_fe256_t));
    kng_fe256_t *z_cur       = (kng_fe256_t *)malloc(B * sizeof(kng_fe256_t));
    kng_fe256_t *g_dx        = (kng_fe256_t *)malloc(B * sizeof(kng_fe256_t));
    kng_fe256_t *g_inv       = (kng_fe256_t *)malloc(B * sizeof(kng_fe256_t));
    kng_fe256_t *g_pref      = (kng_fe256_t *)malloc(B * sizeof(kng_fe256_t));
    size_t      *zero_idx    = (size_t *)malloc(B * sizeof(size_t));
    kng_jac_t   *init_jacs   = (kng_jac_t *)malloc(2u * B * sizeof(kng_jac_t));
    kng_affine_t *init_affs  = (kng_affine_t *)malloc(2u * B * sizeof(kng_affine_t));

    if (!sc.cur_buf || !sc.nxt_buf || !sc.roots || !sc.dx_buf || !sc.inv_buf || !sc.pref_buf ||
        !lane_j0 || !lane_len || !lane_active || !z_prev || !z_cur ||
        !g_dx || !g_inv || !g_pref || !zero_idx || !init_jacs || !init_affs) {
        free(sc.cur_buf); free(sc.nxt_buf); free(sc.roots);
        free(sc.dx_buf); free(sc.inv_buf); free(sc.pref_buf);
        free(lane_j0); free(lane_len); free(lane_active);
        free(z_prev); free(z_cur); free(g_dx); free(g_inv); free(g_pref);
        free(zero_idx); free(init_jacs); free(init_affs);
        return NULL;
    }

    /* Partition [j_begin, j_end) across B parallel lanes */
    uint64_t max_steps = 0ULL;
    for (size_t i = 0u; i < B; ++i) {
        uint64_t a = j_begin + ((uint64_t)i * my_giants) / (uint64_t)B;
        uint64_t b = j_begin + ((uint64_t)(i + 1u) * my_giants) / (uint64_t)B;
        lane_j0[i]  = a;
        lane_len[i] = b - a;
        if (lane_len[i] > max_steps) max_steps = lane_len[i];
    }

    /* Precompute 64 powers of J = S * G for O(log j) lane initialization */
    kng_affine_t j_pow[64];
    {
        kng_jac_t jp[64];
        jp[0].x = ctx->stride.J.x;
        jp[0].y = ctx->stride.J.y;
        kng_fe_one(&jp[0].z);
        jp[0].inf = ctx->stride.J.inf;
        for (uint32_t bit = 1u; bit < 64u; ++bit) {
            kng_jac_double(&jp[bit], &jp[bit - 1u]);
        }
        kng_batch_jac_to_affine(j_pow, jp, 64u);
    }

    /* Compute initial P_{i, 0} = P_base + j0[i]*J and P_{i, 1} = P_{i, 0} + J in 1 batch inv */
    for (size_t i = 0u; i < B; ++i) {
        kng_jac_t acc;
        if (ctx->P_base.inf) {
            kng_fe_zero(&acc.x); kng_fe_zero(&acc.y); kng_fe_one(&acc.z); acc.inf = 1u;
        } else {
            acc.x = ctx->P_base.x; acc.y = ctx->P_base.y; kng_fe_one(&acc.z); acc.inf = 0u;
        }
        uint64_t mult = lane_j0[i];
        for (uint32_t bit = 0u; bit < 64u && mult != 0ULL; ++bit) {
            if (mult & 1ULL) {
                kng_jac_madd(&acc, &acc, &j_pow[bit]);
            }
            mult >>= 1;
        }
        init_jacs[2u * i] = acc;
        kng_jac_madd(&init_jacs[2u * i + 1u], &acc, &ctx->stride.J);
    }
    kng_batch_jac_to_affine(init_affs, init_jacs, 2u * B);

    uint64_t local_steps = 0ULL;
    uint64_t local_hits  = 0ULL;
    uint64_t local_resc  = 0ULL;

    /* Probe initial steps 0 and 1 across all B lanes */
    for (size_t i = 0u; i < B; ++i) {
        if (BSGS_ATOMIC_LOAD(&ctx->found)) break;
        if (lane_len[i] == 0ULL) continue;

        /* Step 0 */
        local_steps++;
        if (init_affs[2u * i].inf) {
            if (check_exact_center_j(ctx, lane_j0[i])) break;
        } else {
            kng_fe_mul(&z_prev[i], &init_affs[2u * i].x, &ctx->stride.inv_gamma);
            if (probe_giant_z(ctx, &z_prev[i], lane_j0[i], &sc, &local_hits, &local_resc)) break;
        }

        if (lane_len[i] == 1ULL) continue;

        /* Step 1 */
        local_steps++;
        if (init_affs[2u * i + 1u].inf) {
            if (check_exact_center_j(ctx, lane_j0[i] + 1ULL)) break;
        } else {
            kng_fe_mul(&z_cur[i], &init_affs[2u * i + 1u].x, &ctx->stride.inv_gamma);
            if (probe_giant_z(ctx, &z_cur[i], lane_j0[i] + 1ULL, &sc, &local_hits, &local_resc)) break;
        }

        if (lane_len[i] > 2ULL && !init_affs[2u * i].inf && !init_affs[2u * i + 1u].inf) {
            lane_active[i] = 1u;
        } else if (lane_len[i] > 2ULL) {
            /* Rare case where P_{i,0} or P_{i,1} was infinity (key outside range): fallback affine */
            kng_affine_t cur_pt = init_affs[2u * i + 1u];
            for (uint64_t st = 2ULL; st < lane_len[i]; ++st) {
                if (BSGS_ATOMIC_LOAD(&ctx->found)) break;
                kng_affine_t nxt;
                kng_affine_add(&nxt, &cur_pt, &ctx->stride.J);
                cur_pt = nxt;
                local_steps++;
                if (cur_pt.inf) {
                    if (check_exact_center_j(ctx, lane_j0[i] + st)) break;
                } else {
                    kng_fe256_t z;
                    kng_fe_mul(&z, &cur_pt.x, &ctx->stride.inv_gamma);
                    if (probe_giant_z(ctx, &z, lane_j0[i] + st, &sc, &local_hits, &local_resc)) break;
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
            bsgs_cubic_xonly_batch_step(
                z_prev, z_cur, B, &ctx->stride,
                g_dx, g_inv, g_pref, zero_idx, &n_zeros
            );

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

            for (size_t i = 0u; i < B; ++i) {
                if (!lane_active[i]) continue;
                local_steps++;
                if (probe_giant_z(ctx, &z_cur[i], lane_j0[i] + step, &sc, &local_hits, &local_resc)) {
                    break;
                }
            }
        } else {
            /* Tail iteration when a subset of lanes remains active */
            size_t act_cnt = 0u;
            for (size_t i = 0u; i < B; ++i) {
                if (lane_active[i] && step < lane_len[i]) {
                    kng_fe_sub(&g_dx[act_cnt], &z_cur[i], &ctx->stride.a_tilde);
                    zero_idx[act_cnt] = i;
                    act_cnt++;
                }
            }
            if (act_cnt == 0u) break;

            bsgs_fe_batch_inv_scratch(g_inv, g_dx, g_pref, act_cnt);
            for (size_t k = 0u; k < act_cnt; ++k) {
                size_t i = zero_idx[k];
                uint64_t j_cur = lane_j0[i] + step;
                if (kng_fe_is_zero(&g_dx[k])) {
                    if (check_exact_center_j(ctx, j_cur) || check_exact_center_j(ctx, j_cur - 2ULL)) {
                        break;
                    }
                    lane_active[i] = 0u;
                    continue;
                }
                kng_fe256_t v, s, tmp, z_nxt;
                kng_fe_add(&v, &g_inv[k], &ctx->stride.D_tilde);
                kng_fe_sqr(&s, &v);
                kng_fe_sub(&tmp, &ctx->stride.C_tilde, &z_prev[i]);
                kng_fe_add(&z_nxt, &tmp, &s);
                z_prev[i] = z_cur[i];
                z_cur[i]  = z_nxt;
                local_steps++;
                if (probe_giant_z(ctx, &z_cur[i], j_cur, &sc, &local_hits, &local_resc)) {
                    break;
                }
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
    free(zero_idx); free(init_jacs); free(init_affs);
    return NULL;
}

/* ============================================================================
 * Public Entrypoint: bsgs_plan & bsgs_solve
 * ============================================================================ */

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
    uint32_t d_tree = (cfg->bits <= 24u) ? 4u : 5u;
    uint64_t W_block = 1ULL;
    for (uint32_t r = 0u; r < d_tree; ++r) W_block *= 3ULL;

    uint32_t slot_bytes = 0u, fp_bits = 0u, seg_bits = 0u;
    choose_filter_geometry(cfg->bits, &slot_bytes, &fp_bits, &seg_bits);

    double c_B = 17.0 / 6.0 + 0.8;
    double c_G = 3.0 + 0.8;
    double sqrt_N = ldexp(1.0, (int)(n_bits / 2u)) * ((n_bits & 1u) ? sqrt(2.0) : 1.0);
    double target_L_d = ceil(sqrt(c_G / (4.0 * c_B)) * sqrt_N);
    uint64_t target_L = (target_L_d < (double)W_block) ? W_block : (uint64_t)target_L_d;

    /* Respect optional --max-ram-mb budget (unbalanced BSGS sizing for 24 GiB VRAM / RAM caps) */
    if (cfg->max_ram_mb > 0ULL) {
        double max_bytes = (double)cfg->max_ram_mb * 1024.0 * 1024.0;
        double est_bpb = 1.25 * (double)slot_bytes;
        uint64_t cap_L = (uint64_t)floor(max_bytes / est_bpb);
        if (cap_L < W_block) cap_L = W_block;
        if (target_L > cap_L) target_L = cap_L;
    }

    uint64_t n_blocks = (target_L + W_block - 1ULL) / W_block;
    if (n_blocks < 1ULL) n_blocks = 1ULL;
    if (cfg->max_ram_mb > 0ULL && n_blocks > 1ULL) {
        double max_bytes = (double)cfg->max_ram_mb * 1024.0 * 1024.0;
        while (n_blocks > 1ULL) {
            uint64_t cand_L = n_blocks * W_block;
            uint64_t slots64 = cand_L + (cand_L + 3ULL) / 4ULL + 16ULL;
            if ((double)slots64 * (double)slot_bytes <= max_bytes) break;
            n_blocks--;
        }
    }
    uint64_t L = n_blocks * W_block;
    uint64_t slots64 = L + (L + 3ULL) / 4ULL + 16ULL;
    if (slots64 < 64ULL) slots64 = 64ULL;
    uint64_t filter_bytes = slots64 * (uint64_t)slot_bytes;

    uint32_t max_segs = 1u << seg_bits;
    uint32_t n_segments = (n_blocks < (uint64_t)max_segs) ? (uint32_t)n_blocks : max_segs;
    if (n_segments < 1u) n_segments = 1u;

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
    double exp_giants = 0.5 * (double)max_giants;

    out->bits                   = cfg->bits;
    out->d_tree                 = d_tree;
    out->slot_bits              = slot_bytes * 8u;
    out->n_segments             = n_segments;
    out->baby_L                 = L;
    out->giant_stride_S         = approx_S;
    out->max_giants             = max_giants;
    out->filter_bytes           = filter_bytes;
    out->bytes_per_baby         = (double)filter_bytes / (double)L;
    out->baby_m_equiv_per_pt    = c_B;
    out->giant_m_equiv_per_step = c_G;
    out->expected_ops           = (double)L + exp_giants;
    out->expected_m_equiv       = (double)L * c_B + exp_giants * c_G;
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

    /* Choose ternary depth d_tree: 4 (W=81) for b <= 24, 5 (W=243) for b >= 25 */
    ctx.d_tree = (cfg->bits <= 24u) ? 4u : 5u;
    ctx.pow3[0] = 1LL;
    for (uint32_t r = 1u; r <= ctx.d_tree; ++r) {
        ctx.pow3[r] = ctx.pow3[r - 1u] * 3LL;
    }
    ctx.W_block  = ctx.pow3[ctx.d_tree];
    ctx.half_blk = (ctx.W_block - 1LL) / 2LL;

    /* Optimal baby count L* = ceil(sqrt((c_G / (4 * c_B)) * N)) = ceil(0.5113 * sqrt(N))
     * where c_B = 17/6 + 0.8 = 3.6333 M-equiv/pt and c_G = 3.8000 M-equiv/step */
    double sqrt_N = ldexp(1.0, (int)n_bits / 2) * ((n_bits & 1u) ? sqrt(2.0) : 1.0);
    double target_L_d = ceil(sqrt(3.80 / (4.0 * (17.0 / 6.0 + 0.8))) * sqrt_N);
    uint64_t target_L = (target_L_d < (double)ctx.W_block) ? (uint64_t)ctx.W_block : (uint64_t)target_L_d;

    /* Determine filter geometry and optional --max-ram-mb unbalanced cap */
    uint32_t slot_bytes = 0u, fp_bits = 0u, seg_bits = 0u;
    choose_filter_geometry(cfg->bits, &slot_bytes, &fp_bits, &seg_bits);
    if (cfg->max_ram_mb > 0ULL) {
        double max_bytes = (double)cfg->max_ram_mb * 1024.0 * 1024.0;
        uint64_t cap_L = (uint64_t)floor(max_bytes / (1.25 * (double)slot_bytes));
        if (cap_L < (uint64_t)ctx.W_block) cap_L = (uint64_t)ctx.W_block;
        if (target_L > cap_L) target_L = cap_L;
    }
    ctx.n_blocks = (target_L + (uint64_t)ctx.W_block - 1ULL) / (uint64_t)ctx.W_block;
    if (ctx.n_blocks < 1ULL) ctx.n_blocks = 1ULL;
    ctx.L = ctx.n_blocks * (uint64_t)ctx.W_block;

    uint32_t max_segs = 1u << seg_bits;
    ctx.n_segments = (ctx.n_blocks < (uint64_t)max_segs) ? (uint32_t)ctx.n_blocks : max_segs;
    if (ctx.n_segments < 1u) ctx.n_segments = 1u;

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

    /* Allocate compact segmented fingerprint filter */
    if (!bsgs_seg_filter_init(&ctx.filter, ctx.L, cfg->bits, ctx.n_segments)) {
        snprintf(out->error_msg, sizeof(out->error_msg),
                 "out of memory allocating %.2f MiB segmented fingerprint filter for L=%llu babies",
                 ((double)ctx.L * 1.25 * (double)slot_bytes) / (1024.0 * 1024.0),
                 (unsigned long long)ctx.L);
        return false;
    }

    /* Precompute rescaled ternary steps phi(3^r * G) and block multiples phi(k * W * G) */
    {
        kng_affine_t step_aff;
        kng_fe256_t sc;
        for (uint32_t r = 0u; r < ctx.d_tree; ++r) {
            u256_set_u64(&sc, (uint64_t)ctx.pow3[r]);
            kng_scalar_mul_u256(&step_aff, &sc, &ctx.G);
            rescale_point_to_zw(&ctx.steps_zw[r], &step_aff, &ctx.stride);
        }
        u256_set_u64(&sc, (uint64_t)ctx.W_block);
        kng_scalar_mul_u256(&step_aff, &sc, &ctx.G);
        rescale_point_to_zw(&ctx.block_step_zw, &step_aff, &ctx.stride);

        kng_jac_t bjac[BSGS_BABY_CHUNK];
        kng_affine_t baff[BSGS_BABY_CHUNK];
        bjac[0].x = ctx.block_step_zw.x;
        bjac[0].y = ctx.block_step_zw.y;
        kng_fe_one(&bjac[0].z);
        bjac[0].inf = ctx.block_step_zw.inf;
        for (uint32_t k = 1u; k < BSGS_BABY_CHUNK; ++k) {
            kng_jac_madd(&bjac[k], &bjac[k - 1u], &ctx.block_step_zw);
        }
        kng_batch_jac_to_affine(baff, bjac, BSGS_BABY_CHUNK);
        for (uint32_t k = 0u; k < BSGS_BABY_CHUNK; ++k) {
            ctx.block_mult_zw[k] = baff[k];
        }
    }

    /* Precompute segment boundaries & starting rescaled root checkpoints */
    ctx.seg_blk_start = (uint64_t *)malloc((size_t)ctx.n_segments * sizeof(uint64_t));
    ctx.seg_blk_end   = (uint64_t *)malloc((size_t)ctx.n_segments * sizeof(uint64_t));
    ctx.seg_roots_zw  = (kng_affine_t *)malloc((size_t)ctx.n_segments * sizeof(kng_affine_t));
    if (!ctx.seg_blk_start || !ctx.seg_blk_end || !ctx.seg_roots_zw) {
        free(ctx.seg_blk_start);
        free(ctx.seg_blk_end);
        free(ctx.seg_roots_zw);
        bsgs_seg_filter_free(&ctx.filter);
        snprintf(out->error_msg, sizeof(out->error_msg), "out of memory allocating segment table");
        return false;
    }

    {
        kng_affine_t g_pow[64];
        kng_jac_t gp[64];
        gp[0].x = ctx.G.x; gp[0].y = ctx.G.y; kng_fe_one(&gp[0].z); gp[0].inf = 0u;
        for (uint32_t bit = 1u; bit < 64u; ++bit) {
            kng_jac_double(&gp[bit], &gp[bit - 1u]);
        }
        kng_batch_jac_to_affine(g_pow, gp, 64u);

        kng_jac_t *sjac = (kng_jac_t *)malloc((size_t)ctx.n_segments * sizeof(kng_jac_t));
        kng_affine_t *saff = (kng_affine_t *)malloc((size_t)ctx.n_segments * sizeof(kng_affine_t));
        if (!sjac || !saff) {
            free(sjac); free(saff);
            free(ctx.seg_blk_start); free(ctx.seg_blk_end); free(ctx.seg_roots_zw);
            bsgs_seg_filter_free(&ctx.filter);
            snprintf(out->error_msg, sizeof(out->error_msg), "out of memory computing segment roots");
            return false;
        }
        for (uint32_t s = 0u; s < ctx.n_segments; ++s) {
            ctx.seg_blk_start[s] = ((uint64_t)s * ctx.n_blocks) / (uint64_t)ctx.n_segments;
            ctx.seg_blk_end[s]   = ((uint64_t)(s + 1u) * ctx.n_blocks) / (uint64_t)ctx.n_segments;
            uint64_t scalar = 1ULL + (uint64_t)ctx.half_blk + ctx.seg_blk_start[s] * (uint64_t)ctx.W_block;
            kng_jac_t acc;
            kng_fe_zero(&acc.x); kng_fe_zero(&acc.y); kng_fe_one(&acc.z); acc.inf = 1u;
            for (uint32_t bit = 0u; bit < 64u && scalar != 0ULL; ++bit) {
                if (scalar & 1ULL) kng_jac_madd(&acc, &acc, &g_pow[bit]);
                scalar >>= 1;
            }
            sjac[s] = acc;
        }
        kng_batch_jac_to_affine(saff, sjac, (size_t)ctx.n_segments);
        for (uint32_t s = 0u; s < ctx.n_segments; ++s) {
            rescale_point_to_zw(&ctx.seg_roots_zw[s], &saff[s], &ctx.stride);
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

#if !defined(_WIN32)
    pthread_mutex_init(&ctx.filter_mu, NULL);
    pthread_mutex_init(&ctx.result_mu, NULL);
#endif

    /* -------------------- Pass 1: Parallel Ternary Twin-Leaf Baby Build -------------------- */
    double t_baby0 = bsgs_now_ms();
    if (n_threads == 1u) {
        bsgs_worker_arg_t arg = { &ctx, 0u };
        baby_worker_fn(&arg);
    } else {
#if !defined(_WIN32)
        pthread_t *ths = (pthread_t *)malloc((size_t)n_threads * sizeof(pthread_t));
        bsgs_worker_arg_t *args = (bsgs_worker_arg_t *)malloc((size_t)n_threads * sizeof(bsgs_worker_arg_t));
        if (ths && args) {
            for (uint32_t t = 0u; t < n_threads; ++t) {
                args[t].ctx = &ctx;
                args[t].tid = t;
                pthread_create(&ths[t], NULL, baby_worker_fn, &args[t]);
            }
            for (uint32_t t = 0u; t < n_threads; ++t) {
                pthread_join(ths[t], NULL);
            }
        } else {
            ctx.n_threads = 1u;
            bsgs_worker_arg_t arg = { &ctx, 0u };
            baby_worker_fn(&arg);
        }
        free(ths);
        free(args);
#endif
    }
    double t_baby1 = bsgs_now_ms();

    /* -------------------- Pass 2: Parallel 3M+1S Cubic-Rescaled Giant Scan -------------------- */
    double t_giant0 = bsgs_now_ms();
    uint32_t g_threads = ctx.n_threads;
    if ((uint64_t)g_threads > ctx.n_giant) g_threads = (uint32_t)ctx.n_giant;
    if (g_threads < 1u) g_threads = 1u;
    ctx.n_threads = g_threads;

    if (g_threads == 1u) {
        bsgs_worker_arg_t arg = { &ctx, 0u };
        giant_worker_fn(&arg);
    } else {
#if !defined(_WIN32)
        pthread_t *ths = (pthread_t *)malloc((size_t)g_threads * sizeof(pthread_t));
        bsgs_worker_arg_t *args = (bsgs_worker_arg_t *)malloc((size_t)g_threads * sizeof(bsgs_worker_arg_t));
        if (ths && args) {
            for (uint32_t t = 0u; t < g_threads; ++t) {
                args[t].ctx = &ctx;
                args[t].tid = t;
                pthread_create(&ths[t], NULL, giant_worker_fn, &args[t]);
            }
            for (uint32_t t = 0u; t < g_threads; ++t) {
                pthread_join(ths[t], NULL);
            }
        } else {
            ctx.n_threads = 1u;
            bsgs_worker_arg_t arg = { &ctx, 0u };
            giant_worker_fn(&arg);
        }
        free(ths);
        free(args);
#endif
    }
    double t_giant1 = bsgs_now_ms();

#if !defined(_WIN32)
    pthread_mutex_destroy(&ctx.filter_mu);
    pthread_mutex_destroy(&ctx.result_mu);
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
    free(ctx.seg_roots_zw);
    bsgs_seg_filter_free(&ctx.filter);

    if (!out->solved) {
        snprintf(out->error_msg, sizeof(out->error_msg),
                 "target key not found in interval (exhausted %llu giant steps x +-L=%llu)",
                 (unsigned long long)out->max_giants, (unsigned long long)out->baby_L);
    }
    return out->solved;
}
