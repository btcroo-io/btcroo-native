#if defined(__APPLE__)
#  ifndef _DARWIN_C_SOURCE
#    define _DARWIN_C_SOURCE
#  endif
#elif !defined(_WIN32)
#  ifndef _POSIX_C_SOURCE
#    define _POSIX_C_SOURCE 200809L
#  endif
#endif

#include "protocol.h"
#include <errno.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
#  define WIN32_LEAN_AND_MEAN
#  include <sys/stat.h>
#  include <sys/types.h>
#  include <windows.h>
#else
#  include <fcntl.h>
#  include <pthread.h>
#  include <sys/stat.h>
#  include <sys/types.h>
#  include <unistd.h>
#endif

/* ============================================================================
 * Bit-Exact Design XIII Jump LUT & K13B Schedule Builder
 * 100% Parity with stack1-poc/src/client/design-xii.ts
 * ============================================================================ */

static inline uint64_t splitmix64_next(uint64_t *state) {
    *state += 0x9e3779b97f4a7c15ULL;
    uint64_t z = *state;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

typedef struct {
    uint64_t lo;
    uint64_t hi;
} u128_pair_t;

static inline u128_pair_t u128p_add(u128_pair_t a, u128_pair_t b) {
    u128_pair_t r;
    r.lo = a.lo + b.lo;
    r.hi = a.hi + b.hi + (r.lo < a.lo ? 1ULL : 0ULL);
    return r;
}

#if !defined(__SIZEOF_INT128__)
static inline int u128p_cmp(u128_pair_t a, u128_pair_t b) {
    if (a.hi != b.hi) return (a.hi < b.hi) ? -1 : 1;
    if (a.lo != b.lo) return (a.lo < b.lo) ? -1 : 1;
    return 0;
}

static inline u128_pair_t u128p_sub(u128_pair_t a, u128_pair_t b) {
    u128_pair_t r;
    r.lo = a.lo - b.lo;
    r.hi = a.hi - b.hi - (a.lo < b.lo ? 1ULL : 0ULL);
    return r;
}
#endif

static inline u128_pair_t u128p_shl1(u128_pair_t a) {
    u128_pair_t r;
    r.hi = (a.hi << 1) | (a.lo >> 63);
    r.lo = a.lo << 1;
    return r;
}

static inline u128_pair_t u128p_mod(u128_pair_t num, u128_pair_t den) {
    if (den.hi == 0 && den.lo == 0) return num;
#if defined(__SIZEOF_INT128__)
    unsigned __int128 a = (((unsigned __int128)num.hi) << 64) | (unsigned __int128)num.lo;
    unsigned __int128 b = (((unsigned __int128)den.hi) << 64) | (unsigned __int128)den.lo;
    unsigned __int128 m = a % b;
    u128_pair_t rem = { (uint64_t)m, (uint64_t)(m >> 64) };
    return rem;
#else
    if (u128p_cmp(num, den) < 0) return num;
    u128_pair_t rem = {0, 0};
    for (int bit = 127; bit >= 0; --bit) {
        rem = u128p_shl1(rem);
        uint64_t b = (bit >= 64) ? ((num.hi >> (bit - 64)) & 1ULL)
                                 : ((num.lo >> bit) & 1ULL);
        rem.lo |= b;
        if (u128p_cmp(rem, den) >= 0) {
            rem = u128p_sub(rem, den);
        }
    }
    return rem;
#endif
}

static inline u128_pair_t u128p_from_splitmix(uint64_t *state) {
    uint64_t s0 = splitmix64_next(state);
    uint64_t s1 = splitmix64_next(state);
    u128_pair_t r = { s1, s0 }; /* (s0 << 64) | s1 */
    return r;
}

static inline void u128p_mul_u32_to_s192(kng_s192_t *out, u128_pair_t a, uint32_t m) {
    uint32_t limbs[4] = {
        (uint32_t)(a.lo & 0xFFFFFFFFULL),
        (uint32_t)(a.lo >> 32),
        (uint32_t)(a.hi & 0xFFFFFFFFULL),
        (uint32_t)(a.hi >> 32)
    };
    kng_s192_zero(out);
    uint64_t carry = 0;
    for (int i = 0; i < 4; ++i) {
        uint64_t p = (uint64_t)limbs[i] * (uint64_t)m + carry;
        out->w[i] = (uint32_t)p;
        carry = p >> 32;
    }
    out->w[4] = (uint32_t)carry;
    out->w[5] = (uint32_t)(carry >> 32);
}

static inline void write_fe256_u32(uint32_t *out, size_t off, const kng_fe256_t *v) {
    for (int i = 0; i < 8; ++i) out[off + (size_t)i] = v->d[i];
}

static inline void write_u128p_u32(uint32_t *out, size_t off, u128_pair_t v) {
    out[off + 0] = (uint32_t)(v.lo & 0xFFFFFFFFULL);
    out[off + 1] = (uint32_t)(v.lo >> 32);
    out[off + 2] = (uint32_t)(v.hi & 0xFFFFFFFFULL);
    out[off + 3] = (uint32_t)(v.hi >> 32);
}

static inline void write_s192_u32(uint32_t *out, size_t off, const kng_s192_t *v) {
    for (int i = 0; i < 6; ++i) out[off + (size_t)i] = v->w[i];
}

static inline uint32_t read_le_u32(const uint8_t *p) {
    return (uint32_t)p[0]
         | ((uint32_t)p[1] << 8)
         | ((uint32_t)p[2] << 16)
         | ((uint32_t)p[3] << 24);
}

static inline int32_t read_le_i32(const uint8_t *p) {
    uint32_t u = read_le_u32(p);
    int32_t s;
    memcpy(&s, &u, sizeof(s));
    return s;
}

static inline uint16_t read_le_u16(const uint8_t *p) {
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}

static inline float read_le_f32(const uint8_t *p) {
    uint32_t u = read_le_u32(p);
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static inline uint32_t f32_to_u32_bits(float v) {
    uint32_t u;
    memcpy(&u, &v, sizeof(u));
    return u;
}

/* ==================== 256-bit Unsigned Helpers for Schedule Header ==================== */

static void u256_set_pow2(kng_fe256_t *out, uint32_t bit) {
    kng_fe_zero(out);
    if (bit < 256u) out->d[bit / 32u] = 1u << (bit % 32u);
}

static void u256_shr(kng_fe256_t *out, const kng_fe256_t *a, uint32_t shift) {
    kng_fe_zero(out);
    uint32_t ws = shift / 32u;
    uint32_t bs = shift % 32u;
    for (uint32_t i = ws; i < 8u; ++i) {
        uint32_t lo = a->d[i] >> bs;
        uint32_t hi = (bs > 0u && i + 1u < 8u) ? (a->d[i + 1u] << (32u - bs)) : 0u;
        out->d[i - ws] = lo | hi;
    }
}

static void u256_mul_u64(kng_fe256_t *out, const kng_fe256_t *a, uint64_t m) {
    uint64_t m_lo = m & 0xFFFFFFFFULL;
    uint64_t m_hi = m >> 32;
    kng_fe256_t res;
    kng_fe_zero(&res);
    uint64_t carry = 0;
    for (int i = 0; i < 8; ++i) {
        uint64_t p = (uint64_t)a->d[i] * m_lo + carry;
        res.d[i] = (uint32_t)p;
        carry = p >> 32;
    }
    if (m_hi != 0) {
        uint64_t c2 = 0;
        for (int i = 0; i < 7; ++i) {
            uint64_t p = (uint64_t)a->d[i] * m_hi + (uint64_t)res.d[i + 1] + c2;
            res.d[i + 1] = (uint32_t)p;
            c2 = p >> 32;
        }
    }
    *out = res;
}

static void u256_div_u64(kng_fe256_t *q_out, const kng_fe256_t *a, uint64_t d) {
    kng_fe_zero(q_out);
    if (d == 0) return;
    uint64_t rem = 0;
    /* Long division bit-by-bit (256 iterations, exact for any 64-bit divisor) */
    for (int bit = 255; bit >= 0; --bit) {
        uint32_t b = (a->d[bit / 32] >> (bit % 32)) & 1u;
        int overflow = (rem >> 63) != 0;
        rem = (rem << 1) | (uint64_t)b;
        if (overflow || rem >= d) {
            rem -= d;
            q_out->d[bit / 32] |= (1u << (bit % 32));
        }
    }
}

static void u256_to_s192(kng_s192_t *out, const kng_fe256_t *a) {
    for (int i = 0; i < 6; ++i) out->w[i] = a->d[i];
}

/* ==================== G-Window (24 * 256) & Jump List ==================== */

static void build_gwin_windows_range(
    kng_affine_t *gwin,
    const kng_affine_t bases[24],
    uint32_t w_begin,
    uint32_t w_end
) {
    kng_jac_t jacs[255];
    kng_affine_t affs[255];
    kng_fe256_t one;
    kng_fe_one(&one);

    for (uint32_t w8 = w_begin; w8 < w_end; ++w8) {
        const kng_affine_t *base = &bases[w8];
        kng_jac_t cur = { base->x, base->y, one, 0u };
        jacs[0] = cur;
        kng_jac_double(&cur, &cur);
        jacs[1] = cur;
        for (uint32_t d = 3u; d <= 255u; ++d) {
            kng_jac_madd(&cur, &cur, base);
            jacs[d - 1u] = cur;
        }
        kng_batch_jac_to_affine(affs, jacs, 255u);
        for (uint32_t d = 1u; d < 256u; ++d) {
            gwin[w8 * 256u + d] = affs[d - 1u];
        }
    }
}

#if !defined(_WIN32)
#define JT_MAX_THREADS 8u

static uint32_t jt_thread_count(uint32_t work_items) {
    long n = sysconf(_SC_NPROCESSORS_ONLN);
    uint32_t nt = (n > 1L) ? (uint32_t)n : 1u;
    if (nt > JT_MAX_THREADS) nt = JT_MAX_THREADS;
    if (nt > work_items) nt = work_items;
    return (nt < 1u) ? 1u : nt;
}

typedef struct {
    kng_affine_t *gwin;
    const kng_affine_t *bases;
    uint32_t tid;
    uint32_t nw;
} gwin_worker_arg_t;

static void *gwin_worker_fn(void *p) {
    const gwin_worker_arg_t *arg = (const gwin_worker_arg_t *)p;
    for (uint32_t w8 = arg->tid; w8 < 24u; w8 += arg->nw) {
        build_gwin_windows_range(arg->gwin, arg->bases, w8, w8 + 1u);
    }
    return NULL;
}
#endif

static kng_affine_t *build_gwin_table(void) {
    kng_affine_t *gwin = (kng_affine_t *)calloc(KNG_GWIN_ENTRIES, sizeof(kng_affine_t));
    if (!gwin) return NULL;
    for (size_t i = 0; i < KNG_GWIN_ENTRIES; ++i) gwin[i].inf = 1u;

    kng_affine_t bases[24];
    kng_jac_t j_bases[24];
    kng_secp_gen_g(&bases[0]);
    j_bases[0].x = bases[0].x;
    j_bases[0].y = bases[0].y;
    kng_fe_one(&j_bases[0].z);
    j_bases[0].inf = 0u;
    for (uint32_t w8 = 1u; w8 < 24u; ++w8) {
        kng_jac_t cur = j_bases[w8 - 1u];
        for (int s = 0; s < 8; ++s) {
            kng_jac_double(&cur, &cur);
        }
        j_bases[w8] = cur;
    }
    kng_batch_jac_to_affine(bases, j_bases, 24u);

#if !defined(_WIN32)
    {
        const uint32_t nw = jt_thread_count(24u);
        if (nw > 1u) {
            pthread_t ths[JT_MAX_THREADS];
            gwin_worker_arg_t args[JT_MAX_THREADS];
            uint32_t created = 0u;
            for (uint32_t t = 0u; t < nw; ++t) {
                args[t].gwin  = gwin;
                args[t].bases = bases;
                args[t].tid   = t;
                args[t].nw    = nw;
                if (pthread_create(&ths[t], NULL, gwin_worker_fn, &args[t]) != 0) {
                    break;
                }
                created++;
            }
            if (created == nw) {
                for (uint32_t t = 0u; t < nw; ++t) pthread_join(ths[t], NULL);
                return gwin;
            }
            for (uint32_t t = 0u; t < created; ++t) pthread_join(ths[t], NULL);
            if (created > 0u) {
                for (uint32_t t = created; t < nw; ++t) {
                    for (uint32_t w8 = t; w8 < 24u; w8 += nw) {
                        build_gwin_windows_range(gwin, bases, w8, w8 + 1u);
                    }
                }
                return gwin;
            }
        }
    }
#endif
    build_gwin_windows_range(gwin, bases, 0u, 24u);
    return gwin;
}

static void scalar_mul_gwin_jac(kng_jac_t *out, const kng_s192_t *scalar, const kng_affine_t *gwin) {
    bool neg = kng_s192_is_neg(scalar);
    kng_s192_t mag = *scalar;
    if (neg) kng_s192_neg(&mag, scalar);

    kng_jac_t acc;
    kng_fe_zero(&acc.x); kng_fe_zero(&acc.y); kng_fe_one(&acc.z); acc.inf = 1u;
    for (uint32_t w8 = 0; w8 < 24u; ++w8) {
        uint32_t nib = (mag.w[w8 / 4u] >> ((w8 % 4u) * 8u)) & 0xFFu;
        if (nib != 0u) {
            kng_affine_t pt = gwin[w8 * 256u + nib];
            if (!pt.inf) {
                if (neg) kng_fe_neg(&pt.y, &pt.y);
                kng_jac_madd(&acc, &acc, &pt);
            }
        }
    }
    *out = acc;
}

typedef struct {
    uint32_t    count;
    uint64_t    seed_init;
    u128_pair_t min_mult;
    u128_pair_t span_mult;
    size_t      x_off;
    size_t      y_off;
    size_t      m_off;
} jt_tier_spec_t;

#if !defined(_WIN32)
typedef struct {
    kng_jac_t          *jacs;
    kng_affine_t       *affs;
    const kng_s192_t   *scalars;
    const kng_affine_t *gwin;
    uint32_t            begin;
    uint32_t            end;
} jump_tier_worker_arg_t;

static void *jump_tier_worker_fn(void *p) {
    const jump_tier_worker_arg_t *arg = (const jump_tier_worker_arg_t *)p;
    for (uint32_t i = arg->begin; i < arg->end; ++i) {
        scalar_mul_gwin_jac(&arg->jacs[i], &arg->scalars[i], arg->gwin);
    }
    if (arg->end > arg->begin) {
        kng_batch_jac_to_affine(&arg->affs[arg->begin], &arg->jacs[arg->begin], arg->end - arg->begin);
    }
    return NULL;
}
#endif

static bool build_and_pack_jump_tiers(
    uint32_t *lut,
    const jt_tier_spec_t *tiers,
    size_t n_tiers,
    uint32_t modulus_L,
    const kng_affine_t *gwin
) {
    uint32_t total_cnt = 0u;
    for (size_t t = 0; t < n_tiers; ++t) total_cnt += tiers[t].count;
    if (total_cnt == 0u) return true;

    u128_pair_t  *mults   = (u128_pair_t *)calloc(total_cnt, sizeof(u128_pair_t));
    kng_s192_t   *scalars = (kng_s192_t *)calloc(total_cnt, sizeof(kng_s192_t));
    kng_jac_t    *jacs    = (kng_jac_t *)calloc(total_cnt, sizeof(kng_jac_t));
    kng_affine_t *affs    = (kng_affine_t *)calloc(total_cnt, sizeof(kng_affine_t));
    if (!mults || !scalars || !jacs || !affs) {
        free(mults); free(scalars); free(jacs); free(affs);
        return false;
    }

    uint32_t off = 0u;
    for (size_t t = 0; t < n_tiers; ++t) {
        uint64_t state = tiers[t].seed_init;
        for (uint32_t i = 0; i < tiers[t].count; ++i) {
            u128_pair_t draw = u128p_from_splitmix(&state);
            u128_pair_t rem  = u128p_mod(draw, tiers[t].span_mult);
            u128_pair_t mult = u128p_add(tiers[t].min_mult, rem);
            mults[off + i] = mult;
            u128p_mul_u32_to_s192(&scalars[off + i], mult, modulus_L);
        }
        off += tiers[t].count;
    }

    bool done_parallel = false;
#if !defined(_WIN32)
    if (total_cnt >= 64u) {
        const uint32_t nw = jt_thread_count(total_cnt / 16u);
        if (nw > 1u) {
            pthread_t ths[JT_MAX_THREADS];
            jump_tier_worker_arg_t args[JT_MAX_THREADS];
            uint32_t created = 0u;
            uint32_t chunk = (total_cnt + nw - 1u) / nw;
            for (uint32_t t = 0u; t < nw; ++t) {
                uint32_t b = t * chunk;
                if (b > total_cnt) b = total_cnt;
                uint32_t e = (b + chunk < total_cnt) ? (b + chunk) : total_cnt;
                args[t].jacs    = jacs;
                args[t].affs    = affs;
                args[t].scalars = scalars;
                args[t].gwin    = gwin;
                args[t].begin   = b;
                args[t].end     = e;
                if (pthread_create(&ths[t], NULL, jump_tier_worker_fn, &args[t]) != 0) {
                    break;
                }
                created++;
            }
            if (created == nw) {
                for (uint32_t t = 0u; t < nw; ++t) pthread_join(ths[t], NULL);
                done_parallel = true;
            } else {
                for (uint32_t t = 0u; t < created; ++t) pthread_join(ths[t], NULL);
                uint32_t done_end = created * chunk;
                if (done_end < total_cnt) {
                    for (uint32_t i = done_end; i < total_cnt; ++i) {
                        scalar_mul_gwin_jac(&jacs[i], &scalars[i], gwin);
                    }
                    kng_batch_jac_to_affine(&affs[done_end], &jacs[done_end], total_cnt - done_end);
                }
                done_parallel = (created > 0u);
            }
        }
    }
#endif
    if (!done_parallel) {
        for (uint32_t i = 0; i < total_cnt; ++i) {
            scalar_mul_gwin_jac(&jacs[i], &scalars[i], gwin);
        }
        kng_batch_jac_to_affine(affs, jacs, total_cnt);
    }

    off = 0u;
    for (size_t t = 0; t < n_tiers; ++t) {
        const jt_tier_spec_t *sp = &tiers[t];
        for (uint32_t i = 0; i < sp->count; ++i) {
            write_fe256_u32(lut, sp->x_off + (size_t)i * 8u, &affs[off + i].x);
            write_fe256_u32(lut, sp->y_off + (size_t)i * 8u, &affs[off + i].y);
            write_u128p_u32(lut, sp->m_off + (size_t)i * 4u, mults[off + i]);
        }
        off += sp->count;
    }

    free(mults);
    free(scalars);
    free(jacs);
    free(affs);
    return true;
}

/* ==================== Schedule / Vose Alias / Residue Table ==================== */

static int gcd_int(int a, int b) {
    uint64_t x = (a < 0) ? (uint64_t)(-(int64_t)a) : (uint64_t)a;
    uint64_t y = (b < 0) ? (uint64_t)(-(int64_t)b) : (uint64_t)b;
    while (y != 0ULL) {
        uint64_t t = x % y;
        x = y;
        y = t;
    }
    return (int)x;
}

static int vp_int(int n, int p, int cap) {
    if (n == 0 || p <= 1) return cap;
    int v = 0;
    uint64_t cur = (n < 0) ? (uint64_t)(-(int64_t)n) : (uint64_t)n;
    uint64_t pu  = (uint64_t)p;
    while (cur % pu == 0ULL && v < cap) {
        cur /= pu;
        v++;
    }
    return v;
}

static bool build_vose_alias(
    const double *weights,
    uint32_t nv,
    uint32_t *out,
    size_t prob_off,
    size_t idx_off
) {
    double *scaled = (double *)malloc(nv * sizeof(double));
    uint32_t *small = (uint32_t *)malloc(nv * sizeof(uint32_t));
    uint32_t *large = (uint32_t *)malloc(nv * sizeof(uint32_t));
    if (!scaled || !small || !large) {
        free(scaled); free(small); free(large);
        return false;
    }

    double sum = 0.0;
    for (uint32_t i = 0; i < nv; ++i) sum += weights[i];
    double norm = (sum > 0.0) ? ((double)nv / sum) : 0.0;

    uint32_t n_small = 0, n_large = 0;
    for (uint32_t i = 0; i < nv; ++i) {
        scaled[i] = weights[i] * norm;
        if (scaled[i] < 1.0) small[n_small++] = i;
        else large[n_large++] = i;
    }

    while (n_small > 0 && n_large > 0) {
        uint32_t lo = small[--n_small];
        uint32_t hi = large[--n_large];
        double p_lo = scaled[lo];
        out[prob_off + lo] = f32_to_u32_bits((float)p_lo);
        out[idx_off + lo]  = hi;
        double next_hi = scaled[hi] + p_lo - 1.0;
        scaled[hi] = next_hi;
        if (next_hi < 1.0) small[n_small++] = hi;
        else large[n_large++] = hi;
    }

    uint32_t one_bits = f32_to_u32_bits(1.0f);
    for (uint32_t i = 0; i < n_large; ++i) {
        uint32_t idx = large[i];
        out[prob_off + idx] = one_bits;
        out[idx_off + idx]  = idx;
    }
    for (uint32_t i = 0; i < n_small; ++i) {
        uint32_t idx = small[i];
        out[prob_off + idx] = one_bits;
        out[idx_off + idx]  = idx;
    }

    free(scaled);
    free(small);
    free(large);
    return true;
}

typedef struct {
    int      e2;
    int      e3;
    int      e5;
    int      L3;
    int      R2;
    int      R3;
    int      R5;
    uint32_t R_g3; /* Mode 1: (e2 + 1) * (e5 + 1) */
    uint32_t R_3p; /* Mode 2: (e2 + 1) * (e3 + 1) * (e5 + 1) */
} k13_mod_factors_t;

static bool factor_modulus_235(uint32_t L, k13_mod_factors_t *out) {
    if (L == 0u || !out) return false;
    uint32_t rem = L;
    int e2 = 0, e3 = 0, e5 = 0;
    int L3 = 1;
    while ((rem % 2u) == 0u) { rem /= 2u; e2++; }
    while ((rem % 3u) == 0u) { rem /= 3u; e3++; L3 *= 3; }
    while ((rem % 5u) == 0u) { rem /= 5u; e5++; }
    if (rem != 1u) return false;
    out->e2   = e2;
    out->e3   = e3;
    out->e5   = e5;
    out->L3   = L3;
    out->R2   = e2 + 1;
    out->R3   = e3 + 1;
    out->R5   = e5 + 1;
    out->R_g3 = (uint32_t)(out->R2 * out->R5);
    out->R_3p = (uint32_t)(out->R2 * out->R3 * out->R5);
    return true;
}

static void build_residue_offsets(
    int32_t roffs[1024],
    const int32_t *a_arr,
    uint32_t K,
    uint32_t L,
    const k13_mod_factors_t *mf,
    bool full_3prime,
    uint32_t R
) {
    memset(roffs, 0, 1024 * sizeof(int32_t));
    for (uint32_t ia = 0; ia < K; ++ia) {
        int g3 = (ia == 0u) ? mf->L3 : gcd_int(a_arr[ia], mf->L3);
        for (uint32_t r = 0; r < L; ++r) {
            if (!full_3prime && ((int)r % g3 != 0)) continue;
            uint32_t v2 = (uint32_t)vp_int((int)r, 2, mf->e2);
            uint32_t v5 = (uint32_t)vp_int((int)r, 5, mf->e5);
            uint32_t d;
            if (full_3prime) {
                uint32_t v3 = (uint32_t)vp_int((int)r, 3, mf->e3);
                d = v2 + (uint32_t)mf->R2 * (v3 + (uint32_t)mf->R3 * v5);
            } else {
                d = v2 + (uint32_t)mf->R2 * v5;
            }
            uint32_t slot = ia * R + d + 1u;
            if (slot < 1024u) roffs[slot] += 1;
        }
    }
    for (uint32_t i = 1; i <= K * R && i < 1024u; ++i) {
        roffs[i] += roffs[i - 1];
    }
}

static void fill_residue_table(
    uint32_t *buf,
    size_t rflat_off,
    const int32_t roffs[1024],
    const int32_t *a_arr,
    uint32_t K,
    uint32_t L,
    const k13_mod_factors_t *mf,
    bool full_3prime,
    uint32_t R
) {
    int32_t cur[1024];
    memset(cur, 0, sizeof(cur));
    for (uint32_t ia = 0; ia < K; ++ia) {
        int g3 = (ia == 0u) ? mf->L3 : gcd_int(a_arr[ia], mf->L3);
        for (uint32_t r = 0; r < L; ++r) {
            if (!full_3prime && ((int)r % g3 != 0)) continue;
            uint32_t v2 = (uint32_t)vp_int((int)r, 2, mf->e2);
            uint32_t v5 = (uint32_t)vp_int((int)r, 5, mf->e5);
            uint32_t d;
            if (full_3prime) {
                uint32_t v3 = (uint32_t)vp_int((int)r, 3, mf->e3);
                d = v2 + (uint32_t)mf->R2 * (v3 + (uint32_t)mf->R3 * v5);
            } else {
                d = v2 + (uint32_t)mf->R2 * v5;
            }
            uint32_t slot = ia * R + d;
            int32_t pos = roffs[slot] + cur[slot];
            cur[slot]++;
            buf[rflat_off + (size_t)pos] = r;
        }
    }
}

void kng_calibrated_tame_hub_halfwidth(
    kng_fe256_t *out,
    uint32_t n_bits,
    uint32_t dp_shift_x2,
    uint32_t L
) {
    uint64_t min_ht64 = (uint64_t)L * 64ULL;
    if (n_bits < 55u) {
        double dp_shift = (double)dp_shift_x2 * 0.5;
        double exp_trails = 0.5 * (double)n_bits - dp_shift;
        double frac = 0.45;
        if (exp_trails > 0.0) {
            double k_trails = pow(2.0, exp_trails);
            if (k_trails > 0.0) {
                frac = 160.0 / k_trails;
            }
        }
        if (frac > 0.45) frac = 0.45;
        if (frac < (1.0 / 256.0)) frac = 1.0 / 256.0;
        uint64_t half_n64 = (n_bits > 0u) ? (1ULL << (n_bits - 1u)) : 0ULL;
        uint64_t ht64 = (uint64_t)llround((double)half_n64 * frac);
        if (ht64 < min_ht64) ht64 = min_ht64;
        kng_fe_zero(out);
        out->d[0] = (uint32_t)(ht64 & 0xFFFFFFFFULL);
        out->d[1] = (uint32_t)(ht64 >> 32);
        return;
    }

    kng_fe256_t N_u256, ht_u256, min_ht;
    u256_set_pow2(&N_u256, n_bits);
    u256_shr(&ht_u256, &N_u256, 9u); /* H_T = N / 512 (exact for n_bits >= 55) */
    kng_fe_zero(&min_ht);
    min_ht.d[0] = (uint32_t)(min_ht64 & 0xFFFFFFFFULL);
    min_ht.d[1] = (uint32_t)(min_ht64 >> 32);
    if (kng_fe_cmp(&ht_u256, &min_ht) <= 0) ht_u256 = min_ht;
    *out = ht_u256;
}

static void write_sched_header(
    uint32_t *buf,
    const int32_t *a_arr,
    uint32_t K,
    const int32_t roffs[1024],
    uint32_t n_bits,
    uint32_t dp_shift_x2,
    uint32_t L,
    uint32_t NbT,
    uint32_t NbW,
    double wild_half_span
) {
    kng_fe256_t N_u256, ht_u256, half_N, L_u256;
    u256_set_pow2(&N_u256, n_bits);
    kng_calibrated_tame_hub_halfwidth(&ht_u256, n_bits, dp_shift_x2, L);

    u256_shr(&half_N, &N_u256, 1u);
    kng_fe_zero(&L_u256);
    L_u256.d[0] = L;

    uint64_t span_scaled = (uint64_t)llround(wild_half_span * 1000000.0);

    for (uint32_t i = 0; i < K; ++i) {
        int32_t a_val = a_arr[i];
        uint32_t a_bits;
        memcpy(&a_bits, &a_val, sizeof(a_bits));
        buf[i] = a_bits;

        uint64_t ma = (i == 0u) ? 1ULL : ((a_val < 0) ? (uint64_t)(-(int64_t)a_val) : (uint64_t)a_val);
        uint64_t nb = (i == 0u) ? (uint64_t)NbT : (uint64_t)NbW;
        kng_fe256_t num, raw_B;
        if (i == 0u) {
            u256_mul_u64(&num, &half_N, ma);
            u256_div_u64(&raw_B, &num, nb);
        } else {
            u256_mul_u64(&num, &N_u256, span_scaled * ma);
            u256_div_u64(&raw_B, &num, 1000000ULL * nb);
        }
        if (kng_fe_cmp(&raw_B, &L_u256) <= 0) raw_B = L_u256;
        kng_s192_t b192;
        u256_to_s192(&b192, &raw_B);
        write_s192_u32(buf, 16u + (size_t)i * 6u, &b192);
    }

    kng_s192_t n192, ht192;
    u256_to_s192(&n192, &N_u256);
    u256_to_s192(&ht192, &ht_u256);
    write_s192_u32(buf, 112u, &n192);
    write_s192_u32(buf, 118u, &ht192);

    for (uint32_t i = 0; i < 1024u; ++i) {
        uint32_t u;
        memcpy(&u, &roffs[i], sizeof(u));
        buf[124u + i] = u;
    }
}

static void apply_species_policy_weights(
    double *weights,
    uint32_t tame_slots,
    uint32_t nv,
    const char *species_policy
) {
    if (!species_policy || !species_policy[0]) return;
    if (strcmp(species_policy, "tame-only") == 0) {
        for (uint32_t i = tame_slots; i < nv; ++i) weights[i] = 0.0;
        return;
    }
    if (strcmp(species_policy, "tame-heavy") != 0) {
        return;
    }
    double tame_sum = 0.0, wild_sum = 0.0;
    for (uint32_t i = 0; i < tame_slots && i < nv; ++i) tame_sum += weights[i];
    for (uint32_t i = tame_slots; i < nv; ++i) wild_sum += weights[i];
    if (tame_sum > 0.0 && wild_sum > 0.0) {
        double ts = 0.7 / tame_sum;
        double ws = 0.3 / wild_sum;
        for (uint32_t i = 0; i < tame_slots && i < nv; ++i) weights[i] *= ts;
        for (uint32_t i = tame_slots; i < nv; ++i) weights[i] *= ws;
    }
}

static bool build_sched_from_k13(
    kng_tables_t *out,
    const kng_puzzle_config_t *puzzle,
    const uint8_t *bytes,
    size_t len,
    double bar_div,
    double wild_half_span,
    const char *species_policy
) {
    if (!bytes || len < 68u) return false;
    uint32_t magic   = read_le_u32(bytes + 0);
    uint32_t version = read_le_u32(bytes + 4);
    if (magic != KNG_K13B_MAGIC || version != 1u) return false;

    uint32_t L         = read_le_u32(bytes + 8);
    uint32_t R         = read_le_u32(bytes + 12);
    uint32_t K         = read_le_u32(bytes + 16);
    uint32_t NbT       = read_le_u32(bytes + 20);
    uint32_t NbW       = read_le_u32(bytes + 24);
    uint32_t S         = read_le_u32(bytes + 28);
    uint32_t NV        = read_le_u32(bytes + 32);
    uint32_t tame_mode = read_le_u32(bytes + 36);

    if (L != puzzle->modulus_L || K != 4u) return false;
    k13_mod_factors_t mf;
    if (!factor_modulus_235(L, &mf)) return false;
    bool full_3prime = false;
    if (R == mf.R_g3) {
        full_3prime = false;
    } else if (mf.e3 > 0 && R == mf.R_3p) {
        full_3prime = true;
    } else {
        return false;
    }
    if ((uint64_t)K * (uint64_t)R >= 1024ULL) return false;
    if (NbT == 0u || NbT > 65536u || NbW == 0u || NbW > 65536u) return false;
    if (S == 0u || S > 1024u || NV == 0u) return false;

    uint64_t expected_nv = (uint64_t)NbT * (uint64_t)R
                         + (uint64_t)(K - 1u) * (uint64_t)NbW * (uint64_t)R;
    if ((uint64_t)NV != expected_nv) return false;

    size_t n_edges     = (size_t)S + 1u;
    size_t body_off    = 64u + n_edges * 4u;
    size_t stage_bytes = (size_t)K * 4u + (size_t)NV * 2u;
    if ((size_t)S > (SIZE_MAX - body_off) / stage_bytes) return false;
    size_t expected = body_off + (size_t)S * stage_bytes;
    if (len < expected) return false;

    int32_t a_arr[4];
    for (uint32_t i = 0; i < 4u; ++i) {
        a_arr[i] = read_le_i32(bytes + 48u + (size_t)i * 4u);
    }
    if (a_arr[0] != 0 || a_arr[1] != 1 || a_arr[2] != 3 || a_arr[3] != 9) {
        return false;
    }

    float *tau_edges = (float *)malloc(n_edges * sizeof(float));
    if (!tau_edges) return false;
    for (size_t i = 0; i < n_edges; ++i) {
        tau_edges[i] = read_le_f32(bytes + 64u + i * 4u);
        if (!isfinite(tau_edges[i])) {
            free(tau_edges);
            return false;
        }
    }

    int32_t roffs[1024];
    build_residue_offsets(roffs, a_arr, K, L, &mf, full_3prime, R);
    if (roffs[K * R] < 0) {
        free(tau_edges);
        return false;
    }
    uint32_t tot_rflat = (uint32_t)roffs[K * R];
    if ((size_t)S > SIZE_MAX / (size_t)NV) {
        free(tau_edges);
        return false;
    }
    size_t snv = (size_t)S * (size_t)NV;
    if (snv > (SIZE_MAX - (size_t)KNG_SCHED_HEADER_WORDS - (size_t)tot_rflat) / 2u) {
        free(tau_edges);
        return false;
    }
    size_t total_words = (size_t)KNG_SCHED_HEADER_WORDS + 2u * snv + (size_t)tot_rflat;
    if (total_words > SIZE_MAX / sizeof(uint32_t)) {
        free(tau_edges);
        return false;
    }
    uint32_t *buf = (uint32_t *)calloc(total_words, sizeof(uint32_t));
    double *weights = (double *)calloc((size_t)NV, sizeof(double));
    if (!buf || !weights) {
        free(tau_edges); free(buf); free(weights);
        return false;
    }

    uint32_t dp_shift_x2 = (puzzle->dp_shift > 0.0) ? (uint32_t)llround(puzzle->dp_shift * 2.0) : 0u;
    write_sched_header(buf, a_arr, K, roffs, puzzle->bit_width - 1u, dp_shift_x2, L, NbT, NbW, wild_half_span);

    size_t cursor = body_off;
    uint32_t tame_slots = NbT * R;
    uint32_t wild_stride = NbW * R;
    for (uint32_t s = 0; s < S; ++s) {
        double scales[4];
        for (uint32_t ia = 0; ia < K; ++ia) {
            scales[ia] = (double)read_le_f32(bytes + cursor + (size_t)ia * 4u);
            if (!isfinite(scales[ia]) || scales[ia] < 0.0) {
                free(tau_edges); free(buf); free(weights);
                return false;
            }
        }
        size_t q_off = cursor + (size_t)K * 4u;
        for (uint32_t i = 0; i < NV; ++i) {
            uint16_t q = read_le_u16(bytes + q_off + (size_t)i * 2u);
            uint32_t ia = (i < tame_slots) ? 0u : (1u + (i - tame_slots) / wild_stride);
            if (ia >= K) {
                free(tau_edges); free(buf); free(weights);
                return false;
            }
            weights[i] = ((double)q / 65535.0) * scales[ia];
        }
        cursor = q_off + (size_t)NV * 2u;
        apply_species_policy_weights(weights, tame_slots, NV, species_policy);
        if (!build_vose_alias(
                weights, NV, buf,
                (size_t)KNG_SCHED_HEADER_WORDS + (size_t)s * (size_t)NV,
                (size_t)KNG_SCHED_HEADER_WORDS + snv + (size_t)s * (size_t)NV)) {
            free(tau_edges); free(buf); free(weights);
            return false;
        }
    }

    fill_residue_table(buf, (size_t)KNG_SCHED_HEADER_WORDS + 2u * snv,
                       roffs, a_arr, K, L, &mf, full_3prime, R);

    free(weights);
    out->sched_words      = buf;
    out->sched_word_count = total_words;
    out->tau_edges        = tau_edges;
    out->tau_edge_count   = n_edges;
    out->meta.L           = L;
    out->meta.R           = R;
    out->meta.K           = K;
    out->meta.NbT         = NbT;
    out->meta.NbW         = NbW;
    out->meta.S           = S;
    out->meta.NV          = NV;
    out->meta.tame_mode   = tame_mode;
    out->meta.bar_div     = bar_div;
    out->meta.wild_half_span = wild_half_span;
    out->meta.from_k13b   = true;
    return true;
}

static bool build_fallback_sched(
    kng_tables_t *out,
    const kng_puzzle_config_t *puzzle,
    double bar_div,
    double wild_half_span,
    const char *species_policy
) {
    uint32_t L = puzzle->modulus_L;
    k13_mod_factors_t mf;
    if (!factor_modulus_235(L, &mf)) return false;
    uint32_t R = mf.R_g3, K = 4u, NbT = 1u, NbW = 64u, S = 1u;
    if ((uint64_t)K * (uint64_t)R >= 1024ULL) return false;
    uint32_t NV = NbT * R + (K - 1u) * NbW * R;
    int32_t a_arr[4] = { 0, 1, 3, 9 };

    int32_t roffs[1024];
    build_residue_offsets(roffs, a_arr, K, L, &mf, false, R);
    uint32_t tot_rflat = (uint32_t)roffs[K * R];
    size_t total_words = (size_t)KNG_SCHED_HEADER_WORDS + 2u * (size_t)NV + (size_t)tot_rflat;

    uint32_t *buf = (uint32_t *)calloc(total_words, sizeof(uint32_t));
    float *tau_edges = (float *)malloc(2u * sizeof(float));
    double *weights = (double *)malloc((size_t)NV * sizeof(double));
    if (!buf || !tau_edges || !weights) {
        free(buf); free(tau_edges); free(weights);
        return false;
    }

    tau_edges[0] = 0.0f;
    tau_edges[1] = 5.0f;
    uint32_t dp_shift_x2 = (puzzle->dp_shift > 0.0) ? (uint32_t)llround(puzzle->dp_shift * 2.0) : 0u;
    write_sched_header(buf, a_arr, K, roffs, puzzle->bit_width - 1u, dp_shift_x2, L, NbT, NbW, wild_half_span);

    static const double WILD_W[4] = { 0.0, 0.25, 0.30, 0.19 };
    for (uint32_t lo = 0; lo < NV; ++lo) {
        if (lo < NbT * R) {
            uint32_t d = lo % R;
            int32_t cnt = roffs[d + 1u] - roffs[d];
            weights[lo] = (cnt > 0) ? (0.26 * ((double)cnt / ((double)L / (double)mf.L3))) : 0.0;
        } else {
            uint32_t t = lo - NbT * R;
            uint32_t ia = 1u + t / (NbW * R);
            uint32_t d = (t % (NbW * R)) % R;
            int32_t cnt = roffs[ia * R + d + 1u] - roffs[ia * R + d];
            double g3_d = (double)gcd_int(a_arr[ia], mf.L3);
            weights[lo] = (cnt > 0)
                ? ((WILD_W[ia] / (double)NbW) * ((double)cnt / ((double)L / g3_d)))
                : 0.0;
        }
    }

    apply_species_policy_weights(weights, NbT * R, NV, species_policy);
    if (!build_vose_alias(weights, NV, buf,
                          (size_t)KNG_SCHED_HEADER_WORDS,
                          (size_t)KNG_SCHED_HEADER_WORDS + (size_t)NV)) {
        free(buf); free(tau_edges); free(weights);
        return false;
    }
    fill_residue_table(buf, (size_t)KNG_SCHED_HEADER_WORDS + 2u * (size_t)NV,
                       roffs, a_arr, K, L, &mf, false, R);

    free(weights);
    out->sched_words         = buf;
    out->sched_word_count    = total_words;
    out->tau_edges           = tau_edges;
    out->tau_edge_count      = 2u;
    out->meta.L              = L;
    out->meta.R              = R;
    out->meta.K              = K;
    out->meta.NbT            = NbT;
    out->meta.NbW            = NbW;
    out->meta.S              = S;
    out->meta.NV             = NV;
    out->meta.tame_mode      = 0u;
    out->meta.bar_div        = bar_div;
    out->meta.wild_half_span = wild_half_span;
    out->meta.from_k13b      = false;
    return true;
}

static void compute_jump_params(
    const kng_puzzle_config_t *puzzle,
    u128_pair_t *out_max_mult,
    double *out_bar_div,
    double *out_wild_half_span
) {
    uint32_t n_bits = puzzle->bit_width - 1u;
    double sqrt_ldp = pow(2.0, puzzle->dp_shift / 2.0);
    if (puzzle->has_universal_jump) {
        out_max_mult->hi = puzzle->universal_max_mult_hi;
        out_max_mult->lo = puzzle->universal_max_mult_lo;
        double max_mult_d = (double)out_max_mult->hi * 18446744073709551616.0
                          + (double)out_max_mult->lo;
        double beta_bar = (max_mult_d * (double)puzzle->modulus_L) / 2.0;
        double bar_div = pow(2.0, (double)n_bits) / (beta_bar * sqrt_ldp);
        if (bar_div < 64.0) bar_div = 64.0;
        double sigma_trail = sqrt(4.0 / 3.0) / bar_div;
        *out_bar_div = bar_div;
        *out_wild_half_span = 0.5 + KNG_GIBBS_OVERHANG_ALPHA * sigma_trail;
        return;
    }

    double bar_div = pow(2.0, 0.25 * (double)n_bits) / (2.0 * sqrt_ldp);
    if (bar_div < 64.0) bar_div = 64.0;
    uint64_t bar_div_scaled = (uint64_t)llround(bar_div * 1000.0);
    if (bar_div_scaled < 64000ULL) bar_div_scaled = 64000ULL;
    uint64_t sqrt_ldp_scaled = (uint64_t)llround(sqrt_ldp * 1000.0);
    if (sqrt_ldp_scaled < 1ULL) sqrt_ldp_scaled = 1ULL;

    kng_fe256_t N_u256, num, target_bar, two_tb, raw_mm;
    u256_set_pow2(&N_u256, n_bits);
    u256_mul_u64(&num, &N_u256, 1000000ULL);
    u256_div_u64(&target_bar, &num, bar_div_scaled * sqrt_ldp_scaled);
    u256_mul_u64(&two_tb, &target_bar, 2ULL);
    u256_div_u64(&raw_mm, &two_tb, (uint64_t)puzzle->modulus_L);

    out_max_mult->lo = ((uint64_t)raw_mm.d[1] << 32) | raw_mm.d[0];
    out_max_mult->hi = ((uint64_t)raw_mm.d[3] << 32) | raw_mm.d[2];
    if (out_max_mult->hi == 0 && out_max_mult->lo <= 16ULL) {
        out_max_mult->lo = 16ULL;
    }
    double sigma_trail = sqrt(4.0 / 3.0) / bar_div;
    *out_bar_div = bar_div;
    *out_wild_half_span = 0.5 + KNG_GIBBS_OVERHANG_ALPHA * sigma_trail;
}

bool kng_build_tables_with_blinded(
    kng_tables_t *out,
    const kng_puzzle_config_t *puzzle,
    const uint8_t *k13_bytes,
    size_t k13_len,
    const char *species_policy,
    const char blinded_hex[3][68]
) {
    memset(out, 0, sizeof(*out));
    bool sp_ok = (blinded_hex != NULL)
        ? kng_build_species_points_from_blinded(out->species_pts, blinded_hex)
        : kng_build_species_points(out->species_pts, puzzle->pubkey_hex, puzzle->bit_width);
    if (!sp_ok) {
        return false;
    }
    kng_affine_t *gwin = build_gwin_table();
    if (!gwin) return false;

    uint32_t *lut = (uint32_t *)calloc(KNG_LUT_WORDS, sizeof(uint32_t));
    if (!lut) {
        free(gwin);
        return false;
    }

    u128_pair_t max_mult = {0, 0};
    double bar_div = 64.0, wild_half_span = 0.5;
    compute_jump_params(puzzle, &max_mult, &bar_div, &wild_half_span);

    uint32_t n_bits = puzzle->bit_width - 1u;
    uint64_t lseed = puzzle->has_universal_jump
        ? puzzle->universal_seed
        : (0x9988776655443322ULL ^ ((uint64_t)n_bits << 16) ^ (uint64_t)puzzle->modulus_L);
    uint64_t eseed = lseed ^ 0xa5a5a5a5f0f0f0f0ULL;
    uint64_t bseed = lseed ^ 0x5a5a5a5a0f0f0f0fULL;

    u128_pair_t one = { 1ULL, 0ULL };
    u128_pair_t esc_min = u128p_add(max_mult, one);
    u128_pair_t two_mm  = u128p_shl1(max_mult);
    u128_pair_t bre_min = u128p_add(two_mm, one);

    const jt_tier_spec_t tiers[3] = {
        { puzzle->jump_count,   lseed, one,     max_mult, 0u,     4096u,  8192u  },
        { puzzle->escape_count, eseed, esc_min, max_mult, 10240u, 10752u, 11264u },
        { puzzle->brent_count,  bseed, bre_min, two_mm,   11520u, 11776u, 12032u }
    };
    bool ok = build_and_pack_jump_tiers(lut, tiers, 3u, puzzle->modulus_L, gwin);

    if (!ok) {
        free(lut);
        free(gwin);
        return false;
    }

    /* Pack species points {1, 3, 9} into qmx[1..3], qmy[1..3] */
    for (uint32_t ia = 1u; ia <= 3u; ++ia) {
        write_fe256_u32(lut, 12160u + (size_t)ia * 8u, &out->species_pts[ia].x);
        write_fe256_u32(lut, 12288u + (size_t)ia * 8u, &out->species_pts[ia].y);
    }

    /* Pack 24*256 GWindow table */
    for (size_t i = 0; i < KNG_GWIN_ENTRIES; ++i) {
        if (!gwin[i].inf) {
            write_fe256_u32(lut, 12416u + i * 8u, &gwin[i].x);
            write_fe256_u32(lut, 61568u + i * 8u, &gwin[i].y);
        }
    }
    free(gwin);

    out->lut_words = lut;
    out->lut_word_count = KNG_LUT_WORDS;

    if (k13_bytes != NULL) {
        if (!build_sched_from_k13(out, puzzle, k13_bytes, k13_len, bar_div, wild_half_span, species_policy)) {
            kng_free_tables(out);
            return false;
        }
    } else {
        if (!build_fallback_sched(out, puzzle, bar_div, wild_half_span, species_policy)) {
            kng_free_tables(out);
            return false;
        }
    }
    return true;
}

bool kng_build_tables_with_policy(
    kng_tables_t *out,
    const kng_puzzle_config_t *puzzle,
    const uint8_t *k13_bytes,
    size_t k13_len,
    const char *species_policy
) {
    return kng_build_tables_with_blinded(out, puzzle, k13_bytes, k13_len, species_policy, NULL);
}

bool kng_build_tables(
    kng_tables_t *out,
    const kng_puzzle_config_t *puzzle,
    const uint8_t *k13_bytes,
    size_t k13_len
) {
    return kng_build_tables_with_blinded(out, puzzle, k13_bytes, k13_len, "balanced", NULL);
}

bool kng_build_tables_from_file_with_blinded(
    kng_tables_t *out,
    const kng_puzzle_config_t *puzzle,
    const char *k13_path,
    const char *species_policy,
    const char blinded_hex[3][68]
) {
    uint8_t *buf = NULL;
    size_t len = 0;
    if (k13_path && k13_path[0]) {
        errno = 0;
#if defined(_WIN32)
        DWORD attrs = GetFileAttributesA(k13_path);
        if (attrs != INVALID_FILE_ATTRIBUTES) {
            if ((attrs & (FILE_ATTRIBUTE_DIRECTORY | FILE_ATTRIBUTE_REPARSE_POINT)) != 0) {
                return false;
            }
            FILE *fp = fopen(k13_path, "rb");
            if (!fp) return false;
            struct __stat64 st;
            bool stat_ok = (_fstat64(_fileno(fp), &st) == 0)
                        && ((st.st_mode & _S_IFREG) != 0)
                        && (st.st_size > 0)
                        && (st.st_size < (__int64)(64ULL * 1024ULL * 1024ULL));
            if (!stat_ok) {
                fclose(fp);
                return false;
            }
            size_t sz = (size_t)st.st_size;
            buf = (uint8_t *)malloc(sz);
            if (!buf || fread(buf, 1, sz, fp) != sz) {
                free(buf);
                fclose(fp);
                return false;
            }
            len = sz;
            fclose(fp);
        } else {
            DWORD err = GetLastError();
            if (err != ERROR_FILE_NOT_FOUND && err != ERROR_PATH_NOT_FOUND) {
                return false;
            }
        }
#else
        int fd = open(k13_path, O_RDONLY | O_NOFOLLOW);
        if (fd >= 0) {
            struct stat st;
            bool stat_ok = (fstat(fd, &st) == 0)
                        && S_ISREG(st.st_mode)
                        && (st.st_size > 0)
                        && ((uint64_t)st.st_size < (64ULL * 1024ULL * 1024ULL));
            if (!stat_ok) {
                close(fd);
                return false;
            }
            FILE *fp = fdopen(fd, "rb");
            if (!fp) {
                close(fd);
                return false;
            }
            size_t sz = (size_t)st.st_size;
            buf = (uint8_t *)malloc(sz);
            if (!buf || fread(buf, 1, sz, fp) != sz) {
                free(buf);
                fclose(fp);
                return false;
            }
            len = sz;
            fclose(fp);
        } else if (errno != ENOENT) {
            return false;
        }
#endif
    }
    const uint8_t *use_bytes = buf;
    size_t use_len = len;
    if (use_bytes == NULL) {
        size_t emb_len = 0u;
        const uint8_t *emb = kng_embedded_k13_bytes(&emb_len);
        if (emb != NULL && emb_len > 0u) {
            use_bytes = emb;
            use_len   = emb_len;
        }
    }
    bool ok = kng_build_tables_with_blinded(out, puzzle, use_bytes, use_len, species_policy, blinded_hex);
    free(buf);
    return ok;
}

bool kng_build_tables_from_file_with_policy(
    kng_tables_t *out,
    const kng_puzzle_config_t *puzzle,
    const char *k13_path,
    const char *species_policy
) {
    return kng_build_tables_from_file_with_blinded(out, puzzle, k13_path, species_policy, NULL);
}

bool kng_build_tables_from_file(
    kng_tables_t *out,
    const kng_puzzle_config_t *puzzle,
    const char *k13_path
) {
    return kng_build_tables_from_file_with_blinded(out, puzzle, k13_path, "balanced", NULL);
}

void kng_free_tables(kng_tables_t *tables) {
    if (!tables) return;
    free(tables->lut_words);
    free(tables->sched_words);
    free(tables->tau_edges);
    memset(tables, 0, sizeof(*tables));
}

uint32_t kng_stage_for_tau(const kng_tables_t *tables, double tau) {
    if (!tables || tables->tau_edge_count < 2u || !isfinite(tau) || tau <= 0.0) {
        return 0u;
    }
    size_t stages = tables->tau_edge_count - 1u;
    for (size_t s = 0; s < stages; ++s) {
        if (tau < (double)tables->tau_edges[s + 1u]) {
            return (uint32_t)s;
        }
    }
    return (uint32_t)(stages - 1u);
}
