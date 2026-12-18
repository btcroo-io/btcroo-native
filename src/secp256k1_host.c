#include "protocol.h"
#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ============================================================================
 * Portable 256-bit secp256k1 Host Arithmetic & 192-bit Signed Scalars
 * p = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEFFFFFC2F
 * n = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEBAAEDCE6AF48A03BBFD25E8CD0364141
 * ============================================================================ */

#if defined(__SIZEOF_INT128__)
typedef unsigned __int128 kng_uint128_native_t;
typedef __int128          kng_int128_native_t;
typedef struct { uint64_t v[4]; } kng_fe64_t;
typedef struct { kng_fe64_t x, y, z; uint32_t inf; } kng_jac64_t;
#endif

/* secp256k1 prime p in 4x64-bit little-endian limbs */
#define SECP_P0_64  0xFFFFFFFEFFFFFC2FULL
#define SECP_C64    0x1000003D1ULL

#if !defined(__SIZEOF_INT128__)
static const uint64_t SECP_P64[4] = {
    SECP_P0_64,
    0xFFFFFFFFFFFFFFFFULL,
    0xFFFFFFFFFFFFFFFFULL,
    0xFFFFFFFFFFFFFFFFULL
};
#endif

/* secp256k1 prime p in 8x32-bit little-endian limbs */
static const uint32_t SECP_P32[8] = {
    0xFFFFFC2Fu, 0xFFFFFFFEu, 0xFFFFFFFFu, 0xFFFFFFFFu,
    0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu
};

/* secp256k1 generator G (little-endian 32-bit limbs) */
static const kng_fe256_t SECP_GX = {{
    0x16F81798u, 0x59F2815Bu, 0x2DCE28D9u, 0x029BFCDBu,
    0xCE870B07u, 0x55A06295u, 0xF9DCBBACu, 0x79BE667Eu
}};

static const kng_fe256_t SECP_GY = {{
    0xFB10D4B8u, 0x9C47D08Fu, 0xA6855419u, 0xFD17B448u,
    0x0E1108A8u, 0x5DA4FBFCu, 0x26A3C465u, 0x483ADA77u
}};

void kng_puzzle_default_140(kng_puzzle_config_t *cfg) {
    memset(cfg, 0, sizeof(*cfg));
    snprintf(cfg->puzzle_id, sizeof(cfg->puzzle_id), "%s", KNG_PUZZLE_ID);
    snprintf(cfg->epoch, sizeof(cfg->epoch), "%s", KNG_EPOCH);
    snprintf(cfg->address, sizeof(cfg->address), "%s", KNG_PUZZLE_ADDR);
    snprintf(cfg->pubkey_hex, sizeof(cfg->pubkey_hex), "%s", KNG_PUBKEY_COMPRESSED_HEX);
    cfg->bit_width             = KNG_BIT_WIDTH;
    cfg->dp_shift              = 40.5;
    cfg->dp_thresh_hi          = KNG_DP_THRESH_HI;
    cfg->dp_thresh_lo          = KNG_DP_THRESH_LO;
    cfg->micro_dp_hi           = KNG_MICRO_DP_NATIVE_HI;
    cfg->micro_dp_lo           = KNG_MICRO_DP_NATIVE_LO;
    cfg->modulus_L             = KNG_MODULUS_L;
    cfg->jump_count            = KNG_JUMP_COUNT;
    cfg->escape_count          = KNG_ESCAPE_COUNT;
    cfg->brent_count           = KNG_BRENT_COUNT;
    cfg->universal_max_mult_hi = KNG_UNIVERSAL_JUMP_MAX_MULT_HI;
    cfg->universal_max_mult_lo = KNG_UNIVERSAL_JUMP_MAX_MULT_LO;
    cfg->universal_seed        = KNG_UNIVERSAL_JUMP_SEED;
    cfg->has_universal_jump    = true;
    cfg->expected_ops          = 0.992491 * 834804648918480560000.0; /* 0.992491 * 2^69.5 */
}

#if defined(__SIZEOF_INT128__)

static inline kng_fe64_t fe64_zero(void) { kng_fe64_t r = {{0, 0, 0, 0}}; return r; }
static inline kng_fe64_t fe64_one(void)  { kng_fe64_t r = {{1, 0, 0, 0}}; return r; }

static inline bool fe64_is_zero(kng_fe64_t a) {
    return (a.v[0] | a.v[1] | a.v[2] | a.v[3]) == 0ULL;
}

static inline kng_fe64_t fe64_from_fe256(const kng_fe256_t *a) {
    kng_fe64_t r;
    r.v[0] = ((uint64_t)a->d[1] << 32) | (uint64_t)a->d[0];
    r.v[1] = ((uint64_t)a->d[3] << 32) | (uint64_t)a->d[2];
    r.v[2] = ((uint64_t)a->d[5] << 32) | (uint64_t)a->d[4];
    r.v[3] = ((uint64_t)a->d[7] << 32) | (uint64_t)a->d[6];
    return r;
}

static inline void fe64_to_fe256(kng_fe256_t *out, kng_fe64_t a) {
    out->d[0] = (uint32_t)a.v[0]; out->d[1] = (uint32_t)(a.v[0] >> 32);
    out->d[2] = (uint32_t)a.v[1]; out->d[3] = (uint32_t)(a.v[1] >> 32);
    out->d[4] = (uint32_t)a.v[2]; out->d[5] = (uint32_t)(a.v[2] >> 32);
    out->d[6] = (uint32_t)a.v[3]; out->d[7] = (uint32_t)(a.v[3] >> 32);
}

static inline kng_fe64_t fe64_norm_t(kng_fe64_t r) {
    if (__builtin_expect((r.v[3] & r.v[2] & r.v[1]) != ~0ULL || r.v[0] < SECP_P0_64, 1)) {
        return r;
    }
    kng_fe64_t out = {{ r.v[0] - SECP_P0_64, 0ULL, 0ULL, 0ULL }};
    return out;
}

static inline kng_fe64_t fe64_add_t(kng_fe64_t a, kng_fe64_t b) {
    kng_uint128_native_t t = (kng_uint128_native_t)a.v[0] + b.v[0]; uint64_t s0 = (uint64_t)t; t >>= 64;
    t += (kng_uint128_native_t)a.v[1] + b.v[1];                      uint64_t s1 = (uint64_t)t; t >>= 64;
    t += (kng_uint128_native_t)a.v[2] + b.v[2];                      uint64_t s2 = (uint64_t)t; t >>= 64;
    t += (kng_uint128_native_t)a.v[3] + b.v[3];                      uint64_t s3 = (uint64_t)t;
    uint64_t c1 = (uint64_t)(t >> 64);
    if (__builtin_expect(c1 != 0ULL, 0)) {
        t = (kng_uint128_native_t)s0 + SECP_C64; s0 = (uint64_t)t; t >>= 64;
        t += s1; s1 = (uint64_t)t; t >>= 64;
        t += s2; s2 = (uint64_t)t; t >>= 64;
        t += s3; s3 = (uint64_t)t;
    }
    kng_fe64_t out = {{ s0, s1, s2, s3 }};
    return fe64_norm_t(out);
}

static inline kng_fe64_t fe64_sub_t(kng_fe64_t a, kng_fe64_t b) {
    uint64_t d0 = a.v[0] - b.v[0]; uint64_t br = (a.v[0] < b.v[0]) ? 1ULL : 0ULL;
    uint64_t s1 = b.v[1] + br; uint64_t br1 = (a.v[1] < b.v[1]) || (br && a.v[1] == b.v[1]);
    uint64_t d1 = a.v[1] - s1;
    uint64_t s2 = b.v[2] + br1; uint64_t br2 = (a.v[2] < b.v[2]) || (br1 && a.v[2] == b.v[2]);
    uint64_t d2 = a.v[2] - s2;
    uint64_t s3 = b.v[3] + br2; uint64_t br3 = (a.v[3] < b.v[3]) || (br2 && a.v[3] == b.v[3]);
    uint64_t d3 = a.v[3] - s3;
    if (br3) {
        uint64_t nb = (d0 < SECP_C64) ? 1ULL : 0ULL;
        d0 -= SECP_C64;
        if (__builtin_expect(nb != 0ULL, 0)) {
            uint64_t nb1 = (d1 == 0ULL) ? 1ULL : 0ULL; d1 -= 1ULL;
            uint64_t nb2 = (nb1 && d2 == 0ULL) ? 1ULL : 0ULL; d2 -= nb1;
            d3 -= nb2;
        }
    }
    kng_fe64_t out = {{ d0, d1, d2, d3 }};
    return fe64_norm_t(out);
}

static inline kng_fe64_t fe64_neg_t(kng_fe64_t a) {
    a = fe64_norm_t(a);
    if (fe64_is_zero(a)) return a;
    kng_fe64_t p = {{ SECP_P0_64, ~0ULL, ~0ULL, ~0ULL }};
    return fe64_sub_t(p, a);
}

static inline kng_fe64_t fe64_reduce512_t(const uint64_t t[8], bool do_norm) {
    kng_uint128_native_t acc;
    acc  = (kng_uint128_native_t)t[4] * SECP_C64 + t[0]; uint64_t r0 = (uint64_t)acc; acc >>= 64;
    acc += (kng_uint128_native_t)t[5] * SECP_C64 + t[1]; uint64_t r1 = (uint64_t)acc; acc >>= 64;
    acc += (kng_uint128_native_t)t[6] * SECP_C64 + t[2]; uint64_t r2 = (uint64_t)acc; acc >>= 64;
    acc += (kng_uint128_native_t)t[7] * SECP_C64 + t[3]; uint64_t r3 = (uint64_t)acc;
    uint64_t r4 = (uint64_t)(acc >> 64);

    kng_uint128_native_t fold = (kng_uint128_native_t)r4 * SECP_C64 + r0;
    r0 = (uint64_t)fold; fold = (fold >> 64) + r1;
    r1 = (uint64_t)fold; fold = (fold >> 64) + r2;
    r2 = (uint64_t)fold; fold = (fold >> 64) + r3;
    r3 = (uint64_t)fold;
    if (__builtin_expect((fold >> 64) != 0, 0)) {
        kng_uint128_native_t w = (kng_uint128_native_t)r0 + SECP_C64;
        r0 = (uint64_t)w; w = (w >> 64) + r1;
        r1 = (uint64_t)w; w = (w >> 64) + r2;
        r2 = (uint64_t)w; w = (w >> 64) + r3;
        r3 = (uint64_t)w;
    }
    kng_fe64_t out = {{ r0, r1, r2, r3 }};
    return do_norm ? fe64_norm_t(out) : out;
}

static inline kng_fe64_t fe64_mul_core_t(kng_fe64_t a, kng_fe64_t b, bool do_norm) {
    uint64_t t[8];
    kng_uint128_native_t c;
    c  = (kng_uint128_native_t)a.v[0] * b.v[0];        t[0] = (uint64_t)c; c >>= 64;
    c += (kng_uint128_native_t)a.v[0] * b.v[1];        t[1] = (uint64_t)c; c >>= 64;
    c += (kng_uint128_native_t)a.v[0] * b.v[2];        t[2] = (uint64_t)c; c >>= 64;
    c += (kng_uint128_native_t)a.v[0] * b.v[3];        t[3] = (uint64_t)c; t[4] = (uint64_t)(c >> 64);

    c  = (kng_uint128_native_t)a.v[1] * b.v[0] + t[1]; t[1] = (uint64_t)c; c >>= 64;
    c += (kng_uint128_native_t)a.v[1] * b.v[1] + t[2]; t[2] = (uint64_t)c; c >>= 64;
    c += (kng_uint128_native_t)a.v[1] * b.v[2] + t[3]; t[3] = (uint64_t)c; c >>= 64;
    c += (kng_uint128_native_t)a.v[1] * b.v[3] + t[4]; t[4] = (uint64_t)c; t[5] = (uint64_t)(c >> 64);

    c  = (kng_uint128_native_t)a.v[2] * b.v[0] + t[2]; t[2] = (uint64_t)c; c >>= 64;
    c += (kng_uint128_native_t)a.v[2] * b.v[1] + t[3]; t[3] = (uint64_t)c; c >>= 64;
    c += (kng_uint128_native_t)a.v[2] * b.v[2] + t[4]; t[4] = (uint64_t)c; c >>= 64;
    c += (kng_uint128_native_t)a.v[2] * b.v[3] + t[5]; t[5] = (uint64_t)c; t[6] = (uint64_t)(c >> 64);

    c  = (kng_uint128_native_t)a.v[3] * b.v[0] + t[3]; t[3] = (uint64_t)c; c >>= 64;
    c += (kng_uint128_native_t)a.v[3] * b.v[1] + t[4]; t[4] = (uint64_t)c; c >>= 64;
    c += (kng_uint128_native_t)a.v[3] * b.v[2] + t[5]; t[5] = (uint64_t)c; c >>= 64;
    c += (kng_uint128_native_t)a.v[3] * b.v[3] + t[6]; t[6] = (uint64_t)c; t[7] = (uint64_t)(c >> 64);
    return fe64_reduce512_t(t, do_norm);
}

static inline kng_fe64_t fe64_mul_t(kng_fe64_t a, kng_fe64_t b) {
    return fe64_mul_core_t(a, b, true);
}

static inline kng_fe64_t fe64_sqr_t(kng_fe64_t a) {
    uint64_t t[8];
    const uint64_t a0 = a.v[0], a1 = a.v[1], a2 = a.v[2], a3 = a.v[3];
    kng_uint128_native_t p, c;
    p = (kng_uint128_native_t)a0 * a1;            t[1] = (uint64_t)p; c = p >> 64;
    p = (kng_uint128_native_t)a0 * a2 + c;        t[2] = (uint64_t)p; c = p >> 64;
    p = (kng_uint128_native_t)a0 * a3 + c;        t[3] = (uint64_t)p; t[4] = (uint64_t)(p >> 64);
    p = (kng_uint128_native_t)a1 * a2 + t[3];     t[3] = (uint64_t)p; c = p >> 64;
    p = (kng_uint128_native_t)a1 * a3 + t[4] + c; t[4] = (uint64_t)p; t[5] = (uint64_t)(p >> 64);
    p = (kng_uint128_native_t)a2 * a3 + t[5];     t[5] = (uint64_t)p; t[6] = (uint64_t)(p >> 64);
    t[7] = t[6] >> 63;
    t[6] = (t[6] << 1) | (t[5] >> 63);
    t[5] = (t[5] << 1) | (t[4] >> 63);
    t[4] = (t[4] << 1) | (t[3] >> 63);
    t[3] = (t[3] << 1) | (t[2] >> 63);
    t[2] = (t[2] << 1) | (t[1] >> 63);
    t[1] = t[1] << 1;
    p = (kng_uint128_native_t)a0 * a0; t[0] = (uint64_t)p;
    p = (kng_uint128_native_t)t[1] + (p >> 64); t[1] = (uint64_t)p; c = p >> 64;
    p = (kng_uint128_native_t)a1 * a1;
    kng_uint128_native_t s = (kng_uint128_native_t)t[2] + (uint64_t)p + c; t[2] = (uint64_t)s; c = s >> 64;
    s = (kng_uint128_native_t)t[3] + (p >> 64) + c; t[3] = (uint64_t)s; c = s >> 64;
    p = (kng_uint128_native_t)a2 * a2;
    s = (kng_uint128_native_t)t[4] + (uint64_t)p + c; t[4] = (uint64_t)s; c = s >> 64;
    s = (kng_uint128_native_t)t[5] + (p >> 64) + c; t[5] = (uint64_t)s; c = s >> 64;
    p = (kng_uint128_native_t)a3 * a3;
    s = (kng_uint128_native_t)t[6] + (uint64_t)p + c; t[6] = (uint64_t)s; c = s >> 64;
    t[7] = t[7] + (uint64_t)(p >> 64) + (uint64_t)c;
    return fe64_reduce512_t(t, true);
}

#define KNG_M62_MASK 0x3FFFFFFFFFFFFFFFULL
#define KNG_P_INV62  0x1838091DD2253531ULL
typedef struct { int64_t v[5]; } kng_fe62_t;
static const int64_t KNG_P62[5] = {
    0x3FFFFFFEFFFFFC2FLL, 0x3FFFFFFFFFFFFFFFLL, 0x3FFFFFFFFFFFFFFFLL, 0x3FFFFFFFFFFFFFFFLL, 0xFFLL
};

static kng_fe64_t fe64_inv_t(kng_fe64_t a) {
    a = fe64_norm_t(a);
    if (fe64_is_zero(a)) return fe64_zero();
    kng_fe62_t f = {{ KNG_P62[0], KNG_P62[1], KNG_P62[2], KNG_P62[3], KNG_P62[4] }};
    kng_fe62_t g = {{
        (int64_t)(a.v[0] & KNG_M62_MASK),
        (int64_t)(((a.v[0] >> 62) | (a.v[1] << 2)) & KNG_M62_MASK),
        (int64_t)(((a.v[1] >> 60) | (a.v[2] << 4)) & KNG_M62_MASK),
        (int64_t)(((a.v[2] >> 58) | (a.v[3] << 6)) & KNG_M62_MASK),
        (int64_t)(a.v[3] >> 56)
    }};
    kng_fe62_t d = {{ 0, 0, 0, 0, 0 }};
    kng_fe62_t e = {{ 1, 0, 0, 0, 0 }};
    int64_t eta = -1;
    while ((g.v[0] | g.v[1] | g.v[2] | g.v[3] | g.v[4]) != 0) {
        int64_t u = 1, v = 0, q = 0, r = 1;
        int i = 62;
        uint64_t f0 = (uint64_t)f.v[0] & KNG_M62_MASK;
        uint64_t g0 = (uint64_t)g.v[0] & KNG_M62_MASK;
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
                g0 = (g0 - f0) & KNG_M62_MASK; q -= u; r -= v;
            } else {
                g0 = (g0 + f0) & KNG_M62_MASK; q += u; r += v;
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

        kng_fe62_t nf, ng;
        kng_int128_native_t cf = ((kng_int128_native_t)u * f.v[0] + (kng_int128_native_t)v * g.v[0]) >> 62;
        kng_int128_native_t cg = ((kng_int128_native_t)q * f.v[0] + (kng_int128_native_t)r * g.v[0]) >> 62;
        for (int k = 1; k < 5; ++k) {
            cf += (kng_int128_native_t)u * f.v[k] + (kng_int128_native_t)v * g.v[k];
            cg += (kng_int128_native_t)q * f.v[k] + (kng_int128_native_t)r * g.v[k];
            uint64_t lf = (uint64_t)cf & KNG_M62_MASK;
            uint64_t lg = (uint64_t)cg & KNG_M62_MASK;
            nf.v[k - 1] = (int64_t)lf;
            ng.v[k - 1] = (int64_t)lg;
            cf = (cf - (kng_int128_native_t)lf) >> 62;
            cg = (cg - (kng_int128_native_t)lg) >> 62;
        }
        nf.v[4] = (int64_t)cf;
        ng.v[4] = (int64_t)cg;
        f = nf; g = ng;

        int64_t uu[2] = { u, q }, vv[2] = { v, r };
        kng_fe62_t out_de[2];
        for (int s = 0; s < 2; ++s) {
            int64_t us = uu[s], vs = vv[s];
            kng_int128_native_t c = (kng_int128_native_t)us * d.v[0] + (kng_int128_native_t)vs * e.v[0];
            int64_t S = ((d.v[4] < 0) ? us : 0) + ((e.v[4] < 0) ? vs : 0);
            int64_t U = ((us > 0) ? us : 0) + ((vs > 0) ? vs : 0);
            uint64_t m0  = (((uint64_t)c & KNG_M62_MASK) * KNG_P_INV62) & KNG_M62_MASK;
            uint64_t m2u = (m0 - (uint64_t)S) & KNG_M62_MASK;
            uint64_t thresh = (1ULL << 62) - (uint64_t)U;
            int64_t m2 = (m2u >= thresh) ? ((int64_t)m2u - (1LL << 62)) : (int64_t)m2u;
            int64_t md = m2 + S;
            c = (c + (kng_int128_native_t)md * KNG_P62[0]) >> 62;
            for (int k = 1; k < 5; ++k) {
                c += (kng_int128_native_t)us * d.v[k] + (kng_int128_native_t)vs * e.v[k]
                   + (kng_int128_native_t)md * KNG_P62[k];
                uint64_t l = (uint64_t)c & KNG_M62_MASK;
                out_de[s].v[k - 1] = (int64_t)l;
                c = (c - (kng_int128_native_t)l) >> 62;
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
            int64_t v = d.v[k] + KNG_P62[k] + carry;
            d.v[k] = (int64_t)((uint64_t)v & KNG_M62_MASK);
            carry = v >> 62;
        }
        d.v[4] += KNG_P62[4] + carry;
    }
    uint64_t a0 = (uint64_t)d.v[0], a1 = (uint64_t)d.v[1], a2 = (uint64_t)d.v[2];
    uint64_t a3 = (uint64_t)d.v[3], a4 = (uint64_t)d.v[4];
    kng_fe64_t res = {{ a0 | (a1 << 62), (a1 >> 2) | (a2 << 60),
                        (a2 >> 4) | (a3 << 58), (a3 >> 6) | (a4 << 56) }};
    return fe64_norm_t(res);
}

static inline void fe64_jac_double_t(kng_jac64_t *r, const kng_jac64_t *p) {
    if (p->inf || fe64_is_zero(p->y)) {
        r->x = fe64_zero();
        r->y = fe64_zero();
        r->z = fe64_one();
        r->inf = 1u;
        return;
    }
    kng_fe64_t xx = fe64_sqr_t(p->x);
    kng_fe64_t yy = fe64_sqr_t(p->y);
    kng_fe64_t yyyy = fe64_sqr_t(yy);
    kng_fe64_t t = fe64_mul_t(p->x, yy);
    kng_fe64_t s = fe64_add_t(t, t); s = fe64_add_t(s, s);
    kng_fe64_t m = fe64_add_t(xx, xx); m = fe64_add_t(m, xx);
    kng_fe64_t rx = fe64_sub_t(fe64_sub_t(fe64_sqr_t(m), s), s);
    kng_fe64_t e8 = fe64_add_t(yyyy, yyyy); e8 = fe64_add_t(e8, e8); e8 = fe64_add_t(e8, e8);
    kng_fe64_t ry = fe64_sub_t(fe64_mul_t(m, fe64_sub_t(s, rx)), e8);
    kng_fe64_t yz = fe64_mul_t(p->y, p->z);
    r->z = fe64_add_t(yz, yz);
    r->x = rx;
    r->y = ry;
    r->inf = 0u;
}

static inline void fe64_jac_madd_t(kng_jac64_t *r, const kng_jac64_t *p, kng_fe64_t qx, kng_fe64_t qy, uint32_t q_inf) {
    if (q_inf) {
        *r = *p;
        return;
    }
    if (p->inf) {
        r->x = qx;
        r->y = qy;
        r->z = fe64_one();
        r->inf = 0u;
        return;
    }
    kng_fe64_t z1z1 = fe64_sqr_t(p->z);
    kng_fe64_t u2 = fe64_mul_t(qx, z1z1);
    kng_fe64_t s2 = fe64_mul_t(fe64_mul_t(qy, p->z), z1z1);
    kng_fe64_t h = fe64_sub_t(u2, p->x);
    kng_fe64_t rr = fe64_sub_t(s2, p->y);
    if (fe64_is_zero(h)) {
        if (fe64_is_zero(rr)) {
            fe64_jac_double_t(r, p);
        } else {
            r->x = fe64_zero();
            r->y = fe64_zero();
            r->z = fe64_one();
            r->inf = 1u;
        }
        return;
    }
    kng_fe64_t hh = fe64_sqr_t(h);
    kng_fe64_t hhh = fe64_mul_t(h, hh);
    kng_fe64_t v = fe64_mul_t(p->x, hh);
    kng_fe64_t rx = fe64_sub_t(fe64_sub_t(fe64_sub_t(fe64_sqr_t(rr), hhh), v), v);
    kng_fe64_t ry = fe64_sub_t(fe64_mul_t(rr, fe64_sub_t(v, rx)), fe64_mul_t(p->y, hhh));
    r->z = fe64_mul_t(p->z, h);
    r->x = rx;
    r->y = ry;
    r->inf = 0u;
}

void kng_fe_zero(kng_fe256_t *r) {
    memset(r, 0, sizeof(*r));
}

void kng_fe_one(kng_fe256_t *r) {
    memset(r, 0, sizeof(*r));
    r->d[0] = 1u;
}

bool kng_fe_is_zero(const kng_fe256_t *a) {
    uint32_t acc = 0;
    for (int i = 0; i < 8; ++i) acc |= a->d[i];
    return acc == 0u;
}

bool kng_fe_eq(const kng_fe256_t *a, const kng_fe256_t *b) {
    uint32_t diff = 0;
    for (int i = 0; i < 8; ++i) diff |= (a->d[i] ^ b->d[i]);
    return diff == 0u;
}

int kng_fe_cmp(const kng_fe256_t *a, const kng_fe256_t *b) {
    for (int i = 7; i >= 0; --i) {
        if (a->d[i] < b->d[i]) return -1;
        if (a->d[i] > b->d[i]) return 1;
    }
    return 0;
}

void kng_fe_add(kng_fe256_t *r, const kng_fe256_t *a, const kng_fe256_t *b) {
    fe64_to_fe256(r, fe64_add_t(fe64_from_fe256(a), fe64_from_fe256(b)));
}

void kng_fe_sub(kng_fe256_t *r, const kng_fe256_t *a, const kng_fe256_t *b) {
    fe64_to_fe256(r, fe64_sub_t(fe64_from_fe256(a), fe64_from_fe256(b)));
}

void kng_fe_neg(kng_fe256_t *r, const kng_fe256_t *a) {
    fe64_to_fe256(r, fe64_neg_t(fe64_from_fe256(a)));
}

void kng_fe_mul(kng_fe256_t *r, const kng_fe256_t *a, const kng_fe256_t *b) {
    fe64_to_fe256(r, fe64_mul_t(fe64_from_fe256(a), fe64_from_fe256(b)));
}

void kng_fe_sqr(kng_fe256_t *r, const kng_fe256_t *a) {
    fe64_to_fe256(r, fe64_sqr_t(fe64_from_fe256(a)));
}

void kng_fe_inv(kng_fe256_t *r, const kng_fe256_t *a) {
    fe64_to_fe256(r, fe64_inv_t(fe64_from_fe256(a)));
}

static void fe_sqrt(kng_fe256_t *r, const kng_fe256_t *a) {
    static const uint32_t EXP[8] = {
        0xBFFFFF0Cu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu,
        0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0x3FFFFFFFu
    };
    kng_fe64_t res = fe64_one();
    kng_fe64_t base = fe64_from_fe256(a);
    for (int w = 0; w < 8; ++w) {
        uint32_t bits = EXP[w];
        for (int b = 0; b < 32; ++b) {
            if (bits & (1u << b)) {
                res = fe64_mul_t(res, base);
            }
            base = fe64_sqr_t(base);
        }
    }
    fe64_to_fe256(r, res);
}

void kng_fe_batch_inv(kng_fe256_t *out, const kng_fe256_t *in, size_t n) {
    if (n == 0) return;
    kng_fe64_t pref_stack[256];
    kng_fe64_t *pref = (n <= 256u) ? pref_stack : (kng_fe64_t *)malloc(n * sizeof(kng_fe64_t));
    if (!pref) {
        for (size_t i = 0; i < n; ++i) kng_fe_inv(&out[i], &in[i]);
        return;
    }
    kng_fe64_t acc = fe64_one();
    for (size_t i = 0; i < n; ++i) {
        kng_fe64_t xi = fe64_from_fe256(&in[i]);
        pref[i] = acc;
        if (!fe64_is_zero(xi)) {
            acc = fe64_mul_t(acc, xi);
        }
    }
    kng_fe64_t inv_acc = fe64_inv_t(acc);
    for (size_t k = n; k > 0; --k) {
        size_t i = k - 1;
        kng_fe64_t xi = fe64_from_fe256(&in[i]);
        if (fe64_is_zero(xi)) {
            fe64_to_fe256(&out[i], fe64_zero());
        } else {
            fe64_to_fe256(&out[i], fe64_mul_t(inv_acc, pref[i]));
            inv_acc = fe64_mul_t(inv_acc, xi);
        }
    }
    if (pref != pref_stack) free(pref);
}

#else /* !__SIZEOF_INT128__ */

static inline void fe_to_u64(uint64_t out[4], const kng_fe256_t *a) {
    out[0] = ((uint64_t)a->d[1] << 32) | a->d[0];
    out[1] = ((uint64_t)a->d[3] << 32) | a->d[2];
    out[2] = ((uint64_t)a->d[5] << 32) | a->d[4];
    out[3] = ((uint64_t)a->d[7] << 32) | a->d[6];
}

static inline void u64_to_fe(kng_fe256_t *out, const uint64_t a[4]) {
    out->d[0] = (uint32_t)(a[0] & 0xFFFFFFFFULL);
    out->d[1] = (uint32_t)(a[0] >> 32);
    out->d[2] = (uint32_t)(a[1] & 0xFFFFFFFFULL);
    out->d[3] = (uint32_t)(a[1] >> 32);
    out->d[4] = (uint32_t)(a[2] & 0xFFFFFFFFULL);
    out->d[5] = (uint32_t)(a[2] >> 32);
    out->d[6] = (uint32_t)(a[3] & 0xFFFFFFFFULL);
    out->d[7] = (uint32_t)(a[3] >> 32);
}

static inline void mul64x64(uint64_t a, uint64_t b, uint64_t *hi, uint64_t *lo) {
    uint64_t a_lo = (uint32_t)a, a_hi = a >> 32;
    uint64_t b_lo = (uint32_t)b, b_hi = b >> 32;
    uint64_t p00 = a_lo * b_lo;
    uint64_t p01 = a_lo * b_hi;
    uint64_t p10 = a_hi * b_lo;
    uint64_t p11 = a_hi * b_hi;
    uint64_t mid = (p00 >> 32) + (p01 & 0xFFFFFFFFULL) + (p10 & 0xFFFFFFFFULL);
    *lo = (p00 & 0xFFFFFFFFULL) | (mid << 32);
    *hi = p11 + (p01 >> 32) + (p10 >> 32) + (mid >> 32);
}

static inline void fe64_norm(uint64_t r[4]) {
    int ge = 1;
    for (int i = 3; i >= 0; --i) {
        if (r[i] > SECP_P64[i]) { ge = 1; break; }
        if (r[i] < SECP_P64[i]) { ge = 0; break; }
    }
    if (ge) {
        uint64_t borrow = 0;
        for (int i = 0; i < 4; ++i) {
            uint64_t sub = SECP_P64[i] + borrow;
            uint64_t nb = (r[i] < SECP_P64[i]) || (borrow && r[i] == SECP_P64[i]) ? 1ULL : 0ULL;
            r[i] -= sub;
            borrow = nb;
        }
    }
}

static void fe64_reduce512(uint64_t out[4], const uint64_t t[8]) {
    uint64_t r[5] = { t[0], t[1], t[2], t[3], 0 };
    uint64_t carry = 0;

    /* Add t[4..7] * SECP_C64 into r[0..4] */
    for (int i = 0; i < 4; ++i) {
        uint64_t hi = 0, lo = 0;
        mul64x64(t[4 + i], SECP_C64, &hi, &lo);
        uint64_t s1 = r[i] + lo;
        uint64_t c1 = (s1 < r[i]) ? 1ULL : 0ULL;
        uint64_t s2 = s1 + carry;
        uint64_t c2 = (s2 < s1) ? 1ULL : 0ULL;
        r[i] = s2;
        carry = hi + c1 + c2;
    }
    r[4] = carry;

    /* Fold r[4] * SECP_C64 into r[0..3] */
    if (r[4] != 0) {
        uint64_t hi = 0, lo = 0;
        mul64x64(r[4], SECP_C64, &hi, &lo);
        uint64_t s0 = r[0] + lo;
        uint64_t c = (s0 < r[0]) ? 1ULL : 0ULL;
        r[0] = s0;

        uint64_t s1 = r[1] + hi;
        uint64_t c1 = (s1 < r[1]) ? 1ULL : 0ULL;
        uint64_t s1b = s1 + c;
        uint64_t c1b = (s1b < s1) ? 1ULL : 0ULL;
        r[1] = s1b;
        c = c1 + c1b;

        for (int i = 2; i < 4 && c; ++i) {
            r[i] += c;
            c = (r[i] < c) ? 1ULL : 0ULL;
        }
        if (c) {
            /* Wrap again: add SECP_C64 */
            uint64_t w0 = r[0] + SECP_C64;
            uint64_t wc = (w0 < r[0]) ? 1ULL : 0ULL;
            r[0] = w0;
            for (int i = 1; i < 4 && wc; ++i) {
                r[i] += wc;
                wc = (r[i] < wc) ? 1ULL : 0ULL;
            }
        }
    }

    fe64_norm(r);
    out[0] = r[0];
    out[1] = r[1];
    out[2] = r[2];
    out[3] = r[3];
}

void kng_fe_zero(kng_fe256_t *r) {
    memset(r, 0, sizeof(*r));
}

void kng_fe_one(kng_fe256_t *r) {
    memset(r, 0, sizeof(*r));
    r->d[0] = 1u;
}

bool kng_fe_is_zero(const kng_fe256_t *a) {
    uint32_t acc = 0;
    for (int i = 0; i < 8; ++i) acc |= a->d[i];
    return acc == 0u;
}

bool kng_fe_eq(const kng_fe256_t *a, const kng_fe256_t *b) {
    uint32_t diff = 0;
    for (int i = 0; i < 8; ++i) diff |= (a->d[i] ^ b->d[i]);
    return diff == 0u;
}

int kng_fe_cmp(const kng_fe256_t *a, const kng_fe256_t *b) {
    for (int i = 7; i >= 0; --i) {
        if (a->d[i] < b->d[i]) return -1;
        if (a->d[i] > b->d[i]) return 1;
    }
    return 0;
}

void kng_fe_add(kng_fe256_t *r, const kng_fe256_t *a, const kng_fe256_t *b) {
    uint64_t x[4], y[4], z[4];
    fe_to_u64(x, a);
    fe_to_u64(y, b);
    uint64_t c = 0;
    for (int i = 0; i < 4; ++i) {
        uint64_t s1 = x[i] + y[i];
        uint64_t c1 = (s1 < x[i]) ? 1ULL : 0ULL;
        uint64_t s2 = s1 + c;
        uint64_t c2 = (s2 < s1) ? 1ULL : 0ULL;
        z[i] = s2;
        c = c1 + c2;
    }
    if (c) {
        uint64_t s0 = z[0] + SECP_C64;
        uint64_t wc = (s0 < z[0]) ? 1ULL : 0ULL;
        z[0] = s0;
        for (int i = 1; i < 4 && wc; ++i) {
            z[i] += wc;
            wc = (z[i] < wc) ? 1ULL : 0ULL;
        }
    }
    fe64_norm(z);
    u64_to_fe(r, z);
}

void kng_fe_sub(kng_fe256_t *r, const kng_fe256_t *a, const kng_fe256_t *b) {
    uint64_t x[4], y[4], z[4];
    fe_to_u64(x, a);
    fe_to_u64(y, b);
    uint64_t borrow = 0;
    for (int i = 0; i < 4; ++i) {
        uint64_t sub = y[i] + borrow;
        uint64_t nb = (x[i] < y[i]) || (borrow && x[i] == y[i]) ? 1ULL : 0ULL;
        z[i] = x[i] - sub;
        borrow = nb;
    }
    if (borrow) {
        /* Add p = 2^256 - SECP_C64 (equivalently subtract SECP_C64) */
        uint64_t nb = (z[0] < SECP_C64) ? 1ULL : 0ULL;
        z[0] -= SECP_C64;
        for (int i = 1; i < 4 && nb; ++i) {
            uint64_t prev = z[i];
            z[i] -= nb;
            nb = (prev == 0ULL) ? 1ULL : 0ULL;
        }
    }
    fe64_norm(z);
    u64_to_fe(r, z);
}

void kng_fe_neg(kng_fe256_t *r, const kng_fe256_t *a) {
    if (kng_fe_is_zero(a)) {
        kng_fe_zero(r);
        return;
    }
    kng_fe256_t p;
    memcpy(p.d, SECP_P32, sizeof(SECP_P32));
    kng_fe_sub(r, &p, a);
}

void kng_fe_mul(kng_fe256_t *r, const kng_fe256_t *a, const kng_fe256_t *b) {
    uint64_t x[4], y[4], t[8] = {0};
    fe_to_u64(x, a);
    fe_to_u64(y, b);
    for (int i = 0; i < 4; ++i) {
        uint64_t carry = 0;
        for (int j = 0; j < 4; ++j) {
            uint64_t hi = 0, lo = 0;
            mul64x64(x[i], y[j], &hi, &lo);
            uint64_t s1 = t[i + j] + lo;
            uint64_t c1 = (s1 < t[i + j]) ? 1ULL : 0ULL;
            uint64_t s2 = s1 + carry;
            uint64_t c2 = (s2 < s1) ? 1ULL : 0ULL;
            t[i + j] = s2;
            carry = hi + c1 + c2;
        }
        t[i + 4] += carry;
    }
    uint64_t z[4];
    fe64_reduce512(z, t);
    u64_to_fe(r, z);
}

void kng_fe_sqr(kng_fe256_t *r, const kng_fe256_t *a) {
    kng_fe_mul(r, a, a);
}

static void fe_sqr_n(kng_fe256_t *r, const kng_fe256_t *a, int n) {
    kng_fe256_t t = *a;
    for (int i = 0; i < n; ++i) {
        kng_fe_sqr(&t, &t);
    }
    *r = t;
}

/* Exact Fermat inversion a^(p-2) mod p using standard optimal secp256k1 addition chain */
void kng_fe_inv(kng_fe256_t *r, const kng_fe256_t *a) {
    if (kng_fe_is_zero(a)) {
        kng_fe_zero(r);
        return;
    }
    kng_fe256_t x2, x3, x6, x9, x11, x22, x44, x88, x176, x220, x223, t1;

    kng_fe_sqr(&x2, a);
    kng_fe_mul(&x2, &x2, a);            /* 2^2 - 1 */

    kng_fe_sqr(&x3, &x2);
    kng_fe_mul(&x3, &x3, a);            /* 2^3 - 1 */

    fe_sqr_n(&x6, &x3, 3);
    kng_fe_mul(&x6, &x6, &x3);          /* 2^6 - 1 */

    fe_sqr_n(&x9, &x6, 3);
    kng_fe_mul(&x9, &x9, &x3);          /* 2^9 - 1 */

    fe_sqr_n(&x11, &x9, 2);
    kng_fe_mul(&x11, &x11, &x2);        /* 2^11 - 1 */

    fe_sqr_n(&x22, &x11, 11);
    kng_fe_mul(&x22, &x22, &x11);       /* 2^22 - 1 */

    fe_sqr_n(&x44, &x22, 22);
    kng_fe_mul(&x44, &x44, &x22);       /* 2^44 - 1 */

    fe_sqr_n(&x88, &x44, 44);
    kng_fe_mul(&x88, &x88, &x44);       /* 2^88 - 1 */

    fe_sqr_n(&x176, &x88, 88);
    kng_fe_mul(&x176, &x176, &x88);     /* 2^176 - 1 */

    fe_sqr_n(&x220, &x176, 44);
    kng_fe_mul(&x220, &x220, &x44);     /* 2^220 - 1 */

    fe_sqr_n(&x223, &x220, 3);
    kng_fe_mul(&x223, &x223, &x3);      /* 2^223 - 1 */

    /* Final tail: p - 2 = (2^223 - 1)*2^33 + 0x1FFFFFC2D */
    fe_sqr_n(&t1, &x223, 23);
    kng_fe_mul(&t1, &t1, &x22);
    fe_sqr_n(&t1, &t1, 5);
    kng_fe_mul(&t1, &t1, a);
    fe_sqr_n(&t1, &t1, 3);
    kng_fe_mul(&t1, &t1, &x2);
    fe_sqr_n(&t1, &t1, 2);
    kng_fe_mul(r, &t1, a);
}

/* Exact square root mod p: y = rhs^((p+1)/4) mod p */
static void fe_sqrt(kng_fe256_t *r, const kng_fe256_t *a) {
    /* (p + 1) / 4 = 0x3FFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFBFFFFF0C */
    static const uint32_t EXP[8] = {
        0xBFFFFF0Cu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu,
        0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0x3FFFFFFFu
    };
    kng_fe256_t res, base = *a;
    kng_fe_one(&res);
    for (int w = 0; w < 8; ++w) {
        uint32_t bits = EXP[w];
        for (int b = 0; b < 32; ++b) {
            if (bits & (1u << b)) {
                kng_fe_mul(&res, &res, &base);
            }
            kng_fe_sqr(&base, &base);
        }
    }
    *r = res;
}

void kng_fe_batch_inv(kng_fe256_t *out, const kng_fe256_t *in, size_t n) {
    if (n == 0) return;
    kng_fe256_t *pref = (kng_fe256_t *)malloc(n * sizeof(kng_fe256_t));
    if (!pref) {
        for (size_t i = 0; i < n; ++i) kng_fe_inv(&out[i], &in[i]);
        return;
    }
    kng_fe256_t acc;
    kng_fe_one(&acc);
    for (size_t i = 0; i < n; ++i) {
        pref[i] = acc;
        if (!kng_fe_is_zero(&in[i])) {
            kng_fe_mul(&acc, &acc, &in[i]);
        }
    }
    kng_fe256_t inv_acc;
    kng_fe_inv(&inv_acc, &acc);
    for (size_t k = n; k > 0; --k) {
        size_t i = k - 1;
        if (kng_fe_is_zero(&in[i])) {
            kng_fe_zero(&out[i]);
        } else {
            kng_fe_mul(&out[i], &inv_acc, &pref[i]);
            kng_fe_mul(&inv_acc, &inv_acc, &in[i]);
        }
    }
    free(pref);
}
#endif

static int hex_val(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

bool kng_fe_from_hex(kng_fe256_t *out, const char *hex) {
    if (!hex) return false;
    if (hex[0] == '0' && (hex[1] == 'x' || hex[1] == 'X')) hex += 2;
    size_t len = strlen(hex);
    if (len == 0 || len > 64) return false;
    kng_fe_zero(out);
    for (size_t i = 0; i < len; ++i) {
        int v = hex_val(hex[len - 1 - i]);
        if (v < 0) return false;
        size_t word = i / 8;
        size_t shift = (i % 8) * 4;
        out->d[word] |= ((uint32_t)v << shift);
    }
    return true;
}

void kng_fe_to_hex(char out65[65], const kng_fe256_t *a) {
    static const char HEX[] = "0123456789abcdef";
    for (int i = 7; i >= 0; --i) {
        uint32_t w = a->d[i];
        int base = (7 - i) * 8;
        for (int j = 7; j >= 0; --j) {
            out65[base + (7 - j)] = HEX[(w >> (j * 4)) & 0xFu];
        }
    }
    out65[64] = '\0';
}

/* ==================== 128-bit & 192-bit Scalars ==================== */

void kng_u128_add(kng_u128_t *r, const kng_u128_t *a, const kng_u128_t *b) {
    uint64_t carry = 0;
    for (int i = 0; i < 4; ++i) {
        uint64_t s = (uint64_t)a->w[i] + (uint64_t)b->w[i] + carry;
        r->w[i] = (uint32_t)s;
        carry = s >> 32;
    }
}

void kng_u128_neg(kng_u128_t *r, const kng_u128_t *a) {
    uint64_t carry = 1;
    for (int i = 0; i < 4; ++i) {
        uint64_t s = (uint64_t)(~a->w[i]) + carry;
        r->w[i] = (uint32_t)s;
        carry = s >> 32;
    }
}

void kng_s192_zero(kng_s192_t *r) {
    memset(r, 0, sizeof(*r));
}

bool kng_s192_is_neg(const kng_s192_t *a) {
    return (a->w[5] & 0x80000000u) != 0u;
}

bool kng_s192_is_zero(const kng_s192_t *a) {
    return (a->w[0] | a->w[1] | a->w[2] | a->w[3] | a->w[4] | a->w[5]) == 0u;
}

void kng_s192_neg(kng_s192_t *r, const kng_s192_t *a) {
    uint64_t carry = 1;
    for (int i = 0; i < 6; ++i) {
        uint64_t s = (uint64_t)(~a->w[i]) + carry;
        r->w[i] = (uint32_t)s;
        carry = s >> 32;
    }
}

void kng_s192_add(kng_s192_t *r, const kng_s192_t *a, const kng_s192_t *b) {
    uint64_t carry = 0;
    for (int i = 0; i < 6; ++i) {
        uint64_t s = (uint64_t)a->w[i] + (uint64_t)b->w[i] + carry;
        r->w[i] = (uint32_t)s;
        carry = s >> 32;
    }
}

void kng_s192_mul_u32(kng_s192_t *r, const kng_s192_t *a, uint32_t m) {
    uint64_t carry = 0;
    for (int i = 0; i < 6; ++i) {
        uint64_t p = (uint64_t)a->w[i] * (uint64_t)m + carry;
        r->w[i] = (uint32_t)p;
        carry = p >> 32;
    }
}

void kng_s192_reconstruct(
    kng_s192_t *out,
    const kng_s192_t *s0,
    uint32_t eps_neg,
    const kng_u128_t *dl,
    uint32_t L
) {
    kng_s192_t base = *s0;
    if (eps_neg != 0u) {
        kng_s192_neg(&base, s0);
    }
    uint32_t sign_ext = (dl->w[3] & 0x80000000u) ? 0xFFFFFFFFu : 0u;
    kng_s192_t dl192 = {{ dl->w[0], dl->w[1], dl->w[2], dl->w[3], sign_ext, sign_ext }};
    kng_s192_t prod;
    kng_s192_mul_u32(&prod, &dl192, L);
    kng_s192_add(out, &base, &prod);
}

void kng_s192_to_signed_hex(char out64[64], const kng_s192_t *s) {
    static const char HEX[] = "0123456789abcdef";
    bool neg = kng_s192_is_neg(s);
    kng_s192_t mag = *s;
    if (neg) kng_s192_neg(&mag, s);

    char tmp[64];
    int pos = 0;
    int started = 0;
    for (int i = 5; i >= 0; --i) {
        uint32_t w = mag.w[i];
        for (int j = 7; j >= 0; --j) {
            uint32_t nib = (w >> (j * 4)) & 0xFu;
            if (nib != 0 || started) {
                tmp[pos++] = HEX[nib];
                started = 1;
            }
        }
    }
    if (!started) {
        out64[0] = '0';
        out64[1] = '\0';
        return;
    }
    int o = 0;
    if (neg) out64[o++] = '-';
    memcpy(out64 + o, tmp, (size_t)pos);
    out64[o + pos] = '\0';
}

bool kng_s192_from_signed_hex(kng_s192_t *out, const char *hex) {
    if (!hex || !hex[0]) return false;
    bool neg = false;
    if (hex[0] == '-') { neg = true; hex++; }
    if (hex[0] == '0' && (hex[1] == 'x' || hex[1] == 'X')) hex += 2;
    size_t len = strlen(hex);
    if (len == 0 || len > 48) return false;
    kng_s192_t mag;
    kng_s192_zero(&mag);
    for (size_t i = 0; i < len; ++i) {
        int v = hex_val(hex[len - 1 - i]);
        if (v < 0) return false;
        size_t word = i / 8;
        size_t shift = (i % 8) * 4;
        mag.w[word] |= ((uint32_t)v << shift);
    }
    if (neg) kng_s192_neg(out, &mag);
    else *out = mag;
    return true;
}

/* ==================== secp256k1 Elliptic Curve Group Ops ==================== */

void kng_secp_gen_g(kng_affine_t *g) {
    g->x = SECP_GX;
    g->y = SECP_GY;
    g->inf = 0u;
}

void kng_jac_double(kng_jac_t *r, const kng_jac_t *p) {
#if defined(__SIZEOF_INT128__)
    kng_jac64_t jp = { fe64_from_fe256(&p->x), fe64_from_fe256(&p->y), fe64_from_fe256(&p->z), p->inf };
    kng_jac64_t jr;
    fe64_jac_double_t(&jr, &jp);
    fe64_to_fe256(&r->x, jr.x);
    fe64_to_fe256(&r->y, jr.y);
    fe64_to_fe256(&r->z, jr.z);
    r->inf = jr.inf;
#else
    if (p->inf || kng_fe_is_zero(&p->y)) {
        kng_fe_zero(&r->x);
        kng_fe_zero(&r->y);
        kng_fe_one(&r->z);
        r->inf = 1u;
        return;
    }
    kng_fe256_t xx, yy, yyyy, s, m, t, rx, ry, rz;
    kng_fe_sqr(&xx, &p->x);
    kng_fe_sqr(&yy, &p->y);
    kng_fe_sqr(&yyyy, &yy);

    /* s = 4 * x * yy */
    kng_fe_mul(&t, &p->x, &yy);
    kng_fe_add(&s, &t, &t);
    kng_fe_add(&s, &s, &s);

    /* m = 3 * xx */
    kng_fe_add(&m, &xx, &xx);
    kng_fe_add(&m, &m, &xx);

    /* rx = m^2 - 2*s */
    kng_fe_sqr(&rx, &m);
    kng_fe_sub(&rx, &rx, &s);
    kng_fe_sub(&rx, &rx, &s);

    /* ry = m*(s - rx) - 8*yyyy */
    kng_fe_sub(&t, &s, &rx);
    kng_fe_mul(&ry, &m, &t);
    kng_fe_add(&t, &yyyy, &yyyy);
    kng_fe_add(&t, &t, &t);
    kng_fe_add(&t, &t, &t);
    kng_fe_sub(&ry, &ry, &t);

    /* rz = 2 * y * z */
    kng_fe_mul(&rz, &p->y, &p->z);
    kng_fe_add(&rz, &rz, &rz);

    r->x = rx;
    r->y = ry;
    r->z = rz;
    r->inf = 0u;
#endif
}

void kng_jac_madd(kng_jac_t *r, const kng_jac_t *p, const kng_affine_t *q) {
#if defined(__SIZEOF_INT128__)
    kng_jac64_t jp = { fe64_from_fe256(&p->x), fe64_from_fe256(&p->y), fe64_from_fe256(&p->z), p->inf };
    kng_jac64_t jr;
    fe64_jac_madd_t(&jr, &jp, fe64_from_fe256(&q->x), fe64_from_fe256(&q->y), q->inf);
    fe64_to_fe256(&r->x, jr.x);
    fe64_to_fe256(&r->y, jr.y);
    fe64_to_fe256(&r->z, jr.z);
    r->inf = jr.inf;
#else
    if (q->inf) {
        *r = *p;
        return;
    }
    if (p->inf) {
        r->x = q->x;
        r->y = q->y;
        kng_fe_one(&r->z);
        r->inf = 0u;
        return;
    }
    kng_fe256_t z1z1, u2, s2, h, rr, hh, hhh, v, rx, ry, rz, t;
    kng_fe_sqr(&z1z1, &p->z);
    kng_fe_mul(&u2, &q->x, &z1z1);
    kng_fe_mul(&s2, &q->y, &p->z);
    kng_fe_mul(&s2, &s2, &z1z1);
    kng_fe_sub(&h, &u2, &p->x);
    kng_fe_sub(&rr, &s2, &p->y);

    if (kng_fe_is_zero(&h)) {
        if (kng_fe_is_zero(&rr)) {
            kng_jac_double(r, p);
        } else {
            kng_fe_zero(&r->x);
            kng_fe_zero(&r->y);
            kng_fe_one(&r->z);
            r->inf = 1u;
        }
        return;
    }

    kng_fe_sqr(&hh, &h);
    kng_fe_mul(&hhh, &h, &hh);
    kng_fe_mul(&v, &p->x, &hh);

    kng_fe_sqr(&rx, &rr);
    kng_fe_sub(&rx, &rx, &hhh);
    kng_fe_sub(&rx, &rx, &v);
    kng_fe_sub(&rx, &rx, &v);

    kng_fe_sub(&t, &v, &rx);
    kng_fe_mul(&ry, &rr, &t);
    kng_fe_mul(&t, &p->y, &hhh);
    kng_fe_sub(&ry, &ry, &t);

    kng_fe_mul(&rz, &p->z, &h);

    r->x = rx;
    r->y = ry;
    r->z = rz;
    r->inf = 0u;
#endif
}

void kng_affine_add(kng_affine_t *r, const kng_affine_t *a, const kng_affine_t *b) {
    if (a->inf) { *r = *b; return; }
    if (b->inf) { *r = *a; return; }
#if defined(__SIZEOF_INT128__)
    kng_fe64_t ax = fe64_from_fe256(&a->x), ay = fe64_from_fe256(&a->y);
    kng_fe64_t bx = fe64_from_fe256(&b->x), by = fe64_from_fe256(&b->y);
    if (kng_fe_eq(&a->x, &b->x)) {
        kng_fe64_t ys = fe64_add_t(ay, by);
        if (fe64_is_zero(ys)) {
            kng_fe_zero(&r->x);
            kng_fe_zero(&r->y);
            r->inf = 1u;
            return;
        }
        kng_jac64_t jp = { ax, ay, fe64_one(), 0u }, jr;
        fe64_jac_double_t(&jr, &jp);
        kng_fe64_t zi = fe64_inv_t(jr.z);
        kng_fe64_t z2 = fe64_sqr_t(zi);
        kng_fe64_t z3 = fe64_mul_t(z2, zi);
        fe64_to_fe256(&r->x, fe64_mul_t(jr.x, z2));
        fe64_to_fe256(&r->y, fe64_mul_t(jr.y, z3));
        r->inf = 0u;
        return;
    }
    kng_fe64_t dx = fe64_sub_t(bx, ax);
    kng_fe64_t dy = fe64_sub_t(by, ay);
    kng_fe64_t inv = fe64_inv_t(dx);
    kng_fe64_t lam = fe64_mul_t(dy, inv);
    kng_fe64_t x3 = fe64_sub_t(fe64_sub_t(fe64_sqr_t(lam), ax), bx);
    kng_fe64_t y3 = fe64_sub_t(fe64_mul_t(lam, fe64_sub_t(ax, x3)), ay);
    fe64_to_fe256(&r->x, x3);
    fe64_to_fe256(&r->y, y3);
    r->inf = 0u;
#else
    if (kng_fe_eq(&a->x, &b->x)) {
        kng_fe256_t ys;
        kng_fe_add(&ys, &a->y, &b->y);
        if (kng_fe_is_zero(&ys)) {
            kng_fe_zero(&r->x);
            kng_fe_zero(&r->y);
            r->inf = 1u;
            return;
        }
        kng_jac_t jp = { a->x, a->y, {{1,0,0,0,0,0,0,0}}, 0u }, jr;
        kng_jac_double(&jr, &jp);
        kng_batch_jac_to_affine(r, &jr, 1);
        return;
    }
    kng_fe256_t dx, dy, inv, lam, x3, y3, t;
    kng_fe_sub(&dx, &b->x, &a->x);
    kng_fe_sub(&dy, &b->y, &a->y);
    kng_fe_inv(&inv, &dx);
    kng_fe_mul(&lam, &dy, &inv);
    kng_fe_sqr(&x3, &lam);
    kng_fe_sub(&x3, &x3, &a->x);
    kng_fe_sub(&x3, &x3, &b->x);
    kng_fe_sub(&t, &a->x, &x3);
    kng_fe_mul(&y3, &lam, &t);
    kng_fe_sub(&y3, &y3, &a->y);
    r->x = x3;
    r->y = y3;
    r->inf = 0u;
#endif
}

void kng_batch_jac_to_affine(kng_affine_t *out, const kng_jac_t *in, size_t n) {
    if (n == 0) return;
#if defined(__SIZEOF_INT128__)
    if (n == 1u) {
        if (in[0].inf || kng_fe_is_zero(&in[0].z)) {
            kng_fe_zero(&out[0].x);
            kng_fe_zero(&out[0].y);
            out[0].inf = 1u;
        } else {
            kng_fe64_t zi = fe64_inv_t(fe64_from_fe256(&in[0].z));
            kng_fe64_t z2 = fe64_sqr_t(zi);
            kng_fe64_t z3 = fe64_mul_t(z2, zi);
            fe64_to_fe256(&out[0].x, fe64_mul_t(fe64_from_fe256(&in[0].x), z2));
            fe64_to_fe256(&out[0].y, fe64_mul_t(fe64_from_fe256(&in[0].y), z3));
            out[0].inf = 0u;
        }
        return;
    }
    kng_fe64_t pref_stack[256];
    kng_fe64_t *pref = (n <= 256u) ? pref_stack : (kng_fe64_t *)malloc(n * sizeof(kng_fe64_t));
    if (!pref) {
        for (size_t i = 0; i < n; ++i) {
            kng_batch_jac_to_affine(&out[i], &in[i], 1u);
        }
        return;
    }
    kng_fe64_t acc = fe64_one();
    for (size_t i = 0; i < n; ++i) {
        pref[i] = acc;
        if (!in[i].inf) {
            kng_fe64_t zi = fe64_from_fe256(&in[i].z);
            if (!fe64_is_zero(zi)) {
                acc = fe64_mul_t(acc, zi);
            }
        }
    }
    kng_fe64_t inv_acc = fe64_inv_t(acc);
    for (size_t k = n; k > 0; --k) {
        size_t i = k - 1;
        kng_fe64_t zi = in[i].inf ? fe64_zero() : fe64_from_fe256(&in[i].z);
        if (in[i].inf || fe64_is_zero(zi)) {
            kng_fe_zero(&out[i].x);
            kng_fe_zero(&out[i].y);
            out[i].inf = 1u;
        } else {
            kng_fe64_t inv_i = fe64_mul_t(inv_acc, pref[i]);
            inv_acc = fe64_mul_t(inv_acc, zi);
            kng_fe64_t z2 = fe64_sqr_t(inv_i);
            kng_fe64_t z3 = fe64_mul_t(z2, inv_i);
            fe64_to_fe256(&out[i].x, fe64_mul_t(fe64_from_fe256(&in[i].x), z2));
            fe64_to_fe256(&out[i].y, fe64_mul_t(fe64_from_fe256(&in[i].y), z3));
            out[i].inf = 0u;
        }
    }
    if (pref != pref_stack) free(pref);
#else
    kng_fe256_t *zs   = (kng_fe256_t *)malloc(n * sizeof(kng_fe256_t));
    kng_fe256_t *invs = (kng_fe256_t *)malloc(n * sizeof(kng_fe256_t));
    if (!zs || !invs) {
        free(zs);
        free(invs);
        for (size_t i = 0; i < n; ++i) {
            if (in[i].inf || kng_fe_is_zero(&in[i].z)) {
                kng_fe_zero(&out[i].x);
                kng_fe_zero(&out[i].y);
                out[i].inf = 1u;
            } else {
                kng_fe256_t zi, z2, z3;
                kng_fe_inv(&zi, &in[i].z);
                kng_fe_sqr(&z2, &zi);
                kng_fe_mul(&z3, &z2, &zi);
                kng_fe_mul(&out[i].x, &in[i].x, &z2);
                kng_fe_mul(&out[i].y, &in[i].y, &z3);
                out[i].inf = 0u;
            }
        }
        return;
    }
    for (size_t i = 0; i < n; ++i) {
        if (in[i].inf) kng_fe_zero(&zs[i]);
        else zs[i] = in[i].z;
    }
    kng_fe_batch_inv(invs, zs, n);
    for (size_t i = 0; i < n; ++i) {
        if (in[i].inf || kng_fe_is_zero(&invs[i])) {
            kng_fe_zero(&out[i].x);
            kng_fe_zero(&out[i].y);
            out[i].inf = 1u;
        } else {
            kng_fe256_t z2, z3;
            kng_fe_sqr(&z2, &invs[i]);
            kng_fe_mul(&z3, &z2, &invs[i]);
            kng_fe_mul(&out[i].x, &in[i].x, &z2);
            kng_fe_mul(&out[i].y, &in[i].y, &z3);
            out[i].inf = 0u;
        }
    }
    free(zs);
    free(invs);
#endif
}

static void scalar_mul_words(
    kng_affine_t *out,
    const uint32_t *words,
    int n_words,
    const kng_affine_t *base
) {
    if (base->inf) {
        kng_fe_zero(&out->x);
        kng_fe_zero(&out->y);
        out->inf = 1u;
        return;
    }
#if defined(__SIZEOF_INT128__)
    kng_fe64_t bx = fe64_from_fe256(&base->x);
    kng_fe64_t by = fe64_from_fe256(&base->y);
    kng_jac64_t wjac[16];
    kng_fe64_t wx_aff[16], wy_aff[16], pref[16];
    wjac[0].x = fe64_zero(); wjac[0].y = fe64_zero(); wjac[0].z = fe64_one(); wjac[0].inf = 1u;
    wjac[1].x = bx; wjac[1].y = by; wjac[1].z = fe64_one(); wjac[1].inf = 0u;
    for (int i = 2; i < 16; ++i) {
        fe64_jac_madd_t(&wjac[i], &wjac[i - 1], bx, by, 0u);
    }
    kng_fe64_t bacc = fe64_one();
    for (int i = 0; i < 16; ++i) {
        pref[i] = bacc;
        if (!wjac[i].inf && !fe64_is_zero(wjac[i].z)) bacc = fe64_mul_t(bacc, wjac[i].z);
    }
    kng_fe64_t binv = fe64_inv_t(bacc);
    uint32_t winf[16];
    for (int i = 15; i >= 0; --i) {
        if (wjac[i].inf || fe64_is_zero(wjac[i].z)) {
            wx_aff[i] = fe64_zero();
            wy_aff[i] = fe64_zero();
            winf[i] = 1u;
        } else {
            kng_fe64_t zi = fe64_mul_t(binv, pref[i]);
            binv = fe64_mul_t(binv, wjac[i].z);
            kng_fe64_t z2 = fe64_sqr_t(zi);
            kng_fe64_t z3 = fe64_mul_t(z2, zi);
            wx_aff[i] = fe64_mul_t(wjac[i].x, z2);
            wy_aff[i] = fe64_mul_t(wjac[i].y, z3);
            winf[i] = 0u;
        }
    }

    kng_jac64_t acc = { fe64_zero(), fe64_zero(), fe64_one(), 1u };
    for (int w = n_words - 1; w >= 0; --w) {
        uint32_t val = words[w];
        for (int nib_idx = 7; nib_idx >= 0; --nib_idx) {
            if (!acc.inf) {
                fe64_jac_double_t(&acc, &acc);
                fe64_jac_double_t(&acc, &acc);
                fe64_jac_double_t(&acc, &acc);
                fe64_jac_double_t(&acc, &acc);
            }
            uint32_t nib = (val >> (nib_idx * 4)) & 0xFu;
            if (nib != 0u) {
                fe64_jac_madd_t(&acc, &acc, wx_aff[nib], wy_aff[nib], winf[nib]);
            }
        }
    }
    if (acc.inf || fe64_is_zero(acc.z)) {
        kng_fe_zero(&out->x);
        kng_fe_zero(&out->y);
        out->inf = 1u;
    } else {
        kng_fe64_t zi = fe64_inv_t(acc.z);
        kng_fe64_t z2 = fe64_sqr_t(zi);
        kng_fe64_t z3 = fe64_mul_t(z2, zi);
        fe64_to_fe256(&out->x, fe64_mul_t(acc.x, z2));
        fe64_to_fe256(&out->y, fe64_mul_t(acc.y, z3));
        out->inf = 0u;
    }
#else
    /* 4-bit windowed precomputation */
    kng_jac_t wjac[16];
    kng_affine_t waff[16];
    kng_fe_zero(&wjac[0].x); kng_fe_zero(&wjac[0].y); kng_fe_one(&wjac[0].z); wjac[0].inf = 1u;
    wjac[1].x = base->x; wjac[1].y = base->y; kng_fe_one(&wjac[1].z); wjac[1].inf = 0u;
    for (int i = 2; i < 16; ++i) {
        kng_jac_madd(&wjac[i], &wjac[i - 1], base);
    }
    kng_batch_jac_to_affine(waff, wjac, 16);

    kng_jac_t acc;
    kng_fe_zero(&acc.x); kng_fe_zero(&acc.y); kng_fe_one(&acc.z); acc.inf = 1u;

    for (int w = n_words - 1; w >= 0; --w) {
        uint32_t val = words[w];
        for (int nib_idx = 7; nib_idx >= 0; --nib_idx) {
            if (!acc.inf) {
                kng_jac_double(&acc, &acc);
                kng_jac_double(&acc, &acc);
                kng_jac_double(&acc, &acc);
                kng_jac_double(&acc, &acc);
            }
            uint32_t nib = (val >> (nib_idx * 4)) & 0xFu;
            if (nib != 0u) {
                kng_jac_madd(&acc, &acc, &waff[nib]);
            }
        }
    }
    kng_batch_jac_to_affine(out, &acc, 1);
#endif
}

void kng_scalar_mul_u256(kng_affine_t *out, const kng_fe256_t *k, const kng_affine_t *base) {
    scalar_mul_words(out, k->d, 8, base);
}

void kng_scalar_mul_s192(kng_affine_t *out, const kng_s192_t *s, const kng_affine_t *base) {
    if (kng_s192_is_zero(s)) {
        kng_fe_zero(&out->x);
        kng_fe_zero(&out->y);
        out->inf = 1u;
        return;
    }
    bool neg = kng_s192_is_neg(s);
    kng_s192_t mag = *s;
    if (neg) kng_s192_neg(&mag, s);
    scalar_mul_words(out, mag.w, 6, base);
    if (neg && !out->inf) {
        kng_fe_neg(&out->y, &out->y);
    }
}

bool kng_decompress_pubkey(kng_affine_t *out, const char *compressed_hex) {
    if (!compressed_hex || strlen(compressed_hex) != 66) return false;
    if (compressed_hex[0] != '0' || (compressed_hex[1] != '2' && compressed_hex[1] != '3')) {
        return false;
    }
    bool want_odd = (compressed_hex[1] == '3');
    kng_fe256_t x;
    if (!kng_fe_from_hex(&x, compressed_hex + 2)) return false;

    /* Check x < p */
    kng_fe256_t p;
    memcpy(p.d, SECP_P32, sizeof(SECP_P32));
    if (kng_fe_cmp(&x, &p) >= 0) return false;

    kng_fe256_t x2, x3, rhs, y, y2, seven;
    kng_fe_zero(&seven);
    seven.d[0] = 7u;
    kng_fe_sqr(&x2, &x);
    kng_fe_mul(&x3, &x2, &x);
    kng_fe_add(&rhs, &x3, &seven);
    fe_sqrt(&y, &rhs);

    /* Verify y^2 == rhs */
    kng_fe_sqr(&y2, &y);
    if (!kng_fe_eq(&y2, &rhs)) return false;

    if (((y.d[0] & 1u) != 0u) != want_odd) {
        kng_fe_neg(&y, &y);
    }
    out->x = x;
    out->y = y;
    out->inf = 0u;
    return true;
}

bool kng_build_species_points(kng_affine_t out_sp[4], const char *pubkey_hex, uint32_t bit_width) {
    if (bit_width < 4u || bit_width > 250u) return false;
    kng_affine_t q, g, mid_pt, neg_mid, q0, q3, q9;
    if (!kng_decompress_pubkey(&q, pubkey_hex)) return false;
    kng_secp_gen_g(&g);

    /* midpoint = 3 * 2^(bit_width - 2) = 2^(bit_width - 1) + 2^(bit_width - 2) */
    kng_fe256_t mid_k;
    kng_fe_zero(&mid_k);
    uint32_t b1 = bit_width - 2u;
    uint32_t b2 = bit_width - 1u;
    mid_k.d[b1 / 32u] |= (1u << (b1 % 32u));
    mid_k.d[b2 / 32u] |= (1u << (b2 % 32u));

    kng_scalar_mul_u256(&mid_pt, &mid_k, &g);
    neg_mid = mid_pt;
    if (!neg_mid.inf) kng_fe_neg(&neg_mid.y, &neg_mid.y);

    kng_affine_add(&q0, &q, &neg_mid);

    kng_fe256_t k3, k9;
    kng_fe_zero(&k3); k3.d[0] = 3u;
    kng_fe_zero(&k9); k9.d[0] = 9u;
    kng_scalar_mul_u256(&q3, &k3, &q0);
    kng_scalar_mul_u256(&q9, &k9, &q0);

    kng_fe_zero(&out_sp[0].x);
    kng_fe_zero(&out_sp[0].y);
    out_sp[0].inf = 1u;
    out_sp[1] = q0;
    out_sp[2] = q3;
    out_sp[3] = q9;
    return !q0.inf && !q3.inf && !q9.inf;
}

bool kng_build_species_points_from_blinded(kng_affine_t out_sp[4], const char blinded_hex[3][68]) {
    if (!out_sp || !blinded_hex) return false;
    kng_fe_zero(&out_sp[0].x);
    kng_fe_zero(&out_sp[0].y);
    out_sp[0].inf = 1u;
    for (int i = 0; i < 3; ++i) {
        kng_affine_t pt;
        if (!kng_decompress_pubkey(&pt, blinded_hex[i]) || pt.inf) {
            return false;
        }
        out_sp[i + 1] = pt;
    }
    return true;
}

bool kng_verify_dp_invariant(
    const kng_affine_t species_pts[4],
    const kng_fe256_t *x,
    const kng_s192_t *s,
    int32_t a_cur
) {
    kng_affine_t g, s_pt, a_pt, comb;
    kng_secp_gen_g(&g);
    kng_scalar_mul_s192(&s_pt, s, &g);

    if (a_cur == 0) {
        return !s_pt.inf && kng_fe_eq(&s_pt.x, x);
    }
    int32_t abs_a = (a_cur < 0) ? -a_cur : a_cur;
    int idx = 0;
    if (abs_a == 1) idx = 1;
    else if (abs_a == 3) idx = 2;
    else if (abs_a == 9) idx = 3;
    else return false;

    a_pt = species_pts[idx];
    if (a_cur < 0 && !a_pt.inf) {
        kng_fe_neg(&a_pt.y, &a_pt.y);
    }
    kng_affine_add(&comb, &a_pt, &s_pt);
    return !comb.inf && kng_fe_eq(&comb.x, x);
}

/* ==================== p140-v4 Wormhole V2 Reference & Invariant Helpers ==================== */

void kng_wh_load_jump(
    const uint32_t *lut,
    uint32_t j,
    kng_fe256_t *out_jx,
    kng_fe256_t *out_jy,
    kng_u128_t *out_jm
) {
    size_t x_off = 0u, y_off = 4096u, m_off = 8192u;
    uint32_t idx = j;
    if (j >= KNG_HOT_JUMP_TOT) {
        idx   = (j - KNG_HOT_JUMP_TOT) & (KNG_BRENT_COUNT - 1u);
        x_off = 11520u;
        y_off = 11776u;
        m_off = 12032u;
    } else if (j >= KNG_JUMP_COUNT) {
        idx   = (j - KNG_JUMP_COUNT) & (KNG_ESCAPE_COUNT - 1u);
        x_off = 10240u;
        y_off = 10752u;
        m_off = 11264u;
    } else {
        idx = j & (KNG_JUMP_COUNT - 1u);
    }
    if (out_jx) memcpy(out_jx->d, lut + x_off + (size_t)idx * 8u, 32);
    if (out_jy) memcpy(out_jy->d, lut + y_off + (size_t)idx * 8u, 32);
    if (out_jm) memcpy(out_jm->w, lut + m_off + (size_t)idx * 4u, 16);
}

bool kng_wh_bootstrap_affine(
    const uint32_t *lut,
    const kng_fe256_t *x_in,
    const kng_fe256_t *y_in,
    kng_fe256_t *out_wx,
    kng_fe256_t *out_wlam,
    uint32_t *out_eps_neg,
    uint32_t *out_i_cur,
    uint32_t *out_j_next
) {
    if (kng_fe_is_zero(y_in)) return false;
    kng_fe256_t y_pos = *y_in;
    uint32_t eps_neg = kng_fe_le_half_p(&y_pos) ? 0u : 1u;
    if (eps_neg != 0u) kng_fe_neg(&y_pos, &y_pos);

    kng_fe256_t jx0, jy0;
    kng_wh_load_jump(lut, 0u, &jx0, &jy0, NULL);
    uint32_t i_cur = kng_fe_eq(x_in, &jx0) ? 1u : 0u;
    if (i_cur != 0u) {
        kng_wh_load_jump(lut, 1u, &jx0, &jy0, NULL);
        if (kng_fe_eq(x_in, &jx0)) return false;
    }

    kng_fe256_t dx, dy, inv_dx, wlam;
    kng_fe_sub(&dx, x_in, &jx0);
    kng_fe_sub(&dy, &y_pos, &jy0);
    kng_fe_inv(&inv_dx, &dx);
    kng_fe_mul(&wlam, &dy, &inv_dx);

    *out_wx      = *x_in;
    *out_wlam    = wlam;
    *out_eps_neg = eps_neg;
    *out_i_cur   = i_cur;
    *out_j_next  = kng_wh_main_j(x_in->d[2], x_in->d[3]);
    return true;
}

bool kng_wh_reconstruct_y_plus(
    const uint32_t *lut,
    const kng_fe256_t *wx,
    const kng_fe256_t *wlam,
    uint32_t i_cur,
    uint32_t step_neg,
    kng_fe256_t *out_y_plus
) {
    if (i_cur >= KNG_LUT_TOT) return false;
    kng_fe256_t jx, jy, dx, prod, u;
    kng_wh_load_jump(lut, i_cur, &jx, &jy, NULL);
    kng_fe_sub(&dx, wx, &jx);
    kng_fe_mul(&prod, wlam, &dx);
    kng_fe_add(&u, &jy, &prod);
    if (step_neg == 0u) {
        kng_fe_neg(&u, &u);
    }
    *out_y_plus = u;
    return !kng_fe_is_zero(&u) && kng_fe_le_half_p(&u);
}

bool kng_verify_wh_state_invariant(
    const uint32_t *lut,
    const kng_affine_t species_pts[4],
    const kng_fe256_t *wx,
    const kng_fe256_t *wlam,
    const kng_s192_t *s0,
    const kng_u128_t *dl,
    uint32_t flags,
    uint32_t L
) {
    kng_fe256_t p_fe;
    memcpy(p_fe.d, SECP_P32, sizeof(SECP_P32));
    if (kng_fe_cmp(wx, &p_fe) >= 0 || kng_fe_cmp(wlam, &p_fe) >= 0) return false;

    uint32_t i_cur    = kng_flag_i_cur(flags);
    uint32_t j_next   = kng_flag_j_next(flags);
    uint32_t step_neg = kng_flag_step_neg(flags);
    uint32_t eps_neg  = kng_flag_eps_neg(flags);
    int32_t  a0       = kng_flag_a0(flags);
    if (i_cur >= KNG_LUT_TOT || j_next >= KNG_LUT_TOT) return false;

    kng_fe256_t y_plus;
    if (!kng_wh_reconstruct_y_plus(lut, wx, wlam, i_cur, step_neg, &y_plus)) {
        return false;
    }

    kng_s192_t s_cur;
    kng_s192_reconstruct(&s_cur, s0, eps_neg, dl, L);
    int32_t a_cur = eps_neg ? -a0 : a0;

    kng_affine_t g, s_pt, a_pt, comb;
    kng_secp_gen_g(&g);
    kng_scalar_mul_s192(&s_pt, &s_cur, &g);
    if (a_cur == 0) {
        comb = s_pt;
    } else {
        int32_t abs_a = (a_cur < 0) ? -a_cur : a_cur;
        int idx = (abs_a == 1) ? 1 : ((abs_a == 3) ? 2 : ((abs_a == 9) ? 3 : 0));
        if (idx == 0) return false;
        a_pt = species_pts[idx];
        if (a_cur < 0 && !a_pt.inf) kng_fe_neg(&a_pt.y, &a_pt.y);
        kng_affine_add(&comb, &a_pt, &s_pt);
    }
    return !comb.inf && kng_fe_eq(&comb.x, wx) && kng_fe_eq(&comb.y, &y_plus);
}

void kng_wh_ref_step_rare(
    uint32_t *io_mode,
    uint32_t *io_j_next,
    uint32_t *r0, uint32_t *r1, uint32_t *r2, uint32_t *r3,
    uint32_t *r4, uint32_t *r5, uint32_t *r6, uint32_t *r7, uint32_t *r8,
    uint32_t cur_x0, uint32_t cur_x1, uint32_t esc_att,
    bool do_rare, uint64_t max_trail_ticks
) {
    uint32_t mode = *io_mode;
    uint32_t next_mode = mode;
    uint64_t st64 = kng_wh_state64(cur_x0, cur_x1, *io_j_next, esc_att);

    if (mode == KNG_MODE_CANON_ESC) {
        if (do_rare) {
            uint64_t trl = (((uint64_t)(*r6) << 32) | (*r5)) + 1ULL;
            if (max_trail_ticks > 0ULL && trl >= max_trail_ticks) {
                *io_mode = KNG_MODE_DEAD;
                return;
            }
            *r5 = (uint32_t)trl;
            *r6 = (uint32_t)(trl >> 32);
        }
        uint32_t reentry = ((*r4) >> 16u) & 31u;
        *r0 = (uint32_t)st64;
        *r1 = (uint32_t)(st64 >> 32);
        *r2 = *r0;
        *r3 = *r1;
        *r4 = (reentry << 16u) | (1u << 27u);
        *io_mode = KNG_MODE_NORM;
        return;
    }

    if (mode == KNG_MODE_CANON_FIND) {
        uint32_t cy_steps = ((*r4) & 0xffffu) + 1u;
        uint32_t reentry  = ((*r4) >> 16u) & 31u;
        uint64_t tort_s   = ((uint64_t)(*r1) << 32) | (*r0);
        uint64_t tort_f   = ((uint64_t)(*r3) << 32) | (*r2);
        if (st64 < tort_f) {
            tort_f = st64;
            *r2 = (uint32_t)st64;
            *r3 = (uint32_t)(st64 >> 32);
        }
        if (st64 == tort_s) {
            uint64_t hist = ((uint64_t)(*r8) << 32) | (uint64_t)(*r7);
            uint32_t h21  = ((uint32_t)((tort_f ^ (tort_f >> 21) ^ (tort_f >> 42)) & 0x1fffffu)) | 1u;
            uint32_t h0   = (uint32_t)(hist & 0x1fffffu);
            uint32_t h1   = (uint32_t)((hist >> 21) & 0x1fffffu);
            uint32_t h2   = (uint32_t)((hist >> 42) & 0x1fffffu);
            if (h21 == h0 || h21 == h1 || h21 == h2) {
                reentry = (reentry + 1u) & 31u;
            } else {
                reentry = 0u;
            }
            if (h21 != h0) {
                hist = ((hist << 21) | (uint64_t)h21) & 0x7fffffffffffffffULL;
                *r7 = (uint32_t)hist;
                *r8 = (uint32_t)(hist >> 32);
            }
            if (st64 == tort_f) {
                next_mode = KNG_MODE_CANON_ESC;
            } else {
                next_mode = KNG_MODE_CANON_SEEK;
                cy_steps  = 0u;
            }
            *r4 = (cy_steps & 0xffffu) | (reentry << 16u);
        } else if (cy_steps >= 512u) {
            next_mode = KNG_MODE_NORM;
            *r0 = (uint32_t)st64;
            *r1 = (uint32_t)(st64 >> 32);
            *r2 = *r0;
            *r3 = *r1;
            *r4 = (reentry << 16u) | (1u << 27u);
        } else {
            *r4 = (cy_steps & 0xffffu) | (reentry << 16u);
        }
        if (do_rare) {
            uint64_t trl = (((uint64_t)(*r6) << 32) | (*r5)) + 1ULL;
            *r5 = (uint32_t)trl;
            *r6 = (uint32_t)(trl >> 32);
            if (max_trail_ticks > 0ULL && trl >= max_trail_ticks) {
                *io_mode = KNG_MODE_DEAD;
                return;
            }
        }
        if (next_mode == KNG_MODE_CANON_ESC) {
            *io_j_next = kng_wh_brent_j(cur_x0, cur_x1, reentry);
        }
        *io_mode = next_mode;
        return;
    }

    if (mode == KNG_MODE_CANON_SEEK) {
        uint32_t cy_steps = ((*r4) & 0xffffu) + 1u;
        uint32_t reentry  = ((*r4) >> 16u) & 31u;
        uint64_t tort_f   = ((uint64_t)(*r3) << 32) | (*r2);
        if (st64 == tort_f) {
            next_mode = KNG_MODE_CANON_ESC;
            *r4 = (cy_steps & 0xffffu) | (reentry << 16u);
        } else if (cy_steps >= 512u) {
            next_mode = KNG_MODE_NORM;
            *r0 = (uint32_t)st64;
            *r1 = (uint32_t)(st64 >> 32);
            *r2 = *r0;
            *r3 = *r1;
            *r4 = (reentry << 16u) | (1u << 27u);
        } else {
            *r4 = (cy_steps & 0xffffu) | (reentry << 16u);
        }
        if (do_rare) {
            uint64_t trl = (((uint64_t)(*r6) << 32) | (*r5)) + 1ULL;
            *r5 = (uint32_t)trl;
            *r6 = (uint32_t)(trl >> 32);
            if (max_trail_ticks > 0ULL && trl >= max_trail_ticks) {
                *io_mode = KNG_MODE_DEAD;
                return;
            }
        }
        if (next_mode == KNG_MODE_CANON_ESC) {
            *io_j_next = kng_wh_brent_j(cur_x0, cur_x1, reentry);
        }
        *io_mode = next_mode;
        return;
    }

    if (do_rare) {
        uint64_t trl = (((uint64_t)(*r6) << 32) | (*r5)) + 1ULL;
        if (max_trail_ticks > 0ULL && trl >= max_trail_ticks) {
            *io_mode = KNG_MODE_DEAD;
            return;
        }
        *r5 = (uint32_t)trl;
        *r6 = (uint32_t)(trl >> 32);
        uint64_t tort_s   = ((uint64_t)(*r1) << 32) | (*r0);
        uint64_t tort_f   = ((uint64_t)(*r3) << 32) | (*r2);
        uint32_t blam     = ((*r4) & 0xffffu) + 1u;
        uint32_t reentry  = ((*r4) >> 16u) & 31u;
        uint32_t bpow_exp = ((*r4) >> 27u) & 31u;
        if (st64 == tort_f || st64 == tort_s) {
            next_mode = KNG_MODE_CANON_FIND;
            *r0 = (uint32_t)st64;
            *r1 = (uint32_t)(st64 >> 32);
            *r2 = *r0;
            *r3 = *r1;
            *r4 = (reentry << 16u);
        } else {
            if ((trl & 7ULL) == 0ULL) {
                *r2 = (uint32_t)st64;
                *r3 = (uint32_t)(st64 >> 32);
            }
            if (blam >= (1u << bpow_exp)) {
                *r0 = (uint32_t)st64;
                *r1 = (uint32_t)(st64 >> 32);
                bpow_exp = (bpow_exp >= 9u) ? 1u : (bpow_exp + 1u);
                blam = 0u;
            }
            *r4 = (blam & 0xffffu) | (reentry << 16u) | ((bpow_exp & 31u) << 27u);
        }
    }
    *io_mode = next_mode;
}

void kng_wh_ref_step_one(
    kng_fe256_t *io_wx,
    kng_fe256_t *io_wlam,
    kng_u128_t *io_dl,
    uint32_t *io_flags,
    uint32_t *r0, uint32_t *r1, uint32_t *r2, uint32_t *r3,
    uint32_t *r4, uint32_t *r5, uint32_t *r6, uint32_t *r7, uint32_t *r8,
    const uint32_t *lut,
    bool do_rare,
    uint64_t max_trail_ticks,
    kng_fe256_t *out_dp_x,
    kng_u128_t *out_dp_dl,
    uint32_t *out_dp_eps_neg
) {
    uint32_t flags = *io_flags;
    uint32_t mode  = kng_flag_mode(flags);
    if (out_dp_x) kng_fe_zero(out_dp_x);
    if (mode == KNG_MODE_DEAD) return;

    uint32_t step_neg    = kng_flag_step_neg(flags);
    uint32_t old_eps_neg = kng_flag_eps_neg(flags);
    int32_t  a0          = kng_flag_a0(flags);
    uint32_t esc_att     = kng_flag_esc_att(flags);
    uint32_t it          = kng_flag_i_cur(flags);
    uint32_t jt          = kng_flag_j_next(flags);

    kng_fe256_t old_wx = *io_wx;
    kng_fe256_t wlam   = *io_wlam;
    kng_u128_t  old_dl = *io_dl;

    kng_fe256_t jx_it, jy_it, jx_jt, jy_jt;
    kng_u128_t  jm_jt;
    kng_wh_load_jump(lut, it, &jx_it, &jy_it, NULL);
    kng_wh_load_jump(lut, jt, &jx_jt, &jy_jt, &jm_jt);

    kng_fe256_t dx;
    kng_fe_sub(&dx, &old_wx, &jx_jt);
    if (kng_fe_is_zero(&dx)) {
        *io_flags = kng_dead_flags();
        return;
    }

    kng_fe256_t inv_dx, da, db, num, q, lam_cur, lam2, rx;
    kng_fe_inv(&inv_dx, &dx);
    kng_fe_sub(&da, &jx_jt, &jx_it);
    if (step_neg != 0u) kng_fe_sub(&db, &jy_it, &jy_jt);
    else                kng_fe_add(&db, &jy_it, &jy_jt);
    kng_fe_mul(&num, &wlam, &da);
    kng_fe_add(&num, &num, &db);
    kng_fe_mul(&q, &num, &inv_dx);
    kng_fe_add(&lam_cur, &wlam, &q);
    if (step_neg == 0u && !kng_fe_is_zero(&lam_cur)) {
        kng_fe_neg(&lam_cur, &lam_cur);
    }

    kng_fe_sqr(&lam2, &lam_cur);
    kng_fe_sub(&rx, &lam2, &old_wx);
    kng_fe_sub(&rx, &rx, &jx_jt);

    kng_fe256_t dx_prev, prod, u, y_raw;
    kng_fe_sub(&dx_prev, &rx, &jx_jt);
    kng_fe_mul(&prod, &lam_cur, &dx_prev);
    kng_fe_add(&u, &jy_jt, &prod);
    kng_fe_neg(&y_raw, &u);
    if (kng_fe_is_zero(&y_raw)) {
        *io_flags = kng_dead_flags();
        return;
    }
    uint32_t raw_neg = kng_fe_le_half_p(&y_raw) ? 0u : 1u;

    kng_u128_t dl_step;
    kng_u128_add(&dl_step, &old_dl, &jm_jt);
    uint32_t eps_step = old_eps_neg ^ raw_neg;
    if (raw_neg != 0u) {
        kng_u128_neg(&dl_step, &dl_step);
    }

    if (out_dp_x)       *out_dp_x       = rx;
    if (out_dp_dl)      *out_dp_dl      = dl_step;
    if (out_dp_eps_neg) *out_dp_eps_neg = eps_step;

    uint32_t jc = kng_wh_main_j(rx.d[2], rx.d[3]);
    uint32_t next_mode = mode;
    uint32_t step_neg_out, eps_out, esc_att_out, i_cur_out, j_next_out;

    if (mode == KNG_MODE_CANON_ESC) {
        *io_wx       = rx;
        *io_wlam     = lam_cur;
        *io_dl       = dl_step;
        eps_out      = eps_step;
        i_cur_out    = jt;
        step_neg_out = raw_neg;
        esc_att_out  = 0u;
        j_next_out   = jc;
        kng_wh_ref_step_rare(
            &next_mode, &j_next_out,
            r0, r1, r2, r3, r4, r5, r6, r7, r8,
            rx.d[0], rx.d[1], 0u, do_rare, max_trail_ticks);
    } else {
        if (raw_neg == 1u && jc == jt) {
            if (jt < KNG_JUMP_COUNT && kng_fe_cmp(&old_wx, &rx) < 0) {
                /* 0-M In-Register Min-x Bounce */
                *io_wx       = old_wx;
                *io_wlam     = lam_cur;
                *io_dl       = old_dl;
                eps_out      = old_eps_neg;
                i_cur_out    = jt;
                step_neg_out = 1u;
                esc_att_out  = 1u;
                j_next_out   = kng_wh_esc_j(old_wx.d[0], old_wx.d[1], 0u);
            } else {
                *io_wx       = rx;
                *io_wlam     = lam_cur;
                *io_dl       = dl_step;
                eps_out      = eps_step;
                i_cur_out    = jt;
                step_neg_out = 1u;
                j_next_out   = kng_wh_esc_j(rx.d[0], rx.d[1], esc_att);
                esc_att_out  = (esc_att + 1u) & 3u;
            }
        } else {
            *io_wx       = rx;
            *io_wlam     = lam_cur;
            *io_dl       = dl_step;
            eps_out      = eps_step;
            i_cur_out    = jt;
            step_neg_out = raw_neg;
            esc_att_out  = 0u;
            j_next_out   = jc;
        }
        if (mode != KNG_MODE_NORM || do_rare) {
            kng_wh_ref_step_rare(
                &next_mode, &j_next_out,
                r0, r1, r2, r3, r4, r5, r6, r7, r8,
                io_wx->d[0], io_wx->d[1], esc_att_out, do_rare, max_trail_ticks);
        }
    }

    *io_flags = (next_mode == KNG_MODE_DEAD)
        ? kng_dead_flags()
        : kng_pack_flags_wh(next_mode, step_neg_out, eps_out, a0, esc_att_out, i_cur_out, j_next_out, 0u);
}
