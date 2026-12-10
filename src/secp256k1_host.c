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
#endif

/* secp256k1 prime p in 4x64-bit little-endian limbs */
static const uint64_t SECP_P64[4] = {
    0xFFFFFFFEFFFFFC2FULL,
    0xFFFFFFFFFFFFFFFFULL,
    0xFFFFFFFFFFFFFFFFULL,
    0xFFFFFFFFFFFFFFFFULL
};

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

/* 2^256 - p = 2^32 + 977 = 0x1000003D1 */
static const uint64_t SECP_C64 = 0x1000003D1ULL;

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
#if defined(__SIZEOF_INT128__)
    kng_uint128_native_t p = (kng_uint128_native_t)a * (kng_uint128_native_t)b;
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
}

void kng_jac_madd(kng_jac_t *r, const kng_jac_t *p, const kng_affine_t *q) {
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
}

void kng_affine_add(kng_affine_t *r, const kng_affine_t *a, const kng_affine_t *b) {
    if (a->inf) { *r = *b; return; }
    if (b->inf) { *r = *a; return; }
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
}

void kng_batch_jac_to_affine(kng_affine_t *out, const kng_jac_t *in, size_t n) {
    if (n == 0) return;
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
