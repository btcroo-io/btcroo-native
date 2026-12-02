#ifndef KNG_ED25519_INTERNAL_H
#define KNG_ED25519_INTERNAL_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

/*
 * Self-contained RFC 8032 Ed25519 signature verifier + SHA-256 + SHA-512 + Base64.
 * Written in portable ISO C11 (zero __int128, zero signed-shift UB, zero external deps).
 */

static inline uint32_t ed_rotr32(uint32_t x, uint32_t n) {
    return (x >> n) | (x << (32u - n));
}

static inline uint64_t ed_rotr64(uint64_t x, uint64_t n) {
    return (x >> n) | (x << (64u - n));
}

static void ed_sha256_compress(uint32_t state[8], const uint8_t block[64]) {
    static const uint32_t K256[64] = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u,
        0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
        0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
        0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
        0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
        0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
        0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
        0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
        0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u,
        0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u,
        0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
        0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
    };
    uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
        w[i] = ((uint32_t)block[i * 4] << 24)
             | ((uint32_t)block[i * 4 + 1] << 16)
             | ((uint32_t)block[i * 4 + 2] << 8)
             | ((uint32_t)block[i * 4 + 3]);
    }
    for (int i = 16; i < 64; ++i) {
        uint32_t w15 = w[i - 15];
        uint32_t w2  = w[i - 2];
        uint32_t s0 = ed_rotr32(w15, 7u) ^ ed_rotr32(w15, 18u) ^ (w15 >> 3u);
        uint32_t s1 = ed_rotr32(w2, 17u) ^ ed_rotr32(w2, 19u) ^ (w2 >> 10u);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
    uint32_t e = state[4], f = state[5], g = state[6], h = state[7];
    for (int i = 0; i < 64; ++i) {
        uint32_t S1 = ed_rotr32(e, 6u) ^ ed_rotr32(e, 11u) ^ ed_rotr32(e, 25u);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t t1 = h + S1 + ch + K256[i] + w[i];
        uint32_t S0 = ed_rotr32(a, 2u) ^ ed_rotr32(a, 13u) ^ ed_rotr32(a, 22u);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t t2 = S0 + maj;
        h = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }
    state[0] += a; state[1] += b; state[2] += c; state[3] += d;
    state[4] += e; state[5] += f; state[6] += g; state[7] += h;
}

static void ed_sha256(uint8_t out32[32], const uint8_t *data, size_t len) {
    uint32_t state[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
    };
    size_t off = 0;
    while (len - off >= 64u) {
        ed_sha256_compress(state, data + off);
        off += 64u;
    }
    uint8_t tail[128];
    memset(tail, 0, sizeof(tail));
    size_t rem = len - off;
    if (rem > 0u) memcpy(tail, data + off, rem);
    tail[rem] = 0x80u;
    size_t total_blocks = (rem + 9u <= 64u) ? 1u : 2u;
    uint64_t bit_len = (uint64_t)len * 8ULL;
    size_t len_off = total_blocks * 64u - 8u;
    for (int i = 0; i < 8; ++i) {
        tail[len_off + (size_t)i] = (uint8_t)(bit_len >> (56 - i * 8));
    }
    ed_sha256_compress(state, tail);
    if (total_blocks == 2u) ed_sha256_compress(state, tail + 64);
    for (int i = 0; i < 8; ++i) {
        out32[i * 4]     = (uint8_t)(state[i] >> 24);
        out32[i * 4 + 1] = (uint8_t)(state[i] >> 16);
        out32[i * 4 + 2] = (uint8_t)(state[i] >> 8);
        out32[i * 4 + 3] = (uint8_t)(state[i]);
    }
}

static void ed_sha256_hex(char out65[65], const uint8_t *data, size_t len) {
    static const char HEX[] = "0123456789abcdef";
    uint8_t digest[32];
    ed_sha256(digest, data, len);
    for (int i = 0; i < 32; ++i) {
        out65[i * 2]     = HEX[digest[i] >> 4];
        out65[i * 2 + 1] = HEX[digest[i] & 0xFu];
    }
    out65[64] = '\0';
}

typedef struct {
    uint64_t state[8];
    uint8_t  buf[128];
    size_t   buf_len;
    uint64_t total_lo;
    uint64_t total_hi;
} ed_sha512_ctx_t;

static void ed_sha512_compress(uint64_t state[8], const uint8_t block[128]) {
    static const uint64_t K512[80] = {
        0x428a2f98d728ae22ULL, 0x7137449123ef65cdULL, 0xb5c0fbcfec4d3b2fULL, 0xe9b5dba58189dbbcULL,
        0x3956c25bf348b538ULL, 0x59f111f1b605d019ULL, 0x923f82a4af194f9bULL, 0xab1c5ed5da6d8118ULL,
        0xd807aa98a3030242ULL, 0x12835b0145706fbeULL, 0x243185be4ee4b28cULL, 0x550c7dc3d5ffb4e2ULL,
        0x72be5d74f27b896fULL, 0x80deb1fe3b1696b1ULL, 0x9bdc06a725c71235ULL, 0xc19bf174cf692694ULL,
        0xe49b69c19ef14ad2ULL, 0xefbe4786384f25e3ULL, 0x0fc19dc68b8cd5b5ULL, 0x240ca1cc77ac9c65ULL,
        0x2de92c6f592b0275ULL, 0x4a7484aa6ea6e483ULL, 0x5cb0a9dcbd41fbd4ULL, 0x76f988da831153b5ULL,
        0x983e5152ee66dfabULL, 0xa831c66d2db43210ULL, 0xb00327c898fb213fULL, 0xbf597fc7beef0ee4ULL,
        0xc6e00bf33da88fc2ULL, 0xd5a79147930aa725ULL, 0x06ca6351e003826fULL, 0x142929670a0e6e70ULL,
        0x27b70a8546d22ffcULL, 0x2e1b21385c26c926ULL, 0x4d2c6dfc5ac42aedULL, 0x53380d139d95b3dfULL,
        0x650a73548baf63deULL, 0x766a0abb3c77b2a8ULL, 0x81c2c92e47edaee6ULL, 0x92722c851482353bULL,
        0xa2bfe8a14cf10364ULL, 0xa81a664bbc423001ULL, 0xc24b8b70d0f89791ULL, 0xc76c51a30654be30ULL,
        0xd192e819d6ef5218ULL, 0xd69906245565a910ULL, 0xf40e35855771202aULL, 0x106aa07032bbd1b8ULL,
        0x19a4c116b8d2d0c8ULL, 0x1e376c085141ab53ULL, 0x2748774cdf8eeb99ULL, 0x34b0bcb5e19b48a8ULL,
        0x391c0cb3c5c95a63ULL, 0x4ed8aa4ae3418acbULL, 0x5b9cca4f7763e373ULL, 0x682e6ff3d6b2b8a3ULL,
        0x748f82ee5defb2fcULL, 0x78a5636f43172f60ULL, 0x84c87814a1f0ab72ULL, 0x8cc702081a6439ecULL,
        0x90befffa23631e28ULL, 0xa4506cebde82bde9ULL, 0xbef9a3f7b2c67915ULL, 0xc67178f2e372532bULL,
        0xca273eceea26619cULL, 0xd186b8c721c0c207ULL, 0xeada7dd6cde0eb1eULL, 0xf57d4f7fee6ed178ULL,
        0x06f067aa72176fbaULL, 0x0a637dc5a2c898a6ULL, 0x113f9804bef90daeULL, 0x1b710b35131c471bULL,
        0x28db77f523047d84ULL, 0x32caab7b40c72493ULL, 0x3c9ebe0a15c9bebcULL, 0x431d67c49c100d4cULL,
        0x4cc5d4becb3e42b6ULL, 0x597f299cfc657e2aULL, 0x5fcb6fab3ad6faecULL, 0x6c44198c4a475817ULL
    };
    uint64_t w[80];
    for (int i = 0; i < 16; ++i) {
        int b = i * 8;
        w[i] = ((uint64_t)block[b]     << 56) | ((uint64_t)block[b + 1] << 48)
             | ((uint64_t)block[b + 2] << 40) | ((uint64_t)block[b + 3] << 32)
             | ((uint64_t)block[b + 4] << 24) | ((uint64_t)block[b + 5] << 16)
             | ((uint64_t)block[b + 6] <<  8) | ((uint64_t)block[b + 7]);
    }
    for (int i = 16; i < 80; ++i) {
        uint64_t w15 = w[i - 15], w2 = w[i - 2];
        uint64_t s0 = ed_rotr64(w15, 1u) ^ ed_rotr64(w15, 8u)  ^ (w15 >> 7u);
        uint64_t s1 = ed_rotr64(w2, 19u) ^ ed_rotr64(w2, 61u) ^ (w2 >> 6u);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint64_t a = state[0], b = state[1], c = state[2], d = state[3];
    uint64_t e = state[4], f = state[5], g = state[6], h = state[7];
    for (int i = 0; i < 80; ++i) {
        uint64_t S1  = ed_rotr64(e, 14u) ^ ed_rotr64(e, 18u) ^ ed_rotr64(e, 41u);
        uint64_t ch  = (e & f) ^ ((~e) & g);
        uint64_t t1  = h + S1 + ch + K512[i] + w[i];
        uint64_t S0  = ed_rotr64(a, 28u) ^ ed_rotr64(a, 34u) ^ ed_rotr64(a, 39u);
        uint64_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint64_t t2  = S0 + maj;
        h = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }
    state[0] += a; state[1] += b; state[2] += c; state[3] += d;
    state[4] += e; state[5] += f; state[6] += g; state[7] += h;
}

static void ed_sha512_init(ed_sha512_ctx_t *ctx) {
    static const uint64_t IV[8] = {
        0x6a09e667f3bcc908ULL, 0xbb67ae8584caa73bULL, 0x3c6ef372fe94f82bULL, 0xa54ff53a5f1d36f1ULL,
        0x510e527fade682d1ULL, 0x9b05688c2b3e6c1fULL, 0x1f83d9abfb41bd6bULL, 0x5be0cd19137e2179ULL
    };
    memcpy(ctx->state, IV, sizeof(IV));
    ctx->buf_len  = 0u;
    ctx->total_lo = 0ULL;
    ctx->total_hi = 0ULL;
}

static void ed_sha512_update(ed_sha512_ctx_t *ctx, const uint8_t *data, size_t len) {
    if (!data || len == 0u) return;
    uint64_t add = (uint64_t)len;
    ctx->total_lo += add;
    if (ctx->total_lo < add) ctx->total_hi++;
    size_t off = 0u;
    if (ctx->buf_len > 0u) {
        size_t take = 128u - ctx->buf_len;
        if (take > len) take = len;
        memcpy(ctx->buf + ctx->buf_len, data, take);
        ctx->buf_len += take;
        off += take;
        if (ctx->buf_len == 128u) {
            ed_sha512_compress(ctx->state, ctx->buf);
            ctx->buf_len = 0u;
        }
    }
    while (len - off >= 128u) {
        ed_sha512_compress(ctx->state, data + off);
        off += 128u;
    }
    if (off < len) {
        size_t rem = len - off;
        memcpy(ctx->buf, data + off, rem);
        ctx->buf_len = rem;
    }
}

static void ed_sha512_final(ed_sha512_ctx_t *ctx, uint8_t out64[64]) {
    uint64_t bit_hi = (ctx->total_hi << 3) | (ctx->total_lo >> 61);
    uint64_t bit_lo = ctx->total_lo << 3;
    ctx->buf[ctx->buf_len++] = 0x80u;
    if (ctx->buf_len > 112u) {
        memset(ctx->buf + ctx->buf_len, 0, 128u - ctx->buf_len);
        ed_sha512_compress(ctx->state, ctx->buf);
        ctx->buf_len = 0u;
    }
    memset(ctx->buf + ctx->buf_len, 0, 112u - ctx->buf_len);
    for (int i = 0; i < 8; ++i) {
        ctx->buf[112 + i] = (uint8_t)(bit_hi >> (56 - i * 8));
        ctx->buf[120 + i] = (uint8_t)(bit_lo >> (56 - i * 8));
    }
    ed_sha512_compress(ctx->state, ctx->buf);
    for (int i = 0; i < 8; ++i) {
        uint64_t v = ctx->state[i];
        for (int j = 0; j < 8; ++j) {
            out64[i * 8 + j] = (uint8_t)(v >> (56 - j * 8));
        }
    }
}

static bool ed_b64_decode(
    const char *src,
    size_t src_len,
    uint8_t *out,
    size_t out_cap,
    size_t *out_len
) {
    if (!src || !out || !out_len) return false;
    *out_len = 0;
    if (src_len == 0u || (src_len % 4u) != 0u) return false;
    size_t pos = 0u;
    for (size_t i = 0; i < src_len; i += 4u) {
        uint32_t vals[4];
        int pad = 0;
        for (int k = 0; k < 4; ++k) {
            unsigned char c = (unsigned char)src[i + (size_t)k];
            if (c == '=') {
                if (i + 4u != src_len || k < 2) return false;
                if (k == 2 && src[i + 3u] != '=') return false;
                vals[k] = 0u;
                pad++;
            } else if (c >= 'A' && c <= 'Z') {
                vals[k] = (uint32_t)(c - 'A');
            } else if (c >= 'a' && c <= 'z') {
                vals[k] = (uint32_t)(c - 'a' + 26);
            } else if (c >= '0' && c <= '9') {
                vals[k] = (uint32_t)(c - '0' + 52);
            } else if (c == '+') {
                vals[k] = 62u;
            } else if (c == '/') {
                vals[k] = 63u;
            } else {
                return false;
            }
        }
        /* Reject non-zero unused trailing bits in padded Base64 encodings */
        if (pad == 1 && (vals[3] != 0u || (vals[2] & 0x3u) != 0u)) return false;
        if (pad == 2 && (vals[2] != 0u || vals[3] != 0u || (vals[1] & 0xFu) != 0u)) return false;
        uint32_t triple = (vals[0] << 18) | (vals[1] << 12) | (vals[2] << 6) | vals[3];
        size_t bytes_here = (size_t)(3 - pad);
        if (pos + bytes_here > out_cap) return false;
        out[pos++] = (uint8_t)((triple >> 16) & 0xFFu);
        if (pad < 2) out[pos++] = (uint8_t)((triple >> 8) & 0xFFu);
        if (pad < 1) out[pos++] = (uint8_t)(triple & 0xFFu);
    }
    *out_len = pos;
    return true;
}

/* ==================== GF(2^255 - 19) Arithmetic (16 x 16-bit limbs) ==================== */

typedef int64_t ed_fe_t[16];

static void ed_fe_zero(ed_fe_t o) {
    for (int i = 0; i < 16; ++i) o[i] = 0;
}

static void ed_fe_one(ed_fe_t o) {
    ed_fe_zero(o);
    o[0] = 1;
}

static void ed_fe_copy(ed_fe_t o, const ed_fe_t a) {
    for (int i = 0; i < 16; ++i) o[i] = a[i];
}

static void ed_fe_carry(ed_fe_t o) {
    for (int i = 0; i < 16; ++i) {
        /* Shift into strictly non-negative domain before >> 16 (no negative signed shift) */
        o[i] += ((int64_t)1 << 48);
        uint64_t u = (uint64_t)o[i];
        int64_t c = (int64_t)(u >> 16) - ((int64_t)1 << 32);
        o[i] = (int64_t)(u & 0xFFFFULL);
        if (i < 15) o[i + 1] += c;
        else        o[0]     += c * 38LL;
    }
}

static void ed_fe_add(ed_fe_t o, const ed_fe_t a, const ed_fe_t b) {
    for (int i = 0; i < 16; ++i) o[i] = a[i] + b[i];
}

static void ed_fe_sub(ed_fe_t o, const ed_fe_t a, const ed_fe_t b) {
    for (int i = 0; i < 16; ++i) o[i] = a[i] - b[i];
}

static void ed_fe_mul(ed_fe_t o, const ed_fe_t a, const ed_fe_t b) {
    int64_t t[31];
    for (int i = 0; i < 31; ++i) t[i] = 0;
    for (int i = 0; i < 16; ++i) {
        for (int j = 0; j < 16; ++j) {
            t[i + j] += a[i] * b[j];
        }
    }
    for (int i = 0; i < 15; ++i) t[i] += 38LL * t[i + 16];
    for (int i = 0; i < 16; ++i) o[i] = t[i];
    ed_fe_carry(o);
    ed_fe_carry(o);
}

static void ed_fe_sqr(ed_fe_t o, const ed_fe_t a) {
    ed_fe_mul(o, a, a);
}

static void ed_fe_pack(uint8_t out[32], const ed_fe_t n) {
    ed_fe_t t, m;
    ed_fe_copy(t, n);
    ed_fe_carry(t);
    ed_fe_carry(t);
    ed_fe_carry(t);
    for (int pass = 0; pass < 2; ++pass) {
        m[0] = t[0] - 0xFFEDLL;
        for (int i = 1; i < 15; ++i) {
            int64_t borrow = (m[i - 1] < 0) ? 1 : 0;
            m[i] = t[i] - 0xFFFFLL - borrow;
            m[i - 1] &= 0xFFFFLL;
        }
        int64_t borrow15 = (m[14] < 0) ? 1 : 0;
        m[15] = t[15] - 0x7FFFLL - borrow15;
        m[14] &= 0xFFFFLL;
        int64_t swap = (m[15] >= 0) ? 1 : 0;
        if (swap) ed_fe_copy(t, m);
    }
    for (int i = 0; i < 16; ++i) {
        out[2 * i]     = (uint8_t)((uint64_t)t[i] & 0xFFu);
        out[2 * i + 1] = (uint8_t)(((uint64_t)t[i] >> 8) & 0xFFu);
    }
}

static bool ed_fe_eq(const ed_fe_t a, const ed_fe_t b) {
    uint8_t pa[32], pb[32];
    ed_fe_pack(pa, a);
    ed_fe_pack(pb, b);
    uint8_t diff = 0u;
    for (int i = 0; i < 32; ++i) diff |= (pa[i] ^ pb[i]);
    return diff == 0u;
}

static bool ed_fe_is_zero(const ed_fe_t a) {
    uint8_t pa[32];
    ed_fe_pack(pa, a);
    uint8_t acc = 0u;
    for (int i = 0; i < 32; ++i) acc |= pa[i];
    return acc == 0u;
}

static bool ed_fe_unpack_canonical(ed_fe_t o, const uint8_t in[32]) {
    uint8_t y[32];
    memcpy(y, in, 32);
    y[31] &= 0x7Fu;
    /* Canonical check: reject y >= 2^255 - 19 */
    if (y[31] == 0x7Fu) {
        bool all_ff = true;
        for (int i = 1; i < 31; ++i) {
            if (y[i] != 0xFFu) { all_ff = false; break; }
        }
        if (all_ff && y[0] >= 0xEDu) return false;
    }
    for (int i = 0; i < 16; ++i) {
        o[i] = (int64_t)y[2 * i] + ((int64_t)y[2 * i + 1] << 8);
    }
    return true;
}

static void ed_fe_pow2523(ed_fe_t o, const ed_fe_t z) {
    ed_fe_t t0, t1, t2, t3;
    ed_fe_sqr(t0, z);
    ed_fe_sqr(t1, t0);
    ed_fe_sqr(t1, t1);
    ed_fe_mul(t1, z, t1);
    ed_fe_mul(t0, t0, t1);
    ed_fe_sqr(t0, t0);
    ed_fe_mul(t0, t1, t0);
    ed_fe_sqr(t1, t0);
    for (int i = 1; i < 5; ++i) ed_fe_sqr(t1, t1);
    ed_fe_mul(t0, t1, t0);
    ed_fe_sqr(t1, t0);
    for (int i = 1; i < 10; ++i) ed_fe_sqr(t1, t1);
    ed_fe_mul(t1, t1, t0);
    ed_fe_sqr(t2, t1);
    for (int i = 1; i < 20; ++i) ed_fe_sqr(t2, t2);
    ed_fe_mul(t1, t2, t1);
    ed_fe_sqr(t1, t1);
    for (int i = 1; i < 10; ++i) ed_fe_sqr(t1, t1);
    ed_fe_mul(t0, t1, t0);
    ed_fe_sqr(t1, t0);
    for (int i = 1; i < 50; ++i) ed_fe_sqr(t1, t1);
    ed_fe_mul(t1, t1, t0);
    ed_fe_sqr(t2, t1);
    for (int i = 1; i < 100; ++i) ed_fe_sqr(t2, t2);
    ed_fe_mul(t1, t2, t1);
    ed_fe_sqr(t1, t1);
    for (int i = 1; i < 50; ++i) ed_fe_sqr(t1, t1);
    ed_fe_mul(t0, t1, t0);
    ed_fe_sqr(t0, t0);
    ed_fe_sqr(t0, t0);
    ed_fe_mul(t3, t0, z);
    ed_fe_copy(o, t3);
}

/* ==================== Twisted Edwards Extended Coordinates ==================== */

typedef struct {
    ed_fe_t X;
    ed_fe_t Y;
    ed_fe_t Z;
    ed_fe_t T;
} ed_ext_t;

static void ed_point_ident(ed_ext_t *p) {
    ed_fe_zero(p->X);
    ed_fe_one(p->Y);
    ed_fe_one(p->Z);
    ed_fe_zero(p->T);
}

static void ed_point_add(ed_ext_t *r, const ed_ext_t *p, const ed_ext_t *q) {
    static const ed_fe_t D2 = {
        0xf159, 0x26b2, 0x9b94, 0xebd6, 0xb156, 0x8283, 0x149a, 0x00e0,
        0xd130, 0xeef3, 0x80f2, 0x198e, 0xfce7, 0x56df, 0xd9dc, 0x2406
    }; /* 2 * d mod p */
    ed_fe_t ypx1, ymx1, ypx2, ymx2, A, B, C, D, E, F, G, H;
    ed_fe_sub(ymx1, p->Y, p->X);
    ed_fe_sub(ymx2, q->Y, q->X);
    ed_fe_mul(A, ymx1, ymx2);

    ed_fe_add(ypx1, p->Y, p->X);
    ed_fe_add(ypx2, q->Y, q->X);
    ed_fe_mul(B, ypx1, ypx2);

    ed_fe_mul(C, p->T, q->T);
    ed_fe_mul(C, C, D2);

    ed_fe_mul(D, p->Z, q->Z);
    ed_fe_add(D, D, D);

    ed_fe_sub(E, B, A);
    ed_fe_sub(F, D, C);
    ed_fe_add(G, D, C);
    ed_fe_add(H, B, A);

    ed_fe_mul(r->X, E, F);
    ed_fe_mul(r->Y, G, H);
    ed_fe_mul(r->T, E, H);
    ed_fe_mul(r->Z, F, G);
}

static bool ed_point_decompress(ed_ext_t *out, const uint8_t enc[32]) {
    static const ed_fe_t D_PARAM = {
        0x78a3, 0x1359, 0x4dca, 0x75eb, 0xd8ab, 0x4141, 0x0a4d, 0x0070,
        0xe898, 0x7779, 0x4079, 0x8cc7, 0xfe73, 0x2b6f, 0x6cee, 0x5203
    };
    static const ed_fe_t SQRT_M1 = {
        0xa0b0, 0x4a0e, 0x1b27, 0xc4ee, 0xe478, 0xad2f, 0x1806, 0x2f43,
        0xd7a7, 0x3dfb, 0x0099, 0x2b4d, 0xdf0b, 0x4fc1, 0x2480, 0x2b83
    };
    ed_fe_t y, y2, u, v, v3, v7, uv7, x, x2, chk, neg_u, one, zero;
    if (!ed_fe_unpack_canonical(y, enc)) return false;
    uint8_t sign = (enc[31] >> 7) & 1u;

    ed_fe_one(one);
    ed_fe_zero(zero);
    ed_fe_sqr(y2, y);
    ed_fe_sub(u, y2, one);
    ed_fe_mul(v, y2, D_PARAM);
    ed_fe_add(v, v, one);

    /* x = u * v^3 * (u * v^7)^((p - 5) / 8) */
    ed_fe_sqr(v3, v);
    ed_fe_mul(v3, v3, v);
    ed_fe_sqr(v7, v3);
    ed_fe_mul(v7, v7, v);
    ed_fe_mul(uv7, u, v7);
    ed_fe_pow2523(x, uv7);
    ed_fe_mul(x, x, u);
    ed_fe_mul(x, x, v3);

    ed_fe_sqr(x2, x);
    ed_fe_mul(chk, v, x2);
    if (!ed_fe_eq(chk, u)) {
        ed_fe_sub(neg_u, zero, u);
        if (!ed_fe_eq(chk, neg_u)) return false;
        ed_fe_mul(x, x, SQRT_M1);
        ed_fe_sqr(x2, x);
        ed_fe_mul(chk, v, x2);
        if (!ed_fe_eq(chk, u)) return false;
    }

    uint8_t x_bytes[32];
    ed_fe_pack(x_bytes, x);
    if (ed_fe_is_zero(x) && sign == 1u) return false;
    if ((x_bytes[0] & 1u) != sign) {
        ed_fe_sub(x, zero, x);
    }

    ed_fe_copy(out->X, x);
    ed_fe_copy(out->Y, y);
    ed_fe_one(out->Z);
    ed_fe_mul(out->T, x, y);
    return true;
}

static void ed_scalarmul(ed_ext_t *out, const uint8_t scalar[32], const ed_ext_t *base) {
    ed_ext_t acc;
    ed_point_ident(&acc);
    for (int bit = 255; bit >= 0; --bit) {
        ed_point_add(&acc, &acc, &acc);
        if ((scalar[bit / 8] >> (bit % 8)) & 1u) {
            ed_point_add(&acc, &acc, base);
        }
    }
    *out = acc;
}

static const uint32_t ED25519_L_WORDS[9] = {
    0x5cf5d3edu, 0x5812631au, 0xa2f79cd6u, 0x14def9deu,
    0x00000000u, 0x00000000u, 0x00000000u, 0x10000000u,
    0x00000000u
};

static bool ed_scalar_is_canonical_lt_L(const uint8_t s[32]) {
    uint32_t sw[8];
    for (int i = 0; i < 8; ++i) {
        int b = i * 4;
        sw[i] = (uint32_t)s[b]
              | ((uint32_t)s[b + 1] << 8)
              | ((uint32_t)s[b + 2] << 16)
              | ((uint32_t)s[b + 3] << 24);
    }
    for (int i = 7; i >= 0; --i) {
        if (sw[i] < ED25519_L_WORDS[i]) return true;
        if (sw[i] > ED25519_L_WORDS[i]) return false;
    }
    return false; /* equal to L -> reject */
}

static void ed_reduce_mod_L(uint8_t out[32], const uint8_t raw64[64]) {
    uint32_t rem[9];
    memset(rem, 0, sizeof(rem));
    for (int bit = 511; bit >= 0; --bit) {
        uint32_t carry = ((uint32_t)raw64[bit / 8] >> (bit % 8)) & 1u;
        for (int i = 0; i < 9; ++i) {
            uint32_t next_c = rem[i] >> 31;
            rem[i] = (rem[i] << 1) | carry;
            carry = next_c;
        }
        bool ge = false;
        for (int i = 8; i >= 0; --i) {
            if (rem[i] > ED25519_L_WORDS[i]) { ge = true; break; }
            if (rem[i] < ED25519_L_WORDS[i]) { ge = false; break; }
            if (i == 0) ge = true;
        }
        if (ge) {
            uint64_t borrow = 0ULL;
            for (int i = 0; i < 9; ++i) {
                uint64_t sub = (uint64_t)ED25519_L_WORDS[i] + borrow;
                if ((uint64_t)rem[i] >= sub) {
                    rem[i] = (uint32_t)((uint64_t)rem[i] - sub);
                    borrow = 0ULL;
                } else {
                    rem[i] = (uint32_t)(((1ULL << 32) + (uint64_t)rem[i]) - sub);
                    borrow = 1ULL;
                }
            }
        }
    }
    for (int i = 0; i < 8; ++i) {
        out[i * 4 + 0] = (uint8_t)(rem[i]);
        out[i * 4 + 1] = (uint8_t)(rem[i] >> 8);
        out[i * 4 + 2] = (uint8_t)(rem[i] >> 16);
        out[i * 4 + 3] = (uint8_t)(rem[i] >> 24);
    }
}

static bool ed_verify_sig(
    const uint8_t sig[64],
    const uint8_t *msg,
    size_t msg_len,
    const uint8_t pk[32]
) {
    static const uint8_t BASE_ENC[32] = {
        0x58, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66,
        0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66,
        0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66,
        0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66
    };
    if (!sig || !pk || (!msg && msg_len > 0u)) return false;

    const uint8_t *R_enc = sig;
    const uint8_t *S_enc = sig + 32;
    if (!ed_scalar_is_canonical_lt_L(S_enc)) return false;

    ed_ext_t A, R, B;
    if (!ed_point_decompress(&A, pk)) return false;
    if (!ed_point_decompress(&R, R_enc)) return false;
    if (!ed_point_decompress(&B, BASE_ENC)) return false;

    ed_sha512_ctx_t ctx;
    uint8_t h_raw[64], h[32];
    ed_sha512_init(&ctx);
    ed_sha512_update(&ctx, R_enc, 32u);
    ed_sha512_update(&ctx, pk, 32u);
    if (msg_len > 0u) ed_sha512_update(&ctx, msg, msg_len);
    ed_sha512_final(&ctx, h_raw);
    ed_reduce_mod_L(h, h_raw);

    ed_ext_t lhs, hA, rhs;
    ed_scalarmul(&lhs, S_enc, &B);
    ed_scalarmul(&hA, h, &A);
    ed_point_add(&rhs, &R, &hA);

    if (ed_fe_is_zero(lhs.Z) || ed_fe_is_zero(rhs.Z)) return false;
    ed_fe_t lx, rx, ly, ry;
    ed_fe_mul(lx, lhs.X, rhs.Z);
    ed_fe_mul(rx, rhs.X, lhs.Z);
    ed_fe_mul(ly, lhs.Y, rhs.Z);
    ed_fe_mul(ry, rhs.Y, lhs.Z);
    return ed_fe_eq(lx, rx) && ed_fe_eq(ly, ry);
}

#endif /* KNG_ED25519_INTERNAL_H */
