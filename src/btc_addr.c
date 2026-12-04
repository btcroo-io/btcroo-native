#include "protocol.h"
#include <ctype.h>
#include <stdint.h>
#include <string.h>

/* ============================================================================
 * Bitcoin Mainnet Address Validation (100% Parity with stack1-poc/btc-address.ts)
 *   - BIP-173 Bech32 (witness v0: P2WPKH 20B / P2WSH 32B)
 *   - BIP-350 Bech32m (witness v1..v16: P2TR 32B / future v2..v16)
 *   - Base58Check (P2PKH '1' version 0x00 / P2SH '3' version 0x05 via SHA-256d)
 * ============================================================================ */

static const uint32_t SHA256_K[64] = {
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

static inline uint32_t rotr32(uint32_t x, uint32_t n) {
    return (x >> n) | (x << (32u - n));
}

static void sha256_compress(uint32_t state[8], const uint8_t block[64]) {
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
        uint32_t s0 = rotr32(w15, 7u) ^ rotr32(w15, 18u) ^ (w15 >> 3u);
        uint32_t s1 = rotr32(w2, 17u) ^ rotr32(w2, 19u) ^ (w2 >> 10u);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }

    uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
    uint32_t e = state[4], f = state[5], g = state[6], h = state[7];
    for (int i = 0; i < 64; ++i) {
        uint32_t S1 = rotr32(e, 6u) ^ rotr32(e, 11u) ^ rotr32(e, 25u);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t t1 = h + S1 + ch + SHA256_K[i] + w[i];
        uint32_t S0 = rotr32(a, 2u) ^ rotr32(a, 13u) ^ rotr32(a, 22u);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t t2 = S0 + maj;
        h = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }
    state[0] += a; state[1] += b; state[2] += c; state[3] += d;
    state[4] += e; state[5] += f; state[6] += g; state[7] += h;
}

void kng_sha256(uint8_t out32[32], const uint8_t *data, size_t len) {
    uint32_t state[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
    };
    size_t off = 0;
    while (len - off >= 64) {
        sha256_compress(state, data + off);
        off += 64;
    }
    uint8_t tail[128];
    memset(tail, 0, sizeof(tail));
    size_t rem = len - off;
    if (rem > 0) memcpy(tail, data + off, rem);
    tail[rem] = 0x80u;
    size_t total_blocks = (rem + 9 <= 64) ? 1 : 2;
    uint64_t bit_len = (uint64_t)len * 8ULL;
    size_t len_off = total_blocks * 64 - 8;
    for (int i = 0; i < 8; ++i) {
        tail[len_off + (size_t)i] = (uint8_t)(bit_len >> (56 - i * 8));
    }
    sha256_compress(state, tail);
    if (total_blocks == 2) sha256_compress(state, tail + 64);

    for (int i = 0; i < 8; ++i) {
        out32[i * 4]     = (uint8_t)(state[i] >> 24);
        out32[i * 4 + 1] = (uint8_t)(state[i] >> 16);
        out32[i * 4 + 2] = (uint8_t)(state[i] >> 8);
        out32[i * 4 + 3] = (uint8_t)(state[i]);
    }
}

/* ==================== Bech32 / Bech32m ==================== */

static int bech32_char_val(char c) {
    static const char *CHARSET = "qpzry9x8gf2tvdw0s3jn54khce6mua7l";
    for (int i = 0; i < 32; ++i) {
        if (CHARSET[i] == c) return i;
    }
    return -1;
}

static uint32_t bech32_polymod(const uint8_t *vals, size_t n) {
    static const uint32_t GEN[5] = {
        0x3b6a57b2u, 0x26508e6du, 0x1ea119fau, 0x3d4233ddu, 0x2a1462b3u
    };
    uint32_t chk = 1u;
    for (size_t i = 0; i < n; ++i) {
        uint32_t b = chk >> 25u;
        chk = ((chk & 0x1ffffffu) << 5u) ^ (uint32_t)vals[i];
        for (int j = 0; j < 5; ++j) {
            if ((b >> (uint32_t)j) & 1u) {
                chk ^= GEN[j];
            }
        }
    }
    return chk;
}

static bool is_valid_bech32_mainnet(const char *raw, size_t len) {
    if (len < 14 || len > 90) return false;
    bool has_lower = false, has_upper = false;
    char lower[96];
    for (size_t i = 0; i < len; ++i) {
        unsigned char ch = (unsigned char)raw[i];
        if (ch < 33 || ch > 126) return false;
        if (ch >= 'a' && ch <= 'z') has_lower = true;
        if (ch >= 'A' && ch <= 'Z') has_upper = true;
        lower[i] = (char)tolower(ch);
    }
    lower[len] = '\0';
    if (has_lower && has_upper) return false;
    if (lower[0] != 'b' || lower[1] != 'c' || lower[2] != '1') return false;

    size_t data_len = len - 3;
    if (data_len < 7 || data_len > 87) return false;

    uint8_t poly_in[5 + 90];
    /* HRP "bc" expanded: [3, 3, 0, 2, 3] */
    poly_in[0] = 3; poly_in[1] = 3; poly_in[2] = 0; poly_in[3] = 2; poly_in[4] = 3;
    for (size_t i = 0; i < data_len; ++i) {
        int v = bech32_char_val(lower[3 + i]);
        if (v < 0) return false;
        poly_in[5 + i] = (uint8_t)v;
    }

    uint8_t witness_ver = poly_in[5];
    if (witness_ver > 16) return false;
    uint32_t expected_const = (witness_ver == 0) ? 1u : 0x2bc830a3u;
    if (bech32_polymod(poly_in, 5 + data_len) != expected_const) return false;

    /* Convert 5-bit payload (excluding version and 6-char checksum) to 8-bit bytes */
    uint32_t acc = 0, bits = 0;
    size_t prog_len = 0;
    for (size_t i = 1; i < data_len - 6; ++i) {
        acc = (acc << 5u) | poly_in[5 + i];
        bits += 5u;
        while (bits >= 8u) {
            bits -= 8u;
            prog_len++;
        }
    }
    if (bits >= 5u || ((acc << (8u - bits)) & 0xffu) != 0u) return false;

    if (prog_len < 2 || prog_len > 40) return false;
    if (witness_ver == 0) return (prog_len == 20 || prog_len == 32);
    if (witness_ver == 1) return (prog_len == 32);
    return true;
}

/* ==================== Base58Check ==================== */

static int base58_char_val(char c) {
    static const char *ALPHA = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz";
    for (int i = 0; i < 58; ++i) {
        if (ALPHA[i] == c) return i;
    }
    return -1;
}

static bool is_valid_base58_mainnet(const char *raw, size_t len) {
    if (len < 26 || len > 35) return false;
    if (raw[0] != '1' && raw[0] != '3') return false;

    uint8_t bytes[25];
    memset(bytes, 0, sizeof(bytes));
    for (size_t i = 0; i < len; ++i) {
        int digit = base58_char_val(raw[i]);
        if (digit < 0) return false;
        uint32_t carry = (uint32_t)digit;
        for (int j = 24; j >= 0; --j) {
            carry += 58u * (uint32_t)bytes[j];
            bytes[j] = (uint8_t)(carry & 0xffu);
            carry >>= 8u;
        }
        if (carry != 0u) return false;
    }

    /* Check matching leading '1's <-> leading 0x00 bytes */
    size_t lead_ones = 0;
    while (lead_ones < len && raw[lead_ones] == '1') lead_ones++;
    size_t lead_zeros = 0;
    while (lead_zeros < 25 && bytes[lead_zeros] == 0) lead_zeros++;
    if (lead_ones != lead_zeros) return false;

    if (bytes[0] != 0x00u && bytes[0] != 0x05u) return false;

    uint8_t h1[32], h2[32];
    kng_sha256(h1, bytes, 21);
    kng_sha256(h2, h1, 32);
    return memcmp(bytes + 21, h2, 4) == 0;
}

static const char *trim_bounds(const char *s, size_t *out_len) {
    if (!s) { *out_len = 0; return ""; }
    while (*s && isspace((unsigned char)*s)) s++;
    size_t len = strlen(s);
    while (len > 0 && isspace((unsigned char)s[len - 1])) len--;
    *out_len = len;
    return s;
}

bool kng_btc_address_valid(const char *address) {
    size_t len = 0;
    const char *s = trim_bounds(address, &len);
    if (len == 0 || len > 90) return false;
    if (len >= 3 && tolower((unsigned char)s[0]) == 'b'
                 && tolower((unsigned char)s[1]) == 'c'
                 && s[2] == '1') {
        return is_valid_bech32_mainnet(s, len);
    }
    return is_valid_base58_mainnet(s, len);
}

bool kng_btc_address_normalize(char *out, size_t out_cap, const char *address) {
    size_t len = 0;
    const char *s = trim_bounds(address, &len);
    if (len == 0 || len + 1 > out_cap || !kng_btc_address_valid(address)) {
        return false;
    }
    bool is_bc1 = (len >= 3 && tolower((unsigned char)s[0]) == 'b'
                            && tolower((unsigned char)s[1]) == 'c'
                            && s[2] == '1');
    for (size_t i = 0; i < len; ++i) {
        out[i] = is_bc1 ? (char)tolower((unsigned char)s[i]) : s[i];
    }
    out[len] = '\0';
    return true;
}
