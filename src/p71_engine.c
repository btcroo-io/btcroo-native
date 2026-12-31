#if defined(__APPLE__)
#  ifndef _DARWIN_C_SOURCE
#    define _DARWIN_C_SOURCE
#  endif
#elif !defined(_WIN32)
#  ifndef _POSIX_C_SOURCE
#    define _POSIX_C_SOURCE 200809L
#  endif
#endif

#include "p71_engine.h"

#if defined(_MSC_VER) && !defined(__builtin_expect)
#define __builtin_expect(expr, val) (expr)
#endif

#include <ctype.h>
#include <errno.h>
#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if !defined(P71_FORCE_PORTABLE_TEST) && defined(__aarch64__) && (defined(__ARM_NEON) || defined(__ARM_NEON__))
#  include <arm_neon.h>
#  define P71_HAS_NEON 1
#else
#  define P71_HAS_NEON 0
#endif

#if !defined(P71_FORCE_PORTABLE_TEST) && !P71_HAS_NEON && (defined(__SSE2__) || defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2))
#  include <emmintrin.h>
#  define P71_HAS_SSE2 1
#else
#  define P71_HAS_SSE2 0
#endif

#if !defined(P71_FORCE_PORTABLE_TEST) && (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
#  include <immintrin.h>
#  define P71_HAS_X86_RUNTIME_SIMD 1
#else
#  define P71_HAS_X86_RUNTIME_SIMD 0
#endif

#define P71_HAS_SIMD4 (P71_HAS_NEON || P71_HAS_SSE2)

#if P71_HAS_NEON && defined(__aarch64__) && defined(__ARM_FEATURE_SHA2)
#  define P71_HAS_ARM_SHA2 1
#else
#  define P71_HAS_ARM_SHA2 0
#endif

#if defined(_WIN32)
#  define WIN32_LEAN_AND_MEAN
#  include <windows.h>
typedef volatile int      p71_atomic_int_t;
typedef volatile uint64_t p71_atomic_u64_t;
#  define P71_ATOMIC_INIT(p, v)    (*(p) = (v))
#  define P71_ATOMIC_LOAD(p)       (*(p))
#  define P71_ATOMIC_STORE(p, v)   (*(p) = (v))
#  define P71_ATOMIC_ADD_U64(p, v) (*(p) += (v))
#else
#  include <pthread.h>
#  include <stdatomic.h>
#  include <time.h>
#  include <unistd.h>
typedef atomic_int           p71_atomic_int_t;
typedef atomic_uint_fast64_t p71_atomic_u64_t;
#  define P71_ATOMIC_INIT(p, v)    atomic_init((p), (v))
#  define P71_ATOMIC_LOAD(p)       atomic_load_explicit((p), memory_order_relaxed)
#  define P71_ATOMIC_STORE(p, v)   atomic_store_explicit((p), (v), memory_order_release)
#  define P71_ATOMIC_ADD_U64(p, v) atomic_fetch_add_explicit((p), (v), memory_order_relaxed)
#endif

/* ============================================================================
 * Global Stop Signal & Timing / OS Helpers
 * ============================================================================ */

static p71_atomic_int_t g_p71_stop = 0;

void p71_request_stop(void) {
    P71_ATOMIC_STORE(&g_p71_stop, 1);
}

void p71_clear_stop(void) {
    P71_ATOMIC_STORE(&g_p71_stop, 0);
}

bool p71_stop_requested(void) {
    return P71_ATOMIC_LOAD(&g_p71_stop) != 0;
}

static double p71_now_ms(void) {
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

static uint32_t p71_detect_cpus(void) {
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

static uint64_t p71_os_seed64(void) {
    uint64_t s = 0ULL;
#if !defined(_WIN32)
    FILE *f = fopen("/dev/urandom", "rb");
    if (f) {
        if (fread(&s, 1, sizeof(s), f) == sizeof(s)) {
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
    return (s != 0ULL) ? s : 0x71b7c0071ULL;
}

static inline uint64_t p71_splitmix64(uint64_t *state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

/* ============================================================================
 * 256-Bit Unsigned Scalar Helpers & Base58Check / WIF Encoding
 * ============================================================================ */

static void u256_set_pow2(kng_fe256_t *out, uint32_t bit) {
    kng_fe_zero(out);
    if (bit < 256u) {
        out->d[bit / 32u] = 1u << (bit % 32u);
    }
}

static void u256_set_mask_bits(kng_fe256_t *out, uint32_t bits) {
    kng_fe_zero(out);
    for (uint32_t b = 0u; b < bits && b < 256u; ++b) {
        out->d[b / 32u] |= (1u << (b % 32u));
    }
}

static bool u256_add_u64(kng_fe256_t *out, const kng_fe256_t *a, uint64_t v) {
    uint64_t carry = 0ULL;
    uint32_t rhs[8] = { (uint32_t)v, (uint32_t)(v >> 32), 0u, 0u, 0u, 0u, 0u, 0u };
    for (int i = 0; i < 8; ++i) {
        uint64_t s = (uint64_t)a->d[i] + (uint64_t)rhs[i] + carry;
        out->d[i] = (uint32_t)s;
        carry = s >> 32;
    }
    return carry == 0ULL;
}

static bool u256_add(kng_fe256_t *out, const kng_fe256_t *a, const kng_fe256_t *b) {
    uint64_t carry = 0ULL;
    for (int i = 0; i < 8; ++i) {
        uint64_t s = (uint64_t)a->d[i] + (uint64_t)b->d[i] + carry;
        out->d[i] = (uint32_t)s;
        carry = s >> 32;
    }
    return carry == 0ULL;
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

static bool u256_fits_u64(const kng_fe256_t *a, uint64_t *out_v) {
    if ((a->d[2] | a->d[3] | a->d[4] | a->d[5] | a->d[6] | a->d[7]) != 0u) return false;
    *out_v = ((uint64_t)a->d[1] << 32) | (uint64_t)a->d[0];
    return true;
}

static void u256_shl(kng_fe256_t *out, const kng_fe256_t *a, uint32_t shift) {
    const kng_fe256_t in = *a;
    kng_fe_zero(out);
    if (shift >= 256u) return;
    uint32_t word_s = shift / 32u;
    uint32_t bit_s  = shift % 32u;
    for (uint32_t src = 0u; src < 8u - word_s; ++src) {
        uint32_t val = in.d[src] << bit_s;
        if (bit_s > 0u && src >= 1u && src < 8u) {
            val |= in.d[src - 1u] >> (32u - bit_s);
        }
        out->d[src + word_s] = val;
    }
}

static void u256_shr(kng_fe256_t *out, const kng_fe256_t *a, uint32_t shift) {
    kng_fe_zero(out);
    if (shift >= 256u) return;
    uint32_t word_s = shift / 32u;
    uint32_t bit_s  = shift % 32u;
    for (uint32_t dst = 0u; dst + word_s < 8u; ++dst) {
        uint32_t src = dst + word_s;
        uint32_t val = a->d[src] >> bit_s;
        if (bit_s > 0u && src + 1u < 8u) {
            val |= a->d[src + 1u] << (32u - bit_s);
        }
        out->d[dst] = val;
    }
}

static uint32_t u256_bitlen(const kng_fe256_t *a) {
    for (int i = 7; i >= 0; --i) {
        if (a->d[i] != 0u) {
            uint32_t w = a->d[i];
            uint32_t b = 0u;
            while (w > 0u) { w >>= 1; b++; }
            return (uint32_t)i * 32u + b;
        }
    }
    return 0u;
}

static void u256_mod_random(kng_fe256_t *out, const kng_fe256_t *bound, uint64_t *rng_state) {
    if (kng_fe_is_zero(bound)) {
        kng_fe_zero(out);
        return;
    }
    uint32_t bl = u256_bitlen(bound);
    kng_fe256_t mask;
    u256_set_mask_bits(&mask, bl);
    for (int tries = 0; tries < 256; ++tries) {
        kng_fe256_t cand;
        for (int i = 0; i < 4; ++i) {
            uint64_t r = p71_splitmix64(rng_state);
            cand.d[2 * i]     = (uint32_t)r;
            cand.d[2 * i + 1] = (uint32_t)(r >> 32);
        }
        for (int i = 0; i < 8; ++i) cand.d[i] &= mask.d[i];
        if (kng_fe_cmp(&cand, bound) < 0) {
            *out = cand;
            return;
        }
    }
    kng_fe_zero(out);
}

void p71_u256_to_compact_hex(char out65[65], const kng_fe256_t *k) {
    char full[65];
    kng_fe_to_hex(full, k);
    const char *p = full;
    while (*p == '0' && p[1] != '\0') p++;
    snprintf(out65, 65, "%s", p);
}

static const char P71_B58_ALPHA[] =
    "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz";

static int p71_b58_val(char c) {
    for (int i = 0; i < 58; ++i) {
        if (P71_B58_ALPHA[i] == c) return i;
    }
    return -1;
}

static bool p71_b58check_encode(char *out, size_t out_cap, const uint8_t *payload, size_t len) {
    if (!out || !payload || len == 0u || len > 48u) return false;
    uint8_t buf[64];
    memcpy(buf, payload, len);
    uint8_t h1[32], h2[32];
    kng_sha256(h1, buf, len);
    kng_sha256(h2, h1, 32u);
    memcpy(buf + len, h2, 4u);
    size_t total = len + 4u;

    size_t zeros = 0u;
    while (zeros < total && buf[zeros] == 0u) zeros++;

    char tmp[128];
    size_t tmp_len = 0u;
    size_t start = zeros;
    while (start < total) {
        uint32_t rem = 0u;
        for (size_t i = start; i < total; ++i) {
            uint32_t acc = (rem << 8) | (uint32_t)buf[i];
            buf[i] = (uint8_t)(acc / 58u);
            rem = acc % 58u;
        }
        if (tmp_len >= sizeof(tmp)) return false;
        tmp[tmp_len++] = P71_B58_ALPHA[rem];
        while (start < total && buf[start] == 0u) start++;
    }
    if (zeros + tmp_len + 1u > out_cap) return false;
    size_t pos = 0u;
    for (size_t i = 0u; i < zeros; ++i) out[pos++] = '1';
    for (size_t i = 0u; i < tmp_len; ++i) out[pos++] = tmp[tmp_len - 1u - i];
    out[pos] = '\0';
    return true;
}

bool p71_decode_p2pkh_address(uint8_t out_h160[20], const char *address) {
    if (!out_h160 || !address) return false;
    while (*address && isspace((unsigned char)*address)) address++;
    size_t len = strlen(address);
    while (len > 0u && isspace((unsigned char)address[len - 1u])) len--;
    if (len < 26u || len > 35u || address[0] != '1') return false;

    uint8_t bytes[25];
    memset(bytes, 0, sizeof(bytes));
    for (size_t i = 0u; i < len; ++i) {
        int d = p71_b58_val(address[i]);
        if (d < 0) return false;
        uint32_t carry = (uint32_t)d;
        for (int j = 24; j >= 0; --j) {
            carry += 58u * (uint32_t)bytes[j];
            bytes[j] = (uint8_t)(carry & 0xFFu);
            carry >>= 8;
        }
        if (carry != 0u) return false;
    }
    size_t lead_ones = 0u;
    while (lead_ones < len && address[lead_ones] == '1') lead_ones++;
    size_t lead_zeros = 0u;
    while (lead_zeros < 25u && bytes[lead_zeros] == 0u) lead_zeros++;
    if (lead_ones != lead_zeros || bytes[0] != 0x00u) return false;

    uint8_t h1[32], h2[32];
    kng_sha256(h1, bytes, 21u);
    kng_sha256(h2, h1, 32u);
    if (memcmp(bytes + 21, h2, 4u) != 0) return false;
    memcpy(out_h160, bytes + 1, 20u);
    return true;
}

bool p71_encode_p2pkh_address(char out_addr[40], const uint8_t h160[20]) {
    uint8_t payload[21];
    payload[0] = 0x00u;
    memcpy(payload + 1, h160, 20u);
    return p71_b58check_encode(out_addr, 40u, payload, 21u);
}

static int p71_hex_nibble(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
    if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
    return -1;
}

bool p71_parse_hash160_hex(uint8_t out_h160[20], const char *hex) {
    if (!out_h160 || !hex) return false;
    if (hex[0] == '0' && (hex[1] == 'x' || hex[1] == 'X')) hex += 2;
    if (strlen(hex) != 40u) return false;
    for (size_t i = 0u; i < 20u; ++i) {
        int hi = p71_hex_nibble(hex[2u * i]);
        int lo = p71_hex_nibble(hex[2u * i + 1u]);
        if (hi < 0 || lo < 0) return false;
        out_h160[i] = (uint8_t)((hi << 4) | lo);
    }
    return true;
}

void p71_hash160_to_hex(char out41[41], const uint8_t h160[20]) {
    static const char HEX[] = "0123456789abcdef";
    for (size_t i = 0u; i < 20u; ++i) {
        out41[2u * i]     = HEX[h160[i] >> 4];
        out41[2u * i + 1u] = HEX[h160[i] & 0x0Fu];
    }
    out41[40] = '\0';
}

bool p71_privkey_to_wif(char out_wif[64], const kng_fe256_t *k) {
    if (!out_wif || !k) return false;
    uint8_t payload[34];
    payload[0] = 0x80u;
    for (int i = 0; i < 8; ++i) {
        uint32_t w = k->d[7 - i];
        payload[1 + 4 * i]     = (uint8_t)(w >> 24);
        payload[1 + 4 * i + 1] = (uint8_t)(w >> 16);
        payload[1 + 4 * i + 2] = (uint8_t)(w >> 8);
        payload[1 + 4 * i + 3] = (uint8_t)(w);
    }
    payload[33] = 0x01u; /* compressed pubkey flag */
    return p71_b58check_encode(out_wif, 64u, payload, 34u);
}

/* ============================================================================
 * 4x64 secp256k1 Field / Point Types
 * ============================================================================ */

typedef struct { uint64_t v[4]; } p71_fe64_t;
typedef struct { p71_fe64_t x, y; uint8_t inf; } p71_aff64_t;
typedef struct { p71_fe64_t x, y, z; uint8_t inf; } p71_jac64_t;

/* ============================================================================
 * Specialized 33-Byte SHA-256 (ARMv8.2-A HW SHA2 + Unrolled Zero-Spec Scalar)
 * ============================================================================ */

#if P71_HAS_ARM_SHA2 || P71_HAS_X86_RUNTIME_SIMD
static const uint32_t P71_SHA256_K[64] __attribute__((aligned(16))) = {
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
#endif

#if P71_HAS_ARM_SHA2
static inline void p71_load_pub33_msg_neon(
    const uint64_t xv[4],
    uint32_t y_odd,
    uint32x4_t *m0,
    uint32x4_t *m1,
    uint32x4_t *m2,
    uint32x4_t *m3
) {
    const uint32_t x0 = (uint32_t)(xv[3] >> 32), x1 = (uint32_t)(xv[3]);
    const uint32_t x2 = (uint32_t)(xv[2] >> 32), x3 = (uint32_t)(xv[2]);
    const uint32_t x4 = (uint32_t)(xv[1] >> 32), x5 = (uint32_t)(xv[1]);
    const uint32_t x6 = (uint32_t)(xv[0] >> 32), x7 = (uint32_t)(xv[0]);
    const uint32x4_t v0 = {
        ((0x02u | (y_odd & 1u)) << 24) | (x0 >> 8),
        (x0 << 24) | (x1 >> 8), (x1 << 24) | (x2 >> 8), (x2 << 24) | (x3 >> 8)
    };
    const uint32x4_t v1 = {
        (x3 << 24) | (x4 >> 8), (x4 << 24) | (x5 >> 8),
        (x5 << 24) | (x6 >> 8), (x6 << 24) | (x7 >> 8)
    };
    const uint32x4_t v2 = { (x7 << 24) | 0x00800000u, 0u, 0u, 0u };
    const uint32x4_t v3 = { 0u, 0u, 0u, 0x00000108u };
    *m0 = v0; *m1 = v1; *m2 = v2; *m3 = v3;
}
#endif
#if !P71_HAS_ARM_SHA2
static inline uint32_t p71_rotr32(uint32_t x, uint32_t n) {
    return (x >> n) | (x << (32u - n));
}

static inline uint32_t p71_bswap32(uint32_t x) {
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_bswap32(x);
#else
    return ((x & 0xFFu) << 24) | ((x & 0xFF00u) << 8)
         | ((x & 0xFF0000u) >> 8) | ((x >> 24) & 0xFFu);
#endif
}

#define P71_SHA_S0(x) (p71_rotr32((x), 7u) ^ p71_rotr32((x), 18u) ^ ((x) >> 3))
#define P71_SHA_S1(x) (p71_rotr32((x), 17u) ^ p71_rotr32((x), 19u) ^ ((x) >> 10))
#define P71_SHA_R(A, B, C, D, E, F, G, H, WI, KI) do { \
    uint32_t _S1 = p71_rotr32((E), 6u) ^ p71_rotr32((E), 11u) ^ p71_rotr32((E), 25u); \
    uint32_t _ch = ((G) ^ ((E) & ((F) ^ (G)))); \
    uint32_t _t1 = (((H) + (KI)) + _S1 + _ch) + (WI); \
    uint32_t _S0 = p71_rotr32((A), 2u) ^ p71_rotr32((A), 13u) ^ p71_rotr32((A), 22u); \
    uint32_t _mj = (((A) & ((B) | (C))) | ((B) & (C))); \
    uint32_t _t2 = _S0 + _mj; \
    (D) += _t1; \
    (H) = _t1 + _t2; \
} while (0)
#define P71_SHA_R_NOW(A, B, C, D, E, F, G, H, KI) do { \
    uint32_t _S1 = p71_rotr32((E), 6u) ^ p71_rotr32((E), 11u) ^ p71_rotr32((E), 25u); \
    uint32_t _ch = ((G) ^ ((E) & ((F) ^ (G)))); \
    uint32_t _t1 = ((H) + (KI)) + _S1 + _ch; \
    uint32_t _S0 = p71_rotr32((A), 2u) ^ p71_rotr32((A), 13u) ^ p71_rotr32((A), 22u); \
    uint32_t _mj = (((A) & ((B) | (C))) | ((B) & (C))); \
    uint32_t _t2 = _S0 + _mj; \
    (D) += _t1; \
    (H) = _t1 + _t2; \
} while (0)
#endif

static inline uint32_t p71_rotl32(uint32_t x, uint32_t n) {
    return (x << n) | (x >> (32u - n));
}

/* Compute SHA-256 of 33-byte compressed pubkey (from big-endian x words + y_odd),
 * returning 8 little-endian 32-bit words ready directly for RIPEMD-160! */
static inline void p71_sha256_pub33_to_le8(
    uint32_t out_le[8],
    const uint64_t xv[4],
    uint32_t y_odd
) {
#if P71_HAS_ARM_SHA2
    const uint32x4_t iv0 = { 0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au };
    const uint32x4_t iv1 = { 0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u };
    uint32x4_t s0 = iv0, s1 = iv1;
    uint32x4_t m0, m1, m2, m3;
    p71_load_pub33_msg_neon(xv, y_odd, &m0, &m1, &m2, &m3);
    uint32x4_t t0, t1, sp;

#define P71_SHA2_R4(M_CUR, K_OFF) do { \
    t0 = vaddq_u32((M_CUR), vld1q_u32(P71_SHA256_K + (K_OFF))); \
    sp = s0; s0 = vsha256hq_u32(s0, s1, t0); s1 = vsha256h2q_u32(s1, sp, t0); \
} while (0)

#define P71_SHA2_R4_UPD(M_A, M_B, M_C, M_D, K_OFF) do { \
    t0 = vaddq_u32((M_A), vld1q_u32(P71_SHA256_K + (K_OFF))); \
    t1 = vsha256su0q_u32((M_A), (M_B)); \
    sp = s0; s0 = vsha256hq_u32(s0, s1, t0); s1 = vsha256h2q_u32(s1, sp, t0); \
    (M_A) = vsha256su1q_u32(t1, (M_C), (M_D)); \
} while (0)

    P71_SHA2_R4_UPD(m0, m1, m2, m3,  0); P71_SHA2_R4_UPD(m1, m2, m3, m0,  4);
    P71_SHA2_R4_UPD(m2, m3, m0, m1,  8); P71_SHA2_R4_UPD(m3, m0, m1, m2, 12);
    P71_SHA2_R4_UPD(m0, m1, m2, m3, 16); P71_SHA2_R4_UPD(m1, m2, m3, m0, 20);
    P71_SHA2_R4_UPD(m2, m3, m0, m1, 24); P71_SHA2_R4_UPD(m3, m0, m1, m2, 28);
    P71_SHA2_R4_UPD(m0, m1, m2, m3, 32); P71_SHA2_R4_UPD(m1, m2, m3, m0, 36);
    P71_SHA2_R4_UPD(m2, m3, m0, m1, 40); P71_SHA2_R4_UPD(m3, m0, m1, m2, 44);
    P71_SHA2_R4(m0, 48); P71_SHA2_R4(m1, 52); P71_SHA2_R4(m2, 56); P71_SHA2_R4(m3, 60);

#undef P71_SHA2_R4
#undef P71_SHA2_R4_UPD

    s0 = vaddq_u32(s0, iv0);
    s1 = vaddq_u32(s1, iv1);
    s0 = vreinterpretq_u32_u8(vrev32q_u8(vreinterpretq_u8_u32(s0)));
    s1 = vreinterpretq_u32_u8(vrev32q_u8(vreinterpretq_u8_u32(s1)));
    vst1q_u32(out_le,      s0);
    vst1q_u32(out_le + 4u, s1);
#else
    const uint32_t x0 = (uint32_t)(xv[3] >> 32), x1 = (uint32_t)(xv[3]);
    const uint32_t x2 = (uint32_t)(xv[2] >> 32), x3 = (uint32_t)(xv[2]);
    const uint32_t x4 = (uint32_t)(xv[1] >> 32), x5 = (uint32_t)(xv[1]);
    const uint32_t x6 = (uint32_t)(xv[0] >> 32), x7 = (uint32_t)(xv[0]);

    uint32_t w0 = ((0x02u | (y_odd & 1u)) << 24) | (x0 >> 8);
    uint32_t w1 = (x0 << 24) | (x1 >> 8);
    uint32_t w2 = (x1 << 24) | (x2 >> 8);
    uint32_t w3 = (x2 << 24) | (x3 >> 8);
    uint32_t w4 = (x3 << 24) | (x4 >> 8);
    uint32_t w5 = (x4 << 24) | (x5 >> 8);
    uint32_t w6 = (x5 << 24) | (x6 >> 8);
    uint32_t w7 = (x6 << 24) | (x7 >> 8);
    uint32_t w8 = (x7 << 24) | 0x00800000u;

    /* Round 0: compile-time constant IV collapse (2 adds total) */
    const uint32_t r0_s1  = p71_rotr32(0x510e527fu, 6u) ^ p71_rotr32(0x510e527fu, 11u) ^ p71_rotr32(0x510e527fu, 25u);
    const uint32_t r0_ch  = 0x1f83d9abu ^ (0x510e527fu & (0x9b05688cu ^ 0x1f83d9abu));
    const uint32_t r0_t1c = 0x5be0cd19u + r0_s1 + r0_ch + 0x428a2f98u;
    const uint32_t r0_s0  = p71_rotr32(0x6a09e667u, 2u) ^ p71_rotr32(0x6a09e667u, 13u) ^ p71_rotr32(0x6a09e667u, 22u);
    const uint32_t r0_mj  = (0x6a09e667u & (0xbb67ae85u | 0x3c6ef372u)) | (0xbb67ae85u & 0x3c6ef372u);
    const uint32_t r0_t2c = r0_s0 + r0_mj;

    uint32_t a = 0x6a09e667u, b = 0xbb67ae85u, c = 0x3c6ef372u;
    uint32_t d = (0xa54ff53au + r0_t1c) + w0;
    uint32_t e = 0x510e527fu, f = 0x9b05688cu, g = 0x1f83d9abu;
    uint32_t h = (r0_t1c + r0_t2c) + w0;

    /* Rounds 1..15: drops W[9..14]=0, folds W[15]=0x108 */
    P71_SHA_R(h, a, b, c, d, e, f, g, w1, 0x71374491u);
    P71_SHA_R(g, h, a, b, c, d, e, f, w2, 0xb5c0fbcfu);
    P71_SHA_R(f, g, h, a, b, c, d, e, w3, 0xe9b5dba5u);
    P71_SHA_R(e, f, g, h, a, b, c, d, w4, 0x3956c25bu);
    P71_SHA_R(d, e, f, g, h, a, b, c, w5, 0x59f111f1u);
    P71_SHA_R(c, d, e, f, g, h, a, b, w6, 0x923f82a4u);
    P71_SHA_R(b, c, d, e, f, g, h, a, w7, 0xab1c5ed5u);
    P71_SHA_R(a, b, c, d, e, f, g, h, w8, 0xd807aa98u);
    P71_SHA_R_NOW(h, a, b, c, d, e, f, g, 0x12835b01u);
    P71_SHA_R_NOW(g, h, a, b, c, d, e, f, 0x243185beu);
    P71_SHA_R_NOW(f, g, h, a, b, c, d, e, 0x550c7dc3u);
    P71_SHA_R_NOW(e, f, g, h, a, b, c, d, 0x72be5d74u);
    P71_SHA_R_NOW(d, e, f, g, h, a, b, c, 0x80deb1feu);
    P71_SHA_R_NOW(c, d, e, f, g, h, a, b, 0x9bdc06a7u);
    P71_SHA_R_NOW(b, c, d, e, f, g, h, a, 0xc19bf174u + 0x00000108u);

    /* Rounds 16..31: 16-register expansion eliminating W[9..14]=0 and folding W[15]=0x108 */
    w0 += P71_SHA_S0(w1);
    P71_SHA_R(a, b, c, d, e, f, g, h, w0, 0xe49b69c1u);
    w1 += P71_SHA_S0(w2) + P71_SHA_S1(0x00000108u);
    P71_SHA_R(h, a, b, c, d, e, f, g, w1, 0xefbe4786u);
    w2 += P71_SHA_S0(w3) + P71_SHA_S1(w0);
    P71_SHA_R(g, h, a, b, c, d, e, f, w2, 0x0fc19dc6u);
    w3 += P71_SHA_S0(w4) + P71_SHA_S1(w1);
    P71_SHA_R(f, g, h, a, b, c, d, e, w3, 0x240ca1ccu);
    w4 += P71_SHA_S0(w5) + P71_SHA_S1(w2);
    P71_SHA_R(e, f, g, h, a, b, c, d, w4, 0x2de92c6fu);
    w5 += P71_SHA_S0(w6) + P71_SHA_S1(w3);
    P71_SHA_R(d, e, f, g, h, a, b, c, w5, 0x4a7484aau);
    w6 += P71_SHA_S0(w7) + 0x00000108u + P71_SHA_S1(w4);
    P71_SHA_R(c, d, e, f, g, h, a, b, w6, 0x5cb0a9dcu);
    w7 += P71_SHA_S0(w8) + w0 + P71_SHA_S1(w5);
    P71_SHA_R(b, c, d, e, f, g, h, a, w7, 0x76f988dau);
    w8 += w1 + P71_SHA_S1(w6);
    P71_SHA_R(a, b, c, d, e, f, g, h, w8, 0x983e5152u);
    uint32_t w9  = w2 + P71_SHA_S1(w7);
    P71_SHA_R(h, a, b, c, d, e, f, g, w9,  0xa831c66du);
    uint32_t w10 = w3 + P71_SHA_S1(w8);
    P71_SHA_R(g, h, a, b, c, d, e, f, w10, 0xb00327c8u);
    uint32_t w11 = w4 + P71_SHA_S1(w9);
    P71_SHA_R(f, g, h, a, b, c, d, e, w11, 0xbf597fc7u);
    uint32_t w12 = w5 + P71_SHA_S1(w10);
    P71_SHA_R(e, f, g, h, a, b, c, d, w12, 0xc6e00bf3u);
    uint32_t w13 = w6 + P71_SHA_S1(w11);
    P71_SHA_R(d, e, f, g, h, a, b, c, w13, 0xd5a79147u);
    uint32_t w14 = P71_SHA_S0(0x00000108u) + w7 + P71_SHA_S1(w12);
    P71_SHA_R(c, d, e, f, g, h, a, b, w14, 0x06ca6351u);
    uint32_t w15 = 0x00000108u + P71_SHA_S0(w0) + w8 + P71_SHA_S1(w13);
    P71_SHA_R(b, c, d, e, f, g, h, a, w15, 0x14292967u);

    /* Rounds 32..63: unrolled 16-register schedule ring */
    w0  += P71_SHA_S0(w1)  + w9  + P71_SHA_S1(w14); P71_SHA_R(a, b, c, d, e, f, g, h, w0,  0x27b70a85u);
    w1  += P71_SHA_S0(w2)  + w10 + P71_SHA_S1(w15); P71_SHA_R(h, a, b, c, d, e, f, g, w1,  0x2e1b2138u);
    w2  += P71_SHA_S0(w3)  + w11 + P71_SHA_S1(w0);  P71_SHA_R(g, h, a, b, c, d, e, f, w2,  0x4d2c6dfcu);
    w3  += P71_SHA_S0(w4)  + w12 + P71_SHA_S1(w1);  P71_SHA_R(f, g, h, a, b, c, d, e, w3,  0x53380d13u);
    w4  += P71_SHA_S0(w5)  + w13 + P71_SHA_S1(w2);  P71_SHA_R(e, f, g, h, a, b, c, d, w4,  0x650a7354u);
    w5  += P71_SHA_S0(w6)  + w14 + P71_SHA_S1(w3);  P71_SHA_R(d, e, f, g, h, a, b, c, w5,  0x766a0abbu);
    w6  += P71_SHA_S0(w7)  + w15 + P71_SHA_S1(w4);  P71_SHA_R(c, d, e, f, g, h, a, b, w6,  0x81c2c92eu);
    w7  += P71_SHA_S0(w8)  + w0  + P71_SHA_S1(w5);  P71_SHA_R(b, c, d, e, f, g, h, a, w7,  0x92722c85u);
    w8  += P71_SHA_S0(w9)  + w1  + P71_SHA_S1(w6);  P71_SHA_R(a, b, c, d, e, f, g, h, w8,  0xa2bfe8a1u);
    w9  += P71_SHA_S0(w10) + w2  + P71_SHA_S1(w7);  P71_SHA_R(h, a, b, c, d, e, f, g, w9,  0xa81a664bu);
    w10 += P71_SHA_S0(w11) + w3  + P71_SHA_S1(w8);  P71_SHA_R(g, h, a, b, c, d, e, f, w10, 0xc24b8b70u);
    w11 += P71_SHA_S0(w12) + w4  + P71_SHA_S1(w9);  P71_SHA_R(f, g, h, a, b, c, d, e, w11, 0xc76c51a3u);
    w12 += P71_SHA_S0(w13) + w5  + P71_SHA_S1(w10); P71_SHA_R(e, f, g, h, a, b, c, d, w12, 0xd192e819u);
    w13 += P71_SHA_S0(w14) + w6  + P71_SHA_S1(w11); P71_SHA_R(d, e, f, g, h, a, b, c, w13, 0xd6990624u);
    w14 += P71_SHA_S0(w15) + w7  + P71_SHA_S1(w12); P71_SHA_R(c, d, e, f, g, h, a, b, w14, 0xf40e3585u);
    w15 += P71_SHA_S0(w0)  + w8  + P71_SHA_S1(w13); P71_SHA_R(b, c, d, e, f, g, h, a, w15, 0x106aa070u);

    w0  += P71_SHA_S0(w1)  + w9  + P71_SHA_S1(w14); P71_SHA_R(a, b, c, d, e, f, g, h, w0,  0x19a4c116u);
    w1  += P71_SHA_S0(w2)  + w10 + P71_SHA_S1(w15); P71_SHA_R(h, a, b, c, d, e, f, g, w1,  0x1e376c08u);
    w2  += P71_SHA_S0(w3)  + w11 + P71_SHA_S1(w0);  P71_SHA_R(g, h, a, b, c, d, e, f, w2,  0x2748774cu);
    w3  += P71_SHA_S0(w4)  + w12 + P71_SHA_S1(w1);  P71_SHA_R(f, g, h, a, b, c, d, e, w3,  0x34b0bcb5u);
    w4  += P71_SHA_S0(w5)  + w13 + P71_SHA_S1(w2);  P71_SHA_R(e, f, g, h, a, b, c, d, w4,  0x391c0cb3u);
    w5  += P71_SHA_S0(w6)  + w14 + P71_SHA_S1(w3);  P71_SHA_R(d, e, f, g, h, a, b, c, w5,  0x4ed8aa4au);
    w6  += P71_SHA_S0(w7)  + w15 + P71_SHA_S1(w4);  P71_SHA_R(c, d, e, f, g, h, a, b, w6,  0x5b9cca4fu);
    w7  += P71_SHA_S0(w8)  + w0  + P71_SHA_S1(w5);  P71_SHA_R(b, c, d, e, f, g, h, a, w7,  0x682e6ff3u);
    w8  += P71_SHA_S0(w9)  + w1  + P71_SHA_S1(w6);  P71_SHA_R(a, b, c, d, e, f, g, h, w8,  0x748f82eeu);
    w9  += P71_SHA_S0(w10) + w2  + P71_SHA_S1(w7);  P71_SHA_R(h, a, b, c, d, e, f, g, w9,  0x78a5636fu);
    w10 += P71_SHA_S0(w11) + w3  + P71_SHA_S1(w8);  P71_SHA_R(g, h, a, b, c, d, e, f, w10, 0x84c87814u);
    w11 += P71_SHA_S0(w12) + w4  + P71_SHA_S1(w9);  P71_SHA_R(f, g, h, a, b, c, d, e, w11, 0x8cc70208u);
    w12 += P71_SHA_S0(w13) + w5  + P71_SHA_S1(w10); P71_SHA_R(e, f, g, h, a, b, c, d, w12, 0x90befffau);
    w13 += P71_SHA_S0(w14) + w6  + P71_SHA_S1(w11); P71_SHA_R(d, e, f, g, h, a, b, c, w13, 0xa4506cebu);
    w14 += P71_SHA_S0(w15) + w7  + P71_SHA_S1(w12); P71_SHA_R(c, d, e, f, g, h, a, b, w14, 0xbef9a3f7u);
    /* Round 63: r63_iv4 fusion absorbs IV[4] (0x510e527fu) into K[63] (-1 ADD32) */
    w15 += P71_SHA_S0(w0)  + w8  + P71_SHA_S1(w13); P71_SHA_R(b, c, d, e, f, g, h, a, w15, 0x177fcb71u);

    out_le[0] = p71_bswap32(0x18fb93e8u + a);
    out_le[1] = p71_bswap32(0xbb67ae85u + b);
    out_le[2] = p71_bswap32(0x3c6ef372u + c);
    out_le[3] = p71_bswap32(0xa54ff53au + d);
    out_le[4] = p71_bswap32(e);
    out_le[5] = p71_bswap32(0x9b05688cu + f);
    out_le[6] = p71_bswap32(0x1f83d9abu + g);
    out_le[7] = p71_bswap32(0x5be0cd19u + h);
#endif
}

#if !P71_HAS_ARM_SHA2
/* 2-way scalar interleaved unrolled 16-register zero-schedule Round-0-collapsed 33-byte SHA-256 */
static inline void p71_sha256_x2_pub33_to_le8(
    uint32_t out0[8],
    uint32_t out1[8],
    const uint64_t xv0[4],
    uint32_t y0,
    const uint64_t xv1[4],
    uint32_t y1
) {
    const uint32_t ax0 = (uint32_t)(xv0[3] >> 32), ax1 = (uint32_t)(xv0[3]);
    const uint32_t ax2 = (uint32_t)(xv0[2] >> 32), ax3 = (uint32_t)(xv0[2]);
    const uint32_t ax4 = (uint32_t)(xv0[1] >> 32), ax5 = (uint32_t)(xv0[1]);
    const uint32_t ax6 = (uint32_t)(xv0[0] >> 32), ax7 = (uint32_t)(xv0[0]);
    uint32_t wa0 = ((0x02u | (y0 & 1u)) << 24) | (ax0 >> 8);
    uint32_t wa1 = (ax0 << 24) | (ax1 >> 8), wa2 = (ax1 << 24) | (ax2 >> 8);
    uint32_t wa3 = (ax2 << 24) | (ax3 >> 8), wa4 = (ax3 << 24) | (ax4 >> 8);
    uint32_t wa5 = (ax4 << 24) | (ax5 >> 8), wa6 = (ax5 << 24) | (ax6 >> 8);
    uint32_t wa7 = (ax6 << 24) | (ax7 >> 8), wa8 = (ax7 << 24) | 0x00800000u;

    const uint32_t bx0 = (uint32_t)(xv1[3] >> 32), bx1 = (uint32_t)(xv1[3]);
    const uint32_t bx2 = (uint32_t)(xv1[2] >> 32), bx3 = (uint32_t)(xv1[2]);
    const uint32_t bx4 = (uint32_t)(xv1[1] >> 32), bx5 = (uint32_t)(xv1[1]);
    const uint32_t bx6 = (uint32_t)(xv1[0] >> 32), bx7 = (uint32_t)(xv1[0]);
    uint32_t wb0 = ((0x02u | (y1 & 1u)) << 24) | (bx0 >> 8);
    uint32_t wb1 = (bx0 << 24) | (bx1 >> 8), wb2 = (bx1 << 24) | (bx2 >> 8);
    uint32_t wb3 = (bx2 << 24) | (bx3 >> 8), wb4 = (bx3 << 24) | (bx4 >> 8);
    uint32_t wb5 = (bx4 << 24) | (bx5 >> 8), wb6 = (bx5 << 24) | (bx6 >> 8);
    uint32_t wb7 = (bx6 << 24) | (bx7 >> 8), wb8 = (bx7 << 24) | 0x00800000u;

    const uint32_t r0_s1  = p71_rotr32(0x510e527fu, 6u) ^ p71_rotr32(0x510e527fu, 11u) ^ p71_rotr32(0x510e527fu, 25u);
    const uint32_t r0_ch  = 0x1f83d9abu ^ (0x510e527fu & (0x9b05688cu ^ 0x1f83d9abu));
    const uint32_t r0_t1c = 0x5be0cd19u + r0_s1 + r0_ch + 0x428a2f98u;
    const uint32_t r0_s0  = p71_rotr32(0x6a09e667u, 2u) ^ p71_rotr32(0x6a09e667u, 13u) ^ p71_rotr32(0x6a09e667u, 22u);
    const uint32_t r0_mj  = (0x6a09e667u & (0xbb67ae85u | 0x3c6ef372u)) | (0xbb67ae85u & 0x3c6ef372u);
    const uint32_t r0_t2c = r0_s0 + r0_mj;

    uint32_t a0 = 0x6a09e667u, b0 = 0xbb67ae85u, c0 = 0x3c6ef372u, d0 = (0xa54ff53au + r0_t1c) + wa0;
    uint32_t e0 = 0x510e527fu, f0 = 0x9b05688cu, g0 = 0x1f83d9abu, h0 = (r0_t1c + r0_t2c) + wa0;
    uint32_t a1 = 0x6a09e667u, b1 = 0xbb67ae85u, c1 = 0x3c6ef372u, d1 = (0xa54ff53au + r0_t1c) + wb0;
    uint32_t e1 = 0x510e527fu, f1 = 0x9b05688cu, g1 = 0x1f83d9abu, h1 = (r0_t1c + r0_t2c) + wb0;

#define P71_SHA_R2(A, B, C, D, E, F, G, H, W0, W1, KI) do { \
    P71_SHA_R(A##0, B##0, C##0, D##0, E##0, F##0, G##0, H##0, (W0), (KI)); \
    P71_SHA_R(A##1, B##1, C##1, D##1, E##1, F##1, G##1, H##1, (W1), (KI)); \
} while (0)
#define P71_SHA_R2_NOW(A, B, C, D, E, F, G, H, KI) do { \
    P71_SHA_R_NOW(A##0, B##0, C##0, D##0, E##0, F##0, G##0, H##0, (KI)); \
    P71_SHA_R_NOW(A##1, B##1, C##1, D##1, E##1, F##1, G##1, H##1, (KI)); \
} while (0)

    P71_SHA_R2(h, a, b, c, d, e, f, g, wa1, wb1, 0x71374491u);
    P71_SHA_R2(g, h, a, b, c, d, e, f, wa2, wb2, 0xb5c0fbcfu);
    P71_SHA_R2(f, g, h, a, b, c, d, e, wa3, wb3, 0xe9b5dba5u);
    P71_SHA_R2(e, f, g, h, a, b, c, d, wa4, wb4, 0x3956c25bu);
    P71_SHA_R2(d, e, f, g, h, a, b, c, wa5, wb5, 0x59f111f1u);
    P71_SHA_R2(c, d, e, f, g, h, a, b, wa6, wb6, 0x923f82a4u);
    P71_SHA_R2(b, c, d, e, f, g, h, a, wa7, wb7, 0xab1c5ed5u);
    P71_SHA_R2(a, b, c, d, e, f, g, h, wa8, wb8, 0xd807aa98u);
    P71_SHA_R2_NOW(h, a, b, c, d, e, f, g, 0x12835b01u);
    P71_SHA_R2_NOW(g, h, a, b, c, d, e, f, 0x243185beu);
    P71_SHA_R2_NOW(f, g, h, a, b, c, d, e, 0x550c7dc3u);
    P71_SHA_R2_NOW(e, f, g, h, a, b, c, d, 0x72be5d74u);
    P71_SHA_R2_NOW(d, e, f, g, h, a, b, c, 0x80deb1feu);
    P71_SHA_R2_NOW(c, d, e, f, g, h, a, b, 0x9bdc06a7u);
    P71_SHA_R2_NOW(b, c, d, e, f, g, h, a, 0xc19bf174u + 0x00000108u);

    wa0 += P71_SHA_S0(wa1); wb0 += P71_SHA_S0(wb1);
    P71_SHA_R2(a, b, c, d, e, f, g, h, wa0, wb0, 0xe49b69c1u);
    wa1 += P71_SHA_S0(wa2) + P71_SHA_S1(0x00000108u); wb1 += P71_SHA_S0(wb2) + P71_SHA_S1(0x00000108u);
    P71_SHA_R2(h, a, b, c, d, e, f, g, wa1, wb1, 0xefbe4786u);
    wa2 += P71_SHA_S0(wa3) + P71_SHA_S1(wa0); wb2 += P71_SHA_S0(wb3) + P71_SHA_S1(wb0);
    P71_SHA_R2(g, h, a, b, c, d, e, f, wa2, wb2, 0x0fc19dc6u);
    wa3 += P71_SHA_S0(wa4) + P71_SHA_S1(wa1); wb3 += P71_SHA_S0(wb4) + P71_SHA_S1(wb1);
    P71_SHA_R2(f, g, h, a, b, c, d, e, wa3, wb3, 0x240ca1ccu);
    wa4 += P71_SHA_S0(wa5) + P71_SHA_S1(wa2); wb4 += P71_SHA_S0(wb5) + P71_SHA_S1(wb2);
    P71_SHA_R2(e, f, g, h, a, b, c, d, wa4, wb4, 0x2de92c6fu);
    wa5 += P71_SHA_S0(wa6) + P71_SHA_S1(wa3); wb5 += P71_SHA_S0(wb6) + P71_SHA_S1(wb3);
    P71_SHA_R2(d, e, f, g, h, a, b, c, wa5, wb5, 0x4a7484aau);
    wa6 += P71_SHA_S0(wa7) + 0x00000108u + P71_SHA_S1(wa4); wb6 += P71_SHA_S0(wb7) + 0x00000108u + P71_SHA_S1(wb4);
    P71_SHA_R2(c, d, e, f, g, h, a, b, wa6, wb6, 0x5cb0a9dcu);
    wa7 += P71_SHA_S0(wa8) + wa0 + P71_SHA_S1(wa5); wb7 += P71_SHA_S0(wb8) + wb0 + P71_SHA_S1(wb5);
    P71_SHA_R2(b, c, d, e, f, g, h, a, wa7, wb7, 0x76f988dau);
    wa8 += wa1 + P71_SHA_S1(wa6); wb8 += wb1 + P71_SHA_S1(wb6);
    P71_SHA_R2(a, b, c, d, e, f, g, h, wa8, wb8, 0x983e5152u);
    uint32_t wa9  = wa2 + P71_SHA_S1(wa7),  wb9  = wb2 + P71_SHA_S1(wb7);
    P71_SHA_R2(h, a, b, c, d, e, f, g, wa9,  wb9,  0xa831c66du);
    uint32_t wa10 = wa3 + P71_SHA_S1(wa8),  wb10 = wb3 + P71_SHA_S1(wb8);
    P71_SHA_R2(g, h, a, b, c, d, e, f, wa10, wb10, 0xb00327c8u);
    uint32_t wa11 = wa4 + P71_SHA_S1(wa9),  wb11 = wb4 + P71_SHA_S1(wb9);
    P71_SHA_R2(f, g, h, a, b, c, d, e, wa11, wb11, 0xbf597fc7u);
    uint32_t wa12 = wa5 + P71_SHA_S1(wa10), wb12 = wb5 + P71_SHA_S1(wb10);
    P71_SHA_R2(e, f, g, h, a, b, c, d, wa12, wb12, 0xc6e00bf3u);
    uint32_t wa13 = wa6 + P71_SHA_S1(wa11), wb13 = wb6 + P71_SHA_S1(wb11);
    P71_SHA_R2(d, e, f, g, h, a, b, c, wa13, wb13, 0xd5a79147u);
    uint32_t wa14 = P71_SHA_S0(0x00000108u) + wa7 + P71_SHA_S1(wa12);
    uint32_t wb14 = P71_SHA_S0(0x00000108u) + wb7 + P71_SHA_S1(wb12);
    P71_SHA_R2(c, d, e, f, g, h, a, b, wa14, wb14, 0x06ca6351u);
    uint32_t wa15 = 0x00000108u + P71_SHA_S0(wa0) + wa8 + P71_SHA_S1(wa13);
    uint32_t wb15 = 0x00000108u + P71_SHA_S0(wb0) + wb8 + P71_SHA_S1(wb13);
    P71_SHA_R2(b, c, d, e, f, g, h, a, wa15, wb15, 0x14292967u);

    wa0  += P71_SHA_S0(wa1)  + wa9  + P71_SHA_S1(wa14); wb0  += P71_SHA_S0(wb1)  + wb9  + P71_SHA_S1(wb14); P71_SHA_R2(a, b, c, d, e, f, g, h, wa0,  wb0,  0x27b70a85u);
    wa1  += P71_SHA_S0(wa2)  + wa10 + P71_SHA_S1(wa15); wb1  += P71_SHA_S0(wb2)  + wb10 + P71_SHA_S1(wb15); P71_SHA_R2(h, a, b, c, d, e, f, g, wa1,  wb1,  0x2e1b2138u);
    wa2  += P71_SHA_S0(wa3)  + wa11 + P71_SHA_S1(wa0);  wb2  += P71_SHA_S0(wb3)  + wb11 + P71_SHA_S1(wb0);  P71_SHA_R2(g, h, a, b, c, d, e, f, wa2,  wb2,  0x4d2c6dfcu);
    wa3  += P71_SHA_S0(wa4)  + wa12 + P71_SHA_S1(wa1);  wb3  += P71_SHA_S0(wb4)  + wb12 + P71_SHA_S1(wb1);  P71_SHA_R2(f, g, h, a, b, c, d, e, wa3,  wb3,  0x53380d13u);
    wa4  += P71_SHA_S0(wa5)  + wa13 + P71_SHA_S1(wa2);  wb4  += P71_SHA_S0(wb5)  + wb13 + P71_SHA_S1(wb2);  P71_SHA_R2(e, f, g, h, a, b, c, d, wa4,  wb4,  0x650a7354u);
    wa5  += P71_SHA_S0(wa6)  + wa14 + P71_SHA_S1(wa3);  wb5  += P71_SHA_S0(wb6)  + wb14 + P71_SHA_S1(wb3);  P71_SHA_R2(d, e, f, g, h, a, b, c, wa5,  wb5,  0x766a0abbu);
    wa6  += P71_SHA_S0(wa7)  + wa15 + P71_SHA_S1(wa4);  wb6  += P71_SHA_S0(wb7)  + wb15 + P71_SHA_S1(wb4);  P71_SHA_R2(c, d, e, f, g, h, a, b, wa6,  wb6,  0x81c2c92eu);
    wa7  += P71_SHA_S0(wa8)  + wa0  + P71_SHA_S1(wa5);  wb7  += P71_SHA_S0(wb8)  + wb0  + P71_SHA_S1(wb5);  P71_SHA_R2(b, c, d, e, f, g, h, a, wa7,  wb7,  0x92722c85u);
    wa8  += P71_SHA_S0(wa9)  + wa1  + P71_SHA_S1(wa6);  wb8  += P71_SHA_S0(wb9)  + wb1  + P71_SHA_S1(wb6);  P71_SHA_R2(a, b, c, d, e, f, g, h, wa8,  wb8,  0xa2bfe8a1u);
    wa9  += P71_SHA_S0(wa10) + wa2  + P71_SHA_S1(wa7);  wb9  += P71_SHA_S0(wb10) + wb2  + P71_SHA_S1(wb7);  P71_SHA_R2(h, a, b, c, d, e, f, g, wa9,  wb9,  0xa81a664bu);
    wa10 += P71_SHA_S0(wa11) + wa3  + P71_SHA_S1(wa8);  wb10 += P71_SHA_S0(wb11) + wb3  + P71_SHA_S1(wb8);  P71_SHA_R2(g, h, a, b, c, d, e, f, wa10, wb10, 0xc24b8b70u);
    wa11 += P71_SHA_S0(wa12) + wa4  + P71_SHA_S1(wa9);  wb11 += P71_SHA_S0(wb12) + wb4  + P71_SHA_S1(wb9);  P71_SHA_R2(f, g, h, a, b, c, d, e, wa11, wb11, 0xc76c51a3u);
    wa12 += P71_SHA_S0(wa13) + wa5  + P71_SHA_S1(wa10); wb12 += P71_SHA_S0(wb13) + wb5  + P71_SHA_S1(wb10); P71_SHA_R2(e, f, g, h, a, b, c, d, wa12, wb12, 0xd192e819u);
    wa13 += P71_SHA_S0(wa14) + wa6  + P71_SHA_S1(wa11); wb13 += P71_SHA_S0(wb14) + wb6  + P71_SHA_S1(wb11); P71_SHA_R2(d, e, f, g, h, a, b, c, wa13, wb13, 0xd6990624u);
    wa14 += P71_SHA_S0(wa15) + wa7  + P71_SHA_S1(wa12); wb14 += P71_SHA_S0(wb15) + wb7  + P71_SHA_S1(wb12); P71_SHA_R2(c, d, e, f, g, h, a, b, wa14, wb14, 0xf40e3585u);
    wa15 += P71_SHA_S0(wa0)  + wa8  + P71_SHA_S1(wa13); wb15 += P71_SHA_S0(wb0)  + wb8  + P71_SHA_S1(wb13); P71_SHA_R2(b, c, d, e, f, g, h, a, wa15, wb15, 0x106aa070u);

    wa0  += P71_SHA_S0(wa1)  + wa9  + P71_SHA_S1(wa14); wb0  += P71_SHA_S0(wb1)  + wb9  + P71_SHA_S1(wb14); P71_SHA_R2(a, b, c, d, e, f, g, h, wa0,  wb0,  0x19a4c116u);
    wa1  += P71_SHA_S0(wa2)  + wa10 + P71_SHA_S1(wa15); wb1  += P71_SHA_S0(wb2)  + wb10 + P71_SHA_S1(wb15); P71_SHA_R2(h, a, b, c, d, e, f, g, wa1,  wb1,  0x1e376c08u);
    wa2  += P71_SHA_S0(wa3)  + wa11 + P71_SHA_S1(wa0);  wb2  += P71_SHA_S0(wb3)  + wb11 + P71_SHA_S1(wb0);  P71_SHA_R2(g, h, a, b, c, d, e, f, wa2,  wb2,  0x2748774cu);
    wa3  += P71_SHA_S0(wa4)  + wa12 + P71_SHA_S1(wa1);  wb3  += P71_SHA_S0(wb4)  + wb12 + P71_SHA_S1(wb1);  P71_SHA_R2(f, g, h, a, b, c, d, e, wa3,  wb3,  0x34b0bcb5u);
    wa4  += P71_SHA_S0(wa5)  + wa13 + P71_SHA_S1(wa2);  wb4  += P71_SHA_S0(wb5)  + wb13 + P71_SHA_S1(wb2);  P71_SHA_R2(e, f, g, h, a, b, c, d, wa4,  wb4,  0x391c0cb3u);
    wa5  += P71_SHA_S0(wa6)  + wa14 + P71_SHA_S1(wa3);  wb5  += P71_SHA_S0(wb6)  + wb14 + P71_SHA_S1(wb3);  P71_SHA_R2(d, e, f, g, h, a, b, c, wa5,  wb5,  0x4ed8aa4au);
    wa6  += P71_SHA_S0(wa7)  + wa15 + P71_SHA_S1(wa4);  wb6  += P71_SHA_S0(wb7)  + wb15 + P71_SHA_S1(wb4);  P71_SHA_R2(c, d, e, f, g, h, a, b, wa6,  wb6,  0x5b9cca4fu);
    wa7  += P71_SHA_S0(wa8)  + wa0  + P71_SHA_S1(wa5);  wb7  += P71_SHA_S0(wb8)  + wb0  + P71_SHA_S1(wb5);  P71_SHA_R2(b, c, d, e, f, g, h, a, wa7,  wb7,  0x682e6ff3u);
    wa8  += P71_SHA_S0(wa9)  + wa1  + P71_SHA_S1(wa6);  wb8  += P71_SHA_S0(wb9)  + wb1  + P71_SHA_S1(wb6);  P71_SHA_R2(a, b, c, d, e, f, g, h, wa8,  wb8,  0x748f82eeu);
    wa9  += P71_SHA_S0(wa10) + wa2  + P71_SHA_S1(wa7);  wb9  += P71_SHA_S0(wb10) + wb2  + P71_SHA_S1(wb7);  P71_SHA_R2(h, a, b, c, d, e, f, g, wa9,  wb9,  0x78a5636fu);
    wa10 += P71_SHA_S0(wa11) + wa3  + P71_SHA_S1(wa8);  wb10 += P71_SHA_S0(wb11) + wb3  + P71_SHA_S1(wb8);  P71_SHA_R2(g, h, a, b, c, d, e, f, wa10, wb10, 0x84c87814u);
    wa11 += P71_SHA_S0(wa12) + wa4  + P71_SHA_S1(wa9);  wb11 += P71_SHA_S0(wb12) + wb4  + P71_SHA_S1(wb9);  P71_SHA_R2(f, g, h, a, b, c, d, e, wa11, wb11, 0x8cc70208u);
    wa12 += P71_SHA_S0(wa13) + wa5  + P71_SHA_S1(wa10); wb12 += P71_SHA_S0(wb13) + wb5  + P71_SHA_S1(wb10); P71_SHA_R2(e, f, g, h, a, b, c, d, wa12, wb12, 0x90befffau);
    wa13 += P71_SHA_S0(wa14) + wa6  + P71_SHA_S1(wa11); wb13 += P71_SHA_S0(wb14) + wb6  + P71_SHA_S1(wb11); P71_SHA_R2(d, e, f, g, h, a, b, c, wa13, wb13, 0xa4506cebu);
    wa14 += P71_SHA_S0(wa15) + wa7  + P71_SHA_S1(wa12); wb14 += P71_SHA_S0(wb15) + wb7  + P71_SHA_S1(wb12); P71_SHA_R2(c, d, e, f, g, h, a, b, wa14, wb14, 0xbef9a3f7u);
    /* Round 63: r63_iv4 fusion absorbs IV[4] (0x510e527fu) into K[63] (-2 ADD32/pair) */
    wa15 += P71_SHA_S0(wa0)  + wa8  + P71_SHA_S1(wa13); wb15 += P71_SHA_S0(wb0)  + wb8  + P71_SHA_S1(wb13); P71_SHA_R2(b, c, d, e, f, g, h, a, wa15, wb15, 0x177fcb71u);

#undef P71_SHA_R2
#undef P71_SHA_R2_NOW

    out0[0] = p71_bswap32(0x18fb93e8u + a0); out1[0] = p71_bswap32(0x18fb93e8u + a1);
    out0[1] = p71_bswap32(0xbb67ae85u + b0); out1[1] = p71_bswap32(0xbb67ae85u + b1);
    out0[2] = p71_bswap32(0x3c6ef372u + c0); out1[2] = p71_bswap32(0x3c6ef372u + c1);
    out0[3] = p71_bswap32(0xa54ff53au + d0); out1[3] = p71_bswap32(0xa54ff53au + d1);
    out0[4] = p71_bswap32(e0);               out1[4] = p71_bswap32(e1);
    out0[5] = p71_bswap32(0x9b05688cu + f0); out1[5] = p71_bswap32(0x9b05688cu + f1);
    out0[6] = p71_bswap32(0x1f83d9abu + g0); out1[6] = p71_bswap32(0x1f83d9abu + g1);
    out0[7] = p71_bswap32(0x5be0cd19u + h0); out1[7] = p71_bswap32(0x5be0cd19u + h1);
}
#undef P71_SHA_S0
#undef P71_SHA_S1
#undef P71_SHA_R
#undef P71_SHA_R_NOW
#endif

#if P71_HAS_X86_RUNTIME_SIMD
static inline void p71_x86_cpu_features(bool *out_shani, bool *out_avx2, bool *out_bmi2) {
#if defined(__clang__)
#  if defined(__has_builtin)
#    if __has_builtin(__builtin_cpu_init)
    __builtin_cpu_init();
#    endif
#  endif
#else
    __builtin_cpu_init();
#endif
    const bool has_avx2  = __builtin_cpu_supports("avx2") != 0;
    const bool has_bmi   = __builtin_cpu_supports("bmi") != 0;
    const bool has_bmi2  = __builtin_cpu_supports("bmi2") != 0;
    const bool has_adx   = __builtin_cpu_supports("adx") != 0;
    const bool has_sha   = __builtin_cpu_supports("sha") != 0;
    const bool has_sse41 = __builtin_cpu_supports("sse4.1") != 0;
    const bool has_ssse3 = __builtin_cpu_supports("ssse3") != 0;
    *out_avx2  = has_avx2 && has_bmi && has_bmi2 && has_adx;
    *out_bmi2  = has_avx2 && has_bmi && has_bmi2 && has_adx;
    *out_shani = (*out_avx2) && has_sha && has_sse41 && has_ssse3;
}

static inline __attribute__((target("sha,sse4.1,ssse3"))) void p71_load_pub33_msg_shani(
    const uint64_t xv[4],
    uint32_t y_odd,
    __m128i *m0,
    __m128i *m1,
    __m128i *m2
) {
    const __m128i lo = _mm_loadu_si128((const __m128i *)(const void *)xv);
    const __m128i hi = _mm_loadu_si128((const __m128i *)(const void *)(xv + 2));
    const __m128i shuf_msg = _mm_set_epi8(
        4, 3, 2, 1, 8, 7, 6, 5, 12, 11, 10, 9, -128, 15, 14, 13
    );
    *m0 = _mm_or_si128(_mm_shuffle_epi8(hi, shuf_msg),
                       _mm_cvtsi32_si128((int)((0x02u | (y_odd & 1u)) << 24)));
    *m1 = _mm_or_si128(_mm_shuffle_epi8(lo, shuf_msg),
                       _mm_cvtsi32_si128((int)(((uint32_t)(xv[2] & 0xFFULL)) << 24)));
    *m2 = _mm_cvtsi32_si128((int)((((uint32_t)(xv[0] & 0xFFULL)) << 24) | 0x00800000u));
}

static inline __attribute__((target("sha,sse4.1,ssse3"))) void p71_store_shani_le8(
    uint32_t out_le[8],
    __m128i abef,
    __m128i cdgh
) {
    const __m128i rev16 = _mm_set_epi8(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    const __m128i d03 = _mm_shuffle_epi8(_mm_unpackhi_epi64(cdgh, abef), rev16);
    const __m128i d47 = _mm_shuffle_epi8(_mm_unpacklo_epi64(cdgh, abef), rev16);
    _mm_storeu_si128((__m128i *)(void *)out_le, d03);
    _mm_storeu_si128((__m128i *)(void *)(out_le + 4u), d47);
}

static inline __attribute__((target("sha,sse4.1,ssse3"))) void p71_sha256_pub33_to_le8_shani(
    uint32_t out_le[8],
    const uint64_t xv[4],
    uint32_t y_odd
) {
    const __m128i iv_abef = _mm_set_epi32(
        (int)0x6a09e667u, (int)0xbb67ae85u, (int)0x510e527fu, (int)0x9b05688cu);
    const __m128i iv_cdgh = _mm_set_epi32(
        (int)0x3c6ef372u, (int)0xa54ff53au, (int)0x1f83d9abu, (int)0x5be0cd19u);
    __m128i abef = iv_abef, cdgh = iv_cdgh;
    __m128i m0, m1, m2;
    __m128i m3 = _mm_set_epi32(0x00000108, 0, 0, 0);
    p71_load_pub33_msg_shani(xv, y_odd, &m0, &m1, &m2);

#define P71_SHANI_R4_UPD(MA, MB, MC, MD, K_OFF) do { \
    const __m128i _wk = _mm_add_epi32((MA), _mm_load_si128((const __m128i *)(const void *)(P71_SHA256_K + (K_OFF)))); \
    cdgh = _mm_sha256rnds2_epu32(cdgh, abef, _wk); \
    const __m128i _t = _mm_sha256msg1_epu32((MA), (MB)); \
    abef = _mm_sha256rnds2_epu32(abef, cdgh, _mm_shuffle_epi32(_wk, 0x0E)); \
    (MA) = _mm_sha256msg2_epu32(_mm_add_epi32(_t, _mm_alignr_epi8((MD), (MC), 4)), (MD)); \
} while (0)

#define P71_SHANI_R4(M_CUR, K_OFF) do { \
    const __m128i _wk = _mm_add_epi32((M_CUR), _mm_load_si128((const __m128i *)(const void *)(P71_SHA256_K + (K_OFF)))); \
    cdgh = _mm_sha256rnds2_epu32(cdgh, abef, _wk); \
    abef = _mm_sha256rnds2_epu32(abef, cdgh, _mm_shuffle_epi32(_wk, 0x0E)); \
} while (0)

    P71_SHANI_R4_UPD(m0, m1, m2, m3,  0); P71_SHANI_R4_UPD(m1, m2, m3, m0,  4);
    P71_SHANI_R4_UPD(m2, m3, m0, m1,  8); P71_SHANI_R4_UPD(m3, m0, m1, m2, 12);
    P71_SHANI_R4_UPD(m0, m1, m2, m3, 16); P71_SHANI_R4_UPD(m1, m2, m3, m0, 20);
    P71_SHANI_R4_UPD(m2, m3, m0, m1, 24); P71_SHANI_R4_UPD(m3, m0, m1, m2, 28);
    P71_SHANI_R4_UPD(m0, m1, m2, m3, 32); P71_SHANI_R4_UPD(m1, m2, m3, m0, 36);
    P71_SHANI_R4_UPD(m2, m3, m0, m1, 40); P71_SHANI_R4_UPD(m3, m0, m1, m2, 44);
    P71_SHANI_R4(m0, 48); P71_SHANI_R4(m1, 52); P71_SHANI_R4(m2, 56); P71_SHANI_R4(m3, 60);

#undef P71_SHANI_R4
#undef P71_SHANI_R4_UPD

    p71_store_shani_le8(out_le, _mm_add_epi32(abef, iv_abef), _mm_add_epi32(cdgh, iv_cdgh));
}

static inline __attribute__((target("sha,sse4.1,ssse3"))) void p71_sha256_x2_pub33_to_le8_shani(
    uint32_t out0[8],
    uint32_t out1[8],
    const uint64_t xv0[4],
    uint32_t y0,
    const uint64_t xv1[4],
    uint32_t y1
) {
    const __m128i iv_abef = _mm_set_epi32(
        (int)0x6a09e667u, (int)0xbb67ae85u, (int)0x510e527fu, (int)0x9b05688cu);
    const __m128i iv_cdgh = _mm_set_epi32(
        (int)0x3c6ef372u, (int)0xa54ff53au, (int)0x1f83d9abu, (int)0x5be0cd19u);
    __m128i abef0 = iv_abef, cdgh0 = iv_cdgh;
    __m128i abef1 = iv_abef, cdgh1 = iv_cdgh;
    __m128i a0, a1, a2, a3 = _mm_set_epi32(0x00000108, 0, 0, 0);
    __m128i b0, b1, b2, b3 = a3;
    p71_load_pub33_msg_shani(xv0, y0, &a0, &a1, &a2);
    p71_load_pub33_msg_shani(xv1, y1, &b0, &b1, &b2);

#define P71_SHANI_X2_R4_UPD(AA, AB, AC, AD, BA, BB, BC, BD, K_OFF) do { \
    const __m128i _kv  = _mm_load_si128((const __m128i *)(const void *)(P71_SHA256_K + (K_OFF))); \
    const __m128i _wk0 = _mm_add_epi32((AA), _kv); \
    const __m128i _wk1 = _mm_add_epi32((BA), _kv); \
    cdgh0 = _mm_sha256rnds2_epu32(cdgh0, abef0, _wk0); \
    cdgh1 = _mm_sha256rnds2_epu32(cdgh1, abef1, _wk1); \
    const __m128i _t0  = _mm_sha256msg1_epu32((AA), (AB)); \
    const __m128i _t1  = _mm_sha256msg1_epu32((BA), (BB)); \
    abef0 = _mm_sha256rnds2_epu32(abef0, cdgh0, _mm_shuffle_epi32(_wk0, 0x0E)); \
    abef1 = _mm_sha256rnds2_epu32(abef1, cdgh1, _mm_shuffle_epi32(_wk1, 0x0E)); \
    (AA)  = _mm_sha256msg2_epu32(_mm_add_epi32(_t0, _mm_alignr_epi8((AD), (AC), 4)), (AD)); \
    (BA)  = _mm_sha256msg2_epu32(_mm_add_epi32(_t1, _mm_alignr_epi8((BD), (BC), 4)), (BD)); \
} while (0)

#define P71_SHANI_X2_R4(MA, MB, K_OFF) do { \
    const __m128i _kv  = _mm_load_si128((const __m128i *)(const void *)(P71_SHA256_K + (K_OFF))); \
    const __m128i _wk0 = _mm_add_epi32((MA), _kv); \
    const __m128i _wk1 = _mm_add_epi32((MB), _kv); \
    cdgh0 = _mm_sha256rnds2_epu32(cdgh0, abef0, _wk0); \
    cdgh1 = _mm_sha256rnds2_epu32(cdgh1, abef1, _wk1); \
    abef0 = _mm_sha256rnds2_epu32(abef0, cdgh0, _mm_shuffle_epi32(_wk0, 0x0E)); \
    abef1 = _mm_sha256rnds2_epu32(abef1, cdgh1, _mm_shuffle_epi32(_wk1, 0x0E)); \
} while (0)

    P71_SHANI_X2_R4_UPD(a0, a1, a2, a3, b0, b1, b2, b3,  0);
    P71_SHANI_X2_R4_UPD(a1, a2, a3, a0, b1, b2, b3, b0,  4);
    P71_SHANI_X2_R4_UPD(a2, a3, a0, a1, b2, b3, b0, b1,  8);
    P71_SHANI_X2_R4_UPD(a3, a0, a1, a2, b3, b0, b1, b2, 12);
    P71_SHANI_X2_R4_UPD(a0, a1, a2, a3, b0, b1, b2, b3, 16);
    P71_SHANI_X2_R4_UPD(a1, a2, a3, a0, b1, b2, b3, b0, 20);
    P71_SHANI_X2_R4_UPD(a2, a3, a0, a1, b2, b3, b0, b1, 24);
    P71_SHANI_X2_R4_UPD(a3, a0, a1, a2, b3, b0, b1, b2, 28);
    P71_SHANI_X2_R4_UPD(a0, a1, a2, a3, b0, b1, b2, b3, 32);
    P71_SHANI_X2_R4_UPD(a1, a2, a3, a0, b1, b2, b3, b0, 36);
    P71_SHANI_X2_R4_UPD(a2, a3, a0, a1, b2, b3, b0, b1, 40);
    P71_SHANI_X2_R4_UPD(a3, a0, a1, a2, b3, b0, b1, b2, 44);
    P71_SHANI_X2_R4(a0, b0, 48);
    P71_SHANI_X2_R4(a1, b1, 52);
    P71_SHANI_X2_R4(a2, b2, 56);
    P71_SHANI_X2_R4(a3, b3, 60);

#undef P71_SHANI_X2_R4
#undef P71_SHANI_X2_R4_UPD

    p71_store_shani_le8(out0, _mm_add_epi32(abef0, iv_abef), _mm_add_epi32(cdgh0, iv_cdgh));
    p71_store_shani_le8(out1, _mm_add_epi32(abef1, iv_abef), _mm_add_epi32(cdgh1, iv_cdgh));
}
#endif /* P71_HAS_X86_RUNTIME_SIMD */

/* ============================================================================
 * Specialized 32-Byte RIPEMD-160 (Scalar + 4-Way ARM64 NEON SIMD)
 * ============================================================================ */

static const uint8_t P71_RMD_RL[80] = {
     0,  1,  2,  3,  4,  5,  6,  7,  8,  9, 10, 11, 12, 13, 14, 15,
     7,  4, 13,  1, 10,  6, 15,  3, 12,  0,  9,  5,  2, 14, 11,  8,
     3, 10, 14,  4,  9, 15,  8,  1,  2,  7,  0,  6, 13, 11,  5, 12,
     1,  9, 11, 10,  0,  8, 12,  4, 13,  3,  7, 15, 14,  5,  6,  2,
     4,  0,  5,  9,  7, 12,  2, 10, 14,  1,  3,  8, 11,  6, 15, 13
};

static const uint8_t P71_RMD_RR[80] = {
     5, 14,  7,  0,  9,  2, 11,  4, 13,  6, 15,  8,  1, 10,  3, 12,
     6, 11,  3,  7,  0, 13,  5, 10, 14, 15,  8, 12,  4,  9,  1,  2,
    15,  5,  1,  3,  7, 14,  6,  9, 11,  8, 12,  2, 10,  0,  4, 13,
     8,  6,  4,  1,  3, 11, 15,  0,  5, 12,  2, 13,  9,  7, 10, 14,
    12, 15, 10,  4,  1,  5,  8,  7,  6,  2, 13, 14,  0,  3,  9, 11
};

static const uint8_t P71_RMD_SL[80] = {
    11, 14, 15, 12,  5,  8,  7,  9, 11, 13, 14, 15,  6,  7,  9,  8,
     7,  6,  8, 13, 11,  9,  7, 15,  7, 12, 15,  9, 11,  7, 13, 12,
    11, 13,  6,  7, 14,  9, 13, 15, 14,  8, 13,  6,  5, 12,  7,  5,
    11, 12, 14, 15, 14, 15,  9,  8,  9, 14,  5,  6,  8,  6,  5, 12,
     9, 15,  5, 11,  6,  8, 13, 12,  5, 12, 13, 14, 11,  8,  5,  6
};

static const uint8_t P71_RMD_SR[80] = {
     8,  9,  9, 11, 13, 15, 15,  5,  7,  7,  8, 11, 14, 14, 12,  6,
     9, 13, 15,  7, 12,  8,  9, 11,  7,  7, 12,  7,  6, 15, 13, 11,
     9,  7, 15, 11,  8,  6,  6, 14, 12, 13,  5, 14, 13, 13,  7,  5,
    15,  5,  8, 11, 14, 14,  6, 14,  6,  9, 12,  9, 12,  5, 15,  8,
     8,  5, 12,  9, 12,  5, 14,  6,  8, 13,  6,  5, 15, 13, 11, 11
};

static inline void p71_ripemd160_32_le8(uint32_t out5[5], const uint32_t x8[8]) {
    uint32_t X[16] = {
        x8[0], x8[1], x8[2], x8[3], x8[4], x8[5], x8[6], x8[7],
        0x00000080u, 0u, 0u, 0u, 0u, 0u, 256u, 0u
    };
    uint32_t al = 0x67452301u, bl = 0xefcdab89u, cl = 0x98badcfeu, dl = 0x10325476u, el = 0xc3d2e1f0u;
    uint32_t ar = 0x67452301u, br = 0xefcdab89u, cr = 0x98badcfeu, dr = 0x10325476u, er = 0xc3d2e1f0u;

    for (int j = 0; j < 16; ++j) {
        uint32_t tl = p71_rotl32(al + (bl ^ cl ^ dl) + X[P71_RMD_RL[j]], P71_RMD_SL[j]) + el;
        al = el; el = dl; dl = p71_rotl32(cl, 10u); cl = bl; bl = tl;

        uint32_t tr = p71_rotl32(ar + (br ^ (cr | ~dr)) + X[P71_RMD_RR[j]] + 0x50a28be6u, P71_RMD_SR[j]) + er;
        ar = er; er = dr; dr = p71_rotl32(cr, 10u); cr = br; br = tr;
    }
    for (int j = 16; j < 32; ++j) {
        uint32_t tl = p71_rotl32(al + ((bl & cl) | (~bl & dl)) + X[P71_RMD_RL[j]] + 0x5a827999u, P71_RMD_SL[j]) + el;
        al = el; el = dl; dl = p71_rotl32(cl, 10u); cl = bl; bl = tl;

        uint32_t tr = p71_rotl32(ar + ((br & dr) | (cr & ~dr)) + X[P71_RMD_RR[j]] + 0x5c4dd124u, P71_RMD_SR[j]) + er;
        ar = er; er = dr; dr = p71_rotl32(cr, 10u); cr = br; br = tr;
    }
    for (int j = 32; j < 48; ++j) {
        uint32_t tl = p71_rotl32(al + ((bl | ~cl) ^ dl) + X[P71_RMD_RL[j]] + 0x6ed9eba1u, P71_RMD_SL[j]) + el;
        al = el; el = dl; dl = p71_rotl32(cl, 10u); cl = bl; bl = tl;

        uint32_t tr = p71_rotl32(ar + ((br | ~cr) ^ dr) + X[P71_RMD_RR[j]] + 0x6d703ef3u, P71_RMD_SR[j]) + er;
        ar = er; er = dr; dr = p71_rotl32(cr, 10u); cr = br; br = tr;
    }
    for (int j = 48; j < 64; ++j) {
        uint32_t tl = p71_rotl32(al + ((bl & dl) | (cl & ~dl)) + X[P71_RMD_RL[j]] + 0x8f1bbcdcu, P71_RMD_SL[j]) + el;
        al = el; el = dl; dl = p71_rotl32(cl, 10u); cl = bl; bl = tl;

        uint32_t tr = p71_rotl32(ar + ((br & cr) | (~br & dr)) + X[P71_RMD_RR[j]] + 0x7a6d76e9u, P71_RMD_SR[j]) + er;
        ar = er; er = dr; dr = p71_rotl32(cr, 10u); cr = br; br = tr;
    }
    for (int j = 64; j < 80; ++j) {
        uint32_t tl = p71_rotl32(al + (bl ^ (cl | ~dl)) + X[P71_RMD_RL[j]] + 0xa953fd4eu, P71_RMD_SL[j]) + el;
        al = el; el = dl; dl = p71_rotl32(cl, 10u); cl = bl; bl = tl;

        uint32_t tr = p71_rotl32(ar + (br ^ cr ^ dr) + X[P71_RMD_RR[j]], P71_RMD_SR[j]) + er;
        ar = er; er = dr; dr = p71_rotl32(cr, 10u); cr = br; br = tr;
    }

    out5[0] = 0xefcdab89u + cl + dr;
    out5[1] = 0x98badcfeu + dl + er;
    out5[2] = 0x10325476u + el + ar;
    out5[3] = 0xc3d2e1f0u + al + br;
    out5[4] = 0x67452301u + bl + cr;
}

void p71_ripemd160_32(uint8_t out20[20], const uint8_t in32[32]) {
    uint32_t x8[8];
    for (int i = 0; i < 8; ++i) {
        x8[i] = ((uint32_t)in32[4 * i])
              | ((uint32_t)in32[4 * i + 1] << 8)
              | ((uint32_t)in32[4 * i + 2] << 16)
              | ((uint32_t)in32[4 * i + 3] << 24);
    }
    uint32_t out5[5];
    p71_ripemd160_32_le8(out5, x8);
    for (int i = 0; i < 5; ++i) {
        out20[4 * i]     = (uint8_t)(out5[i]);
        out20[4 * i + 1] = (uint8_t)(out5[i] >> 8);
        out20[4 * i + 2] = (uint8_t)(out5[i] >> 16);
        out20[4 * i + 3] = (uint8_t)(out5[i] >> 24);
    }
}

void p71_hash160_compressed_pubkey(uint8_t out20[20], const uint8_t pub33[33]) {
    uint8_t sha[32];
    kng_sha256(sha, pub33, 33u);
    p71_ripemd160_32(out20, sha);
}

void p71_pubkey_to_hash160(uint8_t out20[20], const kng_affine_t *pub) {
    uint8_t pub33[33];
    pub33[0] = (pub->y.d[0] & 1u) ? 0x03u : 0x02u;
    for (int i = 0; i < 8; ++i) {
        uint32_t w = pub->x.d[7 - i];
        pub33[1 + 4 * i]     = (uint8_t)(w >> 24);
        pub33[1 + 4 * i + 1] = (uint8_t)(w >> 16);
        pub33[1 + 4 * i + 2] = (uint8_t)(w >> 8);
        pub33[1 + 4 * i + 3] = (uint8_t)(w);
    }
    p71_hash160_compressed_pubkey(out20, pub33);
}

static inline uint32_t p71_rmd_f0(uint32_t x, uint32_t y, uint32_t z) { return x ^ y ^ z; }
static inline uint32_t p71_rmd_f1(uint32_t x, uint32_t y, uint32_t z) { return (x & y) | ((~x) & z); }
static inline uint32_t p71_rmd_f2(uint32_t x, uint32_t y, uint32_t z) { return (x | (~y)) ^ z; }
static inline uint32_t p71_rmd_f3(uint32_t x, uint32_t y, uint32_t z) { return (x & z) | (y & (~z)); }
static inline uint32_t p71_rmd_f4(uint32_t x, uint32_t y, uint32_t z) { return x ^ (y | (~z)); }

#define P71_RMD_S_XK(F, a, b, c, d, e, x_expr, k_const, s) do { \
    uint32_t _t = p71_rotl32((a) + F((b), (c), (d)) + (x_expr) + (k_const), (s)) + (e); \
    (a) = (e); (e) = (d); (d) = p71_rotl32((c), 10u); (c) = (b); (b) = _t; \
} while (0)
#define P71_RMD_S_X(F, a, b, c, d, e, x_expr, s) do { \
    uint32_t _t = p71_rotl32((a) + F((b), (c), (d)) + (x_expr), (s)) + (e); \
    (a) = (e); (e) = (d); (d) = p71_rotl32((c), 10u); (c) = (b); (b) = _t; \
} while (0)
#define P71_RMD_S_K(F, a, b, c, d, e, k_const, s) do { \
    uint32_t _t = p71_rotl32((a) + F((b), (c), (d)) + (k_const), (s)) + (e); \
    (a) = (e); (e) = (d); (d) = p71_rotl32((c), 10u); (c) = (b); (b) = _t; \
} while (0)
#define P71_RMD_S_0(F, a, b, c, d, e, s) do { \
    uint32_t _t = p71_rotl32((a) + F((b), (c), (d)), (s)) + (e); \
    (a) = (e); (e) = (d); (d) = p71_rotl32((c), 10u); (c) = (b); (b) = _t; \
} while (0)

/* Unrolled zero-specialized 153-step T_2 early-reject scalar RIPEMD-160 match */
static inline bool p71_ripemd160_match_le8(const uint32_t x8[8], const uint32_t target_w[5]) {
    const uint32_t x0 = x8[0], x1 = x8[1], x2 = x8[2], x3 = x8[3];
    const uint32_t x4 = x8[4], x5 = x8[5], x6 = x8[6], x7 = x8[7];
    uint32_t al = 0x67452301u, bl = 0xefcdab89u, cl = 0x98badcfeu, dl = 0x10325476u, el = 0xc3d2e1f0u;
    uint32_t ar = al, br = bl, cr = cl, dr = dl, er = el;

#define RL_X(F, idx, s)     P71_RMD_S_X (F, al, bl, cl, dl, el, x##idx, s)
#define RL_XK(F, idx, K, s) P71_RMD_S_XK(F, al, bl, cl, dl, el, x##idx, K, s)
#define RL_K(F, K, s)       P71_RMD_S_K (F, al, bl, cl, dl, el, K, s)
#define RL_0(F, s)          P71_RMD_S_0 (F, al, bl, cl, dl, el, s)

#define RR_X(F, idx, s)     P71_RMD_S_X (F, ar, br, cr, dr, er, x##idx, s)
#define RR_XK(F, idx, K, s) P71_RMD_S_XK(F, ar, br, cr, dr, er, x##idx, K, s)
#define RR_K(F, K, s)       P71_RMD_S_K (F, ar, br, cr, dr, er, K, s)
#define RR_0(F, s)          P71_RMD_S_0 (F, ar, br, cr, dr, er, s)

    /* Left line j = 0..76 (defer j=77,78,79) */
    RL_X(p71_rmd_f0, 0,11); RL_X(p71_rmd_f0, 1,14); RL_X(p71_rmd_f0, 2,15); RL_X(p71_rmd_f0, 3,12);
    RL_X(p71_rmd_f0, 4, 5); RL_X(p71_rmd_f0, 5, 8); RL_X(p71_rmd_f0, 6, 7); RL_X(p71_rmd_f0, 7, 9);
    RL_K(p71_rmd_f0, 0x80u,11); RL_0(p71_rmd_f0, 13); RL_0(p71_rmd_f0, 14); RL_0(p71_rmd_f0, 15);
    RL_0(p71_rmd_f0,  6);       RL_0(p71_rmd_f0,  7); RL_K(p71_rmd_f0, 256u, 9); RL_0(p71_rmd_f0,  8);

    RL_XK(p71_rmd_f1, 7, 0x5a827999u, 7); RL_XK(p71_rmd_f1, 4, 0x5a827999u, 6);
    RL_K (p71_rmd_f1,    0x5a827999u, 8); RL_XK(p71_rmd_f1, 1, 0x5a827999u,13);
    RL_K (p71_rmd_f1,    0x5a827999u,11); RL_XK(p71_rmd_f1, 6, 0x5a827999u, 9);
    RL_K (p71_rmd_f1,    0x5a827999u, 7); RL_XK(p71_rmd_f1, 3, 0x5a827999u,15);
    RL_K (p71_rmd_f1,    0x5a827999u, 7); RL_XK(p71_rmd_f1, 0, 0x5a827999u,12);
    RL_K (p71_rmd_f1,    0x5a827999u,15); RL_XK(p71_rmd_f1, 5, 0x5a827999u, 9);
    RL_XK(p71_rmd_f1, 2, 0x5a827999u,11); RL_K (p71_rmd_f1,    0x5a827999u + 256u, 7);
    RL_K (p71_rmd_f1,    0x5a827999u,13); RL_K (p71_rmd_f1,    0x5a827999u + 0x80u,12);

    RL_XK(p71_rmd_f2, 3, 0x6ed9eba1u,11); RL_K (p71_rmd_f2,    0x6ed9eba1u,13);
    RL_K (p71_rmd_f2,    0x6ed9eba1u + 256u, 6); RL_XK(p71_rmd_f2, 4, 0x6ed9eba1u, 7);
    RL_K (p71_rmd_f2,    0x6ed9eba1u,14); RL_K (p71_rmd_f2,    0x6ed9eba1u, 9);
    RL_K (p71_rmd_f2,    0x6ed9eba1u + 0x80u,13); RL_XK(p71_rmd_f2, 1, 0x6ed9eba1u,15);
    RL_XK(p71_rmd_f2, 2, 0x6ed9eba1u,14); RL_XK(p71_rmd_f2, 7, 0x6ed9eba1u, 8);
    RL_XK(p71_rmd_f2, 0, 0x6ed9eba1u,13); RL_XK(p71_rmd_f2, 6, 0x6ed9eba1u, 6);
    RL_K (p71_rmd_f2,    0x6ed9eba1u, 5); RL_K (p71_rmd_f2,    0x6ed9eba1u,12);
    RL_XK(p71_rmd_f2, 5, 0x6ed9eba1u, 7); RL_K (p71_rmd_f2,    0x6ed9eba1u, 5);

    RL_XK(p71_rmd_f3, 1, 0x8f1bbcdcu,11); RL_K (p71_rmd_f3,    0x8f1bbcdcu,12);
    RL_K (p71_rmd_f3,    0x8f1bbcdcu,14); RL_K (p71_rmd_f3,    0x8f1bbcdcu,15);
    RL_XK(p71_rmd_f3, 0, 0x8f1bbcdcu,14); RL_K (p71_rmd_f3,    0x8f1bbcdcu + 0x80u,15);
    RL_K (p71_rmd_f3,    0x8f1bbcdcu, 9); RL_XK(p71_rmd_f3, 4, 0x8f1bbcdcu, 8);
    RL_K (p71_rmd_f3,    0x8f1bbcdcu, 9); RL_XK(p71_rmd_f3, 3, 0x8f1bbcdcu,14);
    RL_XK(p71_rmd_f3, 7, 0x8f1bbcdcu, 5); RL_K (p71_rmd_f3,    0x8f1bbcdcu, 6);
    RL_K (p71_rmd_f3,    0x8f1bbcdcu + 256u, 8); RL_XK(p71_rmd_f3, 5, 0x8f1bbcdcu, 6);
    RL_XK(p71_rmd_f3, 6, 0x8f1bbcdcu, 5); RL_XK(p71_rmd_f3, 2, 0x8f1bbcdcu,12);

    RL_XK(p71_rmd_f4, 4, 0xa953fd4eu, 9); RL_XK(p71_rmd_f4, 0, 0xa953fd4eu,15);
    RL_XK(p71_rmd_f4, 5, 0xa953fd4eu, 5); RL_K (p71_rmd_f4,    0xa953fd4eu,11);
    RL_XK(p71_rmd_f4, 7, 0xa953fd4eu, 6); RL_K (p71_rmd_f4,    0xa953fd4eu, 8);
    RL_XK(p71_rmd_f4, 2, 0xa953fd4eu,13); RL_K (p71_rmd_f4,    0xa953fd4eu,12);
    RL_K (p71_rmd_f4,    0xa953fd4eu + 256u, 5); RL_XK(p71_rmd_f4, 1, 0xa953fd4eu,12);
    RL_XK(p71_rmd_f4, 3, 0xa953fd4eu,13); RL_K (p71_rmd_f4,    0xa953fd4eu + 0x80u,14);
    RL_K (p71_rmd_f4,    0xa953fd4eu,11);

    /* Right line j = 0..75 (defer j=76,77,78,79) */
    RR_XK(p71_rmd_f4, 5, 0x50a28be6u, 8); RR_K (p71_rmd_f4,    0x50a28be6u + 256u, 9);
    RR_XK(p71_rmd_f4, 7, 0x50a28be6u, 9); RR_XK(p71_rmd_f4, 0, 0x50a28be6u,11);
    RR_K (p71_rmd_f4,    0x50a28be6u,13); RR_XK(p71_rmd_f4, 2, 0x50a28be6u,15);
    RR_K (p71_rmd_f4,    0x50a28be6u,15); RR_XK(p71_rmd_f4, 4, 0x50a28be6u, 5);
    RR_K (p71_rmd_f4,    0x50a28be6u, 7); RR_XK(p71_rmd_f4, 6, 0x50a28be6u, 7);
    RR_K (p71_rmd_f4,    0x50a28be6u, 8); RR_K (p71_rmd_f4,    0x50a28be6u + 0x80u,11);
    RR_XK(p71_rmd_f4, 1, 0x50a28be6u,14); RR_K (p71_rmd_f4,    0x50a28be6u,14);
    RR_XK(p71_rmd_f4, 3, 0x50a28be6u,12); RR_K (p71_rmd_f4,    0x50a28be6u, 6);

    RR_XK(p71_rmd_f3, 6, 0x5c4dd124u, 9); RR_K (p71_rmd_f3,    0x5c4dd124u,13);
    RR_XK(p71_rmd_f3, 3, 0x5c4dd124u,15); RR_XK(p71_rmd_f3, 7, 0x5c4dd124u, 7);
    RR_XK(p71_rmd_f3, 0, 0x5c4dd124u,12); RR_K (p71_rmd_f3,    0x5c4dd124u, 8);
    RR_XK(p71_rmd_f3, 5, 0x5c4dd124u, 9); RR_K (p71_rmd_f3,    0x5c4dd124u,11);
    RR_K (p71_rmd_f3,    0x5c4dd124u + 256u, 7); RR_K (p71_rmd_f3,    0x5c4dd124u, 7);
    RR_K (p71_rmd_f3,    0x5c4dd124u + 0x80u,12); RR_K (p71_rmd_f3,    0x5c4dd124u, 7);
    RR_XK(p71_rmd_f3, 4, 0x5c4dd124u, 6); RR_K (p71_rmd_f3,    0x5c4dd124u,15);
    RR_XK(p71_rmd_f3, 1, 0x5c4dd124u,13); RR_XK(p71_rmd_f3, 2, 0x5c4dd124u,11);

    RR_K (p71_rmd_f2,    0x6d703ef3u, 9); RR_XK(p71_rmd_f2, 5, 0x6d703ef3u, 7);
    RR_XK(p71_rmd_f2, 1, 0x6d703ef3u,15); RR_XK(p71_rmd_f2, 3, 0x6d703ef3u,11);
    RR_XK(p71_rmd_f2, 7, 0x6d703ef3u, 8); RR_K (p71_rmd_f2,    0x6d703ef3u + 256u, 6);
    RR_XK(p71_rmd_f2, 6, 0x6d703ef3u, 6); RR_K (p71_rmd_f2,    0x6d703ef3u,14);
    RR_K (p71_rmd_f2,    0x6d703ef3u,12); RR_K (p71_rmd_f2,    0x6d703ef3u + 0x80u,13);
    RR_K (p71_rmd_f2,    0x6d703ef3u, 5); RR_XK(p71_rmd_f2, 2, 0x6d703ef3u,14);
    RR_K (p71_rmd_f2,    0x6d703ef3u,13); RR_XK(p71_rmd_f2, 0, 0x6d703ef3u,13);
    RR_XK(p71_rmd_f2, 4, 0x6d703ef3u, 7); RR_K (p71_rmd_f2,    0x6d703ef3u, 5);

    RR_K (p71_rmd_f1,    0x7a6d76e9u + 0x80u,15); RR_XK(p71_rmd_f1, 6, 0x7a6d76e9u, 5);
    RR_XK(p71_rmd_f1, 4, 0x7a6d76e9u, 8); RR_XK(p71_rmd_f1, 1, 0x7a6d76e9u,11);
    RR_XK(p71_rmd_f1, 3, 0x7a6d76e9u,14); RR_K (p71_rmd_f1,    0x7a6d76e9u,14);
    RR_K (p71_rmd_f1,    0x7a6d76e9u, 6); RR_XK(p71_rmd_f1, 0, 0x7a6d76e9u,14);
    RR_XK(p71_rmd_f1, 5, 0x7a6d76e9u, 6); RR_K (p71_rmd_f1,    0x7a6d76e9u, 9);
    RR_XK(p71_rmd_f1, 2, 0x7a6d76e9u,12); RR_K (p71_rmd_f1,    0x7a6d76e9u, 9);
    RR_K (p71_rmd_f1,    0x7a6d76e9u,12); RR_XK(p71_rmd_f1, 7, 0x7a6d76e9u, 5);
    RR_K (p71_rmd_f1,    0x7a6d76e9u,15); RR_K (p71_rmd_f1,    0x7a6d76e9u + 256u, 8);

    RR_0 (p71_rmd_f0,  8); RR_0 (p71_rmd_f0,  5); RR_0 (p71_rmd_f0, 12); RR_X (p71_rmd_f0, 4, 9);
    RR_X (p71_rmd_f0, 1,12); RR_X (p71_rmd_f0, 5, 5); RR_K (p71_rmd_f0, 0x80u,14); RR_X (p71_rmd_f0, 7, 6);
    RR_X (p71_rmd_f0, 6, 8); RR_X (p71_rmd_f0, 2,13); RR_0 (p71_rmd_f0,  6); RR_K (p71_rmd_f0, 256u, 5);

    /* 153-step T_2 fast-reject: el_{80} = rotl32(bl, 10), ar_{80} = rotl32(br, 10) */
    if (__builtin_expect((0x10325476u + p71_rotl32(bl, 10u) + p71_rotl32(br, 10u)) != target_w[2], 1)) {
        return false;
    }

    /* Deferred 3 Left steps (77, 78, 79) + 4 Right steps (76, 77, 78, 79) */
    RL_XK(p71_rmd_f4, 6, 0xa953fd4eu, 8);
    RL_K (p71_rmd_f4,    0xa953fd4eu, 5);
    RL_K (p71_rmd_f4,    0xa953fd4eu, 6);

    RR_X (p71_rmd_f0, 0,15);
    RR_X (p71_rmd_f0, 3,13);
    RR_0 (p71_rmd_f0, 11);
    RR_0 (p71_rmd_f0, 11);

#undef RL_X
#undef RL_XK
#undef RL_K
#undef RL_0
#undef RR_X
#undef RR_XK
#undef RR_K
#undef RR_0

    return ((0xefcdab89u + cl + dr) == target_w[0]) &&
           ((0x98badcfeu + dl + er) == target_w[1]) &&
           ((0xc3d2e1f0u + al + br) == target_w[3]) &&
           ((0x67452301u + bl + cr) == target_w[4]);
}

#if !P71_HAS_SIMD4
/* 2-way interleaved 153-step T_2 early-reject RIPEMD-160 (4 parallel 5-reg chains: L0, R0, L1, R1) */
static inline uint32_t p71_ripemd160_x2_match_le8(
    const uint32_t s0[8],
    const uint32_t s1[8],
    const uint32_t target_w[5]
) {
    uint32_t al0 = 0x67452301u, bl0 = 0xefcdab89u, cl0 = 0x98badcfeu, dl0 = 0x10325476u, el0 = 0xc3d2e1f0u;
    uint32_t ar0 = al0, br0 = bl0, cr0 = cl0, dr0 = dl0, er0 = el0;
    uint32_t al1 = al0, bl1 = bl0, cl1 = cl0, dl1 = dl0, el1 = el0;
    uint32_t ar1 = al0, br1 = bl0, cr1 = cl0, dr1 = dl0, er1 = el0;

#define RL0_X(F, idx, sh)     P71_RMD_S_X (F, al0, bl0, cl0, dl0, el0, s0[idx], sh)
#define RL0_XK(F, idx, K, sh) P71_RMD_S_XK(F, al0, bl0, cl0, dl0, el0, s0[idx], K, sh)
#define RL0_K(F, K, sh)       P71_RMD_S_K (F, al0, bl0, cl0, dl0, el0, K, sh)
#define RL0_0(F, sh)          P71_RMD_S_0 (F, al0, bl0, cl0, dl0, el0, sh)
#define RR0_X(F, idx, sh)     P71_RMD_S_X (F, ar0, br0, cr0, dr0, er0, s0[idx], sh)
#define RR0_XK(F, idx, K, sh) P71_RMD_S_XK(F, ar0, br0, cr0, dr0, er0, s0[idx], K, sh)
#define RR0_K(F, K, sh)       P71_RMD_S_K (F, ar0, br0, cr0, dr0, er0, K, sh)
#define RR0_0(F, sh)          P71_RMD_S_0 (F, ar0, br0, cr0, dr0, er0, sh)

#define RL1_X(F, idx, sh)     P71_RMD_S_X (F, al1, bl1, cl1, dl1, el1, s1[idx], sh)
#define RL1_XK(F, idx, K, sh) P71_RMD_S_XK(F, al1, bl1, cl1, dl1, el1, s1[idx], K, sh)
#define RL1_K(F, K, sh)       P71_RMD_S_K (F, al1, bl1, cl1, dl1, el1, K, sh)
#define RL1_0(F, sh)          P71_RMD_S_0 (F, al1, bl1, cl1, dl1, el1, sh)
#define RR1_X(F, idx, sh)     P71_RMD_S_X (F, ar1, br1, cr1, dr1, er1, s1[idx], sh)
#define RR1_XK(F, idx, K, sh) P71_RMD_S_XK(F, ar1, br1, cr1, dr1, er1, s1[idx], K, sh)
#define RR1_K(F, K, sh)       P71_RMD_S_K (F, ar1, br1, cr1, dr1, er1, K, sh)
#define RR1_0(F, sh)          P71_RMD_S_0 (F, ar1, br1, cr1, dr1, er1, sh)

    /* Round 0: j = 0..15 */
    RL0_X (p71_rmd_f0, 0,11); RR0_XK(p71_rmd_f4, 5, 0x50a28be6u, 8); RL1_X (p71_rmd_f0, 0,11); RR1_XK(p71_rmd_f4, 5, 0x50a28be6u, 8);
    RL0_X (p71_rmd_f0, 1,14); RR0_K (p71_rmd_f4,    0x50a28be6u + 256u, 9); RL1_X (p71_rmd_f0, 1,14); RR1_K (p71_rmd_f4,    0x50a28be6u + 256u, 9);
    RL0_X (p71_rmd_f0, 2,15); RR0_XK(p71_rmd_f4, 7, 0x50a28be6u, 9); RL1_X (p71_rmd_f0, 2,15); RR1_XK(p71_rmd_f4, 7, 0x50a28be6u, 9);
    RL0_X (p71_rmd_f0, 3,12); RR0_XK(p71_rmd_f4, 0, 0x50a28be6u,11); RL1_X (p71_rmd_f0, 3,12); RR1_XK(p71_rmd_f4, 0, 0x50a28be6u,11);
    RL0_X (p71_rmd_f0, 4, 5); RR0_K (p71_rmd_f4,    0x50a28be6u,13); RL1_X (p71_rmd_f0, 4, 5); RR1_K (p71_rmd_f4,    0x50a28be6u,13);
    RL0_X (p71_rmd_f0, 5, 8); RR0_XK(p71_rmd_f4, 2, 0x50a28be6u,15); RL1_X (p71_rmd_f0, 5, 8); RR1_XK(p71_rmd_f4, 2, 0x50a28be6u,15);
    RL0_X (p71_rmd_f0, 6, 7); RR0_K (p71_rmd_f4,    0x50a28be6u,15); RL1_X (p71_rmd_f0, 6, 7); RR1_K (p71_rmd_f4,    0x50a28be6u,15);
    RL0_X (p71_rmd_f0, 7, 9); RR0_XK(p71_rmd_f4, 4, 0x50a28be6u, 5); RL1_X (p71_rmd_f0, 7, 9); RR1_XK(p71_rmd_f4, 4, 0x50a28be6u, 5);
    RL0_K (p71_rmd_f0, 0x80u,11); RR0_K (p71_rmd_f4, 0x50a28be6u, 7); RL1_K (p71_rmd_f0, 0x80u,11); RR1_K (p71_rmd_f4, 0x50a28be6u, 7);
    RL0_0 (p71_rmd_f0, 13);   RR0_XK(p71_rmd_f4, 6, 0x50a28be6u, 7); RL1_0 (p71_rmd_f0, 13);   RR1_XK(p71_rmd_f4, 6, 0x50a28be6u, 7);
    RL0_0 (p71_rmd_f0, 14);   RR0_K (p71_rmd_f4,    0x50a28be6u, 8); RL1_0 (p71_rmd_f0, 14);   RR1_K (p71_rmd_f4,    0x50a28be6u, 8);
    RL0_0 (p71_rmd_f0, 15);   RR0_K (p71_rmd_f4,    0x50a28be6u + 0x80u,11); RL1_0 (p71_rmd_f0, 15); RR1_K (p71_rmd_f4, 0x50a28be6u + 0x80u,11);
    RL0_0 (p71_rmd_f0,  6);   RR0_XK(p71_rmd_f4, 1, 0x50a28be6u,14); RL1_0 (p71_rmd_f0,  6);   RR1_XK(p71_rmd_f4, 1, 0x50a28be6u,14);
    RL0_0 (p71_rmd_f0,  7);   RR0_K (p71_rmd_f4,    0x50a28be6u,14); RL1_0 (p71_rmd_f0,  7);   RR1_K (p71_rmd_f4,    0x50a28be6u,14);
    RL0_K (p71_rmd_f0, 256u, 9); RR0_XK(p71_rmd_f4, 3, 0x50a28be6u,12); RL1_K (p71_rmd_f0, 256u, 9); RR1_XK(p71_rmd_f4, 3, 0x50a28be6u,12);
    RL0_0 (p71_rmd_f0,  8);   RR0_K (p71_rmd_f4,    0x50a28be6u, 6); RL1_0 (p71_rmd_f0,  8);   RR1_K (p71_rmd_f4,    0x50a28be6u, 6);

    /* Round 1: j = 16..31 */
    RL0_XK(p71_rmd_f1, 7, 0x5a827999u, 7); RR0_XK(p71_rmd_f3, 6, 0x5c4dd124u, 9); RL1_XK(p71_rmd_f1, 7, 0x5a827999u, 7); RR1_XK(p71_rmd_f3, 6, 0x5c4dd124u, 9);
    RL0_XK(p71_rmd_f1, 4, 0x5a827999u, 6); RR0_K (p71_rmd_f3,    0x5c4dd124u,13); RL1_XK(p71_rmd_f1, 4, 0x5a827999u, 6); RR1_K (p71_rmd_f3,    0x5c4dd124u,13);
    RL0_K (p71_rmd_f1,    0x5a827999u, 8); RR0_XK(p71_rmd_f3, 3, 0x5c4dd124u,15); RL1_K (p71_rmd_f1,    0x5a827999u, 8); RR1_XK(p71_rmd_f3, 3, 0x5c4dd124u,15);
    RL0_XK(p71_rmd_f1, 1, 0x5a827999u,13); RR0_XK(p71_rmd_f3, 7, 0x5c4dd124u, 7); RL1_XK(p71_rmd_f1, 1, 0x5a827999u,13); RR1_XK(p71_rmd_f3, 7, 0x5c4dd124u, 7);
    RL0_K (p71_rmd_f1,    0x5a827999u,11); RR0_XK(p71_rmd_f3, 0, 0x5c4dd124u,12); RL1_K (p71_rmd_f1,    0x5a827999u,11); RR1_XK(p71_rmd_f3, 0, 0x5c4dd124u,12);
    RL0_XK(p71_rmd_f1, 6, 0x5a827999u, 9); RR0_K (p71_rmd_f3,    0x5c4dd124u, 8); RL1_XK(p71_rmd_f1, 6, 0x5a827999u, 9); RR1_K (p71_rmd_f3,    0x5c4dd124u, 8);
    RL0_K (p71_rmd_f1,    0x5a827999u, 7); RR0_XK(p71_rmd_f3, 5, 0x5c4dd124u, 9); RL1_K (p71_rmd_f1,    0x5a827999u, 7); RR1_XK(p71_rmd_f3, 5, 0x5c4dd124u, 9);
    RL0_XK(p71_rmd_f1, 3, 0x5a827999u,15); RR0_K (p71_rmd_f3,    0x5c4dd124u,11); RL1_XK(p71_rmd_f1, 3, 0x5a827999u,15); RR1_K (p71_rmd_f3,    0x5c4dd124u,11);
    RL0_K (p71_rmd_f1,    0x5a827999u, 7); RR0_K (p71_rmd_f3,    0x5c4dd124u + 256u, 7); RL1_K (p71_rmd_f1, 0x5a827999u, 7); RR1_K (p71_rmd_f3, 0x5c4dd124u + 256u, 7);
    RL0_XK(p71_rmd_f1, 0, 0x5a827999u,12); RR0_K (p71_rmd_f3,    0x5c4dd124u, 7); RL1_XK(p71_rmd_f1, 0, 0x5a827999u,12); RR1_K (p71_rmd_f3,    0x5c4dd124u, 7);
    RL0_K (p71_rmd_f1,    0x5a827999u,15); RR0_K (p71_rmd_f3,    0x5c4dd124u + 0x80u,12); RL1_K (p71_rmd_f1, 0x5a827999u,15); RR1_K (p71_rmd_f3, 0x5c4dd124u + 0x80u,12);
    RL0_XK(p71_rmd_f1, 5, 0x5a827999u, 9); RR0_K (p71_rmd_f3,    0x5c4dd124u, 7); RL1_XK(p71_rmd_f1, 5, 0x5a827999u, 9); RR1_K (p71_rmd_f3,    0x5c4dd124u, 7);
    RL0_XK(p71_rmd_f1, 2, 0x5a827999u,11); RR0_XK(p71_rmd_f3, 4, 0x5c4dd124u, 6); RL1_XK(p71_rmd_f1, 2, 0x5a827999u,11); RR1_XK(p71_rmd_f3, 4, 0x5c4dd124u, 6);
    RL0_K (p71_rmd_f1,    0x5a827999u + 256u, 7); RR0_K (p71_rmd_f3, 0x5c4dd124u,15); RL1_K (p71_rmd_f1, 0x5a827999u + 256u, 7); RR1_K (p71_rmd_f3, 0x5c4dd124u,15);
    RL0_K (p71_rmd_f1,    0x5a827999u,13); RR0_XK(p71_rmd_f3, 1, 0x5c4dd124u,13); RL1_K (p71_rmd_f1,    0x5a827999u,13); RR1_XK(p71_rmd_f3, 1, 0x5c4dd124u,13);
    RL0_K (p71_rmd_f1,    0x5a827999u + 0x80u,12); RR0_XK(p71_rmd_f3, 2, 0x5c4dd124u,11); RL1_K (p71_rmd_f1, 0x5a827999u + 0x80u,12); RR1_XK(p71_rmd_f3, 2, 0x5c4dd124u,11);

    /* Round 2: j = 32..47 */
    RL0_XK(p71_rmd_f2, 3, 0x6ed9eba1u,11); RR0_K (p71_rmd_f2,    0x6d703ef3u, 9); RL1_XK(p71_rmd_f2, 3, 0x6ed9eba1u,11); RR1_K (p71_rmd_f2,    0x6d703ef3u, 9);
    RL0_K (p71_rmd_f2,    0x6ed9eba1u,13); RR0_XK(p71_rmd_f2, 5, 0x6d703ef3u, 7); RL1_K (p71_rmd_f2,    0x6ed9eba1u,13); RR1_XK(p71_rmd_f2, 5, 0x6d703ef3u, 7);
    RL0_K (p71_rmd_f2,    0x6ed9eba1u + 256u, 6); RR0_XK(p71_rmd_f2, 1, 0x6d703ef3u,15); RL1_K (p71_rmd_f2, 0x6ed9eba1u + 256u, 6); RR1_XK(p71_rmd_f2, 1, 0x6d703ef3u,15);
    RL0_XK(p71_rmd_f2, 4, 0x6ed9eba1u, 7); RR0_XK(p71_rmd_f2, 3, 0x6d703ef3u,11); RL1_XK(p71_rmd_f2, 4, 0x6ed9eba1u, 7); RR1_XK(p71_rmd_f2, 3, 0x6d703ef3u,11);
    RL0_K (p71_rmd_f2,    0x6ed9eba1u,14); RR0_XK(p71_rmd_f2, 7, 0x6d703ef3u, 8); RL1_K (p71_rmd_f2,    0x6ed9eba1u,14); RR1_XK(p71_rmd_f2, 7, 0x6d703ef3u, 8);
    RL0_K (p71_rmd_f2,    0x6ed9eba1u, 9); RR0_K (p71_rmd_f2,    0x6d703ef3u + 256u, 6); RL1_K (p71_rmd_f2, 0x6ed9eba1u, 9); RR1_K (p71_rmd_f2, 0x6d703ef3u + 256u, 6);
    RL0_K (p71_rmd_f2,    0x6ed9eba1u + 0x80u,13); RR0_XK(p71_rmd_f2, 6, 0x6d703ef3u, 6); RL1_K (p71_rmd_f2, 0x6ed9eba1u + 0x80u,13); RR1_XK(p71_rmd_f2, 6, 0x6d703ef3u, 6);
    RL0_XK(p71_rmd_f2, 1, 0x6ed9eba1u,15); RR0_K (p71_rmd_f2,    0x6d703ef3u,14); RL1_XK(p71_rmd_f2, 1, 0x6ed9eba1u,15); RR1_K (p71_rmd_f2,    0x6d703ef3u,14);
    RL0_XK(p71_rmd_f2, 2, 0x6ed9eba1u,14); RR0_K (p71_rmd_f2,    0x6d703ef3u,12); RL1_XK(p71_rmd_f2, 2, 0x6ed9eba1u,14); RR1_K (p71_rmd_f2,    0x6d703ef3u,12);
    RL0_XK(p71_rmd_f2, 7, 0x6ed9eba1u, 8); RR0_K (p71_rmd_f2,    0x6d703ef3u + 0x80u,13); RL1_XK(p71_rmd_f2, 7, 0x6ed9eba1u, 8); RR1_K (p71_rmd_f2, 0x6d703ef3u + 0x80u,13);
    RL0_XK(p71_rmd_f2, 0, 0x6ed9eba1u,13); RR0_K (p71_rmd_f2,    0x6d703ef3u, 5); RL1_XK(p71_rmd_f2, 0, 0x6ed9eba1u,13); RR1_K (p71_rmd_f2,    0x6d703ef3u, 5);
    RL0_XK(p71_rmd_f2, 6, 0x6ed9eba1u, 6); RR0_XK(p71_rmd_f2, 2, 0x6d703ef3u,14); RL1_XK(p71_rmd_f2, 6, 0x6ed9eba1u, 6); RR1_XK(p71_rmd_f2, 2, 0x6d703ef3u,14);
    RL0_K (p71_rmd_f2,    0x6ed9eba1u, 5); RR0_K (p71_rmd_f2,    0x6d703ef3u,13); RL1_K (p71_rmd_f2,    0x6ed9eba1u, 5); RR1_K (p71_rmd_f2,    0x6d703ef3u,13);
    RL0_K (p71_rmd_f2,    0x6ed9eba1u,12); RR0_XK(p71_rmd_f2, 0, 0x6d703ef3u,13); RL1_K (p71_rmd_f2,    0x6ed9eba1u,12); RR1_XK(p71_rmd_f2, 0, 0x6d703ef3u,13);
    RL0_XK(p71_rmd_f2, 5, 0x6ed9eba1u, 7); RR0_XK(p71_rmd_f2, 4, 0x6d703ef3u, 7); RL1_XK(p71_rmd_f2, 5, 0x6ed9eba1u, 7); RR1_XK(p71_rmd_f2, 4, 0x6d703ef3u, 7);
    RL0_K (p71_rmd_f2,    0x6ed9eba1u, 5); RR0_K (p71_rmd_f2,    0x6d703ef3u, 5); RL1_K (p71_rmd_f2,    0x6ed9eba1u, 5); RR1_K (p71_rmd_f2,    0x6d703ef3u, 5);

    /* Round 3: j = 48..63 */
    RL0_XK(p71_rmd_f3, 1, 0x8f1bbcdcu,11); RR0_K (p71_rmd_f1,    0x7a6d76e9u + 0x80u,15); RL1_XK(p71_rmd_f3, 1, 0x8f1bbcdcu,11); RR1_K (p71_rmd_f1, 0x7a6d76e9u + 0x80u,15);
    RL0_K (p71_rmd_f3,    0x8f1bbcdcu,12); RR0_XK(p71_rmd_f1, 6, 0x7a6d76e9u, 5); RL1_K (p71_rmd_f3,    0x8f1bbcdcu,12); RR1_XK(p71_rmd_f1, 6, 0x7a6d76e9u, 5);
    RL0_K (p71_rmd_f3,    0x8f1bbcdcu,14); RR0_XK(p71_rmd_f1, 4, 0x7a6d76e9u, 8); RL1_K (p71_rmd_f3,    0x8f1bbcdcu,14); RR1_XK(p71_rmd_f1, 4, 0x7a6d76e9u, 8);
    RL0_K (p71_rmd_f3,    0x8f1bbcdcu,15); RR0_XK(p71_rmd_f1, 1, 0x7a6d76e9u,11); RL1_K (p71_rmd_f3,    0x8f1bbcdcu,15); RR1_XK(p71_rmd_f1, 1, 0x7a6d76e9u,11);
    RL0_XK(p71_rmd_f3, 0, 0x8f1bbcdcu,14); RR0_XK(p71_rmd_f1, 3, 0x7a6d76e9u,14); RL1_XK(p71_rmd_f3, 0, 0x8f1bbcdcu,14); RR1_XK(p71_rmd_f1, 3, 0x7a6d76e9u,14);
    RL0_K (p71_rmd_f3,    0x8f1bbcdcu + 0x80u,15); RR0_K (p71_rmd_f1, 0x7a6d76e9u,14); RL1_K (p71_rmd_f3, 0x8f1bbcdcu + 0x80u,15); RR1_K (p71_rmd_f1, 0x7a6d76e9u,14);
    RL0_K (p71_rmd_f3,    0x8f1bbcdcu, 9); RR0_K (p71_rmd_f1,    0x7a6d76e9u, 6); RL1_K (p71_rmd_f3,    0x8f1bbcdcu, 9); RR1_K (p71_rmd_f1,    0x7a6d76e9u, 6);
    RL0_XK(p71_rmd_f3, 4, 0x8f1bbcdcu, 8); RR0_XK(p71_rmd_f1, 0, 0x7a6d76e9u,14); RL1_XK(p71_rmd_f3, 4, 0x8f1bbcdcu, 8); RR1_XK(p71_rmd_f1, 0, 0x7a6d76e9u,14);
    RL0_K (p71_rmd_f3,    0x8f1bbcdcu, 9); RR0_XK(p71_rmd_f1, 5, 0x7a6d76e9u, 6); RL1_K (p71_rmd_f3,    0x8f1bbcdcu, 9); RR1_XK(p71_rmd_f1, 5, 0x7a6d76e9u, 6);
    RL0_XK(p71_rmd_f3, 3, 0x8f1bbcdcu,14); RR0_K (p71_rmd_f1,    0x7a6d76e9u, 9); RL1_XK(p71_rmd_f3, 3, 0x8f1bbcdcu,14); RR1_K (p71_rmd_f1,    0x7a6d76e9u, 9);
    RL0_XK(p71_rmd_f3, 7, 0x8f1bbcdcu, 5); RR0_XK(p71_rmd_f1, 2, 0x7a6d76e9u,12); RL1_XK(p71_rmd_f3, 7, 0x8f1bbcdcu, 5); RR1_XK(p71_rmd_f1, 2, 0x7a6d76e9u,12);
    RL0_K (p71_rmd_f3,    0x8f1bbcdcu, 6); RR0_K (p71_rmd_f1,    0x7a6d76e9u, 9); RL1_K (p71_rmd_f3,    0x8f1bbcdcu, 6); RR1_K (p71_rmd_f1,    0x7a6d76e9u, 9);
    RL0_K (p71_rmd_f3,    0x8f1bbcdcu + 256u, 8); RR0_K (p71_rmd_f1, 0x7a6d76e9u,12); RL1_K (p71_rmd_f3, 0x8f1bbcdcu + 256u, 8); RR1_K (p71_rmd_f1, 0x7a6d76e9u,12);
    RL0_XK(p71_rmd_f3, 5, 0x8f1bbcdcu, 6); RR0_XK(p71_rmd_f1, 7, 0x7a6d76e9u, 5); RL1_XK(p71_rmd_f3, 5, 0x8f1bbcdcu, 6); RR1_XK(p71_rmd_f1, 7, 0x7a6d76e9u, 5);
    RL0_XK(p71_rmd_f3, 6, 0x8f1bbcdcu, 5); RR0_K (p71_rmd_f1,    0x7a6d76e9u,15); RL1_XK(p71_rmd_f3, 6, 0x8f1bbcdcu, 5); RR1_K (p71_rmd_f1,    0x7a6d76e9u,15);
    RL0_XK(p71_rmd_f3, 2, 0x8f1bbcdcu,12); RR0_K (p71_rmd_f1,    0x7a6d76e9u + 256u, 8); RL1_XK(p71_rmd_f3, 2, 0x8f1bbcdcu,12); RR1_K (p71_rmd_f1, 0x7a6d76e9u + 256u, 8);

    /* Round 4: j = 64..75 interleaved + Left j = 76 */
    RL0_XK(p71_rmd_f4, 4, 0xa953fd4eu, 9); RR0_0 (p71_rmd_f0,  8); RL1_XK(p71_rmd_f4, 4, 0xa953fd4eu, 9); RR1_0 (p71_rmd_f0,  8);
    RL0_XK(p71_rmd_f4, 0, 0xa953fd4eu,15); RR0_0 (p71_rmd_f0,  5); RL1_XK(p71_rmd_f4, 0, 0xa953fd4eu,15); RR1_0 (p71_rmd_f0,  5);
    RL0_XK(p71_rmd_f4, 5, 0xa953fd4eu, 5); RR0_0 (p71_rmd_f0, 12); RL1_XK(p71_rmd_f4, 5, 0xa953fd4eu, 5); RR1_0 (p71_rmd_f0, 12);
    RL0_K (p71_rmd_f4,    0xa953fd4eu,11); RR0_X (p71_rmd_f0, 4, 9); RL1_K (p71_rmd_f4,    0xa953fd4eu,11); RR1_X (p71_rmd_f0, 4, 9);
    RL0_XK(p71_rmd_f4, 7, 0xa953fd4eu, 6); RR0_X (p71_rmd_f0, 1,12); RL1_XK(p71_rmd_f4, 7, 0xa953fd4eu, 6); RR1_X (p71_rmd_f0, 1,12);
    RL0_K (p71_rmd_f4,    0xa953fd4eu, 8); RR0_X (p71_rmd_f0, 5, 5); RL1_K (p71_rmd_f4,    0xa953fd4eu, 8); RR1_X (p71_rmd_f0, 5, 5);
    RL0_XK(p71_rmd_f4, 2, 0xa953fd4eu,13); RR0_K (p71_rmd_f0, 0x80u,14); RL1_XK(p71_rmd_f4, 2, 0xa953fd4eu,13); RR1_K (p71_rmd_f0, 0x80u,14);
    RL0_K (p71_rmd_f4,    0xa953fd4eu,12); RR0_X (p71_rmd_f0, 7, 6); RL1_K (p71_rmd_f4,    0xa953fd4eu,12); RR1_X (p71_rmd_f0, 7, 6);
    RL0_K (p71_rmd_f4,    0xa953fd4eu + 256u, 5); RR0_X (p71_rmd_f0, 6, 8); RL1_K (p71_rmd_f4, 0xa953fd4eu + 256u, 5); RR1_X (p71_rmd_f0, 6, 8);
    RL0_XK(p71_rmd_f4, 1, 0xa953fd4eu,12); RR0_X (p71_rmd_f0, 2,13); RL1_XK(p71_rmd_f4, 1, 0xa953fd4eu,12); RR1_X (p71_rmd_f0, 2,13);
    RL0_XK(p71_rmd_f4, 3, 0xa953fd4eu,13); RR0_0 (p71_rmd_f0,  6); RL1_XK(p71_rmd_f4, 3, 0xa953fd4eu,13); RR1_0 (p71_rmd_f0,  6);
    RL0_K (p71_rmd_f4,    0xa953fd4eu + 0x80u,14); RR0_K (p71_rmd_f0, 256u, 5); RL1_K (p71_rmd_f4, 0xa953fd4eu + 0x80u,14); RR1_K (p71_rmd_f0, 256u, 5);
    RL0_K (p71_rmd_f4,    0xa953fd4eu,11); RL1_K (p71_rmd_f4,    0xa953fd4eu,11);

    const uint32_t tw2 = target_w[2];
    const uint32_t m0 = ((0x10325476u + p71_rotl32(bl0, 10u) + p71_rotl32(br0, 10u)) == tw2) ? 1u : 0u;
    const uint32_t m1 = ((0x10325476u + p71_rotl32(bl1, 10u) + p71_rotl32(br1, 10u)) == tw2) ? 2u : 0u;
    if (__builtin_expect((m0 | m1) == 0u, 1)) return 0u;

    uint32_t mask = 0u;
    if (m0) {
        RL0_XK(p71_rmd_f4, 6, 0xa953fd4eu, 8);
        RL0_K (p71_rmd_f4,    0xa953fd4eu, 5);
        RL0_K (p71_rmd_f4,    0xa953fd4eu, 6);
        RR0_X (p71_rmd_f0, 0,15);
        RR0_X (p71_rmd_f0, 3,13);
        RR0_0 (p71_rmd_f0, 11);
        RR0_0 (p71_rmd_f0, 11);
        if (((0xefcdab89u + cl0 + dr0) == target_w[0]) &&
            ((0x98badcfeu + dl0 + er0) == target_w[1]) &&
            ((0xc3d2e1f0u + al0 + br0) == target_w[3]) &&
            ((0x67452301u + bl0 + cr0) == target_w[4])) {
            mask |= 1u;
        }
    }
    if (m1) {
        RL1_XK(p71_rmd_f4, 6, 0xa953fd4eu, 8);
        RL1_K (p71_rmd_f4,    0xa953fd4eu, 5);
        RL1_K (p71_rmd_f4,    0xa953fd4eu, 6);
        RR1_X (p71_rmd_f0, 0,15);
        RR1_X (p71_rmd_f0, 3,13);
        RR1_0 (p71_rmd_f0, 11);
        RR1_0 (p71_rmd_f0, 11);
        if (((0xefcdab89u + cl1 + dr1) == target_w[0]) &&
            ((0x98badcfeu + dl1 + er1) == target_w[1]) &&
            ((0xc3d2e1f0u + al1 + br1) == target_w[3]) &&
            ((0x67452301u + bl1 + cr1) == target_w[4])) {
            mask |= 2u;
        }
    }

#undef RL0_X
#undef RL0_XK
#undef RL0_K
#undef RL0_0
#undef RR0_X
#undef RR0_XK
#undef RR0_K
#undef RR0_0
#undef RL1_X
#undef RL1_XK
#undef RL1_K
#undef RL1_0
#undef RR1_X
#undef RR1_XK
#undef RR1_K
#undef RR1_0
    return mask;
}
#endif /* !P71_HAS_SIMD4 */
#undef P71_RMD_S_XK
#undef P71_RMD_S_X
#undef P71_RMD_S_K
#undef P71_RMD_S_0

#if P71_HAS_SIMD4
/* 4-way SIMD RIPEMD-160 (ARM64 NEON & x86_64 SSE2): pairwise Left/Right interleaved
 * zero-word elimination + 153-step T_2 early-reject! */
#if P71_HAS_NEON
typedef uint32x4_t p71_v4u32_t;
#  define P71_VDUP(x)           vdupq_n_u32((x))
#  define P71_VADD(a, b)        vaddq_u32((a), (b))
#  define P71_VSUB(a, b)        vsubq_u32((a), (b))
#  define P71_VROTL32(v, s)     vsriq_n_u32(vshlq_n_u32((v), (s)), (v), 32 - (s))
#  if defined(__ARM_FEATURE_SHA3)
#    define P71_NEON_F0(x, y, z)   veor3q_u32((x), (y), (z))
#    define P71_NEON_BCAX(x, y, z) vbcaxq_u32((x), (y), (z))
#  else
#    define P71_NEON_F0(x, y, z)   veorq_u32(veorq_u32((x), (y)), (z))
#    define P71_NEON_BCAX(x, y, z) veorq_u32((x), vbicq_u32((y), (z)))
#  endif
#  define P71_NEON_F1(x, y, z)  vbslq_u32((x), (y), (z))
#  define P71_NEON_F3(x, y, z)  vbslq_u32((z), (x), (y))
#else
typedef __m128i p71_v4u32_t;
#  define P71_VDUP(x)           _mm_set1_epi32((int)(x))
#  define P71_VADD(a, b)        _mm_add_epi32((a), (b))
#  define P71_VSUB(a, b)        _mm_sub_epi32((a), (b))
#  define P71_VROTL32(v, s)     _mm_or_si128(_mm_slli_epi32((v), (s)), _mm_srli_epi32((v), 32 - (s)))
#  define P71_NEON_F0(x, y, z)  _mm_xor_si128(_mm_xor_si128((x), (y)), (z))
#  define P71_NEON_F1(x, y, z)  _mm_or_si128(_mm_and_si128((x), (y)), _mm_andnot_si128((x), (z)))
#  define P71_NEON_BCAX(x, y, z) _mm_xor_si128((x), _mm_andnot_si128((z), (y)))
#  define P71_NEON_F3(x, y, z)  _mm_or_si128(_mm_and_si128((x), (z)), _mm_andnot_si128((z), (y)))
#endif

/* Twos-Complement (K - 1) BCAX/ANDNOT RIPEMD-160 Gate Identity (p71-autoresearch KEEP #8):
 *   a + F_2(b,c,d) + X + K == a - BCAX(d,c,b) + X + (K - 1)  (mod 2^32)
 *   a + F_4(b,c,d) + X + K == a - BCAX(b,d,c) + X + (K - 1)  (mod 2^32)
 * Cuts F_2 and F_4 to 1 instruction on ARMv8.2-SHA3 (vbcaxq_u32) and 2 instructions
 * (ANDN + XOR, 0 all-ones mask register) on x86_64 SSE2/AVX2! */
#define P71_RMD_STEP_NXK(VTYPE, VADD, VROTL32, F, a, b, c, d, e, x_vec, k_vec, s) do { \
    VTYPE _axk = VADD(VADD((a), (x_vec)), (k_vec)); \
    VTYPE _t   = VADD(_axk, F((b), (c), (d))); \
    _t = VADD(VROTL32(_t, (s)), (e)); \
    (a) = (e); (e) = (d); (d) = VROTL32((c), 10); (c) = (b); (b) = _t; \
} while (0)
#define P71_RMD_STEP_NXK_F2(VTYPE, VADD, VSUB, VROTL32, VBCAX, a, b, c, d, e, x_vec, km1_vec, s) do { \
    VTYPE _axk = VADD(VADD((a), (x_vec)), (km1_vec)); \
    VTYPE _t   = VSUB(_axk, VBCAX((d), (c), (b))); \
    _t = VADD(VROTL32(_t, (s)), (e)); \
    (a) = (e); (e) = (d); (d) = VROTL32((c), 10); (c) = (b); (b) = _t; \
} while (0)
#define P71_RMD_STEP_NK_F2(VTYPE, VADD, VSUB, VROTL32, VBCAX, a, b, c, d, e, km1_vec, s) do { \
    VTYPE _ak = VADD((a), (km1_vec)); \
    VTYPE _t  = VSUB(_ak, VBCAX((d), (c), (b))); \
    _t = VADD(VROTL32(_t, (s)), (e)); \
    (a) = (e); (e) = (d); (d) = VROTL32((c), 10); (c) = (b); (b) = _t; \
} while (0)
#define P71_RMD_STEP_NXK_F4(VTYPE, VADD, VSUB, VROTL32, VBCAX, a, b, c, d, e, x_vec, km1_vec, s) do { \
    VTYPE _axk = VADD(VADD((a), (x_vec)), (km1_vec)); \
    VTYPE _t   = VSUB(_axk, VBCAX((b), (d), (c))); \
    _t = VADD(VROTL32(_t, (s)), (e)); \
    (a) = (e); (e) = (d); (d) = VROTL32((c), 10); (c) = (b); (b) = _t; \
} while (0)
#define P71_RMD_STEP_NK_F4(VTYPE, VADD, VSUB, VROTL32, VBCAX, a, b, c, d, e, km1_vec, s) do { \
    VTYPE _ak = VADD((a), (km1_vec)); \
    VTYPE _t  = VSUB(_ak, VBCAX((b), (d), (c))); \
    _t = VADD(VROTL32(_t, (s)), (e)); \
    (a) = (e); (e) = (d); (d) = VROTL32((c), 10); (c) = (b); (b) = _t; \
} while (0)
#define P71_RMD_STEP_NX(VTYPE, VADD, VROTL32, F, a, b, c, d, e, x_vec, s) do { \
    VTYPE _t = VADD(VADD((a), (x_vec)), F((b), (c), (d))); \
    _t = VADD(VROTL32(_t, (s)), (e)); \
    (a) = (e); (e) = (d); (d) = VROTL32((c), 10); (c) = (b); (b) = _t; \
} while (0)
#define P71_RMD_STEP_NK(VTYPE, VADD, VROTL32, F, a, b, c, d, e, k_vec, s) do { \
    VTYPE _t = VADD(VADD((a), (k_vec)), F((b), (c), (d))); \
    _t = VADD(VROTL32(_t, (s)), (e)); \
    (a) = (e); (e) = (d); (d) = VROTL32((c), 10); (c) = (b); (b) = _t; \
} while (0)
#define P71_RMD_STEP_N0(VTYPE, VADD, VROTL32, F, a, b, c, d, e, s) do { \
    VTYPE _t = VADD((a), F((b), (c), (d))); \
    _t = VADD(VROTL32(_t, (s)), (e)); \
    (a) = (e); (e) = (d); (d) = VROTL32((c), 10); (c) = (b); (b) = _t; \
} while (0)

#define P71_RMD_PREFIX_76(VTYPE, VDUP, VADD, VSUB, VROTL32, VF0, VF1, VF3, VBCAX) \
    VTYPE al = VDUP(0x67452301u), bl = VDUP(0xefcdab89u); \
    VTYPE cl = VDUP(0x98badcfeu), dl = VDUP(0x10325476u), el = VDUP(0xc3d2e1f0u); \
    VTYPE ar = al, br = bl, cr = cl, dr = dl, er = el; \
    do { \
        const VTYPE k80 = VDUP(0x80u), k256 = VDUP(256u); \
        const VTYPE kr0 = VDUP(0x50a28be5u), kr0_80 = VDUP(0x50a28be5u + 0x80u), kr0_256 = VDUP(0x50a28be5u + 256u); \
        P71_RMD_STEP_NX (VTYPE, VADD, VROTL32, VF0, al, bl, cl, dl, el, x0, 11);      P71_RMD_STEP_NXK_F4(VTYPE, VADD, VSUB, VROTL32, VBCAX, ar, br, cr, dr, er, x5, kr0, 8); \
        P71_RMD_STEP_NX (VTYPE, VADD, VROTL32, VF0, al, bl, cl, dl, el, x1, 14);      P71_RMD_STEP_NK_F4 (VTYPE, VADD, VSUB, VROTL32, VBCAX, ar, br, cr, dr, er, kr0_256, 9); \
        P71_RMD_STEP_NX (VTYPE, VADD, VROTL32, VF0, al, bl, cl, dl, el, x2, 15);      P71_RMD_STEP_NXK_F4(VTYPE, VADD, VSUB, VROTL32, VBCAX, ar, br, cr, dr, er, x7, kr0, 9); \
        P71_RMD_STEP_NX (VTYPE, VADD, VROTL32, VF0, al, bl, cl, dl, el, x3, 12);      P71_RMD_STEP_NXK_F4(VTYPE, VADD, VSUB, VROTL32, VBCAX, ar, br, cr, dr, er, x0, kr0, 11); \
        P71_RMD_STEP_NX (VTYPE, VADD, VROTL32, VF0, al, bl, cl, dl, el, x4,  5);      P71_RMD_STEP_NK_F4 (VTYPE, VADD, VSUB, VROTL32, VBCAX, ar, br, cr, dr, er, kr0, 13); \
        P71_RMD_STEP_NX (VTYPE, VADD, VROTL32, VF0, al, bl, cl, dl, el, x5,  8);      P71_RMD_STEP_NXK_F4(VTYPE, VADD, VSUB, VROTL32, VBCAX, ar, br, cr, dr, er, x2, kr0, 15); \
        P71_RMD_STEP_NX (VTYPE, VADD, VROTL32, VF0, al, bl, cl, dl, el, x6,  7);      P71_RMD_STEP_NK_F4 (VTYPE, VADD, VSUB, VROTL32, VBCAX, ar, br, cr, dr, er, kr0, 15); \
        P71_RMD_STEP_NX (VTYPE, VADD, VROTL32, VF0, al, bl, cl, dl, el, x7,  9);      P71_RMD_STEP_NXK_F4(VTYPE, VADD, VSUB, VROTL32, VBCAX, ar, br, cr, dr, er, x4, kr0, 5); \
        P71_RMD_STEP_NK (VTYPE, VADD, VROTL32, VF0, al, bl, cl, dl, el, k80, 11);     P71_RMD_STEP_NK_F4 (VTYPE, VADD, VSUB, VROTL32, VBCAX, ar, br, cr, dr, er, kr0, 7); \
        P71_RMD_STEP_N0 (VTYPE, VADD, VROTL32, VF0, al, bl, cl, dl, el, 13);          P71_RMD_STEP_NXK_F4(VTYPE, VADD, VSUB, VROTL32, VBCAX, ar, br, cr, dr, er, x6, kr0, 7); \
        P71_RMD_STEP_N0 (VTYPE, VADD, VROTL32, VF0, al, bl, cl, dl, el, 14);          P71_RMD_STEP_NK_F4 (VTYPE, VADD, VSUB, VROTL32, VBCAX, ar, br, cr, dr, er, kr0, 8); \
        P71_RMD_STEP_N0 (VTYPE, VADD, VROTL32, VF0, al, bl, cl, dl, el, 15);          P71_RMD_STEP_NK_F4 (VTYPE, VADD, VSUB, VROTL32, VBCAX, ar, br, cr, dr, er, kr0_80, 11); \
        P71_RMD_STEP_N0 (VTYPE, VADD, VROTL32, VF0, al, bl, cl, dl, el,  6);          P71_RMD_STEP_NXK_F4(VTYPE, VADD, VSUB, VROTL32, VBCAX, ar, br, cr, dr, er, x1, kr0, 14); \
        P71_RMD_STEP_N0 (VTYPE, VADD, VROTL32, VF0, al, bl, cl, dl, el,  7);          P71_RMD_STEP_NK_F4 (VTYPE, VADD, VSUB, VROTL32, VBCAX, ar, br, cr, dr, er, kr0, 14); \
        P71_RMD_STEP_NK (VTYPE, VADD, VROTL32, VF0, al, bl, cl, dl, el, k256, 9);     P71_RMD_STEP_NXK_F4(VTYPE, VADD, VSUB, VROTL32, VBCAX, ar, br, cr, dr, er, x3, kr0, 12); \
        P71_RMD_STEP_N0 (VTYPE, VADD, VROTL32, VF0, al, bl, cl, dl, el,  8);          P71_RMD_STEP_NK_F4 (VTYPE, VADD, VSUB, VROTL32, VBCAX, ar, br, cr, dr, er, kr0, 6); \
    } while (0); \
    do { \
        const VTYPE kl1 = VDUP(0x5a827999u), kl1_80 = VDUP(0x5a827999u + 0x80u), kl1_256 = VDUP(0x5a827999u + 256u); \
        const VTYPE kr1 = VDUP(0x5c4dd124u), kr1_80 = VDUP(0x5c4dd124u + 0x80u), kr1_256 = VDUP(0x5c4dd124u + 256u); \
        P71_RMD_STEP_NXK(VTYPE, VADD, VROTL32, VF1, al, bl, cl, dl, el, x7, kl1, 7);  P71_RMD_STEP_NXK(VTYPE, VADD, VROTL32, VF3, ar, br, cr, dr, er, x6, kr1, 9); \
        P71_RMD_STEP_NXK(VTYPE, VADD, VROTL32, VF1, al, bl, cl, dl, el, x4, kl1, 6);  P71_RMD_STEP_NK (VTYPE, VADD, VROTL32, VF3, ar, br, cr, dr, er, kr1, 13); \
        P71_RMD_STEP_NK (VTYPE, VADD, VROTL32, VF1, al, bl, cl, dl, el, kl1, 8);      P71_RMD_STEP_NXK(VTYPE, VADD, VROTL32, VF3, ar, br, cr, dr, er, x3, kr1, 15); \
        P71_RMD_STEP_NXK(VTYPE, VADD, VROTL32, VF1, al, bl, cl, dl, el, x1, kl1, 13); P71_RMD_STEP_NXK(VTYPE, VADD, VROTL32, VF3, ar, br, cr, dr, er, x7, kr1, 7); \
        P71_RMD_STEP_NK (VTYPE, VADD, VROTL32, VF1, al, bl, cl, dl, el, kl1, 11);     P71_RMD_STEP_NXK(VTYPE, VADD, VROTL32, VF3, ar, br, cr, dr, er, x0, kr1, 12); \
        P71_RMD_STEP_NXK(VTYPE, VADD, VROTL32, VF1, al, bl, cl, dl, el, x6, kl1, 9);  P71_RMD_STEP_NK (VTYPE, VADD, VROTL32, VF3, ar, br, cr, dr, er, kr1, 8); \
        P71_RMD_STEP_NK (VTYPE, VADD, VROTL32, VF1, al, bl, cl, dl, el, kl1, 7);      P71_RMD_STEP_NXK(VTYPE, VADD, VROTL32, VF3, ar, br, cr, dr, er, x5, kr1, 9); \
        P71_RMD_STEP_NXK(VTYPE, VADD, VROTL32, VF1, al, bl, cl, dl, el, x3, kl1, 15); P71_RMD_STEP_NK (VTYPE, VADD, VROTL32, VF3, ar, br, cr, dr, er, kr1, 11); \
        P71_RMD_STEP_NK (VTYPE, VADD, VROTL32, VF1, al, bl, cl, dl, el, kl1, 7);      P71_RMD_STEP_NK (VTYPE, VADD, VROTL32, VF3, ar, br, cr, dr, er, kr1_256, 7); \
        P71_RMD_STEP_NXK(VTYPE, VADD, VROTL32, VF1, al, bl, cl, dl, el, x0, kl1, 12); P71_RMD_STEP_NK (VTYPE, VADD, VROTL32, VF3, ar, br, cr, dr, er, kr1, 7); \
        P71_RMD_STEP_NK (VTYPE, VADD, VROTL32, VF1, al, bl, cl, dl, el, kl1, 15);     P71_RMD_STEP_NK (VTYPE, VADD, VROTL32, VF3, ar, br, cr, dr, er, kr1_80, 12); \
        P71_RMD_STEP_NXK(VTYPE, VADD, VROTL32, VF1, al, bl, cl, dl, el, x5, kl1, 9);  P71_RMD_STEP_NK (VTYPE, VADD, VROTL32, VF3, ar, br, cr, dr, er, kr1, 7); \
        P71_RMD_STEP_NXK(VTYPE, VADD, VROTL32, VF1, al, bl, cl, dl, el, x2, kl1, 11); P71_RMD_STEP_NXK(VTYPE, VADD, VROTL32, VF3, ar, br, cr, dr, er, x4, kr1, 6); \
        P71_RMD_STEP_NK (VTYPE, VADD, VROTL32, VF1, al, bl, cl, dl, el, kl1_256, 7);  P71_RMD_STEP_NK (VTYPE, VADD, VROTL32, VF3, ar, br, cr, dr, er, kr1, 15); \
        P71_RMD_STEP_NK (VTYPE, VADD, VROTL32, VF1, al, bl, cl, dl, el, kl1, 13);     P71_RMD_STEP_NXK(VTYPE, VADD, VROTL32, VF3, ar, br, cr, dr, er, x1, kr1, 13); \
        P71_RMD_STEP_NK (VTYPE, VADD, VROTL32, VF1, al, bl, cl, dl, el, kl1_80, 12);  P71_RMD_STEP_NXK(VTYPE, VADD, VROTL32, VF3, ar, br, cr, dr, er, x2, kr1, 11); \
    } while (0); \
    do { \
        const VTYPE kl2 = VDUP(0x6ed9eba0u), kl2_80 = VDUP(0x6ed9eba0u + 0x80u), kl2_256 = VDUP(0x6ed9eba0u + 256u); \
        const VTYPE kr2 = VDUP(0x6d703ef2u), kr2_80 = VDUP(0x6d703ef2u + 0x80u), kr2_256 = VDUP(0x6d703ef2u + 256u); \
        P71_RMD_STEP_NXK_F2(VTYPE, VADD, VSUB, VROTL32, VBCAX, al, bl, cl, dl, el, x3, kl2, 11); P71_RMD_STEP_NK_F2 (VTYPE, VADD, VSUB, VROTL32, VBCAX, ar, br, cr, dr, er, kr2, 9); \
        P71_RMD_STEP_NK_F2 (VTYPE, VADD, VSUB, VROTL32, VBCAX, al, bl, cl, dl, el, kl2, 13);     P71_RMD_STEP_NXK_F2(VTYPE, VADD, VSUB, VROTL32, VBCAX, ar, br, cr, dr, er, x5, kr2, 7); \
        P71_RMD_STEP_NK_F2 (VTYPE, VADD, VSUB, VROTL32, VBCAX, al, bl, cl, dl, el, kl2_256, 6);  P71_RMD_STEP_NXK_F2(VTYPE, VADD, VSUB, VROTL32, VBCAX, ar, br, cr, dr, er, x1, kr2, 15); \
        P71_RMD_STEP_NXK_F2(VTYPE, VADD, VSUB, VROTL32, VBCAX, al, bl, cl, dl, el, x4, kl2, 7);  P71_RMD_STEP_NXK_F2(VTYPE, VADD, VSUB, VROTL32, VBCAX, ar, br, cr, dr, er, x3, kr2, 11); \
        P71_RMD_STEP_NK_F2 (VTYPE, VADD, VSUB, VROTL32, VBCAX, al, bl, cl, dl, el, kl2, 14);     P71_RMD_STEP_NXK_F2(VTYPE, VADD, VSUB, VROTL32, VBCAX, ar, br, cr, dr, er, x7, kr2, 8); \
        P71_RMD_STEP_NK_F2 (VTYPE, VADD, VSUB, VROTL32, VBCAX, al, bl, cl, dl, el, kl2, 9);      P71_RMD_STEP_NK_F2 (VTYPE, VADD, VSUB, VROTL32, VBCAX, ar, br, cr, dr, er, kr2_256, 6); \
        P71_RMD_STEP_NK_F2 (VTYPE, VADD, VSUB, VROTL32, VBCAX, al, bl, cl, dl, el, kl2_80, 13);  P71_RMD_STEP_NXK_F2(VTYPE, VADD, VSUB, VROTL32, VBCAX, ar, br, cr, dr, er, x6, kr2, 6); \
        P71_RMD_STEP_NXK_F2(VTYPE, VADD, VSUB, VROTL32, VBCAX, al, bl, cl, dl, el, x1, kl2, 15); P71_RMD_STEP_NK_F2 (VTYPE, VADD, VSUB, VROTL32, VBCAX, ar, br, cr, dr, er, kr2, 14); \
        P71_RMD_STEP_NXK_F2(VTYPE, VADD, VSUB, VROTL32, VBCAX, al, bl, cl, dl, el, x2, kl2, 14); P71_RMD_STEP_NK_F2 (VTYPE, VADD, VSUB, VROTL32, VBCAX, ar, br, cr, dr, er, kr2, 12); \
        P71_RMD_STEP_NXK_F2(VTYPE, VADD, VSUB, VROTL32, VBCAX, al, bl, cl, dl, el, x7, kl2, 8);  P71_RMD_STEP_NK_F2 (VTYPE, VADD, VSUB, VROTL32, VBCAX, ar, br, cr, dr, er, kr2_80, 13); \
        P71_RMD_STEP_NXK_F2(VTYPE, VADD, VSUB, VROTL32, VBCAX, al, bl, cl, dl, el, x0, kl2, 13); P71_RMD_STEP_NK_F2 (VTYPE, VADD, VSUB, VROTL32, VBCAX, ar, br, cr, dr, er, kr2, 5); \
        P71_RMD_STEP_NXK_F2(VTYPE, VADD, VSUB, VROTL32, VBCAX, al, bl, cl, dl, el, x6, kl2, 6);  P71_RMD_STEP_NXK_F2(VTYPE, VADD, VSUB, VROTL32, VBCAX, ar, br, cr, dr, er, x2, kr2, 14); \
        P71_RMD_STEP_NK_F2 (VTYPE, VADD, VSUB, VROTL32, VBCAX, al, bl, cl, dl, el, kl2, 5);      P71_RMD_STEP_NK_F2 (VTYPE, VADD, VSUB, VROTL32, VBCAX, ar, br, cr, dr, er, kr2, 13); \
        P71_RMD_STEP_NK_F2 (VTYPE, VADD, VSUB, VROTL32, VBCAX, al, bl, cl, dl, el, kl2, 12);     P71_RMD_STEP_NXK_F2(VTYPE, VADD, VSUB, VROTL32, VBCAX, ar, br, cr, dr, er, x0, kr2, 13); \
        P71_RMD_STEP_NXK_F2(VTYPE, VADD, VSUB, VROTL32, VBCAX, al, bl, cl, dl, el, x5, kl2, 7);  P71_RMD_STEP_NXK_F2(VTYPE, VADD, VSUB, VROTL32, VBCAX, ar, br, cr, dr, er, x4, kr2, 7); \
        P71_RMD_STEP_NK_F2 (VTYPE, VADD, VSUB, VROTL32, VBCAX, al, bl, cl, dl, el, kl2, 5);      P71_RMD_STEP_NK_F2 (VTYPE, VADD, VSUB, VROTL32, VBCAX, ar, br, cr, dr, er, kr2, 5); \
    } while (0); \
    do { \
        const VTYPE kl3 = VDUP(0x8f1bbcdcu), kl3_80 = VDUP(0x8f1bbcdcu + 0x80u), kl3_256 = VDUP(0x8f1bbcdcu + 256u); \
        const VTYPE kr3 = VDUP(0x7a6d76e9u), kr3_80 = VDUP(0x7a6d76e9u + 0x80u), kr3_256 = VDUP(0x7a6d76e9u + 256u); \
        P71_RMD_STEP_NXK(VTYPE, VADD, VROTL32, VF3, al, bl, cl, dl, el, x1, kl3, 11); P71_RMD_STEP_NK (VTYPE, VADD, VROTL32, VF1, ar, br, cr, dr, er, kr3_80, 15); \
        P71_RMD_STEP_NK (VTYPE, VADD, VROTL32, VF3, al, bl, cl, dl, el, kl3, 12);     P71_RMD_STEP_NXK(VTYPE, VADD, VROTL32, VF1, ar, br, cr, dr, er, x6, kr3, 5); \
        P71_RMD_STEP_NK (VTYPE, VADD, VROTL32, VF3, al, bl, cl, dl, el, kl3, 14);     P71_RMD_STEP_NXK(VTYPE, VADD, VROTL32, VF1, ar, br, cr, dr, er, x4, kr3, 8); \
        P71_RMD_STEP_NK (VTYPE, VADD, VROTL32, VF3, al, bl, cl, dl, el, kl3, 15);     P71_RMD_STEP_NXK(VTYPE, VADD, VROTL32, VF1, ar, br, cr, dr, er, x1, kr3, 11); \
        P71_RMD_STEP_NXK(VTYPE, VADD, VROTL32, VF3, al, bl, cl, dl, el, x0, kl3, 14); P71_RMD_STEP_NXK(VTYPE, VADD, VROTL32, VF1, ar, br, cr, dr, er, x3, kr3, 14); \
        P71_RMD_STEP_NK (VTYPE, VADD, VROTL32, VF3, al, bl, cl, dl, el, kl3_80, 15);  P71_RMD_STEP_NK (VTYPE, VADD, VROTL32, VF1, ar, br, cr, dr, er, kr3, 14); \
        P71_RMD_STEP_NK (VTYPE, VADD, VROTL32, VF3, al, bl, cl, dl, el, kl3, 9);      P71_RMD_STEP_NK (VTYPE, VADD, VROTL32, VF1, ar, br, cr, dr, er, kr3, 6); \
        P71_RMD_STEP_NXK(VTYPE, VADD, VROTL32, VF3, al, bl, cl, dl, el, x4, kl3, 8);  P71_RMD_STEP_NXK(VTYPE, VADD, VROTL32, VF1, ar, br, cr, dr, er, x0, kr3, 14); \
        P71_RMD_STEP_NK (VTYPE, VADD, VROTL32, VF3, al, bl, cl, dl, el, kl3, 9);      P71_RMD_STEP_NXK(VTYPE, VADD, VROTL32, VF1, ar, br, cr, dr, er, x5, kr3, 6); \
        P71_RMD_STEP_NXK(VTYPE, VADD, VROTL32, VF3, al, bl, cl, dl, el, x3, kl3, 14); P71_RMD_STEP_NK (VTYPE, VADD, VROTL32, VF1, ar, br, cr, dr, er, kr3, 9); \
        P71_RMD_STEP_NXK(VTYPE, VADD, VROTL32, VF3, al, bl, cl, dl, el, x7, kl3, 5);  P71_RMD_STEP_NXK(VTYPE, VADD, VROTL32, VF1, ar, br, cr, dr, er, x2, kr3, 12); \
        P71_RMD_STEP_NK (VTYPE, VADD, VROTL32, VF3, al, bl, cl, dl, el, kl3, 6);      P71_RMD_STEP_NK (VTYPE, VADD, VROTL32, VF1, ar, br, cr, dr, er, kr3, 9); \
        P71_RMD_STEP_NK (VTYPE, VADD, VROTL32, VF3, al, bl, cl, dl, el, kl3_256, 8);  P71_RMD_STEP_NK (VTYPE, VADD, VROTL32, VF1, ar, br, cr, dr, er, kr3, 12); \
        P71_RMD_STEP_NXK(VTYPE, VADD, VROTL32, VF3, al, bl, cl, dl, el, x5, kl3, 6);  P71_RMD_STEP_NXK(VTYPE, VADD, VROTL32, VF1, ar, br, cr, dr, er, x7, kr3, 5); \
        P71_RMD_STEP_NXK(VTYPE, VADD, VROTL32, VF3, al, bl, cl, dl, el, x6, kl3, 5);  P71_RMD_STEP_NK (VTYPE, VADD, VROTL32, VF1, ar, br, cr, dr, er, kr3, 15); \
        P71_RMD_STEP_NXK(VTYPE, VADD, VROTL32, VF3, al, bl, cl, dl, el, x2, kl3, 12); P71_RMD_STEP_NK (VTYPE, VADD, VROTL32, VF1, ar, br, cr, dr, er, kr3_256, 8); \
    } while (0); \
    const VTYPE kl4 = VDUP(0xa953fd4du); \
    do { \
        const VTYPE k80 = VDUP(0x80u), k256 = VDUP(256u); \
        const VTYPE kl4_80 = VDUP(0xa953fd4du + 0x80u), kl4_256 = VDUP(0xa953fd4du + 256u); \
        P71_RMD_STEP_NXK_F4(VTYPE, VADD, VSUB, VROTL32, VBCAX, al, bl, cl, dl, el, x4, kl4, 9);  P71_RMD_STEP_N0 (VTYPE, VADD, VROTL32, VF0, ar, br, cr, dr, er, 8); \
        P71_RMD_STEP_NXK_F4(VTYPE, VADD, VSUB, VROTL32, VBCAX, al, bl, cl, dl, el, x0, kl4, 15); P71_RMD_STEP_N0 (VTYPE, VADD, VROTL32, VF0, ar, br, cr, dr, er, 5); \
        P71_RMD_STEP_NXK_F4(VTYPE, VADD, VSUB, VROTL32, VBCAX, al, bl, cl, dl, el, x5, kl4, 5);  P71_RMD_STEP_N0 (VTYPE, VADD, VROTL32, VF0, ar, br, cr, dr, er, 12); \
        P71_RMD_STEP_NK_F4 (VTYPE, VADD, VSUB, VROTL32, VBCAX, al, bl, cl, dl, el, kl4, 11);     P71_RMD_STEP_NX (VTYPE, VADD, VROTL32, VF0, ar, br, cr, dr, er, x4, 9); \
        P71_RMD_STEP_NXK_F4(VTYPE, VADD, VSUB, VROTL32, VBCAX, al, bl, cl, dl, el, x7, kl4, 6);  P71_RMD_STEP_NX (VTYPE, VADD, VROTL32, VF0, ar, br, cr, dr, er, x1, 12); \
        P71_RMD_STEP_NK_F4 (VTYPE, VADD, VSUB, VROTL32, VBCAX, al, bl, cl, dl, el, kl4, 8);      P71_RMD_STEP_NX (VTYPE, VADD, VROTL32, VF0, ar, br, cr, dr, er, x5, 5); \
        P71_RMD_STEP_NXK_F4(VTYPE, VADD, VSUB, VROTL32, VBCAX, al, bl, cl, dl, el, x2, kl4, 13); P71_RMD_STEP_NK (VTYPE, VADD, VROTL32, VF0, ar, br, cr, dr, er, k80, 14); \
        P71_RMD_STEP_NK_F4 (VTYPE, VADD, VSUB, VROTL32, VBCAX, al, bl, cl, dl, el, kl4, 12);     P71_RMD_STEP_NX (VTYPE, VADD, VROTL32, VF0, ar, br, cr, dr, er, x7, 6); \
        P71_RMD_STEP_NK_F4 (VTYPE, VADD, VSUB, VROTL32, VBCAX, al, bl, cl, dl, el, kl4_256, 5);  P71_RMD_STEP_NX (VTYPE, VADD, VROTL32, VF0, ar, br, cr, dr, er, x6, 8); \
        P71_RMD_STEP_NXK_F4(VTYPE, VADD, VSUB, VROTL32, VBCAX, al, bl, cl, dl, el, x1, kl4, 12); P71_RMD_STEP_NX (VTYPE, VADD, VROTL32, VF0, ar, br, cr, dr, er, x2, 13); \
        P71_RMD_STEP_NXK_F4(VTYPE, VADD, VSUB, VROTL32, VBCAX, al, bl, cl, dl, el, x3, kl4, 13); P71_RMD_STEP_N0 (VTYPE, VADD, VROTL32, VF0, ar, br, cr, dr, er, 6); \
        P71_RMD_STEP_NK_F4 (VTYPE, VADD, VSUB, VROTL32, VBCAX, al, bl, cl, dl, el, kl4_80, 14); \
        { \
            VTYPE _tr = VADD(VROTL32(VADD(VADD(ar, k256), VF0(br, cr, dr)), 5), er); \
            ar = er; er = dr; dr = cr; cr = br; br = _tr; \
        } \
        { \
            VTYPE _tl = VADD(VROTL32(VSUB(VADD(al, kl4), VBCAX(bl, dl, cl)), 11), el); \
            al = el; el = dl; dl = cl; cl = bl; bl = _tl; \
        } \
    } while (0); \
    VTYPE o2 = VADD(VADD(VDUP(0x10325476u), VROTL32(bl, 10)), VROTL32(br, 10))

#define P71_RMD_SUFFIX_7(VTYPE, VDUP, VADD, VSUB, VROTL32, VF0, VBCAX) \
    dl = VROTL32(dl, 10); \
    dr = VROTL32(dr, 10); \
    P71_RMD_STEP_NXK_F4(VTYPE, VADD, VSUB, VROTL32, VBCAX, al, bl, cl, dl, el, x6, kl4, 8); \
    P71_RMD_STEP_NK_F4 (VTYPE, VADD, VSUB, VROTL32, VBCAX, al, bl, cl, dl, el, kl4, 5); \
    P71_RMD_STEP_NK_F4 (VTYPE, VADD, VSUB, VROTL32, VBCAX, al, bl, cl, dl, el, kl4, 6); \
    P71_RMD_STEP_NX (VTYPE, VADD, VROTL32, VF0, ar, br, cr, dr, er, x0, 15); \
    P71_RMD_STEP_NX (VTYPE, VADD, VROTL32, VF0, ar, br, cr, dr, er, x3, 13); \
    P71_RMD_STEP_N0 (VTYPE, VADD, VROTL32, VF0, ar, br, cr, dr, er, 11); \
    P71_RMD_STEP_N0 (VTYPE, VADD, VROTL32, VF0, ar, br, cr, dr, er, 11); \
    VTYPE o0 = VADD(VADD(VDUP(0xefcdab89u), cl), dr); \
    VTYPE o1 = VADD(VADD(VDUP(0x98badcfeu), dl), er); \
    VTYPE o3 = VADD(VADD(VDUP(0xc3d2e1f0u), al), br); \
    VTYPE o4 = VADD(VADD(VDUP(0x67452301u), bl), cr)

static inline uint32_t p71_ripemd160_x4_vecs_simd4(
    p71_v4u32_t x0, p71_v4u32_t x1, p71_v4u32_t x2, p71_v4u32_t x3,
    p71_v4u32_t x4, p71_v4u32_t x5, p71_v4u32_t x6, p71_v4u32_t x7,
    const uint32_t target_w[5]
) {
    P71_RMD_PREFIX_76(p71_v4u32_t, P71_VDUP, P71_VADD, P71_VSUB, P71_VROTL32,
                      P71_NEON_F0, P71_NEON_F1, P71_NEON_F3, P71_NEON_BCAX);
#if P71_HAS_NEON
    uint32x4_t m2 = vceqq_u32(o2, vdupq_n_u32(target_w[2]));
    if (__builtin_expect(vmaxvq_u32(m2) == 0u, 1)) return 0u;
#else
    __m128i m2 = _mm_cmpeq_epi32(o2, _mm_set1_epi32((int)target_w[2]));
    if (__builtin_expect(_mm_movemask_epi8(m2) == 0, 1)) return 0u;
#endif
    P71_RMD_SUFFIX_7(p71_v4u32_t, P71_VDUP, P71_VADD, P71_VSUB, P71_VROTL32, P71_NEON_F0, P71_NEON_BCAX);
#if P71_HAS_NEON
    uint32x4_t m = vandq_u32(m2, vceqq_u32(o0, vdupq_n_u32(target_w[0])));
    m = vandq_u32(m, vceqq_u32(o1, vdupq_n_u32(target_w[1])));
    m = vandq_u32(m, vceqq_u32(o3, vdupq_n_u32(target_w[3])));
    m = vandq_u32(m, vceqq_u32(o4, vdupq_n_u32(target_w[4])));
    uint32_t lanes[4];
    vst1q_u32(lanes, m);
    uint32_t mask = 0u;
    for (uint32_t i = 0u; i < 4u; ++i) {
        if (lanes[i] != 0u) mask |= (1u << i);
    }
    return mask;
#else
    __m128i m = _mm_and_si128(m2, _mm_cmpeq_epi32(o0, _mm_set1_epi32((int)target_w[0])));
    m = _mm_and_si128(m, _mm_cmpeq_epi32(o1, _mm_set1_epi32((int)target_w[1])));
    m = _mm_and_si128(m, _mm_cmpeq_epi32(o3, _mm_set1_epi32((int)target_w[3])));
    m = _mm_and_si128(m, _mm_cmpeq_epi32(o4, _mm_set1_epi32((int)target_w[4])));
    int bmask = _mm_movemask_epi8(m);
    uint32_t mask = 0u;
    for (uint32_t i = 0u; i < 4u; ++i) {
        if (((bmask >> (4u * i)) & 0xF) == 0xF) mask |= (1u << i);
    }
    return mask;
#endif
}

#if P71_HAS_X86_RUNTIME_SIMD
#define P71_AVX2_DUP(x)        _mm256_set1_epi32((int)(x))
#define P71_AVX2_ADD(a, b)     _mm256_add_epi32((a), (b))
#define P71_AVX2_SUB(a, b)     _mm256_sub_epi32((a), (b))
#define P71_AVX2_ROTL32(v, s)  _mm256_or_si256(_mm256_slli_epi32((v), (s)), _mm256_srli_epi32((v), 32 - (s)))
#define P71_AVX2_F0(x, y, z)   _mm256_xor_si256(_mm256_xor_si256((x), (y)), (z))
#define P71_AVX2_F1(x, y, z)   _mm256_or_si256(_mm256_and_si256((x), (y)), _mm256_andnot_si256((x), (z)))
#define P71_AVX2_BCAX(x, y, z) _mm256_xor_si256((x), _mm256_andnot_si256((z), (y)))
#define P71_AVX2_F3(x, y, z)   _mm256_or_si256(_mm256_and_si256((x), (z)), _mm256_andnot_si256((z), (y)))

static inline __attribute__((target("avx2,bmi,bmi2"))) uint32_t p71_ripemd160_x8_match_avx2(
    const uint32_t s0[8], const uint32_t s1[8], const uint32_t s2[8], const uint32_t s3[8],
    const uint32_t s4[8], const uint32_t s5[8], const uint32_t s6[8], const uint32_t s7[8],
    const uint32_t target_w[5]
) {
    const __m256i r0 = _mm256_loadu_si256((const __m256i *)(const void *)s0);
    const __m256i r1 = _mm256_loadu_si256((const __m256i *)(const void *)s1);
    const __m256i r2 = _mm256_loadu_si256((const __m256i *)(const void *)s2);
    const __m256i r3 = _mm256_loadu_si256((const __m256i *)(const void *)s3);
    const __m256i r4 = _mm256_loadu_si256((const __m256i *)(const void *)s4);
    const __m256i r5 = _mm256_loadu_si256((const __m256i *)(const void *)s5);
    const __m256i r6 = _mm256_loadu_si256((const __m256i *)(const void *)s6);
    const __m256i r7 = _mm256_loadu_si256((const __m256i *)(const void *)s7);

    const __m256i t0 = _mm256_unpacklo_epi32(r0, r1), t1 = _mm256_unpackhi_epi32(r0, r1);
    const __m256i t2 = _mm256_unpacklo_epi32(r2, r3), t3 = _mm256_unpackhi_epi32(r2, r3);
    const __m256i t4 = _mm256_unpacklo_epi32(r4, r5), t5 = _mm256_unpackhi_epi32(r4, r5);
    const __m256i t6 = _mm256_unpacklo_epi32(r6, r7), t7 = _mm256_unpackhi_epi32(r6, r7);

    const __m256i u0 = _mm256_unpacklo_epi64(t0, t2), u1 = _mm256_unpackhi_epi64(t0, t2);
    const __m256i u2 = _mm256_unpacklo_epi64(t1, t3), u3 = _mm256_unpackhi_epi64(t1, t3);
    const __m256i u4 = _mm256_unpacklo_epi64(t4, t6), u5 = _mm256_unpackhi_epi64(t4, t6);
    const __m256i u6 = _mm256_unpacklo_epi64(t5, t7), u7 = _mm256_unpackhi_epi64(t5, t7);

    const __m256i x0 = _mm256_permute2x128_si256(u0, u4, 0x20);
    const __m256i x1 = _mm256_permute2x128_si256(u1, u5, 0x20);
    const __m256i x2 = _mm256_permute2x128_si256(u2, u6, 0x20);
    const __m256i x3 = _mm256_permute2x128_si256(u3, u7, 0x20);
    const __m256i x4 = _mm256_permute2x128_si256(u0, u4, 0x31);
    const __m256i x5 = _mm256_permute2x128_si256(u1, u5, 0x31);
    const __m256i x6 = _mm256_permute2x128_si256(u2, u6, 0x31);
    const __m256i x7 = _mm256_permute2x128_si256(u3, u7, 0x31);

    P71_RMD_PREFIX_76(__m256i, P71_AVX2_DUP, P71_AVX2_ADD, P71_AVX2_SUB, P71_AVX2_ROTL32,
                      P71_AVX2_F0, P71_AVX2_F1, P71_AVX2_F3, P71_AVX2_BCAX);
    const __m256i m2 = _mm256_cmpeq_epi32(o2, _mm256_set1_epi32((int)target_w[2]));
    if (__builtin_expect(_mm256_movemask_epi8(m2) == 0, 1)) return 0u;
    P71_RMD_SUFFIX_7(__m256i, P71_AVX2_DUP, P71_AVX2_ADD, P71_AVX2_SUB, P71_AVX2_ROTL32, P71_AVX2_F0, P71_AVX2_BCAX);

    __m256i m = _mm256_and_si256(m2, _mm256_cmpeq_epi32(o0, _mm256_set1_epi32((int)target_w[0])));
    m = _mm256_and_si256(m, _mm256_cmpeq_epi32(o1, _mm256_set1_epi32((int)target_w[1])));
    m = _mm256_and_si256(m, _mm256_cmpeq_epi32(o3, _mm256_set1_epi32((int)target_w[3])));
    m = _mm256_and_si256(m, _mm256_cmpeq_epi32(o4, _mm256_set1_epi32((int)target_w[4])));
    const int bmask = _mm256_movemask_epi8(m);
    uint32_t mask = 0u;
    for (uint32_t i = 0u; i < 8u; ++i) {
        if (((bmask >> (4u * i)) & 0xF) == 0xF) mask |= (1u << i);
    }
    return mask;
}
#undef P71_AVX2_DUP
#undef P71_AVX2_ADD
#undef P71_AVX2_SUB
#undef P71_AVX2_ROTL32
#undef P71_AVX2_F0
#undef P71_AVX2_F1
#undef P71_AVX2_BCAX
#undef P71_AVX2_F3
#endif

#undef P71_RMD_PREFIX_76
#undef P71_RMD_SUFFIX_7
#undef P71_RMD_STEP_NXK
#undef P71_RMD_STEP_NXK_F2
#undef P71_RMD_STEP_NK_F2
#undef P71_RMD_STEP_NXK_F4
#undef P71_RMD_STEP_NK_F4
#undef P71_RMD_STEP_NX
#undef P71_RMD_STEP_NK
#undef P71_RMD_STEP_N0

#if !(P71_HAS_ARM_SHA2 && P71_HAS_NEON)
/* Returns 4-bit lane mask of any full 160-bit match against target_w[0..4]. */
static inline uint32_t p71_ripemd160_x4_match(
    const uint32_t s0[8],
    const uint32_t s1[8],
    const uint32_t s2[8],
    const uint32_t s3[8],
    const uint32_t target_w[5]
) {
    p71_v4u32_t x0, x1, x2, x3, x4, x5, x6, x7;
#if P71_HAS_NEON
    {
        uint32x4_t r0 = vld1q_u32(s0), r1 = vld1q_u32(s1), r2 = vld1q_u32(s2), r3 = vld1q_u32(s3);
        uint32x4_t t0 = vtrn1q_u32(r0, r1), t1 = vtrn2q_u32(r0, r1);
        uint32x4_t t2 = vtrn1q_u32(r2, r3), t3 = vtrn2q_u32(r2, r3);
        x0 = vreinterpretq_u32_u64(vtrn1q_u64(vreinterpretq_u64_u32(t0), vreinterpretq_u64_u32(t2)));
        x1 = vreinterpretq_u32_u64(vtrn1q_u64(vreinterpretq_u64_u32(t1), vreinterpretq_u64_u32(t3)));
        x2 = vreinterpretq_u32_u64(vtrn2q_u64(vreinterpretq_u64_u32(t0), vreinterpretq_u64_u32(t2)));
        x3 = vreinterpretq_u32_u64(vtrn2q_u64(vreinterpretq_u64_u32(t1), vreinterpretq_u64_u32(t3)));
    }
    {
        uint32x4_t r4 = vld1q_u32(s0 + 4), r5 = vld1q_u32(s1 + 4), r6 = vld1q_u32(s2 + 4), r7 = vld1q_u32(s3 + 4);
        uint32x4_t t0 = vtrn1q_u32(r4, r5), t1 = vtrn2q_u32(r4, r5);
        uint32x4_t t2 = vtrn1q_u32(r6, r7), t3 = vtrn2q_u32(r6, r7);
        x4 = vreinterpretq_u32_u64(vtrn1q_u64(vreinterpretq_u64_u32(t0), vreinterpretq_u64_u32(t2)));
        x5 = vreinterpretq_u32_u64(vtrn1q_u64(vreinterpretq_u64_u32(t1), vreinterpretq_u64_u32(t3)));
        x6 = vreinterpretq_u32_u64(vtrn2q_u64(vreinterpretq_u64_u32(t0), vreinterpretq_u64_u32(t2)));
        x7 = vreinterpretq_u32_u64(vtrn2q_u64(vreinterpretq_u64_u32(t1), vreinterpretq_u64_u32(t3)));
    }
#else
    {
        __m128i r0 = _mm_loadu_si128((const __m128i *)(const void *)s0);
        __m128i r1 = _mm_loadu_si128((const __m128i *)(const void *)s1);
        __m128i r2 = _mm_loadu_si128((const __m128i *)(const void *)s2);
        __m128i r3 = _mm_loadu_si128((const __m128i *)(const void *)s3);
        __m128i t0 = _mm_unpacklo_epi32(r0, r1), t1 = _mm_unpackhi_epi32(r0, r1);
        __m128i t2 = _mm_unpacklo_epi32(r2, r3), t3 = _mm_unpackhi_epi32(r2, r3);
        x0 = _mm_unpacklo_epi64(t0, t2);
        x1 = _mm_unpackhi_epi64(t0, t2);
        x2 = _mm_unpacklo_epi64(t1, t3);
        x3 = _mm_unpackhi_epi64(t1, t3);
    }
    {
        __m128i r4 = _mm_loadu_si128((const __m128i *)(const void *)(s0 + 4));
        __m128i r5 = _mm_loadu_si128((const __m128i *)(const void *)(s1 + 4));
        __m128i r6 = _mm_loadu_si128((const __m128i *)(const void *)(s2 + 4));
        __m128i r7 = _mm_loadu_si128((const __m128i *)(const void *)(s3 + 4));
        __m128i t0 = _mm_unpacklo_epi32(r4, r5), t1 = _mm_unpackhi_epi32(r4, r5);
        __m128i t2 = _mm_unpacklo_epi32(r6, r7), t3 = _mm_unpackhi_epi32(r6, r7);
        x4 = _mm_unpacklo_epi64(t0, t2);
        x5 = _mm_unpackhi_epi64(t0, t2);
        x6 = _mm_unpacklo_epi64(t1, t3);
        x7 = _mm_unpackhi_epi64(t1, t3);
    }
#endif
    return p71_ripemd160_x4_vecs_simd4(x0, x1, x2, x3, x4, x5, x6, x7, target_w);
}
#endif

#if P71_HAS_ARM_SHA2 && P71_HAS_NEON
/* 4x interleaved ARMv8.2-A HW SHA-256 + in-register 4x4 transpose -> 4-way NEON RIPEMD-160 */
static inline uint32_t p71_sha256_x4_to_rmd160_neon(
    const p71_fe64_t xs[4],
    const uint32_t y_odds[4],
    const uint32_t target_w[5]
) {
    const uint32x4_t iv0 = { 0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au };
    const uint32x4_t iv1 = { 0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u };
    uint32x4_t s0_0 = iv0, s1_0 = iv1;
    uint32x4_t s0_1 = iv0, s1_1 = iv1;
    uint32x4_t s0_2 = iv0, s1_2 = iv1;
    uint32x4_t s0_3 = iv0, s1_3 = iv1;

    uint32x4_t m0_0, m1_0, m2_0, m3_0;
    uint32x4_t m0_1, m1_1, m2_1, m3_1;
    uint32x4_t m0_2, m1_2, m2_2, m3_2;
    uint32x4_t m0_3, m1_3, m2_3, m3_3;
    p71_load_pub33_msg_neon(xs[0].v, y_odds[0], &m0_0, &m1_0, &m2_0, &m3_0);
    p71_load_pub33_msg_neon(xs[1].v, y_odds[1], &m0_1, &m1_1, &m2_1, &m3_1);
    p71_load_pub33_msg_neon(xs[2].v, y_odds[2], &m0_2, &m1_2, &m2_2, &m3_2);
    p71_load_pub33_msg_neon(xs[3].v, y_odds[3], &m0_3, &m1_3, &m2_3, &m3_3);

#define P71_SHA2_X4_R4(M0, M1, M2, M3, K_OFF) do { \
    const uint32x4_t _kv = vld1q_u32(P71_SHA256_K + (K_OFF)); \
    const uint32x4_t _t0 = vaddq_u32((M0), _kv); \
    const uint32x4_t _t1 = vaddq_u32((M1), _kv); \
    const uint32x4_t _t2 = vaddq_u32((M2), _kv); \
    const uint32x4_t _t3 = vaddq_u32((M3), _kv); \
    uint32x4_t _sp; \
    _sp = s0_0; s0_0 = vsha256hq_u32(s0_0, s1_0, _t0); s1_0 = vsha256h2q_u32(s1_0, _sp, _t0); \
    _sp = s0_1; s0_1 = vsha256hq_u32(s0_1, s1_1, _t1); s1_1 = vsha256h2q_u32(s1_1, _sp, _t1); \
    _sp = s0_2; s0_2 = vsha256hq_u32(s0_2, s1_2, _t2); s1_2 = vsha256h2q_u32(s1_2, _sp, _t2); \
    _sp = s0_3; s0_3 = vsha256hq_u32(s0_3, s1_3, _t3); s1_3 = vsha256h2q_u32(s1_3, _sp, _t3); \
} while (0)
#define P71_SHA2_X4_R4_UPD(MA0, MB0, MC0, MD0, MA1, MB1, MC1, MD1, MA2, MB2, MC2, MD2, MA3, MB3, MC3, MD3, K_OFF) do { \
    P71_SHA2_X4_R4(MA0, MA1, MA2, MA3, K_OFF); \
    const uint32x4_t _su0 = vsha256su0q_u32((MA0), (MB0)); \
    const uint32x4_t _su1 = vsha256su0q_u32((MA1), (MB1)); \
    const uint32x4_t _su2 = vsha256su0q_u32((MA2), (MB2)); \
    const uint32x4_t _su3 = vsha256su0q_u32((MA3), (MB3)); \
    (MA0) = vsha256su1q_u32(_su0, (MC0), (MD0)); \
    (MA1) = vsha256su1q_u32(_su1, (MC1), (MD1)); \
    (MA2) = vsha256su1q_u32(_su2, (MC2), (MD2)); \
    (MA3) = vsha256su1q_u32(_su3, (MC3), (MD3)); \
} while (0)

    P71_SHA2_X4_R4_UPD(m0_0, m1_0, m2_0, m3_0, m0_1, m1_1, m2_1, m3_1, m0_2, m1_2, m2_2, m3_2, m0_3, m1_3, m2_3, m3_3,  0);
    P71_SHA2_X4_R4_UPD(m1_0, m2_0, m3_0, m0_0, m1_1, m2_1, m3_1, m0_1, m1_2, m2_2, m3_2, m0_2, m1_3, m2_3, m3_3, m0_3,  4);
    P71_SHA2_X4_R4_UPD(m2_0, m3_0, m0_0, m1_0, m2_1, m3_1, m0_1, m1_1, m2_2, m3_2, m0_2, m1_2, m2_3, m3_3, m0_3, m1_3,  8);
    P71_SHA2_X4_R4_UPD(m3_0, m0_0, m1_0, m2_0, m3_1, m0_1, m1_1, m2_1, m3_2, m0_2, m1_2, m2_2, m3_3, m0_3, m1_3, m2_3, 12);
    P71_SHA2_X4_R4_UPD(m0_0, m1_0, m2_0, m3_0, m0_1, m1_1, m2_1, m3_1, m0_2, m1_2, m2_2, m3_2, m0_3, m1_3, m2_3, m3_3, 16);
    P71_SHA2_X4_R4_UPD(m1_0, m2_0, m3_0, m0_0, m1_1, m2_1, m3_1, m0_1, m1_2, m2_2, m3_2, m0_2, m1_3, m2_3, m3_3, m0_3, 20);
    P71_SHA2_X4_R4_UPD(m2_0, m3_0, m0_0, m1_0, m2_1, m3_1, m0_1, m1_1, m2_2, m3_2, m0_2, m1_2, m2_3, m3_3, m0_3, m1_3, 24);
    P71_SHA2_X4_R4_UPD(m3_0, m0_0, m1_0, m2_0, m3_1, m0_1, m1_1, m2_1, m3_2, m0_2, m1_2, m2_2, m3_3, m0_3, m1_3, m2_3, 28);
    P71_SHA2_X4_R4_UPD(m0_0, m1_0, m2_0, m3_0, m0_1, m1_1, m2_1, m3_1, m0_2, m1_2, m2_2, m3_2, m0_3, m1_3, m2_3, m3_3, 32);
    P71_SHA2_X4_R4_UPD(m1_0, m2_0, m3_0, m0_0, m1_1, m2_1, m3_1, m0_1, m1_2, m2_2, m3_2, m0_2, m1_3, m2_3, m3_3, m0_3, 36);
    P71_SHA2_X4_R4_UPD(m2_0, m3_0, m0_0, m1_0, m2_1, m3_1, m0_1, m1_1, m2_2, m3_2, m0_2, m1_2, m2_3, m3_3, m0_3, m1_3, 40);
    P71_SHA2_X4_R4_UPD(m3_0, m0_0, m1_0, m2_0, m3_1, m0_1, m1_1, m2_1, m3_2, m0_2, m1_2, m2_2, m3_3, m0_3, m1_3, m2_3, 44);
    P71_SHA2_X4_R4(m0_0, m0_1, m0_2, m0_3, 48);
    P71_SHA2_X4_R4(m1_0, m1_1, m1_2, m1_3, 52);
    P71_SHA2_X4_R4(m2_0, m2_1, m2_2, m2_3, 56);
    P71_SHA2_X4_R4(m3_0, m3_1, m3_2, m3_3, 60);
#undef P71_SHA2_X4_R4
#undef P71_SHA2_X4_R4_UPD

    s0_0 = vreinterpretq_u32_u8(vrev32q_u8(vreinterpretq_u8_u32(vaddq_u32(s0_0, iv0))));
    s0_1 = vreinterpretq_u32_u8(vrev32q_u8(vreinterpretq_u8_u32(vaddq_u32(s0_1, iv0))));
    s0_2 = vreinterpretq_u32_u8(vrev32q_u8(vreinterpretq_u8_u32(vaddq_u32(s0_2, iv0))));
    s0_3 = vreinterpretq_u32_u8(vrev32q_u8(vreinterpretq_u8_u32(vaddq_u32(s0_3, iv0))));
    s1_0 = vreinterpretq_u32_u8(vrev32q_u8(vreinterpretq_u8_u32(vaddq_u32(s1_0, iv1))));
    s1_1 = vreinterpretq_u32_u8(vrev32q_u8(vreinterpretq_u8_u32(vaddq_u32(s1_1, iv1))));
    s1_2 = vreinterpretq_u32_u8(vrev32q_u8(vreinterpretq_u8_u32(vaddq_u32(s1_2, iv1))));
    s1_3 = vreinterpretq_u32_u8(vrev32q_u8(vreinterpretq_u8_u32(vaddq_u32(s1_3, iv1))));

    uint32x4_t x0, x1, x2, x3, x4, x5, x6, x7;
    {
        uint32x4_t a0 = vtrn1q_u32(s0_0, s0_1), a1 = vtrn2q_u32(s0_0, s0_1);
        uint32x4_t a2 = vtrn1q_u32(s0_2, s0_3), a3 = vtrn2q_u32(s0_2, s0_3);
        x0 = vreinterpretq_u32_u64(vtrn1q_u64(vreinterpretq_u64_u32(a0), vreinterpretq_u64_u32(a2)));
        x1 = vreinterpretq_u32_u64(vtrn1q_u64(vreinterpretq_u64_u32(a1), vreinterpretq_u64_u32(a3)));
        x2 = vreinterpretq_u32_u64(vtrn2q_u64(vreinterpretq_u64_u32(a0), vreinterpretq_u64_u32(a2)));
        x3 = vreinterpretq_u32_u64(vtrn2q_u64(vreinterpretq_u64_u32(a1), vreinterpretq_u64_u32(a3)));
    }
    {
        uint32x4_t b0 = vtrn1q_u32(s1_0, s1_1), b1 = vtrn2q_u32(s1_0, s1_1);
        uint32x4_t b2 = vtrn1q_u32(s1_2, s1_3), b3 = vtrn2q_u32(s1_2, s1_3);
        x4 = vreinterpretq_u32_u64(vtrn1q_u64(vreinterpretq_u64_u32(b0), vreinterpretq_u64_u32(b2)));
        x5 = vreinterpretq_u32_u64(vtrn1q_u64(vreinterpretq_u64_u32(b1), vreinterpretq_u64_u32(b3)));
        x6 = vreinterpretq_u32_u64(vtrn2q_u64(vreinterpretq_u64_u32(b0), vreinterpretq_u64_u32(b2)));
        x7 = vreinterpretq_u32_u64(vtrn2q_u64(vreinterpretq_u64_u32(b1), vreinterpretq_u64_u32(b3)));
    }
    return p71_ripemd160_x4_vecs_simd4(x0, x1, x2, x3, x4, x5, x6, x7, target_w);
}
#endif

#undef P71_VDUP
#undef P71_VADD
#undef P71_VROTL32
#undef P71_NEON_F0
#undef P71_NEON_F1
#undef P71_NEON_F2
#undef P71_NEON_F3
#undef P71_NEON_F4
#endif /* P71_HAS_SIMD4 */

/* ============================================================================
 * Autoresearch-Tuned 4x64 secp256k1 Field Arithmetic (ARM64 Asm + SafeGCD62)
 * ============================================================================ */

#define P71_SECP_C64 0x1000003D1ULL

static inline p71_fe64_t fe64_zero(void) { p71_fe64_t r = {{0ULL,0ULL,0ULL,0ULL}}; return r; }
static inline p71_fe64_t fe64_one(void)  { p71_fe64_t r = {{1ULL,0ULL,0ULL,0ULL}}; return r; }
static inline bool fe64_is_zero(p71_fe64_t a) { return (a.v[0]|a.v[1]|a.v[2]|a.v[3]) == 0ULL; }
static inline bool fe64_eq(p71_fe64_t a, p71_fe64_t b) {
    return ((a.v[0]^b.v[0])|(a.v[1]^b.v[1])|(a.v[2]^b.v[2])|(a.v[3]^b.v[3])) == 0ULL;
}

static inline p71_fe64_t fe64_from_fe256(const kng_fe256_t *a) {
    p71_fe64_t r;
    r.v[0] = ((uint64_t)a->d[1] << 32) | (uint64_t)a->d[0];
    r.v[1] = ((uint64_t)a->d[3] << 32) | (uint64_t)a->d[2];
    r.v[2] = ((uint64_t)a->d[5] << 32) | (uint64_t)a->d[4];
    r.v[3] = ((uint64_t)a->d[7] << 32) | (uint64_t)a->d[6];
    return r;
}

#if !defined(__SIZEOF_INT128__)
static inline void fe64_to_fe256(kng_fe256_t *out, p71_fe64_t a) {
    out->d[0] = (uint32_t)a.v[0]; out->d[1] = (uint32_t)(a.v[0] >> 32);
    out->d[2] = (uint32_t)a.v[1]; out->d[3] = (uint32_t)(a.v[1] >> 32);
    out->d[4] = (uint32_t)a.v[2]; out->d[5] = (uint32_t)(a.v[2] >> 32);
    out->d[6] = (uint32_t)a.v[3]; out->d[7] = (uint32_t)(a.v[3] >> 32);
}
#endif

static inline p71_aff64_t aff64_from_kng(const kng_affine_t *p) {
    p71_aff64_t r = { fe64_from_fe256(&p->x), fe64_from_fe256(&p->y), p->inf };
    return r;
}

#if defined(__SIZEOF_INT128__)
__extension__ typedef unsigned __int128 p71_u128_t;
__extension__ typedef __int128          p71_s128_t;

static inline p71_fe64_t fe64_norm(p71_fe64_t r) {
#if !defined(P71_FORCE_PORTABLE_TEST) && defined(__aarch64__) && (defined(__clang__) || defined(__GNUC__))
    p71_fe64_t out;
    uint64_t s0, s1, s2, s3;
    const uint64_t c64 = P71_SECP_C64;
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
          [s0] "=&r" (s0), [s1] "=&r" (s1), [s2] "=&r" (s2), [s3] "=&r" (s3)
        : [r0] "r" (r.v[0]), [r1] "r" (r.v[1]), [r2] "r" (r.v[2]), [r3] "r" (r.v[3]),
          [c64] "r" (c64)
        : "cc"
    );
    return out;
#else
    p71_u128_t t = (p71_u128_t)r.v[0] + P71_SECP_C64; uint64_t s0 = (uint64_t)t;
    t = (p71_u128_t)r.v[1] + (t >> 64); uint64_t s1 = (uint64_t)t;
    t = (p71_u128_t)r.v[2] + (t >> 64); uint64_t s2 = (uint64_t)t;
    t = (p71_u128_t)r.v[3] + (t >> 64); uint64_t s3 = (uint64_t)t;
    uint64_t ge = (uint64_t)(t >> 64);
    p71_fe64_t out = {{ ge ? s0 : r.v[0], ge ? s1 : r.v[1], ge ? s2 : r.v[2], ge ? s3 : r.v[3] }};
    return out;
#endif
}

static inline p71_fe64_t fe64_add(p71_fe64_t a, p71_fe64_t b) {
#if !defined(P71_FORCE_PORTABLE_TEST) && defined(__aarch64__) && (defined(__clang__) || defined(__GNUC__))
    p71_fe64_t out;
    uint64_t t0, t1, t2, t3, c1;
    const uint64_t c64 = P71_SECP_C64;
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
          [t0] "=&r" (t0), [t1] "=&r" (t1), [t2] "=&r" (t2), [t3] "=&r" (t3),
          [c1] "=&r" (c1)
        : [a0] "r" (a.v[0]), [a1] "r" (a.v[1]), [a2] "r" (a.v[2]), [a3] "r" (a.v[3]),
          [b0] "r" (b.v[0]), [b1] "r" (b.v[1]), [b2] "r" (b.v[2]), [b3] "r" (b.v[3]),
          [c64] "r" (c64)
        : "cc"
    );
    return out;
#else
    p71_u128_t t = (p71_u128_t)a.v[0] + b.v[0]; uint64_t s0 = (uint64_t)t; t >>= 64;
    t += (p71_u128_t)a.v[1] + b.v[1]; uint64_t s1 = (uint64_t)t; t >>= 64;
    t += (p71_u128_t)a.v[2] + b.v[2]; uint64_t s2 = (uint64_t)t; t >>= 64;
    t += (p71_u128_t)a.v[3] + b.v[3]; uint64_t s3 = (uint64_t)t;
    uint64_t c1 = (uint64_t)(t >> 64);
    t = (p71_u128_t)s0 + P71_SECP_C64; uint64_t p0 = (uint64_t)t; t >>= 64;
    t += s1; uint64_t p1 = (uint64_t)t; t >>= 64;
    t += s2; uint64_t p2 = (uint64_t)t; t >>= 64;
    t += s3; uint64_t p3 = (uint64_t)t;
    uint64_t ge = c1 | (uint64_t)(t >> 64);
    p71_fe64_t out = {{ ge ? p0 : s0, ge ? p1 : s1, ge ? p2 : s2, ge ? p3 : s3 }};
    return out;
#endif
}

static inline p71_fe64_t fe64_sub(p71_fe64_t a, p71_fe64_t b) {
#if !defined(P71_FORCE_PORTABLE_TEST) && defined(__aarch64__) && (defined(__clang__) || defined(__GNUC__))
    p71_fe64_t out;
    uint64_t t0, t1, t2, t3, adj;
    const uint64_t c64 = P71_SECP_C64;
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
          [t0] "=&r" (t0), [t1] "=&r" (t1), [t2] "=&r" (t2), [t3] "=&r" (t3),
          [adj] "=&r" (adj)
        : [a0] "r" (a.v[0]), [a1] "r" (a.v[1]), [a2] "r" (a.v[2]), [a3] "r" (a.v[3]),
          [b0] "r" (b.v[0]), [b1] "r" (b.v[1]), [b2] "r" (b.v[2]), [b3] "r" (b.v[3]),
          [c64] "r" (c64)
        : "cc"
    );
    return out;
#else
    uint64_t d0 = a.v[0] - b.v[0]; uint64_t br = (a.v[0] < b.v[0]) ? 1ULL : 0ULL;
    uint64_t s1 = b.v[1] + br; uint64_t br1 = (a.v[1] < b.v[1]) || (br && a.v[1] == b.v[1]);
    uint64_t d1 = a.v[1] - s1;
    uint64_t s2 = b.v[2] + br1; uint64_t br2 = (a.v[2] < b.v[2]) || (br1 && a.v[2] == b.v[2]);
    uint64_t d2 = a.v[2] - s2;
    uint64_t s3 = b.v[3] + br2; uint64_t br3 = (a.v[3] < b.v[3]) || (br2 && a.v[3] == b.v[3]);
    uint64_t d3 = a.v[3] - s3;
    uint64_t p0 = d0 - P71_SECP_C64; uint64_t nb = (d0 < P71_SECP_C64) ? 1ULL : 0ULL;
    uint64_t p1 = d1 - nb; nb = (nb && d1 == 0ULL) ? 1ULL : 0ULL;
    uint64_t p2 = d2 - nb; nb = (nb && d2 == 0ULL) ? 1ULL : 0ULL;
    uint64_t p3 = d3 - nb;
    p71_fe64_t out = {{ br3 ? p0 : d0, br3 ? p1 : d1, br3 ? p2 : d2, br3 ? p3 : d3 }};
    return out;
#endif
}

static inline p71_fe64_t fe64_neg(p71_fe64_t a) {
    return fe64_sub(fe64_zero(), a);
}

#if !defined(P71_FORCE_PORTABLE_TEST) && defined(__aarch64__) && (defined(__clang__) || defined(__GNUC__))
#define P71_ARM64_REDUCE512_NR_ASM \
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

#define P71_ARM64_REDUCE512_ASM \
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

#define P71_ARM64_MUL512_BODY \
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

#define P71_ARM64_SQR512_BODY \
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

static inline p71_fe64_t fe64_mul_nr(p71_fe64_t a, p71_fe64_t b) {
    p71_fe64_t out;
    uint64_t t4, t5, t6, t7, lo, hi, r4;
    const uint64_t c64 = P71_SECP_C64;
    __asm__ (
        P71_ARM64_MUL512_BODY
        P71_ARM64_REDUCE512_NR_ASM
        : [t0] "=&r" (out.v[0]), [t1] "=&r" (out.v[1]),
          [t2] "=&r" (out.v[2]), [t3] "=&r" (out.v[3]),
          [t4] "=&r" (t4), [t5] "=&r" (t5), [t6] "=&r" (t6), [t7] "=&r" (t7),
          [lo] "=&r" (lo), [hi] "=&r" (hi), [r4] "=&r" (r4)
        : [a0] "r" (a.v[0]), [a1] "r" (a.v[1]), [a2] "r" (a.v[2]), [a3] "r" (a.v[3]),
          [b0] "r" (b.v[0]), [b1] "r" (b.v[1]), [b2] "r" (b.v[2]), [b3] "r" (b.v[3]),
          [c64] "r" (c64)
        : "cc"
    );
    return out;
}

static inline p71_fe64_t fe64_mul(p71_fe64_t a, p71_fe64_t b) {
    p71_fe64_t out;
    uint64_t t4, t5, t6, t7, lo, hi, r4;
    const uint64_t c64 = P71_SECP_C64;
    __asm__ (
        P71_ARM64_MUL512_BODY
        P71_ARM64_REDUCE512_ASM
        : [t0] "=&r" (out.v[0]), [t1] "=&r" (out.v[1]),
          [t2] "=&r" (out.v[2]), [t3] "=&r" (out.v[3]),
          [t4] "=&r" (t4), [t5] "=&r" (t5), [t6] "=&r" (t6), [t7] "=&r" (t7),
          [lo] "=&r" (lo), [hi] "=&r" (hi), [r4] "=&r" (r4)
        : [a0] "r" (a.v[0]), [a1] "r" (a.v[1]), [a2] "r" (a.v[2]), [a3] "r" (a.v[3]),
          [b0] "r" (b.v[0]), [b1] "r" (b.v[1]), [b2] "r" (b.v[2]), [b3] "r" (b.v[3]),
          [c64] "r" (c64)
        : "cc"
    );
    return out;
}

static inline p71_fe64_t fe64_sqr(p71_fe64_t a) {
    p71_fe64_t out;
    uint64_t t4, t5, t6, t7, lo, hi, r4;
    const uint64_t c64 = P71_SECP_C64;
    __asm__ (
        P71_ARM64_SQR512_BODY
        P71_ARM64_REDUCE512_ASM
        : [t0] "=&r" (out.v[0]), [t1] "=&r" (out.v[1]),
          [t2] "=&r" (out.v[2]), [t3] "=&r" (out.v[3]),
          [t4] "=&r" (t4), [t5] "=&r" (t5), [t6] "=&r" (t6), [t7] "=&r" (t7),
          [lo] "=&r" (lo), [hi] "=&r" (hi), [r4] "=&r" (r4)
        : [a0] "r" (a.v[0]), [a1] "r" (a.v[1]), [a2] "r" (a.v[2]), [a3] "r" (a.v[3]),
          [c64] "r" (c64)
        : "cc"
    );
    return out;
}

static inline p71_fe64_t fe64_sqr_nr(p71_fe64_t a) {
    p71_fe64_t out;
    uint64_t t4, t5, t6, t7, lo, hi, r4;
    const uint64_t c64 = P71_SECP_C64;
    __asm__ (
        P71_ARM64_SQR512_BODY
        P71_ARM64_REDUCE512_NR_ASM
        : [t0] "=&r" (out.v[0]), [t1] "=&r" (out.v[1]),
          [t2] "=&r" (out.v[2]), [t3] "=&r" (out.v[3]),
          [t4] "=&r" (t4), [t5] "=&r" (t5), [t6] "=&r" (t6), [t7] "=&r" (t7),
          [lo] "=&r" (lo), [hi] "=&r" (hi), [r4] "=&r" (r4)
        : [a0] "r" (a.v[0]), [a1] "r" (a.v[1]), [a2] "r" (a.v[2]), [a3] "r" (a.v[3]),
          [c64] "r" (c64)
        : "cc"
    );
    return out;
}

#undef P71_ARM64_REDUCE512_NR_ASM
#undef P71_ARM64_REDUCE512_ASM
#undef P71_ARM64_MUL512_BODY
#undef P71_ARM64_SQR512_BODY
#else
static inline p71_fe64_t fe64_reduce512_nr(const uint64_t t[8]) {
    p71_u128_t acc;
    acc  = (p71_u128_t)t[4] * P71_SECP_C64 + t[0]; uint64_t r0 = (uint64_t)acc; acc >>= 64;
    acc += (p71_u128_t)t[5] * P71_SECP_C64 + t[1]; uint64_t r1 = (uint64_t)acc; acc >>= 64;
    acc += (p71_u128_t)t[6] * P71_SECP_C64 + t[2]; uint64_t r2 = (uint64_t)acc; acc >>= 64;
    acc += (p71_u128_t)t[7] * P71_SECP_C64 + t[3]; uint64_t r3 = (uint64_t)acc;
    uint64_t r4 = (uint64_t)(acc >> 64);

    p71_u128_t fold = (p71_u128_t)r4 * P71_SECP_C64 + r0;
    r0 = (uint64_t)fold; fold = (fold >> 64) + r1;
    r1 = (uint64_t)fold; fold = (fold >> 64) + r2;
    r2 = (uint64_t)fold; fold = (fold >> 64) + r3;
    r3 = (uint64_t)fold;
    uint64_t wrap = (fold >> 64) ? P71_SECP_C64 : 0ULL;
    p71_u128_t w = (p71_u128_t)r0 + wrap;
    p71_fe64_t out;
    out.v[0] = (uint64_t)w; w = (w >> 64) + r1;
    out.v[1] = (uint64_t)w; w = (w >> 64) + r2;
    out.v[2] = (uint64_t)w; w = (w >> 64) + r3;
    out.v[3] = (uint64_t)w;
    return out;
}

static inline p71_fe64_t fe64_mul_nr(p71_fe64_t a, p71_fe64_t b) {
    uint64_t t[8];
    p71_u128_t c;
    c = (p71_u128_t)a.v[0] * b.v[0];          t[0] = (uint64_t)c; c >>= 64;
    c += (p71_u128_t)a.v[0] * b.v[1];         t[1] = (uint64_t)c; c >>= 64;
    c += (p71_u128_t)a.v[0] * b.v[2];         t[2] = (uint64_t)c; c >>= 64;
    c += (p71_u128_t)a.v[0] * b.v[3];         t[3] = (uint64_t)c; t[4] = (uint64_t)(c >> 64);

    c = (p71_u128_t)a.v[1] * b.v[0] + t[1];   t[1] = (uint64_t)c; c >>= 64;
    c += (p71_u128_t)a.v[1] * b.v[1] + t[2];  t[2] = (uint64_t)c; c >>= 64;
    c += (p71_u128_t)a.v[1] * b.v[2] + t[3];  t[3] = (uint64_t)c; c >>= 64;
    c += (p71_u128_t)a.v[1] * b.v[3] + t[4];  t[4] = (uint64_t)c; t[5] = (uint64_t)(c >> 64);

    c = (p71_u128_t)a.v[2] * b.v[0] + t[2];   t[2] = (uint64_t)c; c >>= 64;
    c += (p71_u128_t)a.v[2] * b.v[1] + t[3];  t[3] = (uint64_t)c; c >>= 64;
    c += (p71_u128_t)a.v[2] * b.v[2] + t[4];  t[4] = (uint64_t)c; c >>= 64;
    c += (p71_u128_t)a.v[2] * b.v[3] + t[5];  t[5] = (uint64_t)c; t[6] = (uint64_t)(c >> 64);

    c = (p71_u128_t)a.v[3] * b.v[0] + t[3];   t[3] = (uint64_t)c; c >>= 64;
    c += (p71_u128_t)a.v[3] * b.v[1] + t[4];  t[4] = (uint64_t)c; c >>= 64;
    c += (p71_u128_t)a.v[3] * b.v[2] + t[5];  t[5] = (uint64_t)c; c >>= 64;
    c += (p71_u128_t)a.v[3] * b.v[3] + t[6];  t[6] = (uint64_t)c; t[7] = (uint64_t)(c >> 64);
    return fe64_reduce512_nr(t);
}

static inline p71_fe64_t fe64_mul(p71_fe64_t a, p71_fe64_t b) {
    return fe64_norm(fe64_mul_nr(a, b));
}

static inline p71_fe64_t fe64_sqr_nr(p71_fe64_t a) {
    uint64_t t[8];
    const uint64_t a0 = a.v[0], a1 = a.v[1], a2 = a.v[2], a3 = a.v[3];
    p71_u128_t p, c;
    p = (p71_u128_t)a0 * a1;              t[1] = (uint64_t)p; c = p >> 64;
    p = (p71_u128_t)a0 * a2 + c;          t[2] = (uint64_t)p; c = p >> 64;
    p = (p71_u128_t)a0 * a3 + c;          t[3] = (uint64_t)p; t[4] = (uint64_t)(p >> 64);
    p = (p71_u128_t)a1 * a2 + t[3];       t[3] = (uint64_t)p; c = p >> 64;
    p = (p71_u128_t)a1 * a3 + t[4] + c;   t[4] = (uint64_t)p; t[5] = (uint64_t)(p >> 64);
    p = (p71_u128_t)a2 * a3 + t[5];       t[5] = (uint64_t)p; t[6] = (uint64_t)(p >> 64);
    t[7] = t[6] >> 63;
    t[6] = (t[6] << 1) | (t[5] >> 63);
    t[5] = (t[5] << 1) | (t[4] >> 63);
    t[4] = (t[4] << 1) | (t[3] >> 63);
    t[3] = (t[3] << 1) | (t[2] >> 63);
    t[2] = (t[2] << 1) | (t[1] >> 63);
    t[1] = t[1] << 1;
    p = (p71_u128_t)a0 * a0; t[0] = (uint64_t)p;
    p = (p71_u128_t)t[1] + (p >> 64); t[1] = (uint64_t)p; c = p >> 64;
    p = (p71_u128_t)a1 * a1;
    p71_u128_t s = (p71_u128_t)t[2] + (uint64_t)p + c; t[2] = (uint64_t)s; c = s >> 64;
    s = (p71_u128_t)t[3] + (p >> 64) + c; t[3] = (uint64_t)s; c = s >> 64;
    p = (p71_u128_t)a2 * a2;
    s = (p71_u128_t)t[4] + (uint64_t)p + c; t[4] = (uint64_t)s; c = s >> 64;
    s = (p71_u128_t)t[5] + (p >> 64) + c; t[5] = (uint64_t)s; c = s >> 64;
    p = (p71_u128_t)a3 * a3;
    s = (p71_u128_t)t[6] + (uint64_t)p + c; t[6] = (uint64_t)s; c = s >> 64;
    t[7] = t[7] + (uint64_t)(p >> 64) + (uint64_t)c;
    return fe64_reduce512_nr(t);
}

static inline p71_fe64_t fe64_sqr(p71_fe64_t a) {
    return fe64_norm(fe64_sqr_nr(a));
}
#endif

static inline bool fe64_is_zero_nr(p71_fe64_t a) {
    return ((a.v[0] | a.v[1] | a.v[2] | a.v[3]) == 0ULL) ||
           (a.v[0] == 0xFFFFFFFEFFFFFC2FULL && (a.v[1] & a.v[2] & a.v[3]) == UINT64_MAX);
}

/* Exact certified upper-limb quotient parity oracle for (a * b - py) mod p & 1.
 * Requires canonical b, py in [0, p - 1]; a may be unnormalized in [0, 2^256 - 1]. */
static inline uint32_t fe64_mul_sub_parity(p71_fe64_t a, p71_fe64_t b, p71_fe64_t py) {
#if !defined(P71_FORCE_PORTABLE_TEST) && defined(__aarch64__) && (defined(__clang__) || defined(__GNUC__))
    uint64_t t3_hat, t4, w3_lo, q1, t5, t6, t7, lo, hi;
    const uint64_t c64 = P71_SECP_C64;
    __asm__ (
        "umulh %[t3], %[a0], %[b2]\n\t"
        "mul   %[lo], %[a0], %[b3]\n\t"
        "umulh %[t4], %[a0], %[b3]\n\t"
        "adds  %[t3], %[t3], %[lo]\n\t"
        "adc   %[t4], %[t4], xzr\n\t"

        "umulh %[lo], %[a1], %[b1]\n\t"
        "mul   %[hi], %[a1], %[b3]\n\t"
        "adds  %[t3], %[t3], %[lo]\n\t"
        "adcs  %[t4], %[t4], %[hi]\n\t"
        "umulh %[lo], %[a1], %[b3]\n\t"
        "adc   %[t5], %[lo], xzr\n\t"
        "mul   %[lo], %[a1], %[b2]\n\t"
        "umulh %[hi], %[a1], %[b2]\n\t"
        "adds  %[t3], %[t3], %[lo]\n\t"
        "adcs  %[t4], %[t4], %[hi]\n\t"
        "adc   %[t5], %[t5], xzr\n\t"

        "umulh %[lo], %[a2], %[b0]\n\t"
        "mul   %[hi], %[a2], %[b2]\n\t"
        "adds  %[t3], %[t3], %[lo]\n\t"
        "adcs  %[t4], %[t4], %[hi]\n\t"
        "mul   %[lo], %[a2], %[b3]\n\t"
        "umulh %[hi], %[a2], %[b3]\n\t"
        "adcs  %[t5], %[t5], %[lo]\n\t"
        "adc   %[t6], %[hi], xzr\n\t"
        "mul   %[lo], %[a2], %[b1]\n\t"
        "umulh %[hi], %[a2], %[b1]\n\t"
        "adds  %[t3], %[t3], %[lo]\n\t"
        "adcs  %[t4], %[t4], %[hi]\n\t"
        "umulh %[lo], %[a2], %[b2]\n\t"
        "adcs  %[t5], %[t5], %[lo]\n\t"
        "adc   %[t6], %[t6], xzr\n\t"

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

        "umulh %[lo], %[t6], %[c64]\n\t"
        "mul   %[hi], %[t7], %[c64]\n\t"
        "umulh %[q1], %[t7], %[c64]\n\t"
        "adds  %[w3], %[t3], %[lo]\n\t"
        "adc   %[q1], %[q1], xzr\n\t"
        "adds  %[w3], %[w3], %[hi]\n\t"
        "adc   %[q1], %[q1], xzr\n\t"
        : [t3] "=&r" (t3_hat), [t4] "=&r" (t4), [w3] "=&r" (w3_lo), [q1] "=&r" (q1),
          [t5] "=&r" (t5), [t6] "=&r" (t6), [t7] "=&r" (t7), [lo] "=&r" (lo), [hi] "=&r" (hi)
        : [a0] "r" (a.v[0]), [a1] "r" (a.v[1]), [a2] "r" (a.v[2]), [a3] "r" (a.v[3]),
          [b0] "r" (b.v[0]), [b1] "r" (b.v[1]), [b2] "r" (b.v[2]), [b3] "r" (b.v[3]),
          [c64] "r" (c64)
        : "cc"
    );
    if (__builtin_expect(t3_hat <= UINT64_MAX - 8ULL &&
                         w3_lo  <= UINT64_MAX - 16ULL &&
                         (w3_lo + 12ULL < py.v[3] || w3_lo > py.v[3]), 1)) {
        uint64_t r_odd = (a.v[0] & b.v[0]) ^ t4 ^ q1;
        uint64_t lt_py = (w3_lo < py.v[3]) ? 1ULL : 0ULL;
        return (uint32_t)((r_odd ^ py.v[0] ^ lt_py) & 1ULL);
    }
    p71_fe64_t full = fe64_sub(fe64_mul(a, b), py);
    return (uint32_t)(full.v[0] & 1ULL);
#else
    const uint64_t a0 = a.v[0], a1 = a.v[1], a2 = a.v[2], a3 = a.v[3];
    const uint64_t b0 = b.v[0], b1 = b.v[1], b2 = b.v[2], b3 = b.v[3];

    p71_u128_t c2 = ((p71_u128_t)a0 * b2 >> 64)
                  + ((p71_u128_t)a1 * b1 >> 64)
                  + ((p71_u128_t)a2 * b0 >> 64);

    p71_u128_t p30 = (p71_u128_t)a0 * b3;
    p71_u128_t p31 = (p71_u128_t)a1 * b2;
    p71_u128_t p32 = (p71_u128_t)a2 * b1;
    p71_u128_t p33 = (p71_u128_t)a3 * b0;
    p71_u128_t c3_lo = c2 + (uint64_t)p30 + (uint64_t)p31 + (uint64_t)p32 + (uint64_t)p33;
    uint64_t t3_hat = (uint64_t)c3_lo;
    p71_u128_t c4 = (c3_lo >> 64) + (p30 >> 64) + (p31 >> 64) + (p32 >> 64) + (p33 >> 64);

    p71_u128_t p40 = (p71_u128_t)a1 * b3;
    p71_u128_t p41 = (p71_u128_t)a2 * b2;
    p71_u128_t p42 = (p71_u128_t)a3 * b1;
    p71_u128_t c4_lo = c4 + (uint64_t)p40 + (uint64_t)p41 + (uint64_t)p42;
    uint64_t t4 = (uint64_t)c4_lo;
    p71_u128_t c5 = (c4_lo >> 64) + (p40 >> 64) + (p41 >> 64) + (p42 >> 64);

    p71_u128_t p50 = (p71_u128_t)a2 * b3;
    p71_u128_t p51 = (p71_u128_t)a3 * b2;
    p71_u128_t c5_lo = c5 + (uint64_t)p50 + (uint64_t)p51;
    p71_u128_t c6 = (c5_lo >> 64) + (p50 >> 64) + (p51 >> 64);

    p71_u128_t p60 = (p71_u128_t)a3 * b3;
    p71_u128_t c6_lo = c6 + (uint64_t)p60;
    uint64_t t6 = (uint64_t)c6_lo;
    uint64_t t7 = (uint64_t)((c6_lo >> 64) + (p60 >> 64));

    p71_u128_t w3_full = (p71_u128_t)t3_hat
                       + (p71_u128_t)P71_SECP_C64 * t7
                       + (uint64_t)(((p71_u128_t)P71_SECP_C64 * t6) >> 64);
    uint64_t w3_lo = (uint64_t)w3_full;
    uint64_t q1    = (uint64_t)(w3_full >> 64);

    if (__builtin_expect(t3_hat <= UINT64_MAX - 8ULL &&
                         w3_lo  <= UINT64_MAX - 16ULL &&
                         (w3_lo + 12ULL < py.v[3] || w3_lo > py.v[3]), 1)) {
        uint64_t r_odd = (a0 & b0) ^ t4 ^ q1;
        uint64_t lt_py = (w3_lo < py.v[3]) ? 1ULL : 0ULL;
        return (uint32_t)((r_odd ^ py.v[0] ^ lt_py) & 1ULL);
    }
    p71_fe64_t full = fe64_sub(fe64_mul(a, b), py);
    return (uint32_t)(full.v[0] & 1ULL);
#endif
}

/* SafeGCD62 modular inverse mod secp256k1 p */
#define P71_M62_MASK 0x3FFFFFFFFFFFFFFFULL
#define P71_P_INV62  0x1838091DD2253531ULL

typedef struct { int64_t v[5]; } p71_fe62_t;
typedef struct { int64_t u, v, q, r; } p71_trans2x2_t;

static const int64_t P71_SECP_P62[5] = {
    0x3FFFFFFEFFFFFC2FLL, 0x3FFFFFFFFFFFFFFFLL, 0x3FFFFFFFFFFFFFFFLL, 0x3FFFFFFFFFFFFFFFLL, 0xFFLL
};

static inline p71_fe62_t fe64_to_fe62(p71_fe64_t a) {
    p71_fe62_t r;
    r.v[0] = (int64_t)(a.v[0] & P71_M62_MASK);
    r.v[1] = (int64_t)(((a.v[0] >> 62) | (a.v[1] << 2)) & P71_M62_MASK);
    r.v[2] = (int64_t)(((a.v[1] >> 60) | (a.v[2] << 4)) & P71_M62_MASK);
    r.v[3] = (int64_t)(((a.v[2] >> 58) | (a.v[3] << 6)) & P71_M62_MASK);
    r.v[4] = (int64_t)(a.v[3] >> 56);
    return r;
}

static inline p71_fe64_t fe62_to_fe64(p71_fe62_t a) {
    uint64_t a0 = (uint64_t)a.v[0], a1 = (uint64_t)a.v[1], a2 = (uint64_t)a.v[2];
    uint64_t a3 = (uint64_t)a.v[3], a4 = (uint64_t)a.v[4];
    p71_fe64_t r = {{ a0 | (a1 << 62), (a1 >> 2) | (a2 << 60),
                      (a2 >> 4) | (a3 << 58), (a3 >> 6) | (a4 << 56) }};
    return fe64_norm(r);
}

static inline int64_t p71_divsteps_62_var(int64_t eta, uint64_t f0, uint64_t g0, p71_trans2x2_t *t) {
    int64_t u = 1, v = 0, q = 0, r = 1;
    int i = 62;
    f0 &= P71_M62_MASK; g0 &= P71_M62_MASK;
    for (;;) {
        if (g0 == 0ULL) {
            u = (int64_t)((uint64_t)u << i); v = (int64_t)((uint64_t)v << i);
            eta -= i; break;
        }
        int z = __builtin_ctzll(g0);
        if (z > 0) {
            if (z > i) z = i;
            g0 >>= z;
            u = (int64_t)((uint64_t)u << z); v = (int64_t)((uint64_t)v << z);
            eta -= z; i -= z;
            if (i == 0) break;
        }
        if (eta < 0) {
            eta = -eta;
            uint64_t tf = f0; f0 = g0; g0 = tf;
            int64_t tu = u; u = q; q = tu;
            int64_t tv = v; v = r; r = tv;
        }
        if (((f0 ^ g0) & 2ULL) == 0ULL) {
            g0 = (g0 - f0) & P71_M62_MASK;
            q -= u;
            r -= v;
        } else {
            g0 = (g0 + f0) & P71_M62_MASK;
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
    t->u = u; t->v = v; t->q = q; t->r = r;
    return eta;
}

static inline void p71_update_fg_62(p71_fe62_t *f, p71_fe62_t *g, const p71_trans2x2_t *t) {
    const int64_t u = t->u, v = t->v, q = t->q, r = t->r;
    p71_fe62_t nf, ng;
    p71_s128_t cf = (p71_s128_t)u * f->v[0] + (p71_s128_t)v * g->v[0];
    p71_s128_t cg = (p71_s128_t)q * f->v[0] + (p71_s128_t)r * g->v[0];
    cf >>= 62; cg >>= 62;
    for (int i = 1; i < 5; ++i) {
        cf += (p71_s128_t)u * f->v[i] + (p71_s128_t)v * g->v[i];
        cg += (p71_s128_t)q * f->v[i] + (p71_s128_t)r * g->v[i];
        uint64_t lf = (uint64_t)cf & P71_M62_MASK;
        uint64_t lg = (uint64_t)cg & P71_M62_MASK;
        nf.v[i - 1] = (int64_t)lf;
        ng.v[i - 1] = (int64_t)lg;
        cf = (cf - (p71_s128_t)lf) >> 62;
        cg = (cg - (p71_s128_t)lg) >> 62;
    }
    nf.v[4] = (int64_t)cf;
    ng.v[4] = (int64_t)cg;
    *f = nf;
    *g = ng;
}

static inline p71_fe62_t p71_step_de_62(int64_t u, int64_t v, const p71_fe62_t *d, const p71_fe62_t *e) {
    p71_s128_t c = (p71_s128_t)u * d->v[0] + (p71_s128_t)v * e->v[0];
    int64_t sd = (d->v[4] < 0) ? 1 : 0;
    int64_t se = (e->v[4] < 0) ? 1 : 0;
    int64_t S  = (sd ? u : 0) + (se ? v : 0);
    int64_t U  = ((u > 0) ? u : 0) + ((v > 0) ? v : 0);
    uint64_t cd0 = (uint64_t)c & P71_M62_MASK;
    uint64_t m0  = (cd0 * P71_P_INV62) & P71_M62_MASK;
    uint64_t m2u = (m0 - (uint64_t)S) & P71_M62_MASK;
    int64_t m2   = (m2u >= (uint64_t)((1LL << 62) - U))
                 ? ((int64_t)m2u - (1LL << 62))
                 : (int64_t)m2u;
    int64_t md   = m2 + S;

    c += (p71_s128_t)md * P71_SECP_P62[0];
    c >>= 62;
    p71_fe62_t out;
    for (int i = 1; i < 5; ++i) {
        c += (p71_s128_t)u * d->v[i] + (p71_s128_t)v * e->v[i]
           + (p71_s128_t)md * P71_SECP_P62[i];
        uint64_t l = (uint64_t)c & P71_M62_MASK;
        out.v[i - 1] = (int64_t)l;
        c = (c - (p71_s128_t)l) >> 62;
    }
    out.v[4] = (int64_t)c;
    return out;
}

static inline p71_fe64_t fe64_inv_inline(p71_fe64_t a) {
    a = fe64_norm(a);
    if (fe64_is_zero(a)) return fe64_zero();
    p71_fe62_t f = {{ P71_SECP_P62[0], P71_SECP_P62[1], P71_SECP_P62[2], P71_SECP_P62[3], P71_SECP_P62[4] }};
    p71_fe62_t g = fe64_to_fe62(a);
    p71_fe62_t d = {{ 0, 0, 0, 0, 0 }};
    p71_fe62_t e = {{ 1, 0, 0, 0, 0 }};
    int64_t eta = -1;
    p71_trans2x2_t t;
    while ((g.v[0] | g.v[1] | g.v[2] | g.v[3] | g.v[4]) != 0) {
        eta = p71_divsteps_62_var(eta, (uint64_t)f.v[0], (uint64_t)g.v[0], &t);
        p71_update_fg_62(&f, &g, &t);
        p71_fe62_t nd = p71_step_de_62(t.u, t.v, &d, &e);
        p71_fe62_t ne = p71_step_de_62(t.q, t.r, &d, &e);
        d = nd; e = ne;
    }
    if (f.v[4] < 0) {
        int64_t borrow = 0;
        for (int i = 0; i < 4; ++i) {
            int64_t v = -d.v[i] - borrow;
            if (v < 0) { v += (1LL << 62); borrow = 1; } else { borrow = 0; }
            d.v[i] = v;
        }
        d.v[4] = -d.v[4] - borrow;
    }
    if (d.v[4] < 0) {
        int64_t carry = 0;
        for (int i = 0; i < 4; ++i) {
            int64_t v = d.v[i] + P71_SECP_P62[i] + carry;
            d.v[i] = (int64_t)((uint64_t)v & P71_M62_MASK);
            carry = v >> 62;
        }
        d.v[4] += P71_SECP_P62[4] + carry;
    }
    return fe62_to_fe64(d);
}

static p71_fe64_t fe64_inv(p71_fe64_t a) {
    return fe64_inv_inline(a);
}

#if P71_HAS_X86_RUNTIME_SIMD && defined(__SIZEOF_INT128__)
static inline __attribute__((target("avx2,bmi,bmi2,adx"))) p71_fe64_t fe64_norm_bmi2(p71_fe64_t r) {
    if (__builtin_expect((r.v[3] & r.v[2] & r.v[1]) != ~0ULL || r.v[0] < 0xFFFFFFFEFFFFFC2FULL, 1)) {
        return r;
    }
    p71_fe64_t out = {{ r.v[0] - 0xFFFFFFFEFFFFFC2FULL, 0ULL, 0ULL, 0ULL }};
    return out;
}

static inline __attribute__((target("avx2,bmi,bmi2,adx"))) p71_fe64_t fe64_add_bmi2(p71_fe64_t a, p71_fe64_t b) {
    uint64_t r0 = a.v[0], r1 = a.v[1], r2 = a.v[2], r3 = a.v[3];
    uint64_t c64 = P71_SECP_C64;
    uint64_t k = 0ULL;
    __asm__ (
        "addq %[b0], %[r0]\n\t"
        "adcq %[b1], %[r1]\n\t"
        "adcq %[b2], %[r2]\n\t"
        "adcq %[b3], %[r3]\n\t"
        "cmovcq %[c64], %[k]\n\t"
        "addq %[k], %[r0]\n\t"
        "adcq $0, %[r1]\n\t"
        "adcq $0, %[r2]\n\t"
        "adcq $0, %[r3]\n\t"
        "jnc 1f\n\t"
        "addq %[c64], %[r0]\n\t"
        "adcq $0, %[r1]\n\t"
        "adcq $0, %[r2]\n\t"
        "adcq $0, %[r3]\n\t"
        "1:\n\t"
        : [r0]"+&r"(r0), [r1]"+&r"(r1), [r2]"+&r"(r2), [r3]"+&r"(r3), [k]"+&r"(k)
        : [b0]"rm"(b.v[0]), [b1]"rm"(b.v[1]), [b2]"rm"(b.v[2]), [b3]"rm"(b.v[3]), [c64]"r"(c64)
        : "cc"
    );
    p71_fe64_t out = {{ r0, r1, r2, r3 }};
    return fe64_norm_bmi2(out);
}

static inline __attribute__((target("avx2,bmi,bmi2,adx"))) p71_fe64_t fe64_sub_bmi2(p71_fe64_t a, p71_fe64_t b) {
    uint64_t r0 = a.v[0], r1 = a.v[1], r2 = a.v[2], r3 = a.v[3];
    uint64_t c64 = P71_SECP_C64;
    uint64_t k = 0ULL;
    __asm__ (
        "subq %[b0], %[r0]\n\t"
        "sbbq %[b1], %[r1]\n\t"
        "sbbq %[b2], %[r2]\n\t"
        "sbbq %[b3], %[r3]\n\t"
        "cmovcq %[c64], %[k]\n\t"
        "subq %[k], %[r0]\n\t"
        "sbbq $0, %[r1]\n\t"
        "sbbq $0, %[r2]\n\t"
        "sbbq $0, %[r3]\n\t"
        "jnc 1f\n\t"
        "subq %[c64], %[r0]\n\t"
        "sbbq $0, %[r1]\n\t"
        "sbbq $0, %[r2]\n\t"
        "sbbq $0, %[r3]\n\t"
        "1:\n\t"
        : [r0]"+&r"(r0), [r1]"+&r"(r1), [r2]"+&r"(r2), [r3]"+&r"(r3), [k]"+&r"(k)
        : [b0]"rm"(b.v[0]), [b1]"rm"(b.v[1]), [b2]"rm"(b.v[2]), [b3]"rm"(b.v[3]), [c64]"r"(c64)
        : "cc"
    );
    p71_fe64_t out = {{ r0, r1, r2, r3 }};
    return fe64_norm_bmi2(out);
}

static inline __attribute__((target("avx2,bmi,bmi2,adx"))) p71_fe64_t fe64_mul_core_bmi2(p71_fe64_t a, p71_fe64_t b, bool do_norm) {
    uint64_t t0, t1, t2, t3, t4, t5, t6, t7, lo, hi;
    uint64_t rdx = a.v[0];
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
    p71_fe64_t out = {{ t0, t1, t2, t3 }};
    return do_norm ? fe64_norm_bmi2(out) : out;
}

static inline __attribute__((target("avx2,bmi,bmi2,adx"))) p71_fe64_t fe64_mul_bmi2(p71_fe64_t a, p71_fe64_t b) {
    return fe64_mul_core_bmi2(a, b, true);
}

static inline __attribute__((target("avx2,bmi,bmi2,adx"))) p71_fe64_t fe64_mul_nr_bmi2(p71_fe64_t a, p71_fe64_t b) {
    return fe64_mul_core_bmi2(a, b, false);
}

static inline __attribute__((target("avx2,bmi,bmi2,adx"))) p71_fe64_t fe64_mul_nr_mem_bmi2(p71_fe64_t a, const p71_fe64_t *pb) {
    uint64_t t0, t1, t2, t3, t4, t5, t6, t7, lo, hi;
    uint64_t rdx = a.v[0];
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
    p71_fe64_t out = {{ t0, t1, t2, t3 }};
    return out;
}

static inline __attribute__((target("avx2,bmi,bmi2,adx"))) p71_fe64_t fe64_sqr_core_bmi2(p71_fe64_t a, bool do_norm) {
    uint64_t t0, t1, t2, t3, t4, t5, t6, t7, lo, hi;
    uint64_t rdx = a.v[0];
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
    p71_fe64_t out = {{ t0, t1, t2, t3 }};
    return do_norm ? fe64_norm_bmi2(out) : out;
}

static inline __attribute__((target("avx2,bmi,bmi2,adx"))) p71_fe64_t fe64_sqr_bmi2(p71_fe64_t a) {
    return fe64_sqr_core_bmi2(a, true);
}

static inline __attribute__((target("avx2,bmi,bmi2,adx"))) p71_fe64_t fe64_sqr_nr_bmi2(p71_fe64_t a) {
    return fe64_sqr_core_bmi2(a, false);
}

static inline __attribute__((target("avx2,bmi,bmi2,adx"))) uint32_t fe64_mul_sub_parity_bmi2(
    p71_fe64_t a, p71_fe64_t b, p71_fe64_t py
) {
    uint64_t t3_hat, t4, w3_lo, q1, t7, lo, hi;
    uint64_t rdx = a.v[0];
    __asm__ (
        "mulx %[b2], %[lo], %[t3]\n\t"
        "mulx %[b3], %[lo], %[t4]\n\t"
        "addq %[lo], %[t3]\n\t"
        "adcq $0, %[t4]\n\t"

        "movq %[a1], %[rdx]\n\t"
        "xorl %k[t5], %k[t5]\n\t"
        "mulx %[b1], %[lo], %[hi]\n\t"
        "adcxq %[hi], %[t3]\n\t"
        "mulx %[b2], %[lo], %[hi]\n\t"
        "adoxq %[lo], %[t3]\n\t"
        "adcxq %[hi], %[t4]\n\t"
        "mulx %[b3], %[lo], %[hi]\n\t"
        "adoxq %[lo], %[t4]\n\t"
        "adcxq %[hi], %[t5]\n\t"
        "movl $0, %k[lo]\n\t"
        "adoxq %[lo], %[t5]\n\t"

        "movq %[a2], %[rdx]\n\t"
        "xorl %k[t6], %k[t6]\n\t"
        "mulx %[b0], %[lo], %[hi]\n\t"
        "adcxq %[hi], %[t3]\n\t"
        "mulx %[b1], %[lo], %[hi]\n\t"
        "adoxq %[lo], %[t3]\n\t"
        "adcxq %[hi], %[t4]\n\t"
        "mulx %[b2], %[lo], %[hi]\n\t"
        "adoxq %[lo], %[t4]\n\t"
        "adcxq %[hi], %[t5]\n\t"
        "mulx %[b3], %[lo], %[hi]\n\t"
        "adoxq %[lo], %[t5]\n\t"
        "adcxq %[hi], %[t6]\n\t"
        "movl $0, %k[lo]\n\t"
        "adoxq %[lo], %[t6]\n\t"

        "movq %[a3], %[rdx]\n\t"
        "xorl %k[lo], %k[lo]\n\t"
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
        "mulx %[t6], %[lo], %[t5]\n\t"
        "mulx %[t7], %[lo], %[t6]\n\t"
        "addq %[t3], %[t5]\n\t"
        "adcq $0, %[t6]\n\t"
        "addq %[lo], %[t5]\n\t"
        "adcq $0, %[t6]\n\t"
        : [t3]"=&r"(t3_hat), [t4]"=&r"(t4), [t5]"=&r"(w3_lo), [t6]"=&r"(q1),
          [t7]"=&r"(t7), [lo]"=&r"(lo), [hi]"=&r"(hi), [rdx]"+&d"(rdx)
        : [a1]"rm"(a.v[1]), [a2]"rm"(a.v[2]), [a3]"rm"(a.v[3]),
          [b0]"rm"(b.v[0]), [b1]"rm"(b.v[1]), [b2]"rm"(b.v[2]), [b3]"rm"(b.v[3])
        : "cc"
    );
    if (__builtin_expect(t3_hat <= UINT64_MAX - 8ULL &&
                         w3_lo  <= UINT64_MAX - 16ULL &&
                         (w3_lo + 12ULL < py.v[3] || w3_lo > py.v[3]), 1)) {
        uint64_t r_odd = (a.v[0] & b.v[0]) ^ t4 ^ q1;
        uint64_t lt_py = (w3_lo < py.v[3]) ? 1ULL : 0ULL;
        return (uint32_t)((r_odd ^ py.v[0] ^ lt_py) & 1ULL);
    }
    p71_fe64_t full = fe64_sub_bmi2(fe64_mul_bmi2(a, b), py);
    return (uint32_t)(full.v[0] & 1ULL);
}
#endif

#if P71_HAS_X86_RUNTIME_SIMD
static __attribute__((target("avx2,bmi,bmi2,adx"))) p71_fe64_t fe64_inv_bmi2(p71_fe64_t a) {
    return fe64_inv_inline(a);
}
#endif
#else
static inline p71_fe64_t fe64_norm(p71_fe64_t r) { return r; }
static inline p71_fe64_t fe64_add(p71_fe64_t a, p71_fe64_t b) {
    kng_fe256_t ka, kb, kr; fe64_to_fe256(&ka, a); fe64_to_fe256(&kb, b);
    kng_fe_add(&kr, &ka, &kb); return fe64_from_fe256(&kr);
}
static inline p71_fe64_t fe64_sub(p71_fe64_t a, p71_fe64_t b) {
    kng_fe256_t ka, kb, kr; fe64_to_fe256(&ka, a); fe64_to_fe256(&kb, b);
    kng_fe_sub(&kr, &ka, &kb); return fe64_from_fe256(&kr);
}
static inline p71_fe64_t fe64_neg(p71_fe64_t a) { return fe64_sub(fe64_zero(), a); }
static inline p71_fe64_t fe64_mul(p71_fe64_t a, p71_fe64_t b) {
    kng_fe256_t ka, kb, kr; fe64_to_fe256(&ka, a); fe64_to_fe256(&kb, b);
    kng_fe_mul(&kr, &ka, &kb); return fe64_from_fe256(&kr);
}
static inline p71_fe64_t fe64_mul_nr(p71_fe64_t a, p71_fe64_t b) { return fe64_mul(a, b); }
static inline p71_fe64_t fe64_sqr(p71_fe64_t a) { return fe64_mul(a, a); }
static inline p71_fe64_t fe64_sqr_nr(p71_fe64_t a) { return fe64_sqr(a); }
static inline bool fe64_is_zero_nr(p71_fe64_t a) { return fe64_is_zero(a); }
static inline uint32_t fe64_mul_sub_parity(p71_fe64_t a, p71_fe64_t b, p71_fe64_t py) {
    return (uint32_t)(fe64_sub(fe64_mul(a, b), py).v[0] & 1ULL);
}
static p71_fe64_t fe64_inv(p71_fe64_t a) {
    kng_fe256_t ka, kr; fe64_to_fe256(&ka, a); kng_fe_inv(&kr, &ka); return fe64_from_fe256(&kr);
}
#endif

#define fe64_mul_nr_mem(a, pb) fe64_mul_nr((a), *(pb))

/* 4-way ILP Montgomery batch inversion (supports out == pref aliasing) */
#define P71_DEFINE_BATCH_INV(FN_NAME, ATTRS, INV_FN, MUL_NR_FN, MUL_NR_MEM_FN) \
ATTRS void FN_NAME(p71_fe64_t *out, const p71_fe64_t *in, size_t n, bool has_zeros) { \
    if (n == 0u) return; \
    if (!has_zeros) { \
        if (n < 8u) { \
            p71_fe64_t acc = in[0]; \
            out[0] = fe64_one(); \
            for (size_t i = 1u; i < n; ++i) { \
                out[i] = acc; \
                acc = MUL_NR_MEM_FN(acc, &in[i]); \
            } \
            p71_fe64_t inv_acc = INV_FN(acc); \
            for (size_t i = n - 1u; i > 0u; --i) { \
                out[i] = MUL_NR_MEM_FN(inv_acc, &out[i]); \
                inv_acc = MUL_NR_MEM_FN(inv_acc, &in[i]); \
            } \
            out[0] = inv_acc; \
            return; \
        } \
        const size_t m = n & ~(size_t)3u; \
        p71_fe64_t acc0 = in[0], acc1 = in[1], acc2 = in[2], acc3 = in[3]; \
        out[0] = fe64_one(); out[1] = fe64_one(); out[2] = fe64_one(); out[3] = fe64_one(); \
        for (size_t i = 4u; i < m; i += 4u) { \
            out[i]      = acc0; acc0 = MUL_NR_MEM_FN(acc0, &in[i]); \
            out[i + 1u] = acc1; acc1 = MUL_NR_MEM_FN(acc1, &in[i + 1u]); \
            out[i + 2u] = acc2; acc2 = MUL_NR_MEM_FN(acc2, &in[i + 2u]); \
            out[i + 3u] = acc3; acc3 = MUL_NR_MEM_FN(acc3, &in[i + 3u]); \
        } \
        for (size_t i = m; i < n; ++i) { \
            out[i] = acc0; \
            acc0 = MUL_NR_MEM_FN(acc0, &in[i]); \
        } \
        p71_fe64_t p01 = MUL_NR_FN(acc0, acc1); \
        p71_fe64_t p23 = MUL_NR_FN(acc2, acc3); \
        p71_fe64_t tot = MUL_NR_FN(p01, p23); \
        p71_fe64_t inv_tot = INV_FN(tot); \
        p71_fe64_t inv_01 = MUL_NR_FN(inv_tot, p23); \
        p71_fe64_t inv_23 = MUL_NR_FN(inv_tot, p01); \
        p71_fe64_t inv0 = MUL_NR_FN(inv_01, acc1); \
        p71_fe64_t inv1 = MUL_NR_FN(inv_01, acc0); \
        p71_fe64_t inv2 = MUL_NR_FN(inv_23, acc3); \
        p71_fe64_t inv3 = MUL_NR_FN(inv_23, acc2); \
        for (size_t i = n; i > m; --i) { \
            size_t idx = i - 1u; \
            out[idx] = MUL_NR_MEM_FN(inv0, &out[idx]); \
            inv0 = MUL_NR_MEM_FN(inv0, &in[idx]); \
        } \
        for (size_t i = m; i > 4u; i -= 4u) { \
            size_t k = i - 4u; \
            out[k]      = MUL_NR_MEM_FN(inv0, &out[k]);      inv0 = MUL_NR_MEM_FN(inv0, &in[k]); \
            out[k + 1u] = MUL_NR_MEM_FN(inv1, &out[k + 1u]); inv1 = MUL_NR_MEM_FN(inv1, &in[k + 1u]); \
            out[k + 2u] = MUL_NR_MEM_FN(inv2, &out[k + 2u]); inv2 = MUL_NR_MEM_FN(inv2, &in[k + 2u]); \
            out[k + 3u] = MUL_NR_MEM_FN(inv3, &out[k + 3u]); inv3 = MUL_NR_MEM_FN(inv3, &in[k + 3u]); \
        } \
        out[0] = inv0; out[1] = inv1; out[2] = inv2; out[3] = inv3; \
        return; \
    } \
    p71_fe64_t acc = fe64_one(); \
    size_t first_nz = (size_t)-1; \
    for (size_t i = 0u; i < n; ++i) { \
        out[i] = acc; \
        if (!fe64_is_zero_nr(in[i])) { \
            if (first_nz == (size_t)-1) { acc = in[i]; first_nz = i; } \
            else { acc = MUL_NR_MEM_FN(acc, &in[i]); } \
        } \
    } \
    if (first_nz == (size_t)-1) { \
        for (size_t i = 0u; i < n; ++i) out[i] = fe64_zero(); \
        return; \
    } \
    p71_fe64_t inv_acc = INV_FN(acc); \
    for (size_t k = n; k > 0u; --k) { \
        size_t i = k - 1u; \
        if (fe64_is_zero_nr(in[i])) { \
            out[i] = fe64_zero(); \
        } else if (i == first_nz) { \
            out[i] = inv_acc; \
        } else { \
            out[i] = MUL_NR_MEM_FN(inv_acc, &out[i]); \
            inv_acc = MUL_NR_MEM_FN(inv_acc, &in[i]); \
        } \
    } \
}

P71_DEFINE_BATCH_INV(fe64_batch_inv_inplace, static inline, fe64_inv, fe64_mul_nr, fe64_mul_nr_mem)
#if P71_HAS_X86_RUNTIME_SIMD && defined(__SIZEOF_INT128__)
P71_DEFINE_BATCH_INV(fe64_batch_inv_inplace_bmi2, static inline __attribute__((target("avx2,bmi,bmi2,adx"))), fe64_inv_bmi2, fe64_mul_nr_bmi2, fe64_mul_nr_mem_bmi2)
#endif
#undef P71_DEFINE_BATCH_INV

static inline p71_aff64_t aff64_add(p71_aff64_t p, p71_aff64_t q) {
    if (p.inf) return q;
    if (q.inf) return p;
    p71_fe64_t lam;
    if (fe64_eq(p.x, q.x)) {
        if (!fe64_eq(p.y, q.y) || fe64_is_zero(p.y)) {
            p71_aff64_t inf = { fe64_zero(), fe64_zero(), 1u };
            return inf;
        }
        p71_fe64_t xx = fe64_sqr(p.x);
        p71_fe64_t num = fe64_add(fe64_add(xx, xx), xx);
        p71_fe64_t den = fe64_add(p.y, p.y);
        lam = fe64_mul(num, fe64_inv(den));
    } else {
        lam = fe64_mul(fe64_sub(q.y, p.y), fe64_inv(fe64_sub(q.x, p.x)));
    }
    p71_fe64_t x3 = fe64_sub(fe64_sub(fe64_sqr(lam), p.x), q.x);
    p71_fe64_t y3 = fe64_sub(fe64_mul(lam, fe64_sub(p.x, x3)), p.y);
    p71_aff64_t out = { x3, y3, 0u };
    return out;
}

static inline p71_jac64_t jac64_double(p71_jac64_t p) {
    if (p.inf || fe64_is_zero(p.y)) {
        p71_jac64_t inf = { fe64_zero(), fe64_zero(), fe64_one(), 1u };
        return inf;
    }
    p71_fe64_t xx = fe64_sqr(p.x), yy = fe64_sqr(p.y), yyyy = fe64_sqr(yy);
    p71_fe64_t t = fe64_mul(p.x, yy);
    p71_fe64_t s = fe64_add(t, t); s = fe64_add(s, s);
    p71_fe64_t m = fe64_add(fe64_add(xx, xx), xx);
    p71_fe64_t rx = fe64_sub(fe64_sub(fe64_sqr(m), s), s);
    p71_fe64_t e8 = fe64_add(yyyy, yyyy); e8 = fe64_add(e8, e8); e8 = fe64_add(e8, e8);
    p71_fe64_t ry = fe64_sub(fe64_mul(m, fe64_sub(s, rx)), e8);
    p71_fe64_t yz = fe64_mul(p.y, p.z);
    p71_fe64_t rz = fe64_add(yz, yz);
    p71_jac64_t out = { rx, ry, rz, 0u };
    return out;
}

static inline p71_jac64_t jac64_madd(p71_jac64_t p, p71_aff64_t q) {
    if (q.inf) return p;
    if (p.inf) { p71_jac64_t out = { q.x, q.y, fe64_one(), 0u }; return out; }
    p71_fe64_t z1z1 = fe64_sqr(p.z);
    p71_fe64_t u2   = fe64_mul(q.x, z1z1);
    p71_fe64_t s2   = fe64_mul(fe64_mul(q.y, p.z), z1z1);
    if (fe64_eq(p.x, u2)) {
        if (fe64_eq(p.y, s2)) return jac64_double(p);
        p71_jac64_t inf = { fe64_zero(), fe64_zero(), fe64_one(), 1u };
        return inf;
    }
    p71_fe64_t h = fe64_sub(u2, p.x);
    p71_fe64_t hh = fe64_sqr(h);
    p71_fe64_t i = fe64_add(hh, hh); i = fe64_add(i, i);
    p71_fe64_t j = fe64_mul(h, i);
    p71_fe64_t r = fe64_sub(s2, p.y); r = fe64_add(r, r);
    p71_fe64_t v = fe64_mul(p.x, i);
    p71_fe64_t rx = fe64_sub(fe64_sub(fe64_sqr(r), j), fe64_add(v, v));
    p71_fe64_t ry = fe64_sub(fe64_mul(r, fe64_sub(v, rx)), fe64_mul(fe64_add(p.y, p.y), j));
    p71_fe64_t zph = fe64_add(p.z, h);
    p71_fe64_t rz = fe64_sub(fe64_sub(fe64_sqr(zph), z1z1), hh);
    p71_jac64_t out = { rx, ry, rz, 0u };
    return out;
}

static inline int p71_ctz32(uint32_t x) {
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_ctz(x);
#else
    int n = 0;
    while ((x & 1u) == 0u) { x >>= 1; ++n; }
    return n;
#endif
}

static p71_aff64_t aff64_scalar_mul_u256(const kng_fe256_t *k, const p71_aff64_t *G_pow2) {
    p71_jac64_t acc = { fe64_zero(), fe64_zero(), fe64_one(), 1u };
    for (int w = 0; w < 8; ++w) {
        uint32_t word = k->d[w];
        while (word) {
            int b = p71_ctz32(word);
            acc = jac64_madd(acc, G_pow2[w * 32 + b]);
            word &= word - 1u;
        }
    }
    if (acc.inf) {
        p71_aff64_t inf = { fe64_zero(), fe64_zero(), 1u };
        return inf;
    }
    p71_fe64_t zi  = fe64_inv(acc.z);
    p71_fe64_t zi2 = fe64_sqr(zi);
    p71_fe64_t zi3 = fe64_mul(zi2, zi);
    p71_aff64_t out = { fe64_mul(acc.x, zi2), fe64_mul(acc.y, zi3), 0u };
    return out;
}

/* ============================================================================
 * Range Resolution & Atomic Checkpointing
 * ============================================================================ */

static void u256_scale_ppb(kng_fe256_t *out, const kng_fe256_t *span, uint32_t num_ppb) {
    /* Exact floor(span * num_ppb / 1,000,000,000) in 256-bit arithmetic without overflow. */
    const uint64_t denom = 1000000000ULL;
    uint32_t prod[9];
    uint64_t carry = 0ULL;
    for (int i = 0; i < 8; ++i) {
        uint64_t t = (uint64_t)span->d[i] * (uint64_t)num_ppb + carry;
        prod[i] = (uint32_t)t;
        carry   = t >> 32;
    }
    prod[8] = (uint32_t)carry;

    uint64_t rem = (uint64_t)prod[8] % denom;
    for (int i = 7; i >= 0; --i) {
        uint64_t cur = (rem << 32) | (uint64_t)prod[i];
        out->d[i] = (uint32_t)(cur / denom);
        rem       = cur % denom;
    }
}

bool p71_resolve_range(
    const p71_config_t *cfg,
    kng_fe256_t *out_start,
    kng_fe256_t *out_end,
    char *err,
    size_t err_cap
) {
    if (!cfg || !out_start || !out_end) return false;
    uint32_t bits = (cfg->bits > 0u) ? cfg->bits : P71_DEFAULT_BITS;
    if (bits < 4u || bits > 255u) {
        if (err && err_cap) snprintf(err, err_cap, "invalid bit-width %u (must be 4..255)", bits);
        return false;
    }

    if (cfg->has_start) {
        *out_start = cfg->start_key;
    } else {
        u256_set_pow2(out_start, bits - 1u);
    }

    if (cfg->has_end) {
        *out_end = cfg->end_key;
    } else if (cfg->has_start && cfg->bits > 0u) {
        /* [start, start + 2^(bits-1) - 1] */
        kng_fe256_t span;
        u256_set_mask_bits(&span, bits - 1u);
        if (!u256_add(out_end, out_start, &span)) {
            if (err && err_cap) snprintf(err, err_cap, "start + 2^(bits-1) - 1 overflows 256 bits");
            return false;
        }
    } else {
        u256_set_mask_bits(out_end, bits);
    }

    if (kng_fe_is_zero(out_start)) {
        out_start->d[0] = 1u; /* Private keys start at >= 1 */
    }
    if (kng_fe_cmp(out_start, out_end) > 0) {
        if (err && err_cap) snprintf(err, err_cap, "start_key exceeds end_key");
        return false;
    }

    /* Optional edge trimming (--skip-start-pct / --skip-end-pct / --trim-edges / --middle-out max radius) */
    double eff_skip_lo = cfg->skip_start_pct;
    double eff_skip_hi = cfg->skip_end_pct;
    if (cfg->middle_out_mode) {
        double min_r = (cfg->min_radius_pct > 0.0) ? cfg->min_radius_pct : 10.0;
        double max_r = (cfg->max_radius_pct > 0.0) ? cfg->max_radius_pct : 45.0;
        if (!(min_r > 0.0 && min_r <= 50.0) || !(max_r > 0.0 && max_r <= 50.0) || min_r > max_r) {
            if (err && err_cap) {
                snprintf(err, err_cap,
                         "invalid --middle-out radii: min=%.4f%% max=%.4f%% (must satisfy 0 < min <= max <= 50)",
                         min_r, max_r);
            }
            return false;
        }
        if (eff_skip_lo == 0.0 && eff_skip_hi == 0.0 && max_r < 50.0) {
            eff_skip_lo = 50.0 - max_r;
            eff_skip_hi = 50.0 - max_r;
        }
    }

    if (eff_skip_lo != 0.0 || eff_skip_hi != 0.0) {
        if (!(eff_skip_lo >= 0.0 && eff_skip_lo < 100.0) ||
            !(eff_skip_hi >= 0.0 && eff_skip_hi < 100.0) ||
            !(eff_skip_lo + eff_skip_hi < 100.0)) {
            if (err && err_cap) {
                snprintf(err, err_cap,
                         "invalid edge trim: skip_start_pct=%.4f%% + skip_end_pct=%.4f%% must be in [0, 100)",
                         eff_skip_lo, eff_skip_hi);
            }
            return false;
        }
        kng_fe256_t span;
        u256_sub(&span, out_end, out_start);
        if (eff_skip_lo > 0.0) {
            uint32_t ppb = (uint32_t)(eff_skip_lo * 10000000.0 + 0.5);
            kng_fe256_t trim_lo;
            u256_scale_ppb(&trim_lo, &span, ppb);
            u256_add(out_start, out_start, &trim_lo);
        }
        if (eff_skip_hi > 0.0) {
            uint32_t ppb = (uint32_t)(eff_skip_hi * 10000000.0 + 0.5);
            kng_fe256_t trim_hi;
            u256_scale_ppb(&trim_hi, &span, ppb);
            u256_sub(out_end, out_end, &trim_hi);
        }
        if (kng_fe_cmp(out_start, out_end) > 0) {
            if (err && err_cap) snprintf(err, err_cap, "edge trim collapsed range to empty");
            return false;
        }
    }
    return true;
}

bool p71_middle_out_window(
    const p71_config_t *cfg,
    const kng_fe256_t *outer_start,
    const kng_fe256_t *outer_end,
    double elapsed_sec,
    kng_fe256_t *out_lo,
    kng_fe256_t *out_hi,
    double *out_radius_pct
) {
    if (!cfg || !outer_start || !outer_end || !out_lo || !out_hi) return false;
    if (!cfg->middle_out_mode || kng_fe_cmp(outer_start, outer_end) >= 0) {
        *out_lo = *outer_start;
        *out_hi = *outer_end;
        if (out_radius_pct) *out_radius_pct = 50.0;
        return true;
    }

    double min_r = (cfg->min_radius_pct > 0.0) ? cfg->min_radius_pct : 10.0;
    double max_r = (cfg->max_radius_pct > 0.0) ? cfg->max_radius_pct : 45.0;
    double outer_trim = (cfg->skip_start_pct > cfg->skip_end_pct) ? cfg->skip_start_pct : cfg->skip_end_pct;
    double eff_max_r = max_r;
    if (outer_trim > 0.0 && (50.0 - outer_trim) < eff_max_r) {
        eff_max_r = 50.0 - outer_trim;
    }
    if (eff_max_r <= 0.0) eff_max_r = 50.0;
    if (min_r > eff_max_r) min_r = eff_max_r;

    double expand_sec = (cfg->expand_hours > 0.0) ? (cfg->expand_hours * 3600.0) : (168.0 * 3600.0);
    double prog = (elapsed_sec > 0.0) ? (elapsed_sec / expand_sec) : 0.0;
    if (prog < 0.0) prog = 0.0;
    if (prog > 1.0) prog = 1.0;

    double cur_r = min_r + prog * (eff_max_r - min_r);
    if (out_radius_pct) *out_radius_pct = cur_r;

    double frac = cur_r / eff_max_r;
    if (frac >= 0.999999999) {
        *out_lo = *outer_start;
        *out_hi = *outer_end;
        return true;
    }

    kng_fe256_t span, half_span, mid, cur_half;
    u256_sub(&span, outer_end, outer_start);
    u256_shr(&half_span, &span, 1u);
    u256_add(&mid, outer_start, &half_span);

    uint32_t ppb = (uint32_t)(frac * 1000000000.0 + 0.5);
    if (ppb > 1000000000u) ppb = 1000000000u;
    u256_scale_ppb(&cur_half, &half_span, ppb);

    if (!u256_sub(out_lo, &mid, &cur_half) || kng_fe_cmp(out_lo, outer_start) < 0) {
        *out_lo = *outer_start;
    }
    if (!u256_add(out_hi, &mid, &cur_half) || kng_fe_cmp(out_hi, outer_end) > 0) {
        *out_hi = *outer_end;
    }
    return true;
}

static bool p71_checkpoint_load(const char *path, const char *expect_h160_hex, kng_fe256_t *out_next) {
    if (!path || !path[0]) return false;
    FILE *f = fopen(path, "r");
    if (!f) return false;
    char line[256];
    char h160[64] = {0}, next_hex[128] = {0};
    while (fgets(line, sizeof(line), f)) {
        if (strncmp(line, "hash160=", 8) == 0) {
            sscanf(line + 8, "%63s", h160);
        } else if (strncmp(line, "next_key=", 9) == 0) {
            sscanf(line + 9, "%127s", next_hex);
        }
    }
    fclose(f);
    if (strcmp(h160, expect_h160_hex) != 0 || !next_hex[0]) return false;
    return kng_fe_from_hex(out_next, next_hex);
}

static void p71_checkpoint_save(const char *path, const char *h160_hex, const kng_fe256_t *next_key, uint64_t keys_checked) {
    if (!path || !path[0]) return;
    char tmp[576];
    snprintf(tmp, sizeof(tmp), "%s.tmp", path);
    FILE *f = fopen(tmp, "w");
    if (!f) return;
    char hex[65];
    p71_u256_to_compact_hex(hex, next_key);
    fprintf(f, "version=1\nhash160=%s\nnext_key=%s\nkeys_checked=%" PRIu64 "\n",
            h160_hex, hex, keys_checked);
    fflush(f);
    fclose(f);
    rename(tmp, path);
}

/* ============================================================================
 * Symmetric P +- G_j Midpoint-Squared Fan-Out Engine (M = 1024 -> 2049 keys/batch)
 * ============================================================================ */

#ifndef P71_FANOUT_M
#  if defined(__aarch64__)
#    define P71_FANOUT_M    1024u             /* Apple Silicon 128 KiB L1D: 1024 pairs => 2049 keys/batch */
#  else
#    define P71_FANOUT_M    512u              /* x86_64 L1D/L2 sweet spot: 512 pairs => 1025 keys/batch */
#  endif
#endif
_Static_assert((P71_FANOUT_M >= 2u) && ((P71_FANOUT_M & 1u) == 0u), "P71_FANOUT_M must be even >= 2");
#define P71_BATCH_KEYS      (2u * P71_FANOUT_M + 1u)
#define P71_CHUNK_BATCHES   ((131072u + P71_BATCH_KEYS - 1u) / P71_BATCH_KEYS)
#define P71_CHUNK_KEYS      ((uint64_t)P71_CHUNK_BATCHES * (uint64_t)P71_BATCH_KEYS)

typedef struct {
    p71_fe64_t x, y;
} p71_gentry_t;

typedef struct {
    p71_fe64_t mid_x, half_diff_sq;
} p71_pair_pre_t;

typedef struct p71_ctx_s p71_ctx_t;

typedef uint64_t (*p71_scan_subrange_fn_t)(
    p71_ctx_t *ctx,
    const kng_fe256_t *chunk_start,
    uint64_t n_keys,
    p71_fe64_t pair_dx[P71_FANOUT_M / 2u + 1u],
    p71_fe64_t pair_inv[P71_FANOUT_M / 2u + 1u]
);

struct p71_ctx_s {
    kng_affine_t     G;
    p71_gentry_t     G_tbl[P71_FANOUT_M];     /* G_tbl[j] = (j + 1) * G */
    p71_pair_pre_t   pair_pre[P71_FANOUT_M / 2u];
    p71_aff64_t      step_batch;              /* (2 * P71_FANOUT_M + 1) * G */
    p71_aff64_t      G_pow2[256];             /* [2^b]G affine table for zero-doubling anchor init */
    p71_aff64_t      G_one;
    uint8_t          target_h160[20];
    uint32_t         target_w[5];             /* Little-endian 5 x u32 of target_h160 */

    kng_fe256_t      start_key;
    kng_fe256_t      end_key;
    kng_fe256_t      total_span;              /* end - start + 1 (if fits, else > 2^64) */
    bool             span_fits_u64;
    uint64_t         total_chunks;            /* Sequential chunk count (if bounded) */
    uint64_t         max_keys;
    double           t_start_ms;
    double           deadline_ms;             /* 0 = no deadline */
    bool             random_mode;
    uint32_t         random_chunk_bits;
    uint64_t         base_seed;
    uint32_t         n_threads;
    const p71_config_t *cfg_ref;
    p71_scan_subrange_fn_t scan_fn;

    p71_atomic_int_t found;
    p71_atomic_u64_t next_chunk;
    p71_atomic_u64_t keys_checked;

    bool             solved;
    kng_fe256_t      found_key;
#if !defined(_WIN32)
    pthread_mutex_t  result_mu;
#endif
};

static void p71_record_match(p71_ctx_t *ctx, const kng_fe256_t *cand) {
    /* Full reference scalar-mul + SHA-256 + RIPEMD-160 verification before recording */
    kng_affine_t pt;
    kng_scalar_mul_u256(&pt, cand, &ctx->G);
    if (pt.inf) return;
    uint8_t h160[20];
    p71_pubkey_to_hash160(h160, &pt);
    if (memcmp(h160, ctx->target_h160, 20u) != 0) return;

#if !defined(_WIN32)
    if (ctx->n_threads > 1u) pthread_mutex_lock(&ctx->result_mu);
#endif
    if (!ctx->solved) {
        ctx->found_key = *cand;
        ctx->solved    = true;
        P71_ATOMIC_STORE(&ctx->found, 1);
    }
#if !defined(_WIN32)
    if (ctx->n_threads > 1u) pthread_mutex_unlock(&ctx->result_mu);
#endif
}

static inline void p71_record_delta_match(
    p71_ctx_t *ctx,
    const kng_fe256_t *center_key,
    int64_t delta
) {
    kng_fe256_t cand;
    if (delta >= 0) {
        u256_add_u64(&cand, center_key, (uint64_t)delta);
    } else {
        uint64_t neg = (uint64_t)(-delta);
        kng_fe256_t d;
        kng_fe_zero(&d);
        d.d[0] = (uint32_t)neg;
        d.d[1] = (uint32_t)(neg >> 32);
        u256_sub(&cand, center_key, &d);
    }
    p71_record_match(ctx, &cand);
}

static inline bool p71_check_single_pt(
    p71_ctx_t *ctx,
    p71_aff64_t pt,
    const kng_fe256_t *key
) {
    if (pt.inf) return false;
    p71_fe64_t xn = fe64_norm(pt.x);
    p71_fe64_t yn = fe64_norm(pt.y);
    uint32_t sha_le[8];
    p71_sha256_pub33_to_le8(sha_le, xn.v, (uint32_t)(yn.v[0] & 1ULL));
    if (__builtin_expect(p71_ripemd160_match_le8(sha_le, ctx->target_w), 0)) {
        p71_record_match(ctx, key);
        return ctx->solved;
    }
    return false;
}

static inline void p71_record_mask_matches(
    p71_ctx_t *ctx,
    uint32_t mask,
    uint32_t n_lanes,
    const kng_fe256_t *center_key,
    const int64_t *deltas
) {
    if (__builtin_expect(mask != 0u, 0)) {
        for (uint32_t lane = 0u; lane < n_lanes; ++lane) {
            if ((mask & (1u << lane)) == 0u) continue;
            p71_record_delta_match(ctx, center_key, deltas[lane]);
        }
    }
}

static inline void p71_unwind_pair_4pts(
    const p71_ctx_t *ctx,
    p71_aff64_t P,
    const p71_fe64_t *pair_inv,
    size_t c,
    p71_fe64_t xs[4],
    uint32_t y_odds[4],
    int64_t deltas[4]
) {
    const size_t j = 2u * c;
    const p71_gentry_t G0 = ctx->G_tbl[j];
    const p71_gentry_t G1 = ctx->G_tbl[j + 1u];
    const p71_fe64_t piv = pair_inv[c];
    const p71_fe64_t iv0 = fe64_mul_nr(piv, fe64_sub(G1.x, P.x));
    const p71_fe64_t iv1 = fe64_mul_nr(piv, fe64_sub(G0.x, P.x));

    const p71_fe64_t lp0 = fe64_mul_nr(fe64_sub(G0.y, P.y), iv0);
    const p71_fe64_t lm0 = fe64_mul_nr(fe64_add(G0.y, P.y), iv0);
    const p71_fe64_t lp1 = fe64_mul_nr(fe64_sub(G1.y, P.y), iv1);
    const p71_fe64_t lm1 = fe64_mul_nr(fe64_add(G1.y, P.y), iv1);

    const p71_fe64_t s0  = fe64_add(P.x, G0.x);
    const p71_fe64_t s1  = fe64_add(P.x, G1.x);

    const p71_fe64_t xp0 = fe64_sub(fe64_sqr(lp0), s0);
    const p71_fe64_t xm0 = fe64_sub(fe64_sqr(lm0), s0);
    const p71_fe64_t xp1 = fe64_sub(fe64_sqr(lp1), s1);
    const p71_fe64_t xm1 = fe64_sub(fe64_sqr(lm1), s1);

    xs[0] = xp0; xs[1] = xm0; xs[2] = xp1; xs[3] = xm1;
    y_odds[0] = fe64_mul_sub_parity(lp0, fe64_sub(P.x, xp0), P.y);
    y_odds[1] = fe64_mul_sub_parity(lm0, fe64_sub(xm0, P.x), P.y);
    y_odds[2] = fe64_mul_sub_parity(lp1, fe64_sub(P.x, xp1), P.y);
    y_odds[3] = fe64_mul_sub_parity(lm1, fe64_sub(xm1, P.x), P.y);
    const int64_t d0 = (int64_t)(j + 1u);
    const int64_t d1 = (int64_t)(j + 2u);
    deltas[0] = d0; deltas[1] = -d0; deltas[2] = d1; deltas[3] = -d1;
}

static inline void p71_check_4pts(
    p71_ctx_t *ctx,
    const p71_fe64_t xs[4],
    const uint32_t y_odds[4],
    const kng_fe256_t *center_key,
    const int64_t deltas[4]
) {
#if P71_HAS_ARM_SHA2 && P71_HAS_NEON
    uint32_t mask = p71_sha256_x4_to_rmd160_neon(xs, y_odds, ctx->target_w);
    p71_record_mask_matches(ctx, mask, 4u, center_key, deltas);
#elif P71_HAS_SIMD4
    uint32_t s0[8], s1[8], s2[8], s3[8];
#  if P71_HAS_ARM_SHA2
    p71_sha256_pub33_to_le8(s0, xs[0].v, y_odds[0]);
    p71_sha256_pub33_to_le8(s1, xs[1].v, y_odds[1]);
    p71_sha256_pub33_to_le8(s2, xs[2].v, y_odds[2]);
    p71_sha256_pub33_to_le8(s3, xs[3].v, y_odds[3]);
#  else
    p71_sha256_x2_pub33_to_le8(s0, s1, xs[0].v, y_odds[0], xs[1].v, y_odds[1]);
    p71_sha256_x2_pub33_to_le8(s2, s3, xs[2].v, y_odds[2], xs[3].v, y_odds[3]);
#  endif
    uint32_t mask = p71_ripemd160_x4_match(s0, s1, s2, s3, ctx->target_w);
    p71_record_mask_matches(ctx, mask, 4u, center_key, deltas);
#else
    uint32_t s0[8], s1[8], s2[8], s3[8];
    p71_sha256_x2_pub33_to_le8(s0, s1, xs[0].v, y_odds[0], xs[1].v, y_odds[1]);
    p71_sha256_x2_pub33_to_le8(s2, s3, xs[2].v, y_odds[2], xs[3].v, y_odds[3]);
    uint32_t m01 = p71_ripemd160_x2_match_le8(s0, s1, ctx->target_w);
    p71_record_mask_matches(ctx, m01, 2u, center_key, deltas);
    uint32_t m23 = p71_ripemd160_x2_match_le8(s2, s3, ctx->target_w);
    p71_record_mask_matches(ctx, m23, 2u, center_key, deltas + 2u);
#endif
}

#if P71_HAS_X86_RUNTIME_SIMD
static inline __attribute__((target("sha,sse4.1,ssse3"))) bool p71_check_single_pt_shani(
    p71_ctx_t *ctx,
    p71_aff64_t pt,
    const kng_fe256_t *key
) {
    if (pt.inf) return false;
    p71_fe64_t xn = fe64_norm(pt.x);
    p71_fe64_t yn = fe64_norm(pt.y);
    uint32_t sha_le[8];
    p71_sha256_pub33_to_le8_shani(sha_le, xn.v, (uint32_t)(yn.v[0] & 1ULL));
    if (__builtin_expect(p71_ripemd160_match_le8(sha_le, ctx->target_w), 0)) {
        p71_record_match(ctx, key);
        return ctx->solved;
    }
    return false;
}

static inline __attribute__((target("avx2,bmi,bmi2,adx,sha,sse4.1,ssse3"))) void p71_check_8pts_shani_avx2(
    p71_ctx_t *ctx,
    const p71_fe64_t xs[8],
    const uint32_t y_odds[8],
    const kng_fe256_t *center_key,
    const int64_t deltas[8]
) {
    uint32_t s0[8], s1[8], s2[8], s3[8], s4[8], s5[8], s6[8], s7[8];
    p71_sha256_x2_pub33_to_le8_shani(s0, s1, xs[0].v, y_odds[0], xs[1].v, y_odds[1]);
    p71_sha256_x2_pub33_to_le8_shani(s2, s3, xs[2].v, y_odds[2], xs[3].v, y_odds[3]);
    p71_sha256_x2_pub33_to_le8_shani(s4, s5, xs[4].v, y_odds[4], xs[5].v, y_odds[5]);
    p71_sha256_x2_pub33_to_le8_shani(s6, s7, xs[6].v, y_odds[6], xs[7].v, y_odds[7]);
    const uint32_t mask = p71_ripemd160_x8_match_avx2(s0, s1, s2, s3, s4, s5, s6, s7, ctx->target_w);
    p71_record_mask_matches(ctx, mask, 8u, center_key, deltas);
}

static inline __attribute__((target("sha,sse4.1,ssse3"))) void p71_check_4pts_shani(
    p71_ctx_t *ctx,
    const p71_fe64_t xs[4],
    const uint32_t y_odds[4],
    const kng_fe256_t *center_key,
    const int64_t deltas[4]
) {
    uint32_t s0[8], s1[8], s2[8], s3[8];
    p71_sha256_x2_pub33_to_le8_shani(s0, s1, xs[0].v, y_odds[0], xs[1].v, y_odds[1]);
    p71_sha256_x2_pub33_to_le8_shani(s2, s3, xs[2].v, y_odds[2], xs[3].v, y_odds[3]);
    const uint32_t mask = p71_ripemd160_x4_match(s0, s1, s2, s3, ctx->target_w);
    p71_record_mask_matches(ctx, mask, 4u, center_key, deltas);
}

static inline __attribute__((target("avx2,bmi,bmi2,adx"))) void p71_check_8pts_avx2(
    p71_ctx_t *ctx,
    const p71_fe64_t xs[8],
    const uint32_t y_odds[8],
    const kng_fe256_t *center_key,
    const int64_t deltas[8]
) {
    uint32_t s0[8], s1[8], s2[8], s3[8], s4[8], s5[8], s6[8], s7[8];
    p71_sha256_x2_pub33_to_le8(s0, s1, xs[0].v, y_odds[0], xs[1].v, y_odds[1]);
    p71_sha256_x2_pub33_to_le8(s2, s3, xs[2].v, y_odds[2], xs[3].v, y_odds[3]);
    p71_sha256_x2_pub33_to_le8(s4, s5, xs[4].v, y_odds[4], xs[5].v, y_odds[5]);
    p71_sha256_x2_pub33_to_le8(s6, s7, xs[6].v, y_odds[6], xs[7].v, y_odds[7]);
    const uint32_t mask = p71_ripemd160_x8_match_avx2(s0, s1, s2, s3, s4, s5, s6, s7, ctx->target_w);
    p71_record_mask_matches(ctx, mask, 8u, center_key, deltas);
}

#if P71_HAS_X86_RUNTIME_SIMD && defined(__SIZEOF_INT128__)
static inline __attribute__((target("avx2,bmi,bmi2,adx"))) void p71_unwind_pair_4pts_bmi2(
    const p71_ctx_t *ctx,
    p71_aff64_t P,
    const p71_fe64_t *pair_inv,
    size_t c,
    p71_fe64_t xs[4],
    uint32_t y_odds[4],
    int64_t deltas[4]
) {
    const size_t j = 2u * c;
    const p71_gentry_t G0 = ctx->G_tbl[j];
    const p71_gentry_t G1 = ctx->G_tbl[j + 1u];
    const p71_fe64_t piv = pair_inv[c];
    const p71_fe64_t iv0 = fe64_mul_nr_bmi2(piv, fe64_sub_bmi2(G1.x, P.x));
    const p71_fe64_t iv1 = fe64_mul_nr_bmi2(piv, fe64_sub_bmi2(G0.x, P.x));

    const p71_fe64_t lp0 = fe64_mul_nr_bmi2(fe64_sub_bmi2(G0.y, P.y), iv0);
    const p71_fe64_t lm0 = fe64_mul_nr_bmi2(fe64_add_bmi2(G0.y, P.y), iv0);
    const p71_fe64_t lp1 = fe64_mul_nr_bmi2(fe64_sub_bmi2(G1.y, P.y), iv1);
    const p71_fe64_t lm1 = fe64_mul_nr_bmi2(fe64_add_bmi2(G1.y, P.y), iv1);

    const p71_fe64_t s0  = fe64_add_bmi2(P.x, G0.x);
    const p71_fe64_t s1  = fe64_add_bmi2(P.x, G1.x);

    const p71_fe64_t xp0 = fe64_sub_bmi2(fe64_sqr_nr_bmi2(lp0), s0);
    const p71_fe64_t xm0 = fe64_sub_bmi2(fe64_sqr_nr_bmi2(lm0), s0);
    const p71_fe64_t xp1 = fe64_sub_bmi2(fe64_sqr_nr_bmi2(lp1), s1);
    const p71_fe64_t xm1 = fe64_sub_bmi2(fe64_sqr_nr_bmi2(lm1), s1);

    xs[0] = xp0; xs[1] = xm0; xs[2] = xp1; xs[3] = xm1;
    y_odds[0] = fe64_mul_sub_parity_bmi2(lp0, fe64_sub_bmi2(P.x, xp0), P.y);
    y_odds[1] = fe64_mul_sub_parity_bmi2(lm0, fe64_sub_bmi2(xm0, P.x), P.y);
    y_odds[2] = fe64_mul_sub_parity_bmi2(lp1, fe64_sub_bmi2(P.x, xp1), P.y);
    y_odds[3] = fe64_mul_sub_parity_bmi2(lm1, fe64_sub_bmi2(xm1, P.x), P.y);
    const int64_t d0 = (int64_t)(j + 1u);
    const int64_t d1 = (int64_t)(j + 2u);
    deltas[0] = d0; deltas[1] = -d0; deltas[2] = d1; deltas[3] = -d1;
}
#endif

#define P71_EVAL_PAIRS_8(UNWIND_FN, CHECK8_FN, CHECK4_FN) do { \
    for (size_t c = 0u; c + 1u < P71_FANOUT_M / 2u; c += 2u) { \
        p71_fe64_t xs[8]; \
        uint32_t y_odds[8]; \
        int64_t deltas[8]; \
        UNWIND_FN(ctx, P, pair_inv, c, xs, y_odds, deltas); \
        UNWIND_FN(ctx, P, pair_inv, c + 1u, xs + 4u, y_odds + 4u, deltas + 4u); \
        CHECK8_FN(ctx, xs, y_odds, &center_key, deltas); \
    } \
    if ((P71_FANOUT_M / 2u) & 1u) { \
        p71_fe64_t xs[4]; \
        uint32_t y_odds[4]; \
        int64_t deltas[4]; \
        UNWIND_FN(ctx, P, pair_inv, P71_FANOUT_M / 2u - 1u, xs, y_odds, deltas); \
        CHECK4_FN(ctx, xs, y_odds, &center_key, deltas); \
    } \
} while (0)
#endif /* P71_HAS_X86_RUNTIME_SIMD */

#define P71_EVAL_PAIRS_4() do { \
    for (size_t c = 0u; c < P71_FANOUT_M / 2u; ++c) { \
        p71_fe64_t xs[4]; \
        uint32_t y_odds[4]; \
        int64_t deltas[4]; \
        p71_unwind_pair_4pts(ctx, P, pair_inv, c, xs, y_odds, deltas); \
        p71_check_4pts(ctx, xs, y_odds, &center_key, deltas); \
    } \
} while (0)

/* Scan exact [chunk_start, chunk_start + n_keys - 1] via symmetric fan-out batches */
#define P71_DEFINE_SCAN_SUBRANGE(FN_NAME, ATTRS, SUB_FN, MUL_FN, MUL_NR_FN, SQR_FN, SQR_NR_FN, BATCH_INV_FN, SINGLE_PT_FN, EVAL_PAIRS_EXPR) \
ATTRS uint64_t FN_NAME( \
    p71_ctx_t *ctx, \
    const kng_fe256_t *chunk_start, \
    uint64_t n_keys, \
    p71_fe64_t pair_dx[P71_FANOUT_M / 2u + 1u], \
    p71_fe64_t pair_inv[P71_FANOUT_M / 2u + 1u] \
) { \
    if (n_keys == 0ULL) return 0ULL; \
    uint64_t checked = 0ULL; \
    kng_fe256_t cur_start = *chunk_start; \
    uint64_t n_batches = n_keys / (uint64_t)P71_BATCH_KEYS; \
    if (n_batches > 0ULL) { \
        kng_fe256_t center_key; \
        u256_add_u64(&center_key, &cur_start, (uint64_t)P71_FANOUT_M); \
        p71_aff64_t P = aff64_scalar_mul_u256(&center_key, ctx->G_pow2); \
        for (uint64_t b = 0ULL; b < n_batches; ++b) { \
            if (P71_ATOMIC_LOAD(&ctx->found) || p71_stop_requested()) { \
                return checked; \
            } \
            if (ctx->deadline_ms > 0.0 && (b & 7ULL) == 7ULL && p71_now_ms() >= ctx->deadline_ms) { \
                p71_request_stop(); \
                return checked; \
            } \
            SINGLE_PT_FN(ctx, P, &center_key); \
            size_t nz_zeros = 0u; \
            if (P.inf) { \
                for (size_t c = 0u; c <= P71_FANOUT_M / 2u; ++c) pair_dx[c] = fe64_zero(); \
                nz_zeros = P71_FANOUT_M / 2u + 1u; \
            } else { \
                for (size_t c = 0u; c < P71_FANOUT_M / 2u; ++c) { \
                    const p71_fe64_t diff = SUB_FN(P.x, ctx->pair_pre[c].mid_x); \
                    const p71_fe64_t pdx  = SUB_FN(SQR_NR_FN(diff), ctx->pair_pre[c].half_diff_sq); \
                    if (__builtin_expect(fe64_is_zero_nr(pdx), 0)) { \
                        pair_dx[c] = fe64_zero(); \
                        nz_zeros++; \
                    } else { \
                        pair_dx[c] = pdx; \
                    } \
                } \
                if (__builtin_expect(fe64_eq(ctx->step_batch.x, P.x), 0)) { \
                    pair_dx[P71_FANOUT_M / 2u] = fe64_zero(); \
                    nz_zeros++; \
                } else { \
                    pair_dx[P71_FANOUT_M / 2u] = SUB_FN(ctx->step_batch.x, P.x); \
                } \
            } \
            BATCH_INV_FN(pair_inv, pair_dx, (size_t)P71_FANOUT_M / 2u + 1u, nz_zeros != 0u); \
            if (__builtin_expect(nz_zeros == 0u, 1)) { \
                EVAL_PAIRS_EXPR; \
                const p71_fe64_t lam_s = MUL_NR_FN(SUB_FN(ctx->step_batch.y, P.y), pair_inv[P71_FANOUT_M / 2u]); \
                const p71_fe64_t nx    = SUB_FN(SUB_FN(SQR_FN(lam_s), P.x), ctx->step_batch.x); \
                const p71_fe64_t ny    = SUB_FN(MUL_FN(lam_s, SUB_FN(P.x, nx)), P.y); \
                P.x = nx; P.y = ny; P.inf = 0u; \
            } else { \
                for (size_t j = 0u; j < P71_FANOUT_M; ++j) { \
                    const p71_gentry_t ge = ctx->G_tbl[j]; \
                    p71_aff64_t G0     = { ge.x, ge.y, 0u }; \
                    p71_aff64_t neg_G0 = { ge.x, fe64_neg(ge.y), 0u }; \
                    p71_aff64_t cp = aff64_add(P, G0); \
                    p71_aff64_t cm = aff64_add(P, neg_G0); \
                    kng_fe256_t kp, km, dj; \
                    u256_add_u64(&kp, &center_key, (uint64_t)(j + 1u)); \
                    kng_fe_zero(&dj); dj.d[0] = (uint32_t)(j + 1u); \
                    u256_sub(&km, &center_key, &dj); \
                    SINGLE_PT_FN(ctx, cp, &kp); \
                    SINGLE_PT_FN(ctx, cm, &km); \
                } \
                P = aff64_add(P, ctx->step_batch); \
            } \
            checked += (uint64_t)P71_BATCH_KEYS; \
            u256_add_u64(&center_key, &center_key, (uint64_t)P71_BATCH_KEYS); \
        } \
        u256_add_u64(&cur_start, &cur_start, n_batches * (uint64_t)P71_BATCH_KEYS); \
    } \
    uint64_t rem = n_keys - checked; \
    if (rem > 0ULL && !P71_ATOMIC_LOAD(&ctx->found) && !p71_stop_requested()) { \
        p71_aff64_t cur_pt = aff64_scalar_mul_u256(&cur_start, ctx->G_pow2); \
        for (uint64_t i = 0ULL; i < rem; ++i) { \
            if (P71_ATOMIC_LOAD(&ctx->found) || p71_stop_requested()) break; \
            SINGLE_PT_FN(ctx, cur_pt, &cur_start); \
            checked++; \
            if (i + 1ULL < rem) { \
                cur_pt = aff64_add(cur_pt, ctx->G_one); \
                u256_add_u64(&cur_start, &cur_start, 1ULL); \
            } \
        } \
    } \
    return checked; \
}

P71_DEFINE_SCAN_SUBRANGE(p71_scan_subrange, static, fe64_sub, fe64_mul, fe64_mul_nr, fe64_sqr, fe64_sqr_nr, fe64_batch_inv_inplace, p71_check_single_pt, P71_EVAL_PAIRS_4())
#if P71_HAS_X86_RUNTIME_SIMD && defined(__SIZEOF_INT128__)
P71_DEFINE_SCAN_SUBRANGE(
    p71_scan_subrange_x86_avx2,
    static __attribute__((target("avx2,bmi,bmi2,adx"))),
    fe64_sub_bmi2, fe64_mul_bmi2, fe64_mul_nr_bmi2, fe64_sqr_nr_bmi2, fe64_sqr_nr_bmi2,
    fe64_batch_inv_inplace_bmi2,
    p71_check_single_pt,
    P71_EVAL_PAIRS_8(p71_unwind_pair_4pts_bmi2, p71_check_8pts_avx2, p71_check_4pts)
)
P71_DEFINE_SCAN_SUBRANGE(
    p71_scan_subrange_x86_shani_avx2,
    static __attribute__((target("avx2,bmi,bmi2,adx,sha,sse4.1,ssse3"))),
    fe64_sub_bmi2, fe64_mul_bmi2, fe64_mul_nr_bmi2, fe64_sqr_nr_bmi2, fe64_sqr_nr_bmi2,
    fe64_batch_inv_inplace_bmi2,
    p71_check_single_pt_shani,
    P71_EVAL_PAIRS_8(p71_unwind_pair_4pts_bmi2, p71_check_8pts_shani_avx2, p71_check_4pts_shani)
)
#endif
#undef P71_DEFINE_SCAN_SUBRANGE
#undef P71_EVAL_PAIRS_4
#if P71_HAS_X86_RUNTIME_SIMD
#  undef P71_EVAL_PAIRS_8
#endif

typedef struct {
    p71_ctx_t *ctx;
    uint32_t   tid;
} p71_worker_arg_t;

static void *p71_cpu_worker(void *arg_ptr) {
    p71_worker_arg_t *arg = (p71_worker_arg_t *)arg_ptr;
    p71_ctx_t *ctx = arg->ctx;
    p71_fe64_t pair_dx[P71_FANOUT_M / 2u + 1u];
    p71_fe64_t pair_inv[P71_FANOUT_M / 2u + 1u];

    uint64_t rng_state = ctx->base_seed ^ ((uint64_t)(arg->tid + 1u) * 0x9e3779b97f4a7c15ULL);
    (void)p71_splitmix64(&rng_state);

    for (;;) {
        if (P71_ATOMIC_LOAD(&ctx->found) || p71_stop_requested()) break;
        if (ctx->deadline_ms > 0.0 && p71_now_ms() >= ctx->deadline_ms) {
            p71_request_stop();
            break;
        }

        if (ctx->random_mode) {
            uint64_t chunk_keys = 1ULL << ctx->random_chunk_bits;
            if (ctx->max_keys > 0ULL) {
                uint64_t done = (uint64_t)P71_ATOMIC_LOAD(&ctx->keys_checked);
                if (done >= ctx->max_keys) break;
                uint64_t left = ctx->max_keys - done;
                if (chunk_keys > left) chunk_keys = left;
            }
            /* Sample random aligned subrange inside [win_lo, win_hi] (or full [start_key, end_key]) */
            kng_fe256_t win_lo = ctx->start_key, win_hi = ctx->end_key, win_span = ctx->total_span;
            if (ctx->cfg_ref && ctx->cfg_ref->middle_out_mode) {
                double el_sec = (p71_now_ms() - ctx->t_start_ms) / 1000.0;
                p71_middle_out_window(ctx->cfg_ref, &ctx->start_key, &ctx->end_key, el_sec, &win_lo, &win_hi, NULL);
                kng_fe256_t wdiff;
                u256_sub(&wdiff, &win_hi, &win_lo);
                u256_add_u64(&win_span, &wdiff, 1ULL);
            }
            kng_fe256_t n_slots;
            u256_shr(&n_slots, &win_span, ctx->random_chunk_bits);
            kng_fe256_t chunk_start = win_lo;
            if (!kng_fe_is_zero(&n_slots)) {
                kng_fe256_t slot, off;
                u256_mod_random(&slot, &n_slots, &rng_state);
                u256_shl(&off, &slot, ctx->random_chunk_bits);
                u256_add(&chunk_start, &win_lo, &off);
            } else {
                uint64_t span64 = 0ULL;
                if (u256_fits_u64(&win_span, &span64) && span64 < chunk_keys) {
                    chunk_keys = span64;
                }
            }
            uint64_t done_c = ctx->scan_fn(ctx, &chunk_start, chunk_keys, pair_dx, pair_inv);
            P71_ATOMIC_ADD_U64(&ctx->keys_checked, done_c);
        } else {
            uint64_t cidx = (uint64_t)P71_ATOMIC_ADD_U64(&ctx->next_chunk, 1ULL);
            if (ctx->total_chunks > 0ULL && cidx >= ctx->total_chunks) break;

            /* Compute chunk_start = start_key + cidx * P71_CHUNK_KEYS */
            kng_fe256_t off256, chunk_start;
            kng_fe_zero(&off256);
#if defined(__SIZEOF_INT128__)
            p71_u128_t prod = (p71_u128_t)cidx * (p71_u128_t)P71_CHUNK_KEYS;
            off256.d[0] = (uint32_t)prod;
            off256.d[1] = (uint32_t)(prod >> 32);
            off256.d[2] = (uint32_t)(prod >> 64);
            off256.d[3] = (uint32_t)(prod >> 96);
#else
            uint64_t prod = cidx * P71_CHUNK_KEYS;
            off256.d[0] = (uint32_t)prod;
            off256.d[1] = (uint32_t)(prod >> 32);
#endif
            if (!u256_add(&chunk_start, &ctx->start_key, &off256) ||
                kng_fe_cmp(&chunk_start, &ctx->end_key) > 0) {
                break;
            }
            uint64_t n_keys = P71_CHUNK_KEYS;
            kng_fe256_t rem256;
            if (u256_sub(&rem256, &ctx->end_key, &chunk_start)) {
                uint64_t rem64 = 0ULL;
                if (u256_fits_u64(&rem256, &rem64) && rem64 + 1ULL < n_keys) {
                    n_keys = rem64 + 1ULL;
                }
            }
            if (ctx->max_keys > 0ULL) {
                uint64_t start_off = cidx * P71_CHUNK_KEYS;
                if (start_off >= ctx->max_keys) break;
                if (start_off + n_keys > ctx->max_keys) {
                    n_keys = ctx->max_keys - start_off;
                }
            }

            uint64_t done_c = ctx->scan_fn(ctx, &chunk_start, n_keys, pair_dx, pair_inv);
            P71_ATOMIC_ADD_U64(&ctx->keys_checked, done_c);
        }
    }
    return NULL;
}

bool p71_scan_cpu(const p71_config_t *cfg, p71_result_t *out) {
    if (!cfg || !out) return false;
    memset(out, 0, sizeof(*out));

    p71_scan_subrange_fn_t scan_fn = p71_scan_subrange;
#if defined(__aarch64__) && P71_HAS_ARM_SHA2 && P71_HAS_NEON
    snprintf(out->backend_name, sizeof(out->backend_name),
             "CPU (ARM64 asm + HW-SHA256 + NEON-4x RIPEMD160)");
#elif defined(__aarch64__) && P71_HAS_NEON
    snprintf(out->backend_name, sizeof(out->backend_name),
             "CPU (ARM64 asm + NEON-4x RIPEMD160)");
#elif P71_HAS_X86_RUNTIME_SIMD && defined(__SIZEOF_INT128__)
    bool has_shani = false, has_avx2 = false, has_bmi2 = false;
    p71_x86_cpu_features(&has_shani, &has_avx2, &has_bmi2);
    if (has_shani && has_avx2 && has_bmi2) {
        scan_fn = p71_scan_subrange_x86_shani_avx2;
        snprintf(out->backend_name, sizeof(out->backend_name),
                 "CPU (x86_64 4x64 BMI2 + SHA-NI + AVX2-8x RIPEMD160)");
    } else if (has_avx2 && has_bmi2) {
        scan_fn = p71_scan_subrange_x86_avx2;
        snprintf(out->backend_name, sizeof(out->backend_name),
                 "CPU (x86_64 4x64 BMI2 + AVX2-8x RIPEMD160)");
    } else if (P71_HAS_SSE2) {
        snprintf(out->backend_name, sizeof(out->backend_name),
                 "CPU (x86_64 4x64 + SSE2-4x RIPEMD160)");
    } else {
        snprintf(out->backend_name, sizeof(out->backend_name),
                 "CPU (Portable C11 4x64 + Specialized SHA256/RIPEMD160)");
    }
#elif P71_HAS_SSE2
    snprintf(out->backend_name, sizeof(out->backend_name),
             "CPU (x86_64 4x64 + SSE2-4x RIPEMD160)");
#else
    snprintf(out->backend_name, sizeof(out->backend_name),
             "CPU (Portable C11 4x64 + Specialized SHA256/RIPEMD160)");
#endif

    kng_fe256_t start_key, end_key;
    if (!p71_resolve_range(cfg, &start_key, &end_key, out->error_msg, sizeof(out->error_msg))) {
        return false;
    }

    char h160_hex[41];
    p71_hash160_to_hex(h160_hex, cfg->target_h160);
    if (!cfg->random_mode && cfg->checkpoint_path[0]) {
        kng_fe256_t resumed;
        if (p71_checkpoint_load(cfg->checkpoint_path, h160_hex, &resumed)) {
            if (kng_fe_cmp(&resumed, &start_key) > 0 && kng_fe_cmp(&resumed, &end_key) <= 0) {
                start_key = resumed;
            }
        }
    }

    p71_ctx_t *ctx = (p71_ctx_t *)calloc(1u, sizeof(*ctx));
    if (!ctx) {
        snprintf(out->error_msg, sizeof(out->error_msg), "out of memory allocating p71 context");
        return false;
    }
    ctx->scan_fn = scan_fn;

    kng_secp_gen_g(&ctx->G);
    ctx->G_one = aff64_from_kng(&ctx->G);
    memcpy(ctx->target_h160, cfg->target_h160, 20u);
    for (int i = 0; i < 5; ++i) {
        ctx->target_w[i] = ((uint32_t)cfg->target_h160[4 * i])
                         | ((uint32_t)cfg->target_h160[4 * i + 1] << 8)
                         | ((uint32_t)cfg->target_h160[4 * i + 2] << 16)
                         | ((uint32_t)cfg->target_h160[4 * i + 3] << 24);
    }

    /* Precompute G_pow2[0..255], G_tbl[0..M-1], step_batch = (2M+1)*G, and pair_pre[0..M/2-1] */
    {
        static const p71_fe64_t SECP_INV2 = {{
            0xFFFFFFFF7FFFFE18ULL, 0xFFFFFFFFFFFFFFFFULL,
            0xFFFFFFFFFFFFFFFFULL, 0x7FFFFFFFFFFFFFFFULL
        }};
        const size_t setup_cap = ((size_t)P71_FANOUT_M + 1u > 256u) ? ((size_t)P71_FANOUT_M + 1u) : 256u;
        p71_jac64_t *jpts = (p71_jac64_t *)malloc(setup_cap * sizeof(*jpts));
        p71_fe64_t  *zs   = (p71_fe64_t *)malloc(setup_cap * sizeof(*zs));
        p71_fe64_t  *invs = (p71_fe64_t *)malloc(setup_cap * sizeof(*invs));
        if (!jpts || !zs || !invs) {
            free(jpts);
            free(zs);
            free(invs);
            free(ctx);
            snprintf(out->error_msg, sizeof(out->error_msg), "out of memory initializing p71 tables");
            return false;
        }

        /* Batch-invert [2^b]G once at setup */
        p71_jac64_t jpow = { ctx->G_one.x, ctx->G_one.y, fe64_one(), 0u };
        for (size_t b = 0u; b < 256u; ++b) {
            jpts[b] = jpow;
            zs[b]   = jpow.z;
            if (b + 1u < 256u) jpow = jac64_double(jpow);
        }
        fe64_batch_inv_inplace(invs, zs, 256u, false);
        for (size_t b = 0u; b < 256u; ++b) {
            p71_fe64_t iz2 = fe64_sqr(invs[b]);
            p71_fe64_t iz3 = fe64_mul(iz2, invs[b]);
            ctx->G_pow2[b].x   = fe64_mul(jpts[b].x, iz2);
            ctx->G_pow2[b].y   = fe64_mul(jpts[b].y, iz3);
            ctx->G_pow2[b].inf = 0u;
        }

        /* Batch-invert G_tbl[0..M-1] = (j+1)*G and step_batch = (2M+1)*G = 2*(M*G) + G */
        p71_jac64_t jcur = { ctx->G_one.x, ctx->G_one.y, fe64_one(), 0u };
        for (size_t j = 0u; j < P71_FANOUT_M; ++j) {
            if (j > 0u) jcur = jac64_madd(jcur, ctx->G_one);
            jpts[j] = jcur;
            zs[j]   = jcur.z;
        }
        p71_jac64_t jstep = jac64_madd(jac64_double(jpts[P71_FANOUT_M - 1u]), ctx->G_one);
        jpts[P71_FANOUT_M] = jstep;
        zs[P71_FANOUT_M]   = jstep.z;
        fe64_batch_inv_inplace(invs, zs, (size_t)P71_FANOUT_M + 1u, false);
        for (size_t j = 0u; j <= P71_FANOUT_M; ++j) {
            p71_fe64_t iz2 = fe64_sqr(invs[j]);
            p71_fe64_t iz3 = fe64_mul(iz2, invs[j]);
            p71_aff64_t a = { fe64_mul(jpts[j].x, iz2), fe64_mul(jpts[j].y, iz3), 0u };
            if (j < P71_FANOUT_M) {
                ctx->G_tbl[j].x = a.x;
                ctx->G_tbl[j].y = a.y;
            } else {
                ctx->step_batch = a;
            }
        }

        for (size_t c = 0u; c < P71_FANOUT_M / 2u; ++c) {
            const p71_fe64_t x0 = ctx->G_tbl[2u * c].x;
            const p71_fe64_t x1 = ctx->G_tbl[2u * c + 1u].x;
            ctx->pair_pre[c].mid_x        = fe64_mul(fe64_add(x0, x1), SECP_INV2);
            const p71_fe64_t hd           = fe64_mul(fe64_sub(x0, x1), SECP_INV2);
            ctx->pair_pre[c].half_diff_sq = fe64_sqr(hd);
        }

        free(jpts);
        free(zs);
        free(invs);
    }

    ctx->start_key = start_key;
    ctx->end_key   = end_key;
    kng_fe256_t diff;
    u256_sub(&diff, &end_key, &start_key);
    u256_add_u64(&ctx->total_span, &diff, 1ULL);

    uint64_t span64 = 0ULL;
    ctx->span_fits_u64 = u256_fits_u64(&ctx->total_span, &span64);
    ctx->max_keys = cfg->max_keys;
    if (!cfg->random_mode) {
        if (ctx->max_keys > 0ULL && (!ctx->span_fits_u64 || ctx->max_keys < span64)) {
            ctx->total_chunks = (ctx->max_keys + P71_CHUNK_KEYS - 1ULL) / P71_CHUNK_KEYS;
        } else if (ctx->span_fits_u64) {
            ctx->total_chunks = (span64 + P71_CHUNK_KEYS - 1ULL) / P71_CHUNK_KEYS;
        } else {
            ctx->total_chunks = 0ULL; /* > 2^64 keys */
        }
    }

    ctx->cfg_ref     = cfg;
    ctx->random_mode = cfg->random_mode || cfg->middle_out_mode;
    ctx->random_chunk_bits = (cfg->random_chunk_bits >= 16u && cfg->random_chunk_bits <= 40u)
        ? cfg->random_chunk_bits : 22u;
    ctx->base_seed = (cfg->random_seed != 0ULL) ? cfg->random_seed : p71_os_seed64();

    uint32_t n_threads = (cfg->threads > 0u) ? cfg->threads : p71_detect_cpus();
    if (!cfg->random_mode && ctx->total_chunks > 0ULL && (uint64_t)n_threads > ctx->total_chunks) {
        n_threads = (uint32_t)ctx->total_chunks;
    }
    if (n_threads < 1u) n_threads = 1u;
    if (n_threads > 256u) n_threads = 256u;
#if defined(_WIN32)
    n_threads = 1u;
#endif
    ctx->n_threads = n_threads;

    P71_ATOMIC_INIT(&ctx->found, 0);
    P71_ATOMIC_INIT(&ctx->next_chunk, 0ULL);
    P71_ATOMIC_INIT(&ctx->keys_checked, 0ULL);
    ctx->t_start_ms  = p71_now_ms();
    ctx->deadline_ms = (cfg->duration_sec > 0.0) ? (ctx->t_start_ms + cfg->duration_sec * 1000.0) : 0.0;

#if !defined(_WIN32)
    pthread_mutex_init(&ctx->result_mu, NULL);
#endif

    if (n_threads == 1u) {
        p71_worker_arg_t arg = { ctx, 0u };
        p71_cpu_worker(&arg);
    } else {
#if !defined(_WIN32)
        pthread_t *ths = (pthread_t *)malloc((size_t)n_threads * sizeof(pthread_t));
        p71_worker_arg_t *args = (p71_worker_arg_t *)malloc((size_t)n_threads * sizeof(p71_worker_arg_t));
        if (ths && args) {
            for (uint32_t t = 0u; t < n_threads; ++t) {
                args[t].ctx = ctx;
                args[t].tid = t;
                pthread_create(&ths[t], NULL, p71_cpu_worker, &args[t]);
            }
            for (uint32_t t = 0u; t < n_threads; ++t) {
                pthread_join(ths[t], NULL);
            }
        } else {
            ctx->n_threads = 1u;
            p71_worker_arg_t arg = { ctx, 0u };
            p71_cpu_worker(&arg);
        }
        free(ths);
        free(args);
#endif
    }

#if !defined(_WIN32)
    pthread_mutex_destroy(&ctx->result_mu);
#endif

    double elapsed_ms = p71_now_ms() - ctx->t_start_ms;
    uint64_t checked  = (uint64_t)P71_ATOMIC_LOAD(&ctx->keys_checked);

    /* Save sequential checkpoint if configured */
    if (!cfg->random_mode && cfg->checkpoint_path[0] && !ctx->solved) {
        kng_fe256_t next_k = start_key;
        u256_add_u64(&next_k, &start_key, checked);
        p71_checkpoint_save(cfg->checkpoint_path, h160_hex, &next_k, checked);
    }

    out->found         = ctx->solved;
    out->interrupted   = p71_stop_requested() && !ctx->solved;
    out->keys_checked  = checked;
    out->elapsed_ms    = elapsed_ms;
    out->mkeys_per_sec = (elapsed_ms > 0.0) ? ((double)checked / (elapsed_ms * 1000.0)) : 0.0;
    if (ctx->solved) {
        out->privkey = ctx->found_key;
        p71_u256_to_compact_hex(out->privkey_hex, &ctx->found_key);
        p71_privkey_to_wif(out->wif, &ctx->found_key);
        p71_encode_p2pkh_address(out->matched_address, cfg->target_h160);
    }
    free(ctx);
    return true;
}
