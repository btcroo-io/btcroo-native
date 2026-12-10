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

#include <ctype.h>
#include <errno.h>
#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(__aarch64__) && (defined(__ARM_NEON) || defined(__ARM_NEON__))
#  include <arm_neon.h>
#  define P71_HAS_NEON 1
#else
#  define P71_HAS_NEON 0
#endif

#if defined(__aarch64__) && defined(__ARM_FEATURE_SHA2)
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
    kng_fe_zero(out);
    if (shift >= 256u) return;
    uint32_t word_s = shift / 32u;
    uint32_t bit_s  = shift % 32u;
    for (int i = 7; i >= 0; --i) {
        uint32_t dst = (uint32_t)i;
        if (dst < word_s) continue;
        uint32_t src = dst - word_s;
        uint32_t val = a->d[src] << bit_s;
        if (bit_s > 0u && src > 0u) {
            val |= a->d[src - 1u] >> (32u - bit_s);
        }
        out->d[dst] = val;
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
 * Specialized 33-Byte SHA-256 (ARMv8.2-A Hardware SHA2 + Portable C11)
 * ============================================================================ */

static const uint32_t P71_SHA256_K[64] = {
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
    const uint32_t x0 = (uint32_t)(xv[3] >> 32);
    const uint32_t x1 = (uint32_t)(xv[3]);
    const uint32_t x2 = (uint32_t)(xv[2] >> 32);
    const uint32_t x3 = (uint32_t)(xv[2]);
    const uint32_t x4 = (uint32_t)(xv[1] >> 32);
    const uint32_t x5 = (uint32_t)(xv[1]);
    const uint32_t x6 = (uint32_t)(xv[0] >> 32);
    const uint32_t x7 = (uint32_t)(xv[0]);

    const uint32_t w0 = ((0x02u | (y_odd & 1u)) << 24) | (x0 >> 8);
    const uint32_t w1 = (x0 << 24) | (x1 >> 8);
    const uint32_t w2 = (x1 << 24) | (x2 >> 8);
    const uint32_t w3 = (x2 << 24) | (x3 >> 8);
    const uint32_t w4 = (x3 << 24) | (x4 >> 8);
    const uint32_t w5 = (x4 << 24) | (x5 >> 8);
    const uint32_t w6 = (x5 << 24) | (x6 >> 8);
    const uint32_t w7 = (x6 << 24) | (x7 >> 8);
    const uint32_t w8 = (x7 << 24) | 0x00800000u;

#if P71_HAS_ARM_SHA2
    const uint32x4_t iv0 = { 0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au };
    const uint32x4_t iv1 = { 0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u };
    uint32x4_t s0 = iv0;
    uint32x4_t s1 = iv1;
    uint32x4_t m0 = { w0, w1, w2, w3 };
    uint32x4_t m1 = { w4, w5, w6, w7 };
    uint32x4_t m2 = { w8, 0u, 0u, 0u };
    uint32x4_t m3 = { 0u, 0u, 0u, 0x00000108u };
    uint32x4_t t0, t1, sp;

#define P71_SHA2_R4(M_CUR, K_OFF) \
    do { \
        t0 = vaddq_u32((M_CUR), vld1q_u32(P71_SHA256_K + (K_OFF))); \
        sp = s0; \
        s0 = vsha256hq_u32(s0, s1, t0); \
        s1 = vsha256h2q_u32(s1, sp, t0); \
    } while (0)

#define P71_SHA2_R4_UPD(M_A, M_B, M_C, M_D, K_OFF) \
    do { \
        t0 = vaddq_u32((M_A), vld1q_u32(P71_SHA256_K + (K_OFF))); \
        t1 = vsha256su0q_u32((M_A), (M_B)); \
        sp = s0; \
        s0 = vsha256hq_u32(s0, s1, t0); \
        s1 = vsha256h2q_u32(s1, sp, t0); \
        (M_A) = vsha256su1q_u32(t1, (M_C), (M_D)); \
    } while (0)

    P71_SHA2_R4_UPD(m0, m1, m2, m3,  0);
    P71_SHA2_R4_UPD(m1, m2, m3, m0,  4);
    P71_SHA2_R4_UPD(m2, m3, m0, m1,  8);
    P71_SHA2_R4_UPD(m3, m0, m1, m2, 12);

    P71_SHA2_R4_UPD(m0, m1, m2, m3, 16);
    P71_SHA2_R4_UPD(m1, m2, m3, m0, 20);
    P71_SHA2_R4_UPD(m2, m3, m0, m1, 24);
    P71_SHA2_R4_UPD(m3, m0, m1, m2, 28);

    P71_SHA2_R4_UPD(m0, m1, m2, m3, 32);
    P71_SHA2_R4_UPD(m1, m2, m3, m0, 36);
    P71_SHA2_R4_UPD(m2, m3, m0, m1, 40);
    P71_SHA2_R4_UPD(m3, m0, m1, m2, 44);

    P71_SHA2_R4(m0, 48);
    P71_SHA2_R4(m1, 52);
    P71_SHA2_R4(m2, 56);
    P71_SHA2_R4(m3, 60);

#undef P71_SHA2_R4
#undef P71_SHA2_R4_UPD

    s0 = vaddq_u32(s0, iv0);
    s1 = vaddq_u32(s1, iv1);
    /* Byte-swap each 32-bit BE SHA-256 word to LE word for RIPEMD-160 */
    s0 = vreinterpretq_u32_u8(vrev32q_u8(vreinterpretq_u8_u32(s0)));
    s1 = vreinterpretq_u32_u8(vrev32q_u8(vreinterpretq_u8_u32(s1)));
    vst1q_u32(out_le,      s0);
    vst1q_u32(out_le + 4u, s1);
#else
    uint32_t w[64];
    w[0] = w0; w[1] = w1; w[2] = w2; w[3] = w3;
    w[4] = w4; w[5] = w5; w[6] = w6; w[7] = w7;
    w[8] = w8;
    w[9] = 0u; w[10] = 0u; w[11] = 0u; w[12] = 0u; w[13] = 0u; w[14] = 0u;
    w[15] = 0x00000108u;
    for (int i = 16; i < 64; ++i) {
        uint32_t w15 = w[i - 15];
        uint32_t w2v = w[i - 2];
        uint32_t s0  = p71_rotr32(w15, 7u) ^ p71_rotr32(w15, 18u) ^ (w15 >> 3);
        uint32_t s1  = p71_rotr32(w2v, 17u) ^ p71_rotr32(w2v, 19u) ^ (w2v >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = 0x6a09e667u, b = 0xbb67ae85u, c = 0x3c6ef372u, d = 0xa54ff53au;
    uint32_t e = 0x510e527fu, f = 0x9b05688cu, g = 0x1f83d9abu, h = 0x5be0cd19u;
    for (int i = 0; i < 64; ++i) {
        uint32_t S1 = p71_rotr32(e, 6u) ^ p71_rotr32(e, 11u) ^ p71_rotr32(e, 25u);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t t1 = h + S1 + ch + P71_SHA256_K[i] + w[i];
        uint32_t S0 = p71_rotr32(a, 2u) ^ p71_rotr32(a, 13u) ^ p71_rotr32(a, 22u);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t t2 = S0 + maj;
        h = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }
    out_le[0] = p71_bswap32(0x6a09e667u + a);
    out_le[1] = p71_bswap32(0xbb67ae85u + b);
    out_le[2] = p71_bswap32(0x3c6ef372u + c);
    out_le[3] = p71_bswap32(0xa54ff53au + d);
    out_le[4] = p71_bswap32(0x510e527fu + e);
    out_le[5] = p71_bswap32(0x9b05688cu + f);
    out_le[6] = p71_bswap32(0x1f83d9abu + g);
    out_le[7] = p71_bswap32(0x5be0cd19u + h);
#endif
}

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

#if P71_HAS_NEON
/* 4-way NEON SIMD RIPEMD-160 over 4 independent 32-byte SHA-256 digests!
 * Zero-word elimination for X[9..13] and X[15], plus single-instruction UMAXV
 * fast-reject on out[0] == target_w0 (rejects 99.9999999% before computing out[1..4]). */
#define P71_VROTL32(v, s) vsriq_n_u32(vshlq_n_u32((v), (s)), (v), 32 - (s))

#define P71_NEON_F0(x, y, z) veorq_u32(veorq_u32((x), (y)), (z))
#define P71_NEON_F1(x, y, z) vbslq_u32((x), (y), (z))
#define P71_NEON_F2(x, y, z) veorq_u32(vornq_u32((x), (y)), (z))
#define P71_NEON_F3(x, y, z) vbslq_u32((z), (x), (y))
#define P71_NEON_F4(x, y, z) veorq_u32((x), vornq_u32((y), (z)))

/* Compile-time specialized round: omits zero words (idx 9..13, 15) & adds K+const */
#define P71_RMD_STEP_L(F, a, b, c, d, e, x_expr, k_vec, s) \
    do { \
        uint32x4_t _t = vaddq_u32(vaddq_u32((a), F((b), (c), (d))), (x_expr)); \
        _t = vaddq_u32(_t, (k_vec)); \
        _t = vaddq_u32(P71_VROTL32(_t, (s)), (e)); \
        (a) = (e); (e) = (d); (d) = P71_VROTL32((c), 10); (c) = (b); (b) = _t; \
    } while (0)

#define P71_RMD_STEP_L_Z(F, a, b, c, d, e, k_vec, s) \
    do { \
        uint32x4_t _t = vaddq_u32(vaddq_u32((a), F((b), (c), (d))), (k_vec)); \
        _t = vaddq_u32(P71_VROTL32(_t, (s)), (e)); \
        (a) = (e); (e) = (d); (d) = P71_VROTL32((c), 10); (c) = (b); (b) = _t; \
    } while (0)

#define P71_RMD_STEP_L_K0(F, a, b, c, d, e, x_expr, s) \
    do { \
        uint32x4_t _t = vaddq_u32(vaddq_u32((a), F((b), (c), (d))), (x_expr)); \
        _t = vaddq_u32(P71_VROTL32(_t, (s)), (e)); \
        (a) = (e); (e) = (d); (d) = P71_VROTL32((c), 10); (c) = (b); (b) = _t; \
    } while (0)

#define P71_RMD_STEP_L_Z_K0(F, a, b, c, d, e, s) \
    do { \
        uint32x4_t _t = vaddq_u32((a), F((b), (c), (d))); \
        _t = vaddq_u32(P71_VROTL32(_t, (s)), (e)); \
        (a) = (e); (e) = (d); (d) = P71_VROTL32((c), 10); (c) = (b); (b) = _t; \
    } while (0)

/* Returns 4-bit lane mask of any full 160-bit match against target_w[0..4]. */
static inline uint32_t p71_ripemd160_x4_match(
    const uint32_t s0[8],
    const uint32_t s1[8],
    const uint32_t s2[8],
    const uint32_t s3[8],
    const uint32_t target_w[5]
) {
    /* Transpose 4x8 -> 8 x uint32x4_t */
    uint32x4_t x0 = { s0[0], s1[0], s2[0], s3[0] };
    uint32x4_t x1 = { s0[1], s1[1], s2[1], s3[1] };
    uint32x4_t x2 = { s0[2], s1[2], s2[2], s3[2] };
    uint32x4_t x3 = { s0[3], s1[3], s2[3], s3[3] };
    uint32x4_t x4 = { s0[4], s1[4], s2[4], s3[4] };
    uint32x4_t x5 = { s0[5], s1[5], s2[5], s3[5] };
    uint32x4_t x6 = { s0[6], s1[6], s2[6], s3[6] };
    uint32x4_t x7 = { s0[7], s1[7], s2[7], s3[7] };

    uint32x4_t al = vdupq_n_u32(0x67452301u);
    uint32x4_t bl = vdupq_n_u32(0xefcdab89u);
    uint32x4_t cl = vdupq_n_u32(0x98badcfeu);
    uint32x4_t dl = vdupq_n_u32(0x10325476u);
    uint32x4_t el = vdupq_n_u32(0xc3d2e1f0u);

    uint32x4_t ar = al, br = bl, cr = cl, dr = dl, er = el;

    /* ---- Left line (80 rounds, constants folded for X[8]=0x80, X[14]=256, X[9..13,15]=0) ---- */
    /* Round 0 (KL = 0x00000000) */
    P71_RMD_STEP_L_K0(P71_NEON_F0, al, bl, cl, dl, el, x0, 11);
    P71_RMD_STEP_L_K0(P71_NEON_F0, al, bl, cl, dl, el, x1, 14);
    P71_RMD_STEP_L_K0(P71_NEON_F0, al, bl, cl, dl, el, x2, 15);
    P71_RMD_STEP_L_K0(P71_NEON_F0, al, bl, cl, dl, el, x3, 12);
    P71_RMD_STEP_L_K0(P71_NEON_F0, al, bl, cl, dl, el, x4,  5);
    P71_RMD_STEP_L_K0(P71_NEON_F0, al, bl, cl, dl, el, x5,  8);
    P71_RMD_STEP_L_K0(P71_NEON_F0, al, bl, cl, dl, el, x6,  7);
    P71_RMD_STEP_L_K0(P71_NEON_F0, al, bl, cl, dl, el, x7,  9);
    P71_RMD_STEP_L_Z (P71_NEON_F0, al, bl, cl, dl, el, vdupq_n_u32(0x00000080u), 11); /* X[8] */
    P71_RMD_STEP_L_Z_K0(P71_NEON_F0, al, bl, cl, dl, el, 13); /* X[9]=0 */
    P71_RMD_STEP_L_Z_K0(P71_NEON_F0, al, bl, cl, dl, el, 14); /* X[10]=0 */
    P71_RMD_STEP_L_Z_K0(P71_NEON_F0, al, bl, cl, dl, el, 15); /* X[11]=0 */
    P71_RMD_STEP_L_Z_K0(P71_NEON_F0, al, bl, cl, dl, el,  6); /* X[12]=0 */
    P71_RMD_STEP_L_Z_K0(P71_NEON_F0, al, bl, cl, dl, el,  7); /* X[13]=0 */
    P71_RMD_STEP_L_Z (P71_NEON_F0, al, bl, cl, dl, el, vdupq_n_u32(256u), 9); /* X[14] */
    P71_RMD_STEP_L_Z_K0(P71_NEON_F0, al, bl, cl, dl, el,  8); /* X[15]=0 */

    /* Round 1 (KL = 0x5a827999) */
    {
        const uint32x4_t k = vdupq_n_u32(0x5a827999u);
        P71_RMD_STEP_L  (P71_NEON_F1, al, bl, cl, dl, el, x7, k,  7);
        P71_RMD_STEP_L  (P71_NEON_F1, al, bl, cl, dl, el, x4, k,  6);
        P71_RMD_STEP_L_Z(P71_NEON_F1, al, bl, cl, dl, el, k,  8); /* 13 */
        P71_RMD_STEP_L  (P71_NEON_F1, al, bl, cl, dl, el, x1, k, 13);
        P71_RMD_STEP_L_Z(P71_NEON_F1, al, bl, cl, dl, el, k, 11); /* 10 */
        P71_RMD_STEP_L  (P71_NEON_F1, al, bl, cl, dl, el, x6, k,  9);
        P71_RMD_STEP_L_Z(P71_NEON_F1, al, bl, cl, dl, el, k,  7); /* 15 */
        P71_RMD_STEP_L  (P71_NEON_F1, al, bl, cl, dl, el, x3, k, 15);
        P71_RMD_STEP_L_Z(P71_NEON_F1, al, bl, cl, dl, el, k,  7); /* 12 */
        P71_RMD_STEP_L  (P71_NEON_F1, al, bl, cl, dl, el, x0, k, 12);
        P71_RMD_STEP_L_Z(P71_NEON_F1, al, bl, cl, dl, el, k, 15); /* 9 */
        P71_RMD_STEP_L  (P71_NEON_F1, al, bl, cl, dl, el, x5, k,  9);
        P71_RMD_STEP_L  (P71_NEON_F1, al, bl, cl, dl, el, x2, k, 11);
        P71_RMD_STEP_L_Z(P71_NEON_F1, al, bl, cl, dl, el, vdupq_n_u32(0x5a827999u + 256u), 7); /* 14 */
        P71_RMD_STEP_L_Z(P71_NEON_F1, al, bl, cl, dl, el, k, 13); /* 11 */
        P71_RMD_STEP_L_Z(P71_NEON_F1, al, bl, cl, dl, el, vdupq_n_u32(0x5a827999u + 0x80u), 12); /* 8 */
    }
    /* Round 2 (KL = 0x6ed9eba1) */
    {
        const uint32x4_t k = vdupq_n_u32(0x6ed9eba1u);
        P71_RMD_STEP_L  (P71_NEON_F2, al, bl, cl, dl, el, x3, k, 11);
        P71_RMD_STEP_L_Z(P71_NEON_F2, al, bl, cl, dl, el, k, 13); /* 10 */
        P71_RMD_STEP_L_Z(P71_NEON_F2, al, bl, cl, dl, el, vdupq_n_u32(0x6ed9eba1u + 256u), 6); /* 14 */
        P71_RMD_STEP_L  (P71_NEON_F2, al, bl, cl, dl, el, x4, k,  7);
        P71_RMD_STEP_L_Z(P71_NEON_F2, al, bl, cl, dl, el, k, 14); /* 9 */
        P71_RMD_STEP_L_Z(P71_NEON_F2, al, bl, cl, dl, el, k,  9); /* 15 */
        P71_RMD_STEP_L_Z(P71_NEON_F2, al, bl, cl, dl, el, vdupq_n_u32(0x6ed9eba1u + 0x80u), 13); /* 8 */
        P71_RMD_STEP_L  (P71_NEON_F2, al, bl, cl, dl, el, x1, k, 15);
        P71_RMD_STEP_L  (P71_NEON_F2, al, bl, cl, dl, el, x2, k, 14);
        P71_RMD_STEP_L  (P71_NEON_F2, al, bl, cl, dl, el, x7, k,  8);
        P71_RMD_STEP_L  (P71_NEON_F2, al, bl, cl, dl, el, x0, k, 13);
        P71_RMD_STEP_L  (P71_NEON_F2, al, bl, cl, dl, el, x6, k,  6);
        P71_RMD_STEP_L_Z(P71_NEON_F2, al, bl, cl, dl, el, k,  5); /* 13 */
        P71_RMD_STEP_L_Z(P71_NEON_F2, al, bl, cl, dl, el, k, 12); /* 11 */
        P71_RMD_STEP_L  (P71_NEON_F2, al, bl, cl, dl, el, x5, k,  7);
        P71_RMD_STEP_L_Z(P71_NEON_F2, al, bl, cl, dl, el, k,  5); /* 12 */
    }
    /* Round 3 (KL = 0x8f1bbcdc) */
    {
        const uint32x4_t k = vdupq_n_u32(0x8f1bbcdcu);
        P71_RMD_STEP_L  (P71_NEON_F3, al, bl, cl, dl, el, x1, k, 11);
        P71_RMD_STEP_L_Z(P71_NEON_F3, al, bl, cl, dl, el, k, 12); /* 9 */
        P71_RMD_STEP_L_Z(P71_NEON_F3, al, bl, cl, dl, el, k, 14); /* 11 */
        P71_RMD_STEP_L_Z(P71_NEON_F3, al, bl, cl, dl, el, k, 15); /* 10 */
        P71_RMD_STEP_L  (P71_NEON_F3, al, bl, cl, dl, el, x0, k, 14);
        P71_RMD_STEP_L_Z(P71_NEON_F3, al, bl, cl, dl, el, vdupq_n_u32(0x8f1bbcdcu + 0x80u), 15); /* 8 */
        P71_RMD_STEP_L_Z(P71_NEON_F3, al, bl, cl, dl, el, k,  9); /* 12 */
        P71_RMD_STEP_L  (P71_NEON_F3, al, bl, cl, dl, el, x4, k,  8);
        P71_RMD_STEP_L_Z(P71_NEON_F3, al, bl, cl, dl, el, k,  9); /* 13 */
        P71_RMD_STEP_L  (P71_NEON_F3, al, bl, cl, dl, el, x3, k, 14);
        P71_RMD_STEP_L  (P71_NEON_F3, al, bl, cl, dl, el, x7, k,  5);
        P71_RMD_STEP_L_Z(P71_NEON_F3, al, bl, cl, dl, el, k,  6); /* 15 */
        P71_RMD_STEP_L_Z(P71_NEON_F3, al, bl, cl, dl, el, vdupq_n_u32(0x8f1bbcdcu + 256u), 8); /* 14 */
        P71_RMD_STEP_L  (P71_NEON_F3, al, bl, cl, dl, el, x5, k,  6);
        P71_RMD_STEP_L  (P71_NEON_F3, al, bl, cl, dl, el, x6, k,  5);
        P71_RMD_STEP_L  (P71_NEON_F3, al, bl, cl, dl, el, x2, k, 12);
    }
    /* Round 4 (KL = 0xa953fd4e) */
    {
        const uint32x4_t k = vdupq_n_u32(0xa953fd4eu);
        P71_RMD_STEP_L  (P71_NEON_F4, al, bl, cl, dl, el, x4, k,  9);
        P71_RMD_STEP_L  (P71_NEON_F4, al, bl, cl, dl, el, x0, k, 15);
        P71_RMD_STEP_L  (P71_NEON_F4, al, bl, cl, dl, el, x5, k,  5);
        P71_RMD_STEP_L_Z(P71_NEON_F4, al, bl, cl, dl, el, k, 11); /* 9 */
        P71_RMD_STEP_L  (P71_NEON_F4, al, bl, cl, dl, el, x7, k,  6);
        P71_RMD_STEP_L_Z(P71_NEON_F4, al, bl, cl, dl, el, k,  8); /* 12 */
        P71_RMD_STEP_L  (P71_NEON_F4, al, bl, cl, dl, el, x2, k, 13);
        P71_RMD_STEP_L_Z(P71_NEON_F4, al, bl, cl, dl, el, k, 12); /* 10 */
        P71_RMD_STEP_L_Z(P71_NEON_F4, al, bl, cl, dl, el, vdupq_n_u32(0xa953fd4eu + 256u), 5); /* 14 */
        P71_RMD_STEP_L  (P71_NEON_F4, al, bl, cl, dl, el, x1, k, 12);
        P71_RMD_STEP_L  (P71_NEON_F4, al, bl, cl, dl, el, x3, k, 13);
        P71_RMD_STEP_L_Z(P71_NEON_F4, al, bl, cl, dl, el, vdupq_n_u32(0xa953fd4eu + 0x80u), 14); /* 8 */
        P71_RMD_STEP_L_Z(P71_NEON_F4, al, bl, cl, dl, el, k, 11); /* 11 */
        P71_RMD_STEP_L  (P71_NEON_F4, al, bl, cl, dl, el, x6, k,  8);
        P71_RMD_STEP_L_Z(P71_NEON_F4, al, bl, cl, dl, el, k,  5); /* 15 */
        P71_RMD_STEP_L_Z(P71_NEON_F4, al, bl, cl, dl, el, k,  6); /* 13 */
    }

    /* ---- Right line (80 rounds) ---- */
    /* Round 0 (KR = 0x50a28be6) */
    {
        const uint32x4_t k = vdupq_n_u32(0x50a28be6u);
        P71_RMD_STEP_L  (P71_NEON_F4, ar, br, cr, dr, er, x5, k,  8);
        P71_RMD_STEP_L_Z(P71_NEON_F4, ar, br, cr, dr, er, vdupq_n_u32(0x50a28be6u + 256u), 9); /* 14 */
        P71_RMD_STEP_L  (P71_NEON_F4, ar, br, cr, dr, er, x7, k,  9);
        P71_RMD_STEP_L  (P71_NEON_F4, ar, br, cr, dr, er, x0, k, 11);
        P71_RMD_STEP_L_Z(P71_NEON_F4, ar, br, cr, dr, er, k, 13); /* 9 */
        P71_RMD_STEP_L  (P71_NEON_F4, ar, br, cr, dr, er, x2, k, 15);
        P71_RMD_STEP_L_Z(P71_NEON_F4, ar, br, cr, dr, er, k, 15); /* 11 */
        P71_RMD_STEP_L  (P71_NEON_F4, ar, br, cr, dr, er, x4, k,  5);
        P71_RMD_STEP_L_Z(P71_NEON_F4, ar, br, cr, dr, er, k,  7); /* 13 */
        P71_RMD_STEP_L  (P71_NEON_F4, ar, br, cr, dr, er, x6, k,  7);
        P71_RMD_STEP_L_Z(P71_NEON_F4, ar, br, cr, dr, er, k,  8); /* 15 */
        P71_RMD_STEP_L_Z(P71_NEON_F4, ar, br, cr, dr, er, vdupq_n_u32(0x50a28be6u + 0x80u), 11); /* 8 */
        P71_RMD_STEP_L  (P71_NEON_F4, ar, br, cr, dr, er, x1, k, 14);
        P71_RMD_STEP_L_Z(P71_NEON_F4, ar, br, cr, dr, er, k, 14); /* 10 */
        P71_RMD_STEP_L  (P71_NEON_F4, ar, br, cr, dr, er, x3, k, 12);
        P71_RMD_STEP_L_Z(P71_NEON_F4, ar, br, cr, dr, er, k,  6); /* 12 */
    }
    /* Round 1 (KR = 0x5c4dd124) */
    {
        const uint32x4_t k = vdupq_n_u32(0x5c4dd124u);
        P71_RMD_STEP_L  (P71_NEON_F3, ar, br, cr, dr, er, x6, k,  9);
        P71_RMD_STEP_L_Z(P71_NEON_F3, ar, br, cr, dr, er, k, 13); /* 11 */
        P71_RMD_STEP_L  (P71_NEON_F3, ar, br, cr, dr, er, x3, k, 15);
        P71_RMD_STEP_L  (P71_NEON_F3, ar, br, cr, dr, er, x7, k,  7);
        P71_RMD_STEP_L  (P71_NEON_F3, ar, br, cr, dr, er, x0, k, 12);
        P71_RMD_STEP_L_Z(P71_NEON_F3, ar, br, cr, dr, er, k,  8); /* 13 */
        P71_RMD_STEP_L  (P71_NEON_F3, ar, br, cr, dr, er, x5, k,  9);
        P71_RMD_STEP_L_Z(P71_NEON_F3, ar, br, cr, dr, er, k, 11); /* 10 */
        P71_RMD_STEP_L_Z(P71_NEON_F3, ar, br, cr, dr, er, vdupq_n_u32(0x5c4dd124u + 256u), 7); /* 14 */
        P71_RMD_STEP_L_Z(P71_NEON_F3, ar, br, cr, dr, er, k,  7); /* 15 */
        P71_RMD_STEP_L_Z(P71_NEON_F3, ar, br, cr, dr, er, vdupq_n_u32(0x5c4dd124u + 0x80u), 12); /* 8 */
        P71_RMD_STEP_L_Z(P71_NEON_F3, ar, br, cr, dr, er, k,  7); /* 12 */
        P71_RMD_STEP_L  (P71_NEON_F3, ar, br, cr, dr, er, x4, k,  6);
        P71_RMD_STEP_L_Z(P71_NEON_F3, ar, br, cr, dr, er, k, 15); /* 9 */
        P71_RMD_STEP_L  (P71_NEON_F3, ar, br, cr, dr, er, x1, k, 13);
        P71_RMD_STEP_L  (P71_NEON_F3, ar, br, cr, dr, er, x2, k, 11);
    }
    /* Round 2 (KR = 0x6d703ef3) */
    {
        const uint32x4_t k = vdupq_n_u32(0x6d703ef3u);
        P71_RMD_STEP_L_Z(P71_NEON_F2, ar, br, cr, dr, er, k,  9); /* 15 */
        P71_RMD_STEP_L  (P71_NEON_F2, ar, br, cr, dr, er, x5, k,  7);
        P71_RMD_STEP_L  (P71_NEON_F2, ar, br, cr, dr, er, x1, k, 15);
        P71_RMD_STEP_L  (P71_NEON_F2, ar, br, cr, dr, er, x3, k, 11);
        P71_RMD_STEP_L  (P71_NEON_F2, ar, br, cr, dr, er, x7, k,  8);
        P71_RMD_STEP_L_Z(P71_NEON_F2, ar, br, cr, dr, er, vdupq_n_u32(0x6d703ef3u + 256u), 6); /* 14 */
        P71_RMD_STEP_L  (P71_NEON_F2, ar, br, cr, dr, er, x6, k,  6);
        P71_RMD_STEP_L_Z(P71_NEON_F2, ar, br, cr, dr, er, k, 14); /* 9 */
        P71_RMD_STEP_L_Z(P71_NEON_F2, ar, br, cr, dr, er, k, 12); /* 11 */
        P71_RMD_STEP_L_Z(P71_NEON_F2, ar, br, cr, dr, er, vdupq_n_u32(0x6d703ef3u + 0x80u), 13); /* 8 */
        P71_RMD_STEP_L_Z(P71_NEON_F2, ar, br, cr, dr, er, k,  5); /* 12 */
        P71_RMD_STEP_L  (P71_NEON_F2, ar, br, cr, dr, er, x2, k, 14);
        P71_RMD_STEP_L_Z(P71_NEON_F2, ar, br, cr, dr, er, k, 13); /* 10 */
        P71_RMD_STEP_L  (P71_NEON_F2, ar, br, cr, dr, er, x0, k, 13);
        P71_RMD_STEP_L  (P71_NEON_F2, ar, br, cr, dr, er, x4, k,  7);
        P71_RMD_STEP_L_Z(P71_NEON_F2, ar, br, cr, dr, er, k,  5); /* 13 */
    }
    /* Round 3 (KR = 0x7a6d76e9) */
    {
        const uint32x4_t k = vdupq_n_u32(0x7a6d76e9u);
        P71_RMD_STEP_L_Z(P71_NEON_F1, ar, br, cr, dr, er, vdupq_n_u32(0x7a6d76e9u + 0x80u), 15); /* 8 */
        P71_RMD_STEP_L  (P71_NEON_F1, ar, br, cr, dr, er, x6, k,  5);
        P71_RMD_STEP_L  (P71_NEON_F1, ar, br, cr, dr, er, x4, k,  8);
        P71_RMD_STEP_L  (P71_NEON_F1, ar, br, cr, dr, er, x1, k, 11);
        P71_RMD_STEP_L  (P71_NEON_F1, ar, br, cr, dr, er, x3, k, 14);
        P71_RMD_STEP_L_Z(P71_NEON_F1, ar, br, cr, dr, er, k, 14); /* 11 */
        P71_RMD_STEP_L_Z(P71_NEON_F1, ar, br, cr, dr, er, k,  6); /* 15 */
        P71_RMD_STEP_L  (P71_NEON_F1, ar, br, cr, dr, er, x0, k, 14);
        P71_RMD_STEP_L  (P71_NEON_F1, ar, br, cr, dr, er, x5, k,  6);
        P71_RMD_STEP_L_Z(P71_NEON_F1, ar, br, cr, dr, er, k,  9); /* 12 */
        P71_RMD_STEP_L  (P71_NEON_F1, ar, br, cr, dr, er, x2, k, 12);
        P71_RMD_STEP_L_Z(P71_NEON_F1, ar, br, cr, dr, er, k,  9); /* 13 */
        P71_RMD_STEP_L_Z(P71_NEON_F1, ar, br, cr, dr, er, k, 12); /* 9 */
        P71_RMD_STEP_L  (P71_NEON_F1, ar, br, cr, dr, er, x7, k,  5);
        P71_RMD_STEP_L_Z(P71_NEON_F1, ar, br, cr, dr, er, k, 15); /* 10 */
        P71_RMD_STEP_L_Z(P71_NEON_F1, ar, br, cr, dr, er, vdupq_n_u32(0x7a6d76e9u + 256u), 8); /* 14 */
    }
    /* Round 4 (KR = 0x00000000) */
    P71_RMD_STEP_L_Z_K0(P71_NEON_F0, ar, br, cr, dr, er,  8); /* 12 */
    P71_RMD_STEP_L_Z_K0(P71_NEON_F0, ar, br, cr, dr, er,  5); /* 15 */
    P71_RMD_STEP_L_Z_K0(P71_NEON_F0, ar, br, cr, dr, er, 12); /* 10 */
    P71_RMD_STEP_L_K0  (P71_NEON_F0, ar, br, cr, dr, er, x4,  9);
    P71_RMD_STEP_L_K0  (P71_NEON_F0, ar, br, cr, dr, er, x1, 12);
    P71_RMD_STEP_L_K0  (P71_NEON_F0, ar, br, cr, dr, er, x5,  5);
    P71_RMD_STEP_L_Z   (P71_NEON_F0, ar, br, cr, dr, er, vdupq_n_u32(0x00000080u), 14); /* 8 */
    P71_RMD_STEP_L_K0  (P71_NEON_F0, ar, br, cr, dr, er, x7,  6);
    P71_RMD_STEP_L_K0  (P71_NEON_F0, ar, br, cr, dr, er, x6,  8);
    P71_RMD_STEP_L_K0  (P71_NEON_F0, ar, br, cr, dr, er, x2, 13);
    P71_RMD_STEP_L_Z_K0(P71_NEON_F0, ar, br, cr, dr, er,  6); /* 13 */
    P71_RMD_STEP_L_Z   (P71_NEON_F0, ar, br, cr, dr, er, vdupq_n_u32(256u), 5); /* 14 */
    P71_RMD_STEP_L_K0  (P71_NEON_F0, ar, br, cr, dr, er, x0, 15);
    P71_RMD_STEP_L_K0  (P71_NEON_F0, ar, br, cr, dr, er, x3, 13);
    P71_RMD_STEP_L_Z_K0(P71_NEON_F0, ar, br, cr, dr, er, 11); /* 9 */
    P71_RMD_STEP_L_Z_K0(P71_NEON_F0, ar, br, cr, dr, er, 11); /* 11 */

    /* Fast-reject on out[0] = 0xefcdab89 + cl + dr */
    uint32x4_t o0 = vaddq_u32(vaddq_u32(vdupq_n_u32(0xefcdab89u), cl), dr);
    uint32x4_t m0 = vceqq_u32(o0, vdupq_n_u32(target_w[0]));
    if (__builtin_expect(vmaxvq_u32(m0) == 0u, 1)) {
        return 0u;
    }

    uint32x4_t o1 = vaddq_u32(vaddq_u32(vdupq_n_u32(0x98badcfeu), dl), er);
    uint32x4_t o2 = vaddq_u32(vaddq_u32(vdupq_n_u32(0x10325476u), el), ar);
    uint32x4_t o3 = vaddq_u32(vaddq_u32(vdupq_n_u32(0xc3d2e1f0u), al), br);
    uint32x4_t o4 = vaddq_u32(vaddq_u32(vdupq_n_u32(0x67452301u), bl), cr);
    uint32x4_t m = vandq_u32(m0, vceqq_u32(o1, vdupq_n_u32(target_w[1])));
    m = vandq_u32(m, vceqq_u32(o2, vdupq_n_u32(target_w[2])));
    m = vandq_u32(m, vceqq_u32(o3, vdupq_n_u32(target_w[3])));
    m = vandq_u32(m, vceqq_u32(o4, vdupq_n_u32(target_w[4])));
    uint32_t lanes[4];
    vst1q_u32(lanes, m);
    uint32_t mask = 0u;
    for (uint32_t i = 0u; i < 4u; ++i) {
        if (lanes[i] != 0u) mask |= (1u << i);
    }
    return mask;
}
#undef P71_VROTL32
#undef P71_NEON_F0
#undef P71_NEON_F1
#undef P71_NEON_F2
#undef P71_NEON_F3
#undef P71_NEON_F4
#undef P71_RMD_STEP_L
#undef P71_RMD_STEP_L_Z
#undef P71_RMD_STEP_L_K0
#undef P71_RMD_STEP_L_Z_K0
#endif /* P71_HAS_NEON */

/* ============================================================================
 * Autoresearch-Tuned 4x64 secp256k1 Field Arithmetic (ARM64 Asm + SafeGCD62)
 * ============================================================================ */

#define P71_SECP_C64 0x1000003D1ULL

typedef struct { uint64_t v[4]; } p71_fe64_t;
typedef struct { p71_fe64_t x, y; uint8_t inf; } p71_aff64_t;
typedef struct { p71_fe64_t x, y, z; uint8_t inf; } p71_jac64_t;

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
typedef unsigned __int128 p71_u128_t;
typedef __int128          p71_s128_t;

static inline p71_fe64_t fe64_norm(p71_fe64_t r) {
#if defined(__aarch64__) && (defined(__clang__) || defined(__GNUC__))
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
#if defined(__aarch64__) && (defined(__clang__) || defined(__GNUC__))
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
#if defined(__aarch64__) && (defined(__clang__) || defined(__GNUC__))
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

#if defined(__aarch64__) && (defined(__clang__) || defined(__GNUC__))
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
#else
static inline p71_fe64_t fe64_reduce512(const uint64_t t[8]) {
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
    return fe64_norm(out);
}

static inline p71_fe64_t fe64_mul(p71_fe64_t a, p71_fe64_t b) {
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
    return fe64_reduce512(t);
}

static inline p71_fe64_t fe64_mul_nr(p71_fe64_t a, p71_fe64_t b) {
    return fe64_mul(a, b);
}

static inline p71_fe64_t fe64_sqr(p71_fe64_t a) {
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
    return fe64_reduce512(t);
}
#endif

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

static p71_fe64_t fe64_inv(p71_fe64_t a) {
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
static p71_fe64_t fe64_inv(p71_fe64_t a) {
    kng_fe256_t ka, kr; fe64_to_fe256(&ka, a); kng_fe_inv(&kr, &ka); return fe64_from_fe256(&kr);
}
#endif

/* 4-way ILP Montgomery batch inversion (supports out == pref aliasing) */
static inline void fe64_batch_inv_inplace(p71_fe64_t *out, const p71_fe64_t *in, size_t n, bool has_zeros) {
    if (n == 0u) return;
    if (!has_zeros) {
        if (n < 8u) {
            p71_fe64_t acc = in[0];
            out[0] = fe64_one();
            for (size_t i = 1u; i < n; ++i) {
                out[i] = acc;
                acc = fe64_mul_nr(acc, in[i]);
            }
            p71_fe64_t inv_acc = fe64_inv(acc);
            for (size_t i = n - 1u; i > 0u; --i) {
                out[i] = fe64_mul_nr(inv_acc, out[i]);
                inv_acc = fe64_mul_nr(inv_acc, in[i]);
            }
            out[0] = inv_acc;
            return;
        }
        const size_t m = n & ~(size_t)3u;
        p71_fe64_t acc0 = in[0], acc1 = in[1], acc2 = in[2], acc3 = in[3];
        out[0] = fe64_one(); out[1] = fe64_one(); out[2] = fe64_one(); out[3] = fe64_one();
        for (size_t i = 4u; i < m; i += 4u) {
            out[i]      = acc0; acc0 = fe64_mul_nr(acc0, in[i]);
            out[i + 1u] = acc1; acc1 = fe64_mul_nr(acc1, in[i + 1u]);
            out[i + 2u] = acc2; acc2 = fe64_mul_nr(acc2, in[i + 2u]);
            out[i + 3u] = acc3; acc3 = fe64_mul_nr(acc3, in[i + 3u]);
        }
        for (size_t i = m; i < n; ++i) {
            out[i] = acc0;
            acc0 = fe64_mul_nr(acc0, in[i]);
        }
        p71_fe64_t p01 = fe64_mul_nr(acc0, acc1);
        p71_fe64_t p23 = fe64_mul_nr(acc2, acc3);
        p71_fe64_t tot = fe64_mul_nr(p01, p23);
        p71_fe64_t inv_tot = fe64_inv(tot);
        p71_fe64_t inv_01 = fe64_mul_nr(inv_tot, p23);
        p71_fe64_t inv_23 = fe64_mul_nr(inv_tot, p01);
        p71_fe64_t inv0 = fe64_mul_nr(inv_01, acc1);
        p71_fe64_t inv1 = fe64_mul_nr(inv_01, acc0);
        p71_fe64_t inv2 = fe64_mul_nr(inv_23, acc3);
        p71_fe64_t inv3 = fe64_mul_nr(inv_23, acc2);
        for (size_t i = n; i > m; --i) {
            size_t idx = i - 1u;
            out[idx] = fe64_mul_nr(inv0, out[idx]);
            inv0 = fe64_mul_nr(inv0, in[idx]);
        }
        for (size_t i = m; i > 4u; i -= 4u) {
            size_t k = i - 4u;
            out[k]      = fe64_mul_nr(inv0, out[k]);      inv0 = fe64_mul_nr(inv0, in[k]);
            out[k + 1u] = fe64_mul_nr(inv1, out[k + 1u]); inv1 = fe64_mul_nr(inv1, in[k + 1u]);
            out[k + 2u] = fe64_mul_nr(inv2, out[k + 2u]); inv2 = fe64_mul_nr(inv2, in[k + 2u]);
            out[k + 3u] = fe64_mul_nr(inv3, out[k + 3u]); inv3 = fe64_mul_nr(inv3, in[k + 3u]);
        }
        out[0] = inv0; out[1] = inv1; out[2] = inv2; out[3] = inv3;
        return;
    }

    p71_fe64_t acc = fe64_one();
    size_t first_nz = (size_t)-1;
    for (size_t i = 0u; i < n; ++i) {
        out[i] = acc;
        if (!fe64_is_zero(in[i])) {
            if (first_nz == (size_t)-1) { acc = in[i]; first_nz = i; }
            else { acc = fe64_mul_nr(acc, in[i]); }
        }
    }
    if (first_nz == (size_t)-1) {
        for (size_t i = 0u; i < n; ++i) out[i] = fe64_zero();
        return;
    }
    p71_fe64_t inv_acc = fe64_inv(acc);
    for (size_t k = n; k > 0u; --k) {
        size_t i = k - 1u;
        if (fe64_is_zero(in[i])) {
            out[i] = fe64_zero();
        } else if (i == first_nz) {
            out[i] = inv_acc;
        } else {
            out[i] = fe64_mul_nr(inv_acc, out[i]);
            inv_acc = fe64_mul_nr(inv_acc, in[i]);
        }
    }
}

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

static p71_aff64_t aff64_scalar_mul_u256(const kng_fe256_t *k, const kng_affine_t *G) {
    kng_affine_t pt;
    kng_scalar_mul_u256(&pt, k, G);
    return aff64_from_kng(&pt);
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

    /* Optional edge trimming (--skip-start-pct / --skip-end-pct / --trim-edges) */
    if (cfg->skip_start_pct != 0.0 || cfg->skip_end_pct != 0.0) {
        if (!(cfg->skip_start_pct >= 0.0 && cfg->skip_start_pct < 100.0) ||
            !(cfg->skip_end_pct   >= 0.0 && cfg->skip_end_pct   < 100.0) ||
            !(cfg->skip_start_pct + cfg->skip_end_pct < 100.0)) {
            if (err && err_cap) {
                snprintf(err, err_cap,
                         "invalid edge trim: skip_start_pct=%.4f%% + skip_end_pct=%.4f%% must be in [0, 100)",
                         cfg->skip_start_pct, cfg->skip_end_pct);
            }
            return false;
        }
        kng_fe256_t span;
        u256_sub(&span, out_end, out_start);
        if (cfg->skip_start_pct > 0.0) {
            uint32_t ppb = (uint32_t)(cfg->skip_start_pct * 10000000.0 + 0.5);
            kng_fe256_t trim_lo;
            u256_scale_ppb(&trim_lo, &span, ppb);
            u256_add(out_start, out_start, &trim_lo);
        }
        if (cfg->skip_end_pct > 0.0) {
            uint32_t ppb = (uint32_t)(cfg->skip_end_pct * 10000000.0 + 0.5);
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
 * Symmetric P +- G_j Fan-Out Engine (3.5M + 1S = 4.30 M-eq/key, 0 DRAM misses)
 * ============================================================================ */

#define P71_FANOUT_M        256u              /* 256 pairs => 512 keys + 1 center = 513 keys/batch */
#define P71_BATCH_KEYS      (2u * P71_FANOUT_M + 1u)
#define P71_CHUNK_BATCHES   256u              /* 256 * 513 = 131,328 keys/work-steal chunk */
#define P71_CHUNK_KEYS      ((uint64_t)P71_CHUNK_BATCHES * (uint64_t)P71_BATCH_KEYS)

typedef struct {
    kng_affine_t     G;
    p71_aff64_t      G_tbl[P71_FANOUT_M];     /* G_tbl[j] = (j + 1) * G */
    p71_fe64_t       neg_Gy[P71_FANOUT_M];    /* -G_tbl[j].y */
    p71_aff64_t      step_513;                /* 513 * G */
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

    p71_atomic_int_t found;
    p71_atomic_u64_t next_chunk;
    p71_atomic_u64_t keys_checked;

    bool             solved;
    kng_fe256_t      found_key;
#if !defined(_WIN32)
    pthread_mutex_t  result_mu;
#endif
} p71_ctx_t;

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

static inline bool p71_check_single_pt(
    p71_ctx_t *ctx,
    p71_aff64_t pt,
    const kng_fe256_t *key
) {
    if (pt.inf) return false;
    uint32_t sha_le[8];
    p71_sha256_pub33_to_le8(sha_le, pt.x.v, (uint32_t)(pt.y.v[0] & 1ULL));
    uint32_t out5[5];
    p71_ripemd160_32_le8(out5, sha_le);
    if (__builtin_expect(out5[0] == ctx->target_w[0], 0)) {
        if (out5[1] == ctx->target_w[1] && out5[2] == ctx->target_w[2] &&
            out5[3] == ctx->target_w[3] && out5[4] == ctx->target_w[4]) {
            p71_record_match(ctx, key);
            return ctx->solved;
        }
    }
    return false;
}

static inline void p71_check_4pts(
    p71_ctx_t *ctx,
    const p71_fe64_t xs[4],
    const uint32_t y_odds[4],
    const kng_fe256_t *center_key,
    const int64_t deltas[4]
) {
    uint32_t s0[8], s1[8], s2[8], s3[8];
    p71_sha256_pub33_to_le8(s0, xs[0].v, y_odds[0]);
    p71_sha256_pub33_to_le8(s1, xs[1].v, y_odds[1]);
    p71_sha256_pub33_to_le8(s2, xs[2].v, y_odds[2]);
    p71_sha256_pub33_to_le8(s3, xs[3].v, y_odds[3]);

#if P71_HAS_NEON
    uint32_t mask = p71_ripemd160_x4_match(s0, s1, s2, s3, ctx->target_w);
    if (__builtin_expect(mask != 0u, 0)) {
        for (uint32_t lane = 0u; lane < 4u; ++lane) {
            if ((mask & (1u << lane)) == 0u) continue;
            kng_fe256_t cand;
            if (deltas[lane] >= 0) {
                u256_add_u64(&cand, center_key, (uint64_t)deltas[lane]);
            } else {
                kng_fe256_t d;
                kng_fe_zero(&d);
                d.d[0] = (uint32_t)(-deltas[lane]);
                u256_sub(&cand, center_key, &d);
            }
            p71_record_match(ctx, &cand);
        }
    }
#else
    const uint32_t *ss[4] = { s0, s1, s2, s3 };
    for (uint32_t lane = 0u; lane < 4u; ++lane) {
        uint32_t out5[5];
        p71_ripemd160_32_le8(out5, ss[lane]);
        if (__builtin_expect(out5[0] == ctx->target_w[0], 0)) {
            if (out5[1] == ctx->target_w[1] && out5[2] == ctx->target_w[2] &&
                out5[3] == ctx->target_w[3] && out5[4] == ctx->target_w[4]) {
                kng_fe256_t cand;
                if (deltas[lane] >= 0) {
                    u256_add_u64(&cand, center_key, (uint64_t)deltas[lane]);
                } else {
                    kng_fe256_t d;
                    kng_fe_zero(&d);
                    d.d[0] = (uint32_t)(-deltas[lane]);
                    u256_sub(&cand, center_key, &d);
                }
                p71_record_match(ctx, &cand);
            }
        }
    }
#endif
}

/* Scan exact [chunk_start, chunk_start + n_keys - 1] via 513-key symmetric fan-out batches */
static uint64_t p71_scan_subrange(
    p71_ctx_t *ctx,
    const kng_fe256_t *chunk_start,
    uint64_t n_keys,
    p71_fe64_t dx_buf[P71_FANOUT_M + 1u],
    p71_fe64_t inv_buf[P71_FANOUT_M + 1u]
) {
    if (n_keys == 0ULL) return 0ULL;
    uint64_t checked = 0ULL;
    kng_fe256_t cur_start = *chunk_start;

    uint64_t n_batches = n_keys / (uint64_t)P71_BATCH_KEYS;
    if (n_batches > 0ULL) {
        kng_fe256_t center_key;
        u256_add_u64(&center_key, &cur_start, (uint64_t)P71_FANOUT_M);
        p71_aff64_t P = aff64_scalar_mul_u256(&center_key, &ctx->G);

        for (uint64_t b = 0ULL; b < n_batches; ++b) {
            if (P71_ATOMIC_LOAD(&ctx->found) || p71_stop_requested()) {
                return checked;
            }
            if (ctx->deadline_ms > 0.0 && (b & 15ULL) == 15ULL && p71_now_ms() >= ctx->deadline_ms) {
                p71_request_stop();
                return checked;
            }

            /* 1. Check center key P */
            p71_check_single_pt(ctx, P, &center_key);

            /* 2. Build 257 delta-x values: G_tbl[0..255].x - P.x AND step_513.x - P.x */
            size_t nz_zeros = 0u;
            if (P.inf) {
                for (size_t j = 0u; j <= P71_FANOUT_M; ++j) dx_buf[j] = fe64_zero();
                nz_zeros = P71_FANOUT_M + 1u;
            } else {
                for (size_t j = 0u; j < P71_FANOUT_M; ++j) {
                    if (fe64_eq(ctx->G_tbl[j].x, P.x)) {
                        dx_buf[j] = fe64_zero();
                        nz_zeros++;
                    } else {
                        dx_buf[j] = fe64_sub(ctx->G_tbl[j].x, P.x);
                    }
                }
                if (fe64_eq(ctx->step_513.x, P.x)) {
                    dx_buf[P71_FANOUT_M] = fe64_zero();
                    nz_zeros++;
                } else {
                    dx_buf[P71_FANOUT_M] = fe64_sub(ctx->step_513.x, P.x);
                }
            }

            /* 3. Single 4-way ILP Montgomery batch inversion (257 elements -> 512 keys + next P!) */
            fe64_batch_inv_inplace(inv_buf, dx_buf, (size_t)P71_FANOUT_M + 1u, nz_zeros != 0u);

            /* 4. Expand pairs (j, j+1) -> 4 keys -> 4x HW SHA-256 -> 4-way NEON RIPEMD-160 */
            if (__builtin_expect(nz_zeros == 0u, 1)) {
                for (size_t j = 0u; j < P71_FANOUT_M; j += 2u) {
                    const p71_aff64_t G0 = ctx->G_tbl[j];
                    const p71_aff64_t G1 = ctx->G_tbl[j + 1u];
                    const p71_fe64_t iv0 = inv_buf[j];
                    const p71_fe64_t iv1 = inv_buf[j + 1u];

                    const p71_fe64_t lp0 = fe64_mul_nr(fe64_sub(G0.y, P.y), iv0);
                    const p71_fe64_t lm0 = fe64_mul_nr(fe64_sub(ctx->neg_Gy[j], P.y), iv0);
                    const p71_fe64_t lp1 = fe64_mul_nr(fe64_sub(G1.y, P.y), iv1);
                    const p71_fe64_t lm1 = fe64_mul_nr(fe64_sub(ctx->neg_Gy[j + 1u], P.y), iv1);

                    const p71_fe64_t s0  = fe64_add(P.x, G0.x);
                    const p71_fe64_t s1  = fe64_add(P.x, G1.x);

                    const p71_fe64_t xp0 = fe64_sub(fe64_sqr(lp0), s0);
                    const p71_fe64_t xm0 = fe64_sub(fe64_sqr(lm0), s0);
                    const p71_fe64_t xp1 = fe64_sub(fe64_sqr(lp1), s1);
                    const p71_fe64_t xm1 = fe64_sub(fe64_sqr(lm1), s1);

                    const p71_fe64_t yp0 = fe64_sub(fe64_mul(lp0, fe64_sub(P.x, xp0)), P.y);
                    const p71_fe64_t ym0 = fe64_sub(fe64_mul(lm0, fe64_sub(P.x, xm0)), P.y);
                    const p71_fe64_t yp1 = fe64_sub(fe64_mul(lp1, fe64_sub(P.x, xp1)), P.y);
                    const p71_fe64_t ym1 = fe64_sub(fe64_mul(lm1, fe64_sub(P.x, xm1)), P.y);

                    const p71_fe64_t xs[4] = { xp0, xm0, xp1, xm1 };
                    const uint32_t y_odds[4] = {
                        (uint32_t)(yp0.v[0] & 1ULL),
                        (uint32_t)(ym0.v[0] & 1ULL),
                        (uint32_t)(yp1.v[0] & 1ULL),
                        (uint32_t)(ym1.v[0] & 1ULL)
                    };
                    const int64_t d0 = (int64_t)(j + 1u);
                    const int64_t d1 = (int64_t)(j + 2u);
                    const int64_t deltas[4] = { d0, -d0, d1, -d1 };
                    p71_check_4pts(ctx, xs, y_odds, &center_key, deltas);
                }

                /* Advance anchor P <- P + 513*G reusing inv_buf[P71_FANOUT_M] (0 extra inv!) */
                const p71_fe64_t lam_s = fe64_mul_nr(fe64_sub(ctx->step_513.y, P.y), inv_buf[P71_FANOUT_M]);
                const p71_fe64_t nx    = fe64_sub(fe64_sub(fe64_sqr(lam_s), P.x), ctx->step_513.x);
                const p71_fe64_t ny    = fe64_sub(fe64_mul(lam_s, fe64_sub(P.x, nx)), P.y);
                P.x = nx; P.y = ny; P.inf = 0u;
            } else {
                for (size_t j = 0u; j < P71_FANOUT_M; ++j) {
                    p71_aff64_t G0 = ctx->G_tbl[j];
                    p71_aff64_t neg_G0 = { G0.x, ctx->neg_Gy[j], G0.inf };
                    p71_aff64_t cp = aff64_add(P, G0);
                    p71_aff64_t cm = aff64_add(P, neg_G0);
                    kng_fe256_t kp, km, dj;
                    u256_add_u64(&kp, &center_key, (uint64_t)(j + 1u));
                    kng_fe_zero(&dj); dj.d[0] = (uint32_t)(j + 1u);
                    u256_sub(&km, &center_key, &dj);
                    p71_check_single_pt(ctx, cp, &kp);
                    p71_check_single_pt(ctx, cm, &km);
                }
                P = aff64_add(P, ctx->step_513);
            }

            checked += (uint64_t)P71_BATCH_KEYS;
            u256_add_u64(&center_key, &center_key, (uint64_t)P71_BATCH_KEYS);
        }
        u256_add_u64(&cur_start, &cur_start, n_batches * (uint64_t)P71_BATCH_KEYS);
    }

    /* Exact tail scan for any remaining < 513 keys */
    uint64_t rem = n_keys - checked;
    if (rem > 0ULL && !P71_ATOMIC_LOAD(&ctx->found) && !p71_stop_requested()) {
        p71_aff64_t cur_pt = aff64_scalar_mul_u256(&cur_start, &ctx->G);
        for (uint64_t i = 0ULL; i < rem; ++i) {
            if (P71_ATOMIC_LOAD(&ctx->found) || p71_stop_requested()) break;
            p71_check_single_pt(ctx, cur_pt, &cur_start);
            checked++;
            if (i + 1ULL < rem) {
                cur_pt = aff64_add(cur_pt, ctx->G_one);
                u256_add_u64(&cur_start, &cur_start, 1ULL);
            }
        }
    }
    return checked;
}

typedef struct {
    p71_ctx_t *ctx;
    uint32_t   tid;
} p71_worker_arg_t;

static void *p71_cpu_worker(void *arg_ptr) {
    p71_worker_arg_t *arg = (p71_worker_arg_t *)arg_ptr;
    p71_ctx_t *ctx = arg->ctx;
    p71_fe64_t dx_buf[P71_FANOUT_M + 1u];
    p71_fe64_t inv_buf[P71_FANOUT_M + 1u];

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
            /* Sample random aligned subrange inside [start_key, end_key] */
            kng_fe256_t n_slots;
            u256_shr(&n_slots, &ctx->total_span, ctx->random_chunk_bits);
            kng_fe256_t chunk_start = ctx->start_key;
            if (!kng_fe_is_zero(&n_slots)) {
                kng_fe256_t slot, off;
                u256_mod_random(&slot, &n_slots, &rng_state);
                u256_shl(&off, &slot, ctx->random_chunk_bits);
                u256_add(&chunk_start, &ctx->start_key, &off);
            } else {
                uint64_t span64 = 0ULL;
                if (u256_fits_u64(&ctx->total_span, &span64) && span64 < chunk_keys) {
                    chunk_keys = span64;
                }
            }
            uint64_t done_c = p71_scan_subrange(ctx, &chunk_start, chunk_keys, dx_buf, inv_buf);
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

            uint64_t done_c = p71_scan_subrange(ctx, &chunk_start, n_keys, dx_buf, inv_buf);
            P71_ATOMIC_ADD_U64(&ctx->keys_checked, done_c);
        }
    }
    return NULL;
}

bool p71_scan_cpu(const p71_config_t *cfg, p71_result_t *out) {
    if (!cfg || !out) return false;
    memset(out, 0, sizeof(*out));

#if defined(__aarch64__) && P71_HAS_ARM_SHA2 && P71_HAS_NEON
    snprintf(out->backend_name, sizeof(out->backend_name),
             "CPU (ARM64 asm + HW-SHA256 + NEON-4x RIPEMD160)");
#elif defined(__aarch64__) && P71_HAS_NEON
    snprintf(out->backend_name, sizeof(out->backend_name),
             "CPU (ARM64 asm + NEON-4x RIPEMD160)");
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

    p71_ctx_t ctx;
    memset(&ctx, 0, sizeof(ctx));
    kng_secp_gen_g(&ctx.G);
    ctx.G_one = aff64_from_kng(&ctx.G);
    memcpy(ctx.target_h160, cfg->target_h160, 20u);
    for (int i = 0; i < 5; ++i) {
        ctx.target_w[i] = ((uint32_t)cfg->target_h160[4 * i])
                        | ((uint32_t)cfg->target_h160[4 * i + 1] << 8)
                        | ((uint32_t)cfg->target_h160[4 * i + 2] << 16)
                        | ((uint32_t)cfg->target_h160[4 * i + 3] << 24);
    }

    /* Precompute read-only L1-resident G_tbl[0..255] = (j+1)*G and step_513 = 513*G */
    {
        p71_jac64_t jcur = { ctx.G_one.x, ctx.G_one.y, fe64_one(), 0u };
        p71_jac64_t jpts[P71_FANOUT_M + 1u];
        p71_fe64_t  zs[P71_FANOUT_M + 1u], invs[P71_FANOUT_M + 1u];
        for (size_t j = 0u; j < P71_FANOUT_M; ++j) {
            if (j > 0u) jcur = jac64_madd(jcur, ctx.G_one);
            jpts[j] = jcur;
            zs[j]   = jcur.z;
        }
        /* step_513 = 2*(256*G) + G */
        p71_jac64_t j513 = jac64_madd(jac64_double(jpts[P71_FANOUT_M - 1u]), ctx.G_one);
        jpts[P71_FANOUT_M] = j513;
        zs[P71_FANOUT_M]   = j513.z;
        fe64_batch_inv_inplace(invs, zs, (size_t)P71_FANOUT_M + 1u, false);
        for (size_t j = 0u; j <= P71_FANOUT_M; ++j) {
            p71_fe64_t iz2 = fe64_sqr(invs[j]);
            p71_fe64_t iz3 = fe64_mul(iz2, invs[j]);
            p71_aff64_t a = { fe64_mul(jpts[j].x, iz2), fe64_mul(jpts[j].y, iz3), 0u };
            if (j < P71_FANOUT_M) {
                ctx.G_tbl[j]  = a;
                ctx.neg_Gy[j] = fe64_neg(a.y);
            } else {
                ctx.step_513 = a;
            }
        }
    }

    ctx.start_key = start_key;
    ctx.end_key   = end_key;
    kng_fe256_t diff;
    u256_sub(&diff, &end_key, &start_key);
    u256_add_u64(&ctx.total_span, &diff, 1ULL);

    uint64_t span64 = 0ULL;
    ctx.span_fits_u64 = u256_fits_u64(&ctx.total_span, &span64);
    ctx.max_keys = cfg->max_keys;
    if (!cfg->random_mode) {
        if (ctx.max_keys > 0ULL && (!ctx.span_fits_u64 || ctx.max_keys < span64)) {
            ctx.total_chunks = (ctx.max_keys + P71_CHUNK_KEYS - 1ULL) / P71_CHUNK_KEYS;
        } else if (ctx.span_fits_u64) {
            ctx.total_chunks = (span64 + P71_CHUNK_KEYS - 1ULL) / P71_CHUNK_KEYS;
        } else {
            ctx.total_chunks = 0ULL; /* > 2^64 keys */
        }
    }

    ctx.random_mode = cfg->random_mode;
    ctx.random_chunk_bits = (cfg->random_chunk_bits >= 16u && cfg->random_chunk_bits <= 40u)
        ? cfg->random_chunk_bits : 22u;
    ctx.base_seed = (cfg->random_seed != 0ULL) ? cfg->random_seed : p71_os_seed64();

    uint32_t n_threads = (cfg->threads > 0u) ? cfg->threads : p71_detect_cpus();
    if (!cfg->random_mode && ctx.total_chunks > 0ULL && (uint64_t)n_threads > ctx.total_chunks) {
        n_threads = (uint32_t)ctx.total_chunks;
    }
    if (n_threads < 1u) n_threads = 1u;
    if (n_threads > 256u) n_threads = 256u;
#if defined(_WIN32)
    n_threads = 1u;
#endif
    ctx.n_threads = n_threads;

    P71_ATOMIC_INIT(&ctx.found, 0);
    P71_ATOMIC_INIT(&ctx.next_chunk, 0ULL);
    P71_ATOMIC_INIT(&ctx.keys_checked, 0ULL);
    ctx.t_start_ms  = p71_now_ms();
    ctx.deadline_ms = (cfg->duration_sec > 0.0) ? (ctx.t_start_ms + cfg->duration_sec * 1000.0) : 0.0;

#if !defined(_WIN32)
    pthread_mutex_init(&ctx.result_mu, NULL);
#endif

    if (n_threads == 1u) {
        p71_worker_arg_t arg = { &ctx, 0u };
        p71_cpu_worker(&arg);
    } else {
#if !defined(_WIN32)
        pthread_t *ths = (pthread_t *)malloc((size_t)n_threads * sizeof(pthread_t));
        p71_worker_arg_t *args = (p71_worker_arg_t *)malloc((size_t)n_threads * sizeof(p71_worker_arg_t));
        if (ths && args) {
            for (uint32_t t = 0u; t < n_threads; ++t) {
                args[t].ctx = &ctx;
                args[t].tid = t;
                pthread_create(&ths[t], NULL, p71_cpu_worker, &args[t]);
            }
            for (uint32_t t = 0u; t < n_threads; ++t) {
                pthread_join(ths[t], NULL);
            }
        } else {
            ctx.n_threads = 1u;
            p71_worker_arg_t arg = { &ctx, 0u };
            p71_cpu_worker(&arg);
        }
        free(ths);
        free(args);
#endif
    }

#if !defined(_WIN32)
    pthread_mutex_destroy(&ctx.result_mu);
#endif

    double elapsed_ms = p71_now_ms() - ctx.t_start_ms;
    uint64_t checked  = (uint64_t)P71_ATOMIC_LOAD(&ctx.keys_checked);

    /* Save sequential checkpoint if configured */
    if (!cfg->random_mode && cfg->checkpoint_path[0] && !ctx.solved) {
        kng_fe256_t next_k = start_key;
        u256_add_u64(&next_k, &start_key, checked);
        p71_checkpoint_save(cfg->checkpoint_path, h160_hex, &next_k, checked);
    }

    out->found         = ctx.solved;
    out->interrupted   = p71_stop_requested() && !ctx.solved;
    out->keys_checked  = checked;
    out->elapsed_ms    = elapsed_ms;
    out->mkeys_per_sec = (elapsed_ms > 0.0) ? ((double)checked / (elapsed_ms * 1000.0)) : 0.0;
    if (ctx.solved) {
        out->privkey = ctx.found_key;
        p71_u256_to_compact_hex(out->privkey_hex, &ctx.found_key);
        p71_privkey_to_wif(out->wif, &ctx.found_key);
        p71_encode_p2pkh_address(out->matched_address, cfg->target_h160);
    }
    return true;
}
