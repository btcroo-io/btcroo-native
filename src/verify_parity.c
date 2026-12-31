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
#include "ed25519_internal.h"
#include "glv6_engine.h"
#include "protocol.h"
#include "safety_watchdog.h"
#include "supervisor.h"
#include "tui.h"
#include "webui_bridge.h"
#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  include <winsock2.h>
#  include <ws2tcpip.h>
#  include <windows.h>
#  include <direct.h>
#  include <io.h>
#  include <process.h>
#  include <sys/stat.h>
static double bench_monotonic_ms(void) {
    static LARGE_INTEGER freq = {0};
    LARGE_INTEGER now;
    if (freq.QuadPart == 0) QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&now);
    return ((double)now.QuadPart * 1000.0) / (double)freq.QuadPart;
}
#else
#  include <arpa/inet.h>
#  include <netinet/in.h>
#  include <pthread.h>
#  include <sys/socket.h>
#  include <sys/stat.h>
#  include <sys/time.h>
#  include <time.h>
#  include <unistd.h>
static double bench_monotonic_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}
#endif

/* ============================================================================
 * Bit-Exact Cross-Engine Parity & Safety Verification Harness
 *   1. Puzzle #140 Jump LUT (16/4/32 Wormhole V2) + Species + K13B Schedule parity
 *   2. Exact 19 BIP-173 / BIP-350 / Base58Check Bitcoin address test vectors
 *   3. Exact CPU Reference Wormhole V2 Canonical Min-X Walk (100% curve invariant + merge)
 *   4. Atomic checkpoint.bin save/reload + CRC32C bit-flip + epoch mismatch
 *   5. Safety Watchdog PI Thermal Governor + 0-RPM Fan + Fail-Safe + TDR tuner
 * ============================================================================ */

static void sha256_hex(char out65[65], const uint8_t *data, size_t len) {
    static const char HEX[] = "0123456789abcdef";
    uint8_t digest[32];
    kng_sha256(digest, data, len);
    for (int i = 0; i < 32; ++i) {
        out65[i * 2]     = HEX[digest[i] >> 4];
        out65[i * 2 + 1] = HEX[digest[i] & 0xF];
    }
    out65[64] = '\0';
}

static void u128_words_to_hex(char out33[33], const uint32_t w[4]) {
    snprintf(out33, 33, "%08x%08x%08x%08x", w[3], w[2], w[1], w[0]);
}

/* ==================== Test 1: Puzzle #140 LUT & K13B Parity ==================== */

static int test_lut_and_k13b(const char *k13_path, bool dump_json) {
    kng_puzzle_config_t puzzle;
    kng_puzzle_default_140(&puzzle);

    kng_tables_t tables;
    if (!kng_build_tables_from_file(&tables, &puzzle, k13_path)) {
        fprintf(stderr, "[FAIL] kng_build_tables_from_file failed\n");
        return 1;
    }

    char lut_sha[65], sched_sha[65];
    sha256_hex(lut_sha, (const uint8_t *)tables.lut_words, tables.lut_word_count * sizeof(uint32_t));
    sha256_hex(sched_sha, (const uint8_t *)tables.sched_words, tables.sched_word_count * sizeof(uint32_t));

    /* Verify embedded K13B matches disk schedule bit-for-bit */
    kng_tables_t emb_tables;
    if (!kng_build_tables_from_file(&emb_tables, &puzzle, NULL) || !emb_tables.meta.from_k13b) {
        fprintf(stderr, "[FAIL] embedded K13B schedule failed to load\n");
        kng_free_tables(&tables);
        return 1;
    }
    char emb_sched_sha[65];
    sha256_hex(emb_sched_sha, (const uint8_t *)emb_tables.sched_words, emb_tables.sched_word_count * sizeof(uint32_t));
    if (emb_tables.sched_word_count != tables.sched_word_count || strcmp(emb_sched_sha, sched_sha) != 0) {
        fprintf(stderr, "[FAIL] embedded K13B SHA-256 mismatch (got %s vs disk %s)\n", emb_sched_sha, sched_sha);
        kng_free_tables(&emb_tables);
        kng_free_tables(&tables);
        return 1;
    }
    kng_free_tables(&emb_tables);

    kng_fe256_t j0_x, j15_x, e0_x, e3_x, b0_x, b31_x;
    memcpy(j0_x.d,  tables.lut_words + 0u,             32);
    memcpy(j15_x.d, tables.lut_words + 15u * 8u,       32);
    memcpy(e0_x.d,  tables.lut_words + 10240u,         32);
    memcpy(e3_x.d,  tables.lut_words + 10240u + 3u*8u, 32);
    memcpy(b0_x.d,  tables.lut_words + 11520u,         32);
    memcpy(b31_x.d, tables.lut_words + 11520u + 31u*8u, 32);

    char j0_h[65], j15_h[65], e0_h[65], e3_h[65], b0_h[65], b31_h[65];
    char q0_h[65], q3_h[65], q9_h[65];
    char j0_m[33], j15_m[33], e0_m[33], b31_m[33];
    kng_fe_to_hex(j0_h, &j0_x);
    kng_fe_to_hex(j15_h, &j15_x);
    kng_fe_to_hex(e0_h, &e0_x);
    kng_fe_to_hex(e3_h, &e3_x);
    kng_fe_to_hex(b0_h, &b0_x);
    kng_fe_to_hex(b31_h, &b31_x);
    kng_fe_to_hex(q0_h, &tables.species_pts[1].x);
    kng_fe_to_hex(q3_h, &tables.species_pts[2].x);
    kng_fe_to_hex(q9_h, &tables.species_pts[3].x);
    u128_words_to_hex(j0_m,  tables.lut_words + 8192u);
    u128_words_to_hex(j15_m, tables.lut_words + 8192u + 15u * 4u);
    u128_words_to_hex(e0_m,  tables.lut_words + 11264u);
    u128_words_to_hex(b31_m, tables.lut_words + 12032u + 31u * 4u);

    if (dump_json) {
        printf(
            "{\"lutWords\":%zu,\"schedWords\":%zu,\"fromK13b\":%s,"
            "\"lutSha256\":\"%s\",\"schedSha256\":\"%s\","
            "\"j0X\":\"%s\",\"j15X\":\"%s\",\"e0X\":\"%s\",\"e3X\":\"%s\","
            "\"b0X\":\"%s\",\"b31X\":\"%s\",\"q0X\":\"%s\",\"q3X\":\"%s\",\"q9X\":\"%s\","
            "\"j0Mult\":\"%s\",\"j15Mult\":\"%s\",\"e0Mult\":\"%s\",\"b31Mult\":\"%s\"}\n",
            tables.lut_word_count, tables.sched_word_count,
            tables.meta.from_k13b ? "true" : "false",
            lut_sha, sched_sha,
            j0_h, j15_h, e0_h, e3_h, b0_h, b31_h, q0_h, q3_h, q9_h,
            j0_m, j15_m, e0_m, b31_m
        );
    } else {
        printf("[PASS] Test 1: Puzzle #140 LUT (%zu words) & Schedule (%zu words, k13b=%d)\n",
               tables.lut_word_count, tables.sched_word_count, tables.meta.from_k13b ? 1 : 0);
        printf("       LUT   SHA-256: %s\n", lut_sha);
        printf("       Sched SHA-256: %s\n", sched_sha);
        printf("       J[0].x       : %s (mult=0x%s)\n", j0_h, j0_m);
        printf("       J[15].x      : %s (mult=0x%s)\n", j15_h, j15_m);
        printf("       Q0.x         : %s\n", q0_h);
    }

    kng_free_tables(&tables);
    return 0;
}

/* ==================== Test 2: 19 BIP-173 / BIP-350 / Base58Check Vectors ==================== */

typedef struct {
    const char *addr;
    bool        expected;
    const char *desc;
} btc_vec_t;

static int test_btc_vectors(void) {
    static const btc_vec_t VECS[19] = {
        /* Valid Bech32 (BIP-173) */
        { "bc1qw508d6qejxtdg4y5r3zarvary0c5xw7kv8f3t4", true, "BIP-173 valid P2WPKH" },
        { "BC1QW508D6QEJXTDG4Y5R3ZARVARY0C5XW7KV8F3T4", true, "BIP-173 valid uppercase P2WPKH" },
        { "bc1qrp33g0q5c5txsp9arysrx4k6zdkfs4nce4xj0gdcccefvpysxf3qccfmv3", true, "BIP-173 valid P2WSH" },
        { "bc1q5l2ur80xdry7774esfmp5vwswx7z2qsaulnhpu", true, "Pool demo P2WPKH" },
        { "bc1qxy2kgdygjrsqtzq2n0yrf2493p83kkfjhx0wlh", true, "Valid P2WPKH example" },
        /* Valid Bech32m (BIP-350) */
        { "bc1p0xlxvlhemja6c4dqv22uapctqupfhlxm9h8z3k2e72q4k9hcz7vqzk5jj0", true, "BIP-350 valid P2TR v1" },
        { "BC1P0XLXVLHEMJA6C4DQV22UAPCTQUPFHLXM9H8Z3K2E72Q4K9HCZ7VQZK5JJ0", true, "BIP-350 valid uppercase P2TR" },
        { "bc1zw508d6qejxtdg4y5r3zarvaryvaxxpcs", true, "BIP-350 valid witness v2 Bech32m" },
        /* Valid Base58Check */
        { "1QKBaU6WAeycb3DbKbLBkX7vJiaS8r42Xo", true, "Valid P2PKH Puzzle #140" },
        { "1A1zP1eP5QGefi2DMPTfTL5SLmv7DivfNa", true, "Valid P2PKH Genesis" },
        { "3J98t1WpEZ73CNmQviecrnyiWrnqRhWNLy", true, "Valid P2SH" },
        /* Invalid Bech32 / Bech32m / Base58Check (1-char typos, wrong const, mixed case, testnet) */
        { "bc1qw508d6qejxtdg4y5r3zarvary0c5xw7kv8f3t5", false, "BIP-173 1-char checksum typo" },
        { "Bc1qw508d6qejxtdg4y5r3zarvary0c5xw7kv8f3t4", false, "BIP-173 mixed case rejected" },
        { "bc1pw508d6qejxtdg4y5r3zarvary0c5xw7kw508d6qejxtdg4y5r3zarvary0c5xw7k7grplx", false, "BIP-350 v1 with old Bech32 const rejected" },
        { "bc1zw508d6qejxtdg4y5r3zarvaryvg6kdaj", false, "BIP-350 v2 with old Bech32 const rejected" },
        { "tb1qw508d6qejxtdg4y5r3zarvary0c5xw7kxpjzsx", false, "Testnet HRP rejected on mainnet" },
        { "1QKBaU6WAeycb3DbKbLBkX7vJiaS8r42Xp", false, "Base58Check 1-char checksum typo" },
        { "1QKBaU6WAeycb3DbKbLBkX7vJiaS8r42X0", false, "Base58 invalid char '0'" },
        { "2MzQwSSnBHWHqSAqtTVQ6v47XtaisrJa1Vc", false, "Testnet P2SH prefix '2' rejected" }
    };

    int fails = 0;
    for (int i = 0; i < 19; ++i) {
        bool got = kng_btc_address_valid(VECS[i].addr);
        if (got != VECS[i].expected) {
            fprintf(stderr, "[FAIL] BTC vec #%d (%s): got=%d expected=%d addr=%s\n",
                    i, VECS[i].desc, got ? 1 : 0, VECS[i].expected ? 1 : 0, VECS[i].addr);
            fails++;
        }
    }
    /* Verify normalization lowercases uppercase Bech32 and preserves Base58Check */
    char norm[128];
    if (!kng_btc_address_normalize(norm, sizeof(norm), "  BC1QW508D6QEJXTDG4Y5R3ZARVARY0C5XW7KV8F3T4  ")
        || strcmp(norm, "bc1qw508d6qejxtdg4y5r3zarvary0c5xw7kv8f3t4") != 0) {
        fprintf(stderr, "[FAIL] BTC Bech32 normalization failed\n");
        fails++;
    }
    if (!kng_btc_address_normalize(norm, sizeof(norm), "1QKBaU6WAeycb3DbKbLBkX7vJiaS8r42Xo")
        || strcmp(norm, "1QKBaU6WAeycb3DbKbLBkX7vJiaS8r42Xo") != 0) {
        fprintf(stderr, "[FAIL] BTC Base58 normalization failed\n");
        fails++;
    }
    if (fails == 0) {
        printf("[PASS] Test 2: 19/19 BIP-173 / BIP-350 / Base58Check vectors + normalization exact\n");
    }
    return fails;
}

/* ==================== Test 3: CPU Reference Canonical Min-X Walk & Curve Invariant ==================== */

typedef struct {
    kng_fe256_t wx, wy; /* wy stores Wormhole V2 implicit slope wlam */
    kng_s192_t  s0;
    kng_u128_t  delta_l;
    uint32_t    flags;
    uint32_t    r0, r1, r2, r3, r4, r5, r6, r7, r8;
    uint64_t    batch;
} cpu_walker_t;

static uint64_t ref_splitmix64(uint64_t *s) {
    *s += 0x9e3779b97f4a7c15ULL;
    uint64_t z = *s;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static void cpu_walker_init_at(
    cpu_walker_t *w,
    const uint32_t *lut,
    const kng_affine_t species_pts[4],
    int32_t a0,
    int64_t s0_val,
    uint64_t batch_phase,
    uint64_t *rng
) {
    memset(w, 0, sizeof(*w));
    kng_s192_zero(&w->s0);
    if (s0_val >= 0) {
        w->s0.w[0] = (uint32_t)((uint64_t)s0_val & 0xFFFFFFFFULL);
        w->s0.w[1] = (uint32_t)((uint64_t)s0_val >> 32);
    } else {
        uint64_t mag = (uint64_t)(-s0_val);
        kng_s192_t m; kng_s192_zero(&m);
        m.w[0] = (uint32_t)(mag & 0xFFFFFFFFULL);
        m.w[1] = (uint32_t)(mag >> 32);
        kng_s192_neg(&w->s0, &m);
    }

    kng_affine_t g, sp, pt;
    kng_secp_gen_g(&g);
    kng_scalar_mul_s192(&sp, &w->s0, &g);
    if (a0 == 0) {
        pt = sp;
    } else {
        int idx = (a0 == 1 || a0 == -1) ? 1 : ((a0 == 3 || a0 == -3) ? 2 : 3);
        kng_affine_t a_pt = species_pts[idx];
        if (a0 < 0) kng_fe_neg(&a_pt.y, &a_pt.y);
        kng_affine_add(&pt, &a_pt, &sp);
    }

    uint32_t eps_neg = 0u, i_cur = 0u, j_next = 0u;
    (void)kng_wh_bootstrap_affine(lut, &pt.x, &pt.y, &w->wx, &w->wy, &eps_neg, &i_cur, &j_next);

    uint64_t st64   = kng_wh_state64(w->wx.d[0], w->wx.d[1], j_next, 0u);
    uint32_t blam   = (uint32_t)(ref_splitmix64(rng) & 15u);
    uint32_t bpow   = 1u + (uint32_t)(ref_splitmix64(rng) % 9u);
    uint32_t reent  = (uint32_t)(ref_splitmix64(rng) & 31u);
    uint64_t hist   = ref_splitmix64(rng) & 0x7fffffffffffffffULL;
    uint64_t trl    = ref_splitmix64(rng) & 0xffffULL;

    w->flags = kng_pack_flags_wh(KNG_MODE_NORM, 1u, eps_neg, a0, 0u, i_cur, j_next, 0u);
    w->r0    = (uint32_t)st64;
    w->r1    = (uint32_t)(st64 >> 32);
    w->r2    = w->r0;
    w->r3    = w->r1;
    w->r4    = (blam & 0xffffu) | ((reent & 31u) << 16u) | ((bpow & 31u) << 27u);
    w->r5    = (uint32_t)trl;
    w->r6    = (uint32_t)(trl >> 32);
    w->r7    = (uint32_t)hist;
    w->r8    = (uint32_t)(hist >> 32);
    w->batch = batch_phase;
}

static bool cpu_walker_step_ex(
    cpu_walker_t *w,
    const uint32_t *lut,
    uint32_t L,
    const kng_affine_t species_pts[4],
    bool verify_every_step,
    kng_fe256_t *out_dp_x,
    kng_u128_t *out_dp_dl,
    uint32_t *out_dp_eps
) {
    bool do_rare = ((w->batch & 15ULL) == 0ULL);
    w->batch++;

    kng_wh_ref_step_one(
        &w->wx, &w->wy, &w->delta_l, &w->flags,
        &w->r0, &w->r1, &w->r2, &w->r3, &w->r4, &w->r5, &w->r6, &w->r7, &w->r8,
        lut, do_rare, 0ULL, out_dp_x, out_dp_dl, out_dp_eps);
    if (kng_flag_mode(w->flags) == KNG_MODE_DEAD) return false;

    if (verify_every_step) {
        if (!kng_verify_wh_state_invariant(
                lut, species_pts, &w->wx, &w->wy, &w->s0, &w->delta_l, w->flags, L)) {
            return false;
        }
    }
    return true;
}

static bool cpu_walker_step(
    cpu_walker_t *w,
    const uint32_t *lut,
    uint32_t L,
    const kng_affine_t species_pts[4],
    bool verify_every_step
) {
    return cpu_walker_step_ex(w, lut, L, species_pts, verify_every_step, NULL, NULL, NULL);
}

static int test_canonical_minx_and_curve_invariant(void) {
    /* Synthetic 48-bit key Q = k_syn * G (zero live puzzle literals!) */
    kng_puzzle_config_t syn;
    kng_puzzle_default_140(&syn);
    syn.bit_width = 48u;
    syn.dp_shift  = 12.0;
    syn.has_universal_jump = false;

    kng_affine_t g, q_syn;
    kng_secp_gen_g(&g);
    kng_fe256_t k_syn;
    kng_fe_zero(&k_syn);
    k_syn.d[0] = 0xCAFEBABEu;
    k_syn.d[1] = 0x0000B3A7u; /* 2^47 <= k_syn < 2^48 */
    kng_scalar_mul_u256(&q_syn, &k_syn, &g);

    char qx_hex[65];
    kng_fe_to_hex(qx_hex, &q_syn.x);
    snprintf(syn.pubkey_hex, sizeof(syn.pubkey_hex), "%s%s",
             (q_syn.y.d[0] & 1u) ? "03" : "02", qx_hex);

    kng_tables_t tables;
    if (!kng_build_tables(&tables, &syn, NULL, 0)) {
        fprintf(stderr, "[FAIL] Synthetic tables build failed\n");
        return 1;
    }

    uint64_t rng = 0x13579bdf2468ace0ULL;
    const int32_t species_list[7] = { -9, -3, -1, 0, 1, 3, 9 };

    /* 1) Exact curve invariant check across all 7 species x 128 steps */
    for (int sp_i = 0; sp_i < 7; ++sp_i) {
        cpu_walker_t w;
        int64_t s0 = (int64_t)(ref_splitmix64(&rng) & 0x7FFFFFFFULL) - 0x3FFFFFFFLL;
        cpu_walker_init_at(&w, tables.lut_words, tables.species_pts, species_list[sp_i], s0, (uint64_t)sp_i, &rng);
        for (int step = 0; step < 128; ++step) {
            if (!cpu_walker_step(&w, tables.lut_words, syn.modulus_L, tables.species_pts, true)) {
                fprintf(stderr, "[FAIL] Curve invariant violated for species=%d at step=%d\n",
                        species_list[sp_i], step);
                kng_free_tables(&tables);
                return 1;
            }
        }
    }

    /* 2) Exact Canonical Min-X merge capture across 16 pairs with randomized prior state/phase */
    int merged = 0;
    for (int trial = 0; trial < 16; ++trial) {
        int64_t s0 = (int64_t)(ref_splitmix64(&rng) & 0xFFFFFFFFULL);
        int32_t sp = species_list[trial % 7];
        cpu_walker_t wa, wb;
        cpu_walker_init_at(&wa, tables.lut_words, tables.species_pts, sp, s0, ref_splitmix64(&rng) & 15ULL, &rng);
        cpu_walker_init_at(&wb, tables.lut_words, tables.species_pts, sp, s0, ref_splitmix64(&rng) & 15ULL, &rng);

        kng_fe256_t dpa, dpb, rx_a, rx_b;
        kng_u128_t dla, dlb;
        uint32_t ea = 0u, eb = 0u;
        bool hit_a = false, hit_b = false;
        /* Synthetic DP predicate: (rx.d[5] & 0xFF) == 0 (L_DP = 256) */
        for (int s = 0; s < 16384 && !hit_a; ++s) {
            if (!cpu_walker_step_ex(&wa, tables.lut_words, syn.modulus_L, tables.species_pts, false, &rx_a, &dla, &ea)) break;
            if ((rx_a.d[5] & 0xFFu) == 0u) { dpa = rx_a; hit_a = true; }
        }
        for (int s = 0; s < 16384 && !hit_b; ++s) {
            if (!cpu_walker_step_ex(&wb, tables.lut_words, syn.modulus_L, tables.species_pts, false, &rx_b, &dlb, &eb)) break;
            if ((rx_b.d[5] & 0xFFu) == 0u) { dpb = rx_b; hit_b = true; }
        }
        if (hit_a && hit_b && kng_fe_eq(&dpa, &dpb)) {
            /* Also check exact curve invariant on both merged DP records! */
            kng_s192_t sa, sb;
            kng_s192_reconstruct(&sa, &wa.s0, ea, &dla, syn.modulus_L);
            kng_s192_reconstruct(&sb, &wb.s0, eb, &dlb, syn.modulus_L);
            if (!kng_verify_dp_invariant(tables.species_pts, &dpa, &sa, ea ? -sp : sp) ||
                !kng_verify_dp_invariant(tables.species_pts, &dpb, &sb, eb ? -sp : sp)) {
                fprintf(stderr, "[FAIL] Merged DP failed secp256k1 invariant on trial %d\n", trial);
                kng_free_tables(&tables);
                return 1;
            }
            merged++;
        }
    }

    kng_free_tables(&tables);
    if (merged != 16) {
        fprintf(stderr, "[FAIL] Canonical Min-X merge capture: %d/16 (expected 16/16)\n", merged);
        return 1;
    }
    printf("[PASS] Test 3: 7-species x 128-step curve invariant (896/896 exact) + 16/16 (100%%) Canonical Min-X merge capture\n");
    return 0;
}

/* ==================== Test 4: CRC32C Slice-by-8, Streaming Checkpoint, Peek & File Lock ==================== */

static uint32_t ref_crc32c_bitwise(uint32_t init_crc, const uint8_t *data, size_t len) {
    uint32_t crc = ~init_crc;
    for (size_t i = 0; i < len; ++i) {
        crc ^= (uint32_t)data[i];
        for (int b = 0; b < 8; ++b) {
            uint32_t mask = -(crc & 1u);
            crc = (crc >> 1u) ^ (0x82f63b78u & mask);
        }
    }
    return ~crc;
}

typedef struct {
    const uint32_t *pts;
    const uint32_t *meta;
    uint32_t        total_walkers;
} test_ckpt_soa_ro_t;

typedef struct {
    uint32_t *pts;
    uint32_t *meta;
    uint32_t  total_walkers;
} test_ckpt_soa_rw_t;

static bool test_ckpt_read_chunk(
    void *user,
    uint32_t walker_offset,
    uint32_t walker_count,
    uint32_t *pts_buf,
    uint32_t *meta_buf
) {
    const test_ckpt_soa_ro_t *src = (const test_ckpt_soa_ro_t *)user;
    uint32_t nw = src->total_walkers;
    for (uint32_t pl = 0u; pl < 8u; ++pl) {
        memcpy(pts_buf + (size_t)pl * walker_count * 4u,
               src->pts + ((size_t)pl * nw + walker_offset) * 4u,
               (size_t)walker_count * 16u);
    }
    for (uint32_t m = 0u; m < KNG_WALKER_META_WORDS; ++m) {
        memcpy(meta_buf + (size_t)m * walker_count,
               src->meta + (size_t)m * nw + walker_offset,
               (size_t)walker_count * sizeof(uint32_t));
    }
    return true;
}

static bool test_ckpt_write_chunk(
    void *user,
    uint32_t walker_offset,
    uint32_t walker_count,
    uint32_t *pts_buf,
    uint32_t *meta_buf
) {
    test_ckpt_soa_rw_t *dst = (test_ckpt_soa_rw_t *)user;
    uint32_t nw = dst->total_walkers;
    for (uint32_t pl = 0u; pl < 8u; ++pl) {
        memcpy(dst->pts + ((size_t)pl * nw + walker_offset) * 4u,
               pts_buf + (size_t)pl * walker_count * 4u,
               (size_t)walker_count * 16u);
    }
    for (uint32_t m = 0u; m < KNG_WALKER_META_WORDS; ++m) {
        memcpy(dst->meta + (size_t)m * nw + walker_offset,
               meta_buf + (size_t)m * walker_count,
               (size_t)walker_count * sizeof(uint32_t));
    }
    return true;
}

static bool files_byte_identical(const char *path_a, const char *path_b) {
    FILE *fa = fopen(path_a, "rb");
    FILE *fb = fopen(path_b, "rb");
    if (!fa || !fb) {
        if (fa) fclose(fa);
        if (fb) fclose(fb);
        return false;
    }
    uint8_t ba[4096], bb[4096];
    bool eq = true;
    for (;;) {
        size_t ra = fread(ba, 1, sizeof(ba), fa);
        size_t rb = fread(bb, 1, sizeof(bb), fb);
        if (ra != rb || (ra > 0u && memcmp(ba, bb, ra) != 0)) {
            eq = false;
            break;
        }
        if (ra == 0u) break;
    }
    fclose(fa);
    fclose(fb);
    return eq;
}

static int test_crc32c_slice8(void) {
    static const uint8_t RFC_VEC[] = "123456789";
    uint32_t rfc_got = kng_crc32c(0u, RFC_VEC, 9u);
    if (rfc_got != 0xE3069283u) {
        fprintf(stderr, "[FAIL] CRC32C RFC vector: got=0x%08x expected=0xE3069283\n", rfc_got);
        return 1;
    }
    if (kng_crc32c(0u, RFC_VEC, 0u) != 0u || kng_crc32c(0x12345678u, NULL, 0u) != 0x12345678u) {
        fprintf(stderr, "[FAIL] CRC32C empty/init vector failed\n");
        return 1;
    }

    uint8_t buf[4100];
    uint64_t rng = 0xfeedfacecafebeefULL;
    for (size_t i = 0; i < sizeof(buf); ++i) {
        buf[i] = (uint8_t)(ref_splitmix64(&rng) & 0xFFu);
    }

    for (size_t off = 0u; off < 8u; ++off) {
        for (size_t len = 0u; len <= 64u; ++len) {
            uint32_t init = (uint32_t)(off * 0x11111111u + len);
            uint32_t got  = kng_crc32c(init, buf + off, len);
            uint32_t exp  = ref_crc32c_bitwise(init, buf + off, len);
            if (got != exp) {
                fprintf(stderr, "[FAIL] CRC32C mismatch off=%zu len=%zu: got=0x%08x exp=0x%08x\n",
                        off, len, got, exp);
                return 1;
            }
        }
    }

    uint32_t big_got = kng_crc32c(0u, buf + 3, 4091u);
    uint32_t big_exp = ref_crc32c_bitwise(0u, buf + 3, 4091u);
    uint32_t chained = kng_crc32c(kng_crc32c(0u, buf + 3, 1777u), buf + 3 + 1777u, 4091u - 1777u);
    if (big_got != big_exp || chained != big_exp) {
        fprintf(stderr, "[FAIL] CRC32C large/chained mismatch\n");
        return 1;
    }
    printf("[PASS] Test 4a: Slice-by-8 CRC32C bit-exact vs bitwise reference & RFC 0xE3069283\n");
    return 0;
}

static int test_checkpoint(void) {
    char dir_tmpl[512];
    char path[600];
    char path_stream[620];
#if defined(_WIN32)
    char tmp_root[256];
    DWORD tlen = GetTempPathA((DWORD)sizeof(tmp_root), tmp_root);
    if (tlen == 0 || tlen >= sizeof(tmp_root)) return 1;
    snprintf(dir_tmpl, sizeof(dir_tmpl), "%s\\kng_verify_%lu_%llu",
             tmp_root, (unsigned long)GetCurrentProcessId(), (unsigned long long)GetTickCount64());
    if (!CreateDirectoryA(dir_tmpl, NULL)) return 1;
    snprintf(path, sizeof(path), "%s\\ckpt.bin", dir_tmpl);
    snprintf(path_stream, sizeof(path_stream), "%s\\ckpt_stream.bin", dir_tmpl);
#else
    const char *tmp_env = getenv("TMPDIR");
    if (!tmp_env || !tmp_env[0]) tmp_env = "/tmp";
    size_t tlen = strlen(tmp_env);
    while (tlen > 1u && tmp_env[tlen - 1u] == '/') tlen--;
    if (tlen >= sizeof(dir_tmpl) - 32u) return 1;
    memcpy(dir_tmpl, tmp_env, tlen);
    dir_tmpl[tlen] = '\0';
    snprintf(dir_tmpl + tlen, sizeof(dir_tmpl) - tlen, "/kng_verify_XXXXXX");
    if (!mkdtemp(dir_tmpl)) {
        fprintf(stderr, "[FAIL] mkdtemp failed\n");
        return 1;
    }
    snprintf(path, sizeof(path), "%s/ckpt.bin", dir_tmpl);
    snprintf(path_stream, sizeof(path_stream), "%s/ckpt_stream.bin", dir_tmpl);
#endif
    /* Exercise multi-chunk streaming (> KNG_CKPT_CHUNK_WALKERS = 131072) with uneven tail */
    const uint32_t nw = KNG_CKPT_CHUNK_WALKERS + 12345u;
    size_t pts_n  = (size_t)nw * KNG_WALKER_PTS_WORDS_PER_WALKER;
    size_t meta_n = (size_t)nw * KNG_WALKER_META_WORDS;
    uint32_t *pts  = (uint32_t *)malloc(pts_n * sizeof(uint32_t));
    uint32_t *meta = (uint32_t *)malloc(meta_n * sizeof(uint32_t));
    uint32_t *s_pts  = (uint32_t *)calloc(pts_n, sizeof(uint32_t));
    uint32_t *s_meta = (uint32_t *)calloc(meta_n, sizeof(uint32_t));
    if (!pts || !meta || !s_pts || !s_meta) {
        free(pts); free(meta); free(s_pts); free(s_meta);
        return 1;
    }

    for (size_t i = 0; i < pts_n; ++i)  pts[i]  = (uint32_t)(i * 2654435761u + 17u);
    for (size_t i = 0; i < meta_n; ++i) meta[i] = (uint32_t)(i * 2246822519u + 31u);

    kng_checkpoint_meta_t m_in;
    memset(&m_in, 0, sizeof(m_in));
    snprintf(m_in.puzzle_id, sizeof(m_in.puzzle_id), "%s", KNG_PUZZLE_ID);
    snprintf(m_in.epoch, sizeof(m_in.epoch), "%s", KNG_EPOCH);
    m_in.num_walkers     = nw;
    m_in.batch_base      = 123456789ULL;
    m_in.total_steps     = 9876543210ULL;
    m_in.total_dps       = 42ULL;
    m_in.total_micro_dps = 314ULL;

    int rc = 0;
    kng_file_lock_t lock1, lock2;
    if (!kng_file_lock_acquire(&lock1, path) || !lock1.locked) {
        fprintf(stderr, "[FAIL] kng_file_lock_acquire failed\n");
        rc = 1;
        goto cleanup;
    }
    if (kng_file_lock_acquire(&lock2, path)) {
        fprintf(stderr, "[FAIL] concurrent second lock unexpectedly succeeded!\n");
        kng_file_lock_release(&lock2);
        kng_file_lock_release(&lock1);
        rc = 1;
        goto cleanup;
    }
    kng_file_lock_release(&lock1);
    if (!kng_file_lock_acquire(&lock2, path)) {
        fprintf(stderr, "[FAIL] re-acquire after lock release failed\n");
        rc = 1;
        goto cleanup;
    }

    if (!kng_checkpoint_save(path, &m_in, pts, pts_n, meta, meta_n)) {
        fprintf(stderr, "[FAIL] checkpoint save failed\n");
        rc = 1;
        goto cleanup;
    }

    test_ckpt_soa_ro_t ro_ctx = { pts, meta, nw };
    if (!kng_checkpoint_save_streamed(path_stream, &m_in, test_ckpt_read_chunk, &ro_ctx)) {
        fprintf(stderr, "[FAIL] checkpoint save_streamed failed\n");
        rc = 1;
        goto cleanup;
    }

    if (!files_byte_identical(path, path_stream)) {
        fprintf(stderr, "[FAIL] streamed checkpoint file differs from kng_checkpoint_save!\n");
        rc = 1;
        goto cleanup;
    }

    kng_checkpoint_meta_t m_peek;
    if (!kng_checkpoint_peek(path_stream, KNG_PUZZLE_ID, KNG_EPOCH, &m_peek) ||
        m_peek.num_walkers != nw ||
        m_peek.batch_base != m_in.batch_base ||
        m_peek.total_steps != m_in.total_steps ||
        m_peek.total_dps != m_in.total_dps ||
        m_peek.total_micro_dps != m_in.total_micro_dps) {
        fprintf(stderr, "[FAIL] kng_checkpoint_peek mismatch\n");
        rc = 1;
        goto cleanup;
    }
    if (kng_checkpoint_peek(path_stream, KNG_PUZZLE_ID, "wrong-epoch-v0", &m_peek)) {
        fprintf(stderr, "[FAIL] kng_checkpoint_peek accepted wrong epoch\n");
        rc = 1;
        goto cleanup;
    }

    kng_checkpoint_meta_t m_out;
    uint32_t *r_pts = NULL, *r_meta = NULL;
    size_t r_pts_n = 0, r_meta_n = 0;
    if (!kng_checkpoint_load(path, KNG_PUZZLE_ID, KNG_EPOCH, &m_out,
                             &r_pts, &r_pts_n, &r_meta, &r_meta_n)) {
        fprintf(stderr, "[FAIL] checkpoint reload failed\n");
        rc = 1;
        goto cleanup;
    }
    if (r_pts_n != pts_n || r_meta_n != meta_n ||
        memcmp(pts, r_pts, pts_n * sizeof(uint32_t)) != 0 ||
        memcmp(meta, r_meta, meta_n * sizeof(uint32_t)) != 0 ||
        m_out.batch_base != m_in.batch_base ||
        m_out.total_steps != m_in.total_steps ||
        m_out.total_dps != m_in.total_dps) {
        fprintf(stderr, "[FAIL] checkpoint round-trip mismatch\n");
        free(r_pts); free(r_meta);
        rc = 1;
        goto cleanup;
    }
    free(r_pts); free(r_meta);

    test_ckpt_soa_rw_t rw_ctx = { s_pts, s_meta, nw };
    kng_checkpoint_meta_t m_stream_out;
    if (!kng_checkpoint_load_streamed(path_stream, KNG_PUZZLE_ID, KNG_EPOCH,
                                      &m_stream_out, test_ckpt_write_chunk, &rw_ctx) ||
        memcmp(pts, s_pts, pts_n * sizeof(uint32_t)) != 0 ||
        memcmp(meta, s_meta, meta_n * sizeof(uint32_t)) != 0 ||
        m_stream_out.total_steps != m_in.total_steps) {
        fprintf(stderr, "[FAIL] checkpoint load_streamed mismatch\n");
        rc = 1;
        goto cleanup;
    }

    /* Epoch mismatch must be rejected */
    if (kng_checkpoint_load(path, KNG_PUZZLE_ID, "wrong-epoch-v0", &m_out,
                            &r_pts, &r_pts_n, &r_meta, &r_meta_n)) {
        fprintf(stderr, "[FAIL] checkpoint accepted wrong epoch!\n");
        free(r_pts); free(r_meta);
        rc = 1;
        goto cleanup;
    }

    /* Flip 1 bit in payload -> CRC32C MUST reject in both load & load_streamed! */
    FILE *fp = fopen(path, "r+b");
    if (fp) {
        if (fseek(fp, 256L, SEEK_SET) == 0) {
            int ch = fgetc(fp);
            if (ch != EOF && fseek(fp, 256L, SEEK_SET) == 0) {
                fputc(ch ^ 0x01, fp);
            }
        }
        fclose(fp);
    }
    if (kng_checkpoint_load(path, KNG_PUZZLE_ID, KNG_EPOCH, &m_out,
                            &r_pts, &r_pts_n, &r_meta, &r_meta_n)) {
        fprintf(stderr, "[FAIL] checkpoint failed to detect 1-bit CRC32C corruption!\n");
        free(r_pts); free(r_meta);
        rc = 1;
        goto cleanup;
    }
    if (kng_checkpoint_load_streamed(path, KNG_PUZZLE_ID, KNG_EPOCH,
                                     &m_stream_out, test_ckpt_write_chunk, &rw_ctx)) {
        fprintf(stderr, "[FAIL] load_streamed failed to detect 1-bit CRC32C corruption!\n");
        rc = 1;
        goto cleanup;
    }

    printf("[PASS] Test 4b: Byte-exact streamed checkpoint (%u walkers) + peek + file lock + CRC32C corruption rejection\n", nw);

cleanup:
    kng_file_lock_release(&lock2);
    if (lock2.lock_path[0]) remove(lock2.lock_path);
    remove(path);
    remove(path_stream);
#if defined(_WIN32)
    RemoveDirectoryA(dir_tmpl);
#else
    rmdir(dir_tmpl);
#endif
    free(pts);
    free(meta);
    free(s_pts);
    free(s_meta);
    return rc;
}

/* ==================== Test 5: Safety Watchdog PI Thermal Governor Simulation ==================== */

static int test_safety_watchdog(void) {
    kng_watchdog_t wd;

    /* 1. Rig profile MUST be rejected without explicit opt-in */
    if (kng_watchdog_init(&wd, KNG_PROFILE_RIG, false, 0, false, NULL, 0)) {
        fprintf(stderr, "[FAIL] rig profile accepted without --i-accept-rig-mode\n");
        return 1;
    }

    /* 2. Balanced profile: 65% max duty, target 72C, hard pause 80C, resume <= 69C */
    if (!kng_watchdog_init(&wd, KNG_PROFILE_BALANCED, false, 0, false, NULL, 0)) {
        fprintf(stderr, "[FAIL] balanced watchdog init failed\n");
        return 1;
    }

    /* 2a. Fail-safe check when NVML is unavailable -> <= 45% duty */
    kng_telemetry_t no_nvml = { false, false, false, false, false, 0, 0, 0, 0, false };
    kng_watchdog_action_t act = kng_watchdog_step(&wd, &no_nvml, 1000ULL);
    if (act != KNG_WD_RUN || wd.current_duty > KNG_FAILSAFE_DUTY_CAP + 1e-9) {
        fprintf(stderr, "[FAIL] NVML-unavailable fail-safe duty=%.3f (>0.45)\n", wd.current_duty);
        kng_watchdog_shutdown(&wd);
        return 1;
    }

    /* 2b. Thermal trajectory: 65C (cool) -> 75C (throttling) -> 83C (30s pause) -> 68C (resume) */
    kng_telemetry_t t65 = { true, true, true, true, true, 65, 45, 140000, 65, false };
    for (uint64_t t = 2000ULL; t <= 12000ULL; t += 1000ULL) {
        act = kng_watchdog_step(&wd, &t65, t);
        if (act != KNG_WD_RUN) { fprintf(stderr, "[FAIL] paused unexpectedly at 65C\n"); return 1; }
    }
    double duty_at_65 = wd.current_duty;
    if (fabs(duty_at_65 - 0.65) > 0.01) {
        fprintf(stderr, "[FAIL] expected duty ~0.65 at 65C, got %.3f\n", duty_at_65);
        return 1;
    }

    kng_telemetry_t t75 = { true, true, true, true, true, 75, 65, 165000, 70, false };
    for (uint64_t t = 13000ULL; t <= 18000ULL; t += 1000ULL) {
        act = kng_watchdog_step(&wd, &t75, t);
        if (act != KNG_WD_RUN) { fprintf(stderr, "[FAIL] hard paused prematurely at 75C\n"); return 1; }
    }
    double duty_at_75 = wd.current_duty;
    if (duty_at_75 >= duty_at_65 - 0.10) {
        fprintf(stderr, "[FAIL] PI governor failed to throttle at 75C (duty %.3f -> %.3f)\n",
                duty_at_65, duty_at_75);
        return 1;
    }

    /* Hit 83C -> MUST enter 30s thermal pause */
    kng_telemetry_t t83 = { true, true, true, true, true, 83, 85, 180000, 95, false };
    act = kng_watchdog_step(&wd, &t83, 19000ULL);
    if (act != KNG_WD_PAUSE_THERMAL || wd.current_duty != 0.0) {
        fprintf(stderr, "[FAIL] 83C did not trigger KNG_WD_PAUSE_THERMAL\n");
        return 1;
    }

    /* At t=30s (only 11s into 30s pause), even if 68C, MUST stay paused! */
    kng_telemetry_t t68 = { true, true, true, true, true, 68, 50, 40000, 0, false };
    act = kng_watchdog_step(&wd, &t68, 30000ULL);
    if (act != KNG_WD_PAUSE_THERMAL) {
        fprintf(stderr, "[FAIL] resumed before 30s cooldown expired!\n");
        return 1;
    }

    /* At t=50s (31s elapsed) and 68C (<= 69C resume threshold) -> MUST resume gently */
    act = kng_watchdog_step(&wd, &t68, 50000ULL);
    if (act != KNG_WD_RUN || wd.current_duty <= 0.0 || wd.current_duty > 0.36) {
        fprintf(stderr, "[FAIL] failed gentle resume at 68C after 30s (act=%d, duty=%.3f)\n",
                (int)act, wd.current_duty);
        return 1;
    }

    /* 2c. 0-RPM Fan fault at 66C -> MUST trigger KNG_WD_PAUSE_FAN_FAULT */
    kng_telemetry_t fan0 = { true, true, true, true, true, 66, 0, 120000, 60, false };
    act = kng_watchdog_step(&wd, &fan0, 51000ULL);
    if (act != KNG_WD_PAUSE_FAN_FAULT || wd.current_duty != 0.0) {
        fprintf(stderr, "[FAIL] 0-RPM fan at 66C did not trigger KNG_WD_PAUSE_FAN_FAULT\n");
        return 1;
    }

    /* 2d. Battery guard -> MUST trigger KNG_WD_PAUSE_BATTERY */
    kng_telemetry_t batt = { true, true, true, true, true, 55, 30, 50000, 40, true };
    act = kng_watchdog_step(&wd, &batt, 90000ULL);
    if (act != KNG_WD_PAUSE_BATTERY || wd.current_duty != 0.0) {
        fprintf(stderr, "[FAIL] battery guard did not pause\n");
        return 1;
    }

    /* 2e. WDDM TDR slice cap tuner: 55ms slice MUST immediately cut steps; NaN/0ms MUST back off */
    uint32_t s_tuned = kng_watchdog_tune_steps(&wd, 100u, 55.0, 1u, 1024u);
    if (s_tuned >= 60u) {
        fprintf(stderr, "[FAIL] slice tuner did not back off fast on 55ms slice (got %u)\n", s_tuned);
        kng_watchdog_shutdown(&wd);
        return 1;
    }
    uint32_t s_nan = kng_watchdog_tune_steps(&wd, 100u, (double)NAN, 1u, 1024u);
    uint32_t s_zero = kng_watchdog_tune_steps(&wd, 100u, 0.0, 1u, 1024u);
    if (s_nan >= 100u || s_zero >= 100u) {
        fprintf(stderr, "[FAIL] slice tuner failed to back off on NaN/0ms (%u, %u)\n", s_nan, s_zero);
        kng_watchdog_shutdown(&wd);
        return 1;
    }

    /* 2f. Fail-closed emergency thermal/fan-fault regressions across transient NVML errors & battery toggles */
    {
        kng_watchdog_t wd_reg;
        if (!kng_watchdog_init(&wd_reg, KNG_PROFILE_BALANCED, false, 0, false, NULL, 0)) return 1;
        /* Case 1: Thermal 83C -> nvml=0 -> 79C (must remain PAUSE_THERMAL at 0 duty!) */
        kng_telemetry_t hot = { true, true, true, true, true, 83, 60, 0, 0, false };
        if (kng_watchdog_step(&wd_reg, &hot, 10000ULL) != KNG_WD_PAUSE_THERMAL || wd_reg.current_duty != 0.0) {
            fprintf(stderr, "[FAIL] wd regression Case 1 entry failed\n");
            return 1;
        }
        if (kng_watchdog_step(&wd_reg, &no_nvml, 11000ULL) != KNG_WD_PAUSE_THERMAL || wd_reg.current_duty != 0.0) {
            fprintf(stderr, "[FAIL] wd regression Case 1 nvml=0 failed open!\n");
            return 1;
        }
        kng_telemetry_t warm = { true, true, true, true, true, 79, 60, 0, 0, false };
        if (kng_watchdog_step(&wd_reg, &warm, 12000ULL) != KNG_WD_PAUSE_THERMAL || wd_reg.current_duty != 0.0) {
            fprintf(stderr, "[FAIL] wd regression Case 1 resumed prematurely at 79C!\n");
            return 1;
        }

        /* Case 2: Fan fault 66C/0% -> nvml=0 -> 64C/0% (must remain PAUSE_FAN_FAULT at 0 duty!) */
        kng_watchdog_t wd_fan;
        if (!kng_watchdog_init(&wd_fan, KNG_PROFILE_BALANCED, false, 0, false, NULL, 0)) return 1;
        kng_telemetry_t fan_bad = { true, true, true, true, true, 66, 0, 0, 0, false };
        if (kng_watchdog_step(&wd_fan, &fan_bad, 50000ULL) != KNG_WD_PAUSE_FAN_FAULT || wd_fan.current_duty != 0.0) {
            fprintf(stderr, "[FAIL] wd regression Case 2 entry failed\n");
            return 1;
        }
        if (kng_watchdog_step(&wd_fan, &no_nvml, 51000ULL) != KNG_WD_PAUSE_FAN_FAULT || wd_fan.current_duty != 0.0) {
            fprintf(stderr, "[FAIL] wd regression Case 2 nvml=0 failed open!\n");
            return 1;
        }
        kng_telemetry_t fan_still0 = { true, true, true, true, true, 64, 0, 0, 0, false };
        if (kng_watchdog_step(&wd_fan, &fan_still0, 52000ULL) != KNG_WD_PAUSE_FAN_FAULT || wd_fan.current_duty != 0.0) {
            fprintf(stderr, "[FAIL] wd regression Case 2 resumed with 0%% fan!\n");
            return 1;
        }

        /* Case 3: Thermal 83C -> battery toggle -> AC return at 79C (must remain PAUSE_THERMAL!) */
        kng_watchdog_t wd_bat;
        if (!kng_watchdog_init(&wd_bat, KNG_PROFILE_BALANCED, false, 0, false, NULL, 0)) return 1;
        if (kng_watchdog_step(&wd_bat, &hot, 100000ULL) != KNG_WD_PAUSE_THERMAL) {
            fprintf(stderr, "[FAIL] wd regression Case 3 entry failed\n");
            return 1;
        }
        kng_telemetry_t batt_hot = { true, true, true, true, true, 81, 60, 0, 0, true };
        if (kng_watchdog_step(&wd_bat, &batt_hot, 101000ULL) != KNG_WD_PAUSE_BATTERY || wd_bat.current_duty != 0.0) {
            fprintf(stderr, "[FAIL] wd regression Case 3 battery toggle failed\n");
            return 1;
        }
        if (kng_watchdog_step(&wd_bat, &warm, 102000ULL) != KNG_WD_PAUSE_THERMAL || wd_bat.current_duty != 0.0) {
            fprintf(stderr, "[FAIL] wd regression Case 3 battery flicker canceled thermal latch!\n");
            return 1;
        }
        kng_watchdog_shutdown(&wd_reg);
        kng_watchdog_shutdown(&wd_fan);
        kng_watchdog_shutdown(&wd_bat);
    }

    /* 2g. ignore_fan_zero skips 0-RPM fault at 66C while STILL enforcing hard_pause_c */
    {
        kng_watchdog_t wd_ig;
        if (!kng_watchdog_init(&wd_ig, KNG_PROFILE_BALANCED, false, 0, false, NULL, 0)) return 1;
        if (wd_ig.ignore_fan_zero) {
            fprintf(stderr, "[FAIL] ignore_fan_zero did not default to false\n");
            kng_watchdog_shutdown(&wd_ig);
            return 1;
        }
        kng_watchdog_set_ignore_fan_zero(&wd_ig, true);
        kng_telemetry_t fan0_66 = { true, true, true, true, true, 66, 0, 120000, 70, false };
        if (kng_watchdog_step(&wd_ig, &fan0_66, 10000ULL) != KNG_WD_RUN || wd_ig.current_duty <= 0.0) {
            fprintf(stderr, "[FAIL] ignore_fan_zero=true paused on 0-RPM fan at 66C\n");
            kng_watchdog_shutdown(&wd_ig);
            return 1;
        }
        kng_telemetry_t fan0_80 = { true, true, true, true, true, 80, 0, 140000, 90, false };
        if (kng_watchdog_step(&wd_ig, &fan0_80, 11000ULL) != KNG_WD_PAUSE_THERMAL || wd_ig.current_duty != 0.0) {
            fprintf(stderr, "[FAIL] ignore_fan_zero=true failed to enforce hard_pause_c at 80C\n");
            kng_watchdog_shutdown(&wd_ig);
            return 1;
        }
        kng_watchdog_shutdown(&wd_ig);
    }

    kng_watchdog_shutdown(&wd);
    printf("[PASS] Test 5: Safety Watchdog (rig opt-in, <=45%% fail-safe, PI 65C[%.0f%%]->75C[%.0f%%]->83C[PAUSE]->68C[RESUME], 0-RPM fan fault + ignore_fan_zero, battery guard, fail-closed regressions, TDR tuner)\n",
           duty_at_65 * 100.0, duty_at_75 * 100.0);
    return 0;
}

/* ==================== Test 6: Exact CUDA 32-bit Limb Mul + Reduce512 Parity ==================== */

static void cuda_ref_fe_norm(kng_fe256_t *r, const kng_fe256_t *a) {
    uint32_t t[8];
    uint64_t c = (uint64_t)a->d[0] + 0x3d1ULL; t[0] = (uint32_t)c; c >>= 32;
    c += (uint64_t)a->d[1] + 1ULL;             t[1] = (uint32_t)c; c >>= 32;
    for (int i = 2; i < 8; ++i) {
        c += (uint64_t)a->d[i]; t[i] = (uint32_t)c; c >>= 32;
    }
    if (c != 0ULL) {
        for (int i = 0; i < 8; ++i) r->d[i] = t[i];
    } else {
        *r = *a;
    }
}

static void cuda_ref_fe_mul(kng_fe256_t *out, const kng_fe256_t *a, const kng_fe256_t *b) {
    /* Exact 32-bit limb mirror of cuda_backend.cu mul_row_add + fe_reduce_512_dev */
    uint32_t p[16] = {0};
    for (int i = 0; i < 8; ++i) {
        uint64_t carry = 0;
        for (int j = 0; j < 8; ++j) {
            uint64_t prod = (uint64_t)a->d[j] * (uint64_t)b->d[i] + (uint64_t)p[i + j] + carry;
            p[i + j] = (uint32_t)prod;
            carry = prod >> 32;
        }
        p[i + 8] = (uint32_t)carry;
    }

    uint32_t t[8];
    uint64_t c = 0;
    for (int i = 0; i < 8; ++i) {
        uint64_t v = (uint64_t)p[i] + (uint64_t)p[8 + i] * 977ULL + c;
        t[i] = (uint32_t)v;
        c = v >> 32;
    }
    /* Add (hi << 32) */
    uint64_t c2 = 0;
    for (int i = 0; i < 7; ++i) {
        uint64_t v = (uint64_t)t[i + 1] + (uint64_t)p[8 + i] + c2;
        t[i + 1] = (uint32_t)v;
        c2 = v >> 32;
    }
    uint64_t carry_top = c + (uint64_t)p[15] + c2;
    uint64_t c977 = carry_top * 977ULL;
    uint32_t f0 = (uint32_t)c977;
    uint32_t f1 = (uint32_t)(c977 >> 32);
    uint32_t c_lo = (uint32_t)carry_top;
    uint32_t c_hi = (uint32_t)(carry_top >> 32);

    uint64_t ov = 0;
    uint64_t s = (uint64_t)t[0] + f0;          t[0] = (uint32_t)s; ov = s >> 32;
    s = (uint64_t)t[1] + f1 + ov;              t[1] = (uint32_t)s; ov = s >> 32;
    for (int i = 2; i < 8; ++i) {
        s = (uint64_t)t[i] + ov;               t[i] = (uint32_t)s; ov = s >> 32;
    }
    uint64_t ov2 = 0;
    s = (uint64_t)t[1] + c_lo;                 t[1] = (uint32_t)s; ov2 = s >> 32;
    s = (uint64_t)t[2] + c_hi + ov2;           t[2] = (uint32_t)s; ov2 = s >> 32;
    for (int i = 3; i < 8; ++i) {
        s = (uint64_t)t[i] + ov2;              t[i] = (uint32_t)s; ov2 = s >> 32;
    }
    if ((ov + ov2) != 0ULL) {
        uint64_t w = (uint64_t)t[0] + 0x3d1ULL; t[0] = (uint32_t)w; w >>= 32;
        w += (uint64_t)t[1] + 1ULL;             t[1] = (uint32_t)w; w >>= 32;
        for (int i = 2; i < 8; ++i) {
            w += (uint64_t)t[i]; t[i] = (uint32_t)w; w >>= 32;
        }
    }
    kng_fe256_t tmp;
    memcpy(tmp.d, t, sizeof(t));
    cuda_ref_fe_norm(out, &tmp);
}

static inline uint32_t ref_umulhi32(uint32_t a, uint32_t b) {
    return (uint32_t)(((uint64_t)a * (uint64_t)b) >> 32);
}

/* Exact host mirror of CUDA/WebGPU 1-layer 20-IMAD carry-free 32-bit Limb-7 Solinas MSB sign oracle */
static int cuda_ref_limb7_msb_sign(
    const kng_fe256_t *b_signed,
    const kng_fe256_t *a,
    const kng_fe256_t *b,
    uint32_t *out_fallbacks
) {
    const uint32_t a0 = a->d[0], a1 = a->d[1], a2 = a->d[2], a3 = a->d[3];
    const uint32_t a4 = a->d[4], a5 = a->d[5], a6 = a->d[6], a7 = a->d[7];
    const uint32_t b0 = b->d[0], b1 = b->d[1], b2 = b->d[2], b3 = b->d[3];
    const uint32_t b4 = b->d[4], b5 = b->d[5], b6 = b->d[6], b7 = b->d[7];

    uint32_t w7 = b_signed->d[7]
                + a0 * b7 + a1 * b6 + a2 * b5 + a3 * b4
                + a4 * b3 + a5 * b2 + a6 * b1 + a7 * b0
                + ref_umulhi32(a0, b6) + ref_umulhi32(a1, b5) + ref_umulhi32(a2, b4)
                + ref_umulhi32(a3, b3) + ref_umulhi32(a4, b2) + ref_umulhi32(a5, b1)
                + ref_umulhi32(a6, b0) + ref_umulhi32(a6, b7) + ref_umulhi32(a7, b6);
    const uint32_t p77_lo = a7 * b7;
    const uint32_t p77_hi = ref_umulhi32(a7, b7);
    w7 += p77_lo + p77_hi * 977u + ref_umulhi32(p77_lo, 977u);

    if (((w7 + 2048u) & 0x7FFFFFFFu) <= 2048u) {
        if (out_fallbacks) (*out_fallbacks)++;
        kng_fe256_t ab, u, y;
        cuda_ref_fe_mul(&ab, a, b);
        kng_fe_add(&u, b_signed, &ab);
        kng_fe_neg(&y, &u);
        if (kng_fe_is_zero(&y)) return 0;
        return kng_fe_le_half_p(&y) ? 1 : -1;
    }
    return (w7 >= 0x80000000u) ? 1 : -1;
}

static int test_cuda_fe_reduce_parity(void) {
    static const char *EDGES[6] = {
        "0000000000000000000000000000000000000000000000000000000000000000",
        "0000000000000000000000000000000000000000000000000000000000000001",
        "fffffffffffffffffffffffffffffffffffffffffffffffffffffffefffffc2e", /* p - 1 */
        "fffffffffffffffffffffffffffffffffffffffffffffffffffffffefffffc2d", /* p - 2 */
        "8000000000000000000000000000000000000000000000000000000000000000",
        "79be667ef9dcbbac55a06295ce870b07029bfcdb2dce28d959f2815b16f81798"  /* Gx */
    };
    kng_fe256_t edges[6];
    for (int i = 0; i < 6; ++i) kng_fe_from_hex(&edges[i], EDGES[i]);

    int checked = 0;
    for (int i = 0; i < 6; ++i) {
        for (int j = 0; j < 6; ++j) {
            kng_fe256_t r_host, r_cuda;
            kng_fe_mul(&r_host, &edges[i], &edges[j]);
            cuda_ref_fe_mul(&r_cuda, &edges[i], &edges[j]);
            if (!kng_fe_eq(&r_host, &r_cuda)) {
                fprintf(stderr, "[FAIL] CUDA fe_reduce_512 edge mismatch (%d,%d)\n", i, j);
                return 1;
            }
            checked++;
        }
    }
    uint64_t rng = 0xdeadbeefcafebabeULL;
    for (int i = 0; i < 220; ++i) {
        kng_fe256_t a, b, r_host, r_cuda;
        for (int w = 0; w < 8; ++w) {
            a.d[w] = (uint32_t)ref_splitmix64(&rng);
            b.d[w] = (uint32_t)ref_splitmix64(&rng);
        }
        cuda_ref_fe_norm(&a, &a);
        cuda_ref_fe_norm(&b, &b);
        kng_fe_mul(&r_host, &a, &b);
        cuda_ref_fe_mul(&r_cuda, &a, &b);
        if (!kng_fe_eq(&r_host, &r_cuda)) {
            fprintf(stderr, "[FAIL] CUDA fe_reduce_512 random mismatch #%d\n", i);
            return 1;
        }
        checked++;
    }
    /* Also verify 100,000 random + adversarial boundary triples of the 20-IMAD Limb-7 MSB Sign Oracle */
    uint32_t l7_fb = 0u;
    for (int i = 0; i < 100000; ++i) {
        kng_fe256_t bs, a, b, a_norm, b_norm, ab, u, y;
        for (int w = 0; w < 8; ++w) {
            bs.d[w] = (uint32_t)ref_splitmix64(&rng);
            a.d[w]  = (uint32_t)ref_splitmix64(&rng);
            b.d[w]  = (uint32_t)ref_splitmix64(&rng);
        }
        cuda_ref_fe_norm(&bs, &bs);
        if (i < 64) {
            /* Adversarial boundary cases: unnormalized [p, 2^256-1] operands & y near 0 / HALF_P */
            if ((i & 3) == 0) {
                for (int w = 2; w < 8; ++w) a.d[w] = 0xffffffffu;
                a.d[1] = 0xffffffffu;
                a.d[0] = 0xfffffc2fu + (uint32_t)i;
            } else if ((i & 3) == 1) {
                /* Force y_raw in {0, 1, HALF_P, HALF_P + 1, p - 1} */
                cuda_ref_fe_norm(&a_norm, &a);
                cuda_ref_fe_norm(&b_norm, &b);
                kng_fe_mul(&ab, &a_norm, &b_norm);
                kng_fe256_t target_y;
                kng_fe_zero(&target_y);
                if (i < 16) target_y.d[0] = 0u;
                else if (i < 32) target_y.d[0] = 1u;
                else {
                    target_y.d[0] = 0x7ffffe17u + (uint32_t)(i & 1);
                    for (int w = 1; w < 7; ++w) target_y.d[w] = 0xffffffffu;
                    target_y.d[7] = 0x7fffffffu;
                }
                kng_fe_neg(&u, &target_y);
                kng_fe_sub(&bs, &u, &ab);
            }
        }
        a_norm = a;
        b_norm = b;
        cuda_ref_fe_norm(&a_norm, &a_norm);
        cuda_ref_fe_norm(&b_norm, &b_norm);
        kng_fe_mul(&ab, &a_norm, &b_norm);
        kng_fe_add(&u, &bs, &ab);
        kng_fe_neg(&y, &u);
        int exp_sgn = kng_fe_is_zero(&y) ? 0 : (kng_fe_le_half_p(&y) ? 1 : -1);
        int got_sgn = cuda_ref_limb7_msb_sign(&bs, &a, &b, &l7_fb);
        if (got_sgn != exp_sgn) {
            fprintf(stderr, "[FAIL] Limb-7 20-IMAD MSB sign oracle mismatch #%d (got=%d exp=%d)\n",
                    i, got_sgn, exp_sgn);
            return 1;
        }
    }
    printf("[PASS] Test 6: %d/%d CUDA 32-bit mul+reduce512 & 100000/100000 Limb-7 20-IMAD MSB sign vectors bit-exact (cold_fb=%u)\n",
           checked, checked, l7_fb);
    return 0;
}

/* ==================== Test 7: RFC 8032 Ed25519 Verification & Pinned Key ==================== */

static bool hex_to_bytes_exact(uint8_t *out, size_t n, const char *hex) {
    if (!hex || strlen(hex) != n * 2u) return false;
    for (size_t i = 0; i < n; ++i) {
        unsigned int v = 0;
        for (int k = 0; k < 2; ++k) {
            char c = hex[i * 2u + (size_t)k];
            unsigned int nib = 0;
            if (c >= '0' && c <= '9') nib = (unsigned int)(c - '0');
            else if (c >= 'a' && c <= 'f') nib = (unsigned int)(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') nib = (unsigned int)(c - 'A' + 10);
            else return false;
            v = (v << 4) | nib;
        }
        out[i] = (uint8_t)v;
    }
    return true;
}

static int test_ed25519_vectors(void) {
    static const char *PK1 = "d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a";
    static const char *SG1 = "e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e06522490155"
                             "5fb8821590a33bacc61e39701cf9b46bd25bf5f0595bbe24655141438e7a100b";
    static const char *PK2 = "3d4017c3e843895a92b70aa74d1b7ebc9c982ccf2ec4968cc0cd55f12af4660c";
    static const char *SG2 = "92a009a9f0d4cab8720e820b5f642540a2b27b5416503f8fb3762223ebdb69da"
                             "085ac1e43e15996e458f3613d0f11d8c387b2eaeb4302aeeb00d291612bb0c00";
    static const char *PK3 = "fc51cd8e6218a1a38da47ed00230f0580816ed13ba3303ac5deb911548908025";
    static const char *SG3 = "6291d657deec24024827e69c3abe01a30ce548a284743a445e3680d7db5ac3ac"
                             "18ff9b538d16f290ae67f760984dc6594a7c15e9716ed28dc027beceea1ec40a";

    uint8_t pk[32], sig[64];
    if (!hex_to_bytes_exact(pk, 32, PK1) || !hex_to_bytes_exact(sig, 64, SG1) ||
        !ed_verify_sig(sig, (const uint8_t *)"", 0u, pk)) {
        fprintf(stderr, "[FAIL] Ed25519 RFC 8032 TEST 1 failed\n");
        return 1;
    }
    /* Flip 1 bit in signature -> must reject */
    sig[0] ^= 0x01u;
    if (ed_verify_sig(sig, (const uint8_t *)"", 0u, pk)) {
        fprintf(stderr, "[FAIL] Ed25519 accepted mutated TEST 1 sig\n");
        return 1;
    }
    sig[0] ^= 0x01u;
    /* S >= L malleability check: set S = L -> must reject */
    static const uint8_t L_BYTES[32] = {
        0xed, 0xd3, 0xf5, 0x5c, 0x1a, 0x63, 0x12, 0x58,
        0xd6, 0x9c, 0xf7, 0xa2, 0xde, 0xf9, 0xde, 0x14,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10
    };
    memcpy(sig + 32, L_BYTES, 32);
    if (ed_verify_sig(sig, (const uint8_t *)"", 0u, pk)) {
        fprintf(stderr, "[FAIL] Ed25519 accepted non-canonical S = L\n");
        return 1;
    }

    const uint8_t msg2[1] = { 0x72u };
    if (!hex_to_bytes_exact(pk, 32, PK2) || !hex_to_bytes_exact(sig, 64, SG2) ||
        !ed_verify_sig(sig, msg2, 1u, pk)) {
        fprintf(stderr, "[FAIL] Ed25519 RFC 8032 TEST 2 failed\n");
        return 1;
    }

    const uint8_t msg3[2] = { 0xafu, 0x82u };
    if (!hex_to_bytes_exact(pk, 32, PK3) || !hex_to_bytes_exact(sig, 64, SG3) ||
        !ed_verify_sig(sig, msg3, 2u, pk)) {
        fprintf(stderr, "[FAIL] Ed25519 RFC 8032 TEST 3 failed\n");
        return 1;
    }

    /* Verify pinned pool receipt pubkey Base64 -> hex -> keyId match */
    uint8_t pinned_pk[32], expected_pk[32];
    size_t pinned_len = 0;
    if (!ed_b64_decode(KNG_RECEIPT_PUBKEY_B64, strlen(KNG_RECEIPT_PUBKEY_B64),
                       pinned_pk, sizeof(pinned_pk), &pinned_len) ||
        pinned_len != 32u ||
        !hex_to_bytes_exact(expected_pk, 32, KNG_RECEIPT_PUBKEY_HEX) ||
        memcmp(pinned_pk, expected_pk, 32) != 0) {
        fprintf(stderr, "[FAIL] Pinned receipt pubkey Base64/Hex mismatch\n");
        return 1;
    }
    char pk_hash_hex[65];
    ed_sha256_hex(pk_hash_hex, pinned_pk, 32u);
    char derived_kid[32];
    snprintf(derived_kid, sizeof(derived_kid), "ed25519-%.16s", pk_hash_hex);
    if (strcmp(derived_kid, KNG_RECEIPT_KEY_ID) != 0) {
        fprintf(stderr, "[FAIL] Pinned receipt keyId mismatch (%s vs %s)\n",
                derived_kid, KNG_RECEIPT_KEY_ID);
        return 1;
    }

    printf("[PASS] Test 7: RFC 8032 Ed25519 TEST 1/2/3 + malleability rejection + pinned pool keyId exact\n");
    return 0;
}

/* ==================== Test 8: Semver Compare Edge Cases ==================== */

static int test_semver_compare(void) {
    struct {
        const char *a;
        const char *b;
        int expected;
    } cases[] = {
        { "0.2.0", "0.2.0", 0 },
        { "v0.2.0", "V0.2.0", 0 },
        { "0.2.0", "0.2.1", -1 },
        { "0.3.0", "0.2.9", 1 },
        { "0.10.0", "0.2.0", 1 },
        { "1.0", "1.0.0", 0 },
        { "2", "1.9.9", 1 },
        { "1.0.0-rc1", "1.0.0", -1 },
        { "1.0.0-alpha.2", "1.0.0-alpha.10", -1 },
        { "1.2.3+build45", "1.2.3", 0 },
        { NULL, NULL, 0 },
        { "", "0.1.0", -1 },
        { "0.1.0", "invalid", 1 },
        { "1..2", "abc", 0 },
        { "1.2.3.4", "1.2.3", -1 }
    };
    size_t n = sizeof(cases) / sizeof(cases[0]);
    for (size_t i = 0; i < n; ++i) {
        int got = kng_semver_compare(cases[i].a, cases[i].b);
        if (got != cases[i].expected) {
            fprintf(stderr, "[FAIL] semver_compare(\"%s\", \"%s\") = %d (expected %d)\n",
                    cases[i].a ? cases[i].a : "NULL",
                    cases[i].b ? cases[i].b : "NULL",
                    got, cases[i].expected);
            return 1;
        }
    }
    printf("[PASS] Test 8: %zu/%zu kng_semver_compare edge cases exact\n", n, n);
    return 0;
}

/* ==================== Test 9: Multi-GPU Supervisor Helpers ==================== */

static int test_supervisor_helpers(void) {
    kng_gpu_device_info_t devs[3];
    memset(devs, 0, sizeof(devs));
    devs[0].device_index = 0;
    snprintf(devs[0].name, sizeof(devs[0].name), "NVIDIA GeForce GTX 1070 Ti");
    snprintf(devs[0].pci_bus_id, sizeof(devs[0].pci_bus_id), "0000:04:00.0");
    devs[1].device_index = 1;
    snprintf(devs[1].name, sizeof(devs[1].name), "NVIDIA GeForce RTX 2070");
    snprintf(devs[1].pci_bus_id, sizeof(devs[1].pci_bus_id), "0000:07:00.0");
    devs[2].device_index = 2;
    snprintf(devs[2].name, sizeof(devs[2].name), "NVIDIA RTX 4090");
    snprintf(devs[2].pci_bus_id, sizeof(devs[2].pci_bus_id), "0000:0a:00.0");

    int sel[8];
    char err[128];

    /* 1. --devices parsing: all, indices, substrings, deduplication, order preservation */
    int n = kng_sup_parse_devices_spec("all", devs, 3, sel, 8, err, sizeof(err));
    if (n != 3 || sel[0] != 0 || sel[1] != 1 || sel[2] != 2) {
        fprintf(stderr, "[FAIL] parse_devices('all') returned %d (%s)\n", n, err);
        return 1;
    }
    n = kng_sup_parse_devices_spec("2070, 0, gtx 1070, 1", devs, 3, sel, 8, err, sizeof(err));
    if (n != 2 || sel[0] != 1 || sel[1] != 0) {
        fprintf(stderr, "[FAIL] parse_devices dedup/order failed: n=%d (%s)\n", n, err);
        return 1;
    }
    /* Invalid tokens must fail cleanly */
    if (kng_sup_parse_devices_spec("99", devs, 3, sel, 8, err, sizeof(err)) >= 0 ||
        kng_sup_parse_devices_spec("5090", devs, 3, sel, 8, err, sizeof(err)) >= 0 ||
        kng_sup_parse_devices_spec("0,,1", devs, 3, sel, 8, err, sizeof(err)) >= 0 ||
        kng_sup_parse_devices_spec("", devs, 3, sel, 8, err, sizeof(err)) >= 0) {
        fprintf(stderr, "[FAIL] parse_devices accepted invalid spec\n");
        return 1;
    }

    /* 2. Short GPU names & per-PCI checkpoint/receipts path derivation */
    char short0[24], short1[24];
    kng_sup_short_gpu_name(short0, sizeof(short0), devs[0].name);
    kng_sup_short_gpu_name(short1, sizeof(short1), devs[1].name);
    if (strcmp(short0, "GTX1070Ti") != 0 || strcmp(short1, "RTX2070") != 0) {
        fprintf(stderr, "[FAIL] short_gpu_name got '%s' / '%s'\n", short0, short1);
        return 1;
    }

    char p1[256], p2[256], p3[256], p4[256];
    if (!kng_sup_derive_per_gpu_path(p1, sizeof(p1), "sup_dir/", NULL, "checkpoint", ".bin", "0000:04:00.0", 0) ||
        strcmp(p1, "sup_dir/checkpoint_0000_04_00_0.bin") != 0 ||
        !kng_sup_derive_per_gpu_path(p2, sizeof(p2), "sup_dir", NULL, "receipts", ".jsonl", "0000:07:00.0", 1) ||
        strcmp(p2, "sup_dir/receipts_0000_07_00_0.jsonl") != 0 ||
        !kng_sup_derive_per_gpu_path(p3, sizeof(p3), NULL, "/tmp/custom.bin", "checkpoint", ".bin", "0000:04:00.0", 0) ||
        strcmp(p3, "/tmp/custom_0000_04_00_0.bin") != 0 ||
        !kng_sup_derive_per_gpu_path(p4, sizeof(p4), NULL, NULL, "checkpoint", ".bin", "", 2) ||
        strcmp(p4, "checkpoint_dev2.bin") != 0) {
        fprintf(stderr, "[FAIL] derive_per_gpu_path mismatch: '%s' | '%s' | '%s' | '%s'\n", p1, p2, p3, p4);
        return 1;
    }

    /* 3. Per-GPU seed derivation must be distinct across devices */
    uint64_t s0 = kng_sup_derive_child_seed(42ULL, 0);
    uint64_t s1 = kng_sup_derive_child_seed(42ULL, 1);
    uint64_t s2 = kng_sup_derive_child_seed(42ULL, 2);
    if (s0 == s1 || s1 == s2 || s0 == s2 || s0 == 42ULL) {
        fprintf(stderr, "[FAIL] derive_child_seed collision\n");
        return 1;
    }

    /* 4. [sup-metric] parsing */
    kng_sup_metric_t met;
    const char *mline =
        "[sup-metric] gops=1.9632 steps=1234567890 session_steps=500000 full_dp=2 micro_dp=19 "
        "temp=77 fan=65 power=142.3 vram_mib=4911 state=running";
    if (!kng_sup_parse_metric_line(mline, &met) || !met.valid ||
        fabs(met.gops - 1.9632) > 1e-6 || met.total_steps != 1234567890ULL ||
        met.session_steps != 500000ULL || met.full_dps != 2ULL || met.micro_dps != 19ULL ||
        met.temp_c != 77 || met.fan_pct != 65 || fabs(met.power_w - 142.3) > 1e-6 ||
        strcmp(met.state, "running") != 0) {
        fprintf(stderr, "[FAIL] parse_metric_line failed\n");
        return 1;
    }

    /* 5. Sliding-window exponential restart backoff: 5s, 15s, 30s, 60s, 60s; 6th in 10m fails; >10m resets */
    kng_sup_backoff_t bo;
    memset(&bo, 0, sizeof(bo));
    static const uint64_t EXPECTED_DELAYS[5] = { 5000ULL, 15000ULL, 30000ULL, 60000ULL, 60000ULL };
    uint64_t delay = 0ULL;
    for (int i = 0; i < 5; ++i) {
        if (!kng_sup_backoff_record_crash(&bo, 10000ULL + (uint64_t)i * 10000ULL, &delay) ||
            delay != EXPECTED_DELAYS[i]) {
            fprintf(stderr, "[FAIL] backoff step %d got %" PRIu64 " (expected %" PRIu64 ")\n",
                    i, delay, EXPECTED_DELAYS[i]);
            return 1;
        }
    }
    /* 6th crash within 10 minutes must refuse restart */
    if (kng_sup_backoff_record_crash(&bo, 100000ULL, &delay)) {
        fprintf(stderr, "[FAIL] backoff allowed >5 restarts within 10m window\n");
        return 1;
    }
    /* After 10-minute sliding window expires, backoff must reset to 5s */
    if (!kng_sup_backoff_record_crash(&bo, 1000000ULL, &delay) || delay != 5000ULL) {
        fprintf(stderr, "[FAIL] backoff failed to reset after 10m window (got %" PRIu64 ")\n", delay);
        return 1;
    }

    printf("[PASS] Test 9: Multi-GPU supervisor helpers (--devices parser, per-PCI paths, seeds, metrics, 5x/10m backoff)\n");
    return 0;
}

/* ==================== Test 10: Durable Pending-DPs, Win Quoting, IPC Auth, Log/URL Sanitization & USB-C Sysfs ==================== */

static bool write_text_file_helper(const char *path, const char *content) {
    FILE *fp = fopen(path, "wb");
    if (!fp) return false;
    size_t n = strlen(content);
    bool ok = (fwrite(content, 1u, n, fp) == n);
    if (fclose(fp) != 0) ok = false;
    return ok;
}

static int test_v031_hardening(void) {
    /* 1. Windows CommandLineToArgvW argument quoting (backslash doubling ONLY before '"' or closing quote) */
    {
        char cmd[512];
        size_t pos = 0u;
        cmd[0] = '\0';
        if (!kng_sup_append_win_quoted_arg(cmd, sizeof(cmd), &pos, "C:\\Tools\\btcroo-native.exe") ||
            !kng_sup_append_win_quoted_arg(cmd, sizeof(cmd), &pos, "C:\\Program Files\\btcroo\\btcroo-native.exe") ||
            !kng_sup_append_win_quoted_arg(cmd, sizeof(cmd), &pos, "C:\\Users\\First Last\\ckpt\\") ||
            !kng_sup_append_win_quoted_arg(cmd, sizeof(cmd), &pos, "\\\\srv\\share\\my dir\\ckpt.bin") ||
            !kng_sup_append_win_quoted_arg(cmd, sizeof(cmd), &pos, "a\"b\\\"c\\") ||
            !kng_sup_append_win_quoted_arg(cmd, sizeof(cmd), &pos, "")) {
            fprintf(stderr, "[FAIL] kng_sup_append_win_quoted_arg unexpectedly returned false\n");
            return 1;
        }
        const char *expected_cmd =
            "C:\\Tools\\btcroo-native.exe "
            "\"C:\\Program Files\\btcroo\\btcroo-native.exe\" "
            "\"C:\\Users\\First Last\\ckpt\\\\\" "
            "\"\\\\srv\\share\\my dir\\ckpt.bin\" "
            "\"a\\\"b\\\\\\\"c\\\\\" "
            "\"\"";
        if (strcmp(cmd, expected_cmd) != 0) {
            fprintf(stderr, "[FAIL] win_quoted_arg mismatch:\n  got: %s\n  exp: %s\n", cmd, expected_cmd);
            return 1;
        }
        /* Overflow rollback must preserve existing buffer */
        size_t saved_pos = pos;
        if (kng_sup_append_win_quoted_arg(cmd, pos + 4u, &pos, "too long arg") || pos != saved_pos ||
            strcmp(cmd, expected_cmd) != 0) {
            fprintf(stderr, "[FAIL] win_quoted_arg overflow rollback failed\n");
            return 1;
        }
    }

    /* 2. Strip --reset-checkpoint after initial worker launch */
    {
        int argc = 5;
        char **argv = (char **)calloc(6u, sizeof(char *));
        if (!argv) return 1;
        argv[0] = strdup("btcroo-native");
        argv[1] = strdup("--reset-checkpoint");
        argv[2] = strdup("--device");
        argv[3] = strdup("0");
        argv[4] = strdup("--reset-checkpoint");
        argv[5] = NULL;
        kng_sup_strip_arg_flag(argv, &argc, "--reset-checkpoint");
        if (argc != 3 || strcmp(argv[0], "btcroo-native") != 0 ||
            strcmp(argv[1], "--device") != 0 || strcmp(argv[2], "0") != 0 || argv[3] != NULL) {
            fprintf(stderr, "[FAIL] kng_sup_strip_arg_flag failed (argc=%d)\n", argc);
            for (int i = 0; i < argc; ++i) free(argv[i]);
            free(argv);
            return 1;
        }
        for (int i = 0; i < argc; ++i) free(argv[i]);
        free(argv);
    }

    /* 3. Authenticated [sup-metric:<token>] and [sup-halt:<token>] control-plane IPC */
    {
        const char *tok = "0123456789abcdef0123456789abcdef";
        kng_sup_metric_t m;
        const char *reason = NULL;
        if (kng_sup_parse_metric_line_auth("[sup-metric] gops=99.0 state=spoofed", tok, &m) ||
            kng_sup_parse_metric_line_auth("[sup-metric:wrong] gops=99.0 state=spoofed", tok, &m) ||
            kng_sup_parse_halt_line_auth("[sup-halt] solved", tok, &reason) ||
            kng_sup_parse_halt_line_auth("[sup-halt:wrong] solved", tok, &reason)) {
            fprintf(stderr, "[FAIL] authenticated supervisor parser accepted unauthenticated/wrong-token IPC!\n");
            return 1;
        }
        if (!kng_sup_parse_metric_line_auth(
                "[sup-metric:0123456789abcdef0123456789abcdef] gops=12.3400 steps=100 session_steps=50 full_dp=1 micro_dp=4 temp=68 fan=55 power=210.5 vram_mib=4096 state=running",
                tok, &m) ||
            fabs(m.gops - 12.34) > 1e-6 || m.full_dps != 1ULL ||
            !kng_sup_parse_halt_line_auth("[sup-halt:0123456789abcdef0123456789abcdef] epoch_conflict", tok, &reason) ||
            !reason || strcmp(reason, "epoch_conflict") != 0) {
            fprintf(stderr, "[FAIL] authenticated supervisor parser rejected valid token!\n");
            return 1;
        }
    }

    /* 4. Log & client-version sanitization + https:// enforcement + exponential backoff */
    {
        char san[64];
        const char raw_bad[] = "err\n[sup-halt] solved\r\t\x1b" "[31mRED\x7f\xc2\x9b" "CSI";
        kng_sanitize_log_ascii(san, sizeof(san), raw_bad, sizeof(raw_bad) - 1u);
        for (size_t i = 0; san[i]; ++i) {
            unsigned char c = (unsigned char)san[i];
            if (c < 0x20u || c >= 0x7Fu) {
                fprintf(stderr, "[FAIL] kng_sanitize_log_ascii left unsafe byte 0x%02x\n", (unsigned int)c);
                return 1;
            }
        }
        if (strchr(san, '\n') != NULL || strchr(san, '\r') != NULL || strchr(san, '\x1b') != NULL) {
            fprintf(stderr, "[FAIL] kng_sanitize_log_ascii left control/ESC char\n");
            return 1;
        }

        kng_client_version_info_t vi;
        const char *json_insecure =
            "{\"latestVersion\":\"9.9.9\",\"minVersion\":\"0.1.0\\u001b[31m\","
            "\"downloadUrl\":\"http://evil.example.com/btcroo.tar.gz\","
            "\"releaseNotes\":\"Line1\\nLine2\\u001b[2J\\u007f\xc2\x9bX\"}";
        if (!kng_pool_parse_client_version_json(json_insecure, &vi) ||
            !vi.available || !vi.update_available ||
            vi.download_url[0] != '\0' ||
            vi.min_version[0] != '\0') {
            fprintf(stderr, "[FAIL] client-version parser did not strip http:// downloadUrl or bad minVersion\n");
            return 1;
        }
        for (size_t i = 0; vi.release_notes[i]; ++i) {
            unsigned char c = (unsigned char)vi.release_notes[i];
            if (c < 0x20u || c >= 0x7Fu) {
                fprintf(stderr, "[FAIL] release_notes left unsafe byte 0x%02x\n", (unsigned int)c);
                return 1;
            }
        }

        const char *json_https =
            "{\"nativeClient\":{\"latestVersion\":\"9.9.9\",\"minVersion\":\"0.1.0\","
            "\"downloadUrl\":\"https://github.com/btcroo-io/btcroo-native/releases\","
            "\"releaseNotes\":\"Security & stability release\"}}";
        if (!kng_pool_parse_client_version_json(json_https, &vi) ||
            strcmp(vi.download_url, "https://github.com/btcroo-io/btcroo-native/releases") != 0 ||
            strcmp(vi.min_version, "0.1.0") != 0 ||
            vi.below_minimum) {
            fprintf(stderr, "[FAIL] client-version parser rejected valid https:// downloadUrl\n");
            return 1;
        }

        uint64_t b1 = kng_pool_retry_backoff_ms(1u, 0x1111ULL);
        uint64_t b2 = kng_pool_retry_backoff_ms(2u, 0x1111ULL);
        uint64_t b3 = kng_pool_retry_backoff_ms(3u, 0x1111ULL);
        uint64_t b4 = kng_pool_retry_backoff_ms(4u, 0x1111ULL);
        uint64_t b8a = kng_pool_retry_backoff_ms(8u, 0x1111ULL);
        uint64_t b8b = kng_pool_retry_backoff_ms(8u, 0x2222ULL);
        if (b1 < 5000ULL || b1 > 6250ULL ||
            b2 < 10000ULL || b2 > 12500ULL ||
            b3 < 20000ULL || b3 > 25000ULL ||
            b4 < 40000ULL || b4 > 50000ULL ||
            b8a < 50000ULL || b8a > 60000ULL ||
            b8b < 50000ULL || b8b > 60000ULL ||
            b8a == b8b) {
            fprintf(stderr, "[FAIL] retry backoff bounds/jitter unexpected: %" PRIu64 ", %" PRIu64 ", %" PRIu64 ", %" PRIu64 ", %" PRIu64 "/%" PRIu64 "\n",
                    b1, b2, b3, b4, b8a, b8b);
            return 1;
        }
    }

    /* 5. Durable <checkpoint>.pending-dps save/reload/prune/epoch/CRC32C + POSIX USB-C PD battery sysfs */
    char dir_tmpl[512];
    char ckpt_path[600];
    char pend_path[620];
#if defined(_WIN32)
    char tmp_root[256];
    DWORD tlen = GetTempPathA((DWORD)sizeof(tmp_root), tmp_root);
    if (tlen == 0 || tlen >= sizeof(tmp_root)) return 1;
    snprintf(dir_tmpl, sizeof(dir_tmpl), "%s\\kng_pend_%lu_%llu",
             tmp_root, (unsigned long)GetCurrentProcessId(), (unsigned long long)GetTickCount64());
    if (!CreateDirectoryA(dir_tmpl, NULL)) return 1;
    snprintf(ckpt_path, sizeof(ckpt_path), "%s\\ckpt.bin", dir_tmpl);
#else
    const char *tmp_env = getenv("TMPDIR");
    if (!tmp_env || !tmp_env[0]) tmp_env = "/tmp";
    size_t tlen = strlen(tmp_env);
    while (tlen > 1u && tmp_env[tlen - 1u] == '/') tlen--;
    if (tlen >= sizeof(dir_tmpl) - 32u) return 1;
    memcpy(dir_tmpl, tmp_env, tlen);
    dir_tmpl[tlen] = '\0';
    snprintf(dir_tmpl + tlen, sizeof(dir_tmpl) - tlen, "/kng_pend_XXXXXX");
    if (!mkdtemp(dir_tmpl)) return 1;
    snprintf(ckpt_path, sizeof(ckpt_path), "%s/ckpt.bin", dir_tmpl);
#endif
    snprintf(pend_path, sizeof(pend_path), "%s.pending-dps", ckpt_path);

    int rc = 0;
    kng_dp_record_t recs_in[5], recs_out[8];
    memset(recs_in, 0, sizeof(recs_in));
    for (size_t i = 0; i < 5u; ++i) {
        for (int k = 0; k < 8; ++k) recs_in[i].x.d[k] = (uint32_t)(0x1000u * (i + 1u) + (size_t)k);
        for (int k = 0; k < 6; ++k) recs_in[i].s.w[k] = (uint32_t)(0x2000u * (i + 1u) + (size_t)k);
        recs_in[i].a_cur     = (i % 2u == 0u) ? 1 : -3;
        recs_in[i].walker_id = (uint32_t)(100u + i);
        recs_in[i].steps_lo  = (uint32_t)(50000u + i);
        recs_in[i].steps_hi  = 0u;
        recs_in[i].is_micro  = 0u;
    }

    size_t got_cnt = 99u;
    if (kng_pending_dps_load(ckpt_path, KNG_PUZZLE_ID, KNG_EPOCH, recs_out, 8u, &got_cnt) != KNG_PENDING_DPS_OK ||
        got_cnt != 0u) {
        fprintf(stderr, "[FAIL] missing pending-dps did not return OK count=0\n");
        rc = 1;
        goto cleanup_pend;
    }

    if (!kng_pending_dps_save(ckpt_path, KNG_PUZZLE_ID, KNG_EPOCH, recs_in, 5u)) {
        fprintf(stderr, "[FAIL] kng_pending_dps_save(5) failed\n");
        rc = 1;
        goto cleanup_pend;
    }
#if !defined(_WIN32)
    {
        struct stat pst;
        if (stat(pend_path, &pst) != 0 || (pst.st_mode & 0777) != 0600) {
            fprintf(stderr, "[FAIL] pending-dps mode is not 0600\n");
            rc = 1;
            goto cleanup_pend;
        }
    }
#endif

    memset(recs_out, 0, sizeof(recs_out));
    if (kng_pending_dps_load(ckpt_path, KNG_PUZZLE_ID, KNG_EPOCH, recs_out, 8u, &got_cnt) != KNG_PENDING_DPS_OK ||
        got_cnt != 5u || memcmp(recs_in, recs_out, 5u * sizeof(kng_dp_record_t)) != 0) {
        fprintf(stderr, "[FAIL] pending-dps reload(5) mismatch\n");
        rc = 1;
        goto cleanup_pend;
    }

    /* Epoch mismatch detection */
    if (kng_pending_dps_load(ckpt_path, KNG_PUZZLE_ID, "other-epoch", recs_out, 8u, &got_cnt) != KNG_PENDING_DPS_EPOCH_MISMATCH) {
        fprintf(stderr, "[FAIL] pending-dps did not report EPOCH_MISMATCH\n");
        rc = 1;
        goto cleanup_pend;
    }

    /* Partial prune to 2 records */
    if (!kng_pending_dps_save(ckpt_path, KNG_PUZZLE_ID, KNG_EPOCH, recs_in + 3, 2u) ||
        kng_pending_dps_load(ckpt_path, KNG_PUZZLE_ID, KNG_EPOCH, recs_out, 8u, &got_cnt) != KNG_PENDING_DPS_OK ||
        got_cnt != 2u || memcmp(recs_in + 3, recs_out, 2u * sizeof(kng_dp_record_t)) != 0) {
        fprintf(stderr, "[FAIL] pending-dps partial prune(2) mismatch\n");
        rc = 1;
        goto cleanup_pend;
    }

    /* 1-bit flip -> CRC32C MUST detect corruption */
    {
        FILE *pfp = fopen(pend_path, "r+b");
        if (!pfp || fseek(pfp, 140L, SEEK_SET) != 0) {
            if (pfp) fclose(pfp);
            rc = 1;
            goto cleanup_pend;
        }
        int b = fgetc(pfp);
        if (b == EOF || fseek(pfp, 140L, SEEK_SET) != 0 || fputc(b ^ 0x01, pfp) == EOF) {
            fclose(pfp);
            rc = 1;
            goto cleanup_pend;
        }
        fclose(pfp);
        if (kng_pending_dps_load(ckpt_path, KNG_PUZZLE_ID, KNG_EPOCH, recs_out, 8u, &got_cnt) != KNG_PENDING_DPS_CORRUPT) {
            fprintf(stderr, "[FAIL] pending-dps failed to detect 1-bit CRC32C corruption\n");
            rc = 1;
            goto cleanup_pend;
        }
    }

    /* Save count=0 -> unlinks file cleanly */
    if (!kng_pending_dps_save(ckpt_path, KNG_PUZZLE_ID, KNG_EPOCH, NULL, 0u) ||
        fopen(pend_path, "rb") != NULL ||
        kng_pending_dps_load(ckpt_path, KNG_PUZZLE_ID, KNG_EPOCH, recs_out, 8u, &got_cnt) != KNG_PENDING_DPS_OK ||
        got_cnt != 0u) {
        fprintf(stderr, "[FAIL] pending-dps count=0 did not unlink cleanly\n");
        rc = 1;
        goto cleanup_pend;
    }

#if !defined(_WIN32)
    /* 6. Linux /sys/class/power_supply USB-C PD & battery discharging matrix */
    {
        char ps_root[560], bat_dir[580], usb_dir[580], dev_dir[580], fpath[620];
        snprintf(ps_root, sizeof(ps_root), "%s/ps", dir_tmpl);
        snprintf(bat_dir, sizeof(bat_dir), "%s/BAT0", ps_root);
        snprintf(usb_dir, sizeof(usb_dir), "%s/ucsi-source-psy", ps_root);
        snprintf(dev_dir, sizeof(dev_dir), "%s/hidpp_battery_0", ps_root);
        if (!kng_sup_ensure_dir(bat_dir) || !kng_sup_ensure_dir(usb_dir) || !kng_sup_ensure_dir(dev_dir)) {
            fprintf(stderr, "[FAIL] failed creating synthetic power_supply dirs\n");
            rc = 1;
            goto cleanup_pend;
        }
        /* Peripheral battery discharging must be ignored */
        snprintf(fpath, sizeof(fpath), "%s/scope", dev_dir);  (void)write_text_file_helper(fpath, "Device\n");
        snprintf(fpath, sizeof(fpath), "%s/type", dev_dir);   (void)write_text_file_helper(fpath, "Battery\n");
        snprintf(fpath, sizeof(fpath), "%s/status", dev_dir); (void)write_text_file_helper(fpath, "Discharging\n");
        if (kng_watchdog_read_battery_sysfs(ps_root)) {
            fprintf(stderr, "[FAIL] Device-scoped battery triggered false ON BATTERY\n");
            rc = 1;
            goto cleanup_pend;
        }

        /* Laptop on USB-C PD (USB_PD online=1, BAT0 Charging) -> NOT on battery */
        snprintf(fpath, sizeof(fpath), "%s/type", bat_dir);   (void)write_text_file_helper(fpath, "Battery\n");
        snprintf(fpath, sizeof(fpath), "%s/status", bat_dir); (void)write_text_file_helper(fpath, "Charging\n");
        snprintf(fpath, sizeof(fpath), "%s/type", usb_dir);   (void)write_text_file_helper(fpath, "USB_PD\n");
        snprintf(fpath, sizeof(fpath), "%s/online", usb_dir); (void)write_text_file_helper(fpath, "1\n");
        if (kng_watchdog_read_battery_sysfs(ps_root)) {
            fprintf(stderr, "[FAIL] USB-C PD online=1 triggered false ON BATTERY\n");
            rc = 1;
            goto cleanup_pend;
        }

        /* Laptop at charge threshold (online=0, BAT0 Not charging) -> NOT on battery */
        snprintf(fpath, sizeof(fpath), "%s/online", usb_dir); (void)write_text_file_helper(fpath, "0\n");
        snprintf(fpath, sizeof(fpath), "%s/status", bat_dir); (void)write_text_file_helper(fpath, "Not charging\n");
        if (kng_watchdog_read_battery_sysfs(ps_root)) {
            fprintf(stderr, "[FAIL] BAT0 'Not charging' triggered false ON BATTERY\n");
            rc = 1;
            goto cleanup_pend;
        }

        /* Unplugged laptop (online=0, BAT0 Discharging) -> MUST report ON BATTERY */
        snprintf(fpath, sizeof(fpath), "%s/status", bat_dir); (void)write_text_file_helper(fpath, "Discharging\n");
        if (!kng_watchdog_read_battery_sysfs(ps_root)) {
            fprintf(stderr, "[FAIL] Unplugged BAT0 Discharging failed to report ON BATTERY\n");
            rc = 1;
            goto cleanup_pend;
        }

        snprintf(fpath, sizeof(fpath), "%s/scope", dev_dir);  remove(fpath);
        snprintf(fpath, sizeof(fpath), "%s/type", dev_dir);   remove(fpath);
        snprintf(fpath, sizeof(fpath), "%s/status", dev_dir); remove(fpath);
        snprintf(fpath, sizeof(fpath), "%s/type", usb_dir);   remove(fpath);
        snprintf(fpath, sizeof(fpath), "%s/online", usb_dir); remove(fpath);
        snprintf(fpath, sizeof(fpath), "%s/type", bat_dir);   remove(fpath);
        snprintf(fpath, sizeof(fpath), "%s/status", bat_dir); remove(fpath);
        rmdir(dev_dir);
        rmdir(usb_dir);
        rmdir(bat_dir);
        rmdir(ps_root);
    }
#endif

    printf("[PASS] Test 10: v0.3.1 hardening (durable .pending-dps CRC32C, Win quoting, KNG_SUP_TOKEN IPC auth, log/https sanitization, backoff, USB-C sysfs)\n");

cleanup_pend:
    remove(pend_path);
    remove(ckpt_path);
#if defined(_WIN32)
    RemoveDirectoryA(dir_tmpl);
#else
    rmdir(dir_tmpl);
#endif
    return rc;
}

/* ==================== Test 11: Vault-Blinded Ephemeral Targets & Unblinding ==================== */

static void compress_pubkey_hex(char out68[68], const kng_affine_t *pt) {
    char xh[65];
    kng_fe_to_hex(xh, &pt->x);
    snprintf(out68, 68u, "%s%s", (pt->y.d[0] & 1u) ? "03" : "02", xh);
}

static void i64_to_s192(kng_s192_t *out, int64_t v) {
    kng_s192_zero(out);
    if (v >= 0) {
        uint64_t u = (uint64_t)v;
        out->w[0] = (uint32_t)(u & 0xFFFFFFFFULL);
        out->w[1] = (uint32_t)(u >> 32);
    } else {
        uint64_t mag = (uint64_t)(-(v + 1LL)) + 1ULL;
        kng_s192_t m;
        kng_s192_zero(&m);
        m.w[0] = (uint32_t)(mag & 0xFFFFFFFFULL);
        m.w[1] = (uint32_t)(mag >> 32);
        kng_s192_neg(out, &m);
    }
}

static bool s192_to_i64_checked(const kng_s192_t *s, int64_t *out) {
    uint32_t sign_ext = (s->w[1] & 0x80000000u) ? 0xFFFFFFFFu : 0u;
    if (s->w[2] != sign_ext || s->w[3] != sign_ext ||
        s->w[4] != sign_ext || s->w[5] != sign_ext) {
        return false;
    }
    uint64_t u = ((uint64_t)s->w[1] << 32) | (uint64_t)s->w[0];
    int64_t v;
    memcpy(&v, &u, sizeof(v));
    *out = v;
    return true;
}

static bool make_blinded_cohort(
    char out_hex[3][68],
    const kng_affine_t *q0,
    int32_t sigma_m,
    int64_t beta_m
) {
    if (!out_hex || !q0 || q0->inf || (sigma_m != 1 && sigma_m != -1)) return false;
    kng_affine_t g, base_q, beta_g, qm, q3, q9;
    kng_secp_gen_g(&g);
    base_q = *q0;
    if (sigma_m < 0) kng_fe_neg(&base_q.y, &base_q.y);

    kng_s192_t beta_s;
    i64_to_s192(&beta_s, beta_m);
    kng_scalar_mul_s192(&beta_g, &beta_s, &g);
    kng_affine_add(&qm, &base_q, &beta_g);
    if (qm.inf) return false;

    kng_fe256_t k3, k9;
    kng_fe_zero(&k3); k3.d[0] = 3u;
    kng_fe_zero(&k9); k9.d[0] = 9u;
    kng_scalar_mul_u256(&q3, &k3, &qm);
    kng_scalar_mul_u256(&q9, &k9, &qm);
    if (q3.inf || q9.inf) return false;

    compress_pubkey_hex(out_hex[0], &qm);
    compress_pubkey_hex(out_hex[1], &q3);
    compress_pubkey_hex(out_hex[2], &q9);
    return true;
}

static bool vault_recover_key_from_collision(
    int32_t a1_true,
    int64_t s1_true,
    int32_t a2_true,
    int64_t s2_true,
    uint32_t bit_width,
    const kng_affine_t *q_target,
    uint64_t *out_k
) {
    uint64_t lo_bound = 1ULL << (bit_width - 1u);
    uint64_t hi_bound = (bit_width < 64u) ? (1ULL << bit_width) : UINT64_MAX;
    uint64_t midpoint = lo_bound + (lo_bound >> 1u);
    kng_affine_t g;
    kng_secp_gen_g(&g);

    for (int eps = 1; eps >= -1; eps -= 2) {
        int64_t da = (int64_t)a1_true - (int64_t)eps * (int64_t)a2_true;
        if (da == 0) continue;
        int64_t ds = (int64_t)eps * s2_true - s1_true;
        if ((ds % da) != 0) continue;
        int64_t k0 = ds / da;
        int64_t k_signed = (int64_t)midpoint + k0;
        if (k_signed < 0) continue;
        uint64_t k_cand = (uint64_t)k_signed;
        if (k_cand < lo_bound || k_cand >= hi_bound) continue;

        kng_fe256_t k_fe;
        kng_fe_zero(&k_fe);
        k_fe.d[0] = (uint32_t)(k_cand & 0xFFFFFFFFULL);
        k_fe.d[1] = (uint32_t)(k_cand >> 32);
        kng_affine_t check_pt;
        kng_scalar_mul_u256(&check_pt, &k_fe, &g);
        if (!check_pt.inf && kng_fe_eq(&check_pt.x, &q_target->x) &&
            kng_fe_eq(&check_pt.y, &q_target->y)) {
            if (out_k) *out_k = k_cand;
            return true;
        }
    }
    return false;
}

static int test_vault_blinded_targets(void) {
    /* Synthetic 48-bit key Q = k_syn * G */
    kng_puzzle_config_t syn;
    kng_puzzle_default_140(&syn);
    syn.bit_width = 48u;
    syn.dp_shift  = 12.0;
    syn.has_universal_jump = false;

    const uint64_t k_syn = (1ULL << 47u) + 0x000033A7CAFEBABEULL;
    const uint64_t midpoint = (1ULL << 47u) + (1ULL << 46u);
    const int64_t  k0_syn = (int64_t)(k_syn - midpoint);

    kng_affine_t g, q_syn;
    kng_secp_gen_g(&g);
    kng_fe256_t k_fe;
    kng_fe_zero(&k_fe);
    k_fe.d[0] = (uint32_t)(k_syn & 0xFFFFFFFFULL);
    k_fe.d[1] = (uint32_t)(k_syn >> 32);
    kng_scalar_mul_u256(&q_syn, &k_fe, &g);
    compress_pubkey_hex(syn.pubkey_hex, &q_syn);

    kng_affine_t unblinded_sp[4];
    if (!kng_build_species_points(unblinded_sp, syn.pubkey_hex, syn.bit_width)) {
        fprintf(stderr, "[FAIL] Test 11: unblinded species build failed\n");
        return 1;
    }

    const int32_t sigma_a = +1, sigma_b = -1;
    const int64_t beta_a  = +1234567LL * 7200LL;
    const int64_t beta_b  = -2345678LL * 7200LL;
    char blind_a[3][68], blind_b[3][68];
    if (!make_blinded_cohort(blind_a, &unblinded_sp[1], sigma_a, beta_a) ||
        !make_blinded_cohort(blind_b, &unblinded_sp[1], sigma_b, beta_b)) {
        fprintf(stderr, "[FAIL] Test 11: make_blinded_cohort failed\n");
        return 1;
    }

    /* 1. JSON lease parsing: blinded (incl. uppercase hex), omitted cohortId, legacy unblinded, malformed rejection */
    {
        char blind_upper[3][68];
        for (int i = 0; i < 3; ++i) {
            for (size_t j = 0; j < 66u; ++j) {
                char c = blind_a[i][j];
                blind_upper[i][j] = (c >= 'a' && c <= 'f') ? (char)(c - 'a' + 'A') : c;
            }
            blind_upper[i][66] = '\0';
        }
        char json_blind[1024];
        snprintf(json_blind, sizeof(json_blind),
                 "{\"leaseId\":\"lease-01\",\"leaseToken\":\"tok-abc\","
                 "\"speciesPolicy\":\"balanced\",\"cohortId\":42,"
                 "\"blindedSpeciesHex\":[\"%s\",\"%s\",\"%s\"]}",
                 blind_upper[0], blind_upper[1], blind_upper[2]);

        kng_pool_lease_info_t li;
        if (!kng_pool_parse_lease_response_json(json_blind, &li) ||
            !li.has_blinded_targets || li.cohort_id != 42u ||
            strcmp(li.species_policy, "balanced") != 0 ||
            strcmp(li.blinded_species_hex[0], blind_a[0]) != 0 ||
            strcmp(li.blinded_species_hex[1], blind_a[1]) != 0 ||
            strcmp(li.blinded_species_hex[2], blind_a[2]) != 0) {
            fprintf(stderr, "[FAIL] Test 11: valid blinded lease JSON failed to parse\n");
            return 1;
        }

        /* Omitted cohortId defaults to 0 */
        snprintf(json_blind, sizeof(json_blind),
                 "{\"leaseId\":\"lease-02\",\"leaseToken\":\"tok-def\","
                 "\"blindedSpeciesHex\":[\"%s\",\"%s\",\"%s\"]}",
                 blind_a[0], blind_a[1], blind_a[2]);
        if (!kng_pool_parse_lease_response_json(json_blind, &li) ||
            !li.has_blinded_targets || li.cohort_id != 0u) {
            fprintf(stderr, "[FAIL] Test 11: blinded lease with omitted cohortId failed\n");
            return 1;
        }

        /* Legacy unblinded response (absent / null blindedSpeciesHex) */
        const char *json_legacy =
            "{\"leaseId\":\"lease-03\",\"leaseToken\":\"tok-ghi\",\"speciesPolicy\":\"tame-heavy\"}";
        if (!kng_pool_parse_lease_response_json(json_legacy, &li) ||
            li.has_blinded_targets || li.cohort_id != 0u ||
            strcmp(li.species_policy, "tame-heavy") != 0) {
            fprintf(stderr, "[FAIL] Test 11: legacy unblinded lease JSON failed\n");
            return 1;
        }
        const char *json_null =
            "{\"leaseId\":\"lease-04\",\"leaseToken\":\"tok-jkl\","
            "\"speciesPolicy\":\"tame-heavy\",\"cohortId\":null,\"blindedSpeciesHex\":null}";
        if (!kng_pool_parse_lease_response_json(json_null, &li) ||
            li.has_blinded_targets || li.cohort_id != 0u) {
            fprintf(stderr, "[FAIL] Test 11: null blindedSpeciesHex lease JSON failed\n");
            return 1;
        }

        /* Malformed blindedSpeciesHex MUST be rejected */
        char json_bad[1024];
        /* 2 elements */
        snprintf(json_bad, sizeof(json_bad),
                 "{\"leaseId\":\"l\",\"leaseToken\":\"t\",\"blindedSpeciesHex\":[\"%s\",\"%s\"]}",
                 blind_a[0], blind_a[1]);
        if (kng_pool_parse_lease_response_json(json_bad, &li)) {
            fprintf(stderr, "[FAIL] Test 11: accepted 2-element blindedSpeciesHex\n");
            return 1;
        }
        /* 4 elements */
        snprintf(json_bad, sizeof(json_bad),
                 "{\"leaseId\":\"l\",\"leaseToken\":\"t\",\"blindedSpeciesHex\":[\"%s\",\"%s\",\"%s\",\"%s\"]}",
                 blind_a[0], blind_a[1], blind_a[2], blind_a[0]);
        if (kng_pool_parse_lease_response_json(json_bad, &li)) {
            fprintf(stderr, "[FAIL] Test 11: accepted 4-element blindedSpeciesHex\n");
            return 1;
        }
        /* Bad prefix 04 */
        char bad_prefix[68];
        memcpy(bad_prefix, blind_a[0], sizeof(bad_prefix));
        bad_prefix[1] = '4';
        snprintf(json_bad, sizeof(json_bad),
                 "{\"leaseId\":\"l\",\"leaseToken\":\"t\",\"blindedSpeciesHex\":[\"%s\",\"%s\",\"%s\"]}",
                 bad_prefix, blind_a[1], blind_a[2]);
        if (kng_pool_parse_lease_response_json(json_bad, &li)) {
            fprintf(stderr, "[FAIL] Test 11: accepted bad prefix 04 in blindedSpeciesHex\n");
            return 1;
        }
        /* x == p (out of field) */
        snprintf(json_bad, sizeof(json_bad),
                 "{\"leaseId\":\"l\",\"leaseToken\":\"t\",\"blindedSpeciesHex\":["
                 "\"02fffffffffffffffffffffffffffffffffffffffffffffffffffffffefffffc2f\",\"%s\",\"%s\"]}",
                 blind_a[1], blind_a[2]);
        if (kng_pool_parse_lease_response_json(json_bad, &li)) {
            fprintf(stderr, "[FAIL] Test 11: accepted x==p invalid curve point\n");
            return 1;
        }
        /* Off-curve point (x < p where x^3+7 is a quadratic non-residue, x=5: 5^3+7=132) */
        char off_curve[68];
        kng_affine_t tmp_pt;
        bool found_off = false;
        for (uint32_t xv = 1u; xv < 64u; ++xv) {
            snprintf(off_curve, sizeof(off_curve),
                     "0200000000000000000000000000000000000000000000000000000000000000%02x", xv);
            if (!kng_decompress_pubkey(&tmp_pt, off_curve)) {
                found_off = true;
                break;
            }
        }
        if (!found_off) {
            fprintf(stderr, "[FAIL] Test 11: failed to construct off-curve x test vector\n");
            return 1;
        }
        snprintf(json_bad, sizeof(json_bad),
                 "{\"leaseId\":\"l\",\"leaseToken\":\"t\",\"blindedSpeciesHex\":[\"%s\",\"%s\",\"%s\"]}",
                 off_curve, blind_a[1], blind_a[2]);
        if (kng_pool_parse_lease_response_json(json_bad, &li)) {
            fprintf(stderr, "[FAIL] Test 11: accepted off-curve point in blindedSpeciesHex\n");
            return 1;
        }
        /* Negative cohortId */
        snprintf(json_bad, sizeof(json_bad),
                 "{\"leaseId\":\"l\",\"leaseToken\":\"t\",\"cohortId\":-1,"
                 "\"blindedSpeciesHex\":[\"%s\",\"%s\",\"%s\"]}",
                 blind_a[0], blind_a[1], blind_a[2]);
        if (kng_pool_parse_lease_response_json(json_bad, &li)) {
            fprintf(stderr, "[FAIL] Test 11: accepted negative cohortId\n");
            return 1;
        }
    }

    /* 2. kng_build_tables_with_blinded + LUT packing + kng_verify_dp_invariant on blinded walk */
    kng_tables_t tbl_a;
    if (!kng_build_tables_with_blinded(&tbl_a, &syn, NULL, 0, "balanced", (const char (*)[68])blind_a)) {
        fprintf(stderr, "[FAIL] Test 11: kng_build_tables_with_blinded failed\n");
        return 1;
    }
    if (!tbl_a.species_pts[0].inf) {
        fprintf(stderr, "[FAIL] Test 11: species_pts[0] is not infinity\n");
        kng_free_tables(&tbl_a);
        return 1;
    }
    for (uint32_t ia = 1u; ia <= 3u; ++ia) {
        kng_fe256_t lut_x, lut_y;
        memcpy(lut_x.d, tbl_a.lut_words + 12160u + (size_t)ia * 8u, 32);
        memcpy(lut_y.d, tbl_a.lut_words + 12288u + (size_t)ia * 8u, 32);
        if (!kng_fe_eq(&lut_x, &tbl_a.species_pts[ia].x) ||
            !kng_fe_eq(&lut_y, &tbl_a.species_pts[ia].y) ||
            kng_fe_eq(&lut_x, &unblinded_sp[ia].x)) {
            fprintf(stderr, "[FAIL] Test 11: blinded LUT species slot %u mismatch\n", ia);
            kng_free_tables(&tbl_a);
            return 1;
        }
    }
    uint64_t rng = 0x55aa33cc11223344ULL;
    const int32_t sp_list[7] = { -9, -3, -1, 0, 1, 3, 9 };
    for (int i = 0; i < 7; ++i) {
        cpu_walker_t w;
        int64_t s0 = (int64_t)(ref_splitmix64(&rng) & 0xFFFFFFULL) * 7200LL;
        cpu_walker_init_at(&w, tbl_a.lut_words, tbl_a.species_pts, sp_list[i], s0, (uint64_t)i, &rng);
        for (int step = 0; step < 64; ++step) {
            if (!cpu_walker_step(&w, tbl_a.lut_words, syn.modulus_L, tbl_a.species_pts, true)) {
                fprintf(stderr, "[FAIL] Test 11: blinded walk invariant failed (sp=%d step=%d)\n",
                        sp_list[i], step);
                kng_free_tables(&tbl_a);
                return 1;
            }
        }
        kng_s192_t s_cur;
        uint32_t eps_neg = kng_flag_eps_neg(w.flags);
        kng_s192_reconstruct(&s_cur, &w.s0, eps_neg, &w.delta_l, syn.modulus_L);
        int32_t a_cur = eps_neg ? -sp_list[i] : sp_list[i];
        if (!kng_verify_dp_invariant(tbl_a.species_pts, &w.wx, &s_cur, a_cur)) {
            fprintf(stderr, "[FAIL] Test 11: blinded kng_verify_dp_invariant failed\n");
            kng_free_tables(&tbl_a);
            return 1;
        }
        if (sp_list[i] != 0 && kng_verify_dp_invariant(unblinded_sp, &w.wx, &s_cur, a_cur)) {
            fprintf(stderr, "[FAIL] Test 11: blinded wild DP unexpectedly matched unblinded species!\n");
            kng_free_tables(&tbl_a);
            return 1;
        }
    }
    kng_free_tables(&tbl_a);

    /* 3. Checkpoint cohort epoch binding & isolation */
    {
        char ep_unb[64], ep_a1[64], ep_a2[64], ep_b[64], ep_rot[64];
        if (!kng_checkpoint_format_epoch(ep_unb, sizeof(ep_unb), KNG_EPOCH, false, 0u, NULL) ||
            strcmp(ep_unb, KNG_EPOCH) != 0 ||
            !kng_checkpoint_format_epoch(ep_a1, sizeof(ep_a1), KNG_EPOCH, true, 42u, (const char (*)[68])blind_a) ||
            !kng_checkpoint_format_epoch(ep_a2, sizeof(ep_a2), KNG_EPOCH, true, 42u, (const char (*)[68])blind_a) ||
            !kng_checkpoint_format_epoch(ep_b,  sizeof(ep_b),  KNG_EPOCH, true, 17u, (const char (*)[68])blind_b) ||
            !kng_checkpoint_format_epoch(ep_rot, sizeof(ep_rot), KNG_EPOCH, true, 42u, (const char (*)[68])blind_b)) {
            fprintf(stderr, "[FAIL] Test 11: kng_checkpoint_format_epoch failed\n");
            return 1;
        }
        if (strcmp(ep_a1, ep_a2) != 0 ||
            strcmp(ep_a1, ep_unb) == 0 ||
            strcmp(ep_a1, ep_b) == 0 ||
            strcmp(ep_a1, ep_rot) == 0) {
            fprintf(stderr, "[FAIL] Test 11: checkpoint epoch cohort tags not deterministic/isolated\n");
            return 1;
        }

        char dir_tmpl[512], ckpt_path[600];
#if defined(_WIN32)
        char tmp_root[256];
        DWORD tlen = GetTempPathA((DWORD)sizeof(tmp_root), tmp_root);
        if (tlen == 0 || tlen >= sizeof(tmp_root)) return 1;
        snprintf(dir_tmpl, sizeof(dir_tmpl), "%s\\kng_blind_%lu_%llu",
                 tmp_root, (unsigned long)GetCurrentProcessId(), (unsigned long long)GetTickCount64());
        if (!CreateDirectoryA(dir_tmpl, NULL)) return 1;
        snprintf(ckpt_path, sizeof(ckpt_path), "%s\\ckpt.bin", dir_tmpl);
#else
        const char *tmp_env = getenv("TMPDIR");
        if (!tmp_env || !tmp_env[0]) tmp_env = "/tmp";
        size_t tlen = strlen(tmp_env);
        while (tlen > 1u && tmp_env[tlen - 1u] == '/') tlen--;
        if (tlen >= sizeof(dir_tmpl) - 32u) return 1;
        memcpy(dir_tmpl, tmp_env, tlen);
        dir_tmpl[tlen] = '\0';
        snprintf(dir_tmpl + tlen, sizeof(dir_tmpl) - tlen, "/kng_blind_XXXXXX");
        if (!mkdtemp(dir_tmpl)) return 1;
        snprintf(ckpt_path, sizeof(ckpt_path), "%s/ckpt.bin", dir_tmpl);
#endif
        const uint32_t nw = 16u;
        size_t pts_n  = (size_t)nw * KNG_WALKER_PTS_WORDS_PER_WALKER;
        size_t meta_n = (size_t)nw * KNG_WALKER_META_WORDS;
        uint32_t *pts  = (uint32_t *)calloc(pts_n, sizeof(uint32_t));
        uint32_t *meta = (uint32_t *)calloc(meta_n, sizeof(uint32_t));
        int ck_rc = 0;
        if (!pts || !meta) {
            ck_rc = 1;
        } else {
            kng_checkpoint_meta_t m_in, m_peek;
            memset(&m_in, 0, sizeof(m_in));
            snprintf(m_in.puzzle_id, sizeof(m_in.puzzle_id), "%s", KNG_PUZZLE_ID);
            snprintf(m_in.epoch, sizeof(m_in.epoch), "%s", ep_a1);
            m_in.num_walkers = nw;
            m_in.total_steps = 7777ULL;
            if (!kng_checkpoint_save(ckpt_path, &m_in, pts, pts_n, meta, meta_n) ||
                !kng_checkpoint_peek(ckpt_path, KNG_PUZZLE_ID, ep_a2, &m_peek) ||
                m_peek.total_steps != 7777ULL ||
                kng_checkpoint_peek(ckpt_path, KNG_PUZZLE_ID, ep_unb, &m_peek) ||
                kng_checkpoint_peek(ckpt_path, KNG_PUZZLE_ID, ep_b, &m_peek) ||
                kng_checkpoint_peek(ckpt_path, KNG_PUZZLE_ID, ep_rot, &m_peek)) {
                fprintf(stderr, "[FAIL] Test 11: blinded checkpoint cohort isolation failed\n");
                ck_rc = 1;
            }
        }
        free(pts);
        free(meta);
        remove(ckpt_path);
#if defined(_WIN32)
        RemoveDirectoryA(dir_tmpl);
#else
        rmdir(dir_tmpl);
#endif
        if (ck_rc != 0) return 1;
    }

    /* 4. Exact Vault unblinding: cross-cohort wild-wild (same & opp signs) + wild-tame collisions */
    {
        struct {
            int32_t a1_c; int32_t sig1; int64_t beta1;
            int32_t a2_c; int32_t sig2; int64_t beta2;
            int     eps_sign;
            const char *label;
        } cases[4] = {
            { 1, sigma_a, beta_a, 0, sigma_b, beta_b, +1, "wild(cohortA,+1) vs tame(0)" },
            { 3, sigma_b, beta_b, 0, sigma_a, beta_a, -1, "wild(cohortB,-3) vs tame(0) quotient-neg" },
            { 1, sigma_a, beta_a, 3, sigma_b, beta_b, +1, "cross-cohort wild-wild (a=1 vs a=3)" },
            { 9, sigma_a, beta_a, 9, sigma_b, beta_b, +1, "cross-cohort wild-wild same |a|=9 opp sigma" }
        };

        kng_affine_t sp_a[4], sp_b[4];
        kng_build_species_points_from_blinded(sp_a, (const char (*)[68])blind_a);
        kng_build_species_points_from_blinded(sp_b, (const char (*)[68])blind_b);

        for (int c = 0; c < 4; ++c) {
            int64_t s1_c = 9876543LL * 7200LL + (int64_t)(c * 14400);
            int32_t a1_t = cases[c].a1_c * cases[c].sig1;
            int64_t s1_t = s1_c + (int64_t)cases[c].a1_c * cases[c].beta1;
            int64_t total1 = (int64_t)a1_t * k0_syn + s1_t;

            /* Construct colliding point in cohort 2 with same x: total2 = eps_sign * total1 */
            int32_t a2_t = cases[c].a2_c * cases[c].sig2;
            int64_t s2_t = (int64_t)cases[c].eps_sign * total1 - (int64_t)a2_t * k0_syn;
            int64_t s2_c = s2_t - (int64_t)cases[c].a2_c * cases[c].beta2;

            /* Verify both clients genuinely reach the exact same x on their own blinded points! */
            kng_s192_t s1_192, s2_192;
            i64_to_s192(&s1_192, s1_c);
            i64_to_s192(&s2_192, s2_c);
            kng_affine_t pt1, pt2, tmp;
            kng_scalar_mul_s192(&pt1, &s1_192, &g);
            if (cases[c].a1_c != 0) {
                int idx = (cases[c].a1_c == 1) ? 1 : ((cases[c].a1_c == 3) ? 2 : 3);
                kng_affine_add(&tmp, &pt1, &((cases[c].sig1 == sigma_a) ? sp_a : sp_b)[idx]);
                pt1 = tmp;
            }
            kng_scalar_mul_s192(&pt2, &s2_192, &g);
            if (cases[c].a2_c != 0) {
                int idx = (cases[c].a2_c == 1) ? 1 : ((cases[c].a2_c == 3) ? 2 : 3);
                kng_affine_add(&tmp, &pt2, &((cases[c].sig2 == sigma_a) ? sp_a : sp_b)[idx]);
                pt2 = tmp;
            }
            if (!kng_fe_eq(&pt1.x, &pt2.x)) {
                fprintf(stderr, "[FAIL] Test 11: synthetic collision x mismatch for %s\n", cases[c].label);
                return 1;
            }

            /* Apply Vault unblinding from (a_c, s_c) -> (a_t, s_t) and recover exact k_syn */
            int32_t unb_a1 = cases[c].a1_c * cases[c].sig1;
            int64_t unb_s1 = s1_c + (int64_t)cases[c].a1_c * cases[c].beta1;
            int32_t unb_a2 = cases[c].a2_c * cases[c].sig2;
            int64_t unb_s2 = s2_c + (int64_t)cases[c].a2_c * cases[c].beta2;
            uint64_t k_rec = 0ULL;
            if (!vault_recover_key_from_collision(unb_a1, unb_s1, unb_a2, unb_s2,
                                                  syn.bit_width, &q_syn, &k_rec) ||
                k_rec != k_syn) {
                fprintf(stderr, "[FAIL] Test 11: Vault unblinding failed for %s (got=%" PRIu64 " exp=%" PRIu64 ")\n",
                        cases[c].label, k_rec, k_syn);
                return 1;
            }
        }
    }

    printf("[PASS] Test 11: Vault-Blinded Ephemeral Targets (JSON lease parse + malformed rejection + blinded LUT/walk invariant + cohort ckpt isolation + 4/4 cross-cohort Vault unblinding exact)\n");
    return 0;
}

/* ==================== Empirical Multi-Lease Solve-Speed Benchmark (--bench-solve) ==================== */

#define BENCH_COHORTS 4u
#define BENCH_BATCH_TRIALS 32u

typedef struct {
    kng_fe256_t x;
    int32_t     a_true;
    int64_t     s_true;
    bool        used;
} bench_dp_slot_t;

typedef struct {
    bench_dp_slot_t *slots;
    size_t           cap;
    size_t           count;
} bench_dp_table_t;

static bool bench_dp_table_init(bench_dp_table_t *t, size_t initial_cap) {
    size_t cap = 1024u;
    while (cap < initial_cap) cap <<= 1u;
    t->slots = (bench_dp_slot_t *)calloc(cap, sizeof(bench_dp_slot_t));
    if (!t->slots) return false;
    t->cap = cap;
    t->count = 0u;
    return true;
}

static void bench_dp_table_free(bench_dp_table_t *t) {
    free(t->slots);
    t->slots = NULL;
    t->cap = 0u;
    t->count = 0u;
}

static inline size_t bench_fe_hash(const kng_fe256_t *x) {
    uint64_t h = ((uint64_t)x->d[1] << 32) | (uint64_t)x->d[0];
    h ^= (((uint64_t)x->d[3] << 32) | (uint64_t)x->d[2]) * 0x9e3779b97f4a7c15ULL;
    h ^= h >> 30;
    h *= 0xbf58476d1ce4e5b9ULL;
    h ^= h >> 27;
    return (size_t)h;
}

static bool bench_dp_table_grow(bench_dp_table_t *t) {
    size_t new_cap = t->cap * 2u;
    bench_dp_slot_t *ns = (bench_dp_slot_t *)calloc(new_cap, sizeof(bench_dp_slot_t));
    if (!ns) return false;
    size_t mask = new_cap - 1u;
    for (size_t i = 0; i < t->cap; ++i) {
        if (!t->slots[i].used) continue;
        size_t pos = bench_fe_hash(&t->slots[i].x) & mask;
        while (ns[pos].used) pos = (pos + 1u) & mask;
        ns[pos] = t->slots[i];
    }
    free(t->slots);
    t->slots = ns;
    t->cap = new_cap;
    return true;
}

/* Inserts (x, a_true, s_true) into Vault table; returns true iff collision recovers exact k_target */
static bool bench_dp_table_insert_and_check(
    bench_dp_table_t *t,
    const kng_fe256_t *x,
    int32_t a_true,
    int64_t s_true,
    uint32_t bit_width,
    const kng_affine_t *q_target,
    uint64_t expected_k,
    bool *out_solved
) {
    *out_solved = false;
    if ((t->count + 1u) * 2u >= t->cap) {
        if (!bench_dp_table_grow(t)) return false;
    }
    size_t mask = t->cap - 1u;
    size_t pos  = bench_fe_hash(x) & mask;
    while (t->slots[pos].used) {
        if (kng_fe_eq(&t->slots[pos].x, x)) {
            if (t->slots[pos].a_true == a_true && t->slots[pos].s_true == s_true) {
                return true; /* Exact duplicate trail */
            }
            uint64_t k_rec = 0ULL;
            if (vault_recover_key_from_collision(
                    t->slots[pos].a_true, t->slots[pos].s_true,
                    a_true, s_true, bit_width, q_target, &k_rec)) {
                if (k_rec == expected_k) {
                    *out_solved = true;
                    return true;
                }
            }
        }
        pos = (pos + 1u) & mask;
    }
    t->slots[pos].x      = *x;
    t->slots[pos].a_true = a_true;
    t->slots[pos].s_true = s_true;
    t->slots[pos].used   = true;
    t->count++;
    return true;
}

static inline uint32_t bench_rng32(uint64_t *state) {
    return (uint32_t)(ref_splitmix64(state) >> 32);
}

static void bench_spawn_walker_from_sched(
    cpu_walker_t *w,
    const kng_tables_t *tables,
    const kng_affine_t cohort_sp[4],
    uint32_t stage,
    uint64_t *rng
) {
    const uint32_t *sched = tables->sched_words;
    const uint32_t *lut   = tables->lut_words;
    const uint32_t NV     = tables->meta.NV;
    const uint32_t S      = tables->meta.S;
    const uint32_t R      = tables->meta.R;
    const uint32_t NbT    = tables->meta.NbT;
    const uint32_t NbW    = tables->meta.NbW;
    const uint32_t L      = tables->meta.L;
    const uint32_t tame_mode = tables->meta.tame_mode;

    uint32_t col = bench_rng32(rng) % NV;
    float u01 = (float)bench_rng32(rng) * (1.0f / 4294967296.0f);
    uint32_t snv = S * NV;
    uint32_t safe_stage = (stage < S) ? stage : (S - 1u);
    uint32_t aoff = safe_stage * NV + col;
    float aprob = 0.0f;
    memcpy(&aprob, &sched[KNG_SCHED_HEADER_WORDS + aoff], sizeof(aprob));
    uint32_t aidx = sched[KNG_SCHED_HEADER_WORDS + snv + aoff];
    uint32_t lo = (u01 < aprob) ? col : aidx;
    if (lo >= NV) lo = col;

    uint32_t ia = 0u, p = 0u, d = 0u;
    if (lo < NbT * R) {
        ia = 0u; p = lo / R; d = lo % R;
    } else {
        uint32_t t = lo - NbT * R;
        uint32_t stride_a = NbW * R;
        ia = 1u + (t / stride_a);
        if (ia >= 4u) ia = 3u;
        uint32_t rem = t % stride_a;
        p = rem / R;
        d = rem % R;
    }

    int32_t ro_off = (int32_t)sched[124u + ia * R + d];
    int32_t cnt    = (int32_t)sched[124u + ia * R + d + 1u] - ro_off;
    uint32_t r_val = 0u;
    if (cnt > 0) {
        uint32_t r_idx = (uint32_t)ro_off + (bench_rng32(rng) % (uint32_t)cnt);
        r_val = sched[KNG_SCHED_HEADER_WORDS + 2u * snv + r_idx];
    }

    int64_t U = 0;
    if (ia == 0u && (tame_mode == 0u || (tame_mode == 3u && p == 0u))) {
        uint64_t ht = ((uint64_t)sched[119u] << 32) | (uint64_t)sched[118u];
        uint64_t n_pts_half = ht / (uint64_t)L;
        uint64_t q_mag = (n_pts_half > 0ULL) ? (ref_splitmix64(rng) % n_pts_half) : 0ULL;
        uint64_t mag = q_mag * (uint64_t)L + (uint64_t)r_val;
        if (mag == 0ULL) mag = (uint64_t)L;
        U = (bench_rng32(rng) & 1u) ? -(int64_t)mag : (int64_t)mag;
    } else {
        uint32_t p_sp = (ia > 0u || tame_mode != 3u) ? p : (p - 1u);
        uint64_t B = ((uint64_t)sched[16u + ia * 6u + 1u] << 32) | (uint64_t)sched[16u + ia * 6u];
        uint64_t lo_u = B * (uint64_t)p_sp;
        uint64_t mod_lo = lo_u % (uint64_t)L;
        uint64_t adj = ((uint64_t)r_val + (uint64_t)L - mod_lo) % (uint64_t)L;
        uint64_t first = lo_u + adj;
        uint64_t n_pts = B / (uint64_t)L;
        uint64_t q_off = (n_pts > 0ULL) ? (ref_splitmix64(rng) % n_pts) : 0ULL;
        uint64_t mag = first + q_off * (uint64_t)L;
        if (mag == 0ULL) mag = (uint64_t)L;
        U = (bench_rng32(rng) & 1u) ? -(int64_t)mag : (int64_t)mag;
    }

    int32_t a0 = 0;
    memcpy(&a0, &sched[ia], sizeof(a0));

    kng_affine_t pt;
    for (int attempt = 0; attempt < 2; ++attempt) {
        kng_jac_t jp;
        kng_fe_zero(&jp.x); kng_fe_zero(&jp.y); kng_fe_one(&jp.z); jp.inf = 1u;
        if (ia > 0u) {
            jp.x = cohort_sp[ia].x;
            jp.y = cohort_sp[ia].y;
            kng_fe_one(&jp.z);
            jp.inf = 0u;
        }
        bool neg_u = (U < 0);
        uint64_t au = neg_u ? (uint64_t)(-U) : (uint64_t)U;
        for (uint32_t b_off = 0u; b_off < 8u && au != 0ULL; ++b_off) {
            uint32_t nib = (uint32_t)(au & 0xFFULL);
            au >>= 8u;
            if (nib != 0u) {
                size_t gidx = (size_t)b_off * 256u + (size_t)nib;
                kng_affine_t gp;
                memcpy(gp.x.d, lut + 12416u + gidx * 8u, 32);
                memcpy(gp.y.d, lut + 61568u + gidx * 8u, 32);
                gp.inf = 0u;
                if (neg_u) kng_fe_neg(&gp.y, &gp.y);
                kng_jac_madd(&jp, &jp, &gp);
            }
        }
        kng_batch_jac_to_affine(&pt, &jp, 1u);
        if (!pt.inf) break;
        U += (int64_t)L;
    }

    memset(w, 0, sizeof(*w));
    i64_to_s192(&w->s0, U);
    uint32_t eps_neg = 0u, i_cur = 0u, j_next = 0u;
    (void)kng_wh_bootstrap_affine(lut, &pt.x, &pt.y, &w->wx, &w->wy, &eps_neg, &i_cur, &j_next);
    uint64_t st64 = kng_wh_state64(w->wx.d[0], w->wx.d[1], j_next, 0u);
    uint32_t blam = bench_rng32(rng) & 15u;
    uint32_t bpow = 1u + (bench_rng32(rng) % 9u);
    w->flags = kng_pack_flags_wh(KNG_MODE_NORM, 1u, eps_neg, a0, 0u, i_cur, j_next, 0u);
    w->r0    = (uint32_t)st64;
    w->r1    = (uint32_t)(st64 >> 32);
    w->r2    = w->r0;
    w->r3    = w->r1;
    w->r4    = (blam & 0xffffu) | ((bpow & 31u) << 27u);
    w->r5    = 0u;
    w->r6    = 0u;
    w->r7    = 0u;
    w->r8    = 0u;
    w->batch = ref_splitmix64(rng) & 7ULL;
}

typedef struct {
    uint64_t         k_secret;
    kng_affine_t     q_target;
    kng_affine_t     cohort_sp[BENCH_COHORTS][4];
    int32_t          sigma_m[BENCH_COHORTS];
    int64_t          beta_m[BENCH_COHORTS];
    cpu_walker_t     walkers[BENCH_COHORTS];
    bench_dp_table_t dp_table;
    uint64_t         steps;
    uint64_t         dps_collected;
    uint64_t         rng;
    uint32_t         trial_idx;
    bool             active;
} bench_trial_state_t;

static void bench_batch_inv_inplace(
    kng_fe256_t *out,
    const kng_fe256_t *in,
    kng_fe256_t *pref,
    size_t n
) {
    if (n == 0u) return;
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
    for (size_t k = n; k > 0u; --k) {
        size_t i = k - 1u;
        if (kng_fe_is_zero(&in[i])) {
            kng_fe_zero(&out[i]);
        } else {
            kng_fe_mul(&out[i], &inv_acc, &pref[i]);
            kng_fe_mul(&inv_acc, &inv_acc, &in[i]);
        }
    }
}

static int cmp_u64_asc(const void *a, const void *b) {
    uint64_t va = *(const uint64_t *)a;
    uint64_t vb = *(const uint64_t *)b;
    return (va < vb) ? -1 : ((va > vb) ? 1 : 0);
}

typedef struct {
    uint64_t *steps_per_trial;
    uint32_t  solved_count;
    uint32_t  total_trials;
    uint64_t  total_dps;
    double    wall_ms;
    double    mean_steps;
    double    median_steps;
    double    mean_keff;
    double    median_keff;
} bench_regime_result_t;

static bool run_bench_regime(
    const kng_puzzle_config_t *base_puz,
    const kng_tables_t *tables,
    const uint64_t *trial_keys,
    uint32_t trials,
    bool use_blinded_cohorts,
    bench_regime_result_t *out_res
) {
    memset(out_res, 0, sizeof(*out_res));
    out_res->total_trials = trials;
    out_res->steps_per_trial = (uint64_t *)calloc(trials, sizeof(uint64_t));
    if (!out_res->steps_per_trial) return false;

    const uint32_t batch_n = (trials < BENCH_BATCH_TRIALS) ? trials : BENCH_BATCH_TRIALS;
    const size_t max_w = (size_t)batch_n * BENCH_COHORTS;
    bench_trial_state_t *slots = (bench_trial_state_t *)calloc(batch_n, sizeof(bench_trial_state_t));
    kng_fe256_t *dx_arr   = (kng_fe256_t *)malloc(max_w * sizeof(kng_fe256_t));
    kng_fe256_t *dy_arr   = (kng_fe256_t *)malloc(max_w * sizeof(kng_fe256_t));
    kng_fe256_t *inv_arr  = (kng_fe256_t *)malloc(max_w * sizeof(kng_fe256_t));
    kng_fe256_t *pref_arr = (kng_fe256_t *)malloc(max_w * sizeof(kng_fe256_t));
    kng_affine_t *jp_arr  = (kng_affine_t *)malloc(max_w * sizeof(kng_affine_t));
    kng_u128_t   *jm_arr  = (kng_u128_t *)malloc(max_w * sizeof(kng_u128_t));
    uint32_t *w_slot_idx  = (uint32_t *)malloc(max_w * sizeof(uint32_t));
    uint32_t *w_coh_idx   = (uint32_t *)malloc(max_w * sizeof(uint32_t));
    if (!slots || !dx_arr || !dy_arr || !inv_arr || !pref_arr ||
        !jp_arr || !jm_arr || !w_slot_idx || !w_coh_idx) {
        free(slots); free(dx_arr); free(dy_arr); free(inv_arr); free(pref_arr);
        free(jp_arr); free(jm_arr); free(w_slot_idx); free(w_coh_idx);
        return false;
    }

    const uint64_t N_u64 = 1ULL << (base_puz->bit_width - 1u);
    const uint64_t max_beta_L = (N_u64 / 64ULL) / (uint64_t)base_puz->modulus_L;
    const uint64_t safe_beta_L = (max_beta_L > 4ULL) ? max_beta_L : 4ULL;
    const uint64_t max_trail_ticks = (uint64_t)ceil((24.0 * pow(2.0, base_puz->dp_shift)) / 8.0);
    const uint32_t *lut = tables->lut_words;

    kng_affine_t g;
    kng_secp_gen_g(&g);

    uint32_t next_trial = 0u;
    uint32_t active_trials = 0u;
    bool ok = true;

    double t0 = bench_monotonic_ms();

    for (;;) {
        /* Fill any inactive slots with new trials */
        for (uint32_t s = 0u; s < batch_n && next_trial < trials; ++s) {
            if (slots[s].active) continue;
            uint32_t tid = next_trial++;
            bench_trial_state_t *ts = &slots[s];
            memset(ts, 0, sizeof(*ts));
            ts->trial_idx = tid;
            ts->k_secret  = trial_keys[tid];
            ts->rng       = 0x71c9e2a4b8d0f531ULL ^ ((uint64_t)tid * 0x9e3779b97f4a7c15ULL)
                          ^ (use_blinded_cohorts ? 0xdeadbeef12345678ULL : 0x12345678deadbeefULL);

            kng_fe256_t k_fe;
            kng_fe_zero(&k_fe);
            k_fe.d[0] = (uint32_t)(ts->k_secret & 0xFFFFFFFFULL);
            k_fe.d[1] = (uint32_t)(ts->k_secret >> 32);
            kng_scalar_mul_u256(&ts->q_target, &k_fe, &g);

            char pub_hex[68];
            compress_pubkey_hex(pub_hex, &ts->q_target);
            kng_affine_t unb_sp[4];
            if (!kng_build_species_points(unb_sp, pub_hex, base_puz->bit_width) ||
                !bench_dp_table_init(&ts->dp_table, 256u)) {
                ok = false;
                break;
            }

            int32_t sign_flip = (ref_splitmix64(&ts->rng) & 1ULL) ? 1 : -1;
            for (uint32_t c = 0u; c < BENCH_COHORTS; ++c) {
                if (use_blinded_cohorts) {
                    ts->sigma_m[c] = (c & 1u) ? -sign_flip : sign_flip;
                    int64_t b_mult = (int64_t)(ref_splitmix64(&ts->rng) % (2ULL * safe_beta_L + 1ULL))
                                   - (int64_t)safe_beta_L;
                    if (b_mult == 0) b_mult = (int64_t)(c + 1u);
                    ts->beta_m[c] = b_mult * (int64_t)base_puz->modulus_L;
                    char bhex[3][68];
                    if (!make_blinded_cohort(bhex, &unb_sp[1], ts->sigma_m[c], ts->beta_m[c]) ||
                        !kng_build_species_points_from_blinded(ts->cohort_sp[c], (const char (*)[68])bhex)) {
                        ok = false;
                        break;
                    }
                } else {
                    ts->sigma_m[c] = 1;
                    ts->beta_m[c]  = 0;
                    memcpy(ts->cohort_sp[c], unb_sp, sizeof(unb_sp));
                }
                bench_spawn_walker_from_sched(&ts->walkers[c], tables, ts->cohort_sp[c], 0u, &ts->rng);
            }
            if (!ok) break;
            ts->active = true;
            active_trials++;
        }
        if (!ok || active_trials == 0u) break;

        /* Gather all active walkers across active trials for 1 batched Montgomery inversion */
        size_t nw = 0u;
        for (uint32_t s = 0u; s < batch_n; ++s) {
            if (!slots[s].active) continue;
            for (uint32_t c = 0u; c < BENCH_COHORTS; ++c) {
                const cpu_walker_t *w = &slots[s].walkers[c];
                uint32_t jt = kng_flag_j_next(w->flags);
                kng_affine_t jp;
                jp.inf = 0u;
                kng_wh_load_jump(lut, jt, &jp.x, &jp.y, &jm_arr[nw]);
                jp_arr[nw] = jp;
                kng_fe_sub(&dx_arr[nw], &w->wx, &jp.x);
                w_slot_idx[nw] = s;
                w_coh_idx[nw]  = c;
                nw++;
            }
        }

        bench_batch_inv_inplace(inv_arr, dx_arr, pref_arr, nw);

        for (size_t i = 0u; i < nw; ++i) {
            uint32_t s = w_slot_idx[i];
            uint32_t c = w_coh_idx[i];
            bench_trial_state_t *ts = &slots[s];
            if (!ts->active) continue;

            cpu_walker_t *w = &ts->walkers[c];
            ts->steps++;
            if (kng_fe_is_zero(&dx_arr[i])) {
                double tau = (double)ts->steps / base_puz->expected_ops;
                uint32_t stg = kng_stage_for_tau(tables, tau);
                bench_spawn_walker_from_sched(w, tables, ts->cohort_sp[c], stg, &ts->rng);
                continue;
            }

            uint32_t flags    = w->flags;
            uint32_t mode     = kng_flag_mode(flags);
            uint32_t step_neg = kng_flag_step_neg(flags);
            uint32_t old_eps  = kng_flag_eps_neg(flags);
            int32_t  a0       = kng_flag_a0(flags);
            uint32_t esc_att  = kng_flag_esc_att(flags);
            uint32_t it       = kng_flag_i_cur(flags);
            uint32_t jt       = kng_flag_j_next(flags);
            kng_fe256_t old_wx = w->wx, wlam = w->wy;
            kng_u128_t  old_dl = w->delta_l;

            kng_fe256_t jx_it, jy_it, da, db, num, q, lam_cur, lam2, rx, dx_prev, prod, u, y_raw;
            kng_wh_load_jump(lut, it, &jx_it, &jy_it, NULL);
            kng_fe_sub(&da, &jp_arr[i].x, &jx_it);
            if (step_neg != 0u) kng_fe_sub(&db, &jy_it, &jp_arr[i].y);
            else                kng_fe_add(&db, &jy_it, &jp_arr[i].y);
            kng_fe_mul(&num, &wlam, &da);
            kng_fe_add(&num, &num, &db);
            kng_fe_mul(&q, &num, &inv_arr[i]);
            kng_fe_add(&lam_cur, &wlam, &q);
            if (step_neg == 0u && !kng_fe_is_zero(&lam_cur)) kng_fe_neg(&lam_cur, &lam_cur);

            kng_fe_sqr(&lam2, &lam_cur);
            kng_fe_sub(&rx, &lam2, &old_wx);
            kng_fe_sub(&rx, &rx, &jp_arr[i].x);

            kng_fe_sub(&dx_prev, &rx, &jp_arr[i].x);
            kng_fe_mul(&prod, &lam_cur, &dx_prev);
            kng_fe_add(&u, &jp_arr[i].y, &prod);
            kng_fe_neg(&y_raw, &u);
            if (kng_fe_is_zero(&y_raw)) {
                double tau = (double)ts->steps / base_puz->expected_ops;
                uint32_t stg = kng_stage_for_tau(tables, tau);
                bench_spawn_walker_from_sched(w, tables, ts->cohort_sp[c], stg, &ts->rng);
                continue;
            }
            uint32_t raw_neg = kng_fe_le_half_p(&y_raw) ? 0u : 1u;

            kng_u128_t dl_step;
            kng_u128_add(&dl_step, &old_dl, &jm_arr[i]);
            uint32_t eps_step = old_eps ^ raw_neg;
            if (raw_neg != 0u) kng_u128_neg(&dl_step, &dl_step);

            if (kng_is_thresh_hit(&rx, base_puz->dp_thresh_hi, base_puz->dp_thresh_lo)) {
                int32_t a_c = eps_step ? -a0 : a0;
                kng_s192_t s_192;
                kng_s192_reconstruct(&s_192, &w->s0, eps_step, &dl_step, base_puz->modulus_L);
                int64_t s_c = 0;
                if (s192_to_i64_checked(&s_192, &s_c)) {
                    if (a_c < 0 || (a_c == 0 && s_c < 0)) {
                        a_c = -a_c;
                        s_c = -s_c;
                    }
                    int32_t a_true = a_c * ts->sigma_m[c];
                    int64_t s_true = s_c + (int64_t)a_c * ts->beta_m[c];
                    ts->dps_collected++;
                    bool solved = false;
                    if (!bench_dp_table_insert_and_check(
                            &ts->dp_table, &rx, a_true, s_true,
                            base_puz->bit_width, &ts->q_target, ts->k_secret, &solved)) {
                        ok = false;
                        break;
                    }
                    if (solved) {
                        out_res->steps_per_trial[ts->trial_idx] = ts->steps;
                        out_res->solved_count++;
                        out_res->total_dps += ts->dps_collected;
                        bench_dp_table_free(&ts->dp_table);
                        ts->active = false;
                        active_trials--;
                        continue;
                    }
                }
                double tau = (double)ts->steps / base_puz->expected_ops;
                uint32_t stg = kng_stage_for_tau(tables, tau);
                bench_spawn_walker_from_sched(w, tables, ts->cohort_sp[c], stg, &ts->rng);
                continue;
            }

            bool do_rare = ((w->batch & 7ULL) == 0ULL);
            w->batch++;
            uint32_t jc = kng_wh_main_j(rx.d[2], rx.d[3]);
            uint32_t next_mode = mode;
            uint32_t step_neg_out, eps_out, esc_att_out, i_cur_out, j_next_out;
            if (mode == KNG_MODE_CANON_ESC) {
                w->wx = rx; w->wy = lam_cur; w->delta_l = dl_step;
                eps_out = eps_step; i_cur_out = jt; step_neg_out = raw_neg;
                esc_att_out = 0u; j_next_out = jc;
            } else if (raw_neg == 1u && jc == jt) {
                if (jt < KNG_JUMP_COUNT && kng_fe_cmp(&old_wx, &rx) < 0) {
                    w->wx = old_wx; w->wy = lam_cur; w->delta_l = old_dl;
                    eps_out = old_eps; i_cur_out = jt; step_neg_out = 1u;
                    esc_att_out = 1u; j_next_out = kng_wh_esc_j(old_wx.d[0], old_wx.d[1], 0u);
                } else {
                    w->wx = rx; w->wy = lam_cur; w->delta_l = dl_step;
                    eps_out = eps_step; i_cur_out = jt; step_neg_out = 1u;
                    j_next_out = kng_wh_esc_j(rx.d[0], rx.d[1], esc_att);
                    esc_att_out = (esc_att + 1u) & 3u;
                }
            } else {
                w->wx = rx; w->wy = lam_cur; w->delta_l = dl_step;
                eps_out = eps_step; i_cur_out = jt; step_neg_out = raw_neg;
                esc_att_out = 0u; j_next_out = jc;
            }
            if (mode != KNG_MODE_NORM || do_rare) {
                kng_wh_ref_step_rare(
                    &next_mode, &j_next_out,
                    &w->r0, &w->r1, &w->r2, &w->r3, &w->r4, &w->r5, &w->r6, &w->r7, &w->r8,
                    w->wx.d[0], w->wx.d[1], esc_att_out, do_rare, max_trail_ticks);
            }
            if (next_mode == KNG_MODE_DEAD) {
                double tau = (double)ts->steps / base_puz->expected_ops;
                uint32_t stg = kng_stage_for_tau(tables, tau);
                bench_spawn_walker_from_sched(w, tables, ts->cohort_sp[c], stg, &ts->rng);
                continue;
            }
            w->flags = kng_pack_flags_wh(next_mode, step_neg_out, eps_out, a0, esc_att_out, i_cur_out, j_next_out, 0u);
        }
        if (!ok) break;
    }

    double t1 = bench_monotonic_ms();
    out_res->wall_ms = t1 - t0;

    for (uint32_t s = 0u; s < batch_n; ++s) {
        if (slots[s].active) bench_dp_table_free(&slots[s].dp_table);
    }
    free(slots); free(dx_arr); free(dy_arr); free(inv_arr); free(pref_arr);
    free(jp_arr); free(jm_arr); free(w_slot_idx); free(w_coh_idx);

    if (!ok || out_res->solved_count != trials) return false;

    uint64_t *sorted = (uint64_t *)malloc(trials * sizeof(uint64_t));
    if (!sorted) return false;
    double sum = 0.0;
    for (uint32_t i = 0u; i < trials; ++i) {
        sorted[i] = out_res->steps_per_trial[i];
        sum += (double)out_res->steps_per_trial[i];
    }
    qsort(sorted, trials, sizeof(uint64_t), cmp_u64_asc);
    double med = (trials & 1u)
        ? (double)sorted[trials / 2u]
        : 0.5 * ((double)sorted[trials / 2u - 1u] + (double)sorted[trials / 2u]);
    free(sorted);

    double sqrt_n = pow(2.0, 0.5 * (double)(base_puz->bit_width - 1u));
    out_res->mean_steps   = sum / (double)trials;
    out_res->median_steps = med;
    out_res->mean_keff    = out_res->mean_steps / sqrt_n;
    out_res->median_keff  = out_res->median_steps / sqrt_n;
    return true;
}

static int run_bench_solve(const char *k13_path, uint32_t trials, uint32_t bit_width) {
    if (trials < 1u || trials > 512u || bit_width < 28u || bit_width > 44u) {
        fprintf(stderr, "[bench-solve] Invalid args: trials=%u (1..512), bit_width=%u (28..44)\n",
                trials, bit_width);
        return 2;
    }

    kng_puzzle_config_t puz;
    kng_puzzle_default_140(&puz);
    puz.bit_width          = bit_width;
    /* Scale dp_shift and jump max_mult so L_DP << max_mult << N/L (matches Puzzle #140's
     * cycle-free random-walk regime where trails hit DPs cleanly without self-looping). */
    double dp_sh           = 0.5 * (double)bit_width - 11.0;
    if (dp_sh < 6.0) dp_sh = 6.0;
    puz.dp_shift           = dp_sh;
    double n_val           = pow(2.0, (double)(bit_width - 1u));
    double sqrt_ldp        = pow(2.0, 0.5 * dp_sh);
    double target_bar      = n_val / (16.0 * sqrt_ldp);
    uint64_t mm            = (uint64_t)llround((2.0 * target_bar) / (double)puz.modulus_L);
    if (mm < 4096ULL) mm = 4096ULL;
    puz.has_universal_jump    = true;
    puz.universal_max_mult_hi = 0ULL;
    puz.universal_max_mult_lo = mm;
    puz.universal_seed        = KNG_UNIVERSAL_JUMP_SEED ^ ((uint64_t)bit_width << 16);
    double thresh64        = pow(2.0, 64.0 - puz.dp_shift);
    puz.dp_thresh_hi       = (uint32_t)(thresh64 / 4294967296.0);
    puz.dp_thresh_lo       = (uint32_t)(thresh64 - (double)puz.dp_thresh_hi * 4294967296.0);
    double sqrt_n          = pow(2.0, 0.5 * (double)(bit_width - 1u));
    puz.expected_ops       = 0.9937 * sqrt_n;

    /* Generate paired random secret keys in [2^(b-1), 2^b - 1] */
    uint64_t *keys = (uint64_t *)malloc(trials * sizeof(uint64_t));
    if (!keys) return 1;
    uint64_t key_rng = 0x20261208b7c00140ULL ^ ((uint64_t)bit_width << 16) ^ (uint64_t)trials;
    uint64_t base_k = 1ULL << (bit_width - 1u);
    uint64_t mask_k = base_k - 1ULL;
    for (uint32_t i = 0u; i < trials; ++i) {
        keys[i] = base_k | (ref_splitmix64(&key_rng) & mask_k);
    }

    /* Build Design XIII K13B tables once per policy (tame-heavy vs balanced) */
    kng_tables_t tbl_th, tbl_bal;
    if (!kng_build_tables_from_file_with_blinded(&tbl_th, &puz, k13_path, "tame-heavy", NULL) ||
        !kng_build_tables_from_file_with_blinded(&tbl_bal, &puz, k13_path, "balanced", NULL)) {
        fprintf(stderr, "[bench-solve] FAIL: failed to build Design XIII tables\n");
        free(keys);
        return 1;
    }

    printf("=== BTCROO EMPIRICAL SOLVE-SPEED BENCHMARK (Breakthrough #1: Vault-Blinded Targets) ===\n");
    printf("Config: trials=%u (paired keys) | bit_width=%u (N=2^%u, sqrt(N)=%.0f) | dp_shift=%.1f (L_DP=%.0f) | leases=%u | schedule=%s\n",
           trials, bit_width, bit_width - 1u, sqrt_n, puz.dp_shift, pow(2.0, puz.dp_shift),
           BENCH_COHORTS, tbl_bal.meta.from_k13b ? "design-xiii-k13b" : "fallback-flat");

    bench_regime_result_t res_th, res_bl;
    if (!run_bench_regime(&puz, &tbl_th, keys, trials, false, &res_th)) {
        fprintf(stderr, "[bench-solve] FAIL: tame-heavy regime failed\n");
        free(res_th.steps_per_trial);
        kng_free_tables(&tbl_th);
        kng_free_tables(&tbl_bal);
        free(keys);
        return 1;
    }
    if (!run_bench_regime(&puz, &tbl_bal, keys, trials, true, &res_bl)) {
        fprintf(stderr, "[bench-solve] FAIL: Vault-Blinded balanced regime failed\n");
        free(res_th.steps_per_trial);
        free(res_bl.steps_per_trial);
        kng_free_tables(&tbl_th);
        kng_free_tables(&tbl_bal);
        free(keys);
        return 1;
    }

    double speedup_mean   = res_th.mean_steps / res_bl.mean_steps;
    double speedup_median = res_th.median_steps / res_bl.median_steps;
    double speedup_wall   = res_th.wall_ms / res_bl.wall_ms;

    printf("\n[tame-heavy (legacy live policy, 70%% tame / 30%% wild, unblinded)]\n");
    printf("  Recovered : %u/%u (100.0%% exact k*G == Q)\n", res_th.solved_count, res_th.total_trials);
    printf("  Mean      : %.0f steps (K_eff = %.4f * sqrt(N))\n", res_th.mean_steps, res_th.mean_keff);
    printf("  Median    : %.0f steps (K_eff = %.4f * sqrt(N))\n", res_th.median_steps, res_th.median_keff);
    printf("  Wall time : %.1f ms (total DPs = %" PRIu64 ")\n", res_th.wall_ms, res_th.total_dps);

    printf("\n[Vault-Blinded balanced (Breakthrough #1, 4 distinct blinded cohorts + Vault unblinding)]\n");
    printf("  Recovered : %u/%u (100.0%% exact k*G == Q)\n", res_bl.solved_count, res_bl.total_trials);
    printf("  Mean      : %.0f steps (K_eff = %.4f * sqrt(N))\n", res_bl.mean_steps, res_bl.mean_keff);
    printf("  Median    : %.0f steps (K_eff = %.4f * sqrt(N))\n", res_bl.median_steps, res_bl.median_keff);
    printf("  Wall time : %.1f ms (total DPs = %" PRIu64 ")\n", res_bl.wall_ms, res_bl.total_dps);

    printf("\n[Empirical Speedup: Vault-Blinded balanced vs tame-heavy]\n");
    printf("  Steps speedup (mean)   : %.3fx (K_eff %.4f -> %.4f)\n",
           speedup_mean, res_th.mean_keff, res_bl.mean_keff);
    printf("  Steps speedup (median) : %.3fx (K_eff %.4f -> %.4f)\n",
           speedup_median, res_th.median_keff, res_bl.median_keff);
    printf("  Wall-clock speedup     : %.3fx (%.1f ms -> %.1f ms)\n",
           speedup_wall, res_th.wall_ms, res_bl.wall_ms);

    free(res_th.steps_per_trial);
    free(res_bl.steps_per_trial);
    kng_free_tables(&tbl_th);
    kng_free_tables(&tbl_bal);
    free(keys);
    return 0;
}

/* ==================== Test 13: Blackwell Unsigned Subtractive Karatsuba Parity ==================== */

static void bwk_abs_diff128(
    uint32_t d[4], uint32_t *br_out,
    const uint32_t xh[4], const uint32_t xl[4]
) {
    uint64_t borrow = 0ULL;
    uint32_t tmp[4];
    for (int i = 0; i < 4; ++i) {
        uint64_t rhs = (uint64_t)xl[i] + borrow;
        uint64_t diff = (uint64_t)xh[i] - rhs;
        tmp[i] = (uint32_t)diff;
        borrow = ((uint64_t)xh[i] < rhs) ? 1ULL : 0ULL;
    }
    uint32_t br = borrow ? 0xFFFFFFFFu : 0u;
    /* Exact mirror of PTX: xor _br; add.cc _cf, _br, 1; addc.cc d[i], tmp[i], 0; */
    uint64_t cf = ((uint64_t)br + 1ULL) >> 32;
    for (int i = 0; i < 4; ++i) {
        uint64_t s = (uint64_t)(tmp[i] ^ br) + cf;
        d[i] = (uint32_t)s;
        cf = s >> 32;
    }
    *br_out = br;
}

static void bwk_abs_diff64(
    uint32_t d[2], uint32_t *br_out,
    const uint32_t xh[2], const uint32_t xl[2]
) {
    uint64_t borrow = 0ULL;
    uint32_t tmp[2];
    for (int i = 0; i < 2; ++i) {
        uint64_t rhs = (uint64_t)xl[i] + borrow;
        uint64_t diff = (uint64_t)xh[i] - rhs;
        tmp[i] = (uint32_t)diff;
        borrow = ((uint64_t)xh[i] < rhs) ? 1ULL : 0ULL;
    }
    uint32_t br = borrow ? 0xFFFFFFFFu : 0u;
    uint64_t cf = ((uint64_t)br + 1ULL) >> 32;
    for (int i = 0; i < 2; ++i) {
        uint64_t s = (uint64_t)(tmp[i] ^ br) + cf;
        d[i] = (uint32_t)s;
        cf = s >> 32;
    }
    *br_out = br;
}

static inline uint64_t bwk_addc64(uint64_t a, uint64_t b, uint64_t cin, uint64_t *cout) {
    uint64_t s1 = a + b;
    uint64_t c1 = (s1 < a) ? 1ULL : 0ULL;
    uint64_t s2 = s1 + cin;
    uint64_t c2 = (s2 < s1) ? 1ULL : 0ULL;
    *cout = c1 + c2;
    return s2;
}

static bool bwk_mul128_eo(uint32_t z[8], const uint32_t a[4], const uint32_t b[4]) {
    uint64_t e0 = (uint64_t)a[0] * (uint64_t)b[0];
    uint64_t e1 = (uint64_t)a[0] * (uint64_t)b[2];
    uint64_t c = 0ULL, c_chk = 0ULL;
    e1 = bwk_addc64(e1, (uint64_t)a[2] * (uint64_t)b[0], 0ULL, &c);
    uint64_t e2 = bwk_addc64((uint64_t)a[2] * (uint64_t)b[2], 0ULL, c, &c_chk);
    if (c_chk != 0ULL) return false;

    e1 = bwk_addc64(e1, (uint64_t)a[1] * (uint64_t)b[1], 0ULL, &c);
    e2 = bwk_addc64(e2, (uint64_t)a[1] * (uint64_t)b[3], c, &c);
    uint64_t e3 = bwk_addc64((uint64_t)a[3] * (uint64_t)b[3], 0ULL, c, &c_chk);
    if (c_chk != 0ULL) return false;

    e2 = bwk_addc64(e2, (uint64_t)a[3] * (uint64_t)b[1], 0ULL, &c);
    e3 = bwk_addc64(e3, 0ULL, c, &c_chk);
    if (c_chk != 0ULL) return false;

    uint64_t o0 = (uint64_t)a[0] * (uint64_t)b[1];
    uint64_t o1 = (uint64_t)a[0] * (uint64_t)b[3];
    o0 = bwk_addc64(o0, (uint64_t)a[1] * (uint64_t)b[0], 0ULL, &c);
    o1 = bwk_addc64(o1, (uint64_t)a[1] * (uint64_t)b[2], c, &c);
    uint64_t o2 = c;

    o1 = bwk_addc64(o1, (uint64_t)a[2] * (uint64_t)b[1], 0ULL, &c);
    o2 = bwk_addc64(o2, (uint64_t)a[2] * (uint64_t)b[3], c, &c_chk);
    if (c_chk != 0ULL) return false;

    o1 = bwk_addc64(o1, (uint64_t)a[3] * (uint64_t)b[0], 0ULL, &c);
    o2 = bwk_addc64(o2, (uint64_t)a[3] * (uint64_t)b[2], c, &c);
    uint32_t o7 = (uint32_t)c;

    z[0] = (uint32_t)e0;
    uint64_t m = (e0 >> 32) + (uint32_t)o0;                z[1] = (uint32_t)m; m >>= 32;
    m += (uint32_t)e1 + (o0 >> 32);                        z[2] = (uint32_t)m; m >>= 32;
    m += (e1 >> 32)   + (uint32_t)o1;                      z[3] = (uint32_t)m; m >>= 32;
    m += (uint32_t)e2 + (o1 >> 32);                        z[4] = (uint32_t)m; m >>= 32;
    m += (e2 >> 32)   + (uint32_t)o2;                      z[5] = (uint32_t)m; m >>= 32;
    m += (uint32_t)e3 + (o2 >> 32);                        z[6] = (uint32_t)m; m >>= 32;
    m += (e3 >> 32)   + (uint64_t)o7;                      z[7] = (uint32_t)m; m >>= 32;
    return m == 0ULL;
}

static bool bwk_mul64(uint32_t z[4], const uint32_t u[2], const uint32_t v[2]) {
    uint64_t e0 = (uint64_t)u[0] * (uint64_t)v[0];
    uint64_t e1 = (uint64_t)u[1] * (uint64_t)v[1];
    uint64_t o0 = (uint64_t)u[0] * (uint64_t)v[1];
    uint64_t c = 0ULL;
    o0 = bwk_addc64(o0, (uint64_t)u[1] * (uint64_t)v[0], 0ULL, &c);
    uint32_t o3 = (uint32_t)c;

    z[0] = (uint32_t)e0;
    uint64_t m = (e0 >> 32) + (uint32_t)o0;                z[1] = (uint32_t)m; m >>= 32;
    m += (uint32_t)e1 + (o0 >> 32);                        z[2] = (uint32_t)m; m >>= 32;
    m += (e1 >> 32)   + (uint64_t)o3;                      z[3] = (uint32_t)m; m >>= 32;
    return m == 0ULL;
}

static bool bwk_mul128_k2(uint32_t z[8], const uint32_t x[4], const uint32_t y[4]) {
    uint32_t dx[2], dy[2], br_x = 0u, br_y = 0u;
    bwk_abs_diff64(dx, &br_x, x + 2, x);
    bwk_abs_diff64(dy, &br_y, y + 2, y);
    uint32_t inv = ~(br_x ^ br_y);

    uint32_t p[4];
    if (!bwk_mul64(p, dx, dy)) return false;
    if (!bwk_mul64(z, x, y)) return false;
    if (!bwk_mul64(z + 4, x + 2, y + 2)) return false;

    uint32_t s[5];
    uint64_t cf = 0ULL;
    for (int i = 0; i < 4; ++i) {
        uint64_t v = (uint64_t)z[i] + (uint64_t)z[i + 4] + cf;
        s[i] = (uint32_t)v;
        cf = v >> 32;
    }
    s[4] = (uint32_t)cf;

    cf = ((uint64_t)inv + 1ULL) >> 32;
    for (int i = 0; i < 4; ++i) {
        uint64_t v = (uint64_t)s[i] + (uint64_t)(p[i] ^ inv) + cf;
        s[i] = (uint32_t)v;
        cf = v >> 32;
    }
    s[4] = (uint32_t)((uint64_t)s[4] + (uint64_t)inv + cf);

    cf = 0ULL;
    for (int i = 0; i < 5; ++i) {
        uint64_t v = (uint64_t)z[i + 2] + (uint64_t)s[i] + cf;
        z[i + 2] = (uint32_t)v;
        cf = v >> 32;
    }
    uint64_t top = (uint64_t)z[7] + cf;
    z[7] = (uint32_t)top;
    return (top >> 32) == 0ULL;
}

static bool bwk_combine256(uint32_t t[16], const uint32_t p[8], uint32_t inv) {
    uint32_t s[9];
    uint64_t cf = 0ULL;
    for (int i = 0; i < 8; ++i) {
        uint64_t v = (uint64_t)t[i] + (uint64_t)t[i + 8] + cf;
        s[i] = (uint32_t)v;
        cf = v >> 32;
    }
    s[8] = (uint32_t)cf;

    cf = ((uint64_t)inv + 1ULL) >> 32;
    for (int i = 0; i < 8; ++i) {
        uint64_t v = (uint64_t)s[i] + (uint64_t)(p[i] ^ inv) + cf;
        s[i] = (uint32_t)v;
        cf = v >> 32;
    }
    s[8] = (uint32_t)((uint64_t)s[8] + (uint64_t)inv + cf);

    cf = 0ULL;
    for (int i = 0; i < 9; ++i) {
        uint64_t v = (uint64_t)t[i + 4] + (uint64_t)s[i] + cf;
        t[i + 4] = (uint32_t)v;
        cf = v >> 32;
    }
    for (int i = 13; i < 16; ++i) {
        uint64_t v = (uint64_t)t[i] + cf;
        t[i] = (uint32_t)v;
        cf = v >> 32;
    }
    return cf == 0ULL;
}

static bool bwk_mul512_k1(uint32_t t[16], const kng_fe256_t *a, const kng_fe256_t *b) {
    uint32_t da[4], db[4], br_a = 0u, br_b = 0u;
    bwk_abs_diff128(da, &br_a, a->d + 4, a->d);
    bwk_abs_diff128(db, &br_b, b->d + 4, b->d);
    uint32_t inv = ~(br_a ^ br_b);

    uint32_t p[8];
    if (!bwk_mul128_eo(p, da, db)) return false;
    if (!bwk_mul128_eo(t, a->d, b->d)) return false;
    if (!bwk_mul128_eo(t + 8, a->d + 4, b->d + 4)) return false;
    return bwk_combine256(t, p, inv);
}

static bool bwk_mul512_k2(uint32_t t[16], const kng_fe256_t *a, const kng_fe256_t *b) {
    uint32_t da[4], db[4], br_a = 0u, br_b = 0u;
    bwk_abs_diff128(da, &br_a, a->d + 4, a->d);
    bwk_abs_diff128(db, &br_b, b->d + 4, b->d);
    uint32_t inv = ~(br_a ^ br_b);

    uint32_t p[8];
    if (!bwk_mul128_k2(p, da, db)) return false;
    if (!bwk_mul128_k2(t, a->d, b->d)) return false;
    if (!bwk_mul128_k2(t + 8, a->d + 4, b->d + 4)) return false;
    return bwk_combine256(t, p, inv);
}

static bool bwk_sqr128_eo(uint32_t u[8], const uint32_t a[4]) {
    uint64_t e1 = (uint64_t)a[0] * (uint64_t)a[2];
    uint64_t e2 = (uint64_t)a[1] * (uint64_t)a[3];
    uint64_t o0 = (uint64_t)a[0] * (uint64_t)a[1];
    uint64_t o1 = (uint64_t)a[0] * (uint64_t)a[3];
    uint64_t c = 0ULL, c_chk = 0ULL;
    o1 = bwk_addc64(o1, (uint64_t)a[1] * (uint64_t)a[2], 0ULL, &c);
    uint64_t o2 = bwk_addc64((uint64_t)a[2] * (uint64_t)a[3], 0ULL, c, &c_chk);
    if (c_chk != 0ULL) return false;

    uint32_t ol0 = (uint32_t)o0;
    uint64_t m = (uint32_t)e1 + (o0 >> 32);                uint32_t el1 = (uint32_t)m; m >>= 32;
    m += (e1 >> 32)   + (uint32_t)o1;                      uint32_t eh1 = (uint32_t)m; m >>= 32;
    m += (uint32_t)e2 + (o1 >> 32);                        uint32_t el2 = (uint32_t)m; m >>= 32;
    m += (e2 >> 32)   + (uint32_t)o2;                      uint32_t eh2 = (uint32_t)m; m >>= 32;
    m += (o2 >> 32);                                       uint32_t e6  = (uint32_t)m; m >>= 32;
    if (m != 0ULL) return false;

    /* Double upper-tri [1..6] -> [1..7] */
    m = (uint64_t)ol0 + (uint64_t)ol0;                     ol0 = (uint32_t)m; m >>= 32;
    m += (uint64_t)el1 + (uint64_t)el1;                    el1 = (uint32_t)m; m >>= 32;
    m += (uint64_t)eh1 + (uint64_t)eh1;                    eh1 = (uint32_t)m; m >>= 32;
    m += (uint64_t)el2 + (uint64_t)el2;                    el2 = (uint32_t)m; m >>= 32;
    m += (uint64_t)eh2 + (uint64_t)eh2;                    eh2 = (uint32_t)m; m >>= 32;
    m += (uint64_t)e6  + (uint64_t)e6;                     e6  = (uint32_t)m; m >>= 32;
    uint32_t u7 = (uint32_t)m;

    /* Fused 4 diagonal squares */
    uint64_t d0 = (uint64_t)a[0] * (uint64_t)a[0];
    u[0] = (uint32_t)d0;
    uint64_t w1 = (uint64_t)ol0 + (d0 >> 32);
    u[1] = (uint32_t)w1;
    c = w1 >> 32;

    uint64_t q0 = ((uint64_t)eh1 << 32) | (uint64_t)el1;
    uint64_t q1 = ((uint64_t)eh2 << 32) | (uint64_t)el2;
    uint64_t q2 = ((uint64_t)u7  << 32) | (uint64_t)e6;
    q0 = bwk_addc64(q0, (uint64_t)a[1] * (uint64_t)a[1], c, &c);
    q1 = bwk_addc64(q1, (uint64_t)a[2] * (uint64_t)a[2], c, &c);
    q2 = bwk_addc64(q2, (uint64_t)a[3] * (uint64_t)a[3], c, &c_chk);
    if (c_chk != 0ULL) return false;

    u[2] = (uint32_t)q0; u[3] = (uint32_t)(q0 >> 32);
    u[4] = (uint32_t)q1; u[5] = (uint32_t)(q1 >> 32);
    u[6] = (uint32_t)q2; u[7] = (uint32_t)(q2 >> 32);
    return true;
}

static bool bwk_sqr512_k1(uint32_t u[16], const kng_fe256_t *a) {
    uint32_t d[4], br_unused = 0u;
    bwk_abs_diff128(d, &br_unused, a->d + 4, a->d);
    (void)br_unused;

    uint32_t p[8];
    if (!bwk_sqr128_eo(p, d)) return false;
    if (!bwk_sqr128_eo(u, a->d)) return false;
    if (!bwk_sqr128_eo(u + 8, a->d + 4)) return false;

    uint32_t s[9];
    uint64_t cf = 0ULL;
    for (int i = 0; i < 8; ++i) {
        uint64_t v = (uint64_t)u[i] + (uint64_t)u[i + 8] + cf;
        s[i] = (uint32_t)v;
        cf = v >> 32;
    }
    s[8] = (uint32_t)cf;

    uint64_t borrow = 0ULL;
    for (int i = 0; i < 8; ++i) {
        uint64_t rhs = (uint64_t)p[i] + borrow;
        uint64_t diff = (uint64_t)s[i] - rhs;
        borrow = ((uint64_t)s[i] < rhs) ? 1ULL : 0ULL;
        s[i] = (uint32_t)diff;
    }
    if ((uint64_t)s[8] < borrow) return false;
    s[8] -= (uint32_t)borrow;

    cf = 0ULL;
    for (int i = 0; i < 9; ++i) {
        uint64_t v = (uint64_t)u[i + 4] + (uint64_t)s[i] + cf;
        u[i + 4] = (uint32_t)v;
        cf = v >> 32;
    }
    for (int i = 13; i < 16; ++i) {
        uint64_t v = (uint64_t)u[i] + cf;
        u[i] = (uint32_t)v;
        cf = v >> 32;
    }
    return cf == 0ULL;
}

static void bwk_schoolbook_mul512(uint32_t p[16], const kng_fe256_t *a, const kng_fe256_t *b) {
    memset(p, 0, 16u * sizeof(uint32_t));
    for (int i = 0; i < 8; ++i) {
        uint64_t carry = 0ULL;
        for (int j = 0; j < 8; ++j) {
            uint64_t prod = (uint64_t)a->d[j] * (uint64_t)b->d[i] + (uint64_t)p[i + j] + carry;
            p[i + j] = (uint32_t)prod;
            carry = prod >> 32;
        }
        p[i + 8] = (uint32_t)carry;
    }
}

static void bwk_reduce512_lazy(kng_fe256_t *out, const uint32_t p[16]) {
    uint32_t t[8];
    uint64_t c = 0ULL;
    for (int i = 0; i < 8; ++i) {
        uint64_t v = (uint64_t)p[i] + (uint64_t)p[8 + i] * 977ULL + c;
        t[i] = (uint32_t)v;
        c = v >> 32;
    }
    uint64_t c2 = 0ULL;
    for (int i = 0; i < 7; ++i) {
        uint64_t v = (uint64_t)t[i + 1] + (uint64_t)p[8 + i] + c2;
        t[i + 1] = (uint32_t)v;
        c2 = v >> 32;
    }
    uint64_t carry_top = c + (uint64_t)p[15] + c2;
    uint64_t c977 = carry_top * 977ULL;
    uint32_t f0 = (uint32_t)c977;
    uint32_t f1 = (uint32_t)(c977 >> 32);
    uint32_t c_lo = (uint32_t)carry_top;
    uint32_t c_hi = (uint32_t)(carry_top >> 32);

    uint64_t ov = 0ULL;
    uint64_t s = (uint64_t)t[0] + f0;          t[0] = (uint32_t)s; ov = s >> 32;
    s = (uint64_t)t[1] + f1 + ov;              t[1] = (uint32_t)s; ov = s >> 32;
    for (int i = 2; i < 8; ++i) {
        s = (uint64_t)t[i] + ov;               t[i] = (uint32_t)s; ov = s >> 32;
    }
    uint64_t ov2 = 0ULL;
    s = (uint64_t)t[1] + c_lo;                 t[1] = (uint32_t)s; ov2 = s >> 32;
    s = (uint64_t)t[2] + c_hi + ov2;           t[2] = (uint32_t)s; ov2 = s >> 32;
    for (int i = 3; i < 8; ++i) {
        s = (uint64_t)t[i] + ov2;              t[i] = (uint32_t)s; ov2 = s >> 32;
    }
    if ((ov + ov2) != 0ULL) {
        uint64_t w = (uint64_t)t[0] + 0x3d1ULL; t[0] = (uint32_t)w; w >>= 32;
        w += (uint64_t)t[1] + 1ULL;             t[1] = (uint32_t)w; w >>= 32;
        for (int i = 2; i < 8; ++i) {
            w += (uint64_t)t[i]; t[i] = (uint32_t)w; w >>= 32;
        }
    }
    memcpy(out->d, t, sizeof(t));
}

static bool bwk_check_pair(const kng_fe256_t *a, const kng_fe256_t *b, const char *tag, int idx) {
    uint32_t p_ref[16], p_k1[16], p_k2[16];
    bwk_schoolbook_mul512(p_ref, a, b);
    if (!bwk_mul512_k1(p_k1, a, b) || memcmp(p_ref, p_k1, sizeof(p_ref)) != 0) {
        fprintf(stderr, "[FAIL] Blackwell Karatsuba-1 mul512 mismatch (%s #%d)\n", tag, idx);
        return false;
    }
    if (!bwk_mul512_k2(p_k2, a, b) || memcmp(p_ref, p_k2, sizeof(p_ref)) != 0) {
        fprintf(stderr, "[FAIL] Blackwell Karatsuba-2 mul512 mismatch (%s #%d)\n", tag, idx);
        return false;
    }

    /* Solinas 512->256 lazy parity + canonical kng_fe_mul parity */
    kng_fe256_t r_ref_lazy, r_k1_lazy, r_k2_lazy;
    bwk_reduce512_lazy(&r_ref_lazy, p_ref);
    bwk_reduce512_lazy(&r_k1_lazy, p_k1);
    bwk_reduce512_lazy(&r_k2_lazy, p_k2);
    if (!kng_fe_eq(&r_ref_lazy, &r_k1_lazy) || !kng_fe_eq(&r_ref_lazy, &r_k2_lazy)) {
        fprintf(stderr, "[FAIL] Blackwell Karatsuba lazy Solinas mismatch (%s #%d)\n", tag, idx);
        return false;
    }
    kng_fe256_t a_norm, b_norm, r_host, r_k1_norm;
    cuda_ref_fe_norm(&a_norm, a);
    cuda_ref_fe_norm(&b_norm, b);
    kng_fe_mul(&r_host, &a_norm, &b_norm);
    cuda_ref_fe_norm(&r_k1_norm, &r_k1_lazy);
    if (!kng_fe_eq(&r_host, &r_k1_norm)) {
        fprintf(stderr, "[FAIL] Blackwell Karatsuba canonical fe_mul mismatch (%s #%d)\n", tag, idx);
        return false;
    }
    return true;
}

static bool bwk_check_sqr(const kng_fe256_t *a, const char *tag, int idx) {
    uint32_t u_ref[16], u_k1[16];
    bwk_schoolbook_mul512(u_ref, a, a);
    if (!bwk_sqr512_k1(u_k1, a) || memcmp(u_ref, u_k1, sizeof(u_ref)) != 0) {
        fprintf(stderr, "[FAIL] Blackwell Karatsuba-1 sqr512 mismatch (%s #%d)\n", tag, idx);
        return false;
    }
    kng_fe256_t r_ref_lazy, r_k1_lazy, a_norm, r_host, r_k1_norm;
    bwk_reduce512_lazy(&r_ref_lazy, u_ref);
    bwk_reduce512_lazy(&r_k1_lazy, u_k1);
    if (!kng_fe_eq(&r_ref_lazy, &r_k1_lazy)) {
        fprintf(stderr, "[FAIL] Blackwell Karatsuba-1 sqr lazy Solinas mismatch (%s #%d)\n", tag, idx);
        return false;
    }
    cuda_ref_fe_norm(&a_norm, a);
    kng_fe_sqr(&r_host, &a_norm);
    cuda_ref_fe_norm(&r_k1_norm, &r_k1_lazy);
    if (!kng_fe_eq(&r_host, &r_k1_norm)) {
        fprintf(stderr, "[FAIL] Blackwell Karatsuba-1 canonical fe_sqr mismatch (%s #%d)\n", tag, idx);
        return false;
    }
    return true;
}

static int test_blackwell_karatsuba_parity(void) {
    static const char *ADV_HEX[24] = {
        "0000000000000000000000000000000000000000000000000000000000000000", /* 0 */
        "0000000000000000000000000000000000000000000000000000000000000001", /* 1 */
        "00000000000000000000000000000000000000000000000000000000ffffffff", /* 2^32 - 1 */
        "0000000000000000000000000000000000000000000000000000000100000000", /* 2^32 */
        "000000000000000000000000000000000000000000000000ffffffffffffffff", /* 2^64 - 1 */
        "0000000000000000000000000000000000000000000000010000000000000000", /* 2^64 */
        "00000000000000000000000000000000ffffffffffffffffffffffffffffffff", /* 2^128 - 1 */
        "0000000000000000000000000000000100000000000000000000000000000000", /* 2^128 */
        "ffffffffffffffffffffffffffffffff00000000000000000000000000000000", /* (2^128 - 1) << 128 */
        "ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff", /* 2^256 - 1 (lazy max) */
        "fffffffffffffffffffffffffffffffffffffffffffffffffffffffefffffc2e", /* p - 1 */
        "fffffffffffffffffffffffffffffffffffffffffffffffffffffffefffffc2f", /* p (unnormalized) */
        "fffffffffffffffffffffffffffffffffffffffffffffffffffffffefffffc30", /* p + 1 (unnormalized) */
        "fffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffe", /* 2^256 - 2 (lazy) */
        "0000000000000000ffffffffffffffff0000000000000000ffffffffffffffff", /* A_H == A_L, max L2 diff */
        "ffffffffffffffff0000000000000000ffffffffffffffff0000000000000000", /* A_H == A_L, neg L2 diff */
        "800000000000000000000000000000007fffffffffffffffffffffffffffffff", /* A_H == A_L + 1 (carry chain) */
        "7fffffffffffffffffffffffffffffff80000000000000000000000000000000", /* A_H == A_L - 1 (borrow chain) */
        "00000000ffffffff00000000ffffffff00000000ffffffff00000000ffffffff", /* alternating even=FF */
        "ffffffff00000000ffffffff00000000ffffffff00000000ffffffff00000000", /* alternating odd=FF */
        "8000000080000000800000008000000080000000800000008000000080000000", /* MSB set every limb */
        "7fffffff7fffffff7fffffff7fffffff7fffffff7fffffff7fffffff7fffffff", /* 2^31 - 1 every limb */
        "79be667ef9dcbbac55a06295ce870b07029bfcdb2dce28d959f2815b16f81798", /* Gx */
        "483ada7726a3c4655da4fbfc0e1108a8fd17b448a68554199c47d08ffb10d4b8"  /* Gy */
    };

    kng_fe256_t adv[24];
    for (int i = 0; i < 24; ++i) {
        if (!kng_fe_from_hex(&adv[i], ADV_HEX[i])) {
            fprintf(stderr, "[FAIL] Test 12: failed to parse ADV_HEX[%d]\n", i);
            return 1;
        }
    }

    int mul_checked = 0;
    int sqr_checked = 0;
    for (int i = 0; i < 24; ++i) {
        if (!bwk_check_sqr(&adv[i], "adv", i)) return 1;
        sqr_checked++;
        for (int j = 0; j < 24; ++j) {
            if (!bwk_check_pair(&adv[i], &adv[j], "adv", i * 24 + j)) return 1;
            mul_checked++;
        }
    }

    uint64_t rng = 0x5b1a0c4e11f00d25ULL;
    const int n_prng = 25000;
    for (int i = 0; i < n_prng; ++i) {
        kng_fe256_t a, b;
        for (int w = 0; w < 8; ++w) {
            a.d[w] = (uint32_t)ref_splitmix64(&rng);
            b.d[w] = (uint32_t)ref_splitmix64(&rng);
        }
        int mode = i % 10;
        if (mode == 0) {
            /* Force lazy unnormalized [p, 2^256 - 1] inputs */
            for (int w = 2; w < 8; ++w) {
                a.d[w] = 0xFFFFFFFFu;
                b.d[w] = 0xFFFFFFFFu;
            }
            a.d[1] = 0xFFFFFFFEu | (a.d[1] & 1u);
            b.d[1] = 0xFFFFFFFEu | (b.d[1] & 1u);
        } else if (mode == 1) {
            /* Equal halves A_H == A_L (zero top-level diff) */
            for (int w = 0; w < 4; ++w) a.d[w + 4] = a.d[w];
        } else if (mode == 2) {
            /* Equal 64-bit sub-halves inside 128-bit halves */
            a.d[2] = a.d[0]; a.d[3] = a.d[1];
            b.d[6] = b.d[4]; b.d[7] = b.d[5];
        } else if (mode == 3) {
            /* Sparse 0x00000000 / 0xFFFFFFFF limb stress */
            uint64_t mask = ref_splitmix64(&rng);
            for (int w = 0; w < 8; ++w) {
                if ((mask >> w) & 1ULL) a.d[w] = ((mask >> (w + 8)) & 1ULL) ? 0xFFFFFFFFu : 0u;
                if ((mask >> (w + 16)) & 1ULL) b.d[w] = ((mask >> (w + 24)) & 1ULL) ? 0xFFFFFFFFu : 0u;
            }
        } else if (mode == 4) {
            /* Near-equal halves (|A_H - A_L| <= 1) to stress full 4-limb borrow/carry */
            for (int w = 0; w < 4; ++w) a.d[w + 4] = a.d[w];
            if (a.d[4] > 0u) a.d[4] -= 1u;
            for (int w = 0; w < 4; ++w) b.d[w + 4] = b.d[w];
            b.d[4] += 1u;
        }

        if (!bwk_check_pair(&a, &b, "prng", i)) return 1;
        mul_checked++;
        if (!bwk_check_sqr(&a, "prng", i)) return 1;
        sqr_checked++;
    }

    printf("[PASS] Test 12: Blackwell Subtractive Karatsuba K1/K2 mul512 (%d pairs) & K1 sqr512 (%d vecs) + Solinas 100%% bit-exact\n",
           mul_checked, sqr_checked);
    return 0;
}

/* ==================== Test 13: Small-b Shot-Noise Hub Calibration & p140-v4 Parity ==================== */

static int test_small_b_hub_calibration_and_p140_parity(const char *k13_path) {
    /* (a) Bit-exact Puzzle #140 (b=140, n_bits=139) LUT & Schedule SHA-256 parity */
    static const char EXPECTED_P140_LUT_SHA[65] =
        "32ae17a9a04b458cdf7e7d6f0fe15c48c6678e93e59c6abd6a35805c94436bd0";
    static const char EXPECTED_P140_SCHED_SHA[65] =
        "546f0cf9ad5c96a7b6bbebedead3c3e1e783b5360e3081d8a2fa3a36f113ae43";

    kng_puzzle_config_t p140;
    kng_puzzle_default_140(&p140);
    kng_tables_t t140;
    if (!kng_build_tables_from_file(&t140, &p140, k13_path)) {
        fprintf(stderr, "[FAIL] Test 13: kng_build_tables_from_file(p140) failed\n");
        return 1;
    }
    char lut_sha[65], sched_sha[65];
    sha256_hex(lut_sha, (const uint8_t *)t140.lut_words, t140.lut_word_count * sizeof(uint32_t));
    sha256_hex(sched_sha, (const uint8_t *)t140.sched_words, t140.sched_word_count * sizeof(uint32_t));
    kng_free_tables(&t140);

    if (strcmp(lut_sha, EXPECTED_P140_LUT_SHA) != 0) {
        fprintf(stderr, "[FAIL] Test 13: p140 LUT SHA mismatch: got %s expected %s\n",
                lut_sha, EXPECTED_P140_LUT_SHA);
        return 1;
    }
    if (strcmp(sched_sha, EXPECTED_P140_SCHED_SHA) != 0) {
        fprintf(stderr, "[FAIL] Test 13: p140 Sched SHA mismatch: got %s expected %s\n",
                sched_sha, EXPECTED_P140_SCHED_SHA);
        return 1;
    }

    /* Verify n_bits >= 55 (55, 64, 139) gives exact N >> 9 bit-for-bit */
    const uint32_t big_nbits[3] = { 55u, 64u, 139u };
    for (size_t i = 0u; i < 3u; ++i) {
        uint32_t nb = big_nbits[i];
        kng_fe256_t ht, expected;
        kng_calibrated_tame_hub_halfwidth(&ht, nb, KNG_DP_SHIFT_X2, KNG_MODULUS_L);
        kng_fe_zero(&expected);
        uint32_t bit = nb - 9u;
        expected.d[bit / 32u] = 1u << (bit % 32u);
        if (!kng_fe_eq(&ht, &expected)) {
            fprintf(stderr, "[FAIL] Test 13: n_bits=%u did not match exact N>>9\n", nb);
            return 1;
        }
    }

    /* (b) Small b = 32, 36, 40 smooth shot-noise hub expansion */
    const uint32_t small_b[3] = { 32u, 36u, 40u };
    const uint32_t dp_x2[3]   = { 12u, 16u, 20u }; /* dp_shift = 6, 8, 10 => K_trails = 2^9.5 */
    uint64_t ht_vals[3] = { 0ULL, 0ULL, 0ULL };
    for (size_t i = 0u; i < 3u; ++i) {
        uint32_t nb = small_b[i] - 1u;
        kng_fe256_t ht_cal, ht_more_trails;
        kng_calibrated_tame_hub_halfwidth(&ht_cal, nb, dp_x2[i], KNG_MODULUS_L);
        kng_calibrated_tame_hub_halfwidth(&ht_more_trails, nb, dp_x2[i] - 4u, KNG_MODULUS_L);

        uint64_t ht64 = ((uint64_t)ht_cal.d[1] << 32) | ht_cal.d[0];
        uint64_t ht_more64 = ((uint64_t)ht_more_trails.d[1] << 32) | ht_more_trails.d[0];
        uint64_t n_div_512 = 1ULL << (nb - 9u);
        uint64_t half_n = 1ULL << (nb - 1u);
        uint64_t max_ht = (uint64_t)llround((double)half_n * 0.45);
        uint64_t min_ht = (uint64_t)KNG_MODULUS_L * 64ULL;

        if (ht64 <= n_div_512 || ht64 > max_ht || ht64 < min_ht) {
            fprintf(stderr, "[FAIL] Test 13: b=%u calibrated H_T=%" PRIu64 " out of expected (%" PRIu64 ", %" PRIu64 "]\n",
                    small_b[i], ht64, n_div_512, max_ht);
            return 1;
        }
        /* More trails (smaller dp_shift) must smoothly shrink H_T toward N/512 */
        if (ht_more64 >= ht64 || ht_more64 < n_div_512) {
            fprintf(stderr, "[FAIL] Test 13: b=%u non-monotonic H_T shrinkage (%" PRIu64 " -> %" PRIu64 ")\n",
                    small_b[i], ht64, ht_more64);
            return 1;
        }
        ht_vals[i] = ht64;

        /* Verify write_sched_header embeds the calibrated ht192 at header offset 118 */
        kng_puzzle_config_t syn;
        kng_puzzle_default_140(&syn);
        syn.bit_width = small_b[i];
        syn.dp_shift  = (double)dp_x2[i] * 0.5;
        syn.has_universal_jump = false;
        kng_tables_t tsyn;
        if (!kng_build_tables(&tsyn, &syn, NULL, 0u)) {
            fprintf(stderr, "[FAIL] Test 13: fallback table build failed for b=%u\n", small_b[i]);
            return 1;
        }
        uint64_t hdr_ht = ((uint64_t)tsyn.sched_words[119u] << 32) | tsyn.sched_words[118u];
        kng_free_tables(&tsyn);
        if (hdr_ht != ht64) {
            fprintf(stderr, "[FAIL] Test 13: b=%u header ht192=%" PRIu64 " != calibrated %" PRIu64 "\n",
                    small_b[i], hdr_ht, ht64);
            return 1;
        }
    }

    printf("[PASS] Test 13: Small-b Shot-Noise Hub Calibration (p140-v4 SHA-256 bit-exact; b=32/36/40 H_T=%" PRIu64 "/%" PRIu64 "/%" PRIu64 ")\n",
           ht_vals[0], ht_vals[1], ht_vals[2]);
    return 0;
}

/* ==================== Test 14: Sub-70-Bit BSGS + 3M+1S Cubic-Rescaled + Twin-Leaf + Filter ==================== */

typedef struct {
    const bsgs_cubic_stride_t *stride;
    kng_affine_t               G;
    size_t                     checked;
    bool                       failed;
} bsgs_tree_parity_ctx_t;

static bool bsgs_tree_parity_cb(const kng_fe256_t *z, int64_t idx, void *user) {
    bsgs_tree_parity_ctx_t *ctx = (bsgs_tree_parity_ctx_t *)user;
    kng_fe256_t k_fe, x_rec;
    kng_fe_zero(&k_fe);
    k_fe.d[0] = (uint32_t)((uint64_t)idx & 0xFFFFFFFFULL);
    k_fe.d[1] = (uint32_t)((uint64_t)idx >> 32);
    kng_affine_t ref;
    kng_scalar_mul_u256(&ref, &k_fe, &ctx->G);
    kng_fe_mul(&x_rec, z, &ctx->stride->gamma);
    if (ref.inf || !kng_fe_eq(&x_rec, &ref.x)) {
        ctx->failed = true;
        return true;
    }
    ctx->checked++;
    return false;
}

static int test_bsgs_engine_and_cubic_xonly_parity(void) {
    /* 1. Round 5 3M+1S Cubic-Rescaled Completed-Square Weierstrass x-Only Parity */
    bsgs_cubic_stride_t st;
    if (!bsgs_cubic_stride_find(&st, 25000ULL, true) || !st.has_sigma) {
        fprintf(stderr, "[FAIL] Test 14: bsgs_cubic_stride_find failed\n");
        return 1;
    }

    /* Cross-check C_tilde against explicit formula (2*a - 9*a^4/(4*b^2)) * gamma^{-1} */
    {
        kng_fe256_t b2, four_b2, inv_4b2, a2, a4, nine_a4, frac, two_a, c_j, c_tilde_ref;
        kng_fe_sqr(&b2, &st.J.y);
        kng_fe_add(&four_b2, &b2, &b2);
        kng_fe_add(&four_b2, &four_b2, &four_b2);
        kng_fe_inv(&inv_4b2, &four_b2);
        kng_fe_sqr(&a2, &st.J.x);
        kng_fe_sqr(&a4, &a2);
        kng_fe_add(&nine_a4, &a4, &a4);      /* 2 */
        kng_fe_add(&nine_a4, &nine_a4, &nine_a4); /* 4 */
        kng_fe_add(&nine_a4, &nine_a4, &nine_a4); /* 8 */
        kng_fe_add(&nine_a4, &nine_a4, &a4); /* 9 */
        kng_fe_mul(&frac, &nine_a4, &inv_4b2);
        kng_fe_add(&two_a, &st.J.x, &st.J.x);
        kng_fe_sub(&c_j, &two_a, &frac);
        kng_fe_mul(&c_tilde_ref, &c_j, &st.inv_gamma);
        if (!kng_fe_eq(&c_tilde_ref, &st.C_tilde)) {
            fprintf(stderr, "[FAIL] Test 14: C_tilde formula mismatch\n");
            return 1;
        }
    }

    kng_affine_t G;
    kng_secp_gen_g(&G);
    const size_t B = 64u, STEPS = 32u;
    kng_fe256_t z_prev[64], z_cur[64], dx[64], inv[64], pref[64];
    kng_affine_t ref_pts[64];
    for (size_t i = 0u; i < B; ++i) {
        kng_fe256_t k;
        kng_fe_zero(&k);
        k.d[0] = (uint32_t)(777u + i * 3571u);
        kng_affine_t p0, p1;
        kng_scalar_mul_u256(&p0, &k, &G);
        kng_affine_add(&p1, &p0, &st.J);
        kng_fe_mul(&z_prev[i], &p0.x, &st.inv_gamma);
        kng_fe_mul(&z_cur[i], &p1.x, &st.inv_gamma);
        ref_pts[i] = p1;
    }
    for (size_t s = 0u; s < STEPS; ++s) {
        size_t zeros[64], nz = 0u;
        bsgs_cubic_xonly_batch_step(z_prev, z_cur, B, &st, dx, inv, pref, zeros, &nz);
        if (nz != 0u) {
            fprintf(stderr, "[FAIL] Test 14: unexpected zero denom in 3M+1S test\n");
            return 1;
        }
        for (size_t i = 0u; i < B; ++i) {
            kng_affine_t nxt;
            kng_affine_add(&nxt, &ref_pts[i], &st.J);
            ref_pts[i] = nxt;
            kng_fe256_t x_rec;
            kng_fe_mul(&x_rec, &z_cur[i], &st.gamma);
            if (!kng_fe_eq(&x_rec, &ref_pts[i].x)) {
                fprintf(stderr, "[FAIL] Test 14: 3M+1S mismatch lane=%zu step=%zu\n", i, s);
                return 1;
            }
        }
    }

    /* 2. Ternary Signed-Digit Twin-Leaf Baby-Step Tree on Isomorphic E' (243/243 exact) */
    {
        const uint32_t d_tree = 5u;
        const int64_t pow3[6] = { 1, 3, 9, 27, 81, 243 };
        kng_affine_t steps_zw[5];
        for (uint32_t r = 0u; r < d_tree; ++r) {
            kng_fe256_t sc;
            kng_fe_zero(&sc);
            sc.d[0] = (uint32_t)pow3[r];
            kng_affine_t p;
            kng_scalar_mul_u256(&p, &sc, &G);
            kng_fe_mul(&steps_zw[r].x, &p.x, &st.inv_gamma);
            kng_fe_mul(&steps_zw[r].y, &p.y, &st.inv_sigma3);
            steps_zw[r].inf = 0u;
        }
        bsgs_tree_node_t root;
        kng_fe256_t rc;
        kng_fe_zero(&rc);
        rc.d[0] = 122u; /* covers [1..243] */
        kng_affine_t r_aff;
        kng_scalar_mul_u256(&r_aff, &rc, &G);
        kng_fe_mul(&root.pt.x, &r_aff.x, &st.inv_gamma);
        kng_fe_mul(&root.pt.y, &r_aff.y, &st.inv_sigma3);
        root.pt.inf = 0u;
        root.idx = 122;

        bsgs_tree_node_t cur_buf[243], nxt_buf[243];
        kng_fe256_t tdx[243], tinv[243], tpref[243];
        bsgs_tree_parity_ctx_t pctx = { &st, G, 0u, false };
        uint64_t emitted = 0ULL;
        bsgs_ternary_expand_batch(
            &root, 1u, d_tree, steps_zw, pow3,
            cur_buf, nxt_buf, tdx, tinv, tpref,
            bsgs_tree_parity_cb, &pctx, &emitted
        );
        if (pctx.failed || pctx.checked != 243u || emitted != 243ULL) {
            fprintf(stderr, "[FAIL] Test 14: Ternary Twin-Leaf tree parity failed (checked=%zu emitted=%" PRIu64 ")\n",
                    pctx.checked, emitted);
            return 1;
        }
    }

    /* 3. Compact Segmented Fingerprint Filter lossless recall across 16/24/32-bit modes */
    {
        const uint32_t hints[3] = { 24u, 32u, 40u };
        for (size_t m = 0u; m < 3u; ++m) {
            bsgs_seg_filter_t flt;
            if (!bsgs_seg_filter_init(&flt, 512u, hints[m], 32u)) {
                fprintf(stderr, "[FAIL] Test 14: filter init failed for hint=%u\n", hints[m]);
                return 1;
            }
            for (uint32_t i = 0u; i < 512u; ++i) {
                kng_fe256_t z;
                kng_fe_zero(&z);
                z.d[0] = i * 2654435761u + 17u;
                z.d[1] = i ^ 0xA5A55A5Au;
                z.d[2] = i * 1140071481u;
                bsgs_seg_filter_insert(&flt, &z, i & 31u);
            }
            for (uint32_t i = 0u; i < 512u; ++i) {
                kng_fe256_t z;
                kng_fe_zero(&z);
                z.d[0] = i * 2654435761u + 17u;
                z.d[1] = i ^ 0xA5A55A5Au;
                z.d[2] = i * 1140071481u;
                uint32_t segs[32];
                size_t nh = bsgs_seg_filter_query(&flt, &z, segs, 32u);
                bool found_seg = false;
                for (size_t j = 0u; j < nh; ++j) {
                    if (segs[j] == (i & 31u)) found_seg = true;
                }
                if (!found_seg) {
                    fprintf(stderr, "[FAIL] Test 14: filter false negative hint=%u idx=%u\n", hints[m], i);
                    bsgs_seg_filter_free(&flt);
                    return 1;
                }
            }
            bsgs_seg_filter_free(&flt);
        }
    }

    /* 4. End-to-end BSGS solve on Bitcoin Puzzle #28 & #32 + boundary + b>BSGS_MAX_BITS rejection */
    {
        bsgs_config_t cfg;
        bsgs_result_t res;

        /* Reject b = BSGS_MAX_BITS + 1 & b = 140 */
        memset(&cfg, 0, sizeof(cfg));
        snprintf(cfg.pubkey_hex, sizeof(cfg.pubkey_hex), "%s", KNG_PUBKEY_COMPRESSED_HEX);
        cfg.bits = BSGS_MAX_BITS + 1u;
        if (bsgs_solve(&cfg, &res) || strstr(res.error_msg, "Design XIII") == NULL) {
            fprintf(stderr, "[FAIL] Test 14: b=%u was not rejected cleanly\n", BSGS_MAX_BITS + 1u);
            return 1;
        }

        /* Real Bitcoin Puzzle #28 (k = 0xd916ce8) */
        memset(&cfg, 0, sizeof(cfg));
        snprintf(cfg.pubkey_hex, sizeof(cfg.pubkey_hex),
                 "03e9e661838a96a65331637e2a3e948dc0756e5009e7cb5c36664d9b72dd18c0a7");
        cfg.bits = 28u;
        cfg.threads = 2u;
        if (!bsgs_solve(&cfg, &res) || strcmp(res.privkey_hex, "d916ce8") != 0) {
            fprintf(stderr, "[FAIL] Test 14: Puzzle #28 solve failed (%s)\n", res.error_msg);
            return 1;
        }

        /* Real Bitcoin Puzzle #32 (k = 0xb862a62e) */
        memset(&cfg, 0, sizeof(cfg));
        snprintf(cfg.pubkey_hex, sizeof(cfg.pubkey_hex),
                 "0209c58240e50e3ba3f833c82655e8725c037a2294e14cf5d73a5df8d56159de69");
        cfg.bits = 32u;
        cfg.threads = 2u;
        if (!bsgs_solve(&cfg, &res) || strcmp(res.privkey_hex, "b862a62e") != 0) {
            fprintf(stderr, "[FAIL] Test 14: Puzzle #32 solve failed (%s)\n", res.error_msg);
            return 1;
        }

        printf("[PASS] Test 14: Sub-70-Bit BSGS Engine (2048/2048 3M+1S cubic x-only exact, 243/243 E' twin-leaf exact, 16/24/32b filter lossless, Puzzle #28 & #32 solved in %.1f ms @ %.2f B/baby)\n",
               res.total_ms, res.bytes_per_baby);
    }
    return 0;
}

/* ==================== Test 15: Generalized K13B Modulus Factoring (L = 2^e2 * 3^e3 * 5^e5) ==================== */

static void k13_put_le_u32(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)((v >> 24) & 0xFFu);
}

static void k13_put_le_f32(uint8_t *p, float f) {
    uint32_t u = 0u;
    memcpy(&u, &f, sizeof(u));
    k13_put_le_u32(p, u);
}

static void k13_put_le_u16(uint8_t *p, uint16_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
}

static uint8_t *build_synth_k13b(
    uint32_t L, uint32_t R, uint32_t NbT, uint32_t NbW, uint32_t S, size_t *out_len
) {
    uint32_t K = 4u;
    uint32_t NV = NbT * R + (K - 1u) * NbW * R;
    size_t n_edges = (size_t)S + 1u;
    size_t body_off = 64u + n_edges * 4u;
    size_t stage_bytes = (size_t)K * 4u + (size_t)NV * 2u;
    size_t total = body_off + (size_t)S * stage_bytes;
    uint8_t *buf = (uint8_t *)calloc(total, 1u);
    if (!buf) return NULL;

    k13_put_le_u32(buf + 0u,  KNG_K13B_MAGIC);
    k13_put_le_u32(buf + 4u,  1u);
    k13_put_le_u32(buf + 8u,  L);
    k13_put_le_u32(buf + 12u, R);
    k13_put_le_u32(buf + 16u, K);
    k13_put_le_u32(buf + 20u, NbT);
    k13_put_le_u32(buf + 24u, NbW);
    k13_put_le_u32(buf + 28u, S);
    k13_put_le_u32(buf + 32u, NV);
    k13_put_le_u32(buf + 36u, 0u);
    k13_put_le_f32(buf + 40u, 1.0f);
    k13_put_le_f32(buf + 44u, 0.5f);
    k13_put_le_u32(buf + 48u, 0u);
    k13_put_le_u32(buf + 52u, 1u);
    k13_put_le_u32(buf + 56u, 3u);
    k13_put_le_u32(buf + 60u, 9u);

    for (size_t i = 0u; i < n_edges; ++i) {
        k13_put_le_f32(buf + 64u + i * 4u, (float)i * 2.5f);
    }
    for (uint32_t s = 0u; s < S; ++s) {
        size_t off = body_off + (size_t)s * stage_bytes;
        for (uint32_t ia = 0u; ia < K; ++ia) {
            k13_put_le_f32(buf + off + (size_t)ia * 4u, 0.25f);
        }
        size_t q_off = off + (size_t)K * 4u;
        for (uint32_t i = 0u; i < NV; ++i) {
            k13_put_le_u16(buf + q_off + (size_t)i * 2u, 32768u);
        }
    }
    *out_len = total;
    return buf;
}

static int k13_test_vp(uint32_t x, uint32_t p, int max_e) {
    if (x == 0u) return max_e;
    int v = 0;
    while (v < max_e && (x % p) == 0u) { x /= p; v++; }
    return v;
}

static int test_generalized_k13b_modulus_parser(void) {
    typedef struct {
        uint32_t L;
        uint32_t R;
        int      e2;
        int      e3;
        int      e5;
        bool     full_3prime;
        uint32_t expected_rflat;
    } k13_case_t;

    static const k13_case_t CASES[5] = {
        /* L = 7200 = 2^5*3^2*5^2: Mode 1 (R=18) & Mode 2 (R=54) */
        {  7200u, 18u, 5, 2, 2, false, 7200u / 9u + 7200u + 7200u / 3u + 7200u / 9u },
        {  7200u, 54u, 5, 2, 2, true,  4u * 7200u },
        /* L = 14400 = 2^6*3^2*5^2: Mode 1 (R=21) */
        { 14400u, 21u, 6, 2, 2, false, 14400u / 9u + 14400u + 14400u / 3u + 14400u / 9u },
        /* L = 4320 = 2^5*3^3*5^1: Mode 1 (R=12, L3=27) & Mode 2 (R=48) */
        {  4320u, 12u, 5, 3, 1, false, 4320u / 27u + 4320u + 4320u / 3u + 4320u / 9u },
        {  4320u, 48u, 5, 3, 1, true,  4u * 4320u }
    };

    for (size_t ci = 0u; ci < 5u; ++ci) {
        const k13_case_t *c = &CASES[ci];
        size_t k13_len = 0u;
        uint8_t *k13 = build_synth_k13b(c->L, c->R, 1u, 4u, 2u, &k13_len);
        if (!k13) return 1;

        kng_puzzle_config_t puz;
        kng_puzzle_default_140(&puz);
        puz.modulus_L = c->L;
        puz.has_universal_jump = false;

        kng_tables_t tbl;
        if (!kng_build_tables(&tbl, &puz, k13, k13_len)) {
            fprintf(stderr, "[FAIL] Test 15: kng_build_tables failed for L=%u R=%u\n", c->L, c->R);
            free(k13);
            return 1;
        }
        free(k13);

        size_t snv = (size_t)tbl.meta.S * (size_t)tbl.meta.NV;
        size_t rflat_off = (size_t)KNG_SCHED_HEADER_WORDS + 2u * snv;
        uint32_t tot_rflat = tbl.sched_words[124u + 4u * c->R];
        if (tbl.meta.L != c->L || tbl.meta.R != c->R || tot_rflat != c->expected_rflat ||
            rflat_off + (size_t)tot_rflat != tbl.sched_word_count) {
            fprintf(stderr, "[FAIL] Test 15: L=%u R=%u metadata/rflat mismatch (got %u expected %u)\n",
                    c->L, c->R, tot_rflat, c->expected_rflat);
            kng_free_tables(&tbl);
            return 1;
        }

        /* Verify every residue in rflat maps back to its exact (v2, v5) or (v2, v3, v5) shell */
        int R2 = c->e2 + 1;
        int R3 = c->e3 + 1;
        for (uint32_t ia = 0u; ia < 4u; ++ia) {
            for (uint32_t d = 0u; d < c->R; ++d) {
                uint32_t slot = ia * c->R + d;
                uint32_t lo = tbl.sched_words[124u + slot];
                uint32_t hi = tbl.sched_words[124u + slot + 1u];
                for (uint32_t idx = lo; idx < hi; ++idx) {
                    uint32_t r = tbl.sched_words[rflat_off + idx];
                    int v2 = k13_test_vp(r, 2u, c->e2);
                    int v5 = k13_test_vp(r, 5u, c->e5);
                    uint32_t got_d;
                    if (c->full_3prime) {
                        int v3 = k13_test_vp(r, 3u, c->e3);
                        got_d = (uint32_t)(v2 + R2 * (v3 + R3 * v5));
                    } else {
                        got_d = (uint32_t)(v2 + R2 * v5);
                    }
                    if (r >= c->L || got_d != d) {
                        fprintf(stderr, "[FAIL] Test 15: L=%u R=%u ia=%u d=%u bad r=%u (got_d=%u)\n",
                                c->L, c->R, ia, d, r, got_d);
                        kng_free_tables(&tbl);
                        return 1;
                    }
                }
            }
        }
        kng_free_tables(&tbl);

        /* Also verify fallback schedule builds cleanly for generalized Mode 1 L=14400 & L=4320 */
        if (!c->full_3prime && c->L != 7200u) {
            kng_tables_t fb;
            if (!kng_build_tables(&fb, &puz, NULL, 0u) || fb.meta.R != c->R) {
                fprintf(stderr, "[FAIL] Test 15: fallback build failed for L=%u\n", c->L);
                kng_free_tables(&fb);
                return 1;
            }
            kng_free_tables(&fb);
        }
    }

    /* Negative tests: reject non-5-smooth L=10080 (7|L) and invalid R=19 for L=7200 */
    {
        size_t len = 0u;
        uint8_t *bad_L = build_synth_k13b(10080u, 18u, 1u, 4u, 1u, &len);
        kng_puzzle_config_t puz;
        kng_puzzle_default_140(&puz);
        puz.modulus_L = 10080u;
        puz.has_universal_jump = false;
        kng_tables_t tbl;
        bool ok_bad_L = kng_build_tables(&tbl, &puz, bad_L, len);
        free(bad_L);
        if (ok_bad_L) {
            kng_free_tables(&tbl);
            fprintf(stderr, "[FAIL] Test 15: expected rejection of non-5-smooth L=10080\n");
            return 1;
        }

        uint8_t *bad_R = build_synth_k13b(7200u, 19u, 1u, 4u, 1u, &len);
        puz.modulus_L = 7200u;
        bool ok_bad_R = kng_build_tables(&tbl, &puz, bad_R, len);
        free(bad_R);
        if (ok_bad_R) {
            kng_free_tables(&tbl);
            fprintf(stderr, "[FAIL] Test 15: expected rejection of invalid R=19 for L=7200\n");
            return 1;
        }
    }

    printf("[PASS] Test 15: Generalized K13B Modulus Factoring (L=7200/14400/4320 Mode 1 g3-fixed & Mode 2 full-3prime exact, non-5-smooth & invalid R rejected)\n");
    return 0;
}

static int test_glv6_engine_and_twist_rejection(void) {
    kng_affine_t G, pt;
    kng_secp_gen_g(&G);

    /* 1. Verify GLV endomorphism (beta*Gx, Gy) == [lambda]G and strict twist rejection */
    kng_fe256_t b1, b2, l1, l2;
    glv6_get_beta(&b1, &b2);
    glv6_get_lambda(&l1, &l2);

    kng_affine_t phiG, lamG;
    kng_fe_mul(&phiG.x, &b1, &G.x);
    phiG.y = G.y;
    phiG.inf = 0u;
    kng_scalar_mul_u256(&lamG, &l1, &G);
    if (lamG.inf || !kng_fe_eq(&phiG.x, &lamG.x) || !kng_fe_eq(&phiG.y, &lamG.y)) {
        fprintf(stderr, "[FAIL] Test 16: GLV endomorphism (beta*Gx, Gy) != [lambda]G\n");
        return 1;
    }

    /* Valid compressed Puzzle #140 pubkey must parse; off-curve uncompressed twist point (04 + x=1, y=2 -> 4 != 8) must reject */
    if (!glv6_parse_pubkey_strict(&pt, KNG_PUBKEY_COMPRESSED_HEX)) {
        fprintf(stderr, "[FAIL] Test 16: glv6_parse_pubkey_strict rejected valid compressed pubkey\n");
        return 1;
    }
    /* Sextic twist y^2 = x^3 + 21 has explicit rational point (x = -2 mod p, y = 0? No: x = 2 -> 2^3 + 21 = 29; x = -5 -> -125 + 21 = -104; x = 4 -> 64 + 21 = 85; x = -2 -> 13; x = -3 -> -6; x = 3 -> 48; wait: (-1)^3 + 21 = 20; (-4)^3 + 21 = -43; (0)^3 + 1 on isomorphic curve, or x = -2, y^2 != x^3 + 7): test exact point (x=2, y=5 -> 5^2=25 = 2^3 + 17) and sextic twist point (x=1, y=sqrt(22) or any off-curve y) */
    const char *bad_uncomp =
        "04"
        "0000000000000000000000000000000000000000000000000000000000000002"
        "0000000000000000000000000000000000000000000000000000000000000005";
    if (glv6_parse_pubkey_strict(&pt, bad_uncomp)) {
        fprintf(stderr, "[FAIL] Test 16: glv6_parse_pubkey_strict accepted off-curve twist point!\n");
        return 1;
    }

    /* 2. Verify 256-bit 8-u64mul Solinas GLV-3 argmin oracle across 2,000 vectors x 3 rotations */
    uint64_t rng = 0x617636B17C0DEULL;
    for (uint32_t t = 0u; t < 2000u; ++t) {
        kng_fe256_t x0, x1, x2;
        for (int i = 0; i < 8; ++i) {
            rng = (rng ^ (rng >> 30)) * 0xbf58476d1ce4e5b9ULL + 0x9e3779b97f4a7c15ULL;
            x0.d[i] = (uint32_t)rng;
        }
        x0.d[7] &= 0x7FFFFFFFu;
        if (kng_fe_is_zero(&x0)) x0.d[0] = 1u;
        kng_fe_mul(&x1, &x0, &b1);
        kng_fe_mul(&x2, &x0, &b2);

        const kng_fe256_t *xs[3] = { &x0, &x1, &x2 };
        uint32_t best = 0u;
        if (kng_fe_cmp(&x1, xs[best]) < 0) best = 1u;
        if (kng_fe_cmp(&x2, xs[best]) < 0) best = 2u;
        uint64_t exp_top16 = (((uint64_t)xs[best]->d[7] << 32) | (uint64_t)xs[best]->d[6]) >> 48;

        for (uint32_t r = 0u; r < 3u; ++r) {
            uint64_t got_top16 = 0ULL;
            uint32_t got_a = glv6_fe_solinas_glv3_argmin(xs[r], &got_top16);
            uint32_t exp_a = (best + 3u - r) % 3u;
            if (got_a != exp_a || got_top16 != exp_top16) {
                fprintf(stderr, "[FAIL] Test 16: glv6_fe_solinas_glv3_argmin mismatch at t=%u r=%u\n", t, r);
                return 1;
            }
        }
    }

    /* 3. Blind full-256-bit mu_6-coset ECDLP recovery via glv6_solve_cpu (k = -lambda * (193 + 87*lambda) mod SECP_N) */
    kng_fe256_t c0, c1, k_sec;
    kng_fe_zero(&c0); c0.d[0] = 193u;
    kng_fe_zero(&c1); c1.d[0] = 87u;
    glv6_sc256_mul(&k_sec, &c1, &l1);
    glv6_sc256_add(&k_sec, &k_sec, &c0);
    glv6_sc256_mul(&k_sec, &k_sec, &l1);
    glv6_sc256_neg(&k_sec, &k_sec);

    kng_affine_t Q;
    kng_scalar_mul_u256(&Q, &k_sec, &G);

    glv6_config_t cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.target_pubkey   = Q;
    cfg.eisenstein_bits = 20u;
    cfg.threads         = 2u;
    cfg.seed            = 0x424242ULL;
    cfg.quiet           = true;

    glv6_result_t res;
    if (!glv6_solve_cpu(&cfg, &res) || !res.found || !kng_fe_eq(&res.privkey, &k_sec)) {
        fprintf(stderr, "[FAIL] Test 16: glv6_solve_cpu failed blind full-256-bit mu_6 ECDLP recovery\n");
        return 1;
    }

    printf("[PASS] Test 16: Full-Curve 256-Bit Covariant GLV-6 Engine, 6000-vec Solinas GLV-3 Oracle & Twist Rejection\n");
    return 0;
}

typedef struct {
    kng_bridge_config_t cfg;
    int                 rc;
} wb_test_srv_arg_t;

#if defined(_WIN32)
typedef SOCKET wb_sock_t;
#  define WB_INVALID_SOCK INVALID_SOCKET
static inline void wb_sock_close(wb_sock_t s) { if (s != INVALID_SOCKET) closesocket(s); }
static unsigned __stdcall wb_test_srv_thread(void *arg) {
    wb_test_srv_arg_t *a = (wb_test_srv_arg_t *)arg;
    a->rc = kng_bridge_run(&a->cfg);
    return 0u;
}
#else
typedef int wb_sock_t;
#  define WB_INVALID_SOCK (-1)
static inline void wb_sock_close(wb_sock_t s) { if (s >= 0) close(s); }
static void *wb_test_srv_thread(void *arg) {
    wb_test_srv_arg_t *a = (wb_test_srv_arg_t *)arg;
    a->rc = kng_bridge_run(&a->cfg);
    return NULL;
}
#endif

static wb_sock_t wb_http_connect(uint16_t port) {
    wb_sock_t fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd == WB_INVALID_SOCK) return WB_INVALID_SOCK;
    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = htons(port);
    if (connect(fd, (struct sockaddr *)&addr, (int)sizeof(addr)) != 0) {
        wb_sock_close(fd);
        return WB_INVALID_SOCK;
    }
#if defined(_WIN32)
    DWORD tv_ms = 5000u;
    (void)setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, (const char *)&tv_ms, (int)sizeof(tv_ms));
#else
    struct timeval tv = { .tv_sec = 5, .tv_usec = 0 };
    (void)setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
#endif
    return fd;
}

static int wb_http_send_and_read(uint16_t port, const char *req, char *resp, size_t resp_cap) {
    wb_sock_t fd = wb_http_connect(port);
    if (fd == WB_INVALID_SOCK) return -1;
    size_t rlen = strlen(req);
    size_t sent = 0u;
    while (sent < rlen) {
        int w = (int)send(fd, req + sent, (int)(rlen - sent), 0);
        if (w <= 0) { wb_sock_close(fd); return -1; }
        sent += (size_t)w;
    }
    size_t got = 0u;
    while (got + 1u < resp_cap) {
        int r = (int)recv(fd, resp + got, (int)(resp_cap - 1u - got), 0);
        if (r <= 0) break;
        got += (size_t)r;
    }
    resp[got] = '\0';
    wb_sock_close(fd);
    int code = 0;
    (void)sscanf(resp, "HTTP/1.1 %d", &code);
    return code;
}

static int wb_extract_json_str(const char *src, const char *key, char *out, size_t cap) {
    char pat[64];
    snprintf(pat, sizeof(pat), "\"%s\":\"", key);
    const char *p = strstr(src, pat);
    if (!p) return 0;
    p += strlen(pat);
    size_t i = 0u;
    while (*p && *p != '"' && i + 1u < cap) {
        out[i++] = *p++;
    }
    out[i] = '\0';
    return (*p == '"') ? 1 : 0;
}

static int test_webui_bridge_suite(void) {
    /* 1. Constant-time token validation */
    const char *tok_lo = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
    const char *tok_up = "0123456789ABCDEF0123456789ABCDEF0123456789ABCDEF0123456789ABCDEF";
    const char *tok_bad = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdee";
    if (!kng_bridge_ct_token_eq(tok_lo, tok_lo) ||
        !kng_bridge_ct_token_eq(tok_lo, tok_up) ||
        kng_bridge_ct_token_eq(tok_lo, tok_bad) ||
        kng_bridge_ct_token_eq(tok_lo, "") ||
        kng_bridge_ct_token_eq(tok_lo, "012345") ||
        kng_bridge_ct_token_eq(tok_lo, "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef0")) {
        fprintf(stderr, "[FAIL] Test 18: kng_bridge_ct_token_eq failed\n");
        return 1;
    }

    /* 2. Host & Origin DNS-rebinding & PNA guards */
    if (!kng_bridge_validate_host("127.0.0.1:44240", 44240u) ||
        kng_bridge_validate_host("evil.com:44240", 44240u) ||
        kng_bridge_validate_host("localhost:44240", 44240u) ||
        kng_bridge_validate_host("127.0.0.1:44241", 44240u)) {
        fprintf(stderr, "[FAIL] Test 18: kng_bridge_validate_host failed\n");
        return 1;
    }
    if (!kng_bridge_validate_origin("https://btcroo.io", false, true) ||
        !kng_bridge_validate_origin("https://www.btcroo.io", false, true) ||
        kng_bridge_validate_origin("https://evil.example", true, true) ||
        kng_bridge_validate_origin("http://127.0.0.1:5173", false, true) ||
        !kng_bridge_validate_origin("http://127.0.0.1:5173", true, true) ||
        !kng_bridge_validate_origin("http://localhost:8787", true, true) ||
        kng_bridge_validate_origin("", true, true) ||
        !kng_bridge_validate_origin("", false, false)) {
        fprintf(stderr, "[FAIL] Test 18: kng_bridge_validate_origin failed\n");
        return 1;
    }

    /* 3. Trail seed -> walk -> export round-trip (signed species {-9,-3,-1,0,1,3,9}) */
    kng_puzzle_config_t puz;
    kng_puzzle_default_140(&puz);
    kng_tables_t tbl;
    if (!kng_build_tables_from_file_with_blinded(&tbl, &puz, NULL, "balanced", NULL)) {
        fprintf(stderr, "[FAIL] Test 18: kng_build_tables failed\n");
        return 1;
    }
    static const int32_t k_species[16] = {
        -9, -3, -1, 0, 1, 3, 9, -9, -3, -1, 0, 1, 3, 9, 1, -1
    };
    kng_bridge_trail_t in_trails[16];
    memset(in_trails, 0, sizeof(in_trails));
    for (size_t i = 0u; i < 16u; ++i) {
        in_trails[i].species = k_species[i];
        int64_t val = (i & 1u) ? -((int64_t)(i + 1u) * 72000LL) : ((int64_t)(i + 1u) * 72000LL);
        snprintf(in_trails[i].s_hex, sizeof(in_trails[i].s_hex),
                 "%s%llx", (val < 0) ? "-" : "",
                 (unsigned long long)((val < 0) ? -val : val));
        in_trails[i].steps = 1024ULL + (uint64_t)i * 16ULL;
    }

    uint32_t *s_pts = (uint32_t *)calloc(16u * KNG_WALKER_PTS_WORDS_PER_WALKER, sizeof(uint32_t));
    uint32_t *s_meta = (uint32_t *)calloc(16u * KNG_WALKER_META_WORDS, sizeof(uint32_t));
    if (!s_pts || !s_meta) {
        free(s_pts); free(s_meta); kng_free_tables(&tbl);
        return 1;
    }
    size_t seeded = kng_bridge_seed_trails(&tbl, &puz, in_trails, 16u, 0x12345678ULL, s_pts, s_meta);
    if (seeded != 16u) {
        fprintf(stderr, "[FAIL] Test 18: expected 16 seeded trails, got %zu\n", seeded);
        free(s_pts); free(s_meta); kng_free_tables(&tbl);
        return 1;
    }
    for (size_t i = 0u; i < seeded; ++i) {
        kng_fe256_t wx, wlam;
        kng_s192_t s0;
        kng_u128_t dl;
        memcpy(&wx.d[0], s_pts + (0u * seeded + i) * 4u, 16u);
        memcpy(&wx.d[4], s_pts + (1u * seeded + i) * 4u, 16u);
        memcpy(&wlam.d[0], s_pts + (2u * seeded + i) * 4u, 16u);
        memcpy(&wlam.d[4], s_pts + (3u * seeded + i) * 4u, 16u);
        for (uint32_t w = 0u; w < 6u; ++w) s0.w[w] = s_meta[(KNG_META_S0_0 + w) * seeded + i];
        for (uint32_t w = 0u; w < 4u; ++w) dl.w[w] = s_meta[(KNG_META_DL0 + w) * seeded + i];
        uint32_t flags = s_meta[KNG_META_FLAGS * seeded + i];
        if (!kng_verify_wh_state_invariant(tbl.lut_words, tbl.species_pts, &wx, &wlam, &s0, &dl, flags, tbl.meta.L)) {
            fprintf(stderr, "[FAIL] Test 18: seeded trail %zu failed kng_verify_wh_state_invariant\n", i);
            free(s_pts); free(s_meta); kng_free_tables(&tbl);
            return 1;
        }
    }

    const kng_gpu_vtable_t *cpu_vt = kng_cpu_backend_vtable();
    kng_gpu_init_opts_t gopts;
    memset(&gopts, 0, sizeof(gopts));
    gopts.device_index = 0;
    gopts.num_walkers = 640u;
    gopts.rng_seed = 0xabcdefULL;
    gopts.enable_micro_dp = true;
    kng_gpu_device_info_t dinfo;
    memset(&dinfo, 0, sizeof(dinfo));
    void *ctx = cpu_vt->create(&gopts, &puz, &tbl, &dinfo);
    if (!ctx) {
        fprintf(stderr, "[FAIL] Test 18: cpu backend create failed\n");
        free(s_pts); free(s_meta); kng_free_tables(&tbl);
        return 1;
    }
    uint32_t nw = 0u;
    size_t pw = 0u, mw = 0u;
    cpu_vt->get_layout(ctx, &nw, &pw, &mw);
    double spawn_ms = 0.0;
    kng_dp_record_t dps[KNG_FULL_DP_RING_CAP], mdps[KNG_MICRO_DP_RING_CAP];
    kng_dispatch_stats_t dstats;
    memset(&dstats, 0, sizeof(dstats));
    bool step_ok = cpu_vt->mark_range_dead(ctx, 0u, nw)
                && cpu_vt->upload_state_range(ctx, 0u, 16u, s_pts, s_meta, 0ULL)
                && cpu_vt->spawn_step(ctx, 0u, &spawn_ms)
                && cpu_vt->walk_slice(ctx, 8u, 0u, dps, KNG_FULL_DP_RING_CAP, mdps, KNG_MICRO_DP_RING_CAP, &dstats);
    uint32_t *exp_meta = (uint32_t *)calloc(16u * KNG_WALKER_META_WORDS, sizeof(uint32_t));
    kng_bridge_trail_t exp_trails[16];
    uint64_t bb = 0ULL;
    if (!step_ok || !exp_meta || !cpu_vt->download_state_range(ctx, 0u, 16u, NULL, exp_meta, &bb)) {
        fprintf(stderr, "[FAIL] Test 18: cpu seed/walk/download failed\n");
        free(exp_meta); cpu_vt->destroy(ctx); free(s_pts); free(s_meta); kng_free_tables(&tbl);
        return 1;
    }
    size_t exported = kng_bridge_export_trails(&tbl, &puz, exp_meta, 16u, exp_trails, 16u);
    free(exp_meta);
    cpu_vt->destroy(ctx);
    if (exported == 0u) {
        fprintf(stderr, "[FAIL] Test 18: kng_bridge_export_trails returned 0\n");
        free(s_pts); free(s_meta); kng_free_tables(&tbl);
        return 1;
    }
    size_t reseeded = kng_bridge_seed_trails(&tbl, &puz, exp_trails, exported, 0x9999ULL, s_pts, s_meta);
    if (reseeded != exported) {
        fprintf(stderr, "[FAIL] Test 18: reseed mismatch (%zu != %zu)\n", reseeded, exported);
        free(s_pts); free(s_meta); kng_free_tables(&tbl);
        return 1;
    }
    free(s_pts);
    free(s_meta);
    kng_free_tables(&tbl);

    /* 4. Live ephemeral-port loopback HTTP + SSE + Dead-Man auto-stop */
#if defined(_WIN32)
    WSADATA wb_wsa;
    if (WSAStartup(MAKEWORD(2, 2), &wb_wsa) != 0) {
        fprintf(stderr, "[FAIL] Test 18: WSAStartup failed\n");
        return 1;
    }
    char temp_base[MAX_PATH];
    DWORD tlen = GetTempPathA((DWORD)sizeof(temp_base), temp_base);
    if (tlen == 0u || tlen >= sizeof(temp_base) - 32u) {
        fprintf(stderr, "[FAIL] Test 18: GetTempPathA failed\n");
        WSACleanup();
        return 1;
    }
    char dir_tmpl[MAX_PATH + 48];
    snprintf(dir_tmpl, sizeof(dir_tmpl), "%skng_wb_%lu_%llu",
             temp_base, (unsigned long)GetCurrentProcessId(),
             (unsigned long long)GetTickCount64());
    if (_mkdir(dir_tmpl) != 0) {
        fprintf(stderr, "[FAIL] Test 18: _mkdir failed\n");
        WSACleanup();
        return 1;
    }
#  define WB_CLEANUP_SRV() do { \
        stop_flag = 1; \
        if (srv_th != NULL) { (void)WaitForSingleObject(srv_th, INFINITE); CloseHandle(srv_th); srv_th = NULL; } \
        (void)_rmdir(dir_tmpl); \
        WSACleanup(); \
    } while (0)
#else
    char dir_tmpl[] = "/tmp/kng_wb_XXXXXX";
    if (!mkdtemp(dir_tmpl)) {
        fprintf(stderr, "[FAIL] Test 18: mkdtemp failed\n");
        return 1;
    }
#  define WB_CLEANUP_SRV() do { \
        stop_flag = 1; \
        pthread_join(srv_th, NULL); \
        (void)rmdir(dir_tmpl); \
    } while (0)
#endif
    volatile int stop_flag = 0;
    uint16_t bound_port = 0u;
    wb_test_srv_arg_t sarg;
    memset(&sarg, 0, sizeof(sarg));
    sarg.cfg.port = 0u;
    sarg.cfg.allow_dev_origin = false;
    sarg.cfg.vt = cpu_vt;
    sarg.cfg.req_walkers = 640u;
    sarg.cfg.deadman_timeout_ms = 350u;
    sarg.cfg.token_override_hex = tok_lo;
    sarg.cfg.state_dir_override = dir_tmpl;
    sarg.cfg.out_bound_port = &bound_port;
    sarg.cfg.stop_flag = &stop_flag;

#if defined(_WIN32)
    HANDLE srv_th = (HANDLE)_beginthreadex(NULL, 0u, wb_test_srv_thread, &sarg, 0u, NULL);
    if (srv_th == NULL) {
        fprintf(stderr, "[FAIL] Test 18: _beginthreadex failed\n");
        (void)_rmdir(dir_tmpl);
        WSACleanup();
        return 1;
    }
#else
    pthread_t srv_th;
    if (pthread_create(&srv_th, NULL, wb_test_srv_thread, &sarg) != 0) {
        fprintf(stderr, "[FAIL] Test 18: pthread_create failed\n");
        rmdir(dir_tmpl);
        return 1;
    }
#endif
    for (int i = 0; i < 100 && bound_port == 0u; ++i) {
        kng_sleep_ms(10u);
    }
    if (bound_port == 0u) {
        fprintf(stderr, "[FAIL] Test 18: bridge failed to bind ephemeral port\n");
        WB_CLEANUP_SRV();
        return 1;
    }

    char req[1024], resp[4096];
    /* 401 unauthenticated */
    snprintf(req, sizeof(req),
             "GET /v1/status HTTP/1.1\r\nHost: 127.0.0.1:%u\r\nConnection: close\r\n\r\n",
             (unsigned)bound_port);
    if (wb_http_send_and_read(bound_port, req, resp, sizeof(resp)) != 401) {
        fprintf(stderr, "[FAIL] Test 18: expected 401 on unauthenticated GET /v1/status\n");
        WB_CLEANUP_SRV();
        return 1;
    }
    /* 403 spoofed Host */
    snprintf(req, sizeof(req),
             "GET /v1/status HTTP/1.1\r\nHost: evil.com:%u\r\nX-BtcRoo-Bridge-Token: %s\r\nConnection: close\r\n\r\n",
             (unsigned)bound_port, tok_lo);
    if (wb_http_send_and_read(bound_port, req, resp, sizeof(resp)) != 403) {
        fprintf(stderr, "[FAIL] Test 18: expected 403 on spoofed Host\n");
        WB_CLEANUP_SRV();
        return 1;
    }
    /* 204 OPTIONS with PNA header */
    snprintf(req, sizeof(req),
             "OPTIONS /v1/session/start HTTP/1.1\r\nHost: 127.0.0.1:%u\r\nOrigin: https://btcroo.io\r\nConnection: close\r\n\r\n",
             (unsigned)bound_port);
    if (wb_http_send_and_read(bound_port, req, resp, sizeof(resp)) != 204 ||
        !strstr(resp, "Access-Control-Allow-Private-Network: true")) {
        fprintf(stderr, "[FAIL] Test 18: expected 204 + PNA header on OPTIONS\n");
        WB_CLEANUP_SRV();
        return 1;
    }
    /* 200 authenticated status */
    snprintf(req, sizeof(req),
             "GET /v1/status HTTP/1.1\r\nHost: 127.0.0.1:%u\r\nX-BtcRoo-Bridge-Token: %s\r\nConnection: close\r\n\r\n",
             (unsigned)bound_port, tok_lo);
    if (wb_http_send_and_read(bound_port, req, resp, sizeof(resp)) != 200 ||
        !strstr(resp, "\"version\":\"" KNG_NATIVE_CLIENT_VERSION "\"")) {
        fprintf(stderr, "[FAIL] Test 18: expected 200 + version %s on GET /v1/status\n", KNG_NATIVE_CLIENT_VERSION);
        WB_CLEANUP_SRV();
        return 1;
    }
    /* POST /v1/session/start */
    const char *start_body = "{\"owner\":\"" KNG_DEMO_BTC_ADDRESS "\",\"powerProfile\":\"high\",\"speciesPolicy\":\"balanced\"}";
    snprintf(req, sizeof(req),
             "POST /v1/session/start HTTP/1.1\r\nHost: 127.0.0.1:%u\r\nOrigin: https://btcroo.io\r\n"
             "X-BtcRoo-Bridge-Token: %s\r\nContent-Type: application/json\r\nContent-Length: %zu\r\n"
             "Connection: close\r\n\r\n%s",
             (unsigned)bound_port, tok_lo, strlen(start_body), start_body);
    if (wb_http_send_and_read(bound_port, req, resp, sizeof(resp)) != 200) {
        fprintf(stderr, "[FAIL] Test 18: POST /v1/session/start failed\n");
        WB_CLEANUP_SRV();
        return 1;
    }
    char sid[64] = "";
    if (!wb_extract_json_str(resp, "sessionId", sid, sizeof(sid))) {
        fprintf(stderr, "[FAIL] Test 18: missing sessionId in start response\n");
        WB_CLEANUP_SRV();
        return 1;
    }
    /* Open SSE, read event: progress, close without /stop */
    wb_sock_t sse_fd = wb_http_connect(bound_port);
    if (sse_fd == WB_INVALID_SOCK) {
        fprintf(stderr, "[FAIL] Test 18: SSE connect failed\n");
        WB_CLEANUP_SRV();
        return 1;
    }
    snprintf(req, sizeof(req),
             "GET /v1/events?sessionId=%s HTTP/1.1\r\nHost: 127.0.0.1:%u\r\nOrigin: https://btcroo.io\r\n"
             "X-BtcRoo-Bridge-Token: %s\r\n\r\n",
             sid, (unsigned)bound_port, tok_lo);
    (void)send(sse_fd, req, (int)strlen(req), 0);
    size_t sgot = 0u;
    bool got_progress = false;
    double deadline = bench_monotonic_ms() + 3000.0;
    while (sgot + 1u < sizeof(resp) && bench_monotonic_ms() < deadline) {
        int r = (int)recv(sse_fd, resp + sgot, (int)(sizeof(resp) - 1u - sgot), 0);
        if (r <= 0) break;
        sgot += (size_t)r;
        resp[sgot] = '\0';
        if (strstr(resp, "event: progress")) {
            got_progress = true;
            break;
        }
    }
    wb_sock_close(sse_fd);
    if (!got_progress) {
        fprintf(stderr, "[FAIL] Test 18: did not receive SSE event: progress (got %zu bytes: %.240s)\n",
                sgot, sgot > 0u ? resp : "<empty>");
        WB_CLEANUP_SRV();
        return 1;
    }
    /* Wait past deadman_timeout_ms (350ms) and confirm auto-stop + checkpoint file */
    kng_sleep_ms(750u);
    snprintf(req, sizeof(req),
             "GET /v1/status HTTP/1.1\r\nHost: 127.0.0.1:%u\r\nX-BtcRoo-Bridge-Token: %s\r\nConnection: close\r\n\r\n",
             (unsigned)bound_port, tok_lo);
    if (wb_http_send_and_read(bound_port, req, resp, sizeof(resp)) != 200 ||
        !strstr(resp, "\"running\":false")) {
        fprintf(stderr, "[FAIL] Test 18: dead-man auto-stop did not stop session\n");
        WB_CLEANUP_SRV();
        return 1;
    }
    char ckpt_check[512];
#if defined(_WIN32)
    snprintf(ckpt_check, sizeof(ckpt_check), "%s\\bridge_ckpt_%s.bin", dir_tmpl, KNG_EPOCH);
    struct _stat st;
    if (_stat(ckpt_check, &st) != 0) {
        fprintf(stderr, "[FAIL] Test 18: expected checkpoint file %s after dead-man stop\n", ckpt_check);
        WB_CLEANUP_SRV();
        return 1;
    }
    (void)_unlink(ckpt_check);
#else
    snprintf(ckpt_check, sizeof(ckpt_check), "%s/bridge_ckpt_%s.bin", dir_tmpl, KNG_EPOCH);
    struct stat st;
    if (stat(ckpt_check, &st) != 0) {
        fprintf(stderr, "[FAIL] Test 18: expected checkpoint file %s after dead-man stop\n", ckpt_check);
        WB_CLEANUP_SRV();
        return 1;
    }
    (void)unlink(ckpt_check);
#endif
    WB_CLEANUP_SRV();
#undef WB_CLEANUP_SRV

    printf("[PASS] Test 18: WebUI Loopback Bridge (CT token + Host/Origin/PNA + Wormhole V2 trail round-trip + HTTP/SSE + dead-man auto-stop)\n");
    return 0;
}

static int test_tui_suite(void) {
    char buf[128];

    kng_tui_shorten_gpu_name("AMD Radeon RX 9070 XT", buf, sizeof(buf));
    if (strcmp(buf, "RX 9070 XT") != 0) {
        fprintf(stderr, "[FAIL] Test 19: shorten_gpu_name AMD got \"%s\"\n", buf);
        return 1;
    }
    kng_tui_shorten_gpu_name("NVIDIA GeForce RTX 5090 Laptop GPU", buf, sizeof(buf));
    if (strcmp(buf, "RTX 5090") != 0) {
        fprintf(stderr, "[FAIL] Test 19: shorten_gpu_name NVIDIA got \"%s\"\n", buf);
        return 1;
    }
    kng_tui_shorten_address("bc1q5l2ur80xdry7774esfmp5vwswx7z2qsaulnhpu", buf, sizeof(buf));
    if (strcmp(buf, "bc1q5l2u...nhpu") != 0) {
        fprintf(stderr, "[FAIL] Test 19: shorten_address got \"%s\"\n", buf);
        return 1;
    }
    kng_tui_format_uptime(3665ULL, buf, sizeof(buf));
    if (strcmp(buf, "1h 01m") != 0) {
        fprintf(stderr, "[FAIL] Test 19: format_uptime got \"%s\"\n", buf);
        return 1;
    }
    kng_tui_format_steps(40177238016ULL, buf, sizeof(buf));
    if (strcmp(buf, "40.2B") != 0) {
        fprintf(stderr, "[FAIL] Test 19: format_steps got \"%s\"\n", buf);
        return 1;
    }
    kng_tui_strip_ansi("\x1b[38;2;245;158;11mhello\x1b[0m", buf, sizeof(buf));
    if (strcmp(buf, "hello") != 0 || kng_tui_utf8_width("\x1b[32m\xe2\x94\x8c\xe2\x94\x80\xe2\x94\x90\x1b[0m") != 3u) {
        fprintf(stderr, "[FAIL] Test 19: strip_ansi/utf8_width failed\n");
        return 1;
    }

    /* Render frame across 80x16, 120x28, and compact 60x12 and verify exact row & column bounds */
    kng_tui_snapshot_t snap;
    memset(&snap, 0, sizeof(snap));
    snprintf(snap.version, sizeof(snap.version), "0.6.2");
    snprintf(snap.puzzle_label, sizeof(snap.puzzle_label), "Puzzle #140 (p140-v4)");
    snprintf(snap.backend, sizeof(snap.backend), "HIP");
    snprintf(snap.pool_endpoint, sizeof(snap.pool_endpoint), "https://api.btcroo.io");
    snprintf(snap.payout_addr, sizeof(snap.payout_addr), "%s", KNG_DEMO_BTC_ADDRESS);
    snap.is_demo_addr = true;
    snprintf(snap.profile_label, sizeof(snap.profile_label), "balanced (65%%)");
    snap.uptime_sec = 185ULL;
    snap.total_steps = 40177238016ULL;
    snap.total_full_dps = 2ULL;
    snap.total_micro_dps = 19ULL;
    snap.total_gops = 4.95;
    snap.total_power_w = 560.0;
    snap.gpu_count = 2u;

    snap.gpus[0].id = 0;
    snprintf(snap.gpus[0].name, sizeof(snap.gpus[0].name), "AMD Radeon RX 9070 XT");
    snap.gpus[0].gops = 2.71;
    snap.gpus[0].duty_pct = 95.0;
    snap.gpus[0].temp_c = 55;
    snap.gpus[0].fan_pct = 39;
    snap.gpus[0].power_w = 304.0;
    snap.gpus[0].full_dps = 1ULL;
    snap.gpus[0].micro_dps = 12ULL;
    snprintf(snap.gpus[0].state, sizeof(snap.gpus[0].state), "running");

    snap.gpus[1].id = 1;
    snprintf(snap.gpus[1].name, sizeof(snap.gpus[1].name), "NVIDIA GeForce RTX 4090");
    snap.gpus[1].gops = 0.9449;
    snap.gpus[1].duty_pct = 65.0;
    snap.gpus[1].temp_c = 61;
    snap.gpus[1].fan_pct = 45;
    snap.gpus[1].power_w = 256.0;
    snap.gpus[1].full_dps = 1ULL;
    snap.gpus[1].micro_dps = 7ULL;
    snprintf(snap.gpus[1].state, sizeof(snap.gpus[1].state), "running");

    kng_tui_log_entry_t logs[2];
    memset(logs, 0, sizeof(logs));
    snprintf(logs[0].timestamp, sizeof(logs[0].timestamp), "12:45:01");
    snprintf(logs[0].tag, sizeof(logs[0].tag), "pool");
    snprintf(logs[0].message, sizeof(logs[0].message), "Checkpoint OK \x1b[31mINJECTED\x1b[0m");
    logs[0].level = KNG_TUI_LOG_SUCCESS;
    snprintf(logs[1].timestamp, sizeof(logs[1].timestamp), "12:45:06");
    snprintf(logs[1].tag, sizeof(logs[1].tag), "walk");
    snprintf(logs[1].message, sizeof(logs[1].message), "2.712 Gops/s | slice=26.0ms | temp=55C");
    logs[1].level = KNG_TUI_LOG_INFO;

    char *frame = (char *)malloc(131072u);
    if (!frame) return 1;

    const int dims[3][2] = { {80, 16}, {120, 28}, {60, 12} };
    for (int d = 0; d < 3; ++d) {
        int cols = dims[d][0];
        int rows = dims[d][1];
        size_t flen = kng_tui_render_frame(
            &snap, logs, 2u, cols, rows, KNG_TUI_COLOR_TRUECOLOR, frame, 131072u);
        if (flen == 0u) {
            fprintf(stderr, "[FAIL] Test 19: empty frame at %dx%d\n", cols, rows);
            free(frame);
            return 1;
        }
        /* Verify exact row count and every row's display width == cols */
        int row_n = 0;
        const char *p = frame;
        while (p) {
            const char *nl = strchr(p, '\n');
            size_t llen = nl ? (size_t)(nl - p) : strlen(p);
            char line_copy[4096];
            if (llen >= sizeof(line_copy)) llen = sizeof(line_copy) - 1u;
            memcpy(line_copy, p, llen);
            line_copy[llen] = '\0';
            size_t w = kng_tui_utf8_width(line_copy);
            if ((int)w != cols) {
                fprintf(stderr, "[FAIL] Test 19: %dx%d row %d width=%zu != %d\n",
                        cols, rows, row_n, w, cols);
                free(frame);
                return 1;
            }
            row_n++;
            p = nl ? (nl + 1) : NULL;
        }
        if (row_n != rows) {
            fprintf(stderr, "[FAIL] Test 19: %dx%d row_count=%d != %d\n", cols, rows, row_n, rows);
            free(frame);
            return 1;
        }
    }
    /* Verify 12-char sub-1 Gops/s rate ("944.9 Mops/s") renders without clipping at 120x28 */
    {
        size_t flen120 = kng_tui_render_frame(
            &snap, logs, 2u, 120, 28, KNG_TUI_COLOR_TRUECOLOR, frame, 131072u);
        if (flen120 == 0u || !strstr(frame, "944.9 Mops/s")) {
            fprintf(stderr, "[FAIL] Test 19: expected unclipped \"944.9 Mops/s\" at 120x28\n");
            free(frame);
            return 1;
        }
    }
    if (!strstr(frame, "RX 9070 XT") || strstr(frame, "\x1b[31m") != NULL) {
        fprintf(stderr, "[FAIL] Test 19: expected GPU name or leaked injected ANSI\n");
        free(frame);
        return 1;
    }

    /* Also check supervisor metric optional duty/slice parsing */
    kng_sup_metric_t pm;
    if (!kng_sup_parse_metric_line(
            "[sup-metric] gops=2.7120 steps=1000 session_steps=500 full_dp=1 micro_dp=4 "
            "temp=55 fan=39 power=303.6 vram_mib=256 duty=95 slice=26.0 state=running", &pm) ||
        fabs(pm.duty_pct - 95.0) > 0.1 || fabs(pm.slice_ms - 26.0) > 0.1) {
        fprintf(stderr, "[FAIL] Test 19: supervisor duty/slice metric parse failed\n");
        free(frame);
        return 1;
    }

    free(frame);
    printf("[PASS] Test 19: Cross-Platform TUI (formatters + 80x16/120x28/60x12 exact geometry + ANSI sanitization + multi-GPU metrics)\n");
    return 0;
}

int main(int argc, char **argv) {
    const char *k13_path = "assets/sched_xiii_bal_7200_nb128.k13";
    bool dump_json = false;
    bool bench_solve = false;
    uint32_t bench_trials = 64u;
    uint32_t bench_bits   = 36u;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--dump-json") == 0) {
            dump_json = true;
        } else if (strcmp(argv[i], "--k13") == 0 && i + 1 < argc) {
            k13_path = argv[++i];
        } else if (strcmp(argv[i], "--bench-solve") == 0) {
            bench_solve = true;
            if (i + 1 < argc && argv[i + 1][0] != '-') {
                bench_trials = (uint32_t)strtoul(argv[++i], NULL, 10);
            }
            if (i + 1 < argc && argv[i + 1][0] != '-') {
                bench_bits = (uint32_t)strtoul(argv[++i], NULL, 10);
            }
        }
    }

    if (dump_json) {
        return test_lut_and_k13b(k13_path, true);
    }
    if (bench_solve) {
        return run_bench_solve(k13_path, bench_trials, bench_bits);
    }

    printf("=== BTCROO NATIVE CLIENT PARITY & SAFETY VERIFICATION ===\n");
    int fails = 0;
    fails += test_lut_and_k13b(k13_path, false);
    fails += test_btc_vectors();
    fails += test_canonical_minx_and_curve_invariant();
    fails += test_crc32c_slice8();
    fails += test_checkpoint();
    fails += test_safety_watchdog();
    fails += test_cuda_fe_reduce_parity();
    fails += test_ed25519_vectors();
    fails += test_semver_compare();
    fails += test_supervisor_helpers();
    fails += test_v031_hardening();
    fails += test_vault_blinded_targets();
    fails += test_blackwell_karatsuba_parity();
    fails += test_small_b_hub_calibration_and_p140_parity(k13_path);
    fails += test_bsgs_engine_and_cubic_xonly_parity();
    fails += test_generalized_k13b_modulus_parser();
    fails += test_glv6_engine_and_twist_rejection();
    fails += test_webui_bridge_suite();
    fails += test_tui_suite();

    if (fails == 0) {
        printf("=== ALL 19 VERIFICATION SUITES PASSED (0 FAILURES) ===\n");
        return 0;
    }
    fprintf(stderr, "=== VERIFICATION FAILED (%d failure(s)) ===\n", fails);
    return 1;
}
