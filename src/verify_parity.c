#if defined(__APPLE__)
#  ifndef _DARWIN_C_SOURCE
#    define _DARWIN_C_SOURCE
#  endif
#elif !defined(_WIN32)
#  ifndef _POSIX_C_SOURCE
#    define _POSIX_C_SOURCE 200809L
#  endif
#endif

#include "ed25519_internal.h"
#include "protocol.h"
#include "safety_watchdog.h"
#include "supervisor.h"
#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
#  define WIN32_LEAN_AND_MEAN
#  include <windows.h>
#else
#  include <sys/stat.h>
#  include <unistd.h>
#endif

/* ============================================================================
 * Bit-Exact Cross-Engine Parity & Safety Verification Harness
 *   1. Puzzle #140 Jump LUT (512/64/32) + Species + K13B Schedule parity
 *   2. Exact 19 BIP-173 / BIP-350 / Base58Check Bitcoin address test vectors
 *   3. Exact CPU Reference Canonical Min-X Walk (100% curve invariant + merge)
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

    kng_fe256_t j0_x, j511_x, e0_x, e63_x, b0_x, b31_x;
    memcpy(j0_x.d,   tables.lut_words + 0u,             32);
    memcpy(j511_x.d, tables.lut_words + 511u * 8u,      32);
    memcpy(e0_x.d,   tables.lut_words + 10240u,         32);
    memcpy(e63_x.d,  tables.lut_words + 10240u + 63u*8u, 32);
    memcpy(b0_x.d,   tables.lut_words + 11520u,         32);
    memcpy(b31_x.d,  tables.lut_words + 11520u + 31u*8u, 32);

    char j0_h[65], j511_h[65], e0_h[65], e63_h[65], b0_h[65], b31_h[65];
    char q0_h[65], q3_h[65], q9_h[65];
    char j0_m[33], j511_m[33], e0_m[33], b31_m[33];
    kng_fe_to_hex(j0_h, &j0_x);
    kng_fe_to_hex(j511_h, &j511_x);
    kng_fe_to_hex(e0_h, &e0_x);
    kng_fe_to_hex(e63_h, &e63_x);
    kng_fe_to_hex(b0_h, &b0_x);
    kng_fe_to_hex(b31_h, &b31_x);
    kng_fe_to_hex(q0_h, &tables.species_pts[1].x);
    kng_fe_to_hex(q3_h, &tables.species_pts[2].x);
    kng_fe_to_hex(q9_h, &tables.species_pts[3].x);
    u128_words_to_hex(j0_m,   tables.lut_words + 8192u);
    u128_words_to_hex(j511_m, tables.lut_words + 8192u + 511u * 4u);
    u128_words_to_hex(e0_m,   tables.lut_words + 11264u);
    u128_words_to_hex(b31_m,  tables.lut_words + 12032u + 31u * 4u);

    if (dump_json) {
        printf(
            "{\"lutWords\":%zu,\"schedWords\":%zu,\"fromK13b\":%s,"
            "\"lutSha256\":\"%s\",\"schedSha256\":\"%s\","
            "\"j0X\":\"%s\",\"j511X\":\"%s\",\"e0X\":\"%s\",\"e63X\":\"%s\","
            "\"b0X\":\"%s\",\"b31X\":\"%s\",\"q0X\":\"%s\",\"q3X\":\"%s\",\"q9X\":\"%s\","
            "\"j0Mult\":\"%s\",\"j511Mult\":\"%s\",\"e0Mult\":\"%s\",\"b31Mult\":\"%s\"}\n",
            tables.lut_word_count, tables.sched_word_count,
            tables.meta.from_k13b ? "true" : "false",
            lut_sha, sched_sha,
            j0_h, j511_h, e0_h, e63_h, b0_h, b31_h, q0_h, q3_h, q9_h,
            j0_m, j511_m, e0_m, b31_m
        );
    } else {
        printf("[PASS] Test 1: Puzzle #140 LUT (%zu words) & Schedule (%zu words, k13b=%d)\n",
               tables.lut_word_count, tables.sched_word_count, tables.meta.from_k13b ? 1 : 0);
        printf("       LUT   SHA-256: %s\n", lut_sha);
        printf("       Sched SHA-256: %s\n", sched_sha);
        printf("       J[0].x       : %s (mult=0x%s)\n", j0_h, j0_m);
        printf("       J[511].x     : %s (mult=0x%s)\n", j511_h, j511_m);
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
    kng_fe256_t wx, wy;
    kng_s192_t  s0;
    kng_u128_t  delta_l;
    uint32_t    flags;
    uint64_t    tort_s, tort_f;
    uint32_t    blam, bpow_exp, cy_steps, reentry;
    uint64_t    trl, prev_cmin, batch;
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

    uint32_t eps_neg = pt.y.d[0] & 1u;
    if (eps_neg) kng_fe_neg(&pt.y, &pt.y);

    w->wx = pt.x;
    w->wy = pt.y;
    uint32_t rand_p1 = (uint32_t)(ref_splitmix64(rng) & 0xfffffu);
    w->flags     = kng_pack_flags(KNG_MODE_NORM, 0u, eps_neg, a0, rand_p1, 0u);
    w->tort_s    = ((uint64_t)w->wx.d[1] << 32) | w->wx.d[0];
    w->tort_f    = w->tort_s;
    w->blam      = (uint32_t)(ref_splitmix64(rng) & 15u);
    w->bpow_exp  = 1u + (uint32_t)(ref_splitmix64(rng) % 11u);
    w->prev_cmin = ref_splitmix64(rng);
    w->reentry   = (uint32_t)(ref_splitmix64(rng) & 31u);
    w->trl       = ref_splitmix64(rng) & 0xffffULL;
    w->batch     = batch_phase;
}

static bool cpu_walker_step(
    cpu_walker_t *w,
    const uint32_t *lut,
    uint32_t L,
    const kng_affine_t species_pts[4],
    bool verify_every_step
) {
    bool do_rare = ((w->batch & 15ULL) == 0ULL);
    w->batch++;

    uint32_t mode    = kng_flag_mode(w->flags);
    uint32_t esc2    = kng_flag_esc2(w->flags);
    uint32_t eps_neg = kng_flag_eps_neg(w->flags);
    int32_t  a0      = kng_flag_a0(w->flags);
    uint32_t p1_old  = kng_flag_p1(w->flags);
    uint32_t old_x0  = w->wx.d[0], old_x1 = w->wx.d[1];

    kng_affine_t jp;
    jp.inf = 0u;
    kng_u128_t jmult;

    if (mode == KNG_MODE_CANON_ESC) {
        uint32_t j_idx = ((w->wx.d[0] ^ (w->wx.d[1] * 0x2545f491u)) + w->reentry) & 31u;
        memcpy(jp.x.d,  lut + 11520u + j_idx * 8u, 32);
        memcpy(jp.y.d,  lut + 11776u + j_idx * 8u, 32);
        memcpy(jmult.w, lut + 12032u + j_idx * 4u, 16);
    } else if (esc2 != 0u) {
        uint32_t j_idx = (w->wx.d[0] ^ (w->wx.d[1] * 0x9e3779b9u)) & 63u;
        memcpy(jp.x.d,  lut + 10240u + j_idx * 8u, 32);
        memcpy(jp.y.d,  lut + 10752u + j_idx * 8u, 32);
        memcpy(jmult.w, lut + 11264u + j_idx * 4u, 16);
    } else {
        uint32_t j_idx = (w->wx.d[2] ^ (w->wx.d[3] * 0x9e3779b9u)) & 511u;
        memcpy(jp.x.d,  lut + 0u    + j_idx * 8u, 32);
        memcpy(jp.y.d,  lut + 4096u + j_idx * 8u, 32);
        memcpy(jmult.w, lut + 8192u + j_idx * 4u, 16);
    }

    kng_affine_t cur = { w->wx, w->wy, 0u }, nxt;
    kng_affine_add(&nxt, &cur, &jp);
    if (nxt.inf) return false;

    kng_u128_add(&w->delta_l, &w->delta_l, &jmult);
    if ((nxt.y.d[0] & 1u) != 0u) {
        kng_fe_neg(&nxt.y, &nxt.y);
        eps_neg ^= 1u;
        kng_u128_neg(&w->delta_l, &w->delta_l);
    }
    w->wx = nxt.x;
    w->wy = nxt.y;

    if (verify_every_step) {
        kng_s192_t s_cur;
        kng_s192_reconstruct(&s_cur, &w->s0, eps_neg, &w->delta_l, L);
        int32_t a_cur = eps_neg ? -a0 : a0;
        if (!kng_verify_dp_invariant(species_pts, &w->wx, &s_cur, a_cur)) {
            return false;
        }
        if ((w->wy.d[0] & 1u) != 0u) return false;
    }

    uint64_t cur64  = ((uint64_t)w->wx.d[1] << 32) | w->wx.d[0];
    uint32_t cur_lo = w->wx.d[0] & 0xfffffu;

    if (mode == KNG_MODE_CANON_ESC) {
        w->flags    = kng_pack_flags(KNG_MODE_NORM, 0u, eps_neg, a0, cur_lo, 0u);
        w->tort_s   = cur64;
        w->tort_f   = cur64;
        w->blam     = 0u;
        w->bpow_exp = 1u;
        if (do_rare) w->trl++;
        return true;
    }

    uint32_t next_esc2 = 0u, next_p1 = cur_lo;
    if (esc2 != 0u) {
        next_esc2 = 0u;
        next_p1   = cur_lo;
    } else {
        uint32_t old_lo = old_x0 & 0xfffffu;
        bool cur_lt_old = (w->wx.d[1] < old_x1) || (w->wx.d[1] == old_x1 && w->wx.d[0] < old_x0);
        bool trig_2     = ((cur_lo == p1_old) && cur_lt_old) || (cur_lo == old_lo);
        next_esc2 = trig_2 ? 1u : 0u;
        next_p1   = old_lo;
    }

    uint32_t next_mode = mode;
    if (mode == KNG_MODE_CANON_FIND) {
        w->cy_steps++;
        if (next_esc2 == 0u) {
            if (cur64 < w->tort_f) w->tort_f = cur64;
            if (cur64 == w->tort_s) {
                if (w->tort_f == w->prev_cmin) w->reentry = (w->reentry + 1u) & 31u;
                else { w->reentry = 0u; w->prev_cmin = w->tort_f; }
                if (cur64 == w->tort_f) next_mode = KNG_MODE_CANON_ESC;
                else { next_mode = KNG_MODE_CANON_SEEK; w->cy_steps = 0u; }
            } else if (w->cy_steps >= 512u) {
                next_mode = KNG_MODE_NORM; w->tort_s = cur64; w->tort_f = cur64;
                w->blam = 0u; w->bpow_exp = 1u;
            }
        } else if (w->cy_steps >= 512u) {
            next_mode = KNG_MODE_NORM; w->tort_s = cur64; w->tort_f = cur64;
            w->blam = 0u; w->bpow_exp = 1u;
        }
        if (do_rare) w->trl++;
    } else if (mode == KNG_MODE_CANON_SEEK) {
        w->cy_steps++;
        if (next_esc2 == 0u && cur64 == w->tort_f) {
            next_mode = KNG_MODE_CANON_ESC;
        } else if (w->cy_steps >= 512u) {
            next_mode = KNG_MODE_NORM; w->tort_s = cur64; w->tort_f = cur64;
            w->blam = 0u; w->bpow_exp = 1u;
        }
        if (do_rare) w->trl++;
    } else {
        if (do_rare) {
            w->trl++;
            w->blam++;
            if (next_esc2 == 0u && (cur64 == w->tort_f || cur64 == w->tort_s)) {
                next_mode = KNG_MODE_CANON_FIND;
                w->tort_s = cur64; w->tort_f = cur64; w->cy_steps = 0u;
            } else {
                if ((w->trl & 7ULL) == 0ULL && next_esc2 == 0u) w->tort_f = cur64;
                if (w->blam >= (1u << w->bpow_exp)) {
                    if (next_esc2 == 0u) w->tort_s = cur64;
                    w->bpow_exp = (w->bpow_exp >= 12u) ? 1u : (w->bpow_exp + 1u);
                    w->blam = 0u;
                }
            }
        }
    }

    w->flags = kng_pack_flags(next_mode, next_esc2, eps_neg, a0, next_p1, 0u);
    return true;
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
        cpu_walker_init_at(&w, tables.species_pts, species_list[sp_i], s0, (uint64_t)sp_i, &rng);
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
        cpu_walker_init_at(&wa, tables.species_pts, sp, s0, ref_splitmix64(&rng) & 15ULL, &rng);
        cpu_walker_init_at(&wb, tables.species_pts, sp, s0, ref_splitmix64(&rng) & 15ULL, &rng);

        kng_fe256_t dpa, dpb;
        bool hit_a = false, hit_b = false;
        /* Synthetic DP predicate: (x.d[5] & 0xFF) == 0 (L_DP = 256) */
        for (int s = 0; s < 4096 && !hit_a; ++s) {
            if (!cpu_walker_step(&wa, tables.lut_words, syn.modulus_L, tables.species_pts, false)) break;
            if ((wa.wx.d[5] & 0xFFu) == 0u) { dpa = wa.wx; hit_a = true; }
        }
        for (int s = 0; s < 4096 && !hit_b; ++s) {
            if (!cpu_walker_step(&wb, tables.lut_words, syn.modulus_L, tables.species_pts, false)) break;
            if ((wb.wx.d[5] & 0xFFu) == 0u) { dpb = wb.wx; hit_b = true; }
        }
        if (hit_a && hit_b && kng_fe_eq(&dpa, &dpb)) {
            /* Also check exact curve invariant on both merged DP records! */
            kng_s192_t sa, sb;
            uint32_t ea = kng_flag_eps_neg(wa.flags), eb = kng_flag_eps_neg(wb.flags);
            kng_s192_reconstruct(&sa, &wa.s0, ea, &wa.delta_l, syn.modulus_L);
            kng_s192_reconstruct(&sb, &wb.s0, eb, &wb.delta_l, syn.modulus_L);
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
    printf("[PASS] Test 6: %d/%d CUDA 32-bit limb mul+reduce512+norm vectors bit-exact vs 64-bit host\n",
           checked, checked);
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

int main(int argc, char **argv) {
    const char *k13_path = "assets/sched_xiii_bal_7200_nb128.k13";
    bool dump_json = false;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--dump-json") == 0) {
            dump_json = true;
        } else if (strcmp(argv[i], "--k13") == 0 && i + 1 < argc) {
            k13_path = argv[++i];
        }
    }

    if (dump_json) {
        return test_lut_and_k13b(k13_path, true);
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

    if (fails == 0) {
        printf("=== ALL 11 VERIFICATION SUITES PASSED (0 FAILURES) ===\n");
        return 0;
    }
    fprintf(stderr, "=== VERIFICATION FAILED (%d failure(s)) ===\n", fails);
    return 1;
}
