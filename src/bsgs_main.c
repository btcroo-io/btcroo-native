#include "bsgs_engine.h"
#include "protocol.h"

#include <inttypes.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    uint32_t    bits;
    const char *label;
    const char *privkey_hex;
    const char *pubkey_hex;
} bsgs_puzzle_vec_t;

/* Real Bitcoin Puzzle Transaction verified test vectors (#28, #32, #36, #40) */
static const bsgs_puzzle_vec_t REAL_PUZZLE_VECS[4] = {
    {
        28u, "Bitcoin Puzzle #28",
        "d916ce8",
        "03e9e661838a96a65331637e2a3e948dc0756e5009e7cb5c36664d9b72dd18c0a7"
    },
    {
        32u, "Bitcoin Puzzle #32",
        "b862a62e",
        "0209c58240e50e3ba3f833c82655e8725c037a2294e14cf5d73a5df8d56159de69"
    },
    {
        36u, "Bitcoin Puzzle #36",
        "9de820a7c",
        "02b3e772216695845fa9dda419fb5daca28154d8aa59ea302f05e916635e47b9f6"
    },
    {
        40u, "Bitcoin Puzzle #40",
        "e9ae4933d6",
        "03a2efa402fd5268400c77c20e574ba86409ededee7c4020e4b9f0edbee53de0d4"
    }
};

static void print_usage(const char *prog) {
    printf(
        "BTCroo Sub-70-Bit BSGS Engine (btcroo-bsgs %s)\n"
        "  Ternary Twin-Leaf Baby Tree (3.6333 M-eq/pt) + Round 5 Cubic-Rescaled 3M+1S\n"
        "  Weierstrass x-Only Giant Scanner (3.8000 M-eq/step) + Segmented Fingerprint Filter\n\n"
        "Usage:\n"
        "  %s --pubkey <66-hex> --bits <B> [--start-hex <H>] [--max-ram-mb <M>] [--threads <T>]\n"
        "  %s --plan --bits <B> [--max-ram-mb <M>]\n"
        "  %s --self-test [--threads <T>]\n"
        "  %s --bench [--threads <T>]\n\n"
        "Options:\n"
        "  --pubkey <66-hex>   Compressed secp256k1 public key (02/03 + 64 hex chars)\n"
        "  --bits <B>          Interval bit-width B in [%u, %u] (search width N = 2^(B-1))\n"
        "                      For B > %u, use btcroo-native (Design XIII Kangaroo)\n"
        "  --start-hex <H>     Optional 256-bit hex interval start (default: 2^(B-1))\n"
        "  --max-ram-mb <M>    Optional filter RAM budget in MiB (enables unbalanced BSGS)\n"
        "  --plan              Print exact sizing, RAM, and expected M-equiv plan (no solve)\n"
        "  --threads <T>       Worker thread count (default: auto-detect CPU cores)\n"
        "  --self-test         Run built-in algebraic, filter, boundary & puzzle self-tests\n"
        "  --bench             Benchmark real Bitcoin Puzzle vectors #28, #32, #36, #40\n"
        "  --help, -h          Show this help message\n",
        KNG_NATIVE_CLIENT_VERSION, prog, prog, prog, prog,
        BSGS_MIN_BITS, BSGS_MAX_BITS, BSGS_MAX_BITS
    );
}

static void encode_compressed_pubkey(char out67[67], const kng_affine_t *P) {
    char xhex[65];
    kng_fe_to_hex(xhex, &P->x);
    out67[0] = '0';
    out67[1] = (P->y.d[0] & 1u) ? '3' : '2';
    memcpy(out67 + 2, xhex, 65);
}

static int run_self_test(uint32_t threads) {
    printf("=== btcroo-bsgs SELF-TEST SUITE ===\n");

    /* 1. Verify Round 5 3M+1S cubic-rescaled differential addition vs affine */
    {
        bsgs_cubic_stride_t st;
        if (!bsgs_cubic_stride_find(&st, 50000ULL, true)) {
            fprintf(stderr, "[FAIL] cubic stride search failed\n");
            return 1;
        }
        const size_t B = 64u;
        const size_t STEPS = 32u;
        kng_affine_t G, ref[64];
        kng_secp_gen_g(&G);
        kng_fe256_t z_prev[64], z_cur[64], dx[64], inv[64], pref[64];

        for (size_t i = 0u; i < B; ++i) {
            kng_fe256_t k;
            kng_fe_zero(&k);
            k.d[0] = (uint32_t)(1000u + i * 7919u);
            kng_affine_t p0, p1;
            kng_scalar_mul_u256(&p0, &k, &G);
            kng_affine_add(&p1, &p0, &st.J);
            kng_fe_mul(&z_prev[i], &p0.x, &st.inv_gamma);
            kng_fe_mul(&z_cur[i], &p1.x, &st.inv_gamma);
            ref[i] = p1;
        }
        for (size_t s = 0u; s < STEPS; ++s) {
            size_t zeros[64], nz = 0u;
            bsgs_cubic_xonly_batch_step(z_prev, z_cur, B, &st, dx, inv, pref, zeros, &nz);
            if (nz != 0u) {
                fprintf(stderr, "[FAIL] unexpected zero denominator in 3M+1S test\n");
                return 1;
            }
            for (size_t i = 0u; i < B; ++i) {
                kng_affine_t nxt;
                kng_affine_add(&nxt, &ref[i], &st.J);
                ref[i] = nxt;
                kng_fe256_t x_rec;
                kng_fe_mul(&x_rec, &z_cur[i], &st.gamma);
                if (!kng_fe_eq(&x_rec, &ref[i].x)) {
                    fprintf(stderr, "[FAIL] 3M+1S mismatch at lane %zu step %zu\n", i, s);
                    return 1;
                }
            }
        }
        printf("[PASS] 1. Round 5 3M+1S Cubic-Rescaled Weierstrass x-Only: %zu/%zu steps bit-exact (S=%" PRIu64 ")\n",
               B * STEPS, B * STEPS, st.stride_S);
    }

    /* 2. Verify boundary keys & custom 140-bit shifted --start-hex subrange */
    {
        kng_affine_t G;
        kng_secp_gen_g(&G);
        static const struct {
            const char *desc;
            uint32_t    bits;
            const char *start_hex;
            const char *target_hex;
        } EDGE_CASES[5] = {
            { "b=20 lower bound (k=start)",         20u, NULL,    "80000" },
            { "b=20 upper bound (k=start+N-1)",     20u, NULL,    "fffff" },
            { "b=22 exact center hit",              22u, NULL,    "200486" },
            { "b=24 mid-interval",                  24u, NULL,    "dc2a04" },
            { "b=24 shifted 140-bit --start-hex",   24u,
              "80000000000000000000000000001234000",
              "80000000000000000000000000001789abc" }
        };

        for (size_t i = 0u; i < 5u; ++i) {
            kng_fe256_t k_true;
            if (!kng_fe_from_hex(&k_true, EDGE_CASES[i].target_hex)) return 1;
            kng_affine_t Q;
            kng_scalar_mul_u256(&Q, &k_true, &G);
            char pub[67];
            encode_compressed_pubkey(pub, &Q);

            bsgs_config_t cfg;
            memset(&cfg, 0, sizeof(cfg));
            snprintf(cfg.pubkey_hex, sizeof(cfg.pubkey_hex), "%s", pub);
            cfg.bits    = EDGE_CASES[i].bits;
            cfg.threads = threads;
            if (EDGE_CASES[i].start_hex != NULL) {
                cfg.has_start = true;
                if (!kng_fe_from_hex(&cfg.start_key, EDGE_CASES[i].start_hex)) return 1;
            }
            bsgs_result_t res;
            if (!bsgs_solve(&cfg, &res) || !kng_fe_eq(&res.privkey, &k_true)) {
                fprintf(stderr, "[FAIL] edge case '%s': %s\n", EDGE_CASES[i].desc, res.error_msg);
                return 1;
            }
        }
        printf("[PASS] 2. Boundary & 140-bit shifted --start-hex subrange tests (5/5 exact)\n");
    }

    /* 3. Verify clean rejection of b > BSGS_MAX_BITS recommending Design XIII Kangaroo */
    {
        bsgs_config_t cfg;
        bsgs_result_t res;
        memset(&cfg, 0, sizeof(cfg));
        snprintf(cfg.pubkey_hex, sizeof(cfg.pubkey_hex), "%s", KNG_PUBKEY_COMPRESSED_HEX);
        cfg.bits = BSGS_MAX_BITS + 1u;
        if (bsgs_solve(&cfg, &res) || strstr(res.error_msg, "Design XIII") == NULL) {
            fprintf(stderr, "[FAIL] expected b=%u rejection recommending Design XIII\n", BSGS_MAX_BITS + 1u);
            return 1;
        }
        cfg.bits = 140u;
        if (bsgs_solve(&cfg, &res) || strstr(res.error_msg, "btcroo-native") == NULL) {
            fprintf(stderr, "[FAIL] expected b=140 rejection recommending btcroo-native\n");
            return 1;
        }
        /* Verify b=71 dry-run plan succeeds (both optimal & 22 GiB VRAM-capped) */
        bsgs_plan_t pl;
        cfg.bits = 71u;
        cfg.max_ram_mb = 0ULL;
        if (!bsgs_plan(&cfg, &pl) || pl.baby_L == 0ULL || pl.max_giants == 0ULL) {
            fprintf(stderr, "[FAIL] b=71 optimal plan failed: %s\n", pl.error_msg);
            return 1;
        }
        cfg.max_ram_mb = 22528ULL;
        if (!bsgs_plan(&cfg, &pl) || pl.filter_bytes > 22528ULL * 1024ULL * 1024ULL) {
            fprintf(stderr, "[FAIL] b=71 22 GiB capped plan failed\n");
            return 1;
        }
        printf("[PASS] 3. Clean b > %u guard + b=71 planner (22 GiB cap: L=%" PRIu64 ", %.2f GiB, %.2f B/baby)\n",
               BSGS_MAX_BITS, pl.baby_L, (double)pl.filter_bytes / (1024.0 * 1024.0 * 1024.0), pl.bytes_per_baby);
    }

    /* 4. Verify real Bitcoin Puzzles #28 and #32 */
    for (size_t i = 0u; i < 2u; ++i) {
        const bsgs_puzzle_vec_t *v = &REAL_PUZZLE_VECS[i];
        bsgs_config_t cfg;
        memset(&cfg, 0, sizeof(cfg));
        snprintf(cfg.pubkey_hex, sizeof(cfg.pubkey_hex), "%s", v->pubkey_hex);
        cfg.bits    = v->bits;
        cfg.threads = threads;
        bsgs_result_t res;
        if (!bsgs_solve(&cfg, &res) || strcmp(res.privkey_hex, v->privkey_hex) != 0) {
            fprintf(stderr, "[FAIL] %s: expected 0x%s, got 0x%s (%s)\n",
                    v->label, v->privkey_hex, res.privkey_hex, res.error_msg);
            return 1;
        }
        printf("[PASS] 4.%zu %s solved: k=0x%s (%.2f ms, %.2f B/baby, %u-bit filter)\n",
               i + 1u, v->label, res.privkey_hex, res.total_ms, res.bytes_per_baby, res.slot_bits);
    }

    /* 5. Verify 2-epoch streaming 16-bit Cuckoo path (Epoch 1 + Epoch 2) */
    for (size_t i = 0u; i < 2u; ++i) {
        const bsgs_puzzle_vec_t *v = &REAL_PUZZLE_VECS[i];
        bsgs_config_t cfg;
        memset(&cfg, 0, sizeof(cfg));
        snprintf(cfg.pubkey_hex, sizeof(cfg.pubkey_hex), "%s", v->pubkey_hex);
        cfg.bits            = v->bits;
        cfg.threads         = threads;
        cfg.force_streaming = true;
        bsgs_result_t res;
        if (!bsgs_solve(&cfg, &res) || strcmp(res.privkey_hex, v->privkey_hex) != 0 ||
            res.slot_bits != 16u || res.bytes_per_baby > 2.40) {
            fprintf(stderr, "[FAIL] 5.%zu streaming %s: solved=%d key=0x%s slot_bits=%u B/baby=%.2f (%s)\n",
                    i + 1u, v->label, res.solved, res.privkey_hex, res.slot_bits,
                    res.bytes_per_baby, res.error_msg);
            return 1;
        }
        printf("[PASS] 5.%zu Streaming 2-epoch %s solved: k=0x%s (%.2f ms, %.2f B/baby, %u-bit Cuckoo)\n",
               i + 1u, v->label, res.privkey_hex, res.total_ms, res.bytes_per_baby, res.slot_bits);
    }
    {
        kng_affine_t G, Q;
        kng_secp_gen_g(&G);
        kng_fe256_t k_ep2;
        if (!kng_fe_from_hex(&k_ep2, "fef123")) return 1;
        kng_scalar_mul_u256(&Q, &k_ep2, &G);
        char pub[67];
        encode_compressed_pubkey(pub, &Q);
        bsgs_config_t cfg;
        memset(&cfg, 0, sizeof(cfg));
        snprintf(cfg.pubkey_hex, sizeof(cfg.pubkey_hex), "%s", pub);
        cfg.bits            = 24u;
        cfg.threads         = 1u;
        cfg.force_streaming = true;
        bsgs_result_t res;
        if (!bsgs_solve(&cfg, &res) || !kng_fe_eq(&res.privkey, &k_ep2) ||
            res.slot_bits != 16u || res.bytes_per_baby > 2.40) {
            fprintf(stderr, "[FAIL] 5.3 streaming Epoch-2 b=24 tail key: solved=%d (%s)\n",
                    res.solved, res.error_msg);
            return 1;
        }
        printf("[PASS] 5.3 Streaming Epoch-2 tail key (k=0xfef123) exact (%.2f ms, %.2f B/baby)\n",
               res.total_ms, res.bytes_per_baby);
    }
    /* 5.4 Verify multi-step all_active cubic path in streaming 16-bit Cuckoo (Puzzle #36) */
    {
        const bsgs_puzzle_vec_t *v = &REAL_PUZZLE_VECS[2]; /* Puzzle #36 */
        bsgs_config_t cfg;
        memset(&cfg, 0, sizeof(cfg));
        snprintf(cfg.pubkey_hex, sizeof(cfg.pubkey_hex), "%s", v->pubkey_hex);
        cfg.bits            = v->bits;
        cfg.threads         = threads;
        cfg.force_streaming = true;
        bsgs_result_t res;
        if (!bsgs_solve(&cfg, &res) || strcmp(res.privkey_hex, v->privkey_hex) != 0 ||
            res.slot_bits != 16u || res.bytes_per_baby > 2.40) {
            fprintf(stderr, "[FAIL] 5.4 streaming %s: solved=%d key=0x%s (%s)\n",
                    v->label, res.solved, res.privkey_hex, res.error_msg);
            return 1;
        }
        printf("[PASS] 5.4 Streaming 2-epoch %s (all_active cubic) solved: k=0x%s (%.2f ms, %.2f B/baby)\n",
               v->label, res.privkey_hex, res.total_ms, res.bytes_per_baby);
    }

    printf("=== btcroo-bsgs SELF-TEST PASSED ===\n");
    return 0;
}

static int run_bench(uint32_t threads) {
    printf("=== btcroo-bsgs BENCHMARK (Real Bitcoin Puzzles #28, #32, #36, #40) ===\n");
    printf("  %-18s | %-12s | %-9s | %-9s | %-11s | %-10s | %-8s | %-8s\n",
           "Puzzle", "Key (hex)", "Baby L", "Giants", "Filter RAM", "B/baby", "Total ms", "Status");
    printf("  -------------------+--------------+-----------+-----------+-------------+------------+----------+---------\n");

    for (size_t i = 0u; i < 4u; ++i) {
        const bsgs_puzzle_vec_t *v = &REAL_PUZZLE_VECS[i];
        bsgs_config_t cfg;
        memset(&cfg, 0, sizeof(cfg));
        snprintf(cfg.pubkey_hex, sizeof(cfg.pubkey_hex), "%s", v->pubkey_hex);
        cfg.bits    = v->bits;
        cfg.threads = threads;

        bsgs_result_t res;
        bool ok = bsgs_solve(&cfg, &res) && (strcmp(res.privkey_hex, v->privkey_hex) == 0);
        char ram_str[32];
        if (res.filter_bytes >= 1024ULL * 1024ULL) {
            snprintf(ram_str, sizeof(ram_str), "%.2f MiB", (double)res.filter_bytes / (1024.0 * 1024.0));
        } else {
            snprintf(ram_str, sizeof(ram_str), "%.1f KiB", (double)res.filter_bytes / 1024.0);
        }
        printf("  %-18s | 0x%-10s | %9" PRIu64 " | %9" PRIu64 " | %11s | %4.2f (%2ub) | %8.2f | %s\n",
               v->label,
               ok ? res.privkey_hex : "MISMATCH",
               res.baby_L,
               res.giant_steps,
               ram_str,
               res.bytes_per_baby,
               res.slot_bits,
               res.total_ms,
               ok ? "EXACT" : "FAIL");
        if (!ok) {
            fprintf(stderr, "[FAIL] benchmark verification failed on %s: %s\n", v->label, res.error_msg);
            return 1;
        }
    }
    printf("  (Filter compression vs 16 B/entry hash: 3.2x-4.3x dense, 6.4x-8.5x vs 50%%-load hash table)\n");
    printf("  (Baby kernel: 17/6 M + 1S = 3.6333 M-eq/pt | Giant kernel: Round 5 3M + 1S = 3.8000 M-eq/step)\n");
    return 0;
}

int main(int argc, char **argv) {
    bsgs_config_t cfg;
    memset(&cfg, 0, sizeof(cfg));
    bool do_self_test = false;
    bool do_bench     = false;
    bool do_plan      = false;
    bool has_pubkey   = false;
    bool has_bits     = false;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--help") == 0 || strcmp(argv[i], "-h") == 0) {
            print_usage(argv[0]);
            return 0;
        } else if (strcmp(argv[i], "--self-test") == 0) {
            do_self_test = true;
        } else if (strcmp(argv[i], "--bench") == 0) {
            do_bench = true;
        } else if (strcmp(argv[i], "--plan") == 0) {
            do_plan = true;
        } else if (strcmp(argv[i], "--max-ram-mb") == 0 && i + 1 < argc) {
            char *end = NULL;
            unsigned long long v = strtoull(argv[++i], &end, 10);
            if (!end || *end != '\0') {
                fprintf(stderr, "Error: invalid --max-ram-mb value\n");
                return 2;
            }
            cfg.max_ram_mb = (uint64_t)v;
        } else if (strcmp(argv[i], "--pubkey") == 0 && i + 1 < argc) {
            snprintf(cfg.pubkey_hex, sizeof(cfg.pubkey_hex), "%s", argv[++i]);
            has_pubkey = true;
        } else if (strcmp(argv[i], "--bits") == 0 && i + 1 < argc) {
            char *end = NULL;
            unsigned long v = strtoul(argv[++i], &end, 10);
            if (!end || *end != '\0' || v > 256UL) {
                fprintf(stderr, "Error: invalid --bits value\n");
                return 2;
            }
            cfg.bits = (uint32_t)v;
            has_bits = true;
        } else if (strcmp(argv[i], "--start-hex") == 0 && i + 1 < argc) {
            if (!kng_fe_from_hex(&cfg.start_key, argv[++i])) {
                fprintf(stderr, "Error: invalid --start-hex (expected up to 64 hex chars)\n");
                return 2;
            }
            cfg.has_start = true;
        } else if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) {
            char *end = NULL;
            unsigned long v = strtoul(argv[++i], &end, 10);
            if (!end || *end != '\0' || v > 256UL) {
                fprintf(stderr, "Error: invalid --threads value\n");
                return 2;
            }
            cfg.threads = (uint32_t)v;
        } else {
            fprintf(stderr, "Error: unknown or incomplete option '%s'\n", argv[i]);
            print_usage(argv[0]);
            return 2;
        }
    }

    if (do_self_test) {
        int rc = run_self_test(cfg.threads);
        if (rc != 0 || !do_bench) return rc;
    }
    if (do_bench) {
        return run_bench(cfg.threads);
    }
    if (do_plan) {
        if (!has_bits) {
            fprintf(stderr, "Error: --plan requires --bits <B>\n");
            return 2;
        }
        bsgs_plan_t pl;
        if (!bsgs_plan(&cfg, &pl)) {
            fprintf(stderr, "[btcroo-bsgs] PLAN FAILED: %s\n", pl.error_msg);
            return 2;
        }
        printf("[btcroo-bsgs] PLAN (b=%u, max_ram_mb=%" PRIu64 ")\n", pl.bits, cfg.max_ram_mb);
        printf("  Baby table   : L=%" PRIu64 " (d=%u ternary twin-leaf, %.4f M-eq/pt)\n",
               pl.baby_L, pl.d_tree, pl.baby_m_equiv_per_pt);
        printf("  Giant scan   : max %" PRIu64 " steps (S=%" PRIu64 ", %.4f M-eq/step)\n",
               pl.max_giants, pl.giant_stride_S, pl.giant_m_equiv_per_step);
        printf("  Filter RAM   : %.2f GiB (%.2f B/baby, %u-bit slots, %u segments)\n",
               (double)pl.filter_bytes / (1024.0 * 1024.0 * 1024.0),
               pl.bytes_per_baby, pl.slot_bits, pl.n_segments);
        printf("  Expected work: %.4e ops (%.4e M-equiv)\n", pl.expected_ops, pl.expected_m_equiv);
        return 0;
    }

    if (!has_pubkey || !has_bits) {
        print_usage(argv[0]);
        return 2;
    }

    if (cfg.bits > BSGS_MAX_BITS) {
        fprintf(stderr,
                "Error: --bits %u exceeds btcroo-bsgs maximum (%u).\n"
                "Recommendation: use btcroo-native (Design XIII bounded-memory Kangaroo) for intervals > %u bits.\n",
                cfg.bits, BSGS_MAX_BITS, BSGS_MAX_BITS);
        return 2;
    }
    if (cfg.bits < BSGS_MIN_BITS) {
        fprintf(stderr, "Error: --bits %u must be in [%u, %u].\n",
                cfg.bits, BSGS_MIN_BITS, BSGS_MAX_BITS);
        return 2;
    }

    bsgs_result_t res;
    if (!bsgs_solve(&cfg, &res)) {
        fprintf(stderr, "[btcroo-bsgs] FAILED: %s\n", res.error_msg);
        return 1;
    }

    char full_hex[65];
    kng_fe_to_hex(full_hex, &res.privkey);
    printf("[btcroo-bsgs] SOLVED (b=%u, threads=%u)\n", res.bits, res.threads_used);
    printf("  Private key : 0x%s\n", res.privkey_hex);
    printf("  Full 256-bit: %s\n", full_hex);
    printf("  Baby table  : L=%" PRIu64 " (d=%u ternary twin-leaf, %.4f M-eq/pt)\n",
           res.baby_L, res.d_tree, res.baby_m_equiv_per_pt);
    printf("  Giant scan  : %" PRIu64 " / %" PRIu64 " steps (S=%" PRIu64 ", 3M+1S %.4f M-eq/step)\n",
           res.giant_steps, res.max_giants, res.giant_stride_S, res.giant_m_equiv_per_step);
    printf("  Filter RAM  : %" PRIu64 " B (%.2f B/baby, %u-bit slots, %u segments, hits=%" PRIu64 ", rescan=%" PRIu64 ")\n",
           res.filter_bytes, res.bytes_per_baby, res.slot_bits, res.n_segments,
           res.filter_hits, res.rescan_points);
    printf("  Elapsed     : %.2f ms (baby=%.2f ms, giant=%.2f ms)\n",
           res.total_ms, res.baby_ms, res.giant_ms);
    return 0;
}
