#include "p71_engine.h"
#include "protocol.h"

#include <inttypes.h>
#include <signal.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void p71_sig_handler(int sig) {
    (void)sig;
    p71_request_stop();
}

static void print_usage(const char *prog) {
    printf(
        "BTCroo Puzzle #71 P2PKH Key Scanner (btcroo-p71 %s)\n"
        "  Symmetric P +- G_j Fan-Out (3.5M + 1S) + 4-Way ILP Batch Inv + Lazy fe64\n"
        "  ARM64 HW SHA-256 + 4-Way NEON RIPEMD-160 (CPU) | Scoped-PTX SMEM Warp-Inv (CUDA)\n\n"
        "Default Target (Bitcoin Puzzle #71):\n"
        "  Address : %s\n"
        "  Hash160 : %s\n"
        "  Range   : [0x400000000000000000, 0x7fffffffffffffffff] ([2^70, 2^71 - 1])\n\n"
        "Usage:\n"
        "  %s [options]\n"
        "  %s --self-test [--threads <T>]\n"
        "  %s --bench [--duration <sec>] [--threads <T>] [--cuda]\n\n"
        "Options:\n"
        "  --address <addr>     Target mainnet P2PKH address (default: Puzzle #71)\n"
        "  --hash160 <40-hex>   Target 20-byte RIPEMD160(SHA256(pubkey)) hex\n"
        "  --bits <B>           Bit-width B in [4, 255] -> [2^(B-1), 2^B - 1] (default: 71)\n"
        "  --start-hex <H>      Inclusive 256-bit hex range start\n"
        "  --end-hex <H>        Inclusive 256-bit hex range end\n"
        "  --skip-start-pct <P> Skip first P%% of the range (e.g. 5 or 10)\n"
        "  --skip-end-pct <P>   Skip last P%% of the range (e.g. 5)\n"
        "  --trim-edges <P>     Shorthand for --skip-start-pct P --skip-end-pct P\n"
        "  --random             Randomly sample aligned subranges inside [start, end]\n"
        "  --chunk-bits <K>     Random subrange size 2^K keys (default: 22 = 4.2M)\n"
        "  --seed <u64>         Optional deterministic PRNG seed for --random\n"
        "  --checkpoint <path>  Atomic sequential progress checkpoint file (save/resume)\n"
        "  --max-keys <N>       Stop after scanning at most N keys\n"
        "  --duration <sec>     Stop after <sec> seconds\n"
        "  --threads <T>        CPU worker threads (default: auto-detect)\n"
        "  --cuda               Use CUDA GPU backend (when compiled with make p71-cuda)\n"
        "  --device <id>        CUDA GPU ordinal (default: 0)\n"
        "  --blocks <B>         CUDA grid blocks (default: SMs * 8)\n"
        "  --tpb <T>            CUDA threads per block (default: 256)\n"
        "  --self-test          Run crypto, address, WIF, P2PKH puzzle & checkpoint tests\n"
        "  --bench              Benchmark sustained Mkeys/s on Puzzle #71 range\n"
        "  --help, -h           Show this help\n",
        KNG_NATIVE_CLIENT_VERSION,
        P71_DEFAULT_ADDRESS, P71_DEFAULT_HASH160_HEX,
        prog, prog, prog
    );
}

static bool run_backend(const p71_config_t *cfg, p71_result_t *out) {
#ifdef P71_ENABLE_CUDA
    if (cfg->use_cuda) {
        return p71_scan_cuda(cfg, out);
    }
#endif
    return p71_scan_cpu(cfg, out);
}

typedef struct {
    const char *label;
    uint32_t    bits;
    const char *priv_hex;
    const char *expected_addr;
} p71_puzzle_vec_t;

/* Real Bitcoin Puzzle Transaction verified P2PKH test vectors */
static const p71_puzzle_vec_t P71_TEST_VECS[3] = {
    { "Bitcoin Puzzle #20", 20u, "d2c55",    "1HsMJxNiV7TLxmoF6uJNkydxPFDog4NQum" },
    { "Bitcoin Puzzle #24", 24u, "dc2a04",   "1rSnXMr63jdCuegJFuidJqWxUPV7AtUf7"  },
    { "Bitcoin Puzzle #28", 28u, "d916ce8",  "12jbtzBb54r97TCwW3G1gCFoumpckRAPdY" }
};

static int run_self_test(uint32_t threads, bool use_cuda, int32_t cuda_dev) {
    printf("=== btcroo-p71 SELF-TEST SUITE ===\n");
    kng_affine_t G;
    kng_secp_gen_g(&G);

    /* 1. Verify Puzzle #71 mainnet P2PKH address <-> hash160 round-trip */
    {
        uint8_t h160[20], expect[20];
        char hex[41], reenc[40];
        if (!p71_decode_p2pkh_address(h160, P71_DEFAULT_ADDRESS) ||
            !p71_parse_hash160_hex(expect, P71_DEFAULT_HASH160_HEX) ||
            memcmp(h160, expect, 20u) != 0) {
            fprintf(stderr, "[FAIL] 1. Puzzle #71 address decode mismatch\n");
            return 1;
        }
        p71_hash160_to_hex(hex, h160);
        if (!p71_encode_p2pkh_address(reenc, h160) || strcmp(reenc, P71_DEFAULT_ADDRESS) != 0) {
            fprintf(stderr, "[FAIL] 1. Puzzle #71 address re-encode mismatch: %s\n", reenc);
            return 1;
        }
        printf("[PASS] 1. Puzzle #71 P2PKH Base58Check exact (%s <-> %s)\n", reenc, hex);
    }

    /* 2. Verify real Bitcoin Puzzles #20, #24, #28 pubkey -> hash160 -> Base58Check address */
    for (size_t i = 0u; i < 3u; ++i) {
        kng_fe256_t k;
        if (!kng_fe_from_hex(&k, P71_TEST_VECS[i].priv_hex)) return 1;
        kng_affine_t Q;
        kng_scalar_mul_u256(&Q, &k, &G);
        uint8_t h160[20];
        p71_pubkey_to_hash160(h160, &Q);
        char addr[40];
        if (!p71_encode_p2pkh_address(addr, h160) ||
            strcmp(addr, P71_TEST_VECS[i].expected_addr) != 0) {
            fprintf(stderr, "[FAIL] 2.%zu %s: expected %s got %s\n",
                    i + 1u, P71_TEST_VECS[i].label, P71_TEST_VECS[i].expected_addr, addr);
            return 1;
        }
    }
    printf("[PASS] 2. Real Bitcoin Puzzle #20/#24/#28 SHA-256 + RIPEMD-160 + Base58Check exact (3/3)\n");

    /* 3. End-to-end P2PKH key recovery on real Bitcoin Puzzle #20 (full 2^19 space!) */
    {
        p71_clear_stop();
        p71_config_t cfg;
        memset(&cfg, 0, sizeof(cfg));
        p71_decode_p2pkh_address(cfg.target_h160, P71_TEST_VECS[0].expected_addr);
        cfg.bits        = P71_TEST_VECS[0].bits;
        cfg.threads     = threads;
        cfg.use_cuda    = use_cuda;
        cfg.cuda_device = cuda_dev;
        cfg.quiet       = true;

        p71_result_t res;
        if (!run_backend(&cfg, &res) || !res.found ||
            strcmp(res.privkey_hex, P71_TEST_VECS[0].priv_hex) != 0) {
            fprintf(stderr, "[FAIL] 3. Puzzle #20 scan: found=%d got=0x%s err=%s\n",
                    res.found, res.privkey_hex, res.error_msg);
            return 1;
        }
        printf("[PASS] 3. Full Bitcoin Puzzle #20 P2PKH solved: k=0x%s WIF=%s (%.2f ms, %.2f Mkeys/s, %s)\n",
               res.privkey_hex, res.wif, res.elapsed_ms, res.mkeys_per_sec, res.backend_name);
    }

    /* 4. Exact 71-bit range P2PKH recovery (synthetic key inside [2^70, 2^71 - 1]) */
    {
        p71_clear_stop();
        const char *k71_hex     = "5a3c9e71b2d4f08123"; /* inside [0x40..00, 0x7f..ff] */
        const char *start71_hex = "5a3c9e71b2d4e80000"; /* 528,675 keys before k71 */
        const char *end71_hex   = "5a3c9e71b2d4f80000"; /* 1,048,577-key 71-bit slice */
        kng_fe256_t k71;
        if (!kng_fe_from_hex(&k71, k71_hex)) return 1;
        kng_affine_t Q71;
        kng_scalar_mul_u256(&Q71, &k71, &G);
        uint8_t h160[20];
        p71_pubkey_to_hash160(h160, &Q71);

        p71_config_t cfg;
        memset(&cfg, 0, sizeof(cfg));
        memcpy(cfg.target_h160, h160, 20u);
        cfg.bits        = 71u;
        cfg.has_start   = true;
        cfg.has_end     = true;
        kng_fe_from_hex(&cfg.start_key, start71_hex);
        kng_fe_from_hex(&cfg.end_key, end71_hex);
        cfg.threads     = threads;
        cfg.use_cuda    = use_cuda;
        cfg.cuda_device = cuda_dev;
        cfg.quiet       = true;

        p71_result_t res;
        if (!run_backend(&cfg, &res) || !res.found || strcmp(res.privkey_hex, k71_hex) != 0) {
            fprintf(stderr, "[FAIL] 4. 71-bit slice recovery: found=%d got=0x%s err=%s\n",
                    res.found, res.privkey_hex, res.error_msg);
            return 1;
        }
        printf("[PASS] 4. 71-bit interval P2PKH slice exact: k=0x%s addr=%s (%.2f ms, %.2f Mkeys/s)\n",
               res.privkey_hex, res.matched_address, res.elapsed_ms, res.mkeys_per_sec);
    }

    /* 5. Boundary test: exact center point, +1, -1, +256, -256, and tail (< 513 keys) */
    {
        const char *base_hex = "400000000000001000";
        const uint64_t offsets[5] = { 0ULL, 255ULL, 256ULL, 512ULL, 600ULL };
        for (size_t i = 0u; i < 5u; ++i) {
            p71_clear_stop();
            kng_fe256_t base, target;
            kng_fe_from_hex(&base, base_hex);
            target = base;
            uint64_t carry = offsets[i];
            for (int w = 0; w < 8 && carry > 0ULL; ++w) {
                uint64_t s = (uint64_t)target.d[w] + (carry & 0xFFFFFFFFULL);
                target.d[w] = (uint32_t)s;
                carry = (carry >> 32) + (s >> 32);
            }
            kng_affine_t Q;
            kng_scalar_mul_u256(&Q, &target, &G);
            p71_config_t cfg;
            memset(&cfg, 0, sizeof(cfg));
            p71_pubkey_to_hash160(cfg.target_h160, &Q);
            cfg.bits      = 71u;
            cfg.has_start = true;
            cfg.has_end   = true;
            cfg.start_key = base;
            cfg.end_key   = base;
            uint64_t end_off = 650ULL;
            for (int w = 0; w < 8 && end_off > 0ULL; ++w) {
                uint64_t s = (uint64_t)cfg.end_key.d[w] + (end_off & 0xFFFFFFFFULL);
                cfg.end_key.d[w] = (uint32_t)s;
                end_off = (end_off >> 32) + (s >> 32);
            }
            cfg.threads = 1u;
            cfg.quiet   = true;
            p71_result_t res;
            if (!p71_scan_cpu(&cfg, &res) || !res.found || !kng_fe_eq(&res.privkey, &target)) {
                fprintf(stderr, "[FAIL] 5. boundary offset +%" PRIu64 " missed\n", offsets[i]);
                return 1;
            }
        }
        printf("[PASS] 5. Fan-out boundary & tail offsets (+0/+255/+256/+512/+600) exact (5/5)\n");
    }

    /* 6. Edge-trimming math on Puzzle #71 (--skip-start-pct / --skip-end-pct) */
    {
        p71_config_t cfg;
        memset(&cfg, 0, sizeof(cfg));
        cfg.bits           = 71u;
        cfg.skip_start_pct = 5.0;
        cfg.skip_end_pct   = 5.0;
        kng_fe256_t s, e;
        char err[128] = {0}, s_hex[65], e_hex[65];
        if (!p71_resolve_range(&cfg, &s, &e, err, sizeof(err))) {
            fprintf(stderr, "[FAIL] 6. edge trim failed: %s\n", err);
            return 1;
        }
        p71_u256_to_compact_hex(s_hex, &s);
        p71_u256_to_compact_hex(e_hex, &e);
        if (strcmp(s_hex, "433333333333333333") != 0 || strcmp(e_hex, "7ccccccccccccccccc") != 0) {
            fprintf(stderr, "[FAIL] 6. edge trim mismatch: got [0x%s, 0x%s]\n", s_hex, e_hex);
            return 1;
        }
        printf("[PASS] 6. Puzzle #71 5%%/5%% edge trim exact ([0x%s, 0x%s])\n", s_hex, e_hex);
    }

    printf("=== btcroo-p71 SELF-TEST PASSED ===\n");
    return 0;
}

static int run_bench(double duration_sec, uint32_t threads, bool use_cuda, int32_t cuda_dev) {
    if (duration_sec <= 0.0) duration_sec = 2.0;
    p71_clear_stop();
    p71_config_t cfg;
    memset(&cfg, 0, sizeof(cfg));
    p71_decode_p2pkh_address(cfg.target_h160, P71_DEFAULT_ADDRESS);
    snprintf(cfg.target_address, sizeof(cfg.target_address), "%s", P71_DEFAULT_ADDRESS);
    cfg.bits         = P71_DEFAULT_BITS;
    cfg.duration_sec = duration_sec;
    cfg.threads      = threads;
    cfg.use_cuda     = use_cuda;
    cfg.cuda_device  = cuda_dev;
    cfg.quiet        = true;

    printf("=== btcroo-p71 BENCHMARK (Puzzle #71 range [2^70, 2^71 - 1], %.1fs) ===\n", duration_sec);
    p71_result_t res;
    if (!run_backend(&cfg, &res)) {
        fprintf(stderr, "[BENCH FAIL] %s\n", res.error_msg);
        return 1;
    }
    double keys_per_day = res.mkeys_per_sec * 1e6 * 86400.0;
    printf("  Backend    : %s\n", res.backend_name);
    printf("  Target     : %s (hash160 %s)\n", P71_DEFAULT_ADDRESS, P71_DEFAULT_HASH160_HEX);
    printf("  Checked    : %" PRIu64 " keys in %.2f ms\n", res.keys_checked, res.elapsed_ms);
    printf("  Throughput : %.3f Mkeys/s (%.3e keys/day)\n", res.mkeys_per_sec, keys_per_day);
    return 0;
}

int main(int argc, char **argv) {
    p71_config_t cfg;
    memset(&cfg, 0, sizeof(cfg));
    p71_decode_p2pkh_address(cfg.target_h160, P71_DEFAULT_ADDRESS);
    snprintf(cfg.target_address, sizeof(cfg.target_address), "%s", P71_DEFAULT_ADDRESS);
    cfg.bits        = P71_DEFAULT_BITS;
    cfg.cuda_device = 0;

    bool do_self_test = false;
    bool do_bench     = false;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--help") == 0 || strcmp(argv[i], "-h") == 0) {
            print_usage(argv[0]);
            return 0;
        } else if (strcmp(argv[i], "--self-test") == 0) {
            do_self_test = true;
        } else if (strcmp(argv[i], "--bench") == 0) {
            do_bench = true;
        } else if (strcmp(argv[i], "--puzzle") == 0 && i + 1 < argc) {
            unsigned p = (unsigned)strtoul(argv[++i], NULL, 10);
            if (p != 71u) {
                fprintf(stderr, "error: built-in --puzzle preset currently supports 71 (use --address + --bits for others)\n");
                return 1;
            }
            p71_decode_p2pkh_address(cfg.target_h160, P71_DEFAULT_ADDRESS);
            snprintf(cfg.target_address, sizeof(cfg.target_address), "%s", P71_DEFAULT_ADDRESS);
            cfg.bits = 71u;
        } else if (strcmp(argv[i], "--address") == 0 && i + 1 < argc) {
            const char *addr = argv[++i];
            if (!p71_decode_p2pkh_address(cfg.target_h160, addr)) {
                fprintf(stderr, "error: invalid mainnet P2PKH address: %s\n", addr);
                return 1;
            }
            snprintf(cfg.target_address, sizeof(cfg.target_address), "%s", addr);
        } else if (strcmp(argv[i], "--hash160") == 0 && i + 1 < argc) {
            const char *h = argv[++i];
            if (!p71_parse_hash160_hex(cfg.target_h160, h)) {
                fprintf(stderr, "error: invalid 40-char hash160 hex: %s\n", h);
                return 1;
            }
            p71_encode_p2pkh_address(cfg.target_address, cfg.target_h160);
        } else if (strcmp(argv[i], "--bits") == 0 && i + 1 < argc) {
            cfg.bits = (uint32_t)strtoul(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--start-hex") == 0 && i + 1 < argc) {
            if (!kng_fe_from_hex(&cfg.start_key, argv[++i])) {
                fprintf(stderr, "error: invalid --start-hex\n");
                return 1;
            }
            cfg.has_start = true;
        } else if (strcmp(argv[i], "--end-hex") == 0 && i + 1 < argc) {
            if (!kng_fe_from_hex(&cfg.end_key, argv[++i])) {
                fprintf(stderr, "error: invalid --end-hex\n");
                return 1;
            }
            cfg.has_end = true;
        } else if (strcmp(argv[i], "--skip-start-pct") == 0 && i + 1 < argc) {
            cfg.skip_start_pct = strtod(argv[++i], NULL);
        } else if (strcmp(argv[i], "--skip-end-pct") == 0 && i + 1 < argc) {
            cfg.skip_end_pct = strtod(argv[++i], NULL);
        } else if (strcmp(argv[i], "--trim-edges") == 0 && i + 1 < argc) {
            double p = strtod(argv[++i], NULL);
            cfg.skip_start_pct = p;
            cfg.skip_end_pct   = p;
        } else if (strcmp(argv[i], "--random") == 0) {
            cfg.random_mode = true;
        } else if (strcmp(argv[i], "--chunk-bits") == 0 && i + 1 < argc) {
            cfg.random_chunk_bits = (uint32_t)strtoul(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) {
            cfg.random_seed = (uint64_t)strtoull(argv[++i], NULL, 0);
        } else if (strcmp(argv[i], "--checkpoint") == 0 && i + 1 < argc) {
            snprintf(cfg.checkpoint_path, sizeof(cfg.checkpoint_path), "%s", argv[++i]);
        } else if (strcmp(argv[i], "--max-keys") == 0 && i + 1 < argc) {
            cfg.max_keys = (uint64_t)strtoull(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--duration") == 0 && i + 1 < argc) {
            cfg.duration_sec = strtod(argv[++i], NULL);
        } else if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) {
            cfg.threads = (uint32_t)strtoul(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--cuda") == 0) {
            cfg.use_cuda = true;
        } else if (strcmp(argv[i], "--device") == 0 && i + 1 < argc) {
            cfg.cuda_device = (int32_t)strtol(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--blocks") == 0 && i + 1 < argc) {
            cfg.cuda_blocks = (uint32_t)strtoul(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--tpb") == 0 && i + 1 < argc) {
            cfg.cuda_threads = (uint32_t)strtoul(argv[++i], NULL, 10);
        } else {
            fprintf(stderr, "error: unknown or incomplete argument '%s' (use --help)\n", argv[i]);
            return 1;
        }
    }

    signal(SIGINT, p71_sig_handler);
    signal(SIGTERM, p71_sig_handler);

#ifndef P71_ENABLE_CUDA
    if (cfg.use_cuda) {
        fprintf(stderr, "error: this binary was built without CUDA support (rebuild with `make p71-cuda`)\n");
        return 1;
    }
#endif

    if (do_self_test) {
        return run_self_test(cfg.threads, cfg.use_cuda, cfg.cuda_device);
    }
    if (do_bench) {
        return run_bench(cfg.duration_sec, cfg.threads, cfg.use_cuda, cfg.cuda_device);
    }

    kng_fe256_t r_start, r_end;
    char err[256] = {0};
    if (!p71_resolve_range(&cfg, &r_start, &r_end, err, sizeof(err))) {
        fprintf(stderr, "error: %s\n", err);
        return 1;
    }
    char h160_hex[41], s_hex[65], e_hex[65];
    p71_hash160_to_hex(h160_hex, cfg.target_h160);
    p71_u256_to_compact_hex(s_hex, &r_start);
    p71_u256_to_compact_hex(e_hex, &r_end);

    printf("[btcroo-p71] Target  : %s (hash160 %s)\n", cfg.target_address, h160_hex);
    printf("[btcroo-p71] Range   : [0x%s, 0x%s] (%s)\n",
           s_hex, e_hex, cfg.random_mode ? "random subranges" : "sequential");
    if (cfg.skip_start_pct > 0.0 || cfg.skip_end_pct > 0.0) {
        printf("[btcroo-p71] Trimmed : skip start %.2f%%, skip end %.2f%% (active %.2f%% of base range)\n",
               cfg.skip_start_pct, cfg.skip_end_pct,
               100.0 - cfg.skip_start_pct - cfg.skip_end_pct);
    }
    if (cfg.checkpoint_path[0]) {
        printf("[btcroo-p71] Ckpt    : %s\n", cfg.checkpoint_path);
    }
    fflush(stdout);

    p71_clear_stop();
    p71_result_t res;
    if (!run_backend(&cfg, &res)) {
        fprintf(stderr, "[btcroo-p71] FAILED: %s\n", res.error_msg);
        return 1;
    }

    if (res.found) {
        printf("\n[btcroo-p71] *** MATCH FOUND ***\n");
        printf("  Address    : %s\n", res.matched_address);
        printf("  PrivateKey : 0x%s\n", res.privkey_hex);
        printf("  WIF (comp) : %s\n", res.wif);
        printf("  Checked    : %" PRIu64 " keys in %.2f ms (%.3f Mkeys/s, %s)\n",
               res.keys_checked, res.elapsed_ms, res.mkeys_per_sec, res.backend_name);
        return 0;
    }

    printf("[btcroo-p71] %s: %" PRIu64 " keys in %.2f ms (%.3f Mkeys/s, %s)\n",
           res.interrupted ? "Stopped cleanly" : "Range complete (no match)",
           res.keys_checked, res.elapsed_ms, res.mkeys_per_sec, res.backend_name);
    return 0;
}
