#if !defined(_WIN32) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif

#include "p71_engine.h"
#include "protocol.h"
#include "safety_watchdog.h"

#include <inttypes.h>
#include <signal.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#if !defined(_WIN32)
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

static void p71_persist_found_key(const char *path, const p71_result_t *res) {
    const char *out_path = (path && path[0]) ? path : "FOUND_PUZZLE71_KEY.txt";
    char rec[512];
    time_t now_t = time(NULL);
    int n = snprintf(rec, sizeof(rec),
                     "=== BTCROO PUZZLE #71 MATCH FOUND (ts=%lld) ===\n"
                     "Address    : %s\n"
                     "PrivateKey : 0x%s\n"
                     "WIF (comp) : %s\n"
                     "Backend    : %s\n"
                     "IMPORTANT  : DO NOT broadcast a standard P2PKH spend to the public mempool (71-bit pubkey snipers); use a private miner relay!\n\n",
                     (long long)now_t, res->matched_address, res->privkey_hex, res->wif, res->backend_name);
    if (n <= 0) return;
#if !defined(_WIN32)
    int fd = open(out_path, O_WRONLY | O_CREAT | O_APPEND, 0600);
    if (fd >= 0) {
        (void)fchmod(fd, 0600);
        size_t off = 0u, len = (size_t)n;
        while (off < len) {
            ssize_t w = write(fd, rec + off, len - off);
            if (w <= 0) break;
            off += (size_t)w;
        }
        (void)fsync(fd);
        (void)close(fd);
    }
#else
    FILE *fp = fopen(out_path, "ab");
    if (fp) {
        (void)fwrite(rec, 1u, (size_t)n, fp);
        (void)fflush(fp);
        (void)fclose(fp);
    }
#endif
}

static void p71_sig_handler(int sig) {
    (void)sig;
    p71_request_stop();
}

static void print_usage(const char *prog) {
    printf(
        "BTCroo Unified Solver — Puzzle #71 P2PKH Mode (v%s)\n"
        "  Symmetric P +- G_j Fan-Out + Warp/4-Way Batch Inv + LOP3/SIMD SHA-256 & RIPEMD-160\n\n"
        "Default Target (Bitcoin Puzzle #71):\n"
        "  Address : %s\n"
        "  Hash160 : %s\n"
        "  Range   : [0x400000000000000000, 0x7fffffffffffffffff] ([2^70, 2^71 - 1])\n\n"
        "Usage:\n"
        "  %s --puzzle 71 [options]\n"
        "  %s p71 --self-test [--threads <T>] [--cpu | --cuda]\n"
        "  %s p71 --bench [--duration <sec>] [--devices all | --device <id> | --cpu]\n\n"
        "Options:\n"
        "  --puzzle 71          Select Puzzle #71 P2PKH key-scanner mode\n"
        "  --address <addr>     Target mainnet P2PKH address (default: Puzzle #71)\n"
        "  --hash160 <40-hex>   Target 20-byte RIPEMD160(SHA256(pubkey)) hex\n"
        "  --bits <B>           Bit-width B in [4, 255] -> [2^(B-1), 2^B - 1] (default: 71)\n"
        "  --start-hex <H>      Inclusive 256-bit hex range start\n"
        "  --end-hex <H>        Inclusive 256-bit hex range end\n"
        "  --skip-start-pct <P> Skip first P%% of the range (e.g. 5 or 10)\n"
        "  --skip-end-pct <P>   Skip last P%% of the range (e.g. 5)\n"
        "  --trim-edges <P>     Shorthand for --skip-start-pct P --skip-end-pct P\n"
        "  --random             Randomly sample aligned subranges inside [start, end]\n"
        "  --middle-out         Start random jumps in interior band & expand outward over time\n"
        "  --min-radius-pct <R> Initial middle-out half-width %% (default: 10 = middle 20%%)\n"
        "  --max-radius-pct <R> Outer middle-out half-width %% (default: 45 = middle 90%%)\n"
        "  --expand-hours <H>   Hours to expand min -> max radius (default: 168 = 7 days)\n"
        "  --chunk-bits <K>     Random subrange size 2^K keys (default: 22 = 4.2M)\n"
        "  --seed <u64>         Optional deterministic PRNG seed for --random\n"
        "  --checkpoint <path>  Atomic sequential progress checkpoint file (save/resume)\n"
        "  --max-keys <N>       Stop after scanning at most N keys\n"
        "  --duration <sec>     Stop after <sec> seconds\n"
        "  --cpu                Force multi-threaded CPU backend\n"
        "  --threads <T>        CPU worker threads (default: auto-detect)\n"
        "  --cuda               Use CUDA GPU backend (auto-enabled when CUDA GPUs detected)\n"
        "  --cuda-engine <mode> CUDA kernel engine: auto (default) | asm | cuda (env KNG_CUDA_ENGINE)\n"
        "  --device <id>        Single CUDA GPU ordinal (default: 0)\n"
        "  --devices <spec>     Multi-GPU CUDA scan ('all' or comma-separated indices/names)\n"
        "  --blocks <B>         CUDA grid blocks override (0 = auto)\n"
        "  --tpb <T>            CUDA threads per block override (0 = auto)\n"
        "  --profile <name>     Thermal/duty safety profile: eco|balanced|high|rig\n"
        "  --i-accept-rig-mode  Required opt-in when using --profile rig (95%% duty / <=84C)\n"
        "  --out <path>         Durable 0600 key vault output file (default: FOUND_PUZZLE71_KEY.txt)\n"
        "  --self-test          Run crypto, address, WIF, P2PKH puzzle & boundary tests\n"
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

static int run_self_test(uint32_t threads, bool use_cuda, int32_t cuda_engine_mode, int32_t cuda_dev, const char *devs_spec) {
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
        cfg.threads          = threads;
        cfg.use_cuda         = use_cuda;
        cfg.cuda_engine_mode = cuda_engine_mode;
        cfg.cuda_device      = cuda_dev;
        if (devs_spec && devs_spec[0]) {
            snprintf(cfg.cuda_devices_spec, sizeof(cfg.cuda_devices_spec), "%s", devs_spec);
        }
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
        cfg.threads          = threads;
        cfg.use_cuda         = use_cuda;
        cfg.cuda_engine_mode = cuda_engine_mode;
        cfg.cuda_device      = cuda_dev;
        if (devs_spec && devs_spec[0]) {
            snprintf(cfg.cuda_devices_spec, sizeof(cfg.cuda_devices_spec), "%s", devs_spec);
        }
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

    /* 5. Boundary test: exact center point, small & large offsets, and tail (< batch keys) */
    {
        const char *base_hex = "400000000000001000";
        const uint64_t offsets[7] = { 0ULL, 7ULL, 8ULL, 16ULL, 255ULL, 512ULL, 600ULL };
        for (size_t i = 0u; i < 7u; ++i) {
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
            cfg.threads          = 1u;
            cfg.use_cuda         = use_cuda;
            cfg.cuda_engine_mode = cuda_engine_mode;
            cfg.cuda_device      = (cuda_dev >= 0) ? cuda_dev : 0;
            cfg.quiet       = true;
            p71_result_t res;
            if (!run_backend(&cfg, &res) || !res.found || !kng_fe_eq(&res.privkey, &target)) {
                fprintf(stderr, "[FAIL] 5. boundary offset +%" PRIu64 " missed (%s)\n",
                        offsets[i], res.error_msg);
                return 1;
            }
        }
        printf("[PASS] 5. Fan-out boundary & tail offsets (+0/+7/+8/+16/+255/+512/+600) exact (7/7)\n");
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

    /* 7. Middle-out expanding radius math on Puzzle #71 (10% -> 45% over 168h) */
    {
        p71_config_t cfg;
        memset(&cfg, 0, sizeof(cfg));
        cfg.bits            = 71u;
        cfg.middle_out_mode = true;
        cfg.random_mode     = true;
        cfg.min_radius_pct  = 10.0;
        cfg.max_radius_pct  = 45.0;
        cfg.expand_hours    = 168.0;
        kng_fe256_t os, oe, lo0, hi0, lo1, hi1;
        char err[128] = {0}, l0[65], h0[65], l1[65], h1[65];
        double r0 = 0.0, r1 = 0.0;
        if (!p71_resolve_range(&cfg, &os, &oe, err, sizeof(err)) ||
            !p71_middle_out_window(&cfg, &os, &oe, 0.0, &lo0, &hi0, &r0) ||
            !p71_middle_out_window(&cfg, &os, &oe, 168.0 * 3600.0, &lo1, &hi1, &r1)) {
            fprintf(stderr, "[FAIL] 7. middle-out window failed: %s\n", err);
            return 1;
        }
        p71_u256_to_compact_hex(l0, &lo0);
        p71_u256_to_compact_hex(h0, &hi0);
        p71_u256_to_compact_hex(l1, &lo1);
        p71_u256_to_compact_hex(h1, &hi1);
        if (r0 < 9.99 || r0 > 10.01 || r1 < 44.99 || r1 > 45.01 ||
            strncmp(l0, "599999", 6) != 0 || strncmp(h0, "666666", 6) != 0 ||
            strcmp(l1, "433333333333333333") != 0 || strcmp(h1, "7ccccccccccccccccc") != 0) {
            fprintf(stderr, "[FAIL] 7. middle-out mismatch: t=0 [0x%s, 0x%s] (r=%.2f%%), t=168h [0x%s, 0x%s] (r=%.2f%%)\n",
                    l0, h0, r0, l1, h1, r1);
            return 1;
        }
        printf("[PASS] 7. Middle-out expanding radius exact (t=0 [0x%s, 0x%s] -> t=168h [0x%s, 0x%s])\n",
               l0, h0, l1, h1);
    }

    printf("=== btcroo-p71 SELF-TEST PASSED ===\n");
    return 0;
}

static int run_bench(double duration_sec, uint32_t threads, bool use_cuda, int32_t cuda_engine_mode, int32_t cuda_dev, const char *devs_spec) {
    if (duration_sec <= 0.0) duration_sec = 2.0;
    p71_clear_stop();
    p71_config_t cfg;
    memset(&cfg, 0, sizeof(cfg));
    p71_decode_p2pkh_address(cfg.target_h160, P71_DEFAULT_ADDRESS);
    snprintf(cfg.target_address, sizeof(cfg.target_address), "%s", P71_DEFAULT_ADDRESS);
    cfg.bits             = P71_DEFAULT_BITS;
    cfg.duration_sec     = duration_sec;
    cfg.threads          = threads;
    cfg.use_cuda         = use_cuda;
    cfg.cuda_engine_mode = cuda_engine_mode;
    cfg.cuda_device      = cuda_dev;
    if (devs_spec && devs_spec[0]) {
        snprintf(cfg.cuda_devices_spec, sizeof(cfg.cuda_devices_spec), "%s", devs_spec);
    }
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

int p71_cli_run(int argc, char **argv) {
    p71_config_t cfg;
    memset(&cfg, 0, sizeof(cfg));
    p71_decode_p2pkh_address(cfg.target_h160, P71_DEFAULT_ADDRESS);
    snprintf(cfg.target_address, sizeof(cfg.target_address), "%s", P71_DEFAULT_ADDRESS);
    snprintf(cfg.found_path, sizeof(cfg.found_path), "%s", "FOUND_PUZZLE71_KEY.txt");
    cfg.bits        = P71_DEFAULT_BITS;
    cfg.cuda_device = 0;

    bool do_self_test = false;
    bool do_bench     = false;
    bool force_cpu    = false;
    bool force_cuda   = false;

    int start_i = 1;
    if (argc > 1 && (strcmp(argv[1], "p71") == 0 || strcmp(argv[1], "puzzle71") == 0)) {
        start_i = 2;
    }

    for (int i = start_i; i < argc; ++i) {
        if (strcmp(argv[i], "--help") == 0 || strcmp(argv[i], "-h") == 0) {
            print_usage(argv[0]);
            return 0;
        } else if (strcmp(argv[i], "-V") == 0 || strcmp(argv[i], "--version") == 0) {
            printf("btcroo-native v%s\n", KNG_NATIVE_CLIENT_VERSION);
            return 0;
        } else if (strcmp(argv[i], "--self-test") == 0 || strcmp(argv[i], "--selftest") == 0) {
            do_self_test = true;
        } else if (strcmp(argv[i], "--bench") == 0) {
            do_bench = true;
            if (i + 1 < argc && argv[i + 1][0] != '-') {
                cfg.duration_sec = strtod(argv[++i], NULL);
            }
        } else if (strcmp(argv[i], "--offline-bench") == 0) {
            do_bench = true;
            if (i + 1 < argc && argv[i + 1][0] != '-') {
                cfg.duration_sec = strtod(argv[++i], NULL);
            }
        } else if (strcmp(argv[i], "--puzzle") == 0 && i + 1 < argc) {
            unsigned p = (unsigned)strtoul(argv[++i], NULL, 10);
            if (p != 71u) {
                fprintf(stderr, "error: Puzzle #71 engine expected --puzzle 71 (use --address + --bits for custom P2PKH ranges)\n");
                return 1;
            }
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
        } else if (strcmp(argv[i], "--middle-out") == 0) {
            cfg.middle_out_mode = true;
            cfg.random_mode     = true;
        } else if (strcmp(argv[i], "--min-radius-pct") == 0 && i + 1 < argc) {
            cfg.min_radius_pct  = strtod(argv[++i], NULL);
            cfg.middle_out_mode = true;
            cfg.random_mode     = true;
        } else if (strcmp(argv[i], "--max-radius-pct") == 0 && i + 1 < argc) {
            cfg.max_radius_pct  = strtod(argv[++i], NULL);
            cfg.middle_out_mode = true;
            cfg.random_mode     = true;
        } else if (strcmp(argv[i], "--expand-hours") == 0 && i + 1 < argc) {
            cfg.expand_hours    = strtod(argv[++i], NULL);
            cfg.middle_out_mode = true;
            cfg.random_mode     = true;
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
        } else if (strcmp(argv[i], "--cpu") == 0) {
            force_cpu = true;
        } else if (strcmp(argv[i], "--backend") == 0 && i + 1 < argc) {
            const char *b = argv[++i];
            if (strcmp(b, "cpu") == 0) force_cpu = true;
            else if (strcmp(b, "cuda") == 0) force_cuda = true;
            else {
                fprintf(stderr, "error: unsupported P71 --backend '%s' (expected cuda|cpu)\n", b);
                return 1;
            }
        } else if (strcmp(argv[i], "--cuda") == 0) {
            force_cuda = true;
        } else if (strcmp(argv[i], "--cuda-engine") == 0 && i + 1 < argc) {
            const char *eng = argv[++i];
            if (strcmp(eng, "auto") == 0) cfg.cuda_engine_mode = 0;
            else if (strcmp(eng, "asm") == 0) cfg.cuda_engine_mode = 1;
            else if (strcmp(eng, "cuda") == 0) cfg.cuda_engine_mode = 2;
            else {
                fprintf(stderr, "error: unsupported --cuda-engine '%s' (expected auto|asm|cuda)\n", eng);
                return 1;
            }
        } else if (strcmp(argv[i], "--device") == 0 && i + 1 < argc) {
            cfg.cuda_device = (int32_t)strtol(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--device-name") == 0 && i + 1 < argc) {
            cfg.cuda_device = -1;
            snprintf(cfg.cuda_devices_spec, sizeof(cfg.cuda_devices_spec), "%s", argv[++i]);
        } else if (strcmp(argv[i], "--devices") == 0 && i + 1 < argc) {
            cfg.cuda_device = -1;
            snprintf(cfg.cuda_devices_spec, sizeof(cfg.cuda_devices_spec), "%s", argv[++i]);
        } else if (strcmp(argv[i], "--blocks") == 0 && i + 1 < argc) {
            cfg.cuda_blocks = (uint32_t)strtoul(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--tpb") == 0 && i + 1 < argc) {
            cfg.cuda_threads = (uint32_t)strtoul(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--profile") == 0 && i + 1 < argc) {
            snprintf(cfg.profile_name, sizeof(cfg.profile_name), "%s", argv[++i]);
        } else if (strcmp(argv[i], "--i-accept-rig-mode") == 0) {
            cfg.accept_rig_mode = true;
        } else if ((strcmp(argv[i], "--out") == 0 || strcmp(argv[i], "--found-file") == 0) && i + 1 < argc) {
            snprintf(cfg.found_path, sizeof(cfg.found_path), "%s", argv[++i]);
        } else {
            fprintf(stderr, "error: unknown or incomplete argument '%s' (use --puzzle 71 --help)\n", argv[i]);
            return 1;
        }
    }

    signal(SIGINT, p71_sig_handler);
    signal(SIGTERM, p71_sig_handler);

    if (force_cpu && force_cuda) {
        fprintf(stderr, "error: cannot specify both --cpu and --cuda\n");
        return 1;
    }

#ifdef P71_ENABLE_CUDA
    if (force_cpu) {
        cfg.use_cuda = false;
    } else if (force_cuda) {
        cfg.use_cuda = true;
    } else {
        cfg.use_cuda = (p71_cuda_device_count() > 0);
    }
#else
    if (force_cuda) {
        fprintf(stderr, "error: this binary was built without CUDA support (rebuild with `make cuda`)\n");
        return 1;
    }
    cfg.use_cuda = false;
#endif

    if (cfg.profile_name[0]) {
        kng_safety_profile_t prof;
        if (!kng_safety_profile_by_name(cfg.profile_name, &prof)) {
            fprintf(stderr, "error: invalid --profile '%s' (expected eco|balanced|high|rig)\n", cfg.profile_name);
            return 1;
        }
        if (prof.id == KNG_PROFILE_RIG && !cfg.accept_rig_mode) {
            fprintf(stderr, "error: '--profile rig' requires explicit '--i-accept-rig-mode'\n");
            return 1;
        }
    }

    if (do_self_test) {
        return run_self_test(cfg.threads, cfg.use_cuda, cfg.cuda_engine_mode, cfg.cuda_device, cfg.cuda_devices_spec);
    }
    if (do_bench) {
        return run_bench(cfg.duration_sec, cfg.threads, cfg.use_cuda, cfg.cuda_engine_mode, cfg.cuda_device, cfg.cuda_devices_spec);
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
           s_hex, e_hex,
           cfg.middle_out_mode ? "middle-out expanding random" :
           (cfg.random_mode ? "random subranges" : "sequential"));
    if (cfg.middle_out_mode) {
        kng_fe256_t init_lo, init_hi;
        double r_init = 0.0, r_end_pct = 0.0;
        kng_fe256_t fin_lo, fin_hi;
        p71_middle_out_window(&cfg, &r_start, &r_end, 0.0, &init_lo, &init_hi, &r_init);
        double exp_h = (cfg.expand_hours > 0.0) ? cfg.expand_hours : 168.0;
        p71_middle_out_window(&cfg, &r_start, &r_end, exp_h * 3600.0, &fin_lo, &fin_hi, &r_end_pct);
        char il_hex[65], ih_hex[65];
        p71_u256_to_compact_hex(il_hex, &init_lo);
        p71_u256_to_compact_hex(ih_hex, &init_hi);
        printf("[btcroo-p71] Mid-Out : radius %.1f%% -> %.1f%% over %.1fh | initial [0x%s, 0x%s]\n",
               r_init, r_end_pct, exp_h, il_hex, ih_hex);
    }
    if (cfg.skip_start_pct > 0.0 || cfg.skip_end_pct > 0.0) {
        printf("[btcroo-p71] Trimmed : skip start %.2f%%, skip end %.2f%% (active %.2f%% of base range)\n",
               cfg.skip_start_pct, cfg.skip_end_pct,
               100.0 - cfg.skip_start_pct - cfg.skip_end_pct);
    }
    if (cfg.checkpoint_path[0]) {
        printf("[btcroo-p71] Ckpt    : %s\n", cfg.checkpoint_path);
    }
    printf("[btcroo-p71] VaultOut: %s (0600 + fsync)\n", cfg.found_path);
    fflush(stdout);

    p71_clear_stop();
    p71_result_t res;
    if (!run_backend(&cfg, &res)) {
        fprintf(stderr, "[btcroo-p71] FAILED: %s\n", res.error_msg);
        return 1;
    }

    if (res.found) {
        p71_persist_found_key(cfg.found_path, &res);
        printf("\n[btcroo-p71] *** MATCH FOUND (saved to %s) ***\n", cfg.found_path);
        printf("  Address    : %s\n", res.matched_address);
        printf("  PrivateKey : 0x%s\n", res.privkey_hex);
        printf("  WIF (comp) : %s\n", res.wif);
        printf("  Checked    : %" PRIu64 " keys in %.2f ms (%.3f Mkeys/s, %s)\n",
               res.keys_checked, res.elapsed_ms, res.mkeys_per_sec, res.backend_name);
        fflush(stdout);
        return 0;
    }

    printf("[btcroo-p71] %s: %" PRIu64 " keys in %.2f ms (%.3f Mkeys/s, %s)\n",
           res.interrupted ? "Stopped cleanly" : "Range complete (no match)",
           res.keys_checked, res.elapsed_ms, res.mkeys_per_sec, res.backend_name);
    fflush(stdout);
    return 0;
}

#ifdef P71_STANDALONE_MAIN
#if !defined(_WIN32) && defined(P71_ENABLE_CUDA)
__attribute__((constructor(101)))
static void p71_enable_lazy_cuda_module_loading(void) {
    (void)setenv("CUDA_MODULE_LOADING", "LAZY", 0);
}
#endif

int main(int argc, char **argv) {
#if !defined(_WIN32) && defined(P71_ENABLE_CUDA)
    (void)setenv("CUDA_MODULE_LOADING", "LAZY", 0);
#endif
    return p71_cli_run(argc, argv);
}
#endif
