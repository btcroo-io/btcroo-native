#if !defined(_WIN32) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif

#include "glv6_engine.h"
#include "p71_engine.h"
#include "protocol.h"

#include <ctype.h>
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

/* ============================================================================
 * Durable 0600 fsync Key Persistence & Signal Handling
 * ============================================================================ */

static void glv6_persist_found_key(const char *path, const glv6_config_t *cfg, const glv6_result_t *res) {
    const char *out_path = (path && path[0]) ? path : "FOUND_GLV6_KEY.txt";
    char rec[1024];
    time_t now_t = time(NULL);
    int n = snprintf(
        rec, sizeof(rec),
        "=== BTCROO GLV-6 (mu_6) ECDLP KEY FOUND (ts=%lld) ===\n"
        "PubKey     : %s\n"
        "P2PKH Addr : %s\n"
        "PrivateKey : 0x%s\n"
        "WIF (comp) : %s\n"
        "Backend    : %s\n"
        "Steps      : %" PRIu64 " (%.2f ms, %.3f Mops/s)\n\n",
        (long long)now_t,
        cfg->target_pubkey_hex,
        res->p2pkh_address,
        res->privkey_hex,
        res->wif,
        res->backend_name,
        res->steps_done,
        res->elapsed_ms,
        res->mops_per_sec
    );
    if (n <= 0) return;
    size_t len = (size_t)n;
    if (len >= sizeof(rec)) len = sizeof(rec) - 1u;

#if !defined(_WIN32)
    int fd = open(out_path, O_WRONLY | O_CREAT | O_APPEND, 0600);
    if (fd >= 0) {
        (void)fchmod(fd, 0600);
        size_t off = 0u;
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
        (void)fwrite(rec, 1u, len, fp);
        (void)fflush(fp);
        (void)fclose(fp);
    }
#endif
}

static void glv6_sig_handler(int sig) {
    (void)sig;
    glv6_request_stop();
}

static bool glv6_str_eq_ci(const char *a, const char *b) {
    if (!a || !b) return false;
    while (*a && *b) {
        if (tolower((unsigned char)*a) != tolower((unsigned char)*b)) return false;
        a++; b++;
    }
    return *a == '\0' && *b == '\0';
}

static bool glv6_valid_profile_name(const char *name, bool *is_rig_out) {
    if (!name || !name[0]) return false;
    if (is_rig_out) *is_rig_out = glv6_str_eq_ci(name, "rig");
    return glv6_str_eq_ci(name, "eco") ||
           glv6_str_eq_ci(name, "balanced") ||
           glv6_str_eq_ci(name, "high") ||
           glv6_str_eq_ci(name, "rig");
}

static void print_usage(const char *prog) {
    printf(
        "BTCroo Unified Solver — Full-Curve 256-Bit Covariant GLV-6 (mu_6) ECDLP Mode (v%s)\n"
        "  Covariant phi^{a*}-Rotated 48-Jump Walk + Multi-Root Tree-Batched Implicit-y (5.828 M-eq/step)\n\n"
        "Usage:\n"
        "  %s glv6 --pubkey <66/130-hex> [options]\n"
        "  %s ecdlp --pubkey <66/130-hex> [--eisenstein-bits <16..64>] [options]\n"
        "  %s --puzzle 256 --pubkey <66/130-hex> [options]\n"
        "  %s glv6 --self-test [--threads <T>] [--cpu | --cuda]\n"
        "  %s glv6 --bench [--duration <sec>] [--threads <T>] [--cpu | --cuda]\n\n"
        "Options:\n"
        "  --glv6 / --puzzle 256     Select Covariant GLV-6 256-bit ECDLP mode\n"
        "  --pubkey <hex>            Target secp256k1 pubkey (02/03 66-hex or 04 130-hex, twist-safe)\n"
        "  --eisenstein-bits <B>     Optional 2D Z[zeta_3] Eisenstein disk norm <= 2^B (B in [16..64];\n"
        "                            0 = unrestricted full 256-bit Pollard-rho, default: 0)\n"
        "  --challenge-bits <B>      Alias for --eisenstein-bits\n"
        "  --dp-bits <D>             Distinguished-point trailing zero bits (0 = auto, else 1..24)\n"
        "  --max-steps <N>           Stop after at most N steps\n"
        "  --duration <sec>          Stop after <sec> seconds\n"
        "  --seed <u64>              Optional deterministic PRNG seed (0 = OS CSPRNG)\n"
        "  --cpu                     Force multi-threaded CPU backend\n"
        "  --threads <T>             CPU worker threads (default: auto-detect)\n"
        "  --cuda                    Use CUDA GPU backend (auto-enabled when CUDA GPUs detected)\n"
        "  --device <id>             Single CUDA GPU ordinal (default: 0)\n"
        "  --devices <spec>          Multi-GPU CUDA scan ('all' or comma-separated indices/names)\n"
        "  --blocks <B>              CUDA grid blocks override (0 = auto)\n"
        "  --tpb <T>                 CUDA threads per block override (0 = auto)\n"
        "  --profile <name>          Thermal/duty safety profile: eco|balanced|high|rig\n"
        "  --i-accept-rig-mode       Required opt-in when using --profile rig\n"
        "  --out <path>              Durable 0600 key vault output file (default: FOUND_GLV6_KEY.txt)\n"
        "  --self-test               Run twist-rejection, 30k-argmin, 6-coset & implicit-y tests\n"
        "  --bench                   Benchmark sustained Mops/s and M-equiv/step on full 256-bit curve\n"
        "  --quiet, -q               Suppress progress header\n"
        "  --help, -h                Show this help\n",
        KNG_NATIVE_CLIENT_VERSION,
        prog, prog, prog, prog, prog
    );
}

static bool run_backend(const glv6_config_t *cfg, glv6_result_t *out) {
#ifdef KNG_ENABLE_CUDA
    if (cfg->use_cuda) {
        return glv6_solve_cuda(cfg, out);
    }
#endif
    return glv6_solve_cpu(cfg, out);
}

/* ============================================================================
 * Self-Test Helpers (Modular Square Root mod p, Twist Point Builder, Hex Encode)
 * ============================================================================ */

static void glv6_test_fe_sqrt(kng_fe256_t *r, const kng_fe256_t *a) {
    /* secp256k1 p === 3 (mod 4) => sqrt(a) = a^((p + 1) / 4) mod p */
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

static bool glv6_find_twist_point(kng_fe256_t *x_out, kng_fe256_t *y_out, uint32_t b_const) {
    kng_fe256_t b_fe;
    kng_fe_zero(&b_fe);
    b_fe.d[0] = b_const;
    for (uint32_t x_val = 1u; x_val < 512u; ++x_val) {
        kng_fe256_t x, x2, x3, rhs, y, y2;
        kng_fe_zero(&x);
        x.d[0] = x_val;
        kng_fe_sqr(&x2, &x);
        kng_fe_mul(&x3, &x2, &x);
        kng_fe_add(&rhs, &x3, &b_fe);
        glv6_test_fe_sqrt(&y, &rhs);
        kng_fe_sqr(&y2, &y);
        if (kng_fe_eq(&y2, &rhs)) {
            *x_out = x;
            *y_out = y;
            return true;
        }
    }
    return false;
}

static bool glv6_find_non_qr_x(kng_fe256_t *x_out) {
    kng_fe256_t seven;
    kng_fe_zero(&seven);
    seven.d[0] = 7u;
    for (uint32_t x_val = 1u; x_val < 512u; ++x_val) {
        kng_fe256_t x, x2, x3, rhs, y, y2;
        kng_fe_zero(&x);
        x.d[0] = x_val;
        kng_fe_sqr(&x2, &x);
        kng_fe_mul(&x3, &x2, &x);
        kng_fe_add(&rhs, &x3, &seven);
        glv6_test_fe_sqrt(&y, &rhs);
        kng_fe_sqr(&y2, &y);
        if (!kng_fe_eq(&y2, &rhs)) {
            *x_out = x;
            return true;
        }
    }
    return false;
}

static void glv6_encode_compressed_hex(char out67[67], const kng_affine_t *pt) {
    char xhex[65];
    glv6_fe_to_fixed64_hex(xhex, &pt->x);
    out67[0] = '0';
    out67[1] = (pt->y.d[0] & 1u) ? '3' : '2';
    memcpy(out67 + 2, xhex, 65u);
}

static void glv6_encode_uncompressed_hex(char out131[131], const kng_fe256_t *x, const kng_fe256_t *y) {
    char xhex[65], yhex[65];
    glv6_fe_to_fixed64_hex(xhex, x);
    glv6_fe_to_fixed64_hex(yhex, y);
    out131[0] = '0';
    out131[1] = '4';
    memcpy(out131 + 2, xhex, 64u);
    memcpy(out131 + 66, yhex, 65u);
}

static uint64_t glv6_test_mix64(uint64_t *st) {
    uint64_t z = (*st += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static void glv6_sc_from_i64(kng_fe256_t *out, int64_t v) {
    kng_fe_zero(out);
    if (v >= 0) {
        uint64_t uv = (uint64_t)v;
        out->d[0] = (uint32_t)uv;
        out->d[1] = (uint32_t)(uv >> 32);
    } else {
        uint64_t mag = (uint64_t)(-(v + 1)) + 1ULL;
        kng_fe256_t pos;
        kng_fe_zero(&pos);
        pos.d[0] = (uint32_t)mag;
        pos.d[1] = (uint32_t)(mag >> 32);
        glv6_sc256_neg(out, &pos);
    }
}

static void glv6_sc_mul_ref(kng_fe256_t *r, const kng_fe256_t *a, const kng_fe256_t *b) {
    kng_fe256_t acc, cur = *a;
    kng_fe_zero(&acc);
    for (int w = 0; w < 8; ++w) {
        uint32_t word = b->d[w];
        for (int bit = 0; bit < 32; ++bit) {
            if ((word >> bit) & 1u) {
                glv6_sc256_add(&acc, &acc, &cur);
            }
            glv6_sc256_add(&cur, &cur, &cur);
        }
    }
    *r = acc;
}

static int run_self_test(uint32_t threads, bool use_cuda, int32_t cuda_dev, const char *devs_spec) {
    printf("=== btcroo-glv6 SELF-TEST SUITE ===\n");
    kng_affine_t G;
    kng_secp_gen_g(&G);

    kng_fe256_t beta1, beta2, lam1, lam2, secp_n, secp_p;
    glv6_get_beta(&beta1, &beta2);
    glv6_get_lambda(&lam1, &lam2);
    glv6_get_secp_n(&secp_n);
    kng_fe_from_hex(&secp_p, "FFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEFFFFFC2F");

    /* 1. Verify GLV endomorphism constants & 256-bit scalar arithmetic mod SECP_N */
    {
        kng_fe256_t one, zero, b_sq, b_sum, l_sq, l_sum;
        kng_fe_one(&one);
        kng_fe_zero(&zero);
        kng_fe_mul(&b_sq, &beta1, &beta1);
        kng_fe_add(&b_sum, &b_sq, &beta1);
        kng_fe_add(&b_sum, &b_sum, &one);
        if (!kng_fe_eq(&b_sq, &beta2) || !kng_fe_eq(&b_sum, &zero)) {
            fprintf(stderr, "[FAIL] 1. SECP_BETA cubic unity relation failed\n");
            return 1;
        }

        glv6_sc256_mul(&l_sq, &lam1, &lam1);
        glv6_sc256_add(&l_sum, &l_sq, &lam1);
        glv6_sc256_add(&l_sum, &l_sum, &one);
        if (!kng_fe_eq(&l_sq, &lam2) || !kng_fe_eq(&l_sum, &zero)) {
            fprintf(stderr, "[FAIL] 1. SECP_LAMBDA cubic unity relation failed\n");
            return 1;
        }

        kng_affine_t lamG, phiG;
        kng_scalar_mul_u256(&lamG, &lam1, &G);
        kng_fe_mul(&phiG.x, &beta1, &G.x);
        phiG.y   = G.y;
        phiG.inf = 0u;
        if (!kng_fe_eq(&lamG.x, &phiG.x) || !kng_fe_eq(&lamG.y, &phiG.y)) {
            fprintf(stderr, "[FAIL] 1. (beta*Gx, Gy) != [lambda]G\n");
            return 1;
        }

        kng_fe256_t zinv;
        if (glv6_sc256_inv(&zinv, &zero)) {
            fprintf(stderr, "[FAIL] 1. glv6_sc256_inv(0) must return false\n");
            return 1;
        }
        uint64_t st = 0x1122334455667788ULL;
        for (int i = 0; i < 100; ++i) {
            kng_fe256_t a, b, prod_fast, prod_ref, inv_a, chk;
            for (int w = 0; w < 8; ++w) {
                a.d[w] = (uint32_t)glv6_test_mix64(&st);
                b.d[w] = (uint32_t)glv6_test_mix64(&st);
            }
            if (kng_fe_cmp(&a, &secp_n) >= 0) a.d[7] &= 0x7FFFFFFFu;
            if (kng_fe_cmp(&b, &secp_n) >= 0) b.d[7] &= 0x7FFFFFFFu;
            if (i == 0) {
                a = secp_n;
                a.d[0] -= 1u; /* SECP_N - 1 */
                b = lam1;
            }
            glv6_sc256_mul(&prod_fast, &a, &b);
            glv6_sc_mul_ref(&prod_ref, &a, &b);
            if (!kng_fe_eq(&prod_fast, &prod_ref)) {
                fprintf(stderr, "[FAIL] 1. sc256_mul mismatch vs reference at i=%d\n", i);
                return 1;
            }
            if (!kng_fe_is_zero(&a)) {
                if (!glv6_sc256_inv(&inv_a, &a)) {
                    fprintf(stderr, "[FAIL] 1. sc256_inv returned false for nonzero\n");
                    return 1;
                }
                glv6_sc256_mul(&chk, &a, &inv_a);
                if (!kng_fe_eq(&chk, &one)) {
                    fprintf(stderr, "[FAIL] 1. a * inv(a) != 1 mod n at i=%d\n", i);
                    return 1;
                }
            }
            kng_fe256_t s_ab, s_back;
            glv6_sc256_add(&s_ab, &a, &b);
            glv6_sc256_sub(&s_back, &s_ab, &b);
            if (!kng_fe_eq(&s_back, &a)) {
                fprintf(stderr, "[FAIL] 1. (a + b) - b != a mod n\n");
                return 1;
            }
        }
        char hex1[65];
        glv6_fe_to_fixed64_hex(hex1, &one);
        if (strlen(hex1) != 64u || strcmp(hex1 + 60, "0001") != 0 || hex1[0] != '0') {
            fprintf(stderr, "[FAIL] 1. glv6_fe_to_fixed64_hex invalid: %s\n", hex1);
            return 1;
        }
        printf("[PASS] 1. GLV Constants (beta*Gx, Gy)==[lambda]G & 256-bit mod-N scalar algebra (100/100)\n");
    }

    /* 2. Twist & malformed pubkey rejection */
    {
        kng_fe256_t tx, ty;
        char hex131[131], hex67[67], hex_px[133];
        kng_affine_t parsed;

        /* 133-bit sextic twist y^2 = x^3 + 21 */
        if (!glv6_find_twist_point(&tx, &ty, 21u)) {
            fprintf(stderr, "[FAIL] 2. Could not construct sextic twist point\n");
            return 1;
        }
        glv6_encode_uncompressed_hex(hex131, &tx, &ty);
        if (glv6_parse_pubkey_strict(&parsed, hex131)) {
            fprintf(stderr, "[FAIL] 2. Accepted sextic twist y^2 = x^3 + 21 point!\n");
            return 1;
        }

        /* 135-bit cubic twist y^2 = x^3 + 567 */
        if (!glv6_find_twist_point(&tx, &ty, 567u)) {
            fprintf(stderr, "[FAIL] 2. Could not construct cubic twist point\n");
            return 1;
        }
        glv6_encode_uncompressed_hex(hex131, &tx, &ty);
        if (glv6_parse_pubkey_strict(&parsed, hex131)) {
            fprintf(stderr, "[FAIL] 2. Accepted cubic twist y^2 = x^3 + 567 point!\n");
            return 1;
        }

        /* Quadratic twist non-residue x */
        if (!glv6_find_non_qr_x(&tx)) {
            fprintf(stderr, "[FAIL] 2. Could not find quadratic non-residue x\n");
            return 1;
        }
        char xh[65];
        glv6_fe_to_fixed64_hex(xh, &tx);
        snprintf(hex67, sizeof(hex67), "02%s", xh);
        if (glv6_parse_pubkey_strict(&parsed, hex67)) {
            fprintf(stderr, "[FAIL] 2. Accepted quadratic twist compressed pubkey!\n");
            return 1;
        }

        /* x >= SECP_P */
        glv6_encode_uncompressed_hex(hex131, &secp_p, &G.y);
        if (glv6_parse_pubkey_strict(&parsed, hex131)) {
            fprintf(stderr, "[FAIL] 2. Accepted uncompressed pubkey with x == SECP_P!\n");
            return 1;
        }
        glv6_fe_to_fixed64_hex(xh, &secp_p);
        snprintf(hex67, sizeof(hex67), "02%s", xh);
        if (glv6_parse_pubkey_strict(&parsed, hex67)) {
            fprintf(stderr, "[FAIL] 2. Accepted compressed pubkey with x == SECP_P!\n");
            return 1;
        }

        /* Infinity / malformed strings */
        if (glv6_parse_pubkey_strict(&parsed, "000000000000000000000000000000000000000000000000000000000000000000") ||
            glv6_parse_pubkey_strict(&parsed, "0579be667ef9dcbbac55a06295ce870b07029bfcdb2dce28d959f2815b16f81798")) {
            fprintf(stderr, "[FAIL] 2. Accepted invalid prefix pubkey!\n");
            return 1;
        }

        /* Valid compressed & uncompressed G with and without 0x/0X */
        glv6_encode_compressed_hex(hex67, &G);
        snprintf(hex_px, sizeof(hex_px), "0x%s", hex67);
        if (!glv6_parse_pubkey_strict(&parsed, hex_px) ||
            !kng_fe_eq(&parsed.x, &G.x) || !kng_fe_eq(&parsed.y, &G.y)) {
            fprintf(stderr, "[FAIL] 2. Rejected valid compressed G!\n");
            return 1;
        }
        glv6_encode_uncompressed_hex(hex131, &G.x, &G.y);
        snprintf(hex_px, sizeof(hex_px), "0X%s", hex131);
        if (!glv6_parse_pubkey_strict(&parsed, hex_px) ||
            !kng_fe_eq(&parsed.x, &G.x) || !kng_fe_eq(&parsed.y, &G.y)) {
            fprintf(stderr, "[FAIL] 2. Rejected valid uncompressed G!\n");
            return 1;
        }
        printf("[PASS] 2. Strict Twist-Safe Pubkey Parser (rejected y^2=x^3+21, y^2=x^3+567, quad-twist, x>=p; accepted 02/03/04)\n");
    }

    /* 3. 30,000-Vector 256-bit Solinas GLV-3 Argmin Audit & mu_6 DP Canonicalization */
    {
        uint64_t st = 0xDEADBEEFCAFEBABEULL;
        uint32_t checks = 0u;
        for (uint32_t i = 0u; i < 10000u; ++i) {
            kng_fe256_t x;
            if (i == 0u) {
                kng_fe_zero(&x);
            } else if (i == 1u) {
                kng_fe_one(&x);
            } else if (i == 2u) {
                x = secp_p;
                x.d[0] -= 1u;
            } else if (i == 3u) {
                kng_fe_zero(&x);
                x.d[6] = 1u; /* 2^192 */
            } else {
                for (int w = 0; w < 8; ++w) {
                    x.d[w] = (uint32_t)glv6_test_mix64(&st);
                }
                if (kng_fe_cmp(&x, &secp_p) >= 0) kng_fe_sub(&x, &x, &secp_p);
            }

            for (uint32_t rot = 0u; rot < 3u; ++rot) {
                kng_fe256_t xr = x;
                if (rot == 1u) kng_fe_mul(&xr, &x, &beta1);
                else if (rot == 2u) kng_fe_mul(&xr, &x, &beta2);

                uint64_t top16 = 0ULL;
                uint32_t got_a = glv6_fe_solinas_glv3_argmin(&xr, &top16);

                kng_fe256_t r0 = xr, r1, r2;
                kng_fe_mul(&r1, &xr, &beta1);
                kng_fe_mul(&r2, &xr, &beta2);
                const kng_fe256_t *xmin = &r0;
                uint32_t exp_a = 0u;
                if (kng_fe_cmp(&r1, xmin) < 0) { xmin = &r1; exp_a = 1u; }
                if (kng_fe_cmp(&r2, xmin) < 0) { xmin = &r2; exp_a = 2u; }
                uint64_t exp_top16 = (((uint64_t)xmin->d[7] << 32) | (uint64_t)xmin->d[6]) >> 48;

                if (got_a != exp_a || top16 != exp_top16) {
                    fprintf(stderr, "[FAIL] 3. GLV-3 argmin mismatch at i=%u rot=%u: got (a=%u, top=0x%04llx) exp (a=%u, top=0x%04llx)\n",
                            i, rot, got_a, (unsigned long long)top16, exp_a, (unsigned long long)exp_top16);
                    return 1;
                }
                checks++;
            }
        }

        /* Verify mu_6 canonical DP invariance across all 6 associates +-phi^r(P) */
        kng_fe256_t ka, kb, k_sec;
        kng_fe_from_hex(&ka, "123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef0");
        kng_fe_from_hex(&kb, "0fedcba9876543210fedcba9876543210fedcba9876543210fedcba987654321");
        kng_fe_from_hex(&k_sec, "5555555555555555555555555555555555555555555555555555555555555555");
        kng_affine_t Q_sec, pG, pQ, P0;
        kng_scalar_mul_u256(&Q_sec, &k_sec, &G);
        kng_scalar_mul_u256(&pG, &ka, &G);
        kng_scalar_mul_u256(&pQ, &kb, &Q_sec);
        kng_affine_add(&P0, &pG, &pQ);

        glv6_dp_t ref_dp;
        glv6_canonicalize_dp(&ref_dp, &P0, &ka, &kb);
        const kng_fe256_t betas[3] = { {{1,0,0,0,0,0,0,0}}, beta1, beta2 };
        const kng_fe256_t lams[3]  = { {{1,0,0,0,0,0,0,0}}, lam1, lam2 };
        for (int s = 0; s < 2; ++s) {
            for (int r = 0; r < 3; ++r) {
                kng_affine_t Pr = P0;
                kng_fe_mul(&Pr.x, &P0.x, &betas[r]);
                if (s == 1) kng_fe_neg(&Pr.y, &P0.y);
                kng_fe256_t wa_r, wb_r;
                glv6_sc256_mul(&wa_r, &ka, &lams[r]);
                glv6_sc256_mul(&wb_r, &kb, &lams[r]);
                if (s == 1) {
                    glv6_sc256_neg(&wa_r, &wa_r);
                    glv6_sc256_neg(&wb_r, &wb_r);
                }
                glv6_dp_t dp_r;
                glv6_canonicalize_dp(&dp_r, &Pr, &wa_r, &wb_r);
                if (!kng_fe_eq(&dp_r.x_min, &ref_dp.x_min) ||
                    !kng_fe_eq(&dp_r.ca, &ref_dp.ca) ||
                    !kng_fe_eq(&dp_r.cb, &ref_dp.cb)) {
                    fprintf(stderr, "[FAIL] 3. mu_6 DP canonicalization mismatch at (s=%d, r=%d)\n", s, r);
                    return 1;
                }
            }
        }
        printf("[PASS] 3. 256-Bit Solinas GLV-3 Argmin Audit (%u/%u checks, 0 errors) & 6-orbit DP invariance\n",
               checks, checks);
    }

    /* 4. 6-Coset Full-256-bit mu_6 Blind ECDLP Recovery (eisenstein_bits = 22) */
    {
        const uint32_t eb = 22u;
        const int64_t c0_base = 731;
        const int64_t c1_base = -549;
        kng_fe256_t c0_sc, c1_sc, base_k;
        glv6_sc_from_i64(&c0_sc, c0_base);
        glv6_sc_from_i64(&c1_sc, c1_base);
        glv6_sc256_mul(&base_k, &c1_sc, &lam1);
        glv6_sc256_add(&base_k, &c0_sc, &base_k);

        const kng_fe256_t lams[3] = { {{1,0,0,0,0,0,0,0}}, lam1, lam2 };
        int coset = 0;
        for (int eps = 0; eps < 2; ++eps) {
            for (int r = 0; r < 3; ++r) {
                glv6_clear_stop();
                kng_fe256_t k_true;
                glv6_sc256_mul(&k_true, &lams[r], &base_k);
                if (eps == 1) glv6_sc256_neg(&k_true, &k_true);

                kng_affine_t Q;
                kng_scalar_mul_u256(&Q, &k_true, &G);
                char q_hex[132];
                if ((coset & 1) == 0) glv6_encode_compressed_hex(q_hex, &Q);
                else glv6_encode_uncompressed_hex(q_hex, &Q.x, &Q.y);

                glv6_config_t cfg;
                memset(&cfg, 0, sizeof(cfg));
                if (!glv6_parse_pubkey_strict(&cfg.target_pubkey, q_hex)) {
                    fprintf(stderr, "[FAIL] 4.%d pubkey strict parse failed\n", coset);
                    return 1;
                }
                snprintf(cfg.target_pubkey_hex, sizeof(cfg.target_pubkey_hex), "%s", q_hex);
                cfg.eisenstein_bits = eb;
                cfg.seed            = 0x20261212ULL + (uint64_t)coset * 97ULL;
                cfg.threads         = threads;
                cfg.use_cuda        = false;
                cfg.cuda_device     = cuda_dev;
                if (devs_spec && devs_spec[0]) {
                    snprintf(cfg.cuda_devices_spec, sizeof(cfg.cuda_devices_spec), "%s", devs_spec);
                }
                cfg.quiet = true;

                glv6_result_t res;
                if (!glv6_solve_cpu(&cfg, &res) || !res.found || !kng_fe_eq(&res.privkey, &k_true)) {
                    fprintf(stderr, "[FAIL] 4.%d CPU coset (eps=%d, r=%d) failed: found=%d err=%s\n",
                            coset, eps ? -1 : 1, r, res.found, res.error_msg);
                    return 1;
                }
                kng_affine_t Q_chk;
                kng_scalar_mul_u256(&Q_chk, &res.privkey, &G);
                if (!kng_fe_eq(&Q_chk.x, &Q.x) || !kng_fe_eq(&Q_chk.y, &Q.y) ||
                    strlen(res.privkey_hex) != 64u || !res.wif[0]) {
                    fprintf(stderr, "[FAIL] 4.%d CPU recovered key verification failed\n", coset);
                    return 1;
                }
                printf("  [OK] CPU  Coset %d (eps=%+d, r=%d): solved in %" PRIu64 " steps (%.2f ms, %.2f Mops/s, %s) k=0x%.16s...\n",
                       coset + 1, eps ? -1 : 1, r, res.steps_done, res.elapsed_ms,
                       res.mops_per_sec, res.backend_name, res.privkey_hex);

#ifdef KNG_ENABLE_CUDA
                if (use_cuda && glv6_cuda_device_count() > 0) {
                    glv6_clear_stop();
                    cfg.use_cuda = true;
                    memset(&res, 0, sizeof(res));
                    if (!glv6_solve_cuda(&cfg, &res) || !res.found || !kng_fe_eq(&res.privkey, &k_true)) {
                        fprintf(stderr, "[FAIL] 4.%d CUDA coset (eps=%d, r=%d) failed: found=%d err=%s\n",
                                coset, eps ? -1 : 1, r, res.found, res.error_msg);
                        return 1;
                    }
                    kng_scalar_mul_u256(&Q_chk, &res.privkey, &G);
                    if (!kng_fe_eq(&Q_chk.x, &Q.x) || !kng_fe_eq(&Q_chk.y, &Q.y) ||
                        strlen(res.privkey_hex) != 64u || !res.wif[0]) {
                        fprintf(stderr, "[FAIL] 4.%d CUDA recovered key verification failed\n", coset);
                        return 1;
                    }
                    printf("  [OK] CUDA Coset %d (eps=%+d, r=%d): solved in %" PRIu64 " steps (%.2f ms, %.2f Mops/s, %s) k=0x%.16s...\n",
                           coset + 1, eps ? -1 : 1, r, res.steps_done, res.elapsed_ms,
                           res.mops_per_sec, res.backend_name, res.privkey_hex);
                }
#else
                (void)use_cuda;
#endif
                coset++;
            }
        }
        printf("[PASS] 4. 6-Coset Full-256-Bit mu_6 Blind ECDLP Recovery (eisenstein_bits=%u, 6/6 exact)\n", eb);
    }

    /* 5. Multi-Root Tree-Batched Implicit-y (NW = 1024) CPU Solver Verification (eisenstein_bits = 28) */
    {
        glv6_clear_stop();
        kng_fe256_t c0_sc, c1_sc, k_true;
        glv6_sc_from_i64(&c0_sc, 5123);
        glv6_sc_from_i64(&c1_sc, -4777);
        glv6_sc256_mul(&k_true, &c1_sc, &lam1);
        glv6_sc256_add(&k_true, &c0_sc, &k_true);
        glv6_sc256_neg(&k_true, &k_true);

        kng_affine_t Q;
        kng_scalar_mul_u256(&Q, &k_true, &G);
        char q_hex[67];
        glv6_encode_compressed_hex(q_hex, &Q);

        glv6_config_t cfg;
        memset(&cfg, 0, sizeof(cfg));
        glv6_parse_pubkey_strict(&cfg.target_pubkey, q_hex);
        snprintf(cfg.target_pubkey_hex, sizeof(cfg.target_pubkey_hex), "%s", q_hex);
        cfg.eisenstein_bits = 28u;
        cfg.seed            = 0x778899AABBCCDDEEULL;
        cfg.threads         = threads;
        cfg.use_cuda        = false;
        cfg.quiet           = true;

        glv6_result_t res;
        if (!glv6_solve_cpu(&cfg, &res) || !res.found || !kng_fe_eq(&res.privkey, &k_true)) {
            fprintf(stderr, "[FAIL] 5. Tree-Batched Implicit-y (eisenstein_bits=28) failed: %s\n",
                    res.error_msg);
            return 1;
        }
        printf("[PASS] 5. Multi-Root Tree-Batched Implicit-y (NW=1024, eisenstein_bits=28) solved in %" PRIu64
               " steps (%.2f ms, %.2f Mops/s, %.3f M-eq/step)\n",
               res.steps_done, res.elapsed_ms, res.mops_per_sec, res.meq_per_step);
    }

    printf("=== btcroo-glv6 SELF-TEST PASSED ===\n");
    return 0;
}

static int run_bench(const glv6_config_t *base_cfg) {
    glv6_clear_stop();
    glv6_config_t cfg = *base_cfg;
    cfg.bench_only      = true;
    cfg.eisenstein_bits = 0u;
    if (cfg.dp_bits == 0u) cfg.dp_bits = 16u;
    if (cfg.duration_sec <= 0.0) cfg.duration_sec = 2.0;
    if (!glv6_is_on_secp256k1(&cfg.target_pubkey)) {
        kng_secp_gen_g(&cfg.target_pubkey);
        glv6_encode_compressed_hex(cfg.target_pubkey_hex, &cfg.target_pubkey);
    }
    cfg.quiet = true;

    printf("=== btcroo-glv6 BENCHMARK (Full 256-bit secp256k1, %.1fs) ===\n", cfg.duration_sec);
    glv6_result_t res;
    if (!run_backend(&cfg, &res)) {
        fprintf(stderr, "[BENCH FAIL] %s\n", res.error_msg);
        return 1;
    }
    printf("  Backend      : %s\n", res.backend_name);
    printf("  Steps        : %" PRIu64 " in %.2f ms\n", res.steps_done, res.elapsed_ms);
    printf("  Throughput   : %.3f Mops/s\n", res.mops_per_sec);
    printf("  GateCost     : %.4f M-equiv/step\n", res.meq_per_step);
    return 0;
}

int glv6_cli_run(int argc, char **argv) {
    glv6_config_t cfg;
    memset(&cfg, 0, sizeof(cfg));
    snprintf(cfg.found_path, sizeof(cfg.found_path), "%s", "FOUND_GLV6_KEY.txt");
    cfg.cuda_device = 0;

    bool do_self_test = false;
    bool do_bench     = false;
    bool force_cpu    = false;
    bool force_cuda   = false;
    bool have_pubkey  = false;

    int start_i = 1;
    if (argc > 1 && (strcmp(argv[1], "glv6") == 0 || strcmp(argv[1], "ecdlp") == 0)) {
        start_i = 2;
    }

    for (int i = start_i; i < argc; ++i) {
        const char *arg = argv[i];
        if (strcmp(arg, "--help") == 0 || strcmp(arg, "-h") == 0) {
            print_usage(argv[0]);
            return 0;
        } else if (strcmp(arg, "-V") == 0 || strcmp(arg, "--version") == 0) {
            printf("btcroo-native v%s\n", KNG_NATIVE_CLIENT_VERSION);
            return 0;
        } else if (strcmp(arg, "--glv6") == 0) {
            /* mode marker */
        } else if (strcmp(arg, "--puzzle") == 0 && i + 1 < argc) {
            unsigned p = (unsigned)strtoul(argv[++i], NULL, 10);
            if (p != 256u) {
                fprintf(stderr, "error: GLV-6 engine expected --puzzle 256\n");
                return 1;
            }
        } else if (strcmp(arg, "--self-test") == 0 || strcmp(arg, "--selftest") == 0) {
            do_self_test = true;
        } else if (strcmp(arg, "--bench") == 0 || strcmp(arg, "--offline-bench") == 0) {
            do_bench = true;
            if (i + 1 < argc && argv[i + 1][0] != '-') {
                cfg.duration_sec = strtod(argv[++i], NULL);
            }
        } else if (strcmp(arg, "--pubkey") == 0 && i + 1 < argc) {
            const char *pk = argv[++i];
            if (!glv6_parse_pubkey_strict(&cfg.target_pubkey, pk)) {
                fprintf(stderr, "error: invalid or off-curve/twist secp256k1 --pubkey '%s'\n", pk);
                return 1;
            }
            snprintf(cfg.target_pubkey_hex, sizeof(cfg.target_pubkey_hex), "%s", pk);
            have_pubkey = true;
        } else if ((strcmp(arg, "--eisenstein-bits") == 0 || strcmp(arg, "--challenge-bits") == 0) && i + 1 < argc) {
            cfg.eisenstein_bits = (uint32_t)strtoul(argv[++i], NULL, 10);
            if (cfg.eisenstein_bits != 0u && (cfg.eisenstein_bits < 16u || cfg.eisenstein_bits > 64u)) {
                fprintf(stderr, "error: --eisenstein-bits must be 0 or in [16..64]\n");
                return 1;
            }
        } else if (strcmp(arg, "--dp-bits") == 0 && i + 1 < argc) {
            cfg.dp_bits = (uint32_t)strtoul(argv[++i], NULL, 10);
            if (cfg.dp_bits > 24u) {
                fprintf(stderr, "error: --dp-bits must be in [0..24]\n");
                return 1;
            }
        } else if (strcmp(arg, "--max-steps") == 0 && i + 1 < argc) {
            cfg.max_steps = (uint64_t)strtoull(argv[++i], NULL, 10);
        } else if (strcmp(arg, "--duration") == 0 && i + 1 < argc) {
            cfg.duration_sec = strtod(argv[++i], NULL);
        } else if (strcmp(arg, "--seed") == 0 && i + 1 < argc) {
            cfg.seed = (uint64_t)strtoull(argv[++i], NULL, 0);
        } else if (strcmp(arg, "--threads") == 0 && i + 1 < argc) {
            cfg.threads = (uint32_t)strtoul(argv[++i], NULL, 10);
        } else if (strcmp(arg, "--cpu") == 0) {
            force_cpu = true;
        } else if (strcmp(arg, "--cuda") == 0) {
            force_cuda = true;
        } else if (strcmp(arg, "--backend") == 0 && i + 1 < argc) {
            const char *b = argv[++i];
            if (strcmp(b, "cpu") == 0) force_cpu = true;
            else if (strcmp(b, "cuda") == 0) force_cuda = true;
            else {
                fprintf(stderr, "error: unsupported GLV-6 --backend '%s' (expected cuda|cpu)\n", b);
                return 1;
            }
        } else if (strcmp(arg, "--device") == 0 && i + 1 < argc) {
            cfg.cuda_device = (int32_t)strtol(argv[++i], NULL, 10);
        } else if ((strcmp(arg, "--devices") == 0 || strcmp(arg, "--device-name") == 0) && i + 1 < argc) {
            cfg.cuda_device = -1;
            snprintf(cfg.cuda_devices_spec, sizeof(cfg.cuda_devices_spec), "%s", argv[++i]);
        } else if (strcmp(arg, "--blocks") == 0 && i + 1 < argc) {
            cfg.cuda_blocks = (uint32_t)strtoul(argv[++i], NULL, 10);
        } else if (strcmp(arg, "--tpb") == 0 && i + 1 < argc) {
            cfg.cuda_threads = (uint32_t)strtoul(argv[++i], NULL, 10);
        } else if (strcmp(arg, "--profile") == 0 && i + 1 < argc) {
            snprintf(cfg.profile_name, sizeof(cfg.profile_name), "%s", argv[++i]);
        } else if (strcmp(arg, "--i-accept-rig-mode") == 0) {
            cfg.accept_rig_mode = true;
        } else if ((strcmp(arg, "--out") == 0 || strcmp(arg, "--found-file") == 0) && i + 1 < argc) {
            snprintf(cfg.found_path, sizeof(cfg.found_path), "%s", argv[++i]);
        } else if (strcmp(arg, "--quiet") == 0 || strcmp(arg, "-q") == 0) {
            cfg.quiet = true;
        } else {
            fprintf(stderr, "error: unknown or incomplete argument '%s' (use glv6 --help)\n", arg);
            return 1;
        }
    }

    signal(SIGINT, glv6_sig_handler);
    signal(SIGTERM, glv6_sig_handler);

    if (force_cpu && force_cuda) {
        fprintf(stderr, "error: cannot specify both --cpu and --cuda\n");
        return 1;
    }

#ifdef KNG_ENABLE_CUDA
    if (force_cpu) {
        cfg.use_cuda = false;
    } else if (force_cuda) {
        cfg.use_cuda = true;
    } else {
        cfg.use_cuda = (glv6_cuda_device_count() > 0);
    }
#else
    if (force_cuda) {
        fprintf(stderr, "error: this binary was built without CUDA support (rebuild with `make cuda`)\n");
        return 1;
    }
    cfg.use_cuda = false;
#endif

    if (cfg.profile_name[0]) {
        bool is_rig = false;
        if (!glv6_valid_profile_name(cfg.profile_name, &is_rig)) {
            fprintf(stderr, "error: invalid --profile '%s' (expected eco|balanced|high|rig)\n", cfg.profile_name);
            return 1;
        }
        if (is_rig && !cfg.accept_rig_mode) {
            fprintf(stderr, "error: '--profile rig' requires explicit '--i-accept-rig-mode'\n");
            return 1;
        }
    }

    if (do_self_test) {
        return run_self_test(cfg.threads, cfg.use_cuda, cfg.cuda_device, cfg.cuda_devices_spec);
    }
    if (do_bench) {
        return run_bench(&cfg);
    }

    if (!have_pubkey) {
        fprintf(stderr, "error: missing --pubkey <66/130-hex> (or pass --self-test / --bench / --help)\n");
        return 1;
    }

    if (!cfg.quiet) {
        uint8_t h160[20];
        char addr[40];
        p71_pubkey_to_hash160(h160, &cfg.target_pubkey);
        p71_encode_p2pkh_address(addr, h160);
        printf("[btcroo-glv6] Target   : %s (%s)\n", cfg.target_pubkey_hex, addr);
        printf("[btcroo-glv6] Mode     : %s", cfg.use_cuda ? "CUDA" : "CPU");
        if (cfg.eisenstein_bits > 0u) {
            printf(" | Eisenstein Z[zeta_3] disk B=%u (R=2^%.1f)\n",
                   cfg.eisenstein_bits, 0.5 * (double)cfg.eisenstein_bits);
        } else {
            printf(" | Full 256-bit secp256k1 Covariant GLV-6 Pollard-rho\n");
        }
        printf("[btcroo-glv6] VaultOut : %s (0600 + fsync)\n", cfg.found_path);
        fflush(stdout);
    }

    glv6_clear_stop();
    glv6_result_t res;
    if (!run_backend(&cfg, &res)) {
        fprintf(stderr, "[btcroo-glv6] FAILED: %s\n", res.error_msg);
        return 1;
    }

    if (res.found) {
        glv6_persist_found_key(cfg.found_path, &cfg, &res);
        printf("\n[btcroo-glv6] *** ECDLP KEY RECOVERED (saved to %s) ***\n", cfg.found_path);
        printf("  P2PKH Addr : %s\n", res.p2pkh_address);
        printf("  PrivateKey : 0x%s\n", res.privkey_hex);
        printf("  WIF (comp) : %s\n", res.wif);
        printf("  Steps      : %" PRIu64 " in %.2f ms (%.3f Mops/s, %.4f M-eq/step, %s)\n",
               res.steps_done, res.elapsed_ms, res.mops_per_sec, res.meq_per_step, res.backend_name);
        fflush(stdout);
        return 0;
    }

    printf("[btcroo-glv6] %s: %" PRIu64 " steps in %.2f ms (%.3f Mops/s, %.4f M-eq/step, %s)\n",
           res.interrupted ? "Stopped cleanly" : "Completed (no collision within step/time budget)",
           res.steps_done, res.elapsed_ms, res.mops_per_sec, res.meq_per_step, res.backend_name);
    fflush(stdout);
    return 0;
}

#ifdef GLV6_STANDALONE_MAIN
int main(int argc, char **argv) {
    return glv6_cli_run(argc, argv);
}
#endif
