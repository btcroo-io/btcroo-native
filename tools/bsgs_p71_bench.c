#include "bsgs_engine.h"
#include "protocol.h"

#include <inttypes.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef struct {
    uint32_t    bits;
    const char *priv_hex;
    char        pub_hex[68];
    kng_fe256_t priv;
    double      sqrt_N;
} bench_case_t;

/* Fixed offLimits benchmark suite:
 *   4 keys at b = 44 (fractions 0.17, 0.43, 0.69, 0.91 of [2^43, 2^44))
 *   2 keys at b = 46 (fractions 0.31, 0.77 of [2^45, 2^46))
 * Mean giant position = 0.547 (matches uniform expected 0.50 closely with zero luck bias).
 * Total sum(sqrt(N)) = 4 * 2^21.5 + 2 * 2^22.5 = 23,726,563.4 effective sqrt(N) ops. */
static bench_case_t CASES[6] = {
    { 44u, "95c28f5c28f",  "", {{0}}, 0.0 },
    { 44u, "b70a3d70a3d",  "", {{0}}, 0.0 },
    { 44u, "d851eb851eb",  "", {{0}}, 0.0 },
    { 44u, "f47ae147ae1",  "", {{0}}, 0.0 },
    { 46u, "29eb851eb851", "", {{0}}, 0.0 },
    { 46u, "38a3d70a3d71", "", {{0}}, 0.0 }
};

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

static void encode_pub(char out68[68], const kng_affine_t *P) {
    char xhex[65];
    kng_fe_to_hex(xhex, &P->x);
    out68[0] = '0';
    out68[1] = (P->y.d[0] & 1u) ? '3' : '2';
    memcpy(out68 + 2, xhex, 65);
}

static int cmp_double(const void *a, const void *b) {
    double da = *(const double *)a;
    double db = *(const double *)b;
    return (da < db) ? -1 : (da > db ? 1 : 0);
}

int main(void) {
    kng_affine_t G;
    kng_secp_gen_g(&G);

    double total_sqrt_N = 0.0;
    for (size_t i = 0u; i < 6u; ++i) {
        if (!kng_fe_from_hex(&CASES[i].priv, CASES[i].priv_hex)) {
            fprintf(stderr, "[BENCH FAIL] bad priv hex %s\n", CASES[i].priv_hex);
            return 1;
        }
        kng_affine_t Q;
        kng_scalar_mul_u256(&Q, &CASES[i].priv, &G);
        encode_pub(CASES[i].pub_hex, &Q);
        uint32_t nb = CASES[i].bits - 1u;
        CASES[i].sqrt_N = ldexp(1.0, (int)(nb / 2u)) * ((nb & 1u) ? sqrt(2.0) : 1.0);
        total_sqrt_N += CASES[i].sqrt_N;
    }

    const int RUNS = 3;
    double run_ms[3] = {0.0, 0.0, 0.0};
    double run_baby_mpts[3] = {0.0, 0.0, 0.0};
    double run_giant_mpts[3] = {0.0, 0.0, 0.0};
    double last_bpb_46 = 0.0;
    uint64_t last_hits = 0ULL;
    uint64_t last_rescan = 0ULL;

    for (int r = 0; r < RUNS; ++r) {
        double t0 = now_ms();
        uint64_t tot_baby_pts = 0ULL;
        uint64_t tot_giant_steps = 0ULL;
        double tot_baby_ms = 0.0;
        double tot_giant_ms = 0.0;
        last_hits = 0ULL;
        last_rescan = 0ULL;

        for (size_t i = 0u; i < 6u; ++i) {
            bsgs_config_t cfg;
            memset(&cfg, 0, sizeof(cfg));
            snprintf(cfg.pubkey_hex, sizeof(cfg.pubkey_hex), "%s", CASES[i].pub_hex);
            cfg.bits = CASES[i].bits;
            cfg.threads = 0u;

            bsgs_result_t res;
            if (!bsgs_solve(&cfg, &res) || !kng_fe_eq(&res.privkey, &CASES[i].priv)) {
                fprintf(stderr, "[BENCH FAIL] case %zu (b=%u): expected 0x%s got 0x%s (%s)\n",
                        i, CASES[i].bits, CASES[i].priv_hex, res.privkey_hex, res.error_msg);
                return 1;
            }
            tot_baby_pts    += res.baby_points;
            tot_giant_steps += res.giant_steps;
            tot_baby_ms     += res.baby_ms;
            tot_giant_ms    += res.giant_ms;
            last_hits       += res.filter_hits;
            last_rescan     += res.rescan_points;
            if (CASES[i].bits == 46u) {
                last_bpb_46 = res.bytes_per_baby;
            }
        }
        run_ms[r] = now_ms() - t0;
        run_baby_mpts[r]  = (tot_baby_ms > 0.0) ? ((double)tot_baby_pts / (tot_baby_ms * 1000.0)) : 0.0;
        run_giant_mpts[r] = (tot_giant_ms > 0.0) ? ((double)tot_giant_steps / (tot_giant_ms * 1000.0)) : 0.0;
    }

    qsort(run_ms, (size_t)RUNS, sizeof(double), cmp_double);
    qsort(run_baby_mpts, (size_t)RUNS, sizeof(double), cmp_double);
    qsort(run_giant_mpts, (size_t)RUNS, sizeof(double), cmp_double);

    double med_ms = run_ms[1];
    double eff_mpts_s = total_sqrt_N / (med_ms * 1000.0);

    /* Exact Puzzle #71 (b=71, N=2^70) dry-run plans: optimal & 22 GiB RTX 4090 VRAM cap */
    bsgs_config_t p71_cfg;
    bsgs_plan_t p71_opt, p71_vram;
    memset(&p71_cfg, 0, sizeof(p71_cfg));
    p71_cfg.bits = 71u;
    p71_cfg.max_ram_mb = 0ULL;
    if (!bsgs_plan(&p71_cfg, &p71_opt)) {
        fprintf(stderr, "[BENCH FAIL] b=71 optimal plan failed: %s\n", p71_opt.error_msg);
        return 1;
    }
    p71_cfg.max_ram_mb = 22528ULL; /* 22 GiB budget inside 24 GiB RTX 4090 VRAM */
    if (!bsgs_plan(&p71_cfg, &p71_vram)) {
        fprintf(stderr, "[BENCH FAIL] b=71 22GiB plan failed: %s\n", p71_vram.error_msg);
        return 1;
    }

    double p71_sqrt_N = ldexp(1.0, 35);
    double k13_p71_meq = 0.992491 * p71_sqrt_N * 5.80; /* Design XIII v0.3.4 M-equiv at b=71 */
    double p71_opt_ram_gib = (double)p71_opt.filter_bytes / (1024.0 * 1024.0 * 1024.0);
    double p71_cpu_hours = p71_sqrt_N / (eff_mpts_s * 1e6 * 3600.0);
    double p71_24g_ratio_vs_k13 = p71_vram.expected_m_equiv / k13_p71_meq;

    printf("bsgs_p71_bench: 6/6 exact (3 rounds: %.2f, %.2f, %.2f ms) | hits=%" PRIu64 " rescan=%" PRIu64 "\n",
           run_ms[0], run_ms[1], run_ms[2], last_hits, last_rescan);
    printf("  b=71 optimal : L=%" PRIu64 " RAM=%.2f GiB (%.2f B/baby, %ub) exp=%.3e M-eq (%.3fx vs K13)\n",
           p71_opt.baby_L, p71_opt_ram_gib, p71_opt.bytes_per_baby, p71_opt.slot_bits,
           p71_opt.expected_m_equiv, p71_opt.expected_m_equiv / k13_p71_meq);
    printf("  b=71 22GiB   : L=%" PRIu64 " RAM=%.2f GiB (%.2f B/baby) exp=%.3e M-eq (%.3fx vs K13)\n",
           p71_vram.baby_L, (double)p71_vram.filter_bytes / (1024.0 * 1024.0 * 1024.0),
           p71_vram.bytes_per_baby, p71_vram.expected_m_equiv, p71_24g_ratio_vs_k13);

    printf("METRIC effective_mpts_s[Mpts/s]=%.6f\n", eff_mpts_s);
    printf("METRIC baby_mpts_s[Mpts/s]=%.6f\n", run_baby_mpts[1]);
    printf("METRIC giant_mpts_s[Mpts/s]=%.6f\n", run_giant_mpts[1]);
    printf("METRIC median_ms[ms]=%.4f\n", med_ms);
    printf("METRIC bytes_per_baby_p46[B/pt]=%.4f\n", last_bpb_46);
    printf("METRIC p71_bytes_per_baby[B/pt]=%.4f\n", p71_opt.bytes_per_baby);
    printf("METRIC p71_opt_ram_gib[GiB]=%.4f\n", p71_opt_ram_gib);
    printf("METRIC p71_24g_ratio_vs_k13=%.4f\n", p71_24g_ratio_vs_k13);
    printf("METRIC p71_proj_cpu_hours[h]=%.4f\n", p71_cpu_hours);
    return 0;
}
