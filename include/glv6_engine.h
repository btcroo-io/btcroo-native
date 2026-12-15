#ifndef BTCROO_GLV6_ENGINE_H
#define BTCROO_GLV6_ENGINE_H

#include "p71_engine.h"
#include "protocol.h"
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * BTCroo Full-Curve 256-Bit secp256k1 Covariant GLV-6 (mu_6) ECDLP Engine
 *
 * Implements the verified /autoresearch KEEP #6 full-curve classical SOTA:
 *   1. Covariant phi^{a*}-Rotated-Jump 6-Fold GLV (mu_6) Quotient Walk:
 *        P_{t+1} = P_t + eps(y_t) * phi^{(3 - a*(x_t)) mod 3}(J_{h(top16(x_min))})
 *      Collapses state space by 6x (c_grp -> sqrt(pi/12) ~= 0.5117 * sqrt(n))
 *      without mutating x_t or lam_{t-1} in place.
 *   2. 8-u64mul Solinas MSB GLV-3 Argmin Oracle (glv6_fe_solinas_glv3_argmin)
 *      + 8-u64mul Solinas MSB y-Sign Oracle (0.50 M-equiv each, 100% bit-exact).
 *   3. Multi-Root Tree Batch Inversion across Unordered Unsigned Jump Pairs
 *      (K_TOT = 285 buckets for M_J = 8 -> 48 signed mu_6 jumps using ONLY ONE
 *      SafeGCD62 inversion per 1,024-walker CPU batch = 5.828 M-equiv/step,
 *      2.9819 M-equiv/sqrt(n) 256-bit asymptotic) + 3 KiB SMEM Warp-Butterfly
 *      CUDA GPU Kernel (sm_61..sm_120, multi-GPU).
 *   4. Exact 0-M Pre-Inversion 2-Cycle AND mu_3 3-Cycle ((1+phi+phi^2)J_h = O)
 *      Canonical Min-x_min Escape + Strict Twist-Safe Pubkey Validation
 *      (rejecting 133-bit sextic and 135-bit cubic twist points).
 * ============================================================================ */

#define GLV6_MJ          8u
#define GLV6_U           (3u * GLV6_MJ)                      /* 24 unsigned rotated jump x-coords */
#define GLV6_SJ          (2u * GLV6_U)                       /* 48 signed mu_6 jumps */
#define GLV6_K_OFF       ((GLV6_U * (GLV6_U - 1u)) / 2u)     /* 276 unordered off-diagonal pairs */
#define GLV6_K_TOT       (GLV6_K_OFF + GLV6_MJ + 1u)         /* 285 total tree-batch scale buckets */
#define GLV6_CPU_BATCH   1024u                               /* >= 550 crossover for tree implicit-y */

typedef struct {
    kng_affine_t j_rot[GLV6_MJ][3];   /* phi^r(J_h) = (beta^r * J_h.x, J_h.y) */
    kng_fe256_t  j_neg_y[GLV6_MJ];    /* -J_h.y mod p */
    kng_fe256_t  ja_rot[GLV6_MJ][3];  /* lambda^r * ja_h mod SECP_N */
    kng_fe256_t  jb_rot[GLV6_MJ][3];  /* lambda^r * jb_h mod SECP_N */
} glv6_jump_table_t;

typedef struct {
    kng_fe256_t x_min;
    kng_fe256_t ca;      /* Canonical G-scalar mod SECP_N */
    kng_fe256_t cb;      /* Canonical Q-scalar mod SECP_N */
} glv6_dp_t;

typedef struct {
    kng_affine_t target_pubkey;
    char         target_pubkey_hex[132];
    uint32_t     eisenstein_bits;     /* 0 = unrestricted 256-bit full-group rho; 16..64 = 2D Z[zeta_3] disk norm <= 2^B */
    uint32_t     dp_bits;             /* 0 = auto-calibrated from batch/walk size, else 1..16 */
    uint64_t     max_steps;           /* 0 = run until collision, duration_sec, or SIGINT */
    double       duration_sec;        /* 0.0 = unlimited */
    uint64_t     seed;                /* 0 = OS CSPRNG (/dev/urandom) */
    uint32_t     threads;             /* CPU worker threads (0 = auto-detect) */
    bool         use_cuda;            /* Prefer CUDA backend when compiled in */
    int32_t      cuda_device;         /* -1 = multi-GPU (all / cuda_devices_spec), >= 0 = single GPU ordinal */
    char         cuda_devices_spec[128];
    uint32_t     cuda_blocks;         /* 0 = auto */
    uint32_t     cuda_threads;        /* 0 = auto (256 default) */
    char         profile_name[32];    /* eco | balanced | high | rig */
    bool         accept_rig_mode;
    char         found_path[512];     /* Durable 0600 fsync vault path (default: FOUND_GLV6_KEY.txt) */
    bool         bench_only;          /* Pure sustained throughput benchmark mode */
    bool         quiet;
} glv6_config_t;

typedef struct {
    bool        found;
    bool        interrupted;
    kng_fe256_t privkey;              /* Full 256-bit k in [1, SECP_N - 1] verified [k]G == Q */
    char        privkey_hex[65];      /* 64-char zero-padded lowercase hex */
    char        wif[64];
    char        p2pkh_address[40];
    uint64_t    steps_done;
    uint64_t    dps_stored;
    double      elapsed_ms;
    double      mops_per_sec;
    double      meq_per_step;
    char        backend_name[96];
    char        error_msg[256];
} glv6_result_t;

/* Signal-safe stop flags */
void glv6_request_stop(void);
void glv6_clear_stop(void);
bool glv6_stop_requested(void);

/* Twist-safe secp256k1 public-key parser:
 * Accepts 66-hex compressed (02/03) or 130-hex uncompressed (04).
 * Strictly enforces x < p, y < p, !inf, and y^2 == x^3 + 7 (mod p), rejecting
 * all 5 quadratic/cubic/sextic twists (incl. 133-bit j=1 and 135-bit j=4). */
bool glv6_parse_pubkey_strict(kng_affine_t *out, const char *hex);
bool glv6_is_on_secp256k1(const kng_affine_t *pt);

/* 256-bit secp256k1 GLV endomorphism constants & 8-u64mul Solinas MSB GLV-3 argmin oracle:
 * Returns a* in {0, 1, 2} minimizing beta^{a*} * x mod p, and writes top 16 MSBs of x_min. */
void     glv6_get_beta(kng_fe256_t *beta1, kng_fe256_t *beta2);
void     glv6_get_lambda(kng_fe256_t *lam1, kng_fe256_t *lam2);
void     glv6_get_secp_n(kng_fe256_t *n_out);
uint32_t glv6_fe_solinas_glv3_argmin(const kng_fe256_t *x, uint64_t *x_min_top16_out);

/* Exact 256-bit scalar arithmetic modulo prime SECP_N */
void glv6_sc256_add(kng_fe256_t *r, const kng_fe256_t *a, const kng_fe256_t *b);
void glv6_sc256_sub(kng_fe256_t *r, const kng_fe256_t *a, const kng_fe256_t *b);
void glv6_sc256_neg(kng_fe256_t *r, const kng_fe256_t *a);
void glv6_sc256_mul(kng_fe256_t *r, const kng_fe256_t *a, const kng_fe256_t *b);
bool glv6_sc256_inv(kng_fe256_t *r, const kng_fe256_t *a);
void glv6_fe_to_fixed64_hex(char out65[65], const kng_fe256_t *a);

/* Shared jump-table builder, initial walker spawner, canonical DP projection & collision solver
 * (used identically by both CPU and CUDA backends for 100% mathematical parity!) */
bool glv6_build_jump_table(
    glv6_jump_table_t *out,
    const kng_affine_t *target_Q,
    uint32_t eisenstein_bits,
    uint32_t planned_walkers,
    uint64_t seed
);

void glv6_spawn_walker_point(
    kng_affine_t *pt_out,
    kng_fe256_t *wa_out,
    kng_fe256_t *wb_out,
    const kng_affine_t *target_Q,
    uint32_t eisenstein_bits,
    uint32_t walker_idx,
    uint64_t seed
);

/* Given affine walker point P = [wa]G + [wb]Q, computes mu_6-canonical DP (x_min, ca, cb). */
void glv6_canonicalize_dp(
    glv6_dp_t *dp_out,
    const kng_affine_t *pt,
    const kng_fe256_t *wa,
    const kng_fe256_t *wb
);

/* Given two colliding canonical DPs (dp1.x_min == dp2.x_min, dp1.cb != dp2.cb),
 * recovers full 256-bit k = (dp1.ca - dp2.ca) * (dp2.cb - dp1.cb)^(-1) mod SECP_N
 * and verifies [k]G == target_Q! */
bool glv6_solve_collision(
    kng_fe256_t *k_out,
    const glv6_dp_t *dp1,
    const glv6_dp_t *dp2,
    const kng_affine_t *target_Q
);

/* Multi-threaded CPU Covariant GLV-6 + Multi-Root Tree-Batched Implicit-y Solver */
bool glv6_solve_cpu(const glv6_config_t *cfg, glv6_result_t *out);

#ifdef KNG_ENABLE_CUDA
int  glv6_cuda_device_count(void);
bool glv6_solve_cuda(const glv6_config_t *cfg, glv6_result_t *out);
#endif

/* Unified CLI entrypoint (`btcroo glv6 ...` / `btcroo ecdlp ...` / `btcroo --puzzle 256 ...`) */
int glv6_cli_run(int argc, char **argv);

#ifdef __cplusplus
}
#endif

#endif /* BTCROO_GLV6_ENGINE_H */
