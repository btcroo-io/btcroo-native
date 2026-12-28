#ifndef BTCROO_P71_ENGINE_H
#define BTCROO_P71_ENGINE_H

#include "protocol.h"
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * BTCroo Puzzle #71 P2PKH High-Speed Key Scanner (btcroo-p71)
 *
 * Targets pubkey-hidden P2PKH Bitcoin Puzzle intervals (default: Puzzle #71,
 * 1PWo3JeB9jrGwfHDNpdGK54CRas7fsVzXU, hash160 f6f5431d25bbf7b12e8add9af5e3475c44a0a5b8,
 * range [2^70, 2^71 - 1]).
 *
 * Architecture & Optimizations:
 *   - Symmetric P +- G_j affine fan-out (3.5M + 1S = 4.30 M-eq/key) from an
 *     L1/SMEM-resident table G_1..G_M sharing one delta-x inverse per pair.
 *   - 4-way ILP Montgomery batch inversion (zero-free fast path, out==pref alias)
 *     + lazy non-canonical secp256k1 field arithmetic (fe64_mul_nr / fe64_sqr_nr).
 *   - CPU (ARM64): inline asm carry chains + ARMv8.2-A hardware SHA-256
 *     (vsha256hq_u32) + 4-way NEON SIMD RIPEMD-160 + heterogeneous core
 *     dynamic work-stealing.
 *   - CPU (x86_64 / portable C11): specialized 33-byte SHA-256 (zero-word
 *     elimination) + specialized 32-byte RIPEMD-160 (zero-word elimination +
 *     32-bit w0 fast-reject).
 *   - GPU (CUDA sm_75..sm_120): Scoped-PTX 8x32 fe_mul_eo_sm75 / fe_sqr_eo_sm75
 *     + cold-borrow fe_sub_opt + SMEM G_1..G_M table + register-resident
 *     33-byte SHA-256 & 32-byte RIPEMD-160 + multi-GPU support.
 * ============================================================================ */

#define P71_DEFAULT_BITS        71u
#define P71_DEFAULT_ADDRESS     "1PWo3JeB9jrGwfHDNpdGK54CRas7fsVzXU"
#define P71_DEFAULT_HASH160_HEX "f6f5431d25bbf7b12e8add9af5e3475c44a0a5b8"

typedef struct {
    uint8_t     target_h160[20];
    char        target_address[64];
    uint32_t    bits;               /* Default 71 -> [2^70, 2^71 - 1] */
    bool        has_start;
    bool        has_end;
    kng_fe256_t start_key;          /* Inclusive lower bound */
    kng_fe256_t end_key;            /* Inclusive upper bound */
    double      skip_start_pct;     /* Optional % to trim from lower edge [0, 100) */
    double      skip_end_pct;       /* Optional % to trim from upper edge [0, 100) */
    uint64_t    max_keys;           /* 0 = scan full range / until duration or SIGINT */
    double      duration_sec;       /* 0.0 = unlimited */
    bool        random_mode;        /* Randomly sample aligned chunks inside [start, end] */
    bool        middle_out_mode;    /* Expand random jump radius smoothly from midpoint outward */
    double      min_radius_pct;     /* Initial half-width % around midpoint (default 10.0 -> middle 20%) */
    double      max_radius_pct;     /* Max outer half-width % around midpoint (default 45.0 -> middle 90%) */
    double      expand_hours;       /* Hours to expand from min_radius to max_radius (default 168.0 = 7d) */
    uint32_t    random_chunk_bits;  /* Default 28 (256M keys/chunk) */
    uint64_t    random_seed;        /* 0 = OS CSPRNG (/dev/urandom) */
    char        checkpoint_path[512];
    uint32_t    threads;            /* CPU threads (0 = auto-detect) */
    bool        use_cuda;           /* Prefer CUDA backend when compiled in */
    int32_t     cuda_engine_mode;   /* 0 = auto (env KNG_CUDA_ENGINE), 1 = asm, 2 = cuda */
    int32_t     cuda_device;        /* -1 = multi-GPU (all / cuda_devices_spec), >= 0 = specific GPU ordinal */
    char        cuda_devices_spec[128]; /* Optional "all", "0,1", or substring spec */
    uint32_t    cuda_blocks;        /* 0 = auto (SMs * occupancy) */
    uint32_t    cuda_threads;       /* 0 = auto */
    char        profile_name[32];   /* Optional safety profile: eco|balanced|high|rig */
    bool        accept_rig_mode;    /* Required when profile_name == "rig" */
    char        found_path[512];    /* Durable 0600 fsync output path on hit (default: FOUND_PUZZLE71_KEY.txt) */
    bool        quiet;
} p71_config_t;

typedef struct {
    bool        found;
    bool        interrupted;
    kng_fe256_t privkey;
    char        privkey_hex[65];
    char        wif[64];
    char        matched_address[40];
    uint64_t    keys_checked;
    double      elapsed_ms;
    double      mkeys_per_sec;
    char        backend_name[96];
    char        error_msg[256];
} p71_result_t;

/* Signal-safe stop request (set from SIGINT/SIGTERM handler) */
void p71_request_stop(void);
void p71_clear_stop(void);
bool p71_stop_requested(void);

/* Address / Hash160 / WIF helpers */
bool p71_decode_p2pkh_address(uint8_t out_h160[20], const char *address);
bool p71_encode_p2pkh_address(char out_addr[40], const uint8_t h160[20]);
bool p71_parse_hash160_hex(uint8_t out_h160[20], const char *hex);
void p71_hash160_to_hex(char out41[41], const uint8_t h160[20]);
void p71_u256_to_compact_hex(char out65[65], const kng_fe256_t *k);
bool p71_privkey_to_wif(char out_wif[64], const kng_fe256_t *k);

/* Reference SHA-256(33B compressed pubkey) -> RIPEMD-160(32B) */
void p71_ripemd160_32(uint8_t out20[20], const uint8_t in32[32]);
void p71_hash160_compressed_pubkey(uint8_t out20[20], const uint8_t pub33[33]);
void p71_pubkey_to_hash160(uint8_t out20[20], const kng_affine_t *pub);

/* Validate & normalize config bounds ([start_key, end_key]) */
bool p71_resolve_range(const p71_config_t *cfg, kng_fe256_t *out_start, kng_fe256_t *out_end, char *err, size_t err_cap);

/* Compute expanding middle-out sampling window [out_lo, out_hi] inside [outer_start, outer_end] */
bool p71_middle_out_window(
    const p71_config_t *cfg,
    const kng_fe256_t *outer_start,
    const kng_fe256_t *outer_end,
    double elapsed_sec,
    kng_fe256_t *out_lo,
    kng_fe256_t *out_hi,
    double *out_radius_pct
);

/* Execute scan on CPU (ARM64 asm + HW SHA-256 + 4-way NEON RIPEMD-160, or x86_64 4-way SSE2 RIPEMD-160) */
bool p71_scan_cpu(const p71_config_t *cfg, p71_result_t *out);

#ifdef P71_ENABLE_CUDA
int  p71_cuda_device_count(void);
bool p71_scan_cuda(const p71_config_t *cfg, p71_result_t *out);
#endif

/* Unified CLI entrypoint for Puzzle #71 mode (`btcroo-native --puzzle 71 ...` or `btcroo-native p71 ...`) */
int p71_cli_run(int argc, char **argv);

#ifdef __cplusplus
}
#endif

#endif /* BTCROO_P71_ENGINE_H */
