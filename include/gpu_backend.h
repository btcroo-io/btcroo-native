#ifndef KNG_GPU_BACKEND_H
#define KNG_GPU_BACKEND_H

#include "protocol.h"
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * Modular Pluggable GPU Backend Interface
 *   - Primary:  NVIDIA CUDA (`src/cuda_backend.cu`, sm_61..sm_120)
 *   - Upcoming: Windows AMD RX 9070 XT Vulkan Compute / HIP (`src/vulkan_amd_stub.c`)
 * ============================================================================ */

typedef struct {
    int32_t  device_index;
    char     name[128];
    char     pci_bus_id[32];
    uint32_t compute_major;
    uint32_t compute_minor;
    uint32_t sm_count;
    uint64_t vram_bytes;
    uint32_t recommended_walkers;
    uint32_t block_threads;
    uint32_t walkers_per_thread;
} kng_gpu_device_info_t;

typedef struct {
    int32_t     device_index;      /* >= 0 to pick explicit index, -1 for auto/name */
    const char *device_name_substr;/* optional case-insensitive substring (e.g. "2070") */
    uint32_t    num_walkers;       /* 0 = use backend optimal default */
    uint64_t    rng_seed;          /* host RNG seed for walker initialization */
    bool        enable_micro_dp;   /* emit 2^36 Native Micro-DPs without killing trails */
} kng_gpu_init_opts_t;

typedef struct {
    uint64_t ord_steps;
    uint64_t esc_steps;
    uint64_t brent_steps;
    uint64_t seed_steps;
    uint64_t ovf_respawns;
    double   slice_ms;
    size_t   dp_count;
    size_t   micro_dp_count;
} kng_dispatch_stats_t;

typedef struct kng_gpu_backend kng_gpu_backend_t;

typedef struct {
    const char *engine_name; /* "cuda" | "vulkan" | "hip" | "cpu" */

    /* Enumerate devices (returns count written, up to max_devices) */
    int (*list_devices)(kng_gpu_device_info_t *out_devs, int max_devices);

    /* Allocate and initialize backend context + upload LUT/schedule */
    void *(*create)(
        const kng_gpu_init_opts_t *opts,
        const kng_puzzle_config_t *puzzle,
        const kng_tables_t *tables,
        kng_gpu_device_info_t *out_selected_dev
    );

    /* Destroy backend context and free GPU resources */
    void (*destroy)(void *ctx);

    /* Upload resumed walker state from checkpoint.bin (optional; if not called, spawns fresh) */
    bool (*upload_state)(
        void *ctx,
        const uint32_t *pts_words,
        size_t pts_word_count,
        const uint32_t *meta_words,
        size_t meta_word_count,
        uint64_t batch_base
    );

    /* Download current walker state for atomic local checkpoint.bin */
    bool (*download_state)(
        void *ctx,
        uint32_t *pts_words,
        size_t pts_word_count,
        uint32_t *meta_words,
        size_t meta_word_count,
        uint64_t *out_batch_base
    );

    /* Spawn/respawn dead walkers & project Jacobian->Affine (separate from walk slice for TDR safety!) */
    bool (*spawn_step)(void *ctx, uint32_t stage, double *out_ms);

    /* Execute ONE bounded walk slice (`steps_per_dispatch` steps per walker, <= 28ms target) */
    bool (*walk_slice)(
        void *ctx,
        uint32_t steps_per_dispatch,
        uint32_t stage,
        kng_dp_record_t *out_dps,
        size_t max_dps,
        kng_dp_record_t *out_micro_dps,
        size_t max_micro_dps,
        kng_dispatch_stats_t *out_stats
    );

    /* Query active walker count & buffer word sizes */
    void (*get_layout)(
        void *ctx,
        uint32_t *out_num_walkers,
        size_t *out_pts_words,
        size_t *out_meta_words
    );

    /* Optional streaming chunked state transfer & grow-resume helpers:
     *   - `pts_words` (if non-NULL): `walker_count * KNG_WALKER_PTS_WORDS_PER_WALKER` words
     *     in 8 SoA `uint4` planes with stride `walker_count`.
     *   - `meta_words` (if non-NULL): `walker_count * KNG_WALKER_META_WORDS` words
     *     in 22 SoA `uint32_t` planes with stride `walker_count`. */
    bool (*download_state_range)(
        void *ctx,
        uint32_t walker_offset,
        uint32_t walker_count,
        uint32_t *pts_words,
        uint32_t *meta_words,
        uint64_t *out_batch_base
    );

    bool (*upload_state_range)(
        void *ctx,
        uint32_t walker_offset,
        uint32_t walker_count,
        const uint32_t *pts_words,
        const uint32_t *meta_words,
        uint64_t batch_base
    );

    /* Mark walkers `[walker_offset, walker_offset + walker_count)` dead for lossless grow-resume */
    bool (*mark_range_dead)(
        void *ctx,
        uint32_t walker_offset,
        uint32_t walker_count
    );
} kng_gpu_vtable_t;

struct kng_gpu_backend {
    const kng_gpu_vtable_t *vt;
    void                   *ctx;
    kng_gpu_device_info_t   device;
};

/* Available backend registrations */
const kng_gpu_vtable_t *kng_cuda_backend_vtable(void);
const kng_gpu_vtable_t *kng_vulkan_amd_backend_vtable(void);
const kng_gpu_vtable_t *kng_hip_amd_backend_vtable(void);
const kng_gpu_vtable_t *kng_cpu_backend_vtable(void);
const kng_gpu_vtable_t *kng_metal_backend_vtable(void);

/* Configure explicit thread count for CPU Kangaroo backend (0 = auto-detect) */
void kng_cpu_backend_set_threads(uint32_t n_threads);

/* Standalone Implicit-y + Two-Layer Kronecker-6 Solinas Sign-Oracle + K=1 (+J0) Wormhole benchmarks */
int kng_run_wormhole_cpu_bench(uint32_t bench_seconds, uint32_t n_threads);
int kng_run_wormhole_cuda_bench(uint32_t bench_seconds, int32_t device_index, const char *device_name_substr);

#ifdef __cplusplus
}
#endif

#endif /* KNG_GPU_BACKEND_H */
