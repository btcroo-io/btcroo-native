#include "gpu_backend.h"
#include <stdio.h>

/* ============================================================================
 * Pluggable Vulkan Compute / HIP Backend Stub for Windows AMD RX 9070 XT (RDNA 4)
 *
 * Next-Phase Architecture Blueprint (Zero Changes Required to Host/Protocol/Watchdog):
 *   1. Compute Shader (`kng_vulkan_rdna4.comp` -> SPIR-V 1.6):
 *      - Uses `GL_EXT_shader_explicit_arithmetic_types_int64` (`uint64_t`) and
 *        GLSL `uaddCarry` / `usubBorrow` / `umulExtended` for native 32-bit/64-bit
 *        carry-chain secp256k1 field arithmetic on RDNA 4 Wave32 (`subgroupShuffleXor`).
 *      - Exact 100% bit-identical Canonical Min-X Stateless Cycle Exit (`mode 0..4`,
 *        orthogonal `esc2`, 20-bit `p1`, `prev_cmin` + `reentry`), `k_shift = 0` exact
 *        128-bit `delta_L`, and disjoint `d[5]/d[4]` Full (`2^40.5`) + Native Micro
 *        (`2^36`) DP emission matching `cuda_backend.cu` and `kng_webgpu.wgsl`.
 *      - Workgroup size 256 (8 Wave32 subgroups) with LDS-cached 512-entry `(jx, jy)`
 *        LUT (32 KiB) + 8-wave root batch inversion (`<= 28ms` per VkQueueSubmit slice
 *        for Windows WDDM TDR safety).
 *   2. Read-Only Thermal Watchdog Hook (`amd-adlx64.dll` via `LoadLibraryExA`
 *      with `LOAD_LIBRARY_SEARCH_SYSTEM32`):
 *      - Read-only `IADLXGPUMetrics::GPUHotspotTemperature`, `GPUTemperature`,
 *        `GPUFanSpeed`, `GPUPower` feeding directly into `kng_watchdog_step()` in
 *        `safety_nvml.c` (strictly ZERO clock/voltage/fan mutation calls).
 * ============================================================================ */

static int vulkan_amd_list_devices(kng_gpu_device_info_t *out_devs, int max_devices) {
    (void)out_devs;
    (void)max_devices;
    return 0;
}

static void *vulkan_amd_create(
    const kng_gpu_init_opts_t *opts,
    const kng_puzzle_config_t *puzzle,
    const kng_tables_t *tables,
    kng_gpu_device_info_t *out_selected_dev
) {
    (void)opts;
    (void)puzzle;
    (void)tables;
    (void)out_selected_dev;
    fprintf(stderr,
            "[vulkan-amd] Vulkan Compute / RDNA 4 (AMD RX 9070 XT) backend stub is wired into "
            "gpu_backend_t vtable but SPIR-V kernel implementation is scheduled for Phase 2.\n"
            "[vulkan-amd] Use --backend cuda on NVIDIA GPUs or --selftest / --dry-run.\n");
    return NULL;
}

static void vulkan_amd_destroy(void *ctx) {
    (void)ctx;
}

static bool vulkan_amd_upload_state(
    void *ctx,
    const uint32_t *pts_words,
    size_t pts_word_count,
    const uint32_t *meta_words,
    size_t meta_word_count,
    uint64_t batch_base
) {
    (void)ctx; (void)pts_words; (void)pts_word_count;
    (void)meta_words; (void)meta_word_count; (void)batch_base;
    return false;
}

static bool vulkan_amd_download_state(
    void *ctx,
    uint32_t *pts_words,
    size_t pts_word_count,
    uint32_t *meta_words,
    size_t meta_word_count,
    uint64_t *out_batch_base
) {
    (void)ctx; (void)pts_words; (void)pts_word_count;
    (void)meta_words; (void)meta_word_count; (void)out_batch_base;
    return false;
}

static bool vulkan_amd_spawn_step(void *ctx, uint32_t stage, double *out_ms) {
    (void)ctx; (void)stage; (void)out_ms;
    return false;
}

static bool vulkan_amd_walk_slice(
    void *ctx,
    uint32_t steps_per_dispatch,
    uint32_t stage,
    kng_dp_record_t *out_dps,
    size_t max_dps,
    kng_dp_record_t *out_micro_dps,
    size_t max_micro_dps,
    kng_dispatch_stats_t *out_stats
) {
    (void)ctx; (void)steps_per_dispatch; (void)stage;
    (void)out_dps; (void)max_dps; (void)out_micro_dps; (void)max_micro_dps;
    (void)out_stats;
    return false;
}

static void vulkan_amd_get_layout(
    void *ctx,
    uint32_t *out_num_walkers,
    size_t *out_pts_words,
    size_t *out_meta_words
) {
    (void)ctx;
    if (out_num_walkers) *out_num_walkers = 0;
    if (out_pts_words)   *out_pts_words   = 0;
    if (out_meta_words)  *out_meta_words  = 0;
}

static bool vulkan_amd_download_state_range(
    void *ctx,
    uint32_t walker_offset,
    uint32_t walker_count,
    uint32_t *pts_words,
    uint32_t *meta_words,
    uint64_t *out_batch_base
) {
    (void)ctx; (void)walker_offset; (void)walker_count;
    (void)pts_words; (void)meta_words; (void)out_batch_base;
    return false;
}

static bool vulkan_amd_upload_state_range(
    void *ctx,
    uint32_t walker_offset,
    uint32_t walker_count,
    const uint32_t *pts_words,
    const uint32_t *meta_words,
    uint64_t batch_base
) {
    (void)ctx; (void)walker_offset; (void)walker_count;
    (void)pts_words; (void)meta_words; (void)batch_base;
    return false;
}

static bool vulkan_amd_mark_range_dead(
    void *ctx,
    uint32_t walker_offset,
    uint32_t walker_count
) {
    (void)ctx; (void)walker_offset; (void)walker_count;
    return false;
}

static const kng_gpu_vtable_t VULKAN_AMD_VTABLE = {
    .engine_name          = "vulkan",
    .list_devices         = vulkan_amd_list_devices,
    .create               = vulkan_amd_create,
    .destroy              = vulkan_amd_destroy,
    .upload_state         = vulkan_amd_upload_state,
    .download_state       = vulkan_amd_download_state,
    .spawn_step           = vulkan_amd_spawn_step,
    .walk_slice           = vulkan_amd_walk_slice,
    .get_layout           = vulkan_amd_get_layout,
    .download_state_range = vulkan_amd_download_state_range,
    .upload_state_range   = vulkan_amd_upload_state_range,
    .mark_range_dead      = vulkan_amd_mark_range_dead
};

const kng_gpu_vtable_t *kng_vulkan_amd_backend_vtable(void) {
    return &VULKAN_AMD_VTABLE;
}
