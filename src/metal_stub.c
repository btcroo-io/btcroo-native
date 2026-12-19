#include "gpu_backend.h"
#include <stdio.h>

/* ============================================================================
 * Non-Apple Stub for Apple Silicon Metal Backend (`src/metal_backend.m`)
 *
 * Allows Linux and Windows builds to link `kng_metal_backend_vtable()` cleanly
 * without pulling in Apple Metal / Foundation frameworks.
 * ============================================================================ */

static int metal_stub_list_devices(kng_gpu_device_info_t *out_devs, int max_devices) {
    (void)out_devs;
    (void)max_devices;
    return 0;
}

static void *metal_stub_create(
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
            "[metal] Apple Metal backend is only supported on macOS Apple Silicon builds.\n");
    return NULL;
}

static void metal_stub_destroy(void *ctx) {
    (void)ctx;
}

static bool metal_stub_upload_state(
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

static bool metal_stub_download_state(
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

static bool metal_stub_spawn_step(void *ctx, uint32_t stage, double *out_ms) {
    (void)ctx; (void)stage; (void)out_ms;
    return false;
}

static bool metal_stub_walk_slice(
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

static void metal_stub_get_layout(
    void *ctx,
    uint32_t *out_num_walkers,
    size_t *out_pts_words,
    size_t *out_meta_words
) {
    (void)ctx;
    if (out_num_walkers) *out_num_walkers = 0u;
    if (out_pts_words)   *out_pts_words   = 0u;
    if (out_meta_words)  *out_meta_words  = 0u;
}

static bool metal_stub_download_state_range(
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

static bool metal_stub_upload_state_range(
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

static bool metal_stub_mark_range_dead(
    void *ctx,
    uint32_t walker_offset,
    uint32_t walker_count
) {
    (void)ctx; (void)walker_offset; (void)walker_count;
    return false;
}

static const kng_gpu_vtable_t METAL_STUB_VTABLE = {
    .engine_name          = "metal",
    .list_devices         = metal_stub_list_devices,
    .create               = metal_stub_create,
    .destroy              = metal_stub_destroy,
    .upload_state         = metal_stub_upload_state,
    .download_state       = metal_stub_download_state,
    .spawn_step           = metal_stub_spawn_step,
    .walk_slice           = metal_stub_walk_slice,
    .get_layout           = metal_stub_get_layout,
    .download_state_range = metal_stub_download_state_range,
    .upload_state_range   = metal_stub_upload_state_range,
    .mark_range_dead      = metal_stub_mark_range_dead
};

const kng_gpu_vtable_t *kng_metal_backend_vtable(void) {
    return &METAL_STUB_VTABLE;
}
