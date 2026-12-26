#ifndef KNG_VULKAN_ABI_H
#define KNG_VULKAN_ABI_H

#include "protocol.h"
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * Shared Host <-> GLSL Compute Shader ABI Contract for BTCroo Vulkan Backend
 *
 * Descriptor Set 0 (unified across mark_dead, spawn, walk pipelines):
 *   binding 0: pts_u4   (std430 buffer, uvec4[num_walkers * 8])
 *   binding 1: meta     (std430 buffer, uint[num_walkers * 22])
 *   binding 2: lut      (std430 readonly buffer, uint[KNG_LUT_WORDS])
 *   binding 3: sched    (std430 readonly buffer, uint[sched_word_count])
 *   binding 4: dp_ring  (std430 buffer, kng_vk_output_ring_t)
 *
 * Specialization Constants (kng_vk_walk.comp):
 *   constant_id 0 (local_size_x_id = 0): VK_LOCAL_X (64, 128, or 256; default 128)
 *   constant_id 1: VK_B_TH (1..64; default 16)
 *   constant_id 2: VK_USE_TREE_INV (1 = 32-lane LDS tree batch inv, 0 = per-thread)
 * ============================================================================ */

#define KNG_VK_BINDING_PTS        0u
#define KNG_VK_BINDING_META       1u
#define KNG_VK_BINDING_LUT        2u
#define KNG_VK_BINDING_SCHED      3u
#define KNG_VK_BINDING_DP_RING    4u
#define KNG_VK_BINDING_THREAD_ACC 5u
#define KNG_VK_DESCRIPTOR_COUNT   6u

#define KNG_VK_MARK_DEAD_LOCAL_X 256u
#define KNG_VK_SPAWN_LOCAL_X      64u
#define KNG_VK_DEFAULT_LOCAL_X   128u
#define KNG_VK_DEFAULT_B_TH       16u
#define KNG_VK_MAX_LOCAL_X       256u
#define KNG_VK_MAX_B_TH           64u

/* Push constants (exact 96 bytes = 24 uint32_t; fits Vulkan 128-byte guarantee) */
typedef struct {
    uint32_t num_walkers;        /* offset  0 */
    uint32_t steps_per_dispatch; /* offset  4 */
    uint32_t dp_thresh_hi;       /* offset  8 */
    uint32_t dp_thresh_lo;       /* offset 12 */
    uint32_t micro_dp_hi;        /* offset 16 */
    uint32_t micro_dp_lo;        /* offset 20 */
    uint32_t enable_micro_dp;    /* offset 24 */
    uint32_t k_br_mask;          /* offset 28 */
    uint32_t batch_base_lo;      /* offset 32 */
    uint32_t batch_base_hi;      /* offset 36 */
    uint32_t max_trail_ticks_lo; /* offset 40 */
    uint32_t max_trail_ticks_hi; /* offset 44 */
    uint32_t sched_L;            /* offset 48 */
    uint32_t sched_R;            /* offset 52 */
    uint32_t sched_NbT;          /* offset 56 */
    uint32_t sched_NbW;          /* offset 60 */
    uint32_t sched_S;            /* offset 64 */
    uint32_t sched_NV;           /* offset 68 */
    uint32_t sched_tame_mode;    /* offset 72 */
    uint32_t stage;              /* offset 76 */
    uint32_t mark_offset;        /* offset 80 */
    uint32_t mark_count;         /* offset 84 */
    uint32_t spawn_offset;       /* offset 88 */
    uint32_t spawn_count;        /* offset 92 */
} kng_vk_params_t;

typedef struct {
    uint32_t dp_count;
    uint32_t ord_steps;
    uint32_t esc_steps;
    uint32_t brent_steps;
    uint32_t seed_steps;
    uint32_t ovf_respawns;
    uint32_t micro_count;
    uint32_t pad1;
    kng_dp_record_t dps[KNG_MAX_DPS_PER_DISPATCH];
} kng_vk_output_ring_t;

typedef struct {
    uint32_t local_x;
    uint32_t b_th;
    uint32_t use_tree_inv;
} kng_vk_walk_spec_t;

#ifdef __cplusplus
}
#endif

#endif /* KNG_VULKAN_ABI_H */
