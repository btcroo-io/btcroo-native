#ifndef KNG_HIP_ABI_H
#define KNG_HIP_ABI_H

#include "protocol.h"
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * Shared Host <-> AMDGCN (gfx1201) HSACO Kernel ABI for BTCroo HIP/ASM Backend
 *
 * All kernels live in embedded HSACO ELF (`include/hip_hsaco_embedded.h`),
 * loaded dynamically via `amdhip64_6.dll` / `amdhip64.dll` / `libamdhip64.so`
 * with zero compile-time or runtime ROCm SDK dependencies.
 *
 * Wave32 Zero-Padding 28-Cacheline `w_hot` Tile Layout (`3,584 B` / 32 walkers):
 *   tbase = (idx >> 5) * 224u + (idx & 31u)   (in 16-byte uint4 units)
 *     +  0.. 31: wx_lo[32]
 *     + 32.. 63: wx_hi[32]
 *     + 64.. 95: wlam_lo[32]
 *     + 96..127: wlam_hi[32]
 *     +128..159: dl_u4[32]
 *     +160..191: pref_lo[32]
 *     +192..223: pref_hi[32]
 * ============================================================================ */

#define KNG_HIP_MARK_DEAD_LOCAL_X  256u
#define KNG_HIP_SPAWN_LOCAL_X       64u
#define KNG_HIP_DEFAULT_LOCAL_X    128u
#define KNG_HIP_DEFAULT_B_TH        25u
#define KNG_HIP_MAX_LOCAL_X        256u
#define KNG_HIP_MAX_B_TH            64u
#define KNG_HIP_WHOT_TILE_U4       224u
#define KNG_HIP_WHOT_TILE_U32      896u
#define KNG_HIP_WHOT_TILE_BYTES   3584u

/* Walk kernel variants selectable via KNG_HIP_VARIANT env var */
#define KNG_HIP_VARIANT_AUTO         0u /* fastest verified kernel */
#define KNG_HIP_VARIANT_HIP_REF      1u /* C/Clang gfx1201 baseline (kng_hip_walk_ref) */
#define KNG_HIP_VARIANT_ASM_K1       2u /* Hand-written gfx1201 ASM 1-Level Karatsuba */
#define KNG_HIP_VARIANT_ASM_COMBA    3u /* Hand-written gfx1201 ASM low-VGPR Comba */
#define KNG_HIP_VARIANT_TUNED        4u /* Hybrid gfx1201 L3-hint async + scheduled K1 */

/* Exact 112-byte (28 x uint32_t) POD kernel argument struct passed by value */
typedef struct {
    uint32_t num_walkers;        /* offset   0 */
    uint32_t steps_per_dispatch; /* offset   4 */
    uint32_t dp_thresh_hi;       /* offset   8 */
    uint32_t dp_thresh_lo;       /* offset  12 */
    uint32_t micro_dp_hi;        /* offset  16 */
    uint32_t micro_dp_lo;        /* offset  20 */
    uint32_t enable_micro_dp;    /* offset  24 */
    uint32_t k_br_mask;          /* offset  28 */
    uint32_t batch_base_lo;      /* offset  32 */
    uint32_t batch_base_hi;      /* offset  36 */
    uint32_t max_trail_ticks_lo; /* offset  40 */
    uint32_t max_trail_ticks_hi; /* offset  44 */
    uint32_t sched_L;            /* offset  48 */
    uint32_t sched_R;            /* offset  52 */
    uint32_t sched_NbT;          /* offset  56 */
    uint32_t sched_NbW;          /* offset  60 */
    uint32_t sched_S;            /* offset  64 */
    uint32_t sched_NV;           /* offset  68 */
    uint32_t sched_tame_mode;    /* offset  72 */
    uint32_t stage;              /* offset  76 */
    uint32_t mark_offset;        /* offset  80 */
    uint32_t mark_count;         /* offset  84 */
    uint32_t spawn_offset;       /* offset  88 */
    uint32_t spawn_count;        /* offset  92 */
    uint32_t b_th;               /* offset  96 */
    uint32_t local_x;            /* offset 100 */
    uint32_t use_w_hot;          /* offset 104 */
    uint32_t pad0;               /* offset 108 */
} kng_hip_params_t;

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
} kng_hip_output_ring_t;

#ifdef __cplusplus
}
#endif

#endif /* KNG_HIP_ABI_H */
