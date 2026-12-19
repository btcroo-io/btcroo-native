#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "gpu_backend.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <time.h>

/* ============================================================================
 * Apple Silicon Metal GPU Backend (`src/metal_backend.m`)
 *
 *   - Native AGX 8x32-bit `uint` widening-multiply (`ulong(a) * ulong(b)`)
 *     Solinas (`0x3D1u + (hi << 32)`) field arithmetic (zero uint4 pack/unpack)
 *   - 20-mul `u32` Limb-7 MSB sign oracle with exact mod-p fallback
 *   - Lane-0 30-bit `fe_inv_safegcd_vt` + `simd_broadcast_first` across 32 lanes
 *   - 32-lane `simd_shuffle_xor` butterfly batch inversion (64 threads/tg,
 *     32 walkers/thread => 1024 walkers per simdgroup inversion, 2048/tg)
 *   - Prefix products stored in canonical `pts_u4` planes 6..7 (threadgroup
 *     memory = 4,160 B for max AGX occupancy)
 *   - Canonical SoA `pts_buf` (8 uint4 planes) & `meta_buf` (22 uint32 planes)
 *     in `MTLResourceStorageModeShared` unified memory (zero-conversion memcpy)
 *   - Exact Wormhole V2 (0-M min-x bounce, canonical cycle exit, rare ticks,
 *     disjoint Full-DP 2^40.5 & Native Micro-DP 2^36 atomic ring)
 *   - Adaptive <= 28 ms GPU command-buffer sub-chunking for macOS TDR safety
 * ============================================================================ */

#define METAL_BLOCK_THREADS  64u
#define METAL_B_TH           48u
#define METAL_WALKERS_PER_TG (METAL_BLOCK_THREADS * METAL_B_TH) /* 3072u */

typedef struct {
    uint32_t num_walkers;
    uint32_t steps_per_dispatch;
    uint32_t dp_thresh_hi;
    uint32_t dp_thresh_lo;
    uint32_t micro_dp_hi;
    uint32_t micro_dp_lo;
    uint32_t enable_micro_dp;
    uint32_t k_br_mask;
    uint64_t batch_base;
    uint64_t max_trail_ticks;
    uint32_t sched_L;
    uint32_t sched_R;
    uint32_t sched_NbT;
    uint32_t sched_NbW;
    uint32_t sched_S;
    uint32_t sched_NV;
    uint32_t sched_tame_mode;
    uint32_t stage;
    uint32_t mark_offset;
    uint32_t mark_count;
} kng_metal_params_t;

typedef struct {
    id<MTLDevice>               device;
    id<MTLCommandQueue>         queue;
    id<MTLComputePipelineState> pso_spawn;
    id<MTLComputePipelineState> pso_walk;
    id<MTLComputePipelineState> pso_mark_dead;

    id<MTLBuffer> pts_buf;     /* num_walkers * 32 uint32_t (8 uint4 planes) */
    id<MTLBuffer> meta_buf;    /* num_walkers * 22 uint32_t (22 uint32 planes) */
    id<MTLBuffer> lut_buf;     /* KNG_LUT_WORDS uint32_t */
    id<MTLBuffer> sched_buf;   /* sched_word_count uint32_t */
    id<MTLBuffer> dp_ring_buf; /* sizeof(kng_output_ring_t) */

    kng_puzzle_config_t puzzle;
    kng_sched_meta_t    sched_meta;
    uint32_t            num_walkers;
    size_t              pts_words;
    size_t              meta_words;
    uint32_t            k_br_mask;
    uint64_t            max_trail_ticks;
    uint64_t            batch_base;
    uint32_t            max_steps_per_cmdbuf;
    bool                enable_micro_dp;
} kng_metal_ctx_t;

/* Embedded Metal Shading Language source (compiled at metal_create time) */
static NSString *const KNG_METAL_SHADER_SOURCE = @
"#include <metal_stdlib>\n"
"using namespace metal;\n"
"\n"
"constant uint K_SOL_LO = 977u;\n"
"\n"
"constant uint KNG_JUMP_COUNT     = 16u;\n"
"constant uint KNG_ESCAPE_COUNT   = 4u;\n"
"constant uint KNG_BRENT_COUNT    = 32u;\n"
"constant uint KNG_HOT_JUMP_TOT   = 20u;\n"
"constant uint KNG_LUT_TOT        = 52u;\n"
"constant uint KNG_SCHED_HDR      = 1148u;\n"
"\n"
"constant uint KNG_META_DL0       = 0u;\n"
"constant uint KNG_META_DL1       = 1u;\n"
"constant uint KNG_META_DL2       = 2u;\n"
"constant uint KNG_META_DL3       = 3u;\n"
"constant uint KNG_META_FLAGS     = 4u;\n"
"constant uint KNG_META_RARE_0    = 5u;\n"
"constant uint KNG_META_RARE_1    = 6u;\n"
"constant uint KNG_META_RARE_2    = 7u;\n"
"constant uint KNG_META_RARE_3    = 8u;\n"
"constant uint KNG_META_RARE_4    = 9u;\n"
"constant uint KNG_META_RARE_5    = 10u;\n"
"constant uint KNG_META_RARE_6    = 11u;\n"
"constant uint KNG_META_RARE_7    = 12u;\n"
"constant uint KNG_META_RARE_8    = 13u;\n"
"constant uint KNG_META_S0_0      = 14u;\n"
"constant uint KNG_META_S0_1      = 15u;\n"
"constant uint KNG_META_S0_2      = 16u;\n"
"constant uint KNG_META_S0_3      = 17u;\n"
"constant uint KNG_META_S0_4      = 18u;\n"
"constant uint KNG_META_S0_5      = 19u;\n"
"constant uint KNG_META_RNG_LO    = 20u;\n"
"constant uint KNG_META_RNG_HI    = 21u;\n"
"\n"
"constant uint KNG_MODE_NORM       = 0u;\n"
"constant uint KNG_MODE_CANON_FIND = 1u;\n"
"constant uint KNG_MODE_CANON_SEEK = 2u;\n"
"constant uint KNG_MODE_DEAD       = 3u;\n"
"constant uint KNG_MODE_CANON_ESC  = 4u;\n"
"\n"
"constant uint KNG_FULL_DP_RING_CAP  = 128u;\n"
"constant uint KNG_MICRO_DP_RING_CAP = 384u;\n"
"\n"
"struct Fe256 {\n"
"    uint d[8];\n"
"};\n"
"\n"
"struct S192 {\n"
"    uint w[6];\n"
"};\n"
"\n"
"struct JacPt {\n"
"    Fe256 x;\n"
"    Fe256 y;\n"
"    Fe256 z;\n"
"    uint inf;\n"
"};\n"
"\n"
"struct DivSteps15Out {\n"
"    int delta;\n"
"    int u;\n"
"    int v;\n"
"    int q;\n"
"    int r;\n"
"};\n"
"\n"
"struct DpRecord {\n"
"    uint x[8];\n"
"    uint s[6];\n"
"    int  a_cur;\n"
"    uint walker_id;\n"
"    uint steps_lo;\n"
"    uint steps_hi;\n"
"    uint is_micro;\n"
"    uint pad1;\n"
"};\n"
"\n"
"struct OutputRing {\n"
"    atomic_uint dp_count;\n"
"    atomic_uint ord_steps;\n"
"    atomic_uint esc_steps;\n"
"    atomic_uint brent_steps;\n"
"    atomic_uint seed_steps;\n"
"    atomic_uint ovf_respawns;\n"
"    atomic_uint micro_count;\n"
"    uint pad1;\n"
"    DpRecord dps[512];\n"
"};\n"
"\n"
"struct MetalParams {\n"
"    uint num_walkers;\n"
"    uint steps_per_dispatch;\n"
"    uint dp_thresh_hi;\n"
"    uint dp_thresh_lo;\n"
"    uint micro_dp_hi;\n"
"    uint micro_dp_lo;\n"
"    uint enable_micro_dp;\n"
"    uint k_br_mask;\n"
"    ulong batch_base;\n"
"    ulong max_trail_ticks;\n"
"    uint sched_L;\n"
"    uint sched_R;\n"
"    uint sched_NbT;\n"
"    uint sched_NbW;\n"
"    uint sched_S;\n"
"    uint sched_NV;\n"
"    uint sched_tame_mode;\n"
"    uint stage;\n"
"    uint mark_offset;\n"
"    uint mark_count;\n"
"};\n"
"\n"
"/* ==================== Flag & Index Helpers ==================== */\n"
"\n"
"inline int shl_i32(int x, uint k) {\n"
"    return int(uint(x) << k);\n"
"}\n"
"\n"
"inline uint kng_pack_flags_wh(\n"
"    uint mode, uint step_neg, uint eps_neg, int a0,\n"
"    uint esc_att, uint i_cur, uint j_next, uint needs_proj\n"
") {\n"
"    uint a_enc = uint(a0 + 16) & 0x1Fu;\n"
"    return (mode & 0x7u)\n"
"         | ((step_neg & 0x1u) << 3u)\n"
"         | ((eps_neg & 0x1u) << 4u)\n"
"         | (a_enc << 5u)\n"
"         | ((esc_att & 0x3u) << 10u)\n"
"         | ((i_cur & 0x3Fu) << 12u)\n"
"         | ((j_next & 0x3Fu) << 18u)\n"
"         | ((needs_proj & 0x1u) << 30u);\n"
"}\n"
"\n"
"inline uint kng_dead_flags() {\n"
"    return kng_pack_flags_wh(KNG_MODE_DEAD, 0u, 0u, 0, 0u, 0u, 0u, 0u);\n"
"}\n"
"\n"
"inline uint kng_flag_mode(uint f)     { return f & 0x7u; }\n"
"inline uint kng_flag_step_neg(uint f) { return (f >> 3u) & 0x1u; }\n"
"inline uint kng_flag_eps_neg(uint f)  { return (f >> 4u) & 0x1u; }\n"
"inline int  kng_flag_a0(uint f)       { return int((f >> 5u) & 0x1Fu) - 16; }\n"
"inline uint kng_flag_esc_att(uint f)  { return (f >> 10u) & 0x3u; }\n"
"inline uint kng_flag_i_cur(uint f)    { return (f >> 12u) & 0x3Fu; }\n"
"inline uint kng_flag_j_next(uint f)   { return (f >> 18u) & 0x3Fu; }\n"
"\n"
"inline uint kng_wh_main_j(uint x2, uint x3) {\n"
"    return (x2 ^ (x3 * 0x9E3779B9u)) & (KNG_JUMP_COUNT - 1u);\n"
"}\n"
"\n"
"inline uint kng_wh_esc_j(uint x0, uint x1, uint esc_att) {\n"
"    return KNG_JUMP_COUNT + (((x0 ^ (x1 * 0x9E3779B9u)) + esc_att) & (KNG_ESCAPE_COUNT - 1u));\n"
"}\n"
"\n"
"inline uint kng_wh_brent_j(uint x0, uint x1, uint reentry) {\n"
"    return KNG_HOT_JUMP_TOT + (((x0 ^ (x1 * 0x2545F491u)) + reentry) & (KNG_BRENT_COUNT - 1u));\n"
"}\n"
"\n"
"inline ulong kng_wh_state64(uint x0, uint x1, uint j_next, uint esc_att) {\n"
"    return (ulong(x1) << 32)\n"
"         | ulong(x0 & ~0x1FFu)\n"
"         | (ulong(esc_att & 0x3u) << 7)\n"
"         | ulong(j_next & 0x7Fu);\n"
"}\n"
"\n"
"/* ==================== Native AGX 8x32 Solinas Field Arithmetic ==================== */\n"
"\n"
"inline Fe256 fe_zero() { return Fe256{{0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u}}; }\n"
"inline Fe256 fe_one()  { return Fe256{{1u, 0u, 0u, 0u, 0u, 0u, 0u, 0u}}; }\n"
"\n"
"inline bool fe_is_zero(Fe256 a) {\n"
"    return (a.d[0] | a.d[1] | a.d[2] | a.d[3] | a.d[4] | a.d[5] | a.d[6] | a.d[7]) == 0u;\n"
"}\n"
"\n"
"inline bool fe_eq(Fe256 a, Fe256 b) {\n"
"    return ((a.d[0] ^ b.d[0]) | (a.d[1] ^ b.d[1]) | (a.d[2] ^ b.d[2]) | (a.d[3] ^ b.d[3]) |\n"
"            (a.d[4] ^ b.d[4]) | (a.d[5] ^ b.d[5]) | (a.d[6] ^ b.d[6]) | (a.d[7] ^ b.d[7])) == 0u;\n"
"}\n"
"\n"
"inline int fe_cmp(Fe256 a, Fe256 b) {\n"
"    if (a.d[7] != b.d[7]) return (a.d[7] < b.d[7]) ? -1 : 1;\n"
"    if (a.d[6] != b.d[6]) return (a.d[6] < b.d[6]) ? -1 : 1;\n"
"    if (a.d[5] != b.d[5]) return (a.d[5] < b.d[5]) ? -1 : 1;\n"
"    if (a.d[4] != b.d[4]) return (a.d[4] < b.d[4]) ? -1 : 1;\n"
"    if (a.d[3] != b.d[3]) return (a.d[3] < b.d[3]) ? -1 : 1;\n"
"    if (a.d[2] != b.d[2]) return (a.d[2] < b.d[2]) ? -1 : 1;\n"
"    if (a.d[1] != b.d[1]) return (a.d[1] < b.d[1]) ? -1 : 1;\n"
"    if (a.d[0] != b.d[0]) return (a.d[0] < b.d[0]) ? -1 : 1;\n"
"    return 0;\n"
"}\n"
"\n"
"inline Fe256 fe_norm(Fe256 a) {\n"
"    if (a.d[7] != 0xFFFFFFFFu) return a;\n"
"    if ((a.d[2] & a.d[3] & a.d[4] & a.d[5] & a.d[6]) != 0xFFFFFFFFu) return a;\n"
"    ulong s0 = ulong(a.d[0]) + K_SOL_LO;\n"
"    ulong s1 = ulong(a.d[1]) + 1UL + (s0 >> 32);\n"
"    if ((s1 >> 32) != 0UL) {\n"
"        return Fe256{{uint(s0), uint(s1), 0u, 0u, 0u, 0u, 0u, 0u}};\n"
"    }\n"
"    return a;\n"
"}\n"
"\n"
"inline Fe256 fe_add(Fe256 a, Fe256 b) {\n"
"    ulong s;\n"
"    s = ulong(a.d[0]) + ulong(b.d[0]);           uint r0 = uint(s); ulong c = s >> 32;\n"
"    s = ulong(a.d[1]) + ulong(b.d[1]) + c;       uint r1 = uint(s); c = s >> 32;\n"
"    s = ulong(a.d[2]) + ulong(b.d[2]) + c;       uint r2 = uint(s); c = s >> 32;\n"
"    s = ulong(a.d[3]) + ulong(b.d[3]) + c;       uint r3 = uint(s); c = s >> 32;\n"
"    s = ulong(a.d[4]) + ulong(b.d[4]) + c;       uint r4 = uint(s); c = s >> 32;\n"
"    s = ulong(a.d[5]) + ulong(b.d[5]) + c;       uint r5 = uint(s); c = s >> 32;\n"
"    s = ulong(a.d[6]) + ulong(b.d[6]) + c;       uint r6 = uint(s); c = s >> 32;\n"
"    s = ulong(a.d[7]) + ulong(b.d[7]) + c;       uint r7 = uint(s); c = s >> 32;\n"
"    if (c != 0UL) {\n"
"        ulong f = ulong(r0) + K_SOL_LO;          r0 = uint(f);\n"
"        f = (f >> 32) + ulong(r1) + 1UL;         r1 = uint(f); f >>= 32;\n"
"        f += ulong(r2); r2 = uint(f); f >>= 32;\n"
"        f += ulong(r3); r3 = uint(f); f >>= 32;\n"
"        f += ulong(r4); r4 = uint(f); f >>= 32;\n"
"        f += ulong(r5); r5 = uint(f); f >>= 32;\n"
"        f += ulong(r6); r6 = uint(f); f >>= 32;\n"
"        f += ulong(r7); r7 = uint(f);\n"
"    }\n"
"    return fe_norm(Fe256{{r0, r1, r2, r3, r4, r5, r6, r7}});\n"
"}\n"
"\n"
"inline Fe256 fe_sub(Fe256 a, Fe256 b) {\n"
"    ulong s, bw;\n"
"    s = ulong(a.d[0]) - ulong(b.d[0]);           uint r0 = uint(s); bw = (s >> 63) & 1UL;\n"
"    s = ulong(a.d[1]) - ulong(b.d[1]) - bw;      uint r1 = uint(s); bw = (s >> 63) & 1UL;\n"
"    s = ulong(a.d[2]) - ulong(b.d[2]) - bw;      uint r2 = uint(s); bw = (s >> 63) & 1UL;\n"
"    s = ulong(a.d[3]) - ulong(b.d[3]) - bw;      uint r3 = uint(s); bw = (s >> 63) & 1UL;\n"
"    s = ulong(a.d[4]) - ulong(b.d[4]) - bw;      uint r4 = uint(s); bw = (s >> 63) & 1UL;\n"
"    s = ulong(a.d[5]) - ulong(b.d[5]) - bw;      uint r5 = uint(s); bw = (s >> 63) & 1UL;\n"
"    s = ulong(a.d[6]) - ulong(b.d[6]) - bw;      uint r6 = uint(s); bw = (s >> 63) & 1UL;\n"
"    s = ulong(a.d[7]) - ulong(b.d[7]) - bw;      uint r7 = uint(s); bw = (s >> 63) & 1UL;\n"
"    if (bw != 0UL) {\n"
"        ulong qb;\n"
"        s = ulong(r0) - K_SOL_LO;                r0 = uint(s); qb = (s >> 63) & 1UL;\n"
"        s = ulong(r1) - 1UL - qb;                r1 = uint(s); qb = (s >> 63) & 1UL;\n"
"        s = ulong(r2) - qb;                      r2 = uint(s); qb = (s >> 63) & 1UL;\n"
"        s = ulong(r3) - qb;                      r3 = uint(s); qb = (s >> 63) & 1UL;\n"
"        s = ulong(r4) - qb;                      r4 = uint(s); qb = (s >> 63) & 1UL;\n"
"        s = ulong(r5) - qb;                      r5 = uint(s); qb = (s >> 63) & 1UL;\n"
"        s = ulong(r6) - qb;                      r6 = uint(s); qb = (s >> 63) & 1UL;\n"
"        s = ulong(r7) - qb;                      r7 = uint(s);\n"
"    }\n"
"    return fe_norm(Fe256{{r0, r1, r2, r3, r4, r5, r6, r7}});\n"
"}\n"
"\n"
"inline Fe256 fe_neg(Fe256 a) {\n"
"    if (fe_is_zero(a)) return a;\n"
"    return fe_sub(fe_zero(), a);\n"
"}\n"
"\n"
"inline Fe256 fe_reduce_512(\n"
"    uint t0, uint t1, uint t2,  uint t3,  uint t4,  uint t5,  uint t6,  uint t7,\n"
"    uint t8, uint t9, uint t10, uint t11, uint t12, uint t13, uint t14, uint t15\n"
") {\n"
"    ulong v, c;\n"
"    v = ulong(t0) + ulong(t8)  * 977UL;                  uint r0 = uint(v); c = v >> 32;\n"
"    v = ulong(t1) + ulong(t9)  * 977UL + ulong(t8)  + c; uint r1 = uint(v); c = v >> 32;\n"
"    v = ulong(t2) + ulong(t10) * 977UL + ulong(t9)  + c; uint r2 = uint(v); c = v >> 32;\n"
"    v = ulong(t3) + ulong(t11) * 977UL + ulong(t10) + c; uint r3 = uint(v); c = v >> 32;\n"
"    v = ulong(t4) + ulong(t12) * 977UL + ulong(t11) + c; uint r4 = uint(v); c = v >> 32;\n"
"    v = ulong(t5) + ulong(t13) * 977UL + ulong(t12) + c; uint r5 = uint(v); c = v >> 32;\n"
"    v = ulong(t6) + ulong(t14) * 977UL + ulong(t13) + c; uint r6 = uint(v); c = v >> 32;\n"
"    v = ulong(t7) + ulong(t15) * 977UL + ulong(t14) + c; uint r7 = uint(v); c = v >> 32;\n"
"    ulong hi = c + ulong(t15);\n"
"    ulong f = ulong(r0) + hi * 977UL;                    r0 = uint(f);\n"
"    f = (f >> 32) + ulong(r1) + hi;                      r1 = uint(f); f >>= 32;\n"
"    f += ulong(r2); r2 = uint(f); f >>= 32;\n"
"    f += ulong(r3); r3 = uint(f); f >>= 32;\n"
"    f += ulong(r4); r4 = uint(f); f >>= 32;\n"
"    f += ulong(r5); r5 = uint(f); f >>= 32;\n"
"    f += ulong(r6); r6 = uint(f); f >>= 32;\n"
"    f += ulong(r7); r7 = uint(f); f >>= 32;\n"
"    if (f != 0UL) {\n"
"        ulong g = ulong(r0) + f * 977UL;                 r0 = uint(g);\n"
"        g = (g >> 32) + ulong(r1) + f;                   r1 = uint(g); g >>= 32;\n"
"        g += ulong(r2); r2 = uint(g); g >>= 32;\n"
"        g += ulong(r3); r3 = uint(g); g >>= 32;\n"
"        g += ulong(r4); r4 = uint(g); g >>= 32;\n"
"        g += ulong(r5); r5 = uint(g); g >>= 32;\n"
"        g += ulong(r6); r6 = uint(g); g >>= 32;\n"
"        g += ulong(r7); r7 = uint(g);\n"
"    }\n"
"    return fe_norm(Fe256{{r0, r1, r2, r3, r4, r5, r6, r7}});\n"
"}\n"
"\n"
"#define MUL_TERM(x, y) do { ulong _p = ulong(x) * ulong(y); acc += (_p & 0xFFFFFFFFUL); c_hi += (_p >> 32); } while (0)\n"
"#define OFF_TERM(x, y) do { ulong _p = ulong(x) * ulong(y); off_lo += (_p & 0xFFFFFFFFUL); off_hi += (_p >> 32); } while (0)\n"
"\n"
"inline Fe256 fe_mul(Fe256 a, Fe256 b) {\n"
"    uint a0 = a.d[0], a1 = a.d[1], a2 = a.d[2], a3 = a.d[3];\n"
"    uint a4 = a.d[4], a5 = a.d[5], a6 = a.d[6], a7 = a.d[7];\n"
"    uint b0 = b.d[0], b1 = b.d[1], b2 = b.d[2], b3 = b.d[3];\n"
"    uint b4 = b.d[4], b5 = b.d[5], b6 = b.d[6], b7 = b.d[7];\n"
"    ulong acc = 0UL, c_hi;\n"
"    /* k = 0 */\n"
"    c_hi = 0UL; MUL_TERM(a0,b0);\n"
"    uint t0 = uint(acc); acc = (acc >> 32) + c_hi;\n"
"    /* k = 1 */\n"
"    c_hi = 0UL; MUL_TERM(a0,b1); MUL_TERM(a1,b0);\n"
"    uint t1 = uint(acc); acc = (acc >> 32) + c_hi;\n"
"    /* k = 2 */\n"
"    c_hi = 0UL; MUL_TERM(a0,b2); MUL_TERM(a1,b1); MUL_TERM(a2,b0);\n"
"    uint t2 = uint(acc); acc = (acc >> 32) + c_hi;\n"
"    /* k = 3 */\n"
"    c_hi = 0UL; MUL_TERM(a0,b3); MUL_TERM(a1,b2); MUL_TERM(a2,b1); MUL_TERM(a3,b0);\n"
"    uint t3 = uint(acc); acc = (acc >> 32) + c_hi;\n"
"    /* k = 4 */\n"
"    c_hi = 0UL; MUL_TERM(a0,b4); MUL_TERM(a1,b3); MUL_TERM(a2,b2); MUL_TERM(a3,b1); MUL_TERM(a4,b0);\n"
"    uint t4 = uint(acc); acc = (acc >> 32) + c_hi;\n"
"    /* k = 5 */\n"
"    c_hi = 0UL; MUL_TERM(a0,b5); MUL_TERM(a1,b4); MUL_TERM(a2,b3); MUL_TERM(a3,b2); MUL_TERM(a4,b1); MUL_TERM(a5,b0);\n"
"    uint t5 = uint(acc); acc = (acc >> 32) + c_hi;\n"
"    /* k = 6 */\n"
"    c_hi = 0UL; MUL_TERM(a0,b6); MUL_TERM(a1,b5); MUL_TERM(a2,b4); MUL_TERM(a3,b3); MUL_TERM(a4,b2); MUL_TERM(a5,b1); MUL_TERM(a6,b0);\n"
"    uint t6 = uint(acc); acc = (acc >> 32) + c_hi;\n"
"    /* k = 7 */\n"
"    c_hi = 0UL; MUL_TERM(a0,b7); MUL_TERM(a1,b6); MUL_TERM(a2,b5); MUL_TERM(a3,b4); MUL_TERM(a4,b3); MUL_TERM(a5,b2); MUL_TERM(a6,b1); MUL_TERM(a7,b0);\n"
"    uint t7 = uint(acc); acc = (acc >> 32) + c_hi;\n"
"    /* k = 8 */\n"
"    c_hi = 0UL; MUL_TERM(a1,b7); MUL_TERM(a2,b6); MUL_TERM(a3,b5); MUL_TERM(a4,b4); MUL_TERM(a5,b3); MUL_TERM(a6,b2); MUL_TERM(a7,b1);\n"
"    uint t8 = uint(acc); acc = (acc >> 32) + c_hi;\n"
"    /* k = 9 */\n"
"    c_hi = 0UL; MUL_TERM(a2,b7); MUL_TERM(a3,b6); MUL_TERM(a4,b5); MUL_TERM(a5,b4); MUL_TERM(a6,b3); MUL_TERM(a7,b2);\n"
"    uint t9 = uint(acc); acc = (acc >> 32) + c_hi;\n"
"    /* k = 10 */\n"
"    c_hi = 0UL; MUL_TERM(a3,b7); MUL_TERM(a4,b6); MUL_TERM(a5,b5); MUL_TERM(a6,b4); MUL_TERM(a7,b3);\n"
"    uint t10 = uint(acc); acc = (acc >> 32) + c_hi;\n"
"    /* k = 11 */\n"
"    c_hi = 0UL; MUL_TERM(a4,b7); MUL_TERM(a5,b6); MUL_TERM(a6,b5); MUL_TERM(a7,b4);\n"
"    uint t11 = uint(acc); acc = (acc >> 32) + c_hi;\n"
"    /* k = 12 */\n"
"    c_hi = 0UL; MUL_TERM(a5,b7); MUL_TERM(a6,b6); MUL_TERM(a7,b5);\n"
"    uint t12 = uint(acc); acc = (acc >> 32) + c_hi;\n"
"    /* k = 13 */\n"
"    c_hi = 0UL; MUL_TERM(a6,b7); MUL_TERM(a7,b6);\n"
"    uint t13 = uint(acc); acc = (acc >> 32) + c_hi;\n"
"    /* k = 14 */\n"
"    c_hi = 0UL; MUL_TERM(a7,b7);\n"
"    uint t14 = uint(acc); acc = (acc >> 32) + c_hi;\n"
"    uint t15 = uint(acc);\n"
"    return fe_reduce_512(t0, t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11, t12, t13, t14, t15);\n"
"}\n"
"\n"
"inline Fe256 fe_sqr(Fe256 a) {\n"
"    uint a0 = a.d[0], a1 = a.d[1], a2 = a.d[2], a3 = a.d[3];\n"
"    uint a4 = a.d[4], a5 = a.d[5], a6 = a.d[6], a7 = a.d[7];\n"
"    ulong acc = 0UL, c_hi, off_lo, off_hi;\n"
"    /* k = 0 */\n"
"    c_hi = 0UL; MUL_TERM(a0,a0);\n"
"    uint t0 = uint(acc); acc = (acc >> 32) + c_hi;\n"
"    /* k = 1 */\n"
"    off_lo = 0UL; off_hi = 0UL; OFF_TERM(a0,a1);\n"
"    c_hi = (off_hi << 1) + (off_lo >> 31); acc += (off_lo << 1) & 0xFFFFFFFFUL;\n"
"    uint t1 = uint(acc); acc = (acc >> 32) + c_hi;\n"
"    /* k = 2 */\n"
"    off_lo = 0UL; off_hi = 0UL; OFF_TERM(a0,a2);\n"
"    c_hi = (off_hi << 1) + (off_lo >> 31); acc += (off_lo << 1) & 0xFFFFFFFFUL;\n"
"    MUL_TERM(a1,a1);\n"
"    uint t2 = uint(acc); acc = (acc >> 32) + c_hi;\n"
"    /* k = 3 */\n"
"    off_lo = 0UL; off_hi = 0UL; OFF_TERM(a0,a3); OFF_TERM(a1,a2);\n"
"    c_hi = (off_hi << 1) + (off_lo >> 31); acc += (off_lo << 1) & 0xFFFFFFFFUL;\n"
"    uint t3 = uint(acc); acc = (acc >> 32) + c_hi;\n"
"    /* k = 4 */\n"
"    off_lo = 0UL; off_hi = 0UL; OFF_TERM(a0,a4); OFF_TERM(a1,a3);\n"
"    c_hi = (off_hi << 1) + (off_lo >> 31); acc += (off_lo << 1) & 0xFFFFFFFFUL;\n"
"    MUL_TERM(a2,a2);\n"
"    uint t4 = uint(acc); acc = (acc >> 32) + c_hi;\n"
"    /* k = 5 */\n"
"    off_lo = 0UL; off_hi = 0UL; OFF_TERM(a0,a5); OFF_TERM(a1,a4); OFF_TERM(a2,a3);\n"
"    c_hi = (off_hi << 1) + (off_lo >> 31); acc += (off_lo << 1) & 0xFFFFFFFFUL;\n"
"    uint t5 = uint(acc); acc = (acc >> 32) + c_hi;\n"
"    /* k = 6 */\n"
"    off_lo = 0UL; off_hi = 0UL; OFF_TERM(a0,a6); OFF_TERM(a1,a5); OFF_TERM(a2,a4);\n"
"    c_hi = (off_hi << 1) + (off_lo >> 31); acc += (off_lo << 1) & 0xFFFFFFFFUL;\n"
"    MUL_TERM(a3,a3);\n"
"    uint t6 = uint(acc); acc = (acc >> 32) + c_hi;\n"
"    /* k = 7 */\n"
"    off_lo = 0UL; off_hi = 0UL; OFF_TERM(a0,a7); OFF_TERM(a1,a6); OFF_TERM(a2,a5); OFF_TERM(a3,a4);\n"
"    c_hi = (off_hi << 1) + (off_lo >> 31); acc += (off_lo << 1) & 0xFFFFFFFFUL;\n"
"    uint t7 = uint(acc); acc = (acc >> 32) + c_hi;\n"
"    /* k = 8 */\n"
"    off_lo = 0UL; off_hi = 0UL; OFF_TERM(a1,a7); OFF_TERM(a2,a6); OFF_TERM(a3,a5);\n"
"    c_hi = (off_hi << 1) + (off_lo >> 31); acc += (off_lo << 1) & 0xFFFFFFFFUL;\n"
"    MUL_TERM(a4,a4);\n"
"    uint t8 = uint(acc); acc = (acc >> 32) + c_hi;\n"
"    /* k = 9 */\n"
"    off_lo = 0UL; off_hi = 0UL; OFF_TERM(a2,a7); OFF_TERM(a3,a6); OFF_TERM(a4,a5);\n"
"    c_hi = (off_hi << 1) + (off_lo >> 31); acc += (off_lo << 1) & 0xFFFFFFFFUL;\n"
"    uint t9 = uint(acc); acc = (acc >> 32) + c_hi;\n"
"    /* k = 10 */\n"
"    off_lo = 0UL; off_hi = 0UL; OFF_TERM(a3,a7); OFF_TERM(a4,a6);\n"
"    c_hi = (off_hi << 1) + (off_lo >> 31); acc += (off_lo << 1) & 0xFFFFFFFFUL;\n"
"    MUL_TERM(a5,a5);\n"
"    uint t10 = uint(acc); acc = (acc >> 32) + c_hi;\n"
"    /* k = 11 */\n"
"    off_lo = 0UL; off_hi = 0UL; OFF_TERM(a4,a7); OFF_TERM(a5,a6);\n"
"    c_hi = (off_hi << 1) + (off_lo >> 31); acc += (off_lo << 1) & 0xFFFFFFFFUL;\n"
"    uint t11 = uint(acc); acc = (acc >> 32) + c_hi;\n"
"    /* k = 12 */\n"
"    off_lo = 0UL; off_hi = 0UL; OFF_TERM(a5,a7);\n"
"    c_hi = (off_hi << 1) + (off_lo >> 31); acc += (off_lo << 1) & 0xFFFFFFFFUL;\n"
"    MUL_TERM(a6,a6);\n"
"    uint t12 = uint(acc); acc = (acc >> 32) + c_hi;\n"
"    /* k = 13 */\n"
"    off_lo = 0UL; off_hi = 0UL; OFF_TERM(a6,a7);\n"
"    c_hi = (off_hi << 1) + (off_lo >> 31); acc += (off_lo << 1) & 0xFFFFFFFFUL;\n"
"    uint t13 = uint(acc); acc = (acc >> 32) + c_hi;\n"
"    /* k = 14 */\n"
"    c_hi = 0UL; MUL_TERM(a7,a7);\n"
"    uint t14 = uint(acc); acc = (acc >> 32) + c_hi;\n"
"    uint t15 = uint(acc);\n"
"    return fe_reduce_512(t0, t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11, t12, t13, t14, t15);\n"
"}\n"
"#undef MUL_TERM\n"
"#undef OFF_TERM\n"
"\n"
"/* 30-bit SafeGCD Variable-Time Inversion (ported from kng_webgpu.wgsl:1819-2074) */\n"
"inline DivSteps15Out safegcd_divsteps15_vt(int delta_in, uint f0_in, uint g0_in) {\n"
"    int delta = delta_in;\n"
"    uint f0 = f0_in, g0 = g0_in;\n"
"    int u = 1, v = 0, q = 0, r = 1;\n"
"    for (uint step = 0u; step < 15u; ++step) {\n"
"        bool odd = (g0 & 1u) != 0u;\n"
"        bool swp = odd && (delta > 0);\n"
"        uint neg_f = odd ? f0 : 0u;\n"
"        uint signed_f = swp ? (0u - neg_f) : neg_f;\n"
"        uint next_f0 = swp ? g0 : f0;\n"
"        uint next_g0 = (g0 + signed_f) >> 1u;\n"
"        delta = (swp ? -delta : delta) + 1;\n"
"        int u_add = odd ? u : 0;\n"
"        int v_add = odd ? v : 0;\n"
"        int next_q = swp ? (q - u) : (q + u_add);\n"
"        int next_r = swp ? (r - v) : (r + v_add);\n"
"        u = shl_i32(swp ? q : u, 1u);\n"
"        v = shl_i32(swp ? r : v, 1u);\n"
"        q = next_q; r = next_r;\n"
"        f0 = next_f0; g0 = next_g0;\n"
"    }\n"
"    return DivSteps15Out{delta, u, v, q, r};\n"
"}\n"
"\n"
"inline Fe256 fe_inv_safegcd_vt(Fe256 a_in) {\n"
"    Fe256 a = fe_norm(a_in);\n"
"    if (fe_is_zero(a)) return fe_zero();\n"
"    int f0 = 0x7c2f, f1 = 0x7fff, f2 = 0x7ffb, f3 = 0x7fff, f4 = 0x7fff, f5 = 0x7fff;\n"
"    int f6 = 0x7fff, f7 = 0x7fff, f8 = 0x7fff, f9 = 0x7fff, f10 = 0x7fff, f11 = 0x7fff;\n"
"    int f12 = 0x7fff, f13 = 0x7fff, f14 = 0x7fff, f15 = 0x7fff, f16 = 0x7fff, f17 = 1;\n"
"    int g0  = int(a.d[0] & 0x7fffu);\n"
"    int g1  = int((a.d[0] >> 15u) & 0x7fffu);\n"
"    int g2  = int(((a.d[0] >> 30u) | (a.d[1] << 2u)) & 0x7fffu);\n"
"    int g3  = int((a.d[1] >> 13u) & 0x7fffu);\n"
"    int g4  = int(((a.d[1] >> 28u) | (a.d[2] << 4u)) & 0x7fffu);\n"
"    int g5  = int((a.d[2] >> 11u) & 0x7fffu);\n"
"    int g6  = int(((a.d[2] >> 26u) | (a.d[3] << 6u)) & 0x7fffu);\n"
"    int g7  = int((a.d[3] >> 9u) & 0x7fffu);\n"
"    int g8  = int(((a.d[3] >> 24u) | (a.d[4] << 8u)) & 0x7fffu);\n"
"    int g9  = int((a.d[4] >> 7u) & 0x7fffu);\n"
"    int g10 = int(((a.d[4] >> 22u) | (a.d[5] << 10u)) & 0x7fffu);\n"
"    int g11 = int((a.d[5] >> 5u) & 0x7fffu);\n"
"    int g12 = int(((a.d[5] >> 20u) | (a.d[6] << 12u)) & 0x7fffu);\n"
"    int g13 = int((a.d[6] >> 3u) & 0x7fffu);\n"
"    int g14 = int(((a.d[6] >> 18u) | (a.d[7] << 14u)) & 0x7fffu);\n"
"    int g15 = int((a.d[7] >> 1u) & 0x7fffu);\n"
"    int g16 = int((a.d[7] >> 16u) & 0x7fffu);\n"
"    int g17 = int(a.d[7] >> 31u);\n"
"    int d0 = 0, d1 = 0, d2 = 0, d3 = 0, d4 = 0, d5 = 0;\n"
"    int d6 = 0, d7 = 0, d8 = 0, d9 = 0, d10 = 0, d11 = 0;\n"
"    int d12 = 0, d13 = 0, d14 = 0, d15 = 0, d16 = 0, d17 = 0;\n"
"    int e0 = 1, e1 = 0, e2 = 0, e3 = 0, e4 = 0, e5 = 0;\n"
"    int e6 = 0, e7 = 0, e8 = 0, e9 = 0, e10 = 0, e11 = 0;\n"
"    int e12 = 0, e13 = 0, e14 = 0, e15 = 0, e16 = 0, e17 = 0;\n"
"    int delta = 1;\n"
"    for (uint batch = 0u; batch < 50u; ++batch) {\n"
"        int g_or = g0|g1|g2|g3|g4|g5|g6|g7|g8|g9|g10|g11|g12|g13|g14|g15|g16|g17;\n"
"        if (g_or == 0) break;\n"
"        DivSteps15Out ds = safegcd_divsteps15_vt(delta, uint(f0), uint(g0));\n"
"        delta = ds.delta;\n"
"        int u = ds.u, v = ds.v, q = ds.q, r = ds.r;\n"
"        int cf = ((u * f0) + (v * g0)) >> 15;\n"
"        int cg = ((q * f0) + (r * g0)) >> 15;\n"
"        cf += u * f1  + v * g1;  cg += q * f1  + r * g1;  f0  = cf & 0x7fff; g0  = cg & 0x7fff; cf >>= 15; cg >>= 15;\n"
"        cf += u * f2  + v * g2;  cg += q * f2  + r * g2;  f1  = cf & 0x7fff; g1  = cg & 0x7fff; cf >>= 15; cg >>= 15;\n"
"        cf += u * f3  + v * g3;  cg += q * f3  + r * g3;  f2  = cf & 0x7fff; g2  = cg & 0x7fff; cf >>= 15; cg >>= 15;\n"
"        cf += u * f4  + v * g4;  cg += q * f4  + r * g4;  f3  = cf & 0x7fff; g3  = cg & 0x7fff; cf >>= 15; cg >>= 15;\n"
"        cf += u * f5  + v * g5;  cg += q * f5  + r * g5;  f4  = cf & 0x7fff; g4  = cg & 0x7fff; cf >>= 15; cg >>= 15;\n"
"        cf += u * f6  + v * g6;  cg += q * f6  + r * g6;  f5  = cf & 0x7fff; g5  = cg & 0x7fff; cf >>= 15; cg >>= 15;\n"
"        cf += u * f7  + v * g7;  cg += q * f7  + r * g7;  f6  = cf & 0x7fff; g6  = cg & 0x7fff; cf >>= 15; cg >>= 15;\n"
"        cf += u * f8  + v * g8;  cg += q * f8  + r * g8;  f7  = cf & 0x7fff; g7  = cg & 0x7fff; cf >>= 15; cg >>= 15;\n"
"        cf += u * f9  + v * g9;  cg += q * f9  + r * g9;  f8  = cf & 0x7fff; g8  = cg & 0x7fff; cf >>= 15; cg >>= 15;\n"
"        cf += u * f10 + v * g10; cg += q * f10 + r * g10; f9  = cf & 0x7fff; g9  = cg & 0x7fff; cf >>= 15; cg >>= 15;\n"
"        cf += u * f11 + v * g11; cg += q * f11 + r * g11; f10 = cf & 0x7fff; g10 = cg & 0x7fff; cf >>= 15; cg >>= 15;\n"
"        cf += u * f12 + v * g12; cg += q * f12 + r * g12; f11 = cf & 0x7fff; g11 = cg & 0x7fff; cf >>= 15; cg >>= 15;\n"
"        cf += u * f13 + v * g13; cg += q * f13 + r * g13; f12 = cf & 0x7fff; g12 = cg & 0x7fff; cf >>= 15; cg >>= 15;\n"
"        cf += u * f14 + v * g14; cg += q * f14 + r * g14; f13 = cf & 0x7fff; g13 = cg & 0x7fff; cf >>= 15; cg >>= 15;\n"
"        cf += u * f15 + v * g15; cg += q * f15 + r * g15; f14 = cf & 0x7fff; g14 = cg & 0x7fff; cf >>= 15; cg >>= 15;\n"
"        cf += u * f16 + v * g16; cg += q * f16 + r * g16; f15 = cf & 0x7fff; g15 = cg & 0x7fff; cf >>= 15; cg >>= 15;\n"
"        cf += u * f17 + v * g17; cg += q * f17 + r * g17; f16 = cf & 0x7fff; g16 = cg & 0x7fff; cf >>= 15; cg >>= 15;\n"
"        f17 = cf; g17 = cg;\n"
"        int sd = (d17 < 0) ? -1 : 0;\n"
"        int se = (e17 < 0) ? -1 : 0;\n"
"        int md_init = (u & sd) + (v & se);\n"
"        int me_init = (q & sd) + (r & se);\n"
"        int cd = (u * d0) + (v * e0);\n"
"        int ce = (q * d0) + (r * e0);\n"
"        int md_adj = int((uint(md_init) - (0x3531u * uint(cd))) & 0x7fffu);\n"
"        int me_adj = int((uint(me_init) - (0x3531u * uint(ce))) & 0x7fffu);\n"
"        int md = md_init - md_adj;\n"
"        int me = me_init - me_adj;\n"
"        cd = (cd - (md * 977)) >> 15;\n"
"        ce = (ce - (me * 977)) >> 15;\n"
"        cd += u * d1  + v * e1;  ce += q * d1  + r * e1;  d0  = cd & 0x7fff; e0  = ce & 0x7fff; cd >>= 15; ce >>= 15;\n"
"        cd += u * d2  + v * e2 - md * 4; ce += q * d2 + r * e2 - me * 4; d1 = cd & 0x7fff; e1 = ce & 0x7fff; cd >>= 15; ce >>= 15;\n"
"        cd += u * d3  + v * e3;  ce += q * d3  + r * e3;  d2  = cd & 0x7fff; e2  = ce & 0x7fff; cd >>= 15; ce >>= 15;\n"
"        cd += u * d4  + v * e4;  ce += q * d4  + r * e4;  d3  = cd & 0x7fff; e3  = ce & 0x7fff; cd >>= 15; ce >>= 15;\n"
"        cd += u * d5  + v * e5;  ce += q * d5  + r * e5;  d4  = cd & 0x7fff; e4  = ce & 0x7fff; cd >>= 15; ce >>= 15;\n"
"        cd += u * d6  + v * e6;  ce += q * d6  + r * e6;  d5  = cd & 0x7fff; e5  = ce & 0x7fff; cd >>= 15; ce >>= 15;\n"
"        cd += u * d7  + v * e7;  ce += q * d7  + r * e7;  d6  = cd & 0x7fff; e6  = ce & 0x7fff; cd >>= 15; ce >>= 15;\n"
"        cd += u * d8  + v * e8;  ce += q * d8  + r * e8;  d7  = cd & 0x7fff; e7  = ce & 0x7fff; cd >>= 15; ce >>= 15;\n"
"        cd += u * d9  + v * e9;  ce += q * d9  + r * e9;  d8  = cd & 0x7fff; e8  = ce & 0x7fff; cd >>= 15; ce >>= 15;\n"
"        cd += u * d10 + v * e10; ce += q * d10 + r * e10; d9  = cd & 0x7fff; e9  = ce & 0x7fff; cd >>= 15; ce >>= 15;\n"
"        cd += u * d11 + v * e11; ce += q * d11 + r * e11; d10 = cd & 0x7fff; e10 = ce & 0x7fff; cd >>= 15; ce >>= 15;\n"
"        cd += u * d12 + v * e12; ce += q * d12 + r * e12; d11 = cd & 0x7fff; e11 = ce & 0x7fff; cd >>= 15; ce >>= 15;\n"
"        cd += u * d13 + v * e13; ce += q * d13 + r * e13; d12 = cd & 0x7fff; e12 = ce & 0x7fff; cd >>= 15; ce >>= 15;\n"
"        cd += u * d14 + v * e14; ce += q * d14 + r * e14; d13 = cd & 0x7fff; e13 = ce & 0x7fff; cd >>= 15; ce >>= 15;\n"
"        cd += u * d15 + v * e15; ce += q * d15 + r * e15; d14 = cd & 0x7fff; e14 = ce & 0x7fff; cd >>= 15; ce >>= 15;\n"
"        cd += u * d16 + v * e16; ce += q * d16 + r * e16; d15 = cd & 0x7fff; e15 = ce & 0x7fff; cd >>= 15; ce >>= 15;\n"
"        cd += u * d17 + v * e17 + md * 2; ce += q * d17 + r * e17 + me * 2; d16 = cd & 0x7fff; e16 = ce & 0x7fff; cd >>= 15; ce >>= 15;\n"
"        d17 = cd; e17 = ce;\n"
"    }\n"
"    if (d17 < 0) {\n"
"        int p = d0 + 0x7c2f; d0 = p & 0x7fff; p >>= 15;\n"
"        p += d1 + 0x7fff; d1 = p & 0x7fff; p >>= 15;\n"
"        p += d2 + 0x7ffb; d2 = p & 0x7fff; p >>= 15;\n"
"        p += d3 + 0x7fff; d3 = p & 0x7fff; p >>= 15;\n"
"        p += d4 + 0x7fff; d4 = p & 0x7fff; p >>= 15;\n"
"        p += d5 + 0x7fff; d5 = p & 0x7fff; p >>= 15;\n"
"        p += d6 + 0x7fff; d6 = p & 0x7fff; p >>= 15;\n"
"        p += d7 + 0x7fff; d7 = p & 0x7fff; p >>= 15;\n"
"        p += d8 + 0x7fff; d8 = p & 0x7fff; p >>= 15;\n"
"        p += d9 + 0x7fff; d9 = p & 0x7fff; p >>= 15;\n"
"        p += d10 + 0x7fff; d10 = p & 0x7fff; p >>= 15;\n"
"        p += d11 + 0x7fff; d11 = p & 0x7fff; p >>= 15;\n"
"        p += d12 + 0x7fff; d12 = p & 0x7fff; p >>= 15;\n"
"        p += d13 + 0x7fff; d13 = p & 0x7fff; p >>= 15;\n"
"        p += d14 + 0x7fff; d14 = p & 0x7fff; p >>= 15;\n"
"        p += d15 + 0x7fff; d15 = p & 0x7fff; p >>= 15;\n"
"        p += d16 + 0x7fff; d16 = p & 0x7fff; p >>= 15;\n"
"        d17 = p + d17 + 1;\n"
"    }\n"
"    if (f17 < 0) {\n"
"        int n = 0;\n"
"        n -= d0; d0 = n & 0x7fff; n >>= 15; n -= d1; d1 = n & 0x7fff; n >>= 15;\n"
"        n -= d2; d2 = n & 0x7fff; n >>= 15; n -= d3; d3 = n & 0x7fff; n >>= 15;\n"
"        n -= d4; d4 = n & 0x7fff; n >>= 15; n -= d5; d5 = n & 0x7fff; n >>= 15;\n"
"        n -= d6; d6 = n & 0x7fff; n >>= 15; n -= d7; d7 = n & 0x7fff; n >>= 15;\n"
"        n -= d8; d8 = n & 0x7fff; n >>= 15; n -= d9; d9 = n & 0x7fff; n >>= 15;\n"
"        n -= d10; d10 = n & 0x7fff; n >>= 15; n -= d11; d11 = n & 0x7fff; n >>= 15;\n"
"        n -= d12; d12 = n & 0x7fff; n >>= 15; n -= d13; d13 = n & 0x7fff; n >>= 15;\n"
"        n -= d14; d14 = n & 0x7fff; n >>= 15; n -= d15; d15 = n & 0x7fff; n >>= 15;\n"
"        n -= d16; d16 = n & 0x7fff; n >>= 15; d17 = n - d17;\n"
"    }\n"
"    if (d17 < 0) {\n"
"        int p = d0 + 0x7c2f; d0 = p & 0x7fff; p >>= 15;\n"
"        p += d1 + 0x7fff; d1 = p & 0x7fff; p >>= 15;\n"
"        p += d2 + 0x7ffb; d2 = p & 0x7fff; p >>= 15;\n"
"        p += d3 + 0x7fff; d3 = p & 0x7fff; p >>= 15;\n"
"        p += d4 + 0x7fff; d4 = p & 0x7fff; p >>= 15;\n"
"        p += d5 + 0x7fff; d5 = p & 0x7fff; p >>= 15;\n"
"        p += d6 + 0x7fff; d6 = p & 0x7fff; p >>= 15;\n"
"        p += d7 + 0x7fff; d7 = p & 0x7fff; p >>= 15;\n"
"        p += d8 + 0x7fff; d8 = p & 0x7fff; p >>= 15;\n"
"        p += d9 + 0x7fff; d9 = p & 0x7fff; p >>= 15;\n"
"        p += d10 + 0x7fff; d10 = p & 0x7fff; p >>= 15;\n"
"        p += d11 + 0x7fff; d11 = p & 0x7fff; p >>= 15;\n"
"        p += d12 + 0x7fff; d12 = p & 0x7fff; p >>= 15;\n"
"        p += d13 + 0x7fff; d13 = p & 0x7fff; p >>= 15;\n"
"        p += d14 + 0x7fff; d14 = p & 0x7fff; p >>= 15;\n"
"        p += d15 + 0x7fff; d15 = p & 0x7fff; p >>= 15;\n"
"        p += d16 + 0x7fff; d16 = p & 0x7fff; p >>= 15;\n"
"        d17 = p + d17 + 1;\n"
"    }\n"
"    uint out0 = uint(d0) | (uint(d1) << 15u) | (uint(d2) << 30u);\n"
"    uint out1 = (uint(d2) >> 2u) | (uint(d3) << 13u) | (uint(d4) << 28u);\n"
"    uint out2 = (uint(d4) >> 4u) | (uint(d5) << 11u) | (uint(d6) << 26u);\n"
"    uint out3 = (uint(d6) >> 6u) | (uint(d7) << 9u) | (uint(d8) << 24u);\n"
"    uint out4 = (uint(d8) >> 8u) | (uint(d9) << 7u) | (uint(d10) << 22u);\n"
"    uint out5 = (uint(d10) >> 10u) | (uint(d11) << 5u) | (uint(d12) << 20u);\n"
"    uint out6 = (uint(d12) >> 12u) | (uint(d13) << 3u) | (uint(d14) << 18u);\n"
"    uint out7 = (uint(d14) >> 14u) | (uint(d15) << 1u) | (uint(d16) << 16u) | (uint(d17) << 31u);\n"
"    return fe_norm(Fe256{{out0, out1, out2, out3, out4, out5, out6, out7}});\n"
"}\n"
"\n"
"inline bool fe_le_half_p(Fe256 y) {\n"
"    if (y.d[7] != 0x7FFFFFFFu) return y.d[7] < 0x7FFFFFFFu;\n"
"    if ((y.d[1] & y.d[2] & y.d[3] & y.d[4] & y.d[5] & y.d[6]) != 0xFFFFFFFFu) return true;\n"
"    return y.d[0] <= 0x7FFFFE17u;\n"
"}\n"
"\n"
"/* 20-mul u32 Limb-7 MSB Sign Oracle (ported from kng_webgpu.wgsl:2471-2497) */\n"
"inline int fe_limb7_msb_sign(Fe256 jy, Fe256 a, Fe256 b) {\n"
"    uint a0 = a.d[0], a1 = a.d[1], a2 = a.d[2], a3 = a.d[3];\n"
"    uint a4 = a.d[4], a5 = a.d[5], a6 = a.d[6], a7 = a.d[7];\n"
"    uint b0 = b.d[0], b1 = b.d[1], b2 = b.d[2], b3 = b.d[3];\n"
"    uint b4 = b.d[4], b5 = b.d[5], b6 = b.d[6], b7 = b.d[7];\n"
"    uint w7 = jy.d[7]\n"
"        + (a0 * b7) + (a1 * b6) + (a2 * b5) + (a3 * b4)\n"
"        + (a4 * b3) + (a5 * b2) + (a6 * b1) + (a7 * b0)\n"
"        + mulhi(a0, b6) + mulhi(a1, b5) + mulhi(a2, b4)\n"
"        + mulhi(a3, b3) + mulhi(a4, b2) + mulhi(a5, b1)\n"
"        + mulhi(a6, b0) + mulhi(a6, b7) + mulhi(a7, b6);\n"
"    uint p77_lo = a7 * b7;\n"
"    uint p77_hi = mulhi(a7, b7);\n"
"    w7 += p77_lo + (p77_hi * 977u) + mulhi(p77_lo, 977u);\n"
"    if (((w7 + 2048u) & 0x7FFFFFFFu) <= 2048u) {\n"
"        Fe256 y = fe_neg(fe_add(jy, fe_mul(a, b)));\n"
"        if (fe_is_zero(y)) return 0;\n"
"        return fe_le_half_p(y) ? 1 : -1;\n"
"    }\n"
"    return (w7 >= 0x80000000u) ? 1 : -1;\n"
"}\n"
"\n"
"/* ==================== Memory Load/Store Helpers ==================== */\n"
"\n"
"inline Fe256 fe_load_lut(device const uint *lut, uint word_off) {\n"
"    return Fe256{{\n"
"        lut[word_off + 0u], lut[word_off + 1u], lut[word_off + 2u], lut[word_off + 3u],\n"
"        lut[word_off + 4u], lut[word_off + 5u], lut[word_off + 6u], lut[word_off + 7u]\n"
"    }};\n"
"}\n"
"\n"
"inline void load_jump_lut(device const uint *lut, uint j, thread Fe256 &jx, thread Fe256 &jy, thread ulong2 &jm) {\n"
"    uint x_off = 0u, y_off = 4096u, m_off = 8192u, idx = j;\n"
"    if (j >= KNG_HOT_JUMP_TOT) {\n"
"        idx = (j - KNG_HOT_JUMP_TOT) & (KNG_BRENT_COUNT - 1u);\n"
"        x_off = 11520u; y_off = 11776u; m_off = 12032u;\n"
"    } else if (j >= KNG_JUMP_COUNT) {\n"
"        idx = (j - KNG_JUMP_COUNT) & (KNG_ESCAPE_COUNT - 1u);\n"
"        x_off = 10240u; y_off = 10752u; m_off = 11264u;\n"
"    } else {\n"
"        idx = j & (KNG_JUMP_COUNT - 1u);\n"
"    }\n"
"    jx = fe_load_lut(lut, x_off + idx * 8u);\n"
"    jy = fe_load_lut(lut, y_off + idx * 8u);\n"
"    uint mo = m_off + idx * 4u;\n"
"    jm = ulong2(ulong(lut[mo + 0u]) | (ulong(lut[mo + 1u]) << 32),\n"
"                ulong(lut[mo + 2u]) | (ulong(lut[mo + 3u]) << 32));\n"
"}\n"
"\n"
"inline Fe256 pt_load(device const uint4 *pts_u4, uint plane, uint stride, uint idx) {\n"
"    uint4 lo = pts_u4[plane * stride + idx];\n"
"    uint4 hi = pts_u4[(plane + 1u) * stride + idx];\n"
"    return Fe256{{lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w}};\n"
"}\n"
"\n"
"inline void pt_store(device uint4 *pts_u4, uint plane, uint stride, uint idx, Fe256 a) {\n"
"    pts_u4[plane * stride + idx] = uint4(a.d[0], a.d[1], a.d[2], a.d[3]);\n"
"    pts_u4[(plane + 1u) * stride + idx] = uint4(a.d[4], a.d[5], a.d[6], a.d[7]);\n"
"}\n"
"\n"
"inline Fe256 fe_simd_xor(Fe256 v, ushort mask) {\n"
"    return Fe256{{\n"
"        simd_shuffle_xor(v.d[0], mask),\n"
"        simd_shuffle_xor(v.d[1], mask),\n"
"        simd_shuffle_xor(v.d[2], mask),\n"
"        simd_shuffle_xor(v.d[3], mask),\n"
"        simd_shuffle_xor(v.d[4], mask),\n"
"        simd_shuffle_xor(v.d[5], mask),\n"
"        simd_shuffle_xor(v.d[6], mask),\n"
"        simd_shuffle_xor(v.d[7], mask)\n"
"    }};\n"
"}\n"
"\n"
"/* ==================== 192-bit Scalar Helpers ==================== */\n"
"\n"
"inline S192 s192_zero() { return S192{{0u, 0u, 0u, 0u, 0u, 0u}}; }\n"
"inline S192 s192_from_u32(uint v) { return S192{{v, 0u, 0u, 0u, 0u, 0u}}; }\n"
"inline bool s192_is_neg(S192 a) { return (a.w[5] & 0x80000000u) != 0u; }\n"
"inline bool s192_is_zero(S192 a) { return (a.w[0]|a.w[1]|a.w[2]|a.w[3]|a.w[4]|a.w[5]) == 0u; }\n"
"\n"
"inline S192 s192_neg(S192 a) {\n"
"    S192 r; ulong c = 1UL;\n"
"    for (int i = 0; i < 6; ++i) { ulong s = ulong(~a.w[i]) + c; r.w[i] = uint(s); c = s >> 32; }\n"
"    return r;\n"
"}\n"
"\n"
"inline S192 s192_add(S192 a, S192 b) {\n"
"    S192 r; ulong c = 0UL;\n"
"    for (int i = 0; i < 6; ++i) { ulong s = ulong(a.w[i]) + ulong(b.w[i]) + c; r.w[i] = uint(s); c = s >> 32; }\n"
"    return r;\n"
"}\n"
"\n"
"inline S192 s192_sub(S192 a, S192 b) {\n"
"    S192 r; ulong bw = 0UL;\n"
"    for (int i = 0; i < 6; ++i) { ulong s = ulong(a.w[i]) - ulong(b.w[i]) - bw; r.w[i] = uint(s); bw = (s >> 63) & 1UL; }\n"
"    return r;\n"
"}\n"
"\n"
"inline S192 s192_mul_u32(S192 a, uint m) {\n"
"    S192 r; ulong c = 0UL;\n"
"    for (int i = 0; i < 6; ++i) { ulong p = ulong(a.w[i]) * ulong(m) + c; r.w[i] = uint(p); c = p >> 32; }\n"
"    return r;\n"
"}\n"
"\n"
"inline S192 s192_udiv_u32(S192 a, uint d) {\n"
"    S192 q = s192_zero(); ulong rem = 0UL;\n"
"    for (int i = 5; i >= 0; --i) { ulong cur = (rem << 32) | ulong(a.w[i]); q.w[i] = uint(cur / ulong(d)); rem = cur % ulong(d); }\n"
"    return q;\n"
"}\n"
"\n"
"inline uint s192_umod_u32(S192 a, uint d) {\n"
"    ulong rem = 0UL;\n"
"    for (int i = 5; i >= 0; --i) { ulong cur = (rem << 32) | ulong(a.w[i]); rem = cur % ulong(d); }\n"
"    return uint(rem);\n"
"}\n"
"\n"
"inline int s192_cmp_u(S192 a, S192 b) {\n"
"    for (int i = 5; i >= 0; --i) { if (a.w[i] != b.w[i]) return (a.w[i] < b.w[i]) ? -1 : 1; }\n"
"    return 0;\n"
"}\n"
"\n"
"inline S192 s192_mask_below(S192 cand, S192 lim) {\n"
"    int top = 5;\n"
"    while (top > 0 && lim.w[top] == 0u) --top;\n"
"    S192 out = s192_zero();\n"
"    uint lw = lim.w[top];\n"
"    uint bits = 32u - clz(lw);\n"
"    uint mask = (bits >= 32u) ? 0xFFFFFFFFu : ((1u << bits) - 1u);\n"
"    for (int i = 0; i < top; ++i) out.w[i] = cand.w[i];\n"
"    out.w[top] = cand.w[top] & mask;\n"
"    return out;\n"
"}\n"
"\n"
"inline S192 s192_reconstruct(S192 s0, uint eps_neg, ulong dlo, ulong dhi, uint L) {\n"
"    S192 base = (eps_neg != 0u) ? s192_neg(s0) : s0;\n"
"    uint w3 = uint(dhi >> 32);\n"
"    uint s_ext = ((w3 & 0x80000000u) != 0u) ? 0xFFFFFFFFu : 0u;\n"
"    S192 dl192 = S192{{ uint(dlo), uint(dlo >> 32), uint(dhi), w3, s_ext, s_ext }};\n"
"    return s192_add(base, s192_mul_u32(dl192, L));\n"
"}\n"
"\n"
"/* ==================== Jacobian Mixed Addition (Spawn) ==================== */\n"
"\n"
"inline JacPt jac_double(JacPt p) {\n"
"    if (p.inf != 0u || fe_is_zero(p.y)) return JacPt{fe_zero(), fe_zero(), fe_one(), 1u};\n"
"    Fe256 xx = fe_sqr(p.x);\n"
"    Fe256 yy = fe_sqr(p.y);\n"
"    Fe256 yyyy = fe_sqr(yy);\n"
"    Fe256 t = fe_mul(p.x, yy);\n"
"    Fe256 s = fe_add(t, t); s = fe_add(s, s);\n"
"    Fe256 m = fe_add(xx, xx); m = fe_add(m, xx);\n"
"    Fe256 rx = fe_sub(fe_sub(fe_sqr(m), s), s);\n"
"    Fe256 ry = fe_mul(m, fe_sub(s, rx));\n"
"    Fe256 y8 = fe_add(yyyy, yyyy); y8 = fe_add(y8, y8); y8 = fe_add(y8, y8);\n"
"    ry = fe_sub(ry, y8);\n"
"    Fe256 rz = fe_mul(p.y, p.z); rz = fe_add(rz, rz);\n"
"    return JacPt{rx, ry, rz, 0u};\n"
"}\n"
"\n"
"inline JacPt jac_madd(JacPt p, Fe256 qx, Fe256 qy) {\n"
"    if (p.inf != 0u) return JacPt{qx, qy, fe_one(), 0u};\n"
"    Fe256 z1z1 = fe_sqr(p.z);\n"
"    Fe256 u2 = fe_mul(qx, z1z1);\n"
"    Fe256 s2 = fe_mul(fe_mul(qy, p.z), z1z1);\n"
"    Fe256 h = fe_sub(u2, p.x);\n"
"    Fe256 rr = fe_sub(s2, p.y);\n"
"    if (fe_is_zero(h)) {\n"
"        if (fe_is_zero(rr)) return jac_double(p);\n"
"        return JacPt{fe_zero(), fe_zero(), fe_one(), 1u};\n"
"    }\n"
"    Fe256 hh = fe_sqr(h);\n"
"    Fe256 hhh = fe_mul(h, hh);\n"
"    Fe256 v = fe_mul(p.x, hh);\n"
"    Fe256 rx = fe_sub(fe_sub(fe_sub(fe_sqr(rr), hhh), v), v);\n"
"    Fe256 ry = fe_sub(fe_mul(rr, fe_sub(v, rx)), fe_mul(p.y, hhh));\n"
"    Fe256 rz = fe_mul(p.z, h);\n"
"    return JacPt{rx, ry, rz, 0u};\n"
"}\n"
"\n"
"/* ==================== RNG & Rare Step ==================== */\n"
"\n"
"inline uint rng_step(thread uint &rlo, thread uint &rhi) {\n"
"    ulong s = (ulong(rhi) << 32) | ulong(rlo);\n"
"    s += 0x9E3779B97F4A7C15UL;\n"
"    rlo = uint(s); rhi = uint(s >> 32);\n"
"    ulong z = s;\n"
"    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9UL;\n"
"    z = (z ^ (z >> 27)) * 0x94D049BB133111EBUL;\n"
"    z = z ^ (z >> 31);\n"
"    return uint(z);\n"
"}\n"
"\n"
"inline void wh_step_rare(\n"
"    thread uint &io_mode, thread uint &io_j_next,\n"
"    thread uint &r0, thread uint &r1, thread uint &r2, thread uint &r3,\n"
"    thread uint &r4, thread uint &r5, thread uint &r6, thread uint &r7, thread uint &r8,\n"
"    uint cur_x0, uint cur_x1, uint esc_att, bool do_rare, ulong max_trail_ticks\n"
") {\n"
"    uint mode = io_mode;\n"
"    uint next_mode = mode;\n"
"    ulong st64 = kng_wh_state64(cur_x0, cur_x1, io_j_next, esc_att);\n"
"\n"
"    if (mode == KNG_MODE_CANON_ESC) {\n"
"        if (do_rare) {\n"
"            ulong trl = ((ulong(r6) << 32) | ulong(r5)) + 1UL;\n"
"            if (max_trail_ticks > 0UL && trl >= max_trail_ticks) { io_mode = KNG_MODE_DEAD; return; }\n"
"            r5 = uint(trl); r6 = uint(trl >> 32);\n"
"        }\n"
"        uint reentry = (r4 >> 16u) & 31u;\n"
"        r0 = uint(st64); r1 = uint(st64 >> 32);\n"
"        r2 = r0; r3 = r1;\n"
"        r4 = (reentry << 16u) | (1u << 27u);\n"
"        io_mode = KNG_MODE_NORM;\n"
"        return;\n"
"    }\n"
"\n"
"    if (mode == KNG_MODE_CANON_FIND) {\n"
"        uint cy_steps = (r4 & 0xFFFFu) + 1u;\n"
"        uint reentry  = (r4 >> 16u) & 31u;\n"
"        ulong tort_s  = (ulong(r1) << 32) | ulong(r0);\n"
"        ulong tort_f  = (ulong(r3) << 32) | ulong(r2);\n"
"        if (st64 < tort_f) { tort_f = st64; r2 = uint(st64); r3 = uint(st64 >> 32); }\n"
"        if (st64 == tort_s) {\n"
"            ulong hist = (ulong(r8) << 32) | ulong(r7);\n"
"            uint h21 = (uint((tort_f ^ (tort_f >> 21) ^ (tort_f >> 42)) & 0x1FFFFFUL)) | 1u;\n"
"            uint h0  = uint(hist & 0x1FFFFFUL);\n"
"            uint h1  = uint((hist >> 21) & 0x1FFFFFUL);\n"
"            uint h2  = uint((hist >> 42) & 0x1FFFFFUL);\n"
"            if (h21 == h0 || h21 == h1 || h21 == h2) reentry = (reentry + 1u) & 31u;\n"
"            else reentry = 0u;\n"
"            if (h21 != h0) {\n"
"                hist = ((hist << 21) | ulong(h21)) & 0x7FFFFFFFFFFFFFFFUL;\n"
"                r7 = uint(hist); r8 = uint(hist >> 32);\n"
"            }\n"
"            if (st64 == tort_f) next_mode = KNG_MODE_CANON_ESC;\n"
"            else { next_mode = KNG_MODE_CANON_SEEK; cy_steps = 0u; }\n"
"            r4 = (cy_steps & 0xFFFFu) | (reentry << 16u);\n"
"        } else if (cy_steps >= 512u) {\n"
"            next_mode = KNG_MODE_NORM;\n"
"            r0 = uint(st64); r1 = uint(st64 >> 32);\n"
"            r2 = r0; r3 = r1;\n"
"            r4 = (reentry << 16u) | (1u << 27u);\n"
"        } else {\n"
"            r4 = (cy_steps & 0xFFFFu) | (reentry << 16u);\n"
"        }\n"
"        if (do_rare) {\n"
"            ulong trl = ((ulong(r6) << 32) | ulong(r5)) + 1UL;\n"
"            r5 = uint(trl); r6 = uint(trl >> 32);\n"
"            if (max_trail_ticks > 0UL && trl >= max_trail_ticks) { io_mode = KNG_MODE_DEAD; return; }\n"
"        }\n"
"        if (next_mode == KNG_MODE_CANON_ESC) io_j_next = kng_wh_brent_j(cur_x0, cur_x1, reentry);\n"
"        io_mode = next_mode;\n"
"        return;\n"
"    }\n"
"\n"
"    if (mode == KNG_MODE_CANON_SEEK) {\n"
"        uint cy_steps = (r4 & 0xFFFFu) + 1u;\n"
"        uint reentry  = (r4 >> 16u) & 31u;\n"
"        ulong tort_f  = (ulong(r3) << 32) | ulong(r2);\n"
"        if (st64 == tort_f) {\n"
"            next_mode = KNG_MODE_CANON_ESC;\n"
"            r4 = (cy_steps & 0xFFFFu) | (reentry << 16u);\n"
"        } else if (cy_steps >= 512u) {\n"
"            next_mode = KNG_MODE_NORM;\n"
"            r0 = uint(st64); r1 = uint(st64 >> 32);\n"
"            r2 = r0; r3 = r1;\n"
"            r4 = (reentry << 16u) | (1u << 27u);\n"
"        } else {\n"
"            r4 = (cy_steps & 0xFFFFu) | (reentry << 16u);\n"
"        }\n"
"        if (do_rare) {\n"
"            ulong trl = ((ulong(r6) << 32) | ulong(r5)) + 1UL;\n"
"            r5 = uint(trl); r6 = uint(trl >> 32);\n"
"            if (max_trail_ticks > 0UL && trl >= max_trail_ticks) { io_mode = KNG_MODE_DEAD; return; }\n"
"        }\n"
"        if (next_mode == KNG_MODE_CANON_ESC) io_j_next = kng_wh_brent_j(cur_x0, cur_x1, reentry);\n"
"        io_mode = next_mode;\n"
"        return;\n"
"    }\n"
"\n"
"    if (do_rare) {\n"
"        ulong trl = ((ulong(r6) << 32) | ulong(r5)) + 1UL;\n"
"        if (max_trail_ticks > 0UL && trl >= max_trail_ticks) { io_mode = KNG_MODE_DEAD; return; }\n"
"        r5 = uint(trl); r6 = uint(trl >> 32);\n"
"        ulong tort_s  = (ulong(r1) << 32) | ulong(r0);\n"
"        ulong tort_f  = (ulong(r3) << 32) | ulong(r2);\n"
"        uint blam     = (r4 & 0xFFFFu) + 1u;\n"
"        uint reentry  = (r4 >> 16u) & 31u;\n"
"        uint bpow_exp = (r4 >> 27u) & 31u;\n"
"        if (st64 == tort_f || st64 == tort_s) {\n"
"            next_mode = KNG_MODE_CANON_FIND;\n"
"            r0 = uint(st64); r1 = uint(st64 >> 32);\n"
"            r2 = r0; r3 = r1;\n"
"            r4 = (reentry << 16u);\n"
"        } else {\n"
"            if ((trl & 7UL) == 0UL) { r2 = uint(st64); r3 = uint(st64 >> 32); }\n"
"            if (blam >= (1u << bpow_exp)) {\n"
"                r0 = uint(st64); r1 = uint(st64 >> 32);\n"
"                bpow_exp = (bpow_exp >= 9u) ? 1u : (bpow_exp + 1u);\n"
"                blam = 0u;\n"
"            }\n"
"            r4 = (blam & 0xFFFFu) | (reentry << 16u) | ((bpow_exp & 31u) << 27u);\n"
"        }\n"
"    }\n"
"    io_mode = next_mode;\n"
"}\n"
"\n"
"inline void emit_dp_record(\n"
"    device OutputRing *ring, device const uint *meta, uint stride, uint idx,\n"
"    Fe256 rx, uint eps_step, int a0, ulong dlo, ulong dhi, uint L, ulong k_br_mask, uint is_micro\n"
") {\n"
"    uint cap = (is_micro == 0u) ? KNG_FULL_DP_RING_CAP : KNG_MICRO_DP_RING_CAP;\n"
"    uint slot = (is_micro == 0u)\n"
"        ? atomic_fetch_add_explicit(&ring->dp_count, 1u, memory_order_relaxed)\n"
"        : atomic_fetch_add_explicit(&ring->micro_count, 1u, memory_order_relaxed);\n"
"    if (slot >= cap) return;\n"
"    uint out_idx = (is_micro == 0u) ? slot : (KNG_FULL_DP_RING_CAP + slot);\n"
"\n"
"    S192 s0;\n"
"    for (uint k = 0u; k < 6u; ++k) s0.w[k] = meta[(KNG_META_S0_0 + k) * stride + idx];\n"
"    S192 s_cur = s192_reconstruct(s0, eps_step, dlo, dhi, L);\n"
"\n"
"    ulong trl = (ulong(meta[KNG_META_RARE_6 * stride + idx]) << 32)\n"
"              | ulong(meta[KNG_META_RARE_5 * stride + idx]);\n"
"    ulong approx_steps = (trl * (k_br_mask + 1UL)) + 1UL;\n"
"\n"
"    Fe256 x_n = fe_norm(rx);\n"
"    for (uint k = 0u; k < 8u; ++k) ring->dps[out_idx].x[k] = x_n.d[k];\n"
"    for (uint k = 0u; k < 6u; ++k) ring->dps[out_idx].s[k] = s_cur.w[k];\n"
"    ring->dps[out_idx].a_cur = (eps_step != 0u) ? -a0 : a0;\n"
"    ring->dps[out_idx].walker_id = idx;\n"
"    ring->dps[out_idx].steps_lo = uint(approx_steps);\n"
"    ring->dps[out_idx].steps_hi = uint(approx_steps >> 32);\n"
"    ring->dps[out_idx].is_micro = is_micro;\n"
"    ring->dps[out_idx].pad1 = 0u;\n"
"}\n"
"\n"
"/* ==================== Kernel 1: k_metal_mark_dead ==================== */\n"
"\n"
"kernel void k_metal_mark_dead(\n"
"    device uint *meta [[buffer(0)]],\n"
"    constant MetalParams &params [[buffer(1)]],\n"
"    uint gid [[thread_position_in_grid]]\n"
") {\n"
"    if (gid >= params.mark_count) return;\n"
"    uint idx = params.mark_offset + gid;\n"
"    if (idx < params.num_walkers) {\n"
"        meta[KNG_META_FLAGS * params.num_walkers + idx] = kng_dead_flags();\n"
"    }\n"
"}\n"
"\n"
"/* ==================== Kernel 2: k_metal_spawn ==================== */\n"
"\n"
"kernel void k_metal_spawn(\n"
"    device uint4 *pts_u4 [[buffer(0)]],\n"
"    device uint *meta [[buffer(1)]],\n"
"    device const uint *lut [[buffer(2)]],\n"
"    device const uint *sched [[buffer(3)]],\n"
"    constant MetalParams &params [[buffer(4)]],\n"
"    uint idx [[thread_position_in_grid]]\n"
") {\n"
"    const uint stride = params.num_walkers;\n"
"    if (idx >= stride) return;\n"
"    if (kng_flag_mode(meta[KNG_META_FLAGS * stride + idx]) != KNG_MODE_DEAD) return;\n"
"\n"
"    const uint R     = params.sched_R;\n"
"    const uint NbT   = params.sched_NbT;\n"
"    const uint NbW   = params.sched_NbW;\n"
"    const uint S     = params.sched_S;\n"
"    const uint NV    = params.sched_NV;\n"
"    const uint L     = params.sched_L;\n"
"    const uint tmode = params.sched_tame_mode;\n"
"\n"
"    uint rlo = meta[KNG_META_RNG_LO * stride + idx];\n"
"    uint rhi = meta[KNG_META_RNG_HI * stride + idx];\n"
"    if (rlo == 0u && rhi == 0u) rlo = idx + 1u;\n"
"\n"
"    uint col = rng_step(rlo, rhi) % NV;\n"
"    float u01 = float(rng_step(rlo, rhi)) * (1.0f / 4294967296.0f);\n"
"    uint snv = S * NV;\n"
"    uint stg = (params.stage < S) ? params.stage : (S - 1u);\n"
"    uint aoff = stg * NV + col;\n"
"    float aprob = as_type<float>(sched[KNG_SCHED_HDR + aoff]);\n"
"    uint aidx = sched[KNG_SCHED_HDR + snv + aoff];\n"
"    uint lo = (u01 < aprob) ? col : aidx;\n"
"    if (lo >= NV) lo = col;\n"
"\n"
"    uint ia = 0u, p = 0u, d = 0u;\n"
"    if (lo < NbT * R) {\n"
"        ia = 0u; p = lo / R; d = lo % R;\n"
"    } else {\n"
"        uint t = lo - NbT * R;\n"
"        uint sa = NbW * R;\n"
"        ia = 1u + (t / sa);\n"
"        if (ia >= 4u) ia = 3u;\n"
"        uint rem = t % sa;\n"
"        p = rem / R;\n"
"        d = rem % R;\n"
"    }\n"
"\n"
"    int ro_off = int(sched[124u + ia * R + d]);\n"
"    int cnt    = int(sched[124u + ia * R + d + 1u]) - ro_off;\n"
"    uint r_val = 0u;\n"
"    uint r_rnd = rng_step(rlo, rhi);\n"
"    if (cnt > 0) {\n"
"        r_val = sched[KNG_SCHED_HDR + 2u * snv + uint(ro_off) + (r_rnd % uint(cnt))];\n"
"    }\n"
"\n"
"    S192 U = s192_zero();\n"
"    if (ia == 0u && (tmode == 0u || (tmode == 3u && p == 0u))) {\n"
"        S192 H_T;\n"
"        for (uint i = 0u; i < 6u; ++i) H_T.w[i] = sched[118u + i];\n"
"        S192 n_pts = s192_udiv_u32(H_T, L);\n"
"        S192 q_mag = s192_zero();\n"
"        for (int att = 0; att < 8; ++att) {\n"
"            S192 cand;\n"
"            for (uint i = 0u; i < 6u; ++i) cand.w[i] = rng_step(rlo, rhi);\n"
"            q_mag = s192_mask_below(cand, n_pts);\n"
"            if (s192_cmp_u(q_mag, n_pts) < 0) break;\n"
"        }\n"
"        if (s192_cmp_u(q_mag, n_pts) >= 0) q_mag = s192_sub(q_mag, n_pts);\n"
"        S192 mag = s192_add(s192_mul_u32(q_mag, L), s192_from_u32(r_val));\n"
"        U = ((rng_step(rlo, rhi) & 1u) != 0u) ? s192_neg(mag) : mag;\n"
"        if (s192_is_zero(U)) U = s192_from_u32(L);\n"
"    } else {\n"
"        uint p_sp = (ia > 0u || tmode != 3u) ? p : (p - 1u);\n"
"        S192 B;\n"
"        for (uint i = 0u; i < 6u; ++i) B.w[i] = sched[16u + ia * 6u + i];\n"
"        S192 lo_u = s192_mul_u32(B, p_sp);\n"
"        uint mod_lo = s192_umod_u32(lo_u, L);\n"
"        uint adj = ((r_val + L) - mod_lo) % L;\n"
"        S192 first = s192_add(lo_u, s192_from_u32(adj));\n"
"        S192 n_pts = s192_udiv_u32(B, L);\n"
"        S192 q_off = s192_zero();\n"
"        for (int att = 0; att < 8; ++att) {\n"
"            S192 cand;\n"
"            for (uint i = 0u; i < 6u; ++i) cand.w[i] = rng_step(rlo, rhi);\n"
"            q_off = s192_mask_below(cand, n_pts);\n"
"            if (s192_cmp_u(q_off, n_pts) < 0) break;\n"
"        }\n"
"        if (s192_cmp_u(q_off, n_pts) >= 0) q_off = s192_sub(q_off, n_pts);\n"
"        S192 mag = s192_add(first, s192_mul_u32(q_off, L));\n"
"        if (s192_is_zero(mag)) mag = s192_from_u32(L);\n"
"        U = ((rng_step(rlo, rhi) & 1u) != 0u) ? s192_neg(mag) : mag;\n"
"    }\n"
"\n"
"    int a0 = int(sched[ia]);\n"
"    bool ok = false;\n"
"    Fe256 aff_x = fe_zero(), aff_y = fe_zero();\n"
"    for (int att = 0; att < 2; ++att) {\n"
"        JacPt jp = JacPt{fe_zero(), fe_zero(), fe_one(), 1u};\n"
"        if (ia > 0u) {\n"
"            jp.x = fe_load_lut(lut, 12160u + ia * 8u);\n"
"            jp.y = fe_load_lut(lut, 12288u + ia * 8u);\n"
"            jp.z = fe_one();\n"
"            jp.inf = 0u;\n"
"        }\n"
"        bool neg_u = s192_is_neg(U);\n"
"        S192 au = neg_u ? s192_neg(U) : U;\n"
"        for (uint w = 0u; w < 6u; ++w) {\n"
"            uint word = au.w[w];\n"
"            for (uint b_off = 0u; b_off < 4u; ++b_off) {\n"
"                uint nib = (word >> (b_off * 8u)) & 0xFFu;\n"
"                if (nib != 0u) {\n"
"                    uint gidx = (w * 4u + b_off) * 256u + nib;\n"
"                    Fe256 gx = fe_load_lut(lut, 12416u + gidx * 8u);\n"
"                    Fe256 gy = fe_load_lut(lut, 61568u + gidx * 8u);\n"
"                    if (neg_u) gy = fe_neg(gy);\n"
"                    jp = jac_madd(jp, gx, gy);\n"
"                }\n"
"            }\n"
"        }\n"
"        if (jp.inf == 0u && !fe_is_zero(jp.z)) {\n"
"            Fe256 inv_z = fe_inv_safegcd_vt(jp.z);\n"
"            Fe256 inv_z2 = fe_sqr(inv_z);\n"
"            Fe256 inv_z3 = fe_mul(inv_z2, inv_z);\n"
"            aff_x = fe_mul(jp.x, inv_z2);\n"
"            aff_y = fe_mul(jp.y, inv_z3);\n"
"            if (!fe_is_zero(aff_y)) { ok = true; break; }\n"
"        }\n"
"        U = s192_add(U, s192_from_u32(L));\n"
"    }\n"
"\n"
"    meta[KNG_META_RNG_LO * stride + idx] = rlo;\n"
"    meta[KNG_META_RNG_HI * stride + idx] = rhi;\n"
"    if (!ok) { meta[KNG_META_FLAGS * stride + idx] = kng_dead_flags(); return; }\n"
"\n"
"    uint eps_neg = fe_le_half_p(aff_y) ? 0u : 1u;\n"
"    Fe256 y_pos = (eps_neg != 0u) ? fe_neg(aff_y) : aff_y;\n"
"    Fe256 jx0, jy0; ulong2 jm0;\n"
"    load_jump_lut(lut, 0u, jx0, jy0, jm0);\n"
"    uint i_cur = fe_eq(aff_x, jx0) ? 1u : 0u;\n"
"    if (i_cur != 0u) {\n"
"        load_jump_lut(lut, 1u, jx0, jy0, jm0);\n"
"        if (fe_eq(aff_x, jx0)) { meta[KNG_META_FLAGS * stride + idx] = kng_dead_flags(); return; }\n"
"    }\n"
"    Fe256 wlam = fe_mul(fe_sub(y_pos, jy0), fe_inv_safegcd_vt(fe_sub(aff_x, jx0)));\n"
"    uint j_next = kng_wh_main_j(aff_x.d[2], aff_x.d[3]);\n"
"\n"
"    pt_store(pts_u4, 0u, stride, idx, aff_x);\n"
"    pt_store(pts_u4, 2u, stride, idx, wlam);\n"
"    for (uint k = 0u; k < 6u; ++k) meta[(KNG_META_S0_0 + k) * stride + idx] = U.w[k];\n"
"    meta[KNG_META_DL0 * stride + idx] = 0u;\n"
"    meta[KNG_META_DL1 * stride + idx] = 0u;\n"
"    meta[KNG_META_DL2 * stride + idx] = 0u;\n"
"    meta[KNG_META_DL3 * stride + idx] = 0u;\n"
"\n"
"    ulong st64 = kng_wh_state64(aff_x.d[0], aff_x.d[1], j_next, 0u);\n"
"    uint st_lo = uint(st64), st_hi = uint(st64 >> 32);\n"
"    meta[KNG_META_FLAGS  * stride + idx] = kng_pack_flags_wh(KNG_MODE_NORM, 1u, eps_neg, a0, 0u, i_cur, j_next, 0u);\n"
"    meta[KNG_META_RARE_0 * stride + idx] = st_lo;\n"
"    meta[KNG_META_RARE_1 * stride + idx] = st_hi;\n"
"    meta[KNG_META_RARE_2 * stride + idx] = st_lo;\n"
"    meta[KNG_META_RARE_3 * stride + idx] = st_hi;\n"
"    meta[KNG_META_RARE_4 * stride + idx] = (1u << 27u);\n"
"    meta[KNG_META_RARE_5 * stride + idx] = 0u;\n"
"    meta[KNG_META_RARE_6 * stride + idx] = 0u;\n"
"    meta[KNG_META_RARE_7 * stride + idx] = 0u;\n"
"    meta[KNG_META_RARE_8 * stride + idx] = 0u;\n"
"}\n"
"\n"
"/* ==================== Kernel 3: k_metal_walk_batch ==================== */\n"
"\n"
"kernel void k_metal_walk_batch(\n"
"    device uint4 *pts_u4 [[buffer(0)]],\n"
"    device uint *meta [[buffer(1)]],\n"
"    device const uint *lut [[buffer(2)]],\n"
"    device OutputRing *dp_ring [[buffer(3)]],\n"
"    constant MetalParams &params [[buffer(4)]],\n"
"    uint tg_id [[threadgroup_position_in_grid]],\n"
"    uint tid_in_tg [[thread_index_in_threadgroup]]\n"
") {\n"
"    threadgroup Fe256  tg_jx[KNG_LUT_TOT];\n"
"    threadgroup Fe256  tg_jy[KNG_LUT_TOT];\n"
"    threadgroup ulong2 tg_jm[KNG_LUT_TOT];\n"
"\n"
"    if (tid_in_tg < KNG_LUT_TOT) {\n"
"        Fe256 jx, jy; ulong2 jm;\n"
"        load_jump_lut(lut, tid_in_tg, jx, jy, jm);\n"
"        tg_jx[tid_in_tg] = jx;\n"
"        tg_jy[tid_in_tg] = jy;\n"
"        tg_jm[tid_in_tg] = jm;\n"
"    }\n"
"    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"\n"
"    const uint stride = params.num_walkers;\n"
"    const uint base = tg_id * METAL_WALKERS_PER_TG + tid_in_tg;\n"
"    const uint any_dp_hi = (params.enable_micro_dp != 0u && params.micro_dp_hi > params.dp_thresh_hi)\n"
"                         ? params.micro_dp_hi : params.dp_thresh_hi;\n"
"\n"
"    uint ord_local = 0u, esc_local = 0u, brent_local = 0u, ovf_local = 0u;\n"
"\n"
"    for (uint step = 0u; step < params.steps_per_dispatch; ++step) {\n"
"        const bool do_rare = (((params.batch_base + ulong(step)) & ulong(params.k_br_mask)) == 0UL);\n"
"\n"
"        /* 1. Forward thread prefix pass (b = 0..METAL_B_TH-1); store pref in pts_u4 planes 6..7 */\n"
"        Fe256 acc = fe_one();\n"
"        ulong zero_mask = 0UL;\n"
"        ulong alive_mask = 0UL;\n"
"        for (uint b = 0u; b < METAL_B_TH; ++b) {\n"
"            uint idx = base + b * METAL_BLOCK_THREADS;\n"
"            Fe256 dx = fe_one();\n"
"            if (idx < stride) {\n"
"                uint flags = meta[KNG_META_FLAGS * stride + idx];\n"
"                if (kng_flag_mode(flags) != KNG_MODE_DEAD) {\n"
"                    alive_mask |= (1UL << b);\n"
"                    uint jt = kng_flag_j_next(flags);\n"
"                    Fe256 wx = pt_load(pts_u4, 0u, stride, idx);\n"
"                    dx = fe_sub(wx, tg_jx[jt]);\n"
"                    if (fe_is_zero(dx)) { zero_mask |= (1UL << b); dx = fe_one(); }\n"
"                }\n"
"                if (b > 0u) pt_store(pts_u4, 6u, stride, idx, acc);\n"
"            }\n"
"            acc = (b == 0u) ? dx : fe_mul(acc, dx);\n"
"        }\n"
"\n"
"        /* 2. Per-thread SafeGCD inversion across all 32 SIMT lanes in parallel */\n"
"        Fe256 inv_thread = fe_inv_safegcd_vt(acc);\n"
"\n"
"        /* 3. Backward suffix & exact Wormhole V2 step pass (b = METAL_B_TH-1..0) */\n"
"        for (int b = int(METAL_B_TH) - 1; b >= 0; --b) {\n"
"            if ((alive_mask & (1UL << uint(b))) == 0UL) continue;\n"
"            uint idx = base + uint(b) * METAL_BLOCK_THREADS;\n"
"            if ((zero_mask & (1UL << uint(b))) != 0UL) {\n"
"                meta[KNG_META_FLAGS * stride + idx] = kng_dead_flags();\n"
"                ovf_local++;\n"
"                continue;\n"
"            }\n"
"\n"
"            uint flags    = meta[KNG_META_FLAGS * stride + idx];\n"
"            uint mode     = kng_flag_mode(flags);\n"
"            uint step_neg = kng_flag_step_neg(flags);\n"
"            uint old_eps  = kng_flag_eps_neg(flags);\n"
"            int  a0       = kng_flag_a0(flags);\n"
"            uint esc_att  = kng_flag_esc_att(flags);\n"
"            uint it       = kng_flag_i_cur(flags);\n"
"            uint jt       = kng_flag_j_next(flags);\n"
"\n"
"            Fe256 old_wx = pt_load(pts_u4, 0u, stride, idx);\n"
"            Fe256 wlam   = pt_load(pts_u4, 2u, stride, idx);\n"
"            ulong old_dlo = ulong(meta[KNG_META_DL0 * stride + idx]) | (ulong(meta[KNG_META_DL1 * stride + idx]) << 32);\n"
"            ulong old_dhi = ulong(meta[KNG_META_DL2 * stride + idx]) | (ulong(meta[KNG_META_DL3 * stride + idx]) << 32);\n"
"\n"
"            Fe256 jx_it = tg_jx[it], jy_it = tg_jy[it];\n"
"            Fe256 jx_jt = tg_jx[jt], jy_jt = tg_jy[jt];\n"
"            Fe256 dx = fe_sub(old_wx, jx_jt);\n"
"            Fe256 pref_b = (b > 0) ? pt_load(pts_u4, 6u, stride, idx) : fe_one();\n"
"            Fe256 inv_dx = fe_mul(inv_thread, pref_b);\n"
"            if (b > 0) inv_thread = fe_mul(inv_thread, dx);\n"
"\n"
"            Fe256 da = fe_sub(jx_jt, jx_it);\n"
"            Fe256 db = (step_neg != 0u) ? fe_sub(jy_it, jy_jt) : fe_add(jy_it, jy_jt);\n"
"            Fe256 lam_cur = fe_add(wlam, fe_mul(fe_add(fe_mul(wlam, da), db), inv_dx));\n"
"            if (step_neg == 0u && !fe_is_zero(lam_cur)) lam_cur = fe_neg(lam_cur);\n"
"            Fe256 rx = fe_sub(fe_sub(fe_sqr(lam_cur), old_wx), jx_jt);\n"
"\n"
"            int sgn = fe_limb7_msb_sign(jy_jt, lam_cur, fe_sub(rx, jx_jt));\n"
"            if (sgn == 0) {\n"
"                meta[KNG_META_FLAGS * stride + idx] = kng_dead_flags();\n"
"                ovf_local++;\n"
"                continue;\n"
"            }\n"
"            uint raw_neg = (sgn < 0) ? 1u : 0u;\n"
"\n"
"            if (jt < KNG_JUMP_COUNT) ord_local++;\n"
"            else if (jt < KNG_HOT_JUMP_TOT) esc_local++;\n"
"            else brent_local++;\n"
"\n"
"            ulong jmlo = tg_jm[jt].x, jmhi = tg_jm[jt].y;\n"
"            ulong dlo = old_dlo + jmlo;\n"
"            ulong dhi = old_dhi + jmhi + ((dlo < jmlo) ? 1UL : 0UL);\n"
"            uint eps_step = old_eps ^ raw_neg;\n"
"            if (raw_neg != 0u) { dlo = ~dlo + 1UL; dhi = ~dhi + ((dlo == 0UL) ? 1UL : 0UL); }\n"
"\n"
"            uint rx_d5 = rx.d[5];\n"
"            if (rx_d5 <= any_dp_hi) {\n"
"                uint rx_d4 = rx.d[4];\n"
"                if ((rx_d5 < params.dp_thresh_hi) || (rx_d5 == params.dp_thresh_hi && rx_d4 < params.dp_thresh_lo)) {\n"
"                    emit_dp_record(dp_ring, meta, stride, idx, rx, eps_step, a0, dlo, dhi, params.sched_L, ulong(params.k_br_mask), 0u);\n"
"                    pt_store(pts_u4, 0u, stride, idx, rx);\n"
"                    pt_store(pts_u4, 2u, stride, idx, lam_cur);\n"
"                    meta[KNG_META_DL0 * stride + idx] = uint(dlo);\n"
"                    meta[KNG_META_DL1 * stride + idx] = uint(dlo >> 32);\n"
"                    meta[KNG_META_DL2 * stride + idx] = uint(dhi);\n"
"                    meta[KNG_META_DL3 * stride + idx] = uint(dhi >> 32);\n"
"                    meta[KNG_META_FLAGS * stride + idx] = kng_dead_flags();\n"
"                    continue;\n"
"                } else if (params.enable_micro_dp != 0u &&\n"
"                           ((rx_d5 < params.micro_dp_hi) || (rx_d5 == params.micro_dp_hi && rx_d4 < params.micro_dp_lo))) {\n"
"                    emit_dp_record(dp_ring, meta, stride, idx, rx, eps_step, a0, dlo, dhi, params.sched_L, ulong(params.k_br_mask), 1u);\n"
"                }\n"
"            }\n"
"\n"
"            uint jc = kng_wh_main_j(rx.d[2], rx.d[3]);\n"
"            uint next_mode = mode;\n"
"            Fe256 wx_out;\n"
"            ulong dlo_out, dhi_out;\n"
"            uint step_neg_out, eps_out, esc_att_out, i_cur_out, j_next_out;\n"
"\n"
"            if (mode == KNG_MODE_CANON_ESC) {\n"
"                wx_out = rx; dlo_out = dlo; dhi_out = dhi;\n"
"                eps_out = eps_step; i_cur_out = jt; step_neg_out = raw_neg;\n"
"                esc_att_out = 0u; j_next_out = jc;\n"
"            } else if (raw_neg == 1u && jc == jt) {\n"
"                if (jt < KNG_JUMP_COUNT && fe_cmp(old_wx, rx) < 0) {\n"
"                    wx_out = old_wx; dlo_out = old_dlo; dhi_out = old_dhi;\n"
"                    eps_out = old_eps; i_cur_out = jt; step_neg_out = 1u;\n"
"                    esc_att_out = 1u;\n"
"                    j_next_out = kng_wh_esc_j(old_wx.d[0], old_wx.d[1], 0u);\n"
"                } else {\n"
"                    wx_out = rx; dlo_out = dlo; dhi_out = dhi;\n"
"                    eps_out = eps_step; i_cur_out = jt; step_neg_out = 1u;\n"
"                    j_next_out = kng_wh_esc_j(rx.d[0], rx.d[1], esc_att);\n"
"                    esc_att_out = (esc_att + 1u) & 3u;\n"
"                }\n"
"            } else {\n"
"                wx_out = rx; dlo_out = dlo; dhi_out = dhi;\n"
"                eps_out = eps_step; i_cur_out = jt; step_neg_out = raw_neg;\n"
"                esc_att_out = 0u; j_next_out = jc;\n"
"            }\n"
"\n"
"            if (mode != KNG_MODE_NORM || do_rare) {\n"
"                uint r0 = meta[KNG_META_RARE_0 * stride + idx];\n"
"                uint r1 = meta[KNG_META_RARE_1 * stride + idx];\n"
"                uint r2 = meta[KNG_META_RARE_2 * stride + idx];\n"
"                uint r3 = meta[KNG_META_RARE_3 * stride + idx];\n"
"                uint r4 = meta[KNG_META_RARE_4 * stride + idx];\n"
"                uint r5 = meta[KNG_META_RARE_5 * stride + idx];\n"
"                uint r6 = meta[KNG_META_RARE_6 * stride + idx];\n"
"                uint r7 = meta[KNG_META_RARE_7 * stride + idx];\n"
"                uint r8 = meta[KNG_META_RARE_8 * stride + idx];\n"
"                wh_step_rare(next_mode, j_next_out, r0, r1, r2, r3, r4, r5, r6, r7, r8,\n"
"                             wx_out.d[0], wx_out.d[1], esc_att_out, do_rare, params.max_trail_ticks);\n"
"                meta[KNG_META_RARE_0 * stride + idx] = r0;\n"
"                meta[KNG_META_RARE_1 * stride + idx] = r1;\n"
"                meta[KNG_META_RARE_2 * stride + idx] = r2;\n"
"                meta[KNG_META_RARE_3 * stride + idx] = r3;\n"
"                meta[KNG_META_RARE_4 * stride + idx] = r4;\n"
"                meta[KNG_META_RARE_5 * stride + idx] = r5;\n"
"                meta[KNG_META_RARE_6 * stride + idx] = r6;\n"
"                meta[KNG_META_RARE_7 * stride + idx] = r7;\n"
"                meta[KNG_META_RARE_8 * stride + idx] = r8;\n"
"                if (next_mode == KNG_MODE_DEAD) ovf_local++;\n"
"            }\n"
"\n"
"            pt_store(pts_u4, 0u, stride, idx, wx_out);\n"
"            pt_store(pts_u4, 2u, stride, idx, lam_cur);\n"
"            meta[KNG_META_DL0 * stride + idx] = uint(dlo_out);\n"
"            meta[KNG_META_DL1 * stride + idx] = uint(dlo_out >> 32);\n"
"            meta[KNG_META_DL2 * stride + idx] = uint(dhi_out);\n"
"            meta[KNG_META_DL3 * stride + idx] = uint(dhi_out >> 32);\n"
"            meta[KNG_META_FLAGS * stride + idx] = (next_mode == KNG_MODE_DEAD)\n"
"                ? kng_dead_flags()\n"
"                : kng_pack_flags_wh(next_mode, step_neg_out, eps_out, a0, esc_att_out, i_cur_out, j_next_out, 0u);\n"
"        }\n"
"    }\n"
"\n"
"    uint ord_sum   = simd_sum(ord_local);\n"
"    uint esc_sum   = simd_sum(esc_local);\n"
"    uint brent_sum = simd_sum(brent_local);\n"
"    uint ovf_sum   = simd_sum(ovf_local);\n"
"    if (simd_is_first()) {\n"
"        if (ord_sum   != 0u) atomic_fetch_add_explicit(&dp_ring->ord_steps,    ord_sum,   memory_order_relaxed);\n"
"        if (esc_sum   != 0u) atomic_fetch_add_explicit(&dp_ring->esc_steps,    esc_sum,   memory_order_relaxed);\n"
"        if (brent_sum != 0u) atomic_fetch_add_explicit(&dp_ring->brent_steps,  brent_sum, memory_order_relaxed);\n"
"        if (ovf_sum   != 0u) atomic_fetch_add_explicit(&dp_ring->ovf_respawns, ovf_sum,   memory_order_relaxed);\n"
"    }\n"
"}\n";

/* ==================== Host Helpers ==================== */

static double metal_now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

static void metal_fill_device_info(id<MTLDevice> dev, int idx, kng_gpu_device_info_t *info) {
    memset(info, 0, sizeof(*info));
    info->device_index = idx;
    const char *nm = dev.name ? [dev.name UTF8String] : "Apple Metal GPU";
    snprintf(info->name, sizeof(info->name), "%s", nm ? nm : "Apple Metal GPU");
    snprintf(info->pci_bus_id, sizeof(info->pci_bus_id), "apple-uma:%d", idx);

    uint64_t ws = dev.recommendedMaxWorkingSetSize;
    if (ws == 0ULL) ws = 1ULL << 32;
    info->vram_bytes = ws;

    uint32_t sm = (uint32_t)(ws / (384ULL * 1024ULL * 1024ULL));
    if (sm < 8u) sm = 8u;
    if (sm > 128u) sm = 128u;
    info->sm_count = sm;
    info->compute_major = 3u;
    info->compute_minor = 0u;
    info->block_threads = METAL_BLOCK_THREADS;
    info->walkers_per_thread = METAL_B_TH;

    const uint64_t GiB = 1024ULL * 1024ULL * 1024ULL;
    if (ws < 10ULL * GiB)       info->recommended_walkers = 196608u; /* 64 * 3072 */
    else if (ws <= 22ULL * GiB) info->recommended_walkers = 393216u; /* 128 * 3072 */
    else                        info->recommended_walkers = 786432u; /* 256 * 3072 */
}

static NSArray<id<MTLDevice>> *metal_get_devices(void) {
    NSArray<id<MTLDevice>> *devs = MTLCopyAllDevices();
    if (devs && devs.count > 0) return devs;
    id<MTLDevice> def = MTLCreateSystemDefaultDevice();
    if (def) return @[def];
    return @[];
}

static void metal_fill_params(const kng_metal_ctx_t *ctx, kng_metal_params_t *p) {
    memset(p, 0, sizeof(*p));
    p->num_walkers     = ctx->num_walkers;
    p->dp_thresh_hi    = ctx->puzzle.dp_thresh_hi;
    p->dp_thresh_lo    = ctx->puzzle.dp_thresh_lo;
    p->micro_dp_hi     = ctx->puzzle.micro_dp_hi;
    p->micro_dp_lo     = ctx->puzzle.micro_dp_lo;
    p->enable_micro_dp = ctx->enable_micro_dp ? 1u : 0u;
    p->k_br_mask       = ctx->k_br_mask;
    p->batch_base      = ctx->batch_base;
    p->max_trail_ticks = ctx->max_trail_ticks;
    p->sched_L         = ctx->sched_meta.L;
    p->sched_R         = ctx->sched_meta.R;
    p->sched_NbT       = ctx->sched_meta.NbT;
    p->sched_NbW       = ctx->sched_meta.NbW;
    p->sched_S         = ctx->sched_meta.S;
    p->sched_NV        = ctx->sched_meta.NV;
    p->sched_tame_mode = ctx->sched_meta.tame_mode;
}

static bool metal_name_matches(const char *name, const char *substr) {
    if (!substr || !substr[0]) return true;
    size_t nlen = strlen(name), slen = strlen(substr);
    if (slen > nlen) return false;
    for (size_t i = 0; i + slen <= nlen; ++i) {
        if (strncasecmp(name + i, substr, slen) == 0) return true;
    }
    return false;
}

/* ==================== Vtable Implementation ==================== */

static int metal_vt_list_devices(kng_gpu_device_info_t *out_devs, int max_devices) {
    @autoreleasepool {
        if (!out_devs || max_devices <= 0) return 0;
        NSArray<id<MTLDevice>> *devs = metal_get_devices();
        int count = 0;
        for (NSUInteger i = 0; i < devs.count && count < max_devices; ++i) {
            metal_fill_device_info(devs[i], (int)i, &out_devs[count]);
            count++;
        }
        return count;
    }
}

static void metal_vt_destroy(void *raw) {
    if (!raw) return;
    @autoreleasepool {
        kng_metal_ctx_t *ctx = (kng_metal_ctx_t *)raw;
        ctx->pso_spawn = nil;
        ctx->pso_walk = nil;
        ctx->pso_mark_dead = nil;
        ctx->pts_buf = nil;
        ctx->meta_buf = nil;
        ctx->lut_buf = nil;
        ctx->sched_buf = nil;
        ctx->dp_ring_buf = nil;
        ctx->queue = nil;
        ctx->device = nil;
        free(ctx);
    }
}

static void *metal_vt_create(
    const kng_gpu_init_opts_t *opts,
    const kng_puzzle_config_t *puzzle,
    const kng_tables_t *tables,
    kng_gpu_device_info_t *out_selected_dev
) {
    @autoreleasepool {
        if (!puzzle || !tables || !tables->lut_words || !tables->sched_words) return NULL;
        NSArray<id<MTLDevice>> *devs = metal_get_devices();
        if (devs.count == 0) {
            fprintf(stderr, "[metal] No Metal GPU devices found.\n");
            return NULL;
        }

        int sel_idx = 0;
        if (opts && opts->device_index >= 0) {
            if ((NSUInteger)opts->device_index >= devs.count) {
                fprintf(stderr, "[metal] Requested device index %d out of range (found %lu).\n",
                        opts->device_index, (unsigned long)devs.count);
                return NULL;
            }
            sel_idx = opts->device_index;
        } else if (opts && opts->device_name_substr && opts->device_name_substr[0]) {
            bool found = false;
            for (NSUInteger i = 0; i < devs.count; ++i) {
                kng_gpu_device_info_t tmp;
                metal_fill_device_info(devs[i], (int)i, &tmp);
                if (metal_name_matches(tmp.name, opts->device_name_substr)) {
                    sel_idx = (int)i;
                    found = true;
                    break;
                }
            }
            if (!found) {
                fprintf(stderr, "[metal] No Metal device matching \"%s\".\n", opts->device_name_substr);
                return NULL;
            }
        }

        id<MTLDevice> dev = devs[(NSUInteger)sel_idx];
        kng_gpu_device_info_t dev_info;
        metal_fill_device_info(dev, sel_idx, &dev_info);

        uint32_t req = (opts && opts->num_walkers > 0u) ? opts->num_walkers : dev_info.recommended_walkers;
        uint32_t nw = ((req + METAL_WALKERS_PER_TG - 1u) / METAL_WALKERS_PER_TG) * METAL_WALKERS_PER_TG;
        if (nw == 0u) nw = METAL_WALKERS_PER_TG;
        if (nw > KNG_MAX_GPU_WALKERS) nw = (KNG_MAX_GPU_WALKERS / METAL_WALKERS_PER_TG) * METAL_WALKERS_PER_TG;

        MTLCompileOptions *copts = [[MTLCompileOptions alloc] init];
        NSError *err = nil;
        NSString *src = [NSString stringWithFormat:
            @"#define METAL_BLOCK_THREADS %uu\n#define METAL_B_TH %uu\n#define METAL_WALKERS_PER_TG %uu\n%@",
            METAL_BLOCK_THREADS, METAL_B_TH, METAL_WALKERS_PER_TG, KNG_METAL_SHADER_SOURCE];
        id<MTLLibrary> lib = [dev newLibraryWithSource:src options:copts error:&err];
        if (!lib) {
            fprintf(stderr, "[metal] MSL shader compile failed: %s\n",
                    err ? [[err localizedDescription] UTF8String] : "unknown error");
            return NULL;
        }

        id<MTLFunction> fn_spawn = [lib newFunctionWithName:@"k_metal_spawn"];
        id<MTLFunction> fn_walk  = [lib newFunctionWithName:@"k_metal_walk_batch"];
        id<MTLFunction> fn_mark  = [lib newFunctionWithName:@"k_metal_mark_dead"];
        if (!fn_spawn || !fn_walk || !fn_mark) {
            fprintf(stderr, "[metal] Failed to resolve MSL kernel entrypoints.\n");
            return NULL;
        }

        id<MTLComputePipelineState> pso_spawn = [dev newComputePipelineStateWithFunction:fn_spawn error:&err];
        if (!pso_spawn) {
            fprintf(stderr, "[metal] Failed to create spawn PSO: %s\n",
                    err ? [[err localizedDescription] UTF8String] : "unknown error");
            return NULL;
        }
        id<MTLComputePipelineState> pso_walk = [dev newComputePipelineStateWithFunction:fn_walk error:&err];
        if (!pso_walk) {
            fprintf(stderr, "[metal] Failed to create walk PSO: %s\n",
                    err ? [[err localizedDescription] UTF8String] : "unknown error");
            return NULL;
        }
        id<MTLComputePipelineState> pso_mark = [dev newComputePipelineStateWithFunction:fn_mark error:&err];
        if (!pso_mark) {
            fprintf(stderr, "[metal] Failed to create mark_dead PSO: %s\n",
                    err ? [[err localizedDescription] UTF8String] : "unknown error");
            return NULL;
        }

        id<MTLCommandQueue> queue = [dev newCommandQueue];
        if (!queue) {
            fprintf(stderr, "[metal] Failed to create Metal command queue.\n");
            return NULL;
        }

        kng_metal_ctx_t *ctx = (kng_metal_ctx_t *)calloc(1, sizeof(kng_metal_ctx_t));
        if (!ctx) return NULL;
        ctx->device               = dev;
        ctx->queue                = queue;
        ctx->pso_spawn            = pso_spawn;
        ctx->pso_walk             = pso_walk;
        ctx->pso_mark_dead        = pso_mark;
        ctx->puzzle               = *puzzle;
        ctx->sched_meta           = tables->meta;
        ctx->num_walkers          = nw;
        ctx->pts_words            = (size_t)nw * KNG_WALKER_PTS_WORDS_PER_WALKER;
        ctx->meta_words           = (size_t)nw * KNG_WALKER_META_WORDS;
        ctx->enable_micro_dp      = opts ? opts->enable_micro_dp : false;
        ctx->max_steps_per_cmdbuf = 16u;
        ctx->batch_base           = 0ULL;

        {
            uint32_t k_br = (ctx->puzzle.bit_width - 1u <= 48u) ? 8u : 16u;
            double max_steps = 24.0 * pow(2.0, ctx->puzzle.dp_shift);
            uint64_t max_ticks = (uint64_t)ceil(max_steps / (double)k_br);
            if (max_ticks < 1ULL) max_ticks = 1ULL;
            ctx->k_br_mask       = k_br - 1u;
            ctx->max_trail_ticks = max_ticks;
        }

        size_t pts_bytes   = ctx->pts_words * sizeof(uint32_t);
        size_t meta_bytes  = ctx->meta_words * sizeof(uint32_t);
        size_t lut_bytes   = tables->lut_word_count * sizeof(uint32_t);
        size_t sched_bytes = tables->sched_word_count * sizeof(uint32_t);

        ctx->pts_buf     = [dev newBufferWithLength:pts_bytes options:MTLResourceStorageModeShared];
        ctx->meta_buf    = [dev newBufferWithLength:meta_bytes options:MTLResourceStorageModeShared];
        ctx->lut_buf     = [dev newBufferWithBytes:tables->lut_words length:lut_bytes options:MTLResourceStorageModeShared];
        ctx->sched_buf   = [dev newBufferWithBytes:tables->sched_words length:sched_bytes options:MTLResourceStorageModeShared];
        ctx->dp_ring_buf = [dev newBufferWithLength:sizeof(kng_output_ring_t) options:MTLResourceStorageModeShared];
        if (!ctx->pts_buf || !ctx->meta_buf || !ctx->lut_buf || !ctx->sched_buf || !ctx->dp_ring_buf) {
            fprintf(stderr, "[metal] Failed to allocate shared Metal buffers.\n");
            metal_vt_destroy(ctx);
            return NULL;
        }

        memset(ctx->pts_buf.contents, 0, pts_bytes);
        memset(ctx->meta_buf.contents, 0, meta_bytes);
        memset(ctx->dp_ring_buf.contents, 0, sizeof(kng_output_ring_t));

        uint32_t *meta_ptr = (uint32_t *)ctx->meta_buf.contents;
        uint64_t seed = (opts && opts->rng_seed) ? opts->rng_seed : 0x243F6A8885A308D3ULL;
        uint32_t dead = kng_dead_flags();
        for (uint32_t idx = 0u; idx < nw; ++idx) {
            uint64_t z = seed ^ ((uint64_t)idx * 0x9E3779B97F4A7C15ULL + 1ULL);
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
            z = z ^ (z >> 31);
            uint32_t rlo = (uint32_t)z, rhi = (uint32_t)(z >> 32);
            if (rlo == 0u && rhi == 0u) rlo = 1u;
            meta_ptr[(size_t)KNG_META_FLAGS  * nw + idx] = dead;
            meta_ptr[(size_t)KNG_META_RNG_LO * nw + idx] = rlo;
            meta_ptr[(size_t)KNG_META_RNG_HI * nw + idx] = rhi;
        }

        if (out_selected_dev) {
            dev_info.recommended_walkers = nw;
            *out_selected_dev = dev_info;
        }
        return ctx;
    }
}

static bool metal_vt_upload_state(
    void *raw,
    const uint32_t *pts_words,
    size_t pts_word_count,
    const uint32_t *meta_words,
    size_t meta_word_count,
    uint64_t batch_base
) {
    kng_metal_ctx_t *ctx = (kng_metal_ctx_t *)raw;
    if (!ctx || !pts_words || !meta_words) return false;
    if (pts_word_count != ctx->pts_words || meta_word_count != ctx->meta_words) return false;
    memcpy(ctx->pts_buf.contents,  pts_words,  pts_word_count  * sizeof(uint32_t));
    memcpy(ctx->meta_buf.contents, meta_words, meta_word_count * sizeof(uint32_t));
    ctx->batch_base = batch_base;
    return true;
}

static bool metal_vt_download_state(
    void *raw,
    uint32_t *pts_words,
    size_t pts_word_count,
    uint32_t *meta_words,
    size_t meta_word_count,
    uint64_t *out_batch_base
) {
    kng_metal_ctx_t *ctx = (kng_metal_ctx_t *)raw;
    if (!ctx || !pts_words || !meta_words) return false;
    if (pts_word_count != ctx->pts_words || meta_word_count != ctx->meta_words) return false;
    memcpy(pts_words,  ctx->pts_buf.contents,  pts_word_count  * sizeof(uint32_t));
    memcpy(meta_words, ctx->meta_buf.contents, meta_word_count * sizeof(uint32_t));
    if (out_batch_base) *out_batch_base = ctx->batch_base;
    return true;
}

static bool metal_vt_download_state_range(
    void *raw,
    uint32_t walker_offset,
    uint32_t walker_count,
    uint32_t *pts_words,
    uint32_t *meta_words,
    uint64_t *out_batch_base
) {
    kng_metal_ctx_t *ctx = (kng_metal_ctx_t *)raw;
    if (!ctx || walker_offset > ctx->num_walkers || walker_count > ctx->num_walkers - walker_offset) return false;
    uint32_t nw = ctx->num_walkers;
    if (pts_words) {
        const uint32_t *src = (const uint32_t *)ctx->pts_buf.contents;
        const uint32_t n_planes = KNG_WALKER_PTS_WORDS_PER_WALKER / 4u;
        for (uint32_t p = 0u; p < n_planes; ++p) {
            memcpy(pts_words + (size_t)p * walker_count * 4u,
                   src + ((size_t)p * nw + walker_offset) * 4u,
                   (size_t)walker_count * 16u);
        }
    }
    if (meta_words) {
        const uint32_t *src = (const uint32_t *)ctx->meta_buf.contents;
        for (uint32_t m = 0u; m < KNG_WALKER_META_WORDS; ++m) {
            memcpy(meta_words + (size_t)m * walker_count,
                   src + (size_t)m * nw + walker_offset,
                   (size_t)walker_count * sizeof(uint32_t));
        }
    }
    if (out_batch_base) *out_batch_base = ctx->batch_base;
    return true;
}

static bool metal_vt_upload_state_range(
    void *raw,
    uint32_t walker_offset,
    uint32_t walker_count,
    const uint32_t *pts_words,
    const uint32_t *meta_words,
    uint64_t batch_base
) {
    kng_metal_ctx_t *ctx = (kng_metal_ctx_t *)raw;
    if (!ctx || walker_offset > ctx->num_walkers || walker_count > ctx->num_walkers - walker_offset) return false;
    uint32_t nw = ctx->num_walkers;
    if (pts_words) {
        uint32_t *dst = (uint32_t *)ctx->pts_buf.contents;
        const uint32_t n_planes = KNG_WALKER_PTS_WORDS_PER_WALKER / 4u;
        for (uint32_t p = 0u; p < n_planes; ++p) {
            memcpy(dst + ((size_t)p * nw + walker_offset) * 4u,
                   pts_words + (size_t)p * walker_count * 4u,
                   (size_t)walker_count * 16u);
        }
    }
    if (meta_words) {
        uint32_t *dst = (uint32_t *)ctx->meta_buf.contents;
        for (uint32_t m = 0u; m < KNG_WALKER_META_WORDS; ++m) {
            memcpy(dst + (size_t)m * nw + walker_offset,
                   meta_words + (size_t)m * walker_count,
                   (size_t)walker_count * sizeof(uint32_t));
        }
    }
    ctx->batch_base = batch_base;
    return true;
}

static bool metal_vt_mark_range_dead(
    void *raw,
    uint32_t walker_offset,
    uint32_t walker_count
) {
    @autoreleasepool {
        kng_metal_ctx_t *ctx = (kng_metal_ctx_t *)raw;
        if (!ctx || walker_offset > ctx->num_walkers || walker_count > ctx->num_walkers - walker_offset) return false;
        if (walker_count == 0u) return true;
        kng_metal_params_t p;
        metal_fill_params(ctx, &p);
        p.mark_offset = walker_offset;
        p.mark_count  = walker_count;
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:ctx->pso_mark_dead];
        [enc setBuffer:ctx->meta_buf offset:0 atIndex:0];
        [enc setBytes:&p length:sizeof(p) atIndex:1];
        NSUInteger tgs = (walker_count + 255u) / 256u;
        [enc dispatchThreadgroups:MTLSizeMake(tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        return cb.status == MTLCommandBufferStatusCompleted;
    }
}

static bool metal_vt_spawn_step(void *raw, uint32_t stage, double *out_ms) {
    @autoreleasepool {
        kng_metal_ctx_t *ctx = (kng_metal_ctx_t *)raw;
        if (!ctx) return false;
        double t0 = metal_now_ms();
        kng_metal_params_t p;
        metal_fill_params(ctx, &p);
        p.stage = stage;

        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:ctx->pso_spawn];
        [enc setBuffer:ctx->pts_buf offset:0 atIndex:0];
        [enc setBuffer:ctx->meta_buf offset:0 atIndex:1];
        [enc setBuffer:ctx->lut_buf offset:0 atIndex:2];
        [enc setBuffer:ctx->sched_buf offset:0 atIndex:3];
        [enc setBytes:&p length:sizeof(p) atIndex:4];
        NSUInteger tgs = (ctx->num_walkers + METAL_BLOCK_THREADS - 1u) / METAL_BLOCK_THREADS;
        [enc dispatchThreadgroups:MTLSizeMake(tgs, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(METAL_BLOCK_THREADS, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            fprintf(stderr, "[metal] spawn command buffer failed (status=%ld).\n", (long)cb.status);
            return false;
        }
        if (out_ms) *out_ms = metal_now_ms() - t0;
        return true;
    }
}

static bool metal_vt_walk_slice(
    void *raw,
    uint32_t steps_per_dispatch,
    uint32_t stage,
    kng_dp_record_t *out_dps,
    size_t max_dps,
    kng_dp_record_t *out_micro_dps,
    size_t max_micro_dps,
    kng_dispatch_stats_t *out_stats
) {
    @autoreleasepool {
        kng_metal_ctx_t *ctx = (kng_metal_ctx_t *)raw;
        if (!ctx || steps_per_dispatch == 0u) return false;

        double slice_t0 = metal_now_ms();
        kng_dispatch_stats_t tot;
        memset(&tot, 0, sizeof(tot));
        size_t nf = 0u, nm = 0u;
        bool any_full_dp = false;
        NSUInteger n_tgs = ctx->num_walkers / METAL_WALKERS_PER_TG;

        uint32_t done = 0u;
        while (done < steps_per_dispatch) {
            uint32_t sub = steps_per_dispatch - done;
            if (sub > ctx->max_steps_per_cmdbuf) sub = ctx->max_steps_per_cmdbuf;

            memset(ctx->dp_ring_buf.contents, 0, 32);

            kng_metal_params_t p;
            metal_fill_params(ctx, &p);
            p.steps_per_dispatch = sub;
            p.batch_base         = ctx->batch_base + (uint64_t)done;
            p.stage              = stage;

            double sub_t0 = metal_now_ms();
            id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:ctx->pso_walk];
            [enc setBuffer:ctx->pts_buf offset:0 atIndex:0];
            [enc setBuffer:ctx->meta_buf offset:0 atIndex:1];
            [enc setBuffer:ctx->lut_buf offset:0 atIndex:2];
            [enc setBuffer:ctx->dp_ring_buf offset:0 atIndex:3];
            [enc setBytes:&p length:sizeof(p) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(n_tgs, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(METAL_BLOCK_THREADS, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) {
                fprintf(stderr, "[metal] walk command buffer failed (status=%ld).\n", (long)cb.status);
                return false;
            }

            double gpu_ms = (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
            if (gpu_ms <= 0.0) gpu_ms = metal_now_ms() - sub_t0;
            if (gpu_ms > 26.0 && ctx->max_steps_per_cmdbuf > 1u) {
                uint32_t next = (uint32_t)floor((double)sub * 22.0 / gpu_ms);
                ctx->max_steps_per_cmdbuf = (next < 1u) ? 1u : next;
            } else if (gpu_ms > 0.0 && gpu_ms < 14.0 && sub == ctx->max_steps_per_cmdbuf && ctx->max_steps_per_cmdbuf < 64u) {
                uint32_t next = (gpu_ms > 1.0) ? (uint32_t)floor((double)sub * 22.0 / gpu_ms) : (sub * 4u);
                if (next <= ctx->max_steps_per_cmdbuf) next = ctx->max_steps_per_cmdbuf + 1u;
                ctx->max_steps_per_cmdbuf = (next > 64u) ? 64u : next;
            }

            const kng_output_ring_t *ring = (const kng_output_ring_t *)ctx->dp_ring_buf.contents;
            tot.ord_steps    += (uint64_t)ring->ord_steps;
            tot.esc_steps    += (uint64_t)ring->esc_steps;
            tot.brent_steps  += (uint64_t)ring->brent_steps;
            tot.ovf_respawns += (uint64_t)ring->ovf_respawns;

            if (ring->dp_count > 0u) any_full_dp = true;
            uint32_t take_f = ring->dp_count < KNG_FULL_DP_RING_CAP ? ring->dp_count : KNG_FULL_DP_RING_CAP;
            for (uint32_t i = 0u; i < take_f && nf < max_dps; ++i) {
                if (out_dps) out_dps[nf] = ring->dps[i];
                nf++;
            }
            uint32_t take_m = ring->micro_count < KNG_MICRO_DP_RING_CAP ? ring->micro_count : KNG_MICRO_DP_RING_CAP;
            for (uint32_t i = 0u; i < take_m && nm < max_micro_dps; ++i) {
                if (out_micro_dps) out_micro_dps[nm] = ring->dps[KNG_FULL_DP_RING_CAP + i];
                nm++;
            }

            done += sub;
        }

        ctx->batch_base += (uint64_t)steps_per_dispatch;
        tot.slice_ms       = metal_now_ms() - slice_t0;
        tot.dp_count       = nf;
        tot.micro_dp_count = nm;
        if (out_stats) *out_stats = tot;

        if (any_full_dp || tot.ovf_respawns > 0ULL) {
            double sp_ms = 0.0;
            if (!metal_vt_spawn_step(raw, stage, &sp_ms)) return false;
        }
        return true;
    }
}

static void metal_vt_get_layout(
    void *raw,
    uint32_t *out_num_walkers,
    size_t *out_pts_words,
    size_t *out_meta_words
) {
    kng_metal_ctx_t *ctx = (kng_metal_ctx_t *)raw;
    if (!ctx) {
        if (out_num_walkers) *out_num_walkers = 0u;
        if (out_pts_words)   *out_pts_words   = 0u;
        if (out_meta_words)  *out_meta_words  = 0u;
        return;
    }
    if (out_num_walkers) *out_num_walkers = ctx->num_walkers;
    if (out_pts_words)   *out_pts_words   = ctx->pts_words;
    if (out_meta_words)  *out_meta_words  = ctx->meta_words;
}

static const kng_gpu_vtable_t METAL_VTABLE = {
    .engine_name          = "metal",
    .list_devices         = metal_vt_list_devices,
    .create               = metal_vt_create,
    .destroy              = metal_vt_destroy,
    .upload_state         = metal_vt_upload_state,
    .download_state       = metal_vt_download_state,
    .spawn_step           = metal_vt_spawn_step,
    .walk_slice           = metal_vt_walk_slice,
    .get_layout           = metal_vt_get_layout,
    .download_state_range = metal_vt_download_state_range,
    .upload_state_range   = metal_vt_upload_state_range,
    .mark_range_dead      = metal_vt_mark_range_dead
};

const kng_gpu_vtable_t *kng_metal_backend_vtable(void) {
    return &METAL_VTABLE;
}
