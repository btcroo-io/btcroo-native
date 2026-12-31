#include "gpu_backend.h"
#include "cuda_asm_loader.h"
#include <cuda_runtime.h>
#include <ctype.h>
#include <math.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifndef _WIN32
#include <time.h>
#endif

#if defined(_MSC_VER) && !defined(__CUDA_ARCH__) && !defined(__builtin_expect)
#define __builtin_expect(expr, val) (expr)
#endif

/* ============================================================================
 * Native NVIDIA CUDA Backend (`sm_61..sm_120`)
 *
 * Key Architectural Invariants:
 *   1. ZERO `"=&r"` PTX constraints — uses CUDA 12.0+ scoped virtual registers
 *      (`{ .reg .u32 ...; }`) so nvcc V12.0..V12.8 compiles with 0 warnings!
 *   2. Production `k_shift = 0` with exact 128-bit signed `delta_L` (ZERO coset
 *      saturation!).
 *   3. 100% Bit-Exact Canonical Min-X Stateless Cycle Exit (`mode 0/1/2/3/4`,
 *      orthogonal `esc2`, 20-bit `p1`, `prev_cmin` + `reentry`), identical to
 *      WebGPU (`kng_webgpu.wgsl`) and `sim_merge_dp_v2.c`.
 *   4. SMEM-cached 512-entry `(jx, jy)` jump LUT (`32.5 KiB` static SMEM <= 48 KiB)
 *      + `__shfl_xor_sync` warp butterfly + 1-root block batch inversion
 *      (`__launch_bounds__(512, 1)`, 0 register spills).
 *   5. Emits BOTH Full DPs (`2^40.5`, respawns walker) AND Native Micro-DPs
 *      (`2^36`, trail continues uninterrupted!) into pinned host ring buffer.
 *   6. Separate `k_spawn_and_project` vs `k_walk_batch` kernels so initial spawn
 *      never exceeds the `<= 28 ms` Windows WDDM TDR kernel slice cap!
 * ============================================================================ */

#define CUDA_DEFAULT_BLOCK_THREADS 512u
#define CUDA_DEFAULT_B_TH_M2       928u
#define CUDA_DEFAULT_B_TH_M1       1024u
#define CUDA_SPAWN_CHUNK_WALKERS   2097152u
#define CUDA_XFER_CHUNK_WALKERS    131072u

enum KngLayoutMode {
    KNG_LAYOUT_M1_LINEAR     = 0,
    KNG_LAYOUT_M2_TILED_JLOG = 1
};

#ifndef KNG_CUDA_EXPERIMENTAL_KERNELS
#define KNG_CUDA_EXPERIMENTAL_KERNELS 0
#endif

__host__ __device__ constexpr uint32_t kng_next_pow2_u32(uint32_t v) {
    uint32_t p = 1u;
    while (p < v) p <<= 1u;
    return p;
}

#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        cudaError_t _err = (call);                                              \
        if (_err != cudaSuccess) {                                              \
            fprintf(stderr, "[cuda] %s failed at %s:%d: %s\n",                  \
                    #call, __FILE__, __LINE__, cudaGetErrorString(_err));       \
            return false;                                                       \
        }                                                                       \
    } while (0)

#define CUDA_CHECK_PTR(call)                                                    \
    do {                                                                        \
        cudaError_t _err = (call);                                              \
        if (_err != cudaSuccess) {                                              \
            fprintf(stderr, "[cuda] %s failed at %s:%d: %s\n",                  \
                    #call, __FILE__, __LINE__, cudaGetErrorString(_err));       \
            goto fail;                                                          \
        }                                                                       \
    } while (0)

/* ==================== Device Kernel Parameters ==================== */

struct Fe256;

struct CudaWalkParams {
    uint32_t num_walkers;
    uint32_t b_th;
    uint32_t walker_offset;
    uint32_t walker_chunk;
    uint32_t steps_per_dispatch;
    uint32_t stage;
    uint32_t n_bits;
    uint32_t sched_L;
    uint32_t sched_R;
    uint32_t sched_K;
    uint32_t sched_NbT;
    uint32_t sched_NbW;
    uint32_t sched_S;
    uint32_t sched_NV;
    uint32_t tame_mode;
    uint32_t dp_thresh_hi;
    uint32_t dp_thresh_lo;
    uint32_t micro_dp_hi;
    uint32_t micro_dp_lo;
    uint32_t enable_micro_dp;
    uint32_t any_dp_hi;
    uint32_t k_br_mask;
    uint32_t pref_valid;
    uint32_t pref_parity;
    uint32_t jlog_phase;
    uint32_t persist_l2_bytes;
    uint64_t batch_base;
    uint64_t max_trail_ticks;
    Fe256   *wh_fb_scratch;
};

static_assert(sizeof(CudaWalkParams) == 128u, "CudaWalkParams ABI size mismatch");
static_assert(offsetof(CudaWalkParams, num_walkers) == 0u, "offset num_walkers");
static_assert(offsetof(CudaWalkParams, b_th) == 4u, "offset b_th");
static_assert(offsetof(CudaWalkParams, walker_offset) == 8u, "offset walker_offset");
static_assert(offsetof(CudaWalkParams, walker_chunk) == 12u, "offset walker_chunk");
static_assert(offsetof(CudaWalkParams, steps_per_dispatch) == 16u, "offset steps_per_dispatch");
static_assert(offsetof(CudaWalkParams, stage) == 20u, "offset stage");
static_assert(offsetof(CudaWalkParams, n_bits) == 24u, "offset n_bits");
static_assert(offsetof(CudaWalkParams, sched_L) == 28u, "offset sched_L");
static_assert(offsetof(CudaWalkParams, sched_R) == 32u, "offset sched_R");
static_assert(offsetof(CudaWalkParams, sched_K) == 36u, "offset sched_K");
static_assert(offsetof(CudaWalkParams, sched_NbT) == 40u, "offset sched_NbT");
static_assert(offsetof(CudaWalkParams, sched_NbW) == 44u, "offset sched_NbW");
static_assert(offsetof(CudaWalkParams, sched_S) == 48u, "offset sched_S");
static_assert(offsetof(CudaWalkParams, sched_NV) == 52u, "offset sched_NV");
static_assert(offsetof(CudaWalkParams, tame_mode) == 56u, "offset tame_mode");
static_assert(offsetof(CudaWalkParams, dp_thresh_hi) == 60u, "offset dp_thresh_hi");
static_assert(offsetof(CudaWalkParams, dp_thresh_lo) == 64u, "offset dp_thresh_lo");
static_assert(offsetof(CudaWalkParams, micro_dp_hi) == 68u, "offset micro_dp_hi");
static_assert(offsetof(CudaWalkParams, micro_dp_lo) == 72u, "offset micro_dp_lo");
static_assert(offsetof(CudaWalkParams, enable_micro_dp) == 76u, "offset enable_micro_dp");
static_assert(offsetof(CudaWalkParams, any_dp_hi) == 80u, "offset any_dp_hi");
static_assert(offsetof(CudaWalkParams, k_br_mask) == 84u, "offset k_br_mask");
static_assert(offsetof(CudaWalkParams, pref_valid) == 88u, "offset pref_valid");
static_assert(offsetof(CudaWalkParams, pref_parity) == 92u, "offset pref_parity");
static_assert(offsetof(CudaWalkParams, jlog_phase) == 96u, "offset jlog_phase");
static_assert(offsetof(CudaWalkParams, persist_l2_bytes) == 100u, "offset persist_l2_bytes");
static_assert(offsetof(CudaWalkParams, batch_base) == 104u, "offset batch_base");
static_assert(offsetof(CudaWalkParams, max_trail_ticks) == 112u, "offset max_trail_ticks");
static_assert(offsetof(CudaWalkParams, wh_fb_scratch) == 120u, "offset wh_fb_scratch");

struct Fe256 {
    uint32_t d[8];
};

struct S192 {
    uint32_t w[6];
};

struct U128 {
    uint32_t w[4];
};

struct JacPt {
    Fe256    x;
    Fe256    y;
    Fe256    z;
    uint32_t inf;
};

/* ==================== Scoped-PTX 256-bit secp256k1 Field Math ==================== */
/* Prime p = 2^256 - 2^32 - 977 (0xFFFFFFFF...FFFFFFFEFFFFFC2F)                   */
/* ZERO `"=&r"` constraints: every asm block uses local `.reg .u32` temporaries!   */

__device__ __forceinline__ Fe256 fe_zero_dev() {
    Fe256 r;
    #pragma unroll
    for (int i = 0; i < 8; ++i) r.d[i] = 0u;
    return r;
}

__device__ __forceinline__ Fe256 fe_one_dev() {
    Fe256 r = fe_zero_dev();
    r.d[0] = 1u;
    return r;
}

__device__ __forceinline__ bool fe_is_zero_dev(const Fe256 &a) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    if (__builtin_expect(a.d[0] != 0u, 1)) return false;
#endif
    return (a.d[0] | a.d[1] | a.d[2] | a.d[3] |
            a.d[4] | a.d[5] | a.d[6] | a.d[7]) == 0u;
}

/* Fast canonical normalization: skips 17-op carry chain on 1 - 2^-192 (or 1 - 2^-32 1-inst gate) of calls! */
__device__ __forceinline__ void fe_norm_inplace(Fe256 &a) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    if (__builtin_expect(a.d[7] != 0xFFFFFFFFu, 1)) return;
#endif
    if ((a.d[2] & a.d[3] & a.d[4] & a.d[5] & a.d[6] & a.d[7]) != 0xFFFFFFFFu) return;
    uint32_t u0, u1, u2, u3, u4, u5, u6, u7, c;
    asm volatile(
        "{\n\t"
        ".reg .u32 _t0, _t1, _t2, _t3, _t4, _t5, _t6, _t7, _c;\n\t"
        "add.cc.u32  _t0, %9,  0x3d1;\n\t"
        "addc.cc.u32 _t1, %10, 1;\n\t"
        "addc.cc.u32 _t2, %11, 0;\n\t"
        "addc.cc.u32 _t3, %12, 0;\n\t"
        "addc.cc.u32 _t4, %13, 0;\n\t"
        "addc.cc.u32 _t5, %14, 0;\n\t"
        "addc.cc.u32 _t6, %15, 0;\n\t"
        "addc.cc.u32 _t7, %16, 0;\n\t"
        "addc.u32    _c,  0,   0;\n\t"
        "mov.u32 %0, _t0; mov.u32 %1, _t1; mov.u32 %2, _t2; mov.u32 %3, _t3;\n\t"
        "mov.u32 %4, _t4; mov.u32 %5, _t5; mov.u32 %6, _t6; mov.u32 %7, _t7;\n\t"
        "mov.u32 %8, _c;\n\t"
        "}\n\t"
        : "=r"(u0), "=r"(u1), "=r"(u2), "=r"(u3),
          "=r"(u4), "=r"(u5), "=r"(u6), "=r"(u7), "=r"(c)
        : "r"(a.d[0]), "r"(a.d[1]), "r"(a.d[2]), "r"(a.d[3]),
          "r"(a.d[4]), "r"(a.d[5]), "r"(a.d[6]), "r"(a.d[7])
    );
    if (c) {
        a.d[0] = u0; a.d[1] = u1; a.d[2] = u2; a.d[3] = u3;
        a.d[4] = u4; a.d[5] = u5; a.d[6] = u6; a.d[7] = u7;
    }
}

__device__ __forceinline__ Fe256 fe_norm_dev(Fe256 a) {
    fe_norm_inplace(a);
    return a;
}

__device__ __forceinline__ Fe256 fe_add_dev(const Fe256 &a, const Fe256 &b) {
    uint32_t t0, t1, t2, t3, t4, t5, t6, t7, c1;
    asm volatile(
        "{\n\t"
        ".reg .u32 _t0, _t1, _t2, _t3, _t4, _t5, _t6, _t7, _c;\n\t"
        "add.cc.u32  _t0, %9,  %17;\n\t"
        "addc.cc.u32 _t1, %10, %18;\n\t"
        "addc.cc.u32 _t2, %11, %19;\n\t"
        "addc.cc.u32 _t3, %12, %20;\n\t"
        "addc.cc.u32 _t4, %13, %21;\n\t"
        "addc.cc.u32 _t5, %14, %22;\n\t"
        "addc.cc.u32 _t6, %15, %23;\n\t"
        "addc.cc.u32 _t7, %16, %24;\n\t"
        "addc.u32    _c,  0,   0;\n\t"
        "mov.u32 %0, _t0; mov.u32 %1, _t1; mov.u32 %2, _t2; mov.u32 %3, _t3;\n\t"
        "mov.u32 %4, _t4; mov.u32 %5, _t5; mov.u32 %6, _t6; mov.u32 %7, _t7;\n\t"
        "mov.u32 %8, _c;\n\t"
        "}\n\t"
        : "=r"(t0), "=r"(t1), "=r"(t2), "=r"(t3),
          "=r"(t4), "=r"(t5), "=r"(t6), "=r"(t7), "=r"(c1)
        : "r"(a.d[0]), "r"(a.d[1]), "r"(a.d[2]), "r"(a.d[3]),
          "r"(a.d[4]), "r"(a.d[5]), "r"(a.d[6]), "r"(a.d[7]),
          "r"(b.d[0]), "r"(b.d[1]), "r"(b.d[2]), "r"(b.d[3]),
          "r"(b.d[4]), "r"(b.d[5]), "r"(b.d[6]), "r"(b.d[7])
    );
    uint32_t m = 0u - c1;
    uint32_t k0 = m & 977u, k1 = m & 1u;
    asm volatile(
        "add.cc.u32  %0, %0, %8;\n\t"
        "addc.cc.u32 %1, %1, %9;\n\t"
        "addc.cc.u32 %2, %2, 0;\n\t"
        "addc.cc.u32 %3, %3, 0;\n\t"
        "addc.cc.u32 %4, %4, 0;\n\t"
        "addc.cc.u32 %5, %5, 0;\n\t"
        "addc.cc.u32 %6, %6, 0;\n\t"
        "addc.u32    %7, %7, 0;\n\t"
        : "+r"(t0), "+r"(t1), "+r"(t2), "+r"(t3),
          "+r"(t4), "+r"(t5), "+r"(t6), "+r"(t7)
        : "r"(k0), "r"(k1)
    );
    Fe256 r = {{ t0, t1, t2, t3, t4, t5, t6, t7 }};
    fe_norm_inplace(r);
    return r;
}

/* Lazy branchless subtraction: exact for any a in [0, 2^256-1] and canonical b in [0, p-1].
 * When both a, b in [0, p-1], output is already strictly in [0, p-1]! */
__device__ __forceinline__ Fe256 fe_sub_opt(const Fe256 &a, const Fe256 &b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    /* Cold-borrow exact subtraction: when a < b (br=-1), adding p = subtracting K = 2^32 + 977;
     * borrow out of limb 1 occurs with probability <= 2^-33 -> skip 6 subc on 99.99999999% of calls! */
    uint32_t t0, t1, t2, t3, t4, t5, t6, t7, b2;
    asm(
        "{\n\t"
        ".reg .u32 _t0,_t1,_t2,_t3,_t4,_t5,_t6,_t7,_br,_k0,_k1;\n\t"
        "sub.cc.u32  _t0, %9,  %17;\n\t"
        "subc.cc.u32 _t1, %10, %18;\n\t"
        "subc.cc.u32 _t2, %11, %19;\n\t"
        "subc.cc.u32 _t3, %12, %20;\n\t"
        "subc.cc.u32 _t4, %13, %21;\n\t"
        "subc.cc.u32 _t5, %14, %22;\n\t"
        "subc.cc.u32 _t6, %15, %23;\n\t"
        "subc.cc.u32 _t7, %16, %24;\n\t"
        "subc.u32    _br, 0,   0;\n\t"
        "and.b32     _k0, _br, 977;\n\t"
        "and.b32     _k1, _br, 1;\n\t"
        "sub.cc.u32  %0,  _t0, _k0;\n\t"
        "subc.cc.u32 %1,  _t1, _k1;\n\t"
        "subc.u32    %8,  0,   0;\n\t"
        "mov.u32 %2, _t2; mov.u32 %3, _t3; mov.u32 %4, _t4;\n\t"
        "mov.u32 %5, _t5; mov.u32 %6, _t6; mov.u32 %7, _t7;\n\t"
        "}\n\t"
        : "=r"(t0), "=r"(t1), "=r"(t2), "=r"(t3),
          "=r"(t4), "=r"(t5), "=r"(t6), "=r"(t7), "=r"(b2)
        : "r"(a.d[0]), "r"(a.d[1]), "r"(a.d[2]), "r"(a.d[3]),
          "r"(a.d[4]), "r"(a.d[5]), "r"(a.d[6]), "r"(a.d[7]),
          "r"(b.d[0]), "r"(b.d[1]), "r"(b.d[2]), "r"(b.d[3]),
          "r"(b.d[4]), "r"(b.d[5]), "r"(b.d[6]), "r"(b.d[7])
    );
    if (__builtin_expect(b2 != 0u, 0)) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 800 || __CUDA_ARCH__ == 900)
        asm volatile(
#else
        asm(
#endif
            "sub.cc.u32  %0, %0, 1;\n\t"
            "subc.cc.u32 %1, %1, 0;\n\t"
            "subc.cc.u32 %2, %2, 0;\n\t"
            "subc.cc.u32 %3, %3, 0;\n\t"
            "subc.cc.u32 %4, %4, 0;\n\t"
            "subc.u32    %5, %5, 0;\n\t"
            : "+r"(t2), "+r"(t3), "+r"(t4), "+r"(t5), "+r"(t6), "+r"(t7)
        );
    }
    Fe256 r = {{ t0, t1, t2, t3, t4, t5, t6, t7 }};
    return r;
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    uint32_t t0, t1, t2, t3, t4, t5, t6, t7;
    asm(
        "{\n\t"
        ".reg .u32 _t0,_t1,_t2,_t3,_t4,_t5,_t6,_t7,_br,_k0,_k1;\n\t"
        "sub.cc.u32  _t0, %8,  %16;\n\t"
        "subc.cc.u32 _t1, %9,  %17;\n\t"
        "subc.cc.u32 _t2, %10, %18;\n\t"
        "subc.cc.u32 _t3, %11, %19;\n\t"
        "subc.cc.u32 _t4, %12, %20;\n\t"
        "subc.cc.u32 _t5, %13, %21;\n\t"
        "subc.cc.u32 _t6, %14, %22;\n\t"
        "subc.cc.u32 _t7, %15, %23;\n\t"
        "subc.u32    _br, 0,   0;\n\t"
        "and.b32     _k0, _br, 0xfffffc2f;\n\t"
        "and.b32     _k1, _br, 0xfffffffe;\n\t"
        "add.cc.u32  %0,  _t0, _k0;\n\t"
        "addc.cc.u32 %1,  _t1, _k1;\n\t"
        "addc.cc.u32 %2,  _t2, _br;\n\t"
        "addc.cc.u32 %3,  _t3, _br;\n\t"
        "addc.cc.u32 %4,  _t4, _br;\n\t"
        "addc.cc.u32 %5,  _t5, _br;\n\t"
        "addc.cc.u32 %6,  _t6, _br;\n\t"
        "addc.u32    %7,  _t7, _br;\n\t"
        "}\n\t"
        : "=r"(t0), "=r"(t1), "=r"(t2), "=r"(t3),
          "=r"(t4), "=r"(t5), "=r"(t6), "=r"(t7)
        : "r"(a.d[0]), "r"(a.d[1]), "r"(a.d[2]), "r"(a.d[3]),
          "r"(a.d[4]), "r"(a.d[5]), "r"(a.d[6]), "r"(a.d[7]),
          "r"(b.d[0]), "r"(b.d[1]), "r"(b.d[2]), "r"(b.d[3]),
          "r"(b.d[4]), "r"(b.d[5]), "r"(b.d[6]), "r"(b.d[7])
    );
    Fe256 r = {{ t0, t1, t2, t3, t4, t5, t6, t7 }};
    return r;
#else
    uint32_t t0, t1, t2, t3, t4, t5, t6, t7, br;
    asm volatile(
        "{\n\t"
        ".reg .u32 _t0, _t1, _t2, _t3, _t4, _t5, _t6, _t7, _br;\n\t"
        "sub.cc.u32  _t0, %9,  %17;\n\t"
        "subc.cc.u32 _t1, %10, %18;\n\t"
        "subc.cc.u32 _t2, %11, %19;\n\t"
        "subc.cc.u32 _t3, %12, %20;\n\t"
        "subc.cc.u32 _t4, %13, %21;\n\t"
        "subc.cc.u32 _t5, %14, %22;\n\t"
        "subc.cc.u32 _t6, %15, %23;\n\t"
        "subc.cc.u32 _t7, %16, %24;\n\t"
        "subc.u32    _br, 0,   0;\n\t"
        "mov.u32 %0, _t0; mov.u32 %1, _t1; mov.u32 %2, _t2; mov.u32 %3, _t3;\n\t"
        "mov.u32 %4, _t4; mov.u32 %5, _t5; mov.u32 %6, _t6; mov.u32 %7, _t7;\n\t"
        "mov.u32 %8, _br;\n\t"
        "}\n\t"
        : "=r"(t0), "=r"(t1), "=r"(t2), "=r"(t3),
          "=r"(t4), "=r"(t5), "=r"(t6), "=r"(t7), "=r"(br)
        : "r"(a.d[0]), "r"(a.d[1]), "r"(a.d[2]), "r"(a.d[3]),
          "r"(a.d[4]), "r"(a.d[5]), "r"(a.d[6]), "r"(a.d[7]),
          "r"(b.d[0]), "r"(b.d[1]), "r"(b.d[2]), "r"(b.d[3]),
          "r"(b.d[4]), "r"(b.d[5]), "r"(b.d[6]), "r"(b.d[7])
    );
    uint32_t k0 = br & 977u, k1 = br & 1u;
    asm volatile(
        "sub.cc.u32  %0, %0, %8;\n\t"
        "subc.cc.u32 %1, %1, %9;\n\t"
        "subc.cc.u32 %2, %2, 0;\n\t"
        "subc.cc.u32 %3, %3, 0;\n\t"
        "subc.cc.u32 %4, %4, 0;\n\t"
        "subc.cc.u32 %5, %5, 0;\n\t"
        "subc.cc.u32 %6, %6, 0;\n\t"
        "subc.u32    %7, %7, 0;\n\t"
        : "+r"(t0), "+r"(t1), "+r"(t2), "+r"(t3),
          "+r"(t4), "+r"(t5), "+r"(t6), "+r"(t7)
        : "r"(k0), "r"(k1)
    );
    Fe256 r = {{ t0, t1, t2, t3, t4, t5, t6, t7 }};
    return r;
#endif
}

__device__ __forceinline__ Fe256 fe_sub_dev(const Fe256 &a, const Fe256 &b) {
    Fe256 r = fe_sub_opt(a, b);
    fe_norm_inplace(r);
    return r;
}

/* Fused 3-operand modular double subtraction (a - b - c) mod p -> canonical [0, p-1]
 * Exact for any a in [0, 2^256-1] and canonical b, c in [0, p-1]:
 *   S = b + c = s + cs*2^256 in [0, 2p-2]; a - S = t - q*2^256 with q in {0, 1, 2};
 *   (t - q*2^256) + q*p = t - q*(2^32 + 977), plus rare +p if t < K when q == 1 (< 2^-224). */
__device__ __forceinline__ Fe256 fe_sub2_norm(const Fe256 &a, const Fe256 &b, const Fe256 &c) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    uint32_t t0, t1, t2, t3, t4, t5, t6, t7, b2;
    asm(
        "{\n\t"
        ".reg .u32 _s0,_s1,_s2,_s3,_s4,_s5,_s6,_s7,_t0,_t1,_t2,_t3,_t4,_t5,_t6,_t7,_cs,_br,_q,_k0;\n\t"
        "add.cc.u32  _s0, %17, %25;\n\t"
        "addc.cc.u32 _s1, %18, %26;\n\t"
        "addc.cc.u32 _s2, %19, %27;\n\t"
        "addc.cc.u32 _s3, %20, %28;\n\t"
        "addc.cc.u32 _s4, %21, %29;\n\t"
        "addc.cc.u32 _s5, %22, %30;\n\t"
        "addc.cc.u32 _s6, %23, %31;\n\t"
        "addc.cc.u32 _s7, %24, %32;\n\t"
        "addc.u32    _cs, 0,   0;\n\t"
        "sub.cc.u32  _t0, %9,  _s0;\n\t"
        "subc.cc.u32 _t1, %10, _s1;\n\t"
        "subc.cc.u32 _t2, %11, _s2;\n\t"
        "subc.cc.u32 _t3, %12, _s3;\n\t"
        "subc.cc.u32 _t4, %13, _s4;\n\t"
        "subc.cc.u32 _t5, %14, _s5;\n\t"
        "subc.cc.u32 _t6, %15, _s6;\n\t"
        "subc.cc.u32 _t7, %16, _s7;\n\t"
        "subc.u32    _br, 0,   _cs;\n\t"
        "neg.s32     _q,  _br;\n\t"
        "mul.lo.u32  _k0, _q,  977;\n\t"
        "sub.cc.u32  %0,  _t0, _k0;\n\t"
        "subc.cc.u32 %1,  _t1, _q;\n\t"
        "subc.u32    %8,  0,   0;\n\t"
        "mov.u32 %2, _t2; mov.u32 %3, _t3; mov.u32 %4, _t4;\n\t"
        "mov.u32 %5, _t5; mov.u32 %6, _t6; mov.u32 %7, _t7;\n\t"
        "}\n\t"
        : "=r"(t0), "=r"(t1), "=r"(t2), "=r"(t3),
          "=r"(t4), "=r"(t5), "=r"(t6), "=r"(t7), "=r"(b2)
        : "r"(a.d[0]), "r"(a.d[1]), "r"(a.d[2]), "r"(a.d[3]),
          "r"(a.d[4]), "r"(a.d[5]), "r"(a.d[6]), "r"(a.d[7]),
          "r"(b.d[0]), "r"(b.d[1]), "r"(b.d[2]), "r"(b.d[3]),
          "r"(b.d[4]), "r"(b.d[5]), "r"(b.d[6]), "r"(b.d[7]),
          "r"(c.d[0]), "r"(c.d[1]), "r"(c.d[2]), "r"(c.d[3]),
          "r"(c.d[4]), "r"(c.d[5]), "r"(c.d[6]), "r"(c.d[7])
    );
    if (__builtin_expect(b2 != 0u, 0)) {
        uint32_t br_top;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 800 || __CUDA_ARCH__ == 900)
        asm volatile(
#else
        asm(
#endif
            "sub.cc.u32  %0, %0, 1;\n\t"
            "subc.cc.u32 %1, %1, 0;\n\t"
            "subc.cc.u32 %2, %2, 0;\n\t"
            "subc.cc.u32 %3, %3, 0;\n\t"
            "subc.cc.u32 %4, %4, 0;\n\t"
            "subc.cc.u32 %5, %5, 0;\n\t"
            "subc.u32    %6, 0,  0;\n\t"
            : "+r"(t2), "+r"(t3), "+r"(t4), "+r"(t5), "+r"(t6), "+r"(t7), "=r"(br_top)
        );
        if (__builtin_expect(br_top != 0u, 0)) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 800 || __CUDA_ARCH__ == 900)
            asm volatile(
#else
            asm(
#endif
                "sub.cc.u32 %0, %0, 977;\n\t"
                "subc.u32   %1, %1, 1;\n\t"
                : "+r"(t0), "+r"(t1)
            );
        }
    }
    Fe256 r = {{ t0, t1, t2, t3, t4, t5, t6, t7 }};
    fe_norm_inplace(r);
    return r;
#else
    uint32_t t0, t1, t2, t3, t4, t5, t6, t7;
    asm(
        "{\n\t"
        ".reg .u32 _s0,_s1,_s2,_s3,_s4,_s5,_s6,_s7,_cs,_br,_q,_k0;\n\t"
        "add.cc.u32  _s0, %16, %24;\n\t"
        "addc.cc.u32 _s1, %17, %25;\n\t"
        "addc.cc.u32 _s2, %18, %26;\n\t"
        "addc.cc.u32 _s3, %19, %27;\n\t"
        "addc.cc.u32 _s4, %20, %28;\n\t"
        "addc.cc.u32 _s5, %21, %29;\n\t"
        "addc.cc.u32 _s6, %22, %30;\n\t"
        "addc.cc.u32 _s7, %23, %31;\n\t"
        "addc.u32    _cs, 0,   0;\n\t"
        "sub.cc.u32  %0,  %8,  _s0;\n\t"
        "subc.cc.u32 %1,  %9,  _s1;\n\t"
        "subc.cc.u32 %2,  %10, _s2;\n\t"
        "subc.cc.u32 %3,  %11, _s3;\n\t"
        "subc.cc.u32 %4,  %12, _s4;\n\t"
        "subc.cc.u32 %5,  %13, _s5;\n\t"
        "subc.cc.u32 %6,  %14, _s6;\n\t"
        "subc.cc.u32 %7,  %15, _s7;\n\t"
        "subc.u32    _br, 0,   _cs;\n\t"
        "neg.s32     _q,  _br;\n\t"
        "mul.lo.u32  _k0, _q,  977;\n\t"
        "sub.cc.u32  %0,  %0,  _k0;\n\t"
        "subc.cc.u32 %1,  %1,  _q;\n\t"
        "subc.cc.u32 %2,  %2,  0;\n\t"
        "subc.cc.u32 %3,  %3,  0;\n\t"
        "subc.cc.u32 %4,  %4,  0;\n\t"
        "subc.cc.u32 %5,  %5,  0;\n\t"
        "subc.cc.u32 %6,  %6,  0;\n\t"
        "subc.cc.u32 %7,  %7,  0;\n\t"
        "subc.u32    _br, 0,   0;\n\t"
        /* Exact over Z: borrow _br!=0 iff q==1 & T<K => wrapped U >= 2^256-K => low64 >= 2^64-K >> K (0 borrow into %2!) */
        "and.b32     _k0, _br, 977;\n\t"
        "and.b32     _q,  _br, 1;\n\t"
        "sub.cc.u32  %0,  %0,  _k0;\n\t"
        "subc.u32    %1,  %1,  _q;\n\t"
        "}\n\t"
        : "=r"(t0), "=r"(t1), "=r"(t2), "=r"(t3),
          "=r"(t4), "=r"(t5), "=r"(t6), "=r"(t7)
        : "r"(a.d[0]), "r"(a.d[1]), "r"(a.d[2]), "r"(a.d[3]),
          "r"(a.d[4]), "r"(a.d[5]), "r"(a.d[6]), "r"(a.d[7]),
          "r"(b.d[0]), "r"(b.d[1]), "r"(b.d[2]), "r"(b.d[3]),
          "r"(b.d[4]), "r"(b.d[5]), "r"(b.d[6]), "r"(b.d[7]),
          "r"(c.d[0]), "r"(c.d[1]), "r"(c.d[2]), "r"(c.d[3]),
          "r"(c.d[4]), "r"(c.d[5]), "r"(c.d[6]), "r"(c.d[7])
    );
    Fe256 r = {{ t0, t1, t2, t3, t4, t5, t6, t7 }};
    fe_norm_inplace(r);
    return r;
#endif
}

/* Fast negation for already-normalized nonzero field element (e.g., odd ry) */
__device__ __forceinline__ void fe_neg_norm_nz(Fe256 &a) {
    uint32_t p0 = 0xfffffc2fu, p1 = 0xfffffffeu, p2 = 0xffffffffu;
    asm volatile(
        "sub.cc.u32  %0, %8,  %0;\n\t"
        "subc.cc.u32 %1, %9,  %1;\n\t"
        "subc.cc.u32 %2, %10, %2;\n\t"
        "subc.cc.u32 %3, %10, %3;\n\t"
        "subc.cc.u32 %4, %10, %4;\n\t"
        "subc.cc.u32 %5, %10, %5;\n\t"
        "subc.cc.u32 %6, %10, %6;\n\t"
        "subc.u32    %7, %10, %7;\n\t"
        : "+r"(a.d[0]), "+r"(a.d[1]), "+r"(a.d[2]), "+r"(a.d[3]),
          "+r"(a.d[4]), "+r"(a.d[5]), "+r"(a.d[6]), "+r"(a.d[7])
        : "r"(p0), "r"(p1), "r"(p2)
    );
}

/* Branchless conditional negation for already-normalized nonzero Fe256 (ZERO 50/50 warp divergence!) */
__device__ __forceinline__ void fe_neg_cond_norm_nz(Fe256 &a, uint32_t do_neg) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    uint32_t b2;
    asm(
        "{\n\t"
        ".reg .u32 _m, _k0, _x0, _x1;\n\t"
        "neg.s32     _m,  %9;\n\t"
        "and.b32     _k0, _m, 976;\n\t"
        "xor.b32     _x0, %0, _m;\n\txor.b32 _x1, %1, _m;\n\t"
        "xor.b32     %2,  %2, _m;\n\txor.b32 %3,  %3, _m;\n\t"
        "xor.b32     %4,  %4, _m;\n\txor.b32 %5,  %5, _m;\n\t"
        "xor.b32     %6,  %6, _m;\n\txor.b32 %7,  %7, _m;\n\t"
        "sub.cc.u32  %0, _x0, _k0;\n\t"
        "subc.cc.u32 %1, _x1, %9;\n\t"
        "subc.u32    %8, 0,   0;\n\t"
        "}\n\t"
        : "+r"(a.d[0]), "+r"(a.d[1]), "+r"(a.d[2]), "+r"(a.d[3]),
          "+r"(a.d[4]), "+r"(a.d[5]), "+r"(a.d[6]), "+r"(a.d[7]), "=r"(b2)
        : "r"(do_neg)
    );
    if (__builtin_expect(b2 != 0u, 0)) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)
        asm volatile(
#else
        asm(
#endif
            "sub.cc.u32  %0, %0, 1;\n\t"
            "subc.cc.u32 %1, %1, 0;\n\t"
            "subc.cc.u32 %2, %2, 0;\n\t"
            "subc.cc.u32 %3, %3, 0;\n\t"
            "subc.cc.u32 %4, %4, 0;\n\t"
            "subc.u32    %5, %5, 0;\n\t"
            : "+r"(a.d[2]), "+r"(a.d[3]), "+r"(a.d[4]), "+r"(a.d[5]), "+r"(a.d[6]), "+r"(a.d[7])
        );
    }
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    asm(
        "{\n\t"
        ".reg .u32 _m, _k0, _x0,_x1,_x2,_x3,_x4,_x5,_x6,_x7;\n\t"
        "neg.s32     _m,  %8;\n\t"
        "and.b32     _k0, _m, 976;\n\t"
        "xor.b32     _x0, %0, _m;\n\txor.b32 _x1, %1, _m;\n\t"
        "xor.b32     _x2, %2, _m;\n\txor.b32 _x3, %3, _m;\n\t"
        "xor.b32     _x4, %4, _m;\n\txor.b32 _x5, %5, _m;\n\t"
        "xor.b32     _x6, %6, _m;\n\txor.b32 _x7, %7, _m;\n\t"
        "sub.cc.u32  %0, _x0, _k0;\n\t"
        "subc.cc.u32 %1, _x1, %8;\n\t"
        "subc.cc.u32 %2, _x2, 0;\n\t"
        "subc.cc.u32 %3, _x3, 0;\n\t"
        "subc.cc.u32 %4, _x4, 0;\n\t"
        "subc.cc.u32 %5, _x5, 0;\n\t"
        "subc.cc.u32 %6, _x6, 0;\n\t"
        "subc.u32    %7, _x7, 0;\n\t"
        "}\n\t"
        : "+r"(a.d[0]), "+r"(a.d[1]), "+r"(a.d[2]), "+r"(a.d[3]),
          "+r"(a.d[4]), "+r"(a.d[5]), "+r"(a.d[6]), "+r"(a.d[7])
        : "r"(do_neg)
    );
#else
    uint32_t p0 = 0xfffffc2fu, p1 = 0xfffffffeu, p2 = 0xffffffffu;
    asm volatile(
        "{\n\t"
        ".reg .u32 _t0, _t1, _t2, _t3, _t4, _t5, _t6, _t7;\n\t"
        ".reg .pred _p;\n\t"
        "setp.ne.u32 _p, %11, 0;\n\t"
        "sub.cc.u32  _t0, %8,  %0;\n\t"
        "subc.cc.u32 _t1, %9,  %1;\n\t"
        "subc.cc.u32 _t2, %10, %2;\n\t"
        "subc.cc.u32 _t3, %10, %3;\n\t"
        "subc.cc.u32 _t4, %10, %4;\n\t"
        "subc.cc.u32 _t5, %10, %5;\n\t"
        "subc.cc.u32 _t6, %10, %6;\n\t"
        "subc.u32    _t7, %10, %7;\n\t"
        "selp.u32 %0, _t0, %0, _p;\n\t"
        "selp.u32 %1, _t1, %1, _p;\n\t"
        "selp.u32 %2, _t2, %2, _p;\n\t"
        "selp.u32 %3, _t3, %3, _p;\n\t"
        "selp.u32 %4, _t4, %4, _p;\n\t"
        "selp.u32 %5, _t5, %5, _p;\n\t"
        "selp.u32 %6, _t6, %6, _p;\n\t"
        "selp.u32 %7, _t7, %7, _p;\n\t"
        "}\n\t"
        : "+r"(a.d[0]), "+r"(a.d[1]), "+r"(a.d[2]), "+r"(a.d[3]),
          "+r"(a.d[4]), "+r"(a.d[5]), "+r"(a.d[6]), "+r"(a.d[7])
        : "r"(p0), "r"(p1), "r"(p2), "r"(do_neg)
    );
#endif
}

__device__ __forceinline__ Fe256 fe_neg_dev(Fe256 a) {
    fe_norm_inplace(a);
    if (fe_is_zero_dev(a)) return fe_zero_dev();
    fe_neg_norm_nz(a);
    return a;
}

/* Parallel 8-way IMAD.WIDE Solinas 512 -> 256 reduction: t[0..7] + t[8..15]*(2^32 + 977) mod p.
 * All 8 wide products t[8+i]*977 + t[i] + t[7+i] are 100% independent (max 979*(2^32-1) < 2^42),
 * collapsing 3 serial carry chains (mad.lo.cc + mad.hi.cc + add.cc) into 1 single 8-limb add.cc! */
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 700)
__device__ __forceinline__ Fe256 fe_reduce_512_sm61(
    uint32_t t0, uint32_t t1, uint32_t t2, uint32_t t3,
    uint32_t t4, uint32_t t5, uint32_t t6, uint32_t t7,
    uint32_t t8, uint32_t t9, uint32_t t10, uint32_t t11,
    uint32_t t12, uint32_t t13, uint32_t t14, uint32_t t15
);
#endif

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
/* Branched IMAD.WIDE Solinas 512->256 core: saves 7 regs vs branchless Turing fold (used >=800 and DO_NORM>=750). */
__device__ __forceinline__ Fe256 fe_reduce_512_branched(
    uint32_t t0, uint32_t t1, uint32_t t2, uint32_t t3,
    uint32_t t4, uint32_t t5, uint32_t t6, uint32_t t7,
    uint32_t t8, uint32_t t9, uint32_t t10, uint32_t t11,
    uint32_t t12, uint32_t t13, uint32_t t14, uint32_t t15
) {
    uint32_t r0, r1, r2, r3, r4, r5, r6, r7;
    uint32_t c3;
    asm(
        "{\n\t"
        ".reg .u64 _e0,_e1,_e2,_e3, _o0,_o1,_o2,_o3, _p, _f;\n\t"
        ".reg .u32 _ce,_co,_c1,_c2,_w0,_w1,_w2;\n\t"
        ".reg .u32 _eh0,_el1,_eh1,_el2,_eh2,_el3,_eh3;\n\t"
        ".reg .u32 _ol0,_oh0,_ol1,_oh1,_ol2,_oh2,_ol3,_oh3;\n\t"
        "mov.b64 _e0, {%9, %10};  mov.b64 _e1, {%11,%12}; mov.b64 _e2, {%13,%14}; mov.b64 _e3, {%15,%16};\n\t"
        "mov.b64 _o0, {%17,%18};  mov.b64 _o1, {%19,%20}; mov.b64 _o2, {%21,%22}; mov.b64 _o3, {%23,%24};\n\t"
        "mul.wide.u32 _p, %17, 977;\n\tadd.cc.u64  _e0, _e0, _p;\n\t"
        "mul.wide.u32 _p, %19, 977;\n\taddc.cc.u64 _e1, _e1, _p;\n\t"
        "mul.wide.u32 _p, %21, 977;\n\taddc.cc.u64 _e2, _e2, _p;\n\t"
        "mul.wide.u32 _p, %23, 977;\n\taddc.cc.u64 _e3, _e3, _p;\n\t"
        "addc.u32 _ce, 0, 0;\n\t"
        "mul.wide.u32 _p, %18, 977;\n\tadd.cc.u64  _o0, _o0, _p;\n\t"
        "mul.wide.u32 _p, %20, 977;\n\taddc.cc.u64 _o1, _o1, _p;\n\t"
        "mul.wide.u32 _p, %22, 977;\n\taddc.cc.u64 _o2, _o2, _p;\n\t"
        "mul.wide.u32 _p, %24, 977;\n\taddc.cc.u64 _o3, _o3, _p;\n\t"
        "addc.u32 _co, 0, 0;\n\t"
        "mov.b64 {%0,_eh0},_e0;   mov.b64 {_el1,_eh1},_e1; mov.b64 {_el2,_eh2},_e2; mov.b64 {_el3,_eh3},_e3;\n\t"
        "mov.b64 {_ol0,_oh0},_o0; mov.b64 {_ol1,_oh1},_o1; mov.b64 {_ol2,_oh2},_o2; mov.b64 {_ol3,_oh3},_o3;\n\t"
        "add.cc.u32  %1,  _eh0, _ol0;\n\taddc.cc.u32 %2, _el1, _oh0;\n\t"
        "addc.cc.u32 %3,  _eh1, _ol1;\n\taddc.cc.u32 %4, _el2, _oh1;\n\t"
        "addc.cc.u32 %5,  _eh2, _ol2;\n\taddc.cc.u32 %6, _el3, _oh2;\n\t"
        "addc.cc.u32 %7,  _eh3, _ol3;\n\taddc.cc.u32 _c1, _ce, _oh3;\n\t"
        "addc.u32    _c2, _co,  0;\n\t"
        /* 5-inst IMAD.WIDE fold of (2^32+977)*_c1 directly onto {r0,r1,r2}, packing c_cold=(_c2<<1)|c3:
         * Cuts 3 insts (incl. 1 IMAD) from every fe_mul/fe_sqr (~183 insts/step); cold gate fires <2.3e-7! */
        "mov.b64     _f,  {%0,  %1};\n\t"
        "mul.wide.u32 _p, _c1,  977;\n\tadd.cc.u64  _f,  _f,  _p;\n\t"
        "addc.u32    _w2, 0,    0;\n\t"
        "mov.b64     {%0, _w1}, _f;\n\t"
        "add.cc.u32  %1,  _w1,  _c1;\n\t"
        "addc.cc.u32 %2,  %2,   _w2;\n\t"
        "addc.u32    %8,  _c2,  _c2;\n\t"
        "}\n\t"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3), "=r"(r4), "=r"(r5), "=r"(r6), "=r"(r7),
          "=r"(c3)
        : "r"(t0), "r"(t1), "r"(t2), "r"(t3), "r"(t4), "r"(t5), "r"(t6), "r"(t7),
          "r"(t8), "r"(t9), "r"(t10), "r"(t11), "r"(t12), "r"(t13), "r"(t14), "r"(t15)
    );
    if (__builtin_expect(c3 != 0u, 0)) {
        uint32_t c2_val = c3 >> 1u;
        uint32_t c3_val = c3 & 1u;
        uint32_t c2_977 = c2_val * 977u;
        uint32_t cf;
        asm("add.cc.u32  %0, %0, %8;\n\t"
            "addc.cc.u32 %1, %1, %9;\n\t"
            "addc.cc.u32 %2, %2, %10;\n\t"
            "addc.cc.u32 %3, %3, 0;\n\t"
            "addc.cc.u32 %4, %4, 0;\n\t"
            "addc.cc.u32 %5, %5, 0;\n\t"
            "addc.cc.u32 %6, %6, 0;\n\t"
            "addc.u32    %7, 0,  0;\n\t"
            : "+r"(r1), "+r"(r2), "+r"(r3), "+r"(r4), "+r"(r5), "+r"(r6), "+r"(r7), "=r"(cf)
            : "r"(c2_977), "r"(c2_val), "r"(c3_val));
        if (__builtin_expect(cf != 0u, 0)) {
            /* Exact over all 2^512 inputs: cf==1 => R' < K^2 < 2^65 => r3..r7==0 & R'+K < 2^66 < 2^96 (0 carry out of r2!) */
            asm("add.cc.u32  %0, %0, 977;\n\t"
                "addc.cc.u32 %1, %1, 1;\n\t"
                "addc.u32    %2, %2, 0;\n\t"
                : "+r"(r0), "+r"(r1), "+r"(r2));
        }
    }
    Fe256 r = {{ r0, r1, r2, r3, r4, r5, r6, r7 }};
    return r;
}
#endif

template <int DO_NORM>
__device__ __forceinline__ Fe256 fe_reduce_512_tpl(
    uint32_t t0, uint32_t t1, uint32_t t2, uint32_t t3,
    uint32_t t4, uint32_t t5, uint32_t t6, uint32_t t7,
    uint32_t t8, uint32_t t9, uint32_t t10, uint32_t t11,
    uint32_t t12, uint32_t t13, uint32_t t14, uint32_t t15
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 600) && (__CUDA_ARCH__ < 700)
    Fe256 r = fe_reduce_512_sm61(t0, t1, t2, t3, t4, t5, t6, t7,
                                 t8, t9, t10, t11, t12, t13, t14, t15);
    if (DO_NORM) fe_norm_inplace(r);
    return r;
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    Fe256 r = fe_reduce_512_branched(t0, t1, t2, t3, t4, t5, t6, t7,
                                     t8, t9, t10, t11, t12, t13, t14, t15);
    if (DO_NORM) fe_norm_inplace(r);
    return r;
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    if (DO_NORM) {
        Fe256 r = fe_reduce_512_branched(t0, t1, t2, t3, t4, t5, t6, t7,
                                         t8, t9, t10, t11, t12, t13, t14, t15);
        fe_norm_inplace(r);
        return r;
    }
#endif
    uint32_t r0, r1, r2, r3, r4, r5, r6, r7;
    /* Branchless Turing sm_75 IMAD.WIDE fold (< 27 KiB L1I!): since 2^32*_c2 + _c1 <= 2^32 + 977,
     * _c2 == 1 => _c1 <= 977 => _c1 + 977*_c2 <= 1954 < 2^32 (0 overflow!), cutting 2 insts vs old fold! */
    asm(
        "{\n\t"
        ".reg .u64 _e0,_e1,_e2,_e3, _o0,_o1,_o2,_o3, _p, _f;\n\t"
        ".reg .u32 _ce,_co,_c1,_c2,_w0,_w2;\n\t"
        ".reg .u32 _eh0,_el1,_eh1,_el2,_eh2,_el3,_eh3;\n\t"
        ".reg .u32 _ol0,_oh0,_ol1,_oh1,_ol2,_oh2,_ol3,_oh3;\n\t"
        "mov.b64 _e0, {%8, %9};   mov.b64 _e1, {%10,%11}; mov.b64 _e2, {%12,%13}; mov.b64 _e3, {%14,%15};\n\t"
        "mov.b64 _o0, {%16,%17};  mov.b64 _o1, {%18,%19}; mov.b64 _o2, {%20,%21}; mov.b64 _o3, {%22,%23};\n\t"
        "mul.wide.u32 _p, %16, 977;\n\tadd.cc.u64  _e0, _e0, _p;\n\t"
        "mul.wide.u32 _p, %18, 977;\n\taddc.cc.u64 _e1, _e1, _p;\n\t"
        "mul.wide.u32 _p, %20, 977;\n\taddc.cc.u64 _e2, _e2, _p;\n\t"
        "mul.wide.u32 _p, %22, 977;\n\taddc.cc.u64 _e3, _e3, _p;\n\t"
        "addc.u32 _ce, 0, 0;\n\t"
        "mul.wide.u32 _p, %17, 977;\n\tadd.cc.u64  _o0, _o0, _p;\n\t"
        "mul.wide.u32 _p, %19, 977;\n\taddc.cc.u64 _o1, _o1, _p;\n\t"
        "mul.wide.u32 _p, %21, 977;\n\taddc.cc.u64 _o2, _o2, _p;\n\t"
        "mul.wide.u32 _p, %23, 977;\n\taddc.cc.u64 _o3, _o3, _p;\n\t"
        "addc.u32 _co, 0, 0;\n\t"
        "mov.b64 {%0,_eh0},_e0;   mov.b64 {_el1,_eh1},_e1; mov.b64 {_el2,_eh2},_e2; mov.b64 {_el3,_eh3},_e3;\n\t"
        "mov.b64 {_ol0,_oh0},_o0; mov.b64 {_ol1,_oh1},_o1; mov.b64 {_ol2,_oh2},_o2; mov.b64 {_ol3,_oh3},_o3;\n\t"
        "add.cc.u32  %1,  _eh0, _ol0;\n\taddc.cc.u32 %2, _el1, _oh0;\n\t"
        "addc.cc.u32 %3,  _eh1, _ol1;\n\taddc.cc.u32 %4, _el2, _oh1;\n\t"
        "addc.cc.u32 %5,  _eh2, _ol2;\n\taddc.cc.u32 %6, _el3, _oh2;\n\t"
        "addc.cc.u32 %7,  _eh3, _ol3;\n\taddc.cc.u32 _c1, _ce, _oh3;\n\t"
        "addc.u32    _c2, _co,  0;\n\t"
        "mov.b64     _f,  {%0,  %1};\n\t"
        "mul.wide.u32 _p, _c1,  977;\n\tadd.cc.u64  _f,  _f,  _p;\n\t"
        "addc.u32    _w2, _c2,  0;\n\t"
        "mov.b64     {%0, %1},  _f;\n\t"
        "mad.lo.u32  _w0, _c2,  977, _c1;\n\t"
        "add.cc.u32  %1,  %1,   _w0;\n\taddc.cc.u32 %2, %2, _w2;\n\t"
        "addc.cc.u32 %3,  %3,   0;\n\taddc.cc.u32 %4, %4, 0;\n\taddc.cc.u32 %5, %5, 0;\n\t"
        "addc.cc.u32 %6,  %6,   0;\n\taddc.cc.u32 %7, %7, 0;\n\taddc.u32    _c2, 0, 0;\n\t"
        "mad.lo.cc.u32 %0, _c2, 977, %0;\n\t"
        "addc.cc.u32   %1, %1,  _c2;\n\t"
        "addc.u32      %2, %2,  0;\n\t"
        "}\n\t"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3), "=r"(r4), "=r"(r5), "=r"(r6), "=r"(r7)
        : "r"(t0), "r"(t1), "r"(t2), "r"(t3), "r"(t4), "r"(t5), "r"(t6), "r"(t7),
          "r"(t8), "r"(t9), "r"(t10), "r"(t11), "r"(t12), "r"(t13), "r"(t14), "r"(t15)
    );
    Fe256 r = {{ r0, r1, r2, r3, r4, r5, r6, r7 }};
    if (DO_NORM) fe_norm_inplace(r);
    return r;
#else
    uint64_t p0 = (uint64_t)t8  * 977ULL + (uint64_t)t0;
    uint64_t p1 = (uint64_t)t9  * 977ULL + ((uint64_t)t1 + (uint64_t)t8);
    uint64_t p2 = (uint64_t)t10 * 977ULL + ((uint64_t)t2 + (uint64_t)t9);
    uint64_t p3 = (uint64_t)t11 * 977ULL + ((uint64_t)t3 + (uint64_t)t10);
    uint64_t p4 = (uint64_t)t12 * 977ULL + ((uint64_t)t4 + (uint64_t)t11);
    uint64_t p5 = (uint64_t)t13 * 977ULL + ((uint64_t)t5 + (uint64_t)t12);
    uint64_t p6 = (uint64_t)t14 * 977ULL + ((uint64_t)t6 + (uint64_t)t13);
    uint64_t p7 = (uint64_t)t15 * 977ULL + ((uint64_t)t7 + (uint64_t)t14);

    uint32_t r0 = (uint32_t)p0;
    uint32_t r1 = (uint32_t)p1, r2 = (uint32_t)p2, r3 = (uint32_t)p3;
    uint32_t r4 = (uint32_t)p4, r5 = (uint32_t)p5, r6 = (uint32_t)p6, r7 = (uint32_t)p7;
    uint32_t h0 = (uint32_t)(p0 >> 32), h1 = (uint32_t)(p1 >> 32), h2 = (uint32_t)(p2 >> 32), h3 = (uint32_t)(p3 >> 32);
    uint32_t h4 = (uint32_t)(p4 >> 32), h5 = (uint32_t)(p5 >> 32), h6 = (uint32_t)(p6 >> 32), h7 = (uint32_t)(p7 >> 32);

    uint32_t c1, c2;
    asm volatile(
        "{\n\t"
        ".reg .u32 _c1, _c2;\n\t"
        "add.cc.u32  %0,  %0,  %9;\n\t"
        "addc.cc.u32 %1,  %1,  %10;\n\t"
        "addc.cc.u32 %2,  %2,  %11;\n\t"
        "addc.cc.u32 %3,  %3,  %12;\n\t"
        "addc.cc.u32 %4,  %4,  %13;\n\t"
        "addc.cc.u32 %5,  %5,  %14;\n\t"
        "addc.cc.u32 %6,  %6,  %15;\n\t"
        "addc.cc.u32 _c1, %17, %16;\n\t"
        "addc.u32    _c2, 0,   0;\n\t"
        "mov.u32 %7, _c1; mov.u32 %8, _c2;\n\t"
        "}\n\t"
        : "+r"(r1), "+r"(r2), "+r"(r3), "+r"(r4), "+r"(r5), "+r"(r6), "+r"(r7),
          "=r"(c1), "=r"(c2)
        : "r"(h0), "r"(h1), "r"(h2), "r"(h3), "r"(h4), "r"(h5), "r"(h6), "r"(h7), "r"(t15)
    );

    /* Exact 32-bit fold of (c2*2^32 + c1) * (2^32 + 977): c2 <= 1, hi + c2*977 <= 1953 (zero overflow!) */
    uint32_t cf;
    asm volatile(
        "{\n\t"
        ".reg .u32 _w0, _w1, _w2, _cf;\n\t"
        "mul.lo.u32  _w0, %9,  977;\n\t"
        "mul.hi.u32  _w1, %9,  977;\n\t"
        "mad.lo.u32  _w1, %10, 977, _w1;\n\t"
        "add.cc.u32  _w1, _w1, %9;\n\t"
        "addc.u32    _w2, %10, 0;\n\t"
        "add.cc.u32  %0,  %0,  _w0;\n\t"
        "addc.cc.u32 %1,  %1,  _w1;\n\t"
        "addc.cc.u32 %2,  %2,  _w2;\n\t"
        "addc.cc.u32 %3,  %3,  0;\n\t"
        "addc.cc.u32 %4,  %4,  0;\n\t"
        "addc.cc.u32 %5,  %5,  0;\n\t"
        "addc.cc.u32 %6,  %6,  0;\n\t"
        "addc.cc.u32 %7,  %7,  0;\n\t"
        "addc.u32    _cf, 0,   0;\n\t"
        "mov.u32 %8, _cf;\n\t"
        "}\n\t"
        : "+r"(r0), "+r"(r1), "+r"(r2), "+r"(r3),
          "+r"(r4), "+r"(r5), "+r"(r6), "+r"(r7), "=r"(cf)
        : "r"(c1), "r"(c2)
    );
    if (__builtin_expect(cf != 0u, 0)) {
        asm volatile(
            "add.cc.u32  %0, %0, 977;\n\t"
            "addc.cc.u32 %1, %1, 1;\n\t"
            "addc.cc.u32 %2, %2, 0;\n\t"
            "addc.cc.u32 %3, %3, 0;\n\t"
            "addc.cc.u32 %4, %4, 0;\n\t"
            "addc.cc.u32 %5, %5, 0;\n\t"
            "addc.cc.u32 %6, %6, 0;\n\t"
            "addc.u32    %7, %7, 0;\n\t"
            : "+r"(r0), "+r"(r1), "+r"(r2), "+r"(r3),
              "+r"(r4), "+r"(r5), "+r"(r6), "+r"(r7)
        );
    }
    Fe256 r = {{ r0, r1, r2, r3, r4, r5, r6, r7 }};
    if (DO_NORM) fe_norm_inplace(r);
    return r;
#endif
}

/* Wide-Comba 128x128 -> 256-bit product: IMAD.WIDE breaks carry-flag serialization on sm_75! */
#define KNG_WIDESTEP(x, y) do { \
    uint64_t _pr = (uint64_t)(x) * (uint64_t)(y); \
    asm volatile("add.cc.u64 %0, %0, %2;\n\taddc.u32 %1, %1, 0;\n\t" \
                 : "+l"(acc), "+r"(c2) : "l"(_pr)); \
} while (0)

__device__ __forceinline__ void mul128_wide_comba(
    uint32_t &p0, uint32_t &p1, uint32_t &p2, uint32_t &p3,
    uint32_t &p4, uint32_t &p5, uint32_t &p6, uint32_t &p7,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1, uint32_t b2, uint32_t b3
) {
    uint64_t acc = (uint64_t)a0 * (uint64_t)b0; p0 = (uint32_t)acc; acc >>= 32;
    uint32_t c2 = 0u;
    acc += (uint64_t)a0 * (uint64_t)b1; /* provably <= 2^64 - 2^32 - 1 (NO overflow!) */
    KNG_WIDESTEP(a1, b0);
    p1 = (uint32_t)acc; acc = (acc >> 32) | ((uint64_t)c2 << 32); c2 = 0u;
    acc += (uint64_t)a0 * (uint64_t)b2; /* provably <= 2^64 - 3 (NO overflow!) */
    KNG_WIDESTEP(a1, b1); KNG_WIDESTEP(a2, b0);
    p2 = (uint32_t)acc; acc = (acc >> 32) | ((uint64_t)c2 << 32); c2 = 0u;
    KNG_WIDESTEP(a0, b3); KNG_WIDESTEP(a1, b2); KNG_WIDESTEP(a2, b1); KNG_WIDESTEP(a3, b0);
    p3 = (uint32_t)acc; acc = (acc >> 32) | ((uint64_t)c2 << 32); c2 = 0u;
    KNG_WIDESTEP(a1, b3); KNG_WIDESTEP(a2, b2); KNG_WIDESTEP(a3, b1);
    p4 = (uint32_t)acc; acc = (acc >> 32) | ((uint64_t)c2 << 32); c2 = 0u;
    KNG_WIDESTEP(a2, b3); KNG_WIDESTEP(a3, b2);
    p5 = (uint32_t)acc; acc = (acc >> 32) | ((uint64_t)c2 << 32); c2 = 0u;
    acc += (uint64_t)a3 * (uint64_t)b3;
    p6 = (uint32_t)acc; p7 = (uint32_t)(acc >> 32);
}

/* V7 Unsigned Additive 128x128 Karatsuba (48 muls, ILP-friendly Wide-Comba) */
template <int DO_NORM>
__device__ __forceinline__ Fe256 fe_mul_tpl(const Fe256 &a, const Fe256 &b) {
    uint32_t a0 = a.d[0], a1 = a.d[1], a2 = a.d[2], a3 = a.d[3];
    uint32_t a4 = a.d[4], a5 = a.d[5], a6 = a.d[6], a7 = a.d[7];
    uint32_t b0 = b.d[0], b1 = b.d[1], b2 = b.d[2], b3 = b.d[3];
    uint32_t b4 = b.d[4], b5 = b.d[5], b6 = b.d[6], b7 = b.d[7];

    uint32_t t0, t1, t2, t3, t4, t5, t6, t7;
    uint32_t t8, t9, t10, t11, t12, t13, t14, t15;
    mul128_wide_comba(t0, t1, t2, t3, t4, t5, t6, t7, a0, a1, a2, a3, b0, b1, b2, b3);
    mul128_wide_comba(t8, t9, t10, t11, t12, t13, t14, t15, a4, a5, a6, a7, b4, b5, b6, b7);

    uint32_t sa0, sa1, sa2, sa3, ca, sb0, sb1, sb2, sb3, cb;
    asm volatile(
        "add.cc.u32  %0, %5, %9;\n\t"
        "addc.cc.u32 %1, %6, %10;\n\t"
        "addc.cc.u32 %2, %7, %11;\n\t"
        "addc.cc.u32 %3, %8, %12;\n\t"
        "addc.u32    %4, 0,  0;\n\t"
        : "=r"(sa0), "=r"(sa1), "=r"(sa2), "=r"(sa3), "=r"(ca)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(a4), "r"(a5), "r"(a6), "r"(a7)
    );
    asm volatile(
        "add.cc.u32  %0, %5, %9;\n\t"
        "addc.cc.u32 %1, %6, %10;\n\t"
        "addc.cc.u32 %2, %7, %11;\n\t"
        "addc.cc.u32 %3, %8, %12;\n\t"
        "addc.u32    %4, 0,  0;\n\t"
        : "=r"(sb0), "=r"(sb1), "=r"(sb2), "=r"(sb3), "=r"(cb)
        : "r"(b0), "r"(b1), "r"(b2), "r"(b3), "r"(b4), "r"(b5), "r"(b6), "r"(b7)
    );

    uint32_t p0, p1, p2, p3, p4, p5, p6, p7;
    mul128_wide_comba(p0, p1, p2, p3, p4, p5, p6, p7, sa0, sa1, sa2, sa3, sb0, sb1, sb2, sb3);

    uint32_t ma = 0u - ca, mb = 0u - cb, p8 = ca & cb;
    uint32_t u0 = sb0 & ma, u1 = sb1 & ma, u2 = sb2 & ma, u3 = sb3 & ma;
    uint32_t v0 = sa0 & mb, v1 = sa1 & mb, v2 = sa2 & mb, v3 = sa3 & mb;
    asm volatile(
        "add.cc.u32  %0, %0, %5;\n\taddc.cc.u32 %1, %1, %6;\n\taddc.cc.u32 %2, %2, %7;\n\taddc.cc.u32 %3, %3, %8;\n\taddc.u32 %4, %4, 0;\n\t"
        "add.cc.u32  %0, %0, %9;\n\taddc.cc.u32 %1, %1, %10;\n\taddc.cc.u32 %2, %2, %11;\n\taddc.cc.u32 %3, %3, %12;\n\taddc.u32 %4, %4, 0;\n\t"
        : "+r"(p4), "+r"(p5), "+r"(p6), "+r"(p7), "+r"(p8)
        : "r"(u0), "r"(u1), "r"(u2), "r"(u3), "r"(v0), "r"(v1), "r"(v2), "r"(v3)
    );
    asm volatile(
        "sub.cc.u32  %0, %0, %9;\n\tsubc.cc.u32 %1, %1, %10;\n\tsubc.cc.u32 %2, %2, %11;\n\tsubc.cc.u32 %3, %3, %12;\n\t"
        "subc.cc.u32 %4, %4, %13;\n\tsubc.cc.u32 %5, %5, %14;\n\tsubc.cc.u32 %6, %6, %15;\n\tsubc.cc.u32 %7, %7, %16;\n\tsubc.u32 %8, %8, 0;\n\t"
        "sub.cc.u32  %0, %0, %17;\n\tsubc.cc.u32 %1, %1, %18;\n\tsubc.cc.u32 %2, %2, %19;\n\tsubc.cc.u32 %3, %3, %20;\n\t"
        "subc.cc.u32 %4, %4, %21;\n\tsubc.cc.u32 %5, %5, %22;\n\tsubc.cc.u32 %6, %6, %23;\n\tsubc.cc.u32 %7, %7, %24;\n\tsubc.u32 %8, %8, 0;\n\t"
        : "+r"(p0), "+r"(p1), "+r"(p2), "+r"(p3), "+r"(p4), "+r"(p5), "+r"(p6), "+r"(p7), "+r"(p8)
        : "r"(t0), "r"(t1), "r"(t2), "r"(t3), "r"(t4), "r"(t5), "r"(t6), "r"(t7),
          "r"(t8), "r"(t9), "r"(t10), "r"(t11), "r"(t12), "r"(t13), "r"(t14), "r"(t15)
    );
    asm volatile(
        "add.cc.u32  %0,  %0,  %12;\n\taddc.cc.u32 %1,  %1,  %13;\n\taddc.cc.u32 %2,  %2,  %14;\n\taddc.cc.u32 %3,  %3,  %15;\n\t"
        "addc.cc.u32 %4,  %4,  %16;\n\taddc.cc.u32 %5,  %5,  %17;\n\taddc.cc.u32 %6,  %6,  %18;\n\taddc.cc.u32 %7,  %7,  %19;\n\t"
        "addc.cc.u32 %8,  %8,  %20;\n\taddc.cc.u32 %9,  %9,  0;\n\taddc.cc.u32 %10, %10, 0;\n\taddc.u32 %11, %11, 0;\n\t"
        : "+r"(t4), "+r"(t5), "+r"(t6), "+r"(t7), "+r"(t8), "+r"(t9),
          "+r"(t10), "+r"(t11), "+r"(t12), "+r"(t13), "+r"(t14), "+r"(t15)
        : "r"(p0), "r"(p1), "r"(p2), "r"(p3), "r"(p4), "r"(p5), "r"(p6), "r"(p7), "r"(p8)
    );

    return fe_reduce_512_tpl<DO_NORM>(t0, t1, t2, t3, t4, t5, t6, t7,
                                      t8, t9, t10, t11, t12, t13, t14, t15);
}

__device__ __forceinline__ Fe256 fe_mul_dev(const Fe256 &a, const Fe256 &b) {
    return fe_mul_tpl<1>(a, b);
}

/* Pascal sm_61 19-inst modular subtraction a - b using pre-negated B = 2^256 - b (ZERO LOP.PASS_B!):
 * For any a in [0, 2^256-1] and b in [1, p-1] (so B = 2^256 - b in [K+1, 2^256-1]):
 *   a + B = t + c*2^256; m = c - 1 (0 if a >= b, 0xFFFFFFFF if a < b); t += m & p.
 * Output is canonical in [0, p-1] (with exact 0 iff a == b) whenever a in [0, p-1]! */
__device__ __forceinline__ Fe256 fe_add_neg256_sm61(const Fe256 &a, const Fe256 &neg256_b) {
    uint32_t t0, t1, t2, t3, t4, t5, t6, t7;
    asm(
        "{\n\t"
        ".reg .u32 _t0,_t1,_t2,_t3,_t4,_t5,_t6,_t7,_m,_k0,_k1;\n\t"
        "add.cc.u32  _t0, %8,  %16;\n\t"
        "addc.cc.u32 _t1, %9,  %17;\n\t"
        "addc.cc.u32 _t2, %10, %18;\n\t"
        "addc.cc.u32 _t3, %11, %19;\n\t"
        "addc.cc.u32 _t4, %12, %20;\n\t"
        "addc.cc.u32 _t5, %13, %21;\n\t"
        "addc.cc.u32 _t6, %14, %22;\n\t"
        "addc.cc.u32 _t7, %15, %23;\n\t"
        "addc.u32    _m,  0xffffffff, 0;\n\t"
        "and.b32     _k0, _m,  0xfffffc2f;\n\t"
        "and.b32     _k1, _m,  0xfffffffe;\n\t"
        "add.cc.u32  %0,  _t0, _k0;\n\t"
        "addc.cc.u32 %1,  _t1, _k1;\n\t"
        "addc.cc.u32 %2,  _t2, _m;\n\t"
        "addc.cc.u32 %3,  _t3, _m;\n\t"
        "addc.cc.u32 %4,  _t4, _m;\n\t"
        "addc.cc.u32 %5,  _t5, _m;\n\t"
        "addc.cc.u32 %6,  _t6, _m;\n\t"
        "addc.u32    %7,  _t7, _m;\n\t"
        "}\n\t"
        : "=r"(t0), "=r"(t1), "=r"(t2), "=r"(t3),
          "=r"(t4), "=r"(t5), "=r"(t6), "=r"(t7)
        : "r"(a.d[0]), "r"(a.d[1]), "r"(a.d[2]), "r"(a.d[3]),
          "r"(a.d[4]), "r"(a.d[5]), "r"(a.d[6]), "r"(a.d[7]),
          "r"(neg256_b.d[0]), "r"(neg256_b.d[1]), "r"(neg256_b.d[2]), "r"(neg256_b.d[3]),
          "r"(neg256_b.d[4]), "r"(neg256_b.d[5]), "r"(neg256_b.d[6]), "r"(neg256_b.d[7])
    );
    Fe256 r = {{ t0, t1, t2, t3, t4, t5, t6, t7 }};
    return r;
}

/* Pascal sm_61 fe_sub_opt using + (br & p) in Pass 2 (eliminates LOP.PASS_B ~k1 + 6 IADD32I.X -1) */
__device__ __forceinline__ Fe256 fe_sub_opt_sm61(const Fe256 &a, const Fe256 &b) {
    uint32_t t0, t1, t2, t3, t4, t5, t6, t7;
    asm(
        "{\n\t"
        ".reg .u32 _t0,_t1,_t2,_t3,_t4,_t5,_t6,_t7,_br,_k0,_k1;\n\t"
        "sub.cc.u32  _t0, %8,  %16;\n\t"
        "subc.cc.u32 _t1, %9,  %17;\n\t"
        "subc.cc.u32 _t2, %10, %18;\n\t"
        "subc.cc.u32 _t3, %11, %19;\n\t"
        "subc.cc.u32 _t4, %12, %20;\n\t"
        "subc.cc.u32 _t5, %13, %21;\n\t"
        "subc.cc.u32 _t6, %14, %22;\n\t"
        "subc.cc.u32 _t7, %15, %23;\n\t"
        "subc.u32    _br, 0,   0;\n\t"
        "and.b32     _k0, _br, 0xfffffc2f;\n\t"
        "and.b32     _k1, _br, 0xfffffffe;\n\t"
        "add.cc.u32  %0,  _t0, _k0;\n\t"
        "addc.cc.u32 %1,  _t1, _k1;\n\t"
        "addc.cc.u32 %2,  _t2, _br;\n\t"
        "addc.cc.u32 %3,  _t3, _br;\n\t"
        "addc.cc.u32 %4,  _t4, _br;\n\t"
        "addc.cc.u32 %5,  _t5, _br;\n\t"
        "addc.cc.u32 %6,  _t6, _br;\n\t"
        "addc.u32    %7,  _t7, _br;\n\t"
        "}\n\t"
        : "=r"(t0), "=r"(t1), "=r"(t2), "=r"(t3),
          "=r"(t4), "=r"(t5), "=r"(t6), "=r"(t7)
        : "r"(a.d[0]), "r"(a.d[1]), "r"(a.d[2]), "r"(a.d[3]),
          "r"(a.d[4]), "r"(a.d[5]), "r"(a.d[6]), "r"(a.d[7]),
          "r"(b.d[0]), "r"(b.d[1]), "r"(b.d[2]), "r"(b.d[3]),
          "r"(b.d[4]), "r"(b.d[5]), "r"(b.d[6]), "r"(b.d[7])
    );
    Fe256 r = {{ t0, t1, t2, t3, t4, t5, t6, t7 }};
    return r;
}

/* Pascal sm_61 19-inst branchless conditional negation for normalized nonzero a in [1, p-1]:
 * m = -do_neg; (a ^ m) + (m & (p + 1)) mod 2^256 == a (if do_neg==0) or p - a (if do_neg==1)!
 * Saves 6 insts + 8 temp regs vs sub+8xSEL! */
__device__ __forceinline__ void fe_neg_cond_sm61(Fe256 &a, uint32_t do_neg) {
    asm(
        "{\n\t"
        ".reg .u32 _m,_k0,_k1,_x0,_x1,_x2,_x3,_x4,_x5,_x6,_x7;\n\t"
        "neg.s32     _m,  %8;\n\t"
        "xor.b32     _x0, %0, _m;\n\t"
        "xor.b32     _x1, %1, _m;\n\t"
        "xor.b32     _x2, %2, _m;\n\t"
        "xor.b32     _x3, %3, _m;\n\t"
        "xor.b32     _x4, %4, _m;\n\t"
        "xor.b32     _x5, %5, _m;\n\t"
        "xor.b32     _x6, %6, _m;\n\t"
        "xor.b32     _x7, %7, _m;\n\t"
        "and.b32     _k0, _m, 0xfffffc30;\n\t"
        "and.b32     _k1, _m, 0xfffffffe;\n\t"
        "add.cc.u32  %0,  _x0, _k0;\n\t"
        "addc.cc.u32 %1,  _x1, _k1;\n\t"
        "addc.cc.u32 %2,  _x2, _m;\n\t"
        "addc.cc.u32 %3,  _x3, _m;\n\t"
        "addc.cc.u32 %4,  _x4, _m;\n\t"
        "addc.cc.u32 %5,  _x5, _m;\n\t"
        "addc.cc.u32 %6,  _x6, _m;\n\t"
        "addc.u32    %7,  _x7, _m;\n\t"
        "}\n\t"
        : "+r"(a.d[0]), "+r"(a.d[1]), "+r"(a.d[2]), "+r"(a.d[3]),
          "+r"(a.d[4]), "+r"(a.d[5]), "+r"(a.d[6]), "+r"(a.d[7])
        : "r"(do_neg)
    );
}

/* Compute two's complement 2^256 - a for SMEM LUT pre-negation (1-time preload) */
__device__ __forceinline__ Fe256 fe_neg256_sm61(const Fe256 &a) {
    uint32_t r0, r1, r2, r3, r4, r5, r6, r7;
    asm(
        "sub.cc.u32  %0, 0, %8;\n\t"
        "subc.cc.u32 %1, 0, %9;\n\t"
        "subc.cc.u32 %2, 0, %10;\n\t"
        "subc.cc.u32 %3, 0, %11;\n\t"
        "subc.cc.u32 %4, 0, %12;\n\t"
        "subc.cc.u32 %5, 0, %13;\n\t"
        "subc.cc.u32 %6, 0, %14;\n\t"
        "subc.u32    %7, 0, %15;\n\t"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3),
          "=r"(r4), "=r"(r5), "=r"(r6), "=r"(r7)
        : "r"(a.d[0]), "r"(a.d[1]), "r"(a.d[2]), "r"(a.d[3]),
          "r"(a.d[4]), "r"(a.d[5]), "r"(a.d[6]), "r"(a.d[7])
    );
    Fe256 r = {{ r0, r1, r2, r3, r4, r5, r6, r7 }};
    return r;
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 700)

/* Pascal sm_61 16-bit carry-free XMAD Solinas 512->256 reduction:
 * 977 = 0x3d1 < 2^10 => each limb x = L + 2^16*H satisfies a = L*977 + c < 2^26,
 * b = H*977 + (a>>16) < 2^26, lo = prmt(a,b,0x5410), c_next = b>>16 <= 976!
 * Emits ONLY 2 XMADs/limb (vs 7 XMADs + MOV32I 0x3d1 + R.H1*0 bug in mad.hi.cc)! */
__device__ __forceinline__ Fe256 fe_reduce_512_sm61(
    uint32_t t0, uint32_t t1, uint32_t t2, uint32_t t3,
    uint32_t t4, uint32_t t5, uint32_t t6, uint32_t t7,
    uint32_t t8, uint32_t t9, uint32_t t10, uint32_t t11,
    uint32_t t12, uint32_t t13, uint32_t t14, uint32_t t15
) {
    uint32_t c1, c2;
    asm(
        "{\n\t"
        ".reg .u16 _l, _h;\n\t"
        ".reg .u32 _a, _b, _lo, _c;\n\t"
        /* Pass 1: fused carry-free 977 * t[8..15] + t[0..7] (XMAD/SHR/PRMT preserve CC!) */
        "mov.b32      {_l, _h}, %10;\n\t"
        "mul.wide.u16 _a, _l, 977;\n\t"
        "shr.u32      _b, _a, 16;\n\t"
        "mad.wide.u16 _b, _h, 977, _b;\n\t"
        "prmt.b32     _lo, _a, _b, 0x5410;\n\t"
        "shr.u32      _c, _b, 16;\n\t"
        "add.cc.u32   %0, %0, _lo;\n\t"
        "mov.b32      {_l, _h}, %11;\n\t"
        "mad.wide.u16 _a, _l, 977, _c;\n\t"
        "shr.u32      _b, _a, 16;\n\t"
        "mad.wide.u16 _b, _h, 977, _b;\n\t"
        "prmt.b32     _lo, _a, _b, 0x5410;\n\t"
        "shr.u32      _c, _b, 16;\n\t"
        "addc.cc.u32  %1, %1, _lo;\n\t"
        "mov.b32      {_l, _h}, %12;\n\t"
        "mad.wide.u16 _a, _l, 977, _c;\n\t"
        "shr.u32      _b, _a, 16;\n\t"
        "mad.wide.u16 _b, _h, 977, _b;\n\t"
        "prmt.b32     _lo, _a, _b, 0x5410;\n\t"
        "shr.u32      _c, _b, 16;\n\t"
        "addc.cc.u32  %2, %2, _lo;\n\t"
        "mov.b32      {_l, _h}, %13;\n\t"
        "mad.wide.u16 _a, _l, 977, _c;\n\t"
        "shr.u32      _b, _a, 16;\n\t"
        "mad.wide.u16 _b, _h, 977, _b;\n\t"
        "prmt.b32     _lo, _a, _b, 0x5410;\n\t"
        "shr.u32      _c, _b, 16;\n\t"
        "addc.cc.u32  %3, %3, _lo;\n\t"
        "mov.b32      {_l, _h}, %14;\n\t"
        "mad.wide.u16 _a, _l, 977, _c;\n\t"
        "shr.u32      _b, _a, 16;\n\t"
        "mad.wide.u16 _b, _h, 977, _b;\n\t"
        "prmt.b32     _lo, _a, _b, 0x5410;\n\t"
        "shr.u32      _c, _b, 16;\n\t"
        "addc.cc.u32  %4, %4, _lo;\n\t"
        "mov.b32      {_l, _h}, %15;\n\t"
        "mad.wide.u16 _a, _l, 977, _c;\n\t"
        "shr.u32      _b, _a, 16;\n\t"
        "mad.wide.u16 _b, _h, 977, _b;\n\t"
        "prmt.b32     _lo, _a, _b, 0x5410;\n\t"
        "shr.u32      _c, _b, 16;\n\t"
        "addc.cc.u32  %5, %5, _lo;\n\t"
        "mov.b32      {_l, _h}, %16;\n\t"
        "mad.wide.u16 _a, _l, 977, _c;\n\t"
        "shr.u32      _b, _a, 16;\n\t"
        "mad.wide.u16 _b, _h, 977, _b;\n\t"
        "prmt.b32     _lo, _a, _b, 0x5410;\n\t"
        "shr.u32      _c, _b, 16;\n\t"
        "addc.cc.u32  %6, %6, _lo;\n\t"
        "mov.b32      {_l, _h}, %17;\n\t"
        "mad.wide.u16 _a, _l, 977, _c;\n\t"
        "shr.u32      _b, _a, 16;\n\t"
        "mad.wide.u16 _b, _h, 977, _b;\n\t"
        "prmt.b32     _lo, _a, _b, 0x5410;\n\t"
        "shr.u32      _c, _b, 16;\n\t"
        "addc.cc.u32  %7, %7, _lo;\n\t"
        "addc.u32     _c, _c, 0;\n\t"
        /* Pass 2: t[1..7] += t[8..14], c1 = _c + t15 + cc, c2 = cc (c2 in {0,1}!) */
        "add.cc.u32   %1, %1, %10;\n\t"
        "addc.cc.u32  %2, %2, %11;\n\t"
        "addc.cc.u32  %3, %3, %12;\n\t"
        "addc.cc.u32  %4, %4, %13;\n\t"
        "addc.cc.u32  %5, %5, %14;\n\t"
        "addc.cc.u32  %6, %6, %15;\n\t"
        "addc.cc.u32  %7, %7, %16;\n\t"
        "addc.cc.u32  %8, _c, %17;\n\t"
        "addc.u32     %9, 0,  0;\n\t"
        "}\n\t"
        : "+r"(t0), "+r"(t1), "+r"(t2), "+r"(t3),
          "+r"(t4), "+r"(t5), "+r"(t6), "+r"(t7),
          "=r"(c1), "=r"(c2)
        : "r"(t8), "r"(t9), "r"(t10), "r"(t11),
          "r"(t12), "r"(t13), "r"(t14), "r"(t15)
    );
    uint32_t cf;
    asm(
        "{\n\t"
        ".reg .u16 _l, _h, _c2s;\n\t"
        ".reg .u32 _a, _b, _w0, _w1, _w2, _cf;\n\t"
        "mov.b32      {_l, _h}, %9;\n\t"
        "cvt.u16.u32  _c2s, %10;\n\t"
        "mul.wide.u16 _a, _l, 977;\n\t"
        "shr.u32      _b, _a, 16;\n\t"
        "mad.wide.u16 _b, _h, 977, _b;\n\t"
        "prmt.b32     _w0, _a, _b, 0x5410;\n\t"
        "shr.u32      _w1, _b, 16;\n\t"
        "mad.wide.u16 _w1, _c2s, 977, _w1;\n\t"
        "add.cc.u32   _w1, _w1, %9;\n\t"
        "addc.u32     _w2, %10, 0;\n\t"
        "add.cc.u32   %0,  %0,  _w0;\n\t"
        "addc.cc.u32  %1,  %1,  _w1;\n\t"
        "addc.cc.u32  %2,  %2,  _w2;\n\t"
        "addc.cc.u32  %3,  %3,  0;\n\t"
        "addc.cc.u32  %4,  %4,  0;\n\t"
        "addc.cc.u32  %5,  %5,  0;\n\t"
        "addc.cc.u32  %6,  %6,  0;\n\t"
        "addc.cc.u32  %7,  %7,  0;\n\t"
        "addc.u32     _cf, 0,   0;\n\t"
        "mov.u32      %8,  _cf;\n\t"
        "}\n\t"
        : "+r"(t0), "+r"(t1), "+r"(t2), "+r"(t3),
          "+r"(t4), "+r"(t5), "+r"(t6), "+r"(t7), "=r"(cf)
        : "r"(c1), "r"(c2)
    );
    if (__builtin_expect(cf != 0u, 0)) {
        asm(
            "add.cc.u32  %0, %0, 977;\n\t"
            "addc.cc.u32 %1, %1, 1;\n\t"
            "addc.cc.u32 %2, %2, 0;\n\t"
            "addc.cc.u32 %3, %3, 0;\n\t"
            "addc.cc.u32 %4, %4, 0;\n\t"
            "addc.cc.u32 %5, %5, 0;\n\t"
            "addc.cc.u32 %6, %6, 0;\n\t"
            "addc.u32    %7, %7, 0;\n\t"
            : "+r"(t0), "+r"(t1), "+r"(t2), "+r"(t3),
              "+r"(t4), "+r"(t5), "+r"(t6), "+r"(t7)
        );
    }
    Fe256 r = {{ t0, t1, t2, t3, t4, t5, t6, t7 }};
    return r;
}

/* Native Pascal sm_61 35-inst 4x4 row-wise 128x128->256 product: eliminates all KNG_WIDESTEP
 * carry/c2/shift overhead (8 insts/mul vs ~12 insts/mul in mul128_wide_comba on sm_61)! */
__device__ __forceinline__ void mul128_row_sm61(
    uint32_t &p0, uint32_t &p1, uint32_t &p2, uint32_t &p3,
    uint32_t &p4, uint32_t &p5, uint32_t &p6, uint32_t &p7,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1, uint32_t b2, uint32_t b3
) {
    asm(
        "{\n\t"
        ".reg .u32 _p0,_p1,_p2,_p3,_p4,_p5,_p6,_p7;\n\t"
        "mul.lo.u32     _p0, %8,  %12;\n\t"
        "mul.lo.u32     _p1, %9,  %12;\n\t"
        "mul.lo.u32     _p2, %10, %12;\n\t"
        "mul.lo.u32     _p3, %11, %12;\n\t"
        "mad.hi.cc.u32  _p1, %8,  %12, _p1;\n\t"
        "madc.hi.cc.u32 _p2, %9,  %12, _p2;\n\t"
        "madc.hi.cc.u32 _p3, %10, %12, _p3;\n\t"
        "madc.hi.u32    _p4, %11, %12, 0;\n\t"
        "mad.lo.cc.u32  _p1, %8,  %13, _p1;\n\t"
        "madc.lo.cc.u32 _p2, %9,  %13, _p2;\n\t"
        "madc.lo.cc.u32 _p3, %10, %13, _p3;\n\t"
        "madc.lo.cc.u32 _p4, %11, %13, _p4;\n\t"
        "addc.u32       _p5, 0,   0;\n\t"
        "mad.hi.cc.u32  _p2, %8,  %13, _p2;\n\t"
        "madc.hi.cc.u32 _p3, %9,  %13, _p3;\n\t"
        "madc.hi.cc.u32 _p4, %10, %13, _p4;\n\t"
        "madc.hi.u32    _p5, %11, %13, _p5;\n\t"
        "mad.lo.cc.u32  _p2, %8,  %14, _p2;\n\t"
        "madc.lo.cc.u32 _p3, %9,  %14, _p3;\n\t"
        "madc.lo.cc.u32 _p4, %10, %14, _p4;\n\t"
        "madc.lo.cc.u32 _p5, %11, %14, _p5;\n\t"
        "addc.u32       _p6, 0,   0;\n\t"
        "mad.hi.cc.u32  _p3, %8,  %14, _p3;\n\t"
        "madc.hi.cc.u32 _p4, %9,  %14, _p4;\n\t"
        "madc.hi.cc.u32 _p5, %10, %14, _p5;\n\t"
        "madc.hi.u32    _p6, %11, %14, _p6;\n\t"
        "mad.lo.cc.u32  _p3, %8,  %15, _p3;\n\t"
        "madc.lo.cc.u32 _p4, %9,  %15, _p4;\n\t"
        "madc.lo.cc.u32 _p5, %10, %15, _p5;\n\t"
        "madc.lo.cc.u32 _p6, %11, %15, _p6;\n\t"
        "addc.u32       _p7, 0,   0;\n\t"
        "mad.hi.cc.u32  _p4, %8,  %15, _p4;\n\t"
        "madc.hi.cc.u32 _p5, %9,  %15, _p5;\n\t"
        "madc.hi.cc.u32 _p6, %10, %15, _p6;\n\t"
        "madc.hi.u32    _p7, %11, %15, _p7;\n\t"
        "mov.u32 %0, _p0; mov.u32 %1, _p1; mov.u32 %2, _p2; mov.u32 %3, _p3;\n\t"
        "mov.u32 %4, _p4; mov.u32 %5, _p5; mov.u32 %6, _p6; mov.u32 %7, _p7;\n\t"
        "}\n\t"
        : "=r"(p0), "=r"(p1), "=r"(p2), "=r"(p3),
          "=r"(p4), "=r"(p5), "=r"(p6), "=r"(p7)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1), "r"(b2), "r"(b3)
    );
}

/* Pascal sm_61 V7 Additive Karatsuba + 35-inst mul128_row_sm61 core */
__device__ __forceinline__ Fe256 fe_mul_sm61_core(Fe256 a, Fe256 b) {
    uint32_t a0 = a.d[0], a1 = a.d[1], a2 = a.d[2], a3 = a.d[3];
    uint32_t a4 = a.d[4], a5 = a.d[5], a6 = a.d[6], a7 = a.d[7];
    uint32_t b0 = b.d[0], b1 = b.d[1], b2 = b.d[2], b3 = b.d[3];
    uint32_t b4 = b.d[4], b5 = b.d[5], b6 = b.d[6], b7 = b.d[7];

    uint32_t t0, t1, t2, t3, t4, t5, t6, t7;
    mul128_row_sm61(t0, t1, t2, t3, t4, t5, t6, t7, a0, a1, a2, a3, b0, b1, b2, b3);

    uint32_t sa0, sa1, sa2, sa3, ca, sb0, sb1, sb2, sb3, cb;
    asm(
        "add.cc.u32  %0, %5, %9;\n\t"
        "addc.cc.u32 %1, %6, %10;\n\t"
        "addc.cc.u32 %2, %7, %11;\n\t"
        "addc.cc.u32 %3, %8, %12;\n\t"
        "addc.u32    %4, 0,  0;\n\t"
        : "=r"(sa0), "=r"(sa1), "=r"(sa2), "=r"(sa3), "=r"(ca)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(a4), "r"(a5), "r"(a6), "r"(a7)
    );
    asm(
        "add.cc.u32  %0, %5, %9;\n\t"
        "addc.cc.u32 %1, %6, %10;\n\t"
        "addc.cc.u32 %2, %7, %11;\n\t"
        "addc.cc.u32 %3, %8, %12;\n\t"
        "addc.u32    %4, 0,  0;\n\t"
        : "=r"(sb0), "=r"(sb1), "=r"(sb2), "=r"(sb3), "=r"(cb)
        : "r"(b0), "r"(b1), "r"(b2), "r"(b3), "r"(b4), "r"(b5), "r"(b6), "r"(b7)
    );

    uint32_t t8, t9, t10, t11, t12, t13, t14, t15;
    mul128_row_sm61(t8, t9, t10, t11, t12, t13, t14, t15, a4, a5, a6, a7, b4, b5, b6, b7);

    uint32_t p0, p1, p2, p3, p4, p5, p6, p7;
    mul128_row_sm61(p0, p1, p2, p3, p4, p5, p6, p7, sa0, sa1, sa2, sa3, sb0, sb1, sb2, sb3);

    uint32_t ma = 0u - ca, mb = 0u - cb, p8 = ca & cb;
    uint32_t u0 = sb0 & ma, u1 = sb1 & ma, u2 = sb2 & ma, u3 = sb3 & ma;
    uint32_t v0 = sa0 & mb, v1 = sa1 & mb, v2 = sa2 & mb, v3 = sa3 & mb;
    asm(
        "add.cc.u32  %0, %0, %5;\n\taddc.cc.u32 %1, %1, %6;\n\taddc.cc.u32 %2, %2, %7;\n\taddc.cc.u32 %3, %3, %8;\n\taddc.u32 %4, %4, 0;\n\t"
        "add.cc.u32  %0, %0, %9;\n\taddc.cc.u32 %1, %1, %10;\n\taddc.cc.u32 %2, %2, %11;\n\taddc.cc.u32 %3, %3, %12;\n\taddc.u32 %4, %4, 0;\n\t"
        : "+r"(p4), "+r"(p5), "+r"(p6), "+r"(p7), "+r"(p8)
        : "r"(u0), "r"(u1), "r"(u2), "r"(u3), "r"(v0), "r"(v1), "r"(v2), "r"(v3)
    );
    /* Combine s_lh = t_lo + t_hi first so p -= s_lh needs only 1 subtraction (saves 6 LOP.PASS_B on sm_61!) */
    uint32_t s0, s1, s2, s3, s4, s5, s6, s7, s8;
    asm(
        "add.cc.u32  %0, %9,  %17;\n\taddc.cc.u32 %1, %10, %18;\n\taddc.cc.u32 %2, %11, %19;\n\taddc.cc.u32 %3, %12, %20;\n\t"
        "addc.cc.u32 %4, %13, %21;\n\taddc.cc.u32 %5, %14, %22;\n\taddc.cc.u32 %6, %15, %23;\n\taddc.cc.u32 %7, %16, %24;\n\t"
        "addc.u32    %8, 0,   0;\n\t"
        : "=r"(s0), "=r"(s1), "=r"(s2), "=r"(s3), "=r"(s4), "=r"(s5), "=r"(s6), "=r"(s7), "=r"(s8)
        : "r"(t0), "r"(t1), "r"(t2), "r"(t3), "r"(t4), "r"(t5), "r"(t6), "r"(t7),
          "r"(t8), "r"(t9), "r"(t10), "r"(t11), "r"(t12), "r"(t13), "r"(t14), "r"(t15)
    );
    asm(
        "sub.cc.u32  %0, %0, %9;\n\tsubc.cc.u32 %1, %1, %10;\n\tsubc.cc.u32 %2, %2, %11;\n\tsubc.cc.u32 %3, %3, %12;\n\t"
        "subc.cc.u32 %4, %4, %13;\n\tsubc.cc.u32 %5, %5, %14;\n\tsubc.cc.u32 %6, %6, %15;\n\tsubc.cc.u32 %7, %7, %16;\n\t"
        "subc.u32    %8, %8, %17;\n\t"
        : "+r"(p0), "+r"(p1), "+r"(p2), "+r"(p3), "+r"(p4), "+r"(p5), "+r"(p6), "+r"(p7), "+r"(p8)
        : "r"(s0), "r"(s1), "r"(s2), "r"(s3), "r"(s4), "r"(s5), "r"(s6), "r"(s7), "r"(s8)
    );
    asm(
        "add.cc.u32  %0,  %0,  %12;\n\taddc.cc.u32 %1,  %1,  %13;\n\taddc.cc.u32 %2,  %2,  %14;\n\taddc.cc.u32 %3,  %3,  %15;\n\t"
        "addc.cc.u32 %4,  %4,  %16;\n\taddc.cc.u32 %5,  %5,  %17;\n\taddc.cc.u32 %6,  %6,  %18;\n\taddc.cc.u32 %7,  %7,  %19;\n\t"
        "addc.cc.u32 %8,  %8,  %20;\n\taddc.cc.u32 %9,  %9,  0;\n\taddc.cc.u32 %10, %10, 0;\n\taddc.u32 %11, %11, 0;\n\t"
        : "+r"(t4), "+r"(t5), "+r"(t6), "+r"(t7), "+r"(t8), "+r"(t9),
          "+r"(t10), "+r"(t11), "+r"(t12), "+r"(t13), "+r"(t14), "+r"(t15)
        : "r"(p0), "r"(p1), "r"(p2), "r"(p3), "r"(p4), "r"(p5), "r"(p6), "r"(p7), "r"(p8)
    );

    return fe_reduce_512_sm61(t0, t1, t2, t3, t4, t5, t6, t7,
                              t8, t9, t10, t11, t12, t13, t14, t15);
}

/* Branchless 128-bit unsigned absolute difference + combine for Pascal 1-level Subtractive Karatsuba */
__device__ __forceinline__ void kng_abs_diff128_sm61(
    uint32_t &d0, uint32_t &d1, uint32_t &d2, uint32_t &d3, uint32_t &br,
    uint32_t xh0, uint32_t xh1, uint32_t xh2, uint32_t xh3,
    uint32_t xl0, uint32_t xl1, uint32_t xl2, uint32_t xl3
) {
    asm(
        "{\n\t"
        ".reg .u32 _d0,_d1,_d2,_d3,_br,_cf;\n\t"
        "sub.cc.u32  _d0, %5,  %9;\n\t"
        "subc.cc.u32 _d1, %6,  %10;\n\t"
        "subc.cc.u32 _d2, %7,  %11;\n\t"
        "subc.cc.u32 _d3, %8,  %12;\n\t"
        "subc.u32    _br, 0,   0;\n\t"
        "xor.b32     _d0, _d0, _br;\n\t"
        "xor.b32     _d1, _d1, _br;\n\t"
        "xor.b32     _d2, _d2, _br;\n\t"
        "xor.b32     _d3, _d3, _br;\n\t"
        "add.cc.u32  _cf, _br, 1;\n\t"
        "addc.cc.u32 %0,  _d0, 0;\n\t"
        "addc.cc.u32 %1,  _d1, 0;\n\t"
        "addc.cc.u32 %2,  _d2, 0;\n\t"
        "addc.u32    %3,  _d3, 0;\n\t"
        "mov.u32     %4,  _br;\n\t"
        "}\n\t"
        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3), "=r"(br)
        : "r"(xh0), "r"(xh1), "r"(xh2), "r"(xh3),
          "r"(xl0), "r"(xl1), "r"(xl2), "r"(xl3)
    );
}

__device__ __forceinline__ void kng_karatsuba_combine256_sm61(
    uint32_t t0, uint32_t t1, uint32_t t2, uint32_t t3,
    uint32_t &t4, uint32_t &t5, uint32_t &t6, uint32_t &t7,
    uint32_t &t8, uint32_t &t9, uint32_t &t10, uint32_t &t11,
    uint32_t &t12, uint32_t &t13, uint32_t &t14, uint32_t &t15,
    uint32_t p0, uint32_t p1, uint32_t p2, uint32_t p3,
    uint32_t p4, uint32_t p5, uint32_t p6, uint32_t p7,
    uint32_t inv
) {
    asm(
        "{\n\t"
        ".reg .u32 _s0,_s1,_s2,_s3,_s4,_s5,_s6,_s7,_s8,_q,_cf;\n\t"
        "add.cc.u32  _s0, %12, %4;\n\t"
        "addc.cc.u32 _s1, %13, %5;\n\t"
        "addc.cc.u32 _s2, %14, %6;\n\t"
        "addc.cc.u32 _s3, %15, %7;\n\t"
        "addc.cc.u32 _s4, %0,  %8;\n\t"
        "addc.cc.u32 _s5, %1,  %9;\n\t"
        "addc.cc.u32 _s6, %2,  %10;\n\t"
        "addc.cc.u32 _s7, %3,  %11;\n\t"
        "addc.u32    _s8, 0,   0;\n\t"
        "add.cc.u32  _cf, %24, 1;\n\t"
        "xor.b32     _q,  %16, %24;\n\taddc.cc.u32 _s0, _s0, _q;\n\t"
        "xor.b32     _q,  %17, %24;\n\taddc.cc.u32 _s1, _s1, _q;\n\t"
        "xor.b32     _q,  %18, %24;\n\taddc.cc.u32 _s2, _s2, _q;\n\t"
        "xor.b32     _q,  %19, %24;\n\taddc.cc.u32 _s3, _s3, _q;\n\t"
        "xor.b32     _q,  %20, %24;\n\taddc.cc.u32 _s4, _s4, _q;\n\t"
        "xor.b32     _q,  %21, %24;\n\taddc.cc.u32 _s5, _s5, _q;\n\t"
        "xor.b32     _q,  %22, %24;\n\taddc.cc.u32 _s6, _s6, _q;\n\t"
        "xor.b32     _q,  %23, %24;\n\taddc.cc.u32 _s7, _s7, _q;\n\t"
        "addc.u32    _s8, _s8, %24;\n\t"
        "add.cc.u32  %0,  %0,  _s0;\n\t"
        "addc.cc.u32 %1,  %1,  _s1;\n\t"
        "addc.cc.u32 %2,  %2,  _s2;\n\t"
        "addc.cc.u32 %3,  %3,  _s3;\n\t"
        "addc.cc.u32 %4,  %4,  _s4;\n\t"
        "addc.cc.u32 %5,  %5,  _s5;\n\t"
        "addc.cc.u32 %6,  %6,  _s6;\n\t"
        "addc.cc.u32 %7,  %7,  _s7;\n\t"
        "addc.cc.u32 %8,  %8,  _s8;\n\t"
        "addc.cc.u32 %9,  %9,  0;\n\t"
        "addc.cc.u32 %10, %10, 0;\n\t"
        "addc.u32    %11, %11, 0;\n\t"
        "}\n\t"
        : "+r"(t4), "+r"(t5), "+r"(t6), "+r"(t7),
          "+r"(t8), "+r"(t9), "+r"(t10), "+r"(t11),
          "+r"(t12), "+r"(t13), "+r"(t14), "+r"(t15)
        : "r"(t0), "r"(t1), "r"(t2), "r"(t3),
          "r"(p0), "r"(p1), "r"(p2), "r"(p3),
          "r"(p4), "r"(p5), "r"(p6), "r"(p7),
          "r"(inv)
    );
}

/* Pascal sm_61 shared __noinline__ Unsigned Subtractive Karatsuba + 35-inst mul128_row_sm61 (581 SASS insts, 0 MOVs!) */
__device__ __noinline__ Fe256 fe_mul_sm61_ni(Fe256 a, Fe256 b) {
    uint32_t da0, da1, da2, da3, br_a;
    uint32_t db0, db1, db2, db3, br_b;
    kng_abs_diff128_sm61(da0, da1, da2, da3, br_a,
                         a.d[4], a.d[5], a.d[6], a.d[7],
                         a.d[0], a.d[1], a.d[2], a.d[3]);
    kng_abs_diff128_sm61(db0, db1, db2, db3, br_b,
                         b.d[4], b.d[5], b.d[6], b.d[7],
                         b.d[0], b.d[1], b.d[2], b.d[3]);
    uint32_t inv = ~(br_a ^ br_b);

    uint32_t p0, p1, p2, p3, p4, p5, p6, p7;
    uint32_t t0, t1, t2, t3, t4, t5, t6, t7;
    uint32_t t8, t9, t10, t11, t12, t13, t14, t15;
    mul128_row_sm61(p0, p1, p2, p3, p4, p5, p6, p7, da0, da1, da2, da3, db0, db1, db2, db3);
    mul128_row_sm61(t0, t1, t2, t3, t4, t5, t6, t7, a.d[0], a.d[1], a.d[2], a.d[3], b.d[0], b.d[1], b.d[2], b.d[3]);
    mul128_row_sm61(t8, t9, t10, t11, t12, t13, t14, t15, a.d[4], a.d[5], a.d[6], a.d[7], b.d[4], b.d[5], b.d[6], b.d[7]);
    kng_karatsuba_combine256_sm61(t0, t1, t2, t3,
                                  t4, t5, t6, t7, t8, t9, t10, t11, t12, t13, t14, t15,
                                  p0, p1, p2, p3, p4, p5, p6, p7, inv);
    return fe_reduce_512_sm61(t0, t1, t2, t3, t4, t5, t6, t7,
                              t8, t9, t10, t11, t12, t13, t14, t15);
}
#endif

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
/* Turing+ sm_75 Row-Pair Even/Odd IMAD.WIDE.U32.X multiply (16.35 G-muls/s on RTX 2070!):
 * Partitions A*B into Even-sum (A_even*B_even + A_odd*B_odd -> _e0.._e7) and Odd-sum
 * (A_even*B_odd + A_odd*B_even -> _o0.._o6) 4-wide rows so carries propagate horizontally
 * via native 1-cycle IMAD.WIDE.U32.X (addc.cc.u64), slashing ~360 insts across s-loop (<27 KiB L1I!). */
#define KNG_RP_M0(dst, x, y)      "mul.wide.u32 " dst ", " x ", " y ";\n\t"
#define KNG_RP_MACC(dst, x, y)    "mul.wide.u32 _p, " x ", " y ";\n\tadd.cc.u64 " dst ", " dst ", _p;\n\t"
#define KNG_RP_MACCC(dst, x, y)   "mul.wide.u32 _p, " x ", " y ";\n\taddc.cc.u64 " dst ", " dst ", _p;\n\t"
#define KNG_RP_MACEND(dst, x, y)  "mul.wide.u32 _p, " x ", " y ";\n\taddc.u64 " dst ", " dst ", _p;\n\t"
#define KNG_RP_MCINIT(dst, x, y)  "mul.wide.u32 _p, " x ", " y ";\n\taddc.u64 " dst ", _p, 0;\n\t"

__device__ __forceinline__ Fe256 fe_mul_eo_sm75(const Fe256 &a, const Fe256 &b) {
    uint32_t t0, t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11, t12, t13, t14, t15;
    asm(
        "{\n\t"
        ".reg .u64 _e0,_e1,_e2,_e3,_e4,_e5,_e6,_e7, _o0,_o1,_o2,_o3,_o4,_o5,_o6, _p;\n\t"
        ".reg .u32 _o15;\n\t"
        ".reg .u32 _el0,_eh0,_el1,_eh1,_el2,_eh2,_el3,_eh3,_el4,_eh4,_el5,_eh5,_el6,_eh6,_el7,_eh7;\n\t"
        ".reg .u32 _ol0,_oh0,_ol1,_oh1,_ol2,_oh2,_ol3,_oh3,_ol4,_oh4,_ol5,_oh5,_ol6,_oh6;\n\t"
        /* Even-sum rows: A_even*B_even + A_odd*B_odd -> _e0.._e7 */
        KNG_RP_M0("_e0", "%16", "%24") KNG_RP_M0("_e1", "%16", "%26") KNG_RP_M0("_e2", "%16", "%28") KNG_RP_M0("_e3", "%16", "%30")
        KNG_RP_MACC("_e1", "%18", "%24") KNG_RP_MACCC("_e2", "%18", "%26") KNG_RP_MACCC("_e3", "%18", "%28") KNG_RP_MCINIT("_e4", "%18", "%30")
        KNG_RP_MACC("_e1", "%17", "%25") KNG_RP_MACCC("_e2", "%17", "%27") KNG_RP_MACCC("_e3", "%17", "%29") KNG_RP_MACCC("_e4", "%17", "%31")
        "addc.u64 _e5, 0, 0;\n\t"
        KNG_RP_MACC("_e2", "%20", "%24") KNG_RP_MACCC("_e3", "%20", "%26") KNG_RP_MACCC("_e4", "%20", "%28") KNG_RP_MACEND("_e5", "%20", "%30")
        KNG_RP_MACC("_e2", "%19", "%25") KNG_RP_MACCC("_e3", "%19", "%27") KNG_RP_MACCC("_e4", "%19", "%29") KNG_RP_MACCC("_e5", "%19", "%31")
        "addc.u64 _e6, 0, 0;\n\t"
        KNG_RP_MACC("_e3", "%22", "%24") KNG_RP_MACCC("_e4", "%22", "%26") KNG_RP_MACCC("_e5", "%22", "%28") KNG_RP_MACEND("_e6", "%22", "%30")
        KNG_RP_MACC("_e3", "%21", "%25") KNG_RP_MACCC("_e4", "%21", "%27") KNG_RP_MACCC("_e5", "%21", "%29") KNG_RP_MACCC("_e6", "%21", "%31")
        KNG_RP_MCINIT("_e7", "%23", "%31")
        KNG_RP_MACC("_e4", "%23", "%25") KNG_RP_MACCC("_e5", "%23", "%27") KNG_RP_MACCC("_e6", "%23", "%29") "addc.u64 _e7, _e7, 0;\n\t"
        /* Odd-sum rows: A_even*B_odd + A_odd*B_even -> _o0.._o6, _o15 */
        KNG_RP_M0("_o0", "%16", "%25") KNG_RP_M0("_o1", "%16", "%27") KNG_RP_M0("_o2", "%16", "%29") KNG_RP_M0("_o3", "%16", "%31")
        KNG_RP_MACC("_o0", "%17", "%24") KNG_RP_MACCC("_o1", "%17", "%26") KNG_RP_MACCC("_o2", "%17", "%28") KNG_RP_MACCC("_o3", "%17", "%30")
        "addc.u64 _o4, 0, 0;\n\t"
        KNG_RP_MACC("_o1", "%18", "%25") KNG_RP_MACCC("_o2", "%18", "%27") KNG_RP_MACCC("_o3", "%18", "%29") KNG_RP_MACEND("_o4", "%18", "%31")
        KNG_RP_MACC("_o1", "%19", "%24") KNG_RP_MACCC("_o2", "%19", "%26") KNG_RP_MACCC("_o3", "%19", "%28") KNG_RP_MACCC("_o4", "%19", "%30")
        "addc.u64 _o5, 0, 0;\n\t"
        KNG_RP_MACC("_o2", "%20", "%25") KNG_RP_MACCC("_o3", "%20", "%27") KNG_RP_MACCC("_o4", "%20", "%29") KNG_RP_MACEND("_o5", "%20", "%31")
        KNG_RP_MACC("_o2", "%21", "%24") KNG_RP_MACCC("_o3", "%21", "%26") KNG_RP_MACCC("_o4", "%21", "%28") KNG_RP_MACCC("_o5", "%21", "%30")
        "addc.u64 _o6, 0, 0;\n\t"
        KNG_RP_MACC("_o3", "%22", "%25") KNG_RP_MACCC("_o4", "%22", "%27") KNG_RP_MACCC("_o5", "%22", "%29") KNG_RP_MACEND("_o6", "%22", "%31")
        KNG_RP_MACC("_o3", "%23", "%24") KNG_RP_MACCC("_o4", "%23", "%26") KNG_RP_MACCC("_o5", "%23", "%28") KNG_RP_MACCC("_o6", "%23", "%30")
        "addc.u32 _o15, 0, 0;\n\t"
        /* Single 15-limb merge */
        "mov.b64 {_el0,_eh0},_e0; mov.b64 {_el1,_eh1},_e1; mov.b64 {_el2,_eh2},_e2; mov.b64 {_el3,_eh3},_e3;\n\t"
        "mov.b64 {_el4,_eh4},_e4; mov.b64 {_el5,_eh5},_e5; mov.b64 {_el6,_eh6},_e6; mov.b64 {_el7,_eh7},_e7;\n\t"
        "mov.b64 {_ol0,_oh0},_o0; mov.b64 {_ol1,_oh1},_o1; mov.b64 {_ol2,_oh2},_o2; mov.b64 {_ol3,_oh3},_o3;\n\t"
        "mov.b64 {_ol4,_oh4},_o4; mov.b64 {_ol5,_oh5},_o5; mov.b64 {_ol6,_oh6},_o6;\n\t"
        "mov.u32     %0,  _el0;\n\t"
        "add.cc.u32  %1,  _eh0, _ol0;\n\taddc.cc.u32 %2,  _el1, _oh0;\n\t"
        "addc.cc.u32 %3,  _eh1, _ol1;\n\taddc.cc.u32 %4,  _el2, _oh1;\n\t"
        "addc.cc.u32 %5,  _eh2, _ol2;\n\taddc.cc.u32 %6,  _el3, _oh2;\n\t"
        "addc.cc.u32 %7,  _eh3, _ol3;\n\taddc.cc.u32 %8,  _el4, _oh3;\n\t"
        "addc.cc.u32 %9,  _eh4, _ol4;\n\taddc.cc.u32 %10, _el5, _oh4;\n\t"
        "addc.cc.u32 %11, _eh5, _ol5;\n\taddc.cc.u32 %12, _el6, _oh5;\n\t"
        "addc.cc.u32 %13, _eh6, _ol6;\n\taddc.cc.u32 %14, _el7, _oh6;\n\t"
        "addc.u32    %15, _eh7, _o15;\n\t"
        "}\n\t"
        : "=r"(t0), "=r"(t1), "=r"(t2), "=r"(t3), "=r"(t4), "=r"(t5), "=r"(t6), "=r"(t7),
          "=r"(t8), "=r"(t9), "=r"(t10), "=r"(t11), "=r"(t12), "=r"(t13), "=r"(t14), "=r"(t15)
        : "r"(a.d[0]), "r"(a.d[1]), "r"(a.d[2]), "r"(a.d[3]), "r"(a.d[4]), "r"(a.d[5]), "r"(a.d[6]), "r"(a.d[7]),
          "r"(b.d[0]), "r"(b.d[1]), "r"(b.d[2]), "r"(b.d[3]), "r"(b.d[4]), "r"(b.d[5]), "r"(b.d[6]), "r"(b.d[7])
    );
    return fe_reduce_512_tpl<0>(t0, t1, t2, t3, t4, t5, t6, t7,
                                t8, t9, t10, t11, t12, t13, t14, t15);
}
#endif

#include "cuda_blackwell_karatsuba.cuh"

__device__ __forceinline__ Fe256 fe_mul_walk(const Fe256 &a, const Fe256 &b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 700)
    return fe_mul_sm61_ni(a, b);
#elif KNG_USE_BLACKWELL_KARATSUBA_ARCH && (KNG_BLACKWELL_KARATSUBA_LEVEL == 2)
    return fe_mul_karatsuba2_sm100(a, b);
#elif KNG_USE_BLACKWELL_KARATSUBA_ARCH && (KNG_BLACKWELL_KARATSUBA_LEVEL == 1)
    return fe_mul_karatsuba1_sm100(a, b);
#elif defined(__CUDA_ARCH__)
    return fe_mul_eo_sm75(a, b);
#else
    return fe_mul_tpl<0>(a, b);
#endif
}

__device__ __forceinline__ Fe256 fe_mul_walk_inl(const Fe256 &a, const Fe256 &b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 700)
    return fe_mul_sm61_core(a, b);
#elif KNG_USE_BLACKWELL_KARATSUBA_ARCH && (KNG_BLACKWELL_KARATSUBA_LEVEL == 2)
    return fe_mul_karatsuba2_sm100(a, b);
#elif KNG_USE_BLACKWELL_KARATSUBA_ARCH && (KNG_BLACKWELL_KARATSUBA_LEVEL == 1)
    return fe_mul_karatsuba1_sm100(a, b);
#elif defined(__CUDA_ARCH__)
    return fe_mul_eo_sm75(a, b);
#else
    return fe_mul_tpl<0>(a, b);
#endif
}

/* Dedicated 36-mul symmetric 256-bit PTX squaring (28 upper-tri + shift + 8 diag = 36 muls vs 64!) */
template <int DO_NORM>
__device__ __forceinline__ Fe256 fe_sqr_tpl(const Fe256 &a) {
    uint32_t u0, u1, u2, u3, u4, u5, u6, u7, u8, u9, u10, u11, u12, u13, u14, u15;
    asm volatile(
        "{\n\t"
        ".reg .u32 _u0,_u1,_u2,_u3,_u4,_u5,_u6,_u7,_u8,_u9,_u10,_u11,_u12,_u13,_u14,_u15;\n\t"
        /* Row i=0: a0 * a[1..7] -> _u1.._u8 */
        "mul.lo.u32     _u1,  %16, %17;\n\t"
        "mul.lo.u32     _u2,  %16, %18;\n\t"
        "mul.lo.u32     _u3,  %16, %19;\n\t"
        "mul.lo.u32     _u4,  %16, %20;\n\t"
        "mul.lo.u32     _u5,  %16, %21;\n\t"
        "mul.lo.u32     _u6,  %16, %22;\n\t"
        "mul.lo.u32     _u7,  %16, %23;\n\t"
        "mad.hi.cc.u32  _u2,  %16, %17, _u2;\n\t"
        "madc.hi.cc.u32 _u3,  %16, %18, _u3;\n\t"
        "madc.hi.cc.u32 _u4,  %16, %19, _u4;\n\t"
        "madc.hi.cc.u32 _u5,  %16, %20, _u5;\n\t"
        "madc.hi.cc.u32 _u6,  %16, %21, _u6;\n\t"
        "madc.hi.cc.u32 _u7,  %16, %22, _u7;\n\t"
        "madc.hi.u32    _u8,  %16, %23, 0;\n\t"
        /* Row i=1: a1 * a[2..7] -> _u3.._u9 */
        "mad.lo.cc.u32  _u3,  %17, %18, _u3;\n\t"
        "madc.lo.cc.u32 _u4,  %17, %19, _u4;\n\t"
        "madc.lo.cc.u32 _u5,  %17, %20, _u5;\n\t"
        "madc.lo.cc.u32 _u6,  %17, %21, _u6;\n\t"
        "madc.lo.cc.u32 _u7,  %17, %22, _u7;\n\t"
        "madc.lo.cc.u32 _u8,  %17, %23, _u8;\n\t"
        "addc.u32       _u9,  0,   0;\n\t"
        "mad.hi.cc.u32  _u4,  %17, %18, _u4;\n\t"
        "madc.hi.cc.u32 _u5,  %17, %19, _u5;\n\t"
        "madc.hi.cc.u32 _u6,  %17, %20, _u6;\n\t"
        "madc.hi.cc.u32 _u7,  %17, %21, _u7;\n\t"
        "madc.hi.cc.u32 _u8,  %17, %22, _u8;\n\t"
        "madc.hi.u32    _u9,  %17, %23, _u9;\n\t"
        /* Row i=2: a2 * a[3..7] -> _u5.._u10 */
        "mad.lo.cc.u32  _u5,  %18, %19, _u5;\n\t"
        "madc.lo.cc.u32 _u6,  %18, %20, _u6;\n\t"
        "madc.lo.cc.u32 _u7,  %18, %21, _u7;\n\t"
        "madc.lo.cc.u32 _u8,  %18, %22, _u8;\n\t"
        "madc.lo.cc.u32 _u9,  %18, %23, _u9;\n\t"
        "addc.u32       _u10, 0,   0;\n\t"
        "mad.hi.cc.u32  _u6,  %18, %19, _u6;\n\t"
        "madc.hi.cc.u32 _u7,  %18, %20, _u7;\n\t"
        "madc.hi.cc.u32 _u8,  %18, %21, _u8;\n\t"
        "madc.hi.cc.u32 _u9,  %18, %22, _u9;\n\t"
        "madc.hi.u32    _u10, %18, %23, _u10;\n\t"
        /* Row i=3: a3 * a[4..7] -> _u7.._u11 */
        "mad.lo.cc.u32  _u7,  %19, %20, _u7;\n\t"
        "madc.lo.cc.u32 _u8,  %19, %21, _u8;\n\t"
        "madc.lo.cc.u32 _u9,  %19, %22, _u9;\n\t"
        "madc.lo.cc.u32 _u10, %19, %23, _u10;\n\t"
        "addc.u32       _u11, 0,   0;\n\t"
        "mad.hi.cc.u32  _u8,  %19, %20, _u8;\n\t"
        "madc.hi.cc.u32 _u9,  %19, %21, _u9;\n\t"
        "madc.hi.cc.u32 _u10, %19, %22, _u10;\n\t"
        "madc.hi.u32    _u11, %19, %23, _u11;\n\t"
        /* Row i=4: a4 * a[5..7] -> _u9.._u12 */
        "mad.lo.cc.u32  _u9,  %20, %21, _u9;\n\t"
        "madc.lo.cc.u32 _u10, %20, %22, _u10;\n\t"
        "madc.lo.cc.u32 _u11, %20, %23, _u11;\n\t"
        "addc.u32       _u12, 0,   0;\n\t"
        "mad.hi.cc.u32  _u10, %20, %21, _u10;\n\t"
        "madc.hi.cc.u32 _u11, %20, %22, _u11;\n\t"
        "madc.hi.u32    _u12, %20, %23, _u12;\n\t"
        /* Row i=5: a5 * a[6..7] -> _u11.._u13 */
        "mad.lo.cc.u32  _u11, %21, %22, _u11;\n\t"
        "madc.lo.cc.u32 _u12, %21, %23, _u12;\n\t"
        "addc.u32       _u13, 0,   0;\n\t"
        "mad.hi.cc.u32  _u12, %21, %22, _u12;\n\t"
        "madc.hi.u32    _u13, %21, %23, _u13;\n\t"
        /* Row i=6: a6 * a7 -> _u13.._u14 */
        "mad.lo.cc.u32  _u13, %22, %23, _u13;\n\t"
        "madc.hi.u32    _u14, %22, %23, 0;\n\t"
        /* Double strictly upper-triangular sum: _u1.._u14 <<= 1 -> _u1.._u15 */
        "add.cc.u32     _u1,  _u1,  _u1;\n\t"
        "addc.cc.u32    _u2,  _u2,  _u2;\n\t"
        "addc.cc.u32    _u3,  _u3,  _u3;\n\t"
        "addc.cc.u32    _u4,  _u4,  _u4;\n\t"
        "addc.cc.u32    _u5,  _u5,  _u5;\n\t"
        "addc.cc.u32    _u6,  _u6,  _u6;\n\t"
        "addc.cc.u32    _u7,  _u7,  _u7;\n\t"
        "addc.cc.u32    _u8,  _u8,  _u8;\n\t"
        "addc.cc.u32    _u9,  _u9,  _u9;\n\t"
        "addc.cc.u32    _u10, _u10, _u10;\n\t"
        "addc.cc.u32    _u11, _u11, _u11;\n\t"
        "addc.cc.u32    _u12, _u12, _u12;\n\t"
        "addc.cc.u32    _u13, _u13, _u13;\n\t"
        "addc.cc.u32    _u14, _u14, _u14;\n\t"
        "addc.u32       _u15, 0,    0;\n\t"
        /* Add 8 diagonal squares a[i]^2 */
        "mul.lo.u32     _u0,  %16, %16;\n\t"
        "mad.hi.cc.u32  _u1,  %16, %16, _u1;\n\t"
        "madc.lo.cc.u32 _u2,  %17, %17, _u2;\n\t"
        "madc.hi.cc.u32 _u3,  %17, %17, _u3;\n\t"
        "madc.lo.cc.u32 _u4,  %18, %18, _u4;\n\t"
        "madc.hi.cc.u32 _u5,  %18, %18, _u5;\n\t"
        "madc.lo.cc.u32 _u6,  %19, %19, _u6;\n\t"
        "madc.hi.cc.u32 _u7,  %19, %19, _u7;\n\t"
        "madc.lo.cc.u32 _u8,  %20, %20, _u8;\n\t"
        "madc.hi.cc.u32 _u9,  %20, %20, _u9;\n\t"
        "madc.lo.cc.u32 _u10, %21, %21, _u10;\n\t"
        "madc.hi.cc.u32 _u11, %21, %21, _u11;\n\t"
        "madc.lo.cc.u32 _u12, %22, %22, _u12;\n\t"
        "madc.hi.cc.u32 _u13, %22, %22, _u13;\n\t"
        "madc.lo.cc.u32 _u14, %23, %23, _u14;\n\t"
        "madc.hi.u32    _u15, %23, %23, _u15;\n\t"
        "mov.u32 %0,  _u0;  mov.u32 %1,  _u1;  mov.u32 %2,  _u2;  mov.u32 %3,  _u3;\n\t"
        "mov.u32 %4,  _u4;  mov.u32 %5,  _u5;  mov.u32 %6,  _u6;  mov.u32 %7,  _u7;\n\t"
        "mov.u32 %8,  _u8;  mov.u32 %9,  _u9;  mov.u32 %10, _u10; mov.u32 %11, _u11;\n\t"
        "mov.u32 %12, _u12; mov.u32 %13, _u13; mov.u32 %14, _u14; mov.u32 %15, _u15;\n\t"
        "}\n\t"
        : "=r"(u0), "=r"(u1), "=r"(u2), "=r"(u3),
          "=r"(u4), "=r"(u5), "=r"(u6), "=r"(u7),
          "=r"(u8), "=r"(u9), "=r"(u10), "=r"(u11),
          "=r"(u12), "=r"(u13), "=r"(u14), "=r"(u15)
        : "r"(a.d[0]), "r"(a.d[1]), "r"(a.d[2]), "r"(a.d[3]),
          "r"(a.d[4]), "r"(a.d[5]), "r"(a.d[6]), "r"(a.d[7])
    );
    return fe_reduce_512_tpl<DO_NORM>(u0, u1, u2, u3, u4, u5, u6, u7,
                                      u8, u9, u10, u11, u12, u13, u14, u15);
}

__device__ __forceinline__ Fe256 fe_sqr_dev(const Fe256 &a) {
    return fe_sqr_tpl<1>(a);
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 700)
/* 10-mul 128-bit squaring -> 256-bit (6 upper-tri + double + 4 diag) */
__device__ __forceinline__ void sqr128_sm61(
    uint32_t &u0, uint32_t &u1, uint32_t &u2, uint32_t &u3,
    uint32_t &u4, uint32_t &u5, uint32_t &u6, uint32_t &u7,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3
) {
    asm(
        "{\n\t"
        ".reg .u32 _u0,_u1,_u2,_u3,_u4,_u5,_u6,_u7;\n\t"
        "mul.lo.u32     _u1, %8,  %9;\n\t"
        "mul.lo.u32     _u2, %8,  %10;\n\t"
        "mul.lo.u32     _u3, %8,  %11;\n\t"
        "mad.hi.cc.u32  _u2, %8,  %9,  _u2;\n\t"
        "madc.hi.cc.u32 _u3, %8,  %10, _u3;\n\t"
        "madc.hi.u32    _u4, %8,  %11, 0;\n\t"
        "mad.lo.cc.u32  _u3, %9,  %10, _u3;\n\t"
        "madc.lo.cc.u32 _u4, %9,  %11, _u4;\n\t"
        "addc.u32       _u5, 0,   0;\n\t"
        "mad.hi.cc.u32  _u4, %9,  %10, _u4;\n\t"
        "madc.hi.u32    _u5, %9,  %11, _u5;\n\t"
        "mad.lo.cc.u32  _u5, %10, %11, _u5;\n\t"
        "madc.hi.u32    _u6, %10, %11, 0;\n\t"
        "add.cc.u32     _u1, _u1, _u1;\n\t"
        "addc.cc.u32    _u2, _u2, _u2;\n\t"
        "addc.cc.u32    _u3, _u3, _u3;\n\t"
        "addc.cc.u32    _u4, _u4, _u4;\n\t"
        "addc.cc.u32    _u5, _u5, _u5;\n\t"
        "addc.cc.u32    _u6, _u6, _u6;\n\t"
        "addc.u32       _u7, 0,   0;\n\t"
        "mul.lo.u32     _u0, %8,  %8;\n\t"
        "mad.hi.cc.u32  _u1, %8,  %8,  _u1;\n\t"
        "madc.lo.cc.u32 _u2, %9,  %9,  _u2;\n\t"
        "madc.hi.cc.u32 _u3, %9,  %9,  _u3;\n\t"
        "madc.lo.cc.u32 _u4, %10, %10, _u4;\n\t"
        "madc.hi.cc.u32 _u5, %10, %10, _u5;\n\t"
        "madc.lo.cc.u32 _u6, %11, %11, _u6;\n\t"
        "madc.hi.u32    _u7, %11, %11, _u7;\n\t"
        "mov.u32 %0, _u0; mov.u32 %1, _u1; mov.u32 %2, _u2; mov.u32 %3, _u3;\n\t"
        "mov.u32 %4, _u4; mov.u32 %5, _u5; mov.u32 %6, _u6; mov.u32 %7, _u7;\n\t"
        "}\n\t"
        : "=r"(u0), "=r"(u1), "=r"(u2), "=r"(u3), "=r"(u4), "=r"(u5), "=r"(u6), "=r"(u7)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3)
    );
}

/* Pascal sm_61 __forceinline__ 30-mul Subtractive Karatsuba squaring:
 * a^2 = a_L^2 + 2^256 a_H^2 + 2^128 (a_L^2 + a_H^2 - |a_H - a_L|^2)
 * ZERO sign bit, ZERO overflow carry bit, cuts 36->30 muls (-36 XMADs, -6 IADD3s) & shrinks L1I! */
__device__ __forceinline__ Fe256 fe_sqr_sm61_ni(Fe256 a) {
    uint32_t a0 = a.d[0], a1 = a.d[1], a2 = a.d[2], a3 = a.d[3];
    uint32_t a4 = a.d[4], a5 = a.d[5], a6 = a.d[6], a7 = a.d[7];
    uint32_t t0, t1, t2, t3, t4, t5, t6, t7;
    sqr128_sm61(t0, t1, t2, t3, t4, t5, t6, t7, a0, a1, a2, a3);

    uint32_t d0, d1, d2, d3;
    asm(
        "{\n\t"
        ".reg .u32 _d0,_d1,_d2,_d3,_br,_cf;\n\t"
        "sub.cc.u32  _d0, %8,  %4;\n\t"
        "subc.cc.u32 _d1, %9,  %5;\n\t"
        "subc.cc.u32 _d2, %10, %6;\n\t"
        "subc.cc.u32 _d3, %11, %7;\n\t"
        "subc.u32    _br, 0,   0;\n\t"
        "xor.b32     _d0, _d0, _br;\n\t"
        "xor.b32     _d1, _d1, _br;\n\t"
        "xor.b32     _d2, _d2, _br;\n\t"
        "xor.b32     _d3, _d3, _br;\n\t"
        "add.cc.u32  _cf, _br, 1;\n\t"
        "addc.cc.u32 %0,  _d0, 0;\n\t"
        "addc.cc.u32 %1,  _d1, 0;\n\t"
        "addc.cc.u32 %2,  _d2, 0;\n\t"
        "addc.u32    %3,  _d3, 0;\n\t"
        "}\n\t"
        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(a4), "r"(a5), "r"(a6), "r"(a7)
    );

    uint32_t t8, t9, t10, t11, t12, t13, t14, t15;
    sqr128_sm61(t8, t9, t10, t11, t12, t13, t14, t15, a4, a5, a6, a7);

    uint32_t p0, p1, p2, p3, p4, p5, p6, p7;
    sqr128_sm61(p0, p1, p2, p3, p4, p5, p6, p7, d0, d1, d2, d3);

    uint32_t m0, m1, m2, m3, m4, m5, m6, m7, m8;
    asm(
        "add.cc.u32  %0, %9,  %17;\n\taddc.cc.u32 %1, %10, %18;\n\taddc.cc.u32 %2, %11, %19;\n\taddc.cc.u32 %3, %12, %20;\n\t"
        "addc.cc.u32 %4, %13, %21;\n\taddc.cc.u32 %5, %14, %22;\n\taddc.cc.u32 %6, %15, %23;\n\taddc.cc.u32 %7, %16, %24;\n\t"
        "addc.u32    %8, 0,   0;\n\t"
        : "=r"(m0), "=r"(m1), "=r"(m2), "=r"(m3), "=r"(m4), "=r"(m5), "=r"(m6), "=r"(m7), "=r"(m8)
        : "r"(t0), "r"(t1), "r"(t2), "r"(t3), "r"(t4), "r"(t5), "r"(t6), "r"(t7),
          "r"(t8), "r"(t9), "r"(t10), "r"(t11), "r"(t12), "r"(t13), "r"(t14), "r"(t15)
    );
    asm(
        "sub.cc.u32  %0, %0, %9;\n\tsubc.cc.u32 %1, %1, %10;\n\tsubc.cc.u32 %2, %2, %11;\n\tsubc.cc.u32 %3, %3, %12;\n\t"
        "subc.cc.u32 %4, %4, %13;\n\tsubc.cc.u32 %5, %5, %14;\n\tsubc.cc.u32 %6, %6, %15;\n\tsubc.cc.u32 %7, %7, %16;\n\t"
        "subc.u32    %8, %8, 0;\n\t"
        : "+r"(m0), "+r"(m1), "+r"(m2), "+r"(m3), "+r"(m4), "+r"(m5), "+r"(m6), "+r"(m7), "+r"(m8)
        : "r"(p0), "r"(p1), "r"(p2), "r"(p3), "r"(p4), "r"(p5), "r"(p6), "r"(p7)
    );
    asm(
        "add.cc.u32  %0,  %0,  %12;\n\taddc.cc.u32 %1,  %1,  %13;\n\taddc.cc.u32 %2,  %2,  %14;\n\taddc.cc.u32 %3,  %3,  %15;\n\t"
        "addc.cc.u32 %4,  %4,  %16;\n\taddc.cc.u32 %5,  %5,  %17;\n\taddc.cc.u32 %6,  %6,  %18;\n\taddc.cc.u32 %7,  %7,  %19;\n\t"
        "addc.cc.u32 %8,  %8,  %20;\n\taddc.cc.u32 %9,  %9,  0;\n\taddc.cc.u32 %10, %10, 0;\n\taddc.u32 %11, %11, 0;\n\t"
        : "+r"(t4), "+r"(t5), "+r"(t6), "+r"(t7), "+r"(t8), "+r"(t9),
          "+r"(t10), "+r"(t11), "+r"(t12), "+r"(t13), "+r"(t14), "+r"(t15)
        : "r"(m0), "r"(m1), "r"(m2), "r"(m3), "r"(m4), "r"(m5), "r"(m6), "r"(m7), "r"(m8)
    );
    return fe_reduce_512_sm61(t0, t1, t2, t3, t4, t5, t6, t7,
                              t8, t9, t10, t11, t12, t13, t14, t15);
}
#endif

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
/* Turing+ sm_75 Row-Pair IMAD.WIDE.U32.X 36-mul squaring:
 * Horizontal row-pair upper-tri + fused 7-wide diagonal addc.cc.u64 chain (cuts ~35 insts & 14 temp regs vs diagonal EO!). */
__device__ __forceinline__ Fe256 fe_sqr_eo_sm75(const Fe256 &a) {
    uint32_t u0, u1, u2, u3, u4, u5, u6, u7, u8, u9, u10, u11, u12, u13, u14, u15;
    asm(
        "{\n\t"
        ".reg .u64 _e1,_e2,_e3,_e4,_e5,_e6, _o0,_o1,_o2,_o3,_o4,_o5,_o6, _p;\n\t"
        ".reg .u32 _e14, _dh0;\n\t"
        ".reg .u32 _el1,_eh1,_el2,_eh2,_el3,_eh3,_el4,_eh4,_el5,_eh5,_el6,_eh6;\n\t"
        ".reg .u32 _ol0,_oh0,_ol1,_oh1,_ol2,_oh2,_ol3,_oh3,_ol4,_oh4,_ol5,_oh5,_ol6,_oh6;\n\t"
        /* Even-sum upper-tri rows (12 wide muls) */
        KNG_RP_M0("_e1", "%16", "%18") KNG_RP_M0("_e2", "%16", "%20") KNG_RP_M0("_e3", "%16", "%22")
        KNG_RP_MACC("_e2", "%17", "%19") KNG_RP_MACCC("_e3", "%17", "%21") KNG_RP_MCINIT("_e4", "%17", "%23")
        KNG_RP_MACC("_e3", "%18", "%20") KNG_RP_MACCC("_e4", "%18", "%22") "addc.u64 _e5, 0, 0;\n\t"
        KNG_RP_MACC("_e4", "%19", "%21") KNG_RP_MACEND("_e5", "%19", "%23")
        KNG_RP_MACC("_e5", "%20", "%22") KNG_RP_MCINIT("_e6", "%21", "%23")
        /* Odd-sum upper-tri rows (16 wide muls) */
        KNG_RP_M0("_o0", "%16", "%17") KNG_RP_M0("_o1", "%16", "%19") KNG_RP_M0("_o2", "%16", "%21") KNG_RP_M0("_o3", "%16", "%23")
        KNG_RP_MACC("_o1", "%17", "%18") KNG_RP_MACCC("_o2", "%17", "%20") KNG_RP_MACCC("_o3", "%17", "%22") "addc.u64 _o4, 0, 0;\n\t"
        KNG_RP_MACC("_o2", "%18", "%19") KNG_RP_MACCC("_o3", "%18", "%21") KNG_RP_MACEND("_o4", "%18", "%23")
        KNG_RP_MACC("_o3", "%19", "%20") KNG_RP_MACCC("_o4", "%19", "%22") "addc.u64 _o5, 0, 0;\n\t"
        KNG_RP_MACC("_o4", "%20", "%21") KNG_RP_MACEND("_o5", "%20", "%23")
        KNG_RP_MACC("_o5", "%21", "%22") KNG_RP_MCINIT("_o6", "%22", "%23")
        /* Merge upper-tri E + O -> [1..14] and double -> [1..15] */
        "mov.b64 {_el1,_eh1},_e1; mov.b64 {_el2,_eh2},_e2; mov.b64 {_el3,_eh3},_e3;\n\t"
        "mov.b64 {_el4,_eh4},_e4; mov.b64 {_el5,_eh5},_e5; mov.b64 {_el6,_eh6},_e6;\n\t"
        "mov.b64 {_ol0,_oh0},_o0; mov.b64 {_ol1,_oh1},_o1; mov.b64 {_ol2,_oh2},_o2; mov.b64 {_ol3,_oh3},_o3;\n\t"
        "mov.b64 {_ol4,_oh4},_o4; mov.b64 {_ol5,_oh5},_o5; mov.b64 {_ol6,_oh6},_o6;\n\t"
        "add.cc.u32  _el1, _el1, _oh0;\n\taddc.cc.u32 _eh1, _eh1, _ol1;\n\t"
        "addc.cc.u32 _el2, _el2, _oh1;\n\taddc.cc.u32 _eh2, _eh2, _ol2;\n\t"
        "addc.cc.u32 _el3, _el3, _oh2;\n\taddc.cc.u32 _eh3, _eh3, _ol3;\n\t"
        "addc.cc.u32 _el4, _el4, _oh3;\n\taddc.cc.u32 _eh4, _eh4, _ol4;\n\t"
        "addc.cc.u32 _el5, _el5, _oh4;\n\taddc.cc.u32 _eh5, _eh5, _ol5;\n\t"
        "addc.cc.u32 _el6, _el6, _oh5;\n\taddc.cc.u32 _eh6, _eh6, _ol6;\n\t"
        "addc.u32    _e14, _oh6, 0;\n\t"
        "add.cc.u32  %1,  _ol0, _ol0;\n\taddc.cc.u32 %2,  _el1, _el1;\n\taddc.cc.u32 %3,  _eh1, _eh1;\n\t"
        "addc.cc.u32 %4,  _el2, _el2;\n\taddc.cc.u32 %5,  _eh2, _eh2;\n\taddc.cc.u32 %6,  _el3, _el3;\n\t"
        "addc.cc.u32 %7,  _eh3, _eh3;\n\taddc.cc.u32 %8,  _el4, _el4;\n\taddc.cc.u32 %9,  _eh4, _eh4;\n\t"
        "addc.cc.u32 %10, _el5, _el5;\n\taddc.cc.u32 %11, _eh5, _eh5;\n\taddc.cc.u32 %12, _el6, _el6;\n\t"
        "addc.cc.u32 %13, _eh6, _eh6;\n\taddc.cc.u32 %14, _e14, _e14;\n\taddc.u32    %15, 0,    0;\n\t"
        /* Fused 8 diagonal wide squares via IMAD.WIDE.U32.X! */
        "mov.b64 _o0, {%2, %3};  mov.b64 _o1, {%4, %5};   mov.b64 _o2, {%6, %7};   mov.b64 _o3, {%8, %9};\n\t"
        "mov.b64 _o4, {%10,%11}; mov.b64 _o5, {%12,%13};  mov.b64 _o6, {%14,%15};\n\t"
        "mul.wide.u32 _p, %16, %16;\n\tmov.b64 {%0, _dh0}, _p;\n\t"
        "add.cc.u32 %1, %1, _dh0;\n\t"
        KNG_RP_MACCC("_o0", "%17", "%17")
        KNG_RP_MACCC("_o1", "%18", "%18")
        KNG_RP_MACCC("_o2", "%19", "%19")
        KNG_RP_MACCC("_o3", "%20", "%20")
        KNG_RP_MACCC("_o4", "%21", "%21")
        KNG_RP_MACCC("_o5", "%22", "%22")
        KNG_RP_MACEND("_o6", "%23", "%23")
        "mov.b64 {%2, %3},  _o0; mov.b64 {%4, %5},  _o1; mov.b64 {%6, %7},  _o2; mov.b64 {%8, %9}, _o3;\n\t"
        "mov.b64 {%10,%11}, _o4; mov.b64 {%12,%13}, _o5; mov.b64 {%14,%15}, _o6;\n\t"
        "}\n\t"
        : "=r"(u0), "=r"(u1), "=r"(u2), "=r"(u3),
          "=r"(u4), "=r"(u5), "=r"(u6), "=r"(u7),
          "=r"(u8), "=r"(u9), "=r"(u10), "=r"(u11),
          "=r"(u12), "=r"(u13), "=r"(u14), "=r"(u15)
        : "r"(a.d[0]), "r"(a.d[1]), "r"(a.d[2]), "r"(a.d[3]),
          "r"(a.d[4]), "r"(a.d[5]), "r"(a.d[6]), "r"(a.d[7])
    );
    return fe_reduce_512_tpl<0>(u0, u1, u2, u3, u4, u5, u6, u7,
                                u8, u9, u10, u11, u12, u13, u14, u15);
}
#endif

__device__ __forceinline__ Fe256 fe_sqr_walk(const Fe256 &a) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 700)
    return fe_sqr_sm61_ni(a);
#elif KNG_USE_BLACKWELL_KARATSUBA_ARCH && KNG_BLACKWELL_KARATSUBA_SQR
    return fe_sqr_karatsuba1_sm100(a);
#elif defined(__CUDA_ARCH__)
    return fe_sqr_eo_sm75(a);
#else
    return fe_sqr_tpl<0>(a);
#endif
}

__device__ __forceinline__ Fe256 fe_sqr_walk_m2(const Fe256 &a) {
    return fe_sqr_walk(a);
}

/* 4-Lane SIMT Lockstep Bernstein-Yang SafeGCD30 (lane 0=f, 1=g, 2=d, 3=e).
 * 750 divsteps (25 batches x 30) guarantees exact convergence for all 256-bit a mod p.
 * Kept __noinline__ so k_walk_batch register count stays minimal (0 B spills). */
#define KNG_P_INV30 0x12253531u

__device__ __forceinline__ void safegcd_divsteps30_dev(
    int32_t &delta, uint32_t f0, uint32_t g0,
    int32_t &u, int32_t &v, int32_t &q, int32_t &r
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    /* Blackwell sm_120 dual-predicate PTX divsteps30:
     * setp.gt.and.s32 emits 1 ISETP setting both _pswap=(delta>0 && g_odd) and _padd=(delta<=0 && g_odd),
     * cutting divsteps30 from ~28.6 insts/step (nvcc mask/neg/SEL blowup) to 20 insts/step (-30%!). */
#define KNG_DIVSTEP_SM120 \
    "and.b32 _t, _g, 1;\n\t" \
    "setp.ne.u32 _podd, _t, 0;\n\t" \
    "setp.gt.and.s32 _pswap|_padd, _d, 0, _podd;\n\t" \
    "@_pswap neg.s32 _d, _d;\n\t" \
    "add.s32 _d, _d, 1;\n\t" \
    "@_pswap mov.u32 _t, _f;\n\t" \
    "@_pswap mov.u32 _f, _g;\n\t" \
    "@_pswap sub.u32 _g, _g, _t;\n\t" \
    "@_padd  add.u32 _g, _g, _f;\n\t" \
    "shr.u32 _g, _g, 1;\n\t" \
    "@_pswap mov.u32 _t, _u;\n\t" \
    "@_pswap mov.u32 _u, _q;\n\t" \
    "@_pswap sub.u32 _q, _q, _t;\n\t" \
    "@_padd  add.u32 _q, _q, _u;\n\t" \
    "add.u32 _u, _u, _u;\n\t" \
    "@_pswap mov.u32 _t, _v;\n\t" \
    "@_pswap mov.u32 _v, _r;\n\t" \
    "@_pswap sub.u32 _r, _r, _t;\n\t" \
    "@_padd  add.u32 _r, _r, _v;\n\t" \
    "add.u32 _v, _v, _v;\n\t"
#define KNG_DIVSTEP5_SM120 \
    KNG_DIVSTEP_SM120 KNG_DIVSTEP_SM120 KNG_DIVSTEP_SM120 KNG_DIVSTEP_SM120 KNG_DIVSTEP_SM120

    int32_t d_val = delta;
    uint32_t uu, vv, qq, rr;
    asm(
        "{\n\t"
        ".reg .s32 _d;\n\t"
        ".reg .u32 _f, _g, _u, _v, _q, _r, _t;\n\t"
        ".reg .pred _podd, _pswap, _padd;\n\t"
        "mov.s32 _d, %0;\n\t"
        "mov.u32 _f, %5;\n\t"
        "mov.u32 _g, %6;\n\t"
        "mov.u32 _u, 1; mov.u32 _v, 0; mov.u32 _q, 0; mov.u32 _r, 1;\n\t"
        KNG_DIVSTEP5_SM120 KNG_DIVSTEP5_SM120 KNG_DIVSTEP5_SM120
        KNG_DIVSTEP5_SM120 KNG_DIVSTEP5_SM120 KNG_DIVSTEP5_SM120
        "mov.s32 %0, _d;\n\t"
        "mov.u32 %1, _u; mov.u32 %2, _v; mov.u32 %3, _q; mov.u32 %4, _r;\n\t"
        "}\n\t"
        : "+r"(d_val), "=r"(uu), "=r"(vv), "=r"(qq), "=r"(rr)
        : "r"(f0), "r"(g0)
    );
#undef KNG_DIVSTEP5_SM120
#undef KNG_DIVSTEP_SM120
    delta = d_val;
    u = (int32_t)uu; v = (int32_t)vv; q = (int32_t)qq; r = (int32_t)rr;
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    uint32_t uu = 1u, vv = 0u, qq = 0u, rr = 1u;
    #pragma unroll
    for (int s = 0; s < 30; ++s) {
        uint32_t g_odd = g0 & 1u;
        uint32_t mask  = 0u - g_odd;
        bool     swap  = (g_odd != 0u) && (delta > 0);
        delta = swap ? (1 - delta) : (1 + delta);
        uint32_t nf  = swap ? g0 : f0;
        uint32_t f_m = f0 & mask;
        uint32_t u_m = uu & mask;
        uint32_t v_m = vv & mask;
        g0 = (swap ? (g0 - f_m) : (g0 + f_m)) >> 1u;
        f0 = nf;
        uint32_t nu = (swap ? qq : uu) << 1u;
        uint32_t nv = (swap ? rr : vv) << 1u;
        qq = swap ? (qq - u_m) : (qq + u_m);
        rr = swap ? (rr - v_m) : (rr + v_m);
        uu = nu;
        vv = nv;
    }
    u = (int32_t)uu; v = (int32_t)vv; q = (int32_t)qq; r = (int32_t)rr;
#else
    u = 1; v = 0; q = 0; r = 1;
    uint32_t rem = 30u;
    while (rem > 0u) {
        if ((g0 & 1u) == 0u) {
            uint32_t tz = (g0 == 0u) ? rem : (uint32_t)(__ffs((int)g0) - 1);
            if (tz > rem) tz = rem;
            g0 >>= tz;
            delta += (int32_t)tz;
            u = (int32_t)((uint32_t)u << tz);
            v = (int32_t)((uint32_t)v << tz);
            rem -= tz;
            if (rem == 0u) break;
        }
        if (delta > 0) {
            delta = 1 - delta;
            uint32_t old_f = f0;
            f0 = g0;
            g0 = (g0 - old_f) >> 1;
            int32_t tu = u, tv = v;
            u = (int32_t)((uint32_t)q << 1);
            v = (int32_t)((uint32_t)r << 1);
            q -= tu;
            r -= tv;
        } else {
            delta += 1;
            g0 = (g0 + f0) >> 1;
            q += u;
            r += v;
            u = (int32_t)((uint32_t)u << 1);
            v = (int32_t)((uint32_t)v << 1);
        }
        rem--;
    }
#endif
}

/* Pass Fe256 by value into __noinline__ helper so hot-path register variables never take a local stack frame! */
__device__ __noinline__ Fe256 fe_inv_sg30_4L(Fe256 a_in, uint32_t lane) {
    const int32_t P30[9] = {
        0x3FFFFC2F, 0x3FFFFFFB, 0x3FFFFFFF, 0x3FFFFFFF,
        0x3FFFFFFF, 0x3FFFFFFF, 0x3FFFFFFF, 0x3FFFFFFF, 0xFFFF
    };
    Fe256 a = a_in;
    if (lane == 0u) fe_norm_inplace(a);
    int is_z = __shfl_sync(0xFFFFFFFFu, (lane == 0u) ? (int)fe_is_zero_dev(a) : 0, 0);
    if (is_z) return fe_zero_dev();

    uint32_t ad[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        ad[i] = __shfl_sync(0xFFFFFFFFu, (lane == 0u) ? a.d[i] : 0u, 0);
    }

    int32_t x[9];
    if (lane == 0u) {
        #pragma unroll
        for (int i = 0; i < 9; ++i) x[i] = P30[i];
    } else if (lane == 1u) {
        x[0] = (int32_t)(ad[0] & 0x3FFFFFFFu);
        x[1] = (int32_t)(((ad[0] >> 30) | (ad[1] << 2)) & 0x3FFFFFFFu);
        x[2] = (int32_t)(((ad[1] >> 28) | (ad[2] << 4)) & 0x3FFFFFFFu);
        x[3] = (int32_t)(((ad[2] >> 26) | (ad[3] << 6)) & 0x3FFFFFFFu);
        x[4] = (int32_t)(((ad[3] >> 24) | (ad[4] << 8)) & 0x3FFFFFFFu);
        x[5] = (int32_t)(((ad[4] >> 22) | (ad[5] << 10)) & 0x3FFFFFFFu);
        x[6] = (int32_t)(((ad[5] >> 20) | (ad[6] << 12)) & 0x3FFFFFFFu);
        x[7] = (int32_t)(((ad[6] >> 18) | (ad[7] << 14)) & 0x3FFFFFFFu);
        x[8] = (int32_t)(ad[7] >> 16);
    } else if (lane == 2u) {
        #pragma unroll
        for (int i = 0; i < 9; ++i) x[i] = 0;
    } else {
        x[0] = 1;
        #pragma unroll
        for (int i = 1; i < 9; ++i) x[i] = 0;
    }

    int32_t delta = 1;
    const int is_de = (lane >= 2u) ? 1 : 0;
    #pragma unroll 1
    for (int batch = 0; batch < 25; ++batch) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
        if (batch >= 18) {
            int g_zero = (lane == 1u)
                ? ((x[0] | x[1] | x[2] | x[3] | x[4] | x[5] | x[6] | x[7] | x[8]) == 0)
                : 0;
            if (__shfl_sync(0xFFFFFFFFu, g_zero, 1)) break;
        }
        uint32_t f0 = (uint32_t)__shfl_sync(0xFFFFFFFFu, x[0], 0);
        uint32_t g0 = (uint32_t)__shfl_sync(0xFFFFFFFFu, x[0], 1);
        int32_t u = 0, v = 0, q = 0, r = 0;
        safegcd_divsteps30_dev(delta, f0, g0, u, v, q, r);
#else
        int g_zero = (lane == 1u)
            ? ((x[0] | x[1] | x[2] | x[3] | x[4] | x[5] | x[6] | x[7] | x[8]) == 0)
            : 0;
        if (__shfl_sync(0xFFFFFFFFu, g_zero, 1)) break;

        uint32_t f0 = (uint32_t)__shfl_sync(0xFFFFFFFFu, x[0], 0);
        uint32_t g0 = (uint32_t)__shfl_sync(0xFFFFFFFFu, x[0], 1);
        int32_t u = 0, v = 0, q = 0, r = 0;
        if (lane == 0u) safegcd_divsteps30_dev(delta, f0, g0, u, v, q, r);
        u = __shfl_sync(0xFFFFFFFFu, u, 0);
        v = __shfl_sync(0xFFFFFFFFu, v, 0);
        q = __shfl_sync(0xFFFFFFFFu, q, 0);
        r = __shfl_sync(0xFFFFFFFFu, r, 0);
#endif

        int32_t c0 = (lane & 1u) ? q : u;
        int32_t c1 = (lane & 1u) ? r : v;
        int32_t ca = (lane & 1u) ? c1 : c0;
        int32_t cb = (lane & 1u) ? c0 : c1;

        int32_t peer[9];
        #pragma unroll
        for (int i = 0; i < 9; ++i) peer[i] = __shfl_xor_sync(0xFFFFFFFFu, x[i], 1);

        int32_t lo[9], hi[9];
        #pragma unroll
        for (int i = 0; i < 9; ++i) {
            int64_t p = (int64_t)ca * x[i] + (int64_t)cb * peer[i];
            lo[i] = (int32_t)p & 0x3FFFFFFF;
            hi[i] = (int32_t)(p >> 30);
        }
        /* Zero-sub_p hi[8]-signed fused single-chain /2^30 update:
         * Picks m in (-2^30, 2^30) directly from lo[0] and hi[8]>=0 (both ready before any carry!),
         * preserving |d|,|e| < (1 + 1/32768)*p across all 25 batches with ZERO per-batch sub_p fixup! */
        int32_t m_raw = (int32_t)(((uint32_t)lo[0] * KNG_P_INV30) & 0x3FFFFFFFu);
        int32_t m = is_de ? ((hi[8] >= 0 && m_raw != 0) ? (m_raw - (1 << 30)) : m_raw) : 0;
        int64_t acc1 = (((int64_t)lo[0] - (int64_t)m * 977) >> 30)
                     + (int64_t)(lo[1] + hi[0]) - (int64_t)m * 4;
        x[0] = (int32_t)acc1 & 0x3FFFFFFF;
        int32_t c = (int32_t)(acc1 >> 30);
        {
            int64_t s2 = (int64_t)(lo[2] + hi[1]) + (int64_t)c;
            x[1] = (int32_t)s2 & 0x3FFFFFFF;
            c = (int32_t)(s2 >> 30);
        }
        #pragma unroll
        for (int i = 3; i < 8; ++i) {
            int32_t s = (lo[i] + hi[i - 1]) + c;
            x[i - 1] = s & 0x3FFFFFFF;
            c = s >> 30;
        }
        int64_t acc8 = (int64_t)(lo[8] + hi[7]) + (int64_t)c + ((int64_t)m << 16);
        x[7] = (int32_t)acc8 & 0x3FFFFFFF;
        x[8] = (int32_t)(acc8 >> 30) + hi[8];
    }

    int32_t f8 = __shfl_sync(0xFFFFFFFFu, x[8], 0);
    Fe256 out = fe_zero_dev();
    if (lane == 2u) {
        if (f8 < 0) {
            int64_t acc = 0;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                acc -= x[i];
                x[i] = (int32_t)(acc & 0x3FFFFFFF);
                acc >>= 30;
            }
            x[8] = (int32_t)(acc - x[8]);
        }
        while (x[8] < 0) {
            int64_t acc = 0;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                acc += (int64_t)x[i] + P30[i];
                x[i] = (int32_t)(acc & 0x3FFFFFFF);
                acc >>= 30;
            }
            x[8] = (int32_t)(acc + x[8] + P30[8]);
        }
        if (x[8] >= 0x10000) {
            int64_t acc = 0;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                acc += (int64_t)x[i] - P30[i];
                x[i] = (int32_t)(acc & 0x3FFFFFFF);
                acc >>= 30;
            }
            x[8] = (int32_t)(acc + x[8] - P30[8]);
        }
        out.d[0] = (uint32_t)x[0] | ((uint32_t)x[1] << 30);
        out.d[1] = ((uint32_t)x[1] >> 2)  | ((uint32_t)x[2] << 28);
        out.d[2] = ((uint32_t)x[2] >> 4)  | ((uint32_t)x[3] << 26);
        out.d[3] = ((uint32_t)x[3] >> 6)  | ((uint32_t)x[4] << 24);
        out.d[4] = ((uint32_t)x[4] >> 8)  | ((uint32_t)x[5] << 22);
        out.d[5] = ((uint32_t)x[5] >> 10) | ((uint32_t)x[6] << 20);
        out.d[6] = ((uint32_t)x[6] >> 12) | ((uint32_t)x[7] << 18);
        out.d[7] = ((uint32_t)x[7] >> 14) | ((uint32_t)x[8] << 16);
        fe_norm_inplace(out);
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        out.d[i] = __shfl_sync(0xFFFFFFFFu, out.d[i], 2);
    }
    return out;
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 610)
/* sm_61..sm_120 8-way warp-parallel 4-lane SafeGCD30 (in-place SMEM I/O -> 0 B ABI stack frame!):
 * All 32 warp lanes execute 8 independent 4-lane inversions simultaneously (lane_grp = lane>>2, gl = lane&3).
 * Loads root directly from s_roots[root_idx] on gl==0 and stores inverse on gl==2 (eliminates 32B Fe256 ABI spills). */
__device__ __noinline__ void fe_inv_sg30_4L_8way_smem(
    Fe256 *s_roots, uint32_t root_idx, uint32_t num_roots, uint32_t lane
) {
    const int32_t P30[9] = {
        0x3FFFFC2F, 0x3FFFFFFB, 0x3FFFFFFF, 0x3FFFFFFF,
        0x3FFFFFFF, 0x3FFFFFFF, 0x3FFFFFFF, 0x3FFFFFFF, 0xFFFF
    };
    const uint32_t base = lane & ~3u;
    const uint32_t gl   = lane & 3u;
    Fe256 a = (gl == 0u && root_idx < num_roots) ? s_roots[root_idx] : fe_one_dev();
    int z_flag = 0;
    if (gl == 0u) {
        fe_norm_inplace(a);
        z_flag = (int)fe_is_zero_dev(a);
        if (z_flag) a = fe_one_dev();
    }
    int is_z = __shfl_sync(0xFFFFFFFFu, z_flag, (int)base);

    uint32_t ad[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        ad[i] = __shfl_sync(0xFFFFFFFFu, (gl == 0u) ? a.d[i] : 0u, (int)base);
    }

    int32_t x[9];
    if (gl == 0u) {
        #pragma unroll
        for (int i = 0; i < 9; ++i) x[i] = P30[i];
    } else if (gl == 1u) {
        x[0] = (int32_t)(ad[0] & 0x3FFFFFFFu);
        x[1] = (int32_t)(((ad[0] >> 30) | (ad[1] << 2)) & 0x3FFFFFFFu);
        x[2] = (int32_t)(((ad[1] >> 28) | (ad[2] << 4)) & 0x3FFFFFFFu);
        x[3] = (int32_t)(((ad[2] >> 26) | (ad[3] << 6)) & 0x3FFFFFFFu);
        x[4] = (int32_t)(((ad[3] >> 24) | (ad[4] << 8)) & 0x3FFFFFFFu);
        x[5] = (int32_t)(((ad[4] >> 22) | (ad[5] << 10)) & 0x3FFFFFFFu);
        x[6] = (int32_t)(((ad[5] >> 20) | (ad[6] << 12)) & 0x3FFFFFFFu);
        x[7] = (int32_t)(((ad[6] >> 18) | (ad[7] << 14)) & 0x3FFFFFFFu);
        x[8] = (int32_t)(ad[7] >> 16);
    } else if (gl == 2u) {
        #pragma unroll
        for (int i = 0; i < 9; ++i) x[i] = 0;
    } else {
        x[0] = 1;
        #pragma unroll
        for (int i = 1; i < 9; ++i) x[i] = 0;
    }

    /* Period-3 public-sign + a0-only 1-column 32-bit marker-packed SafeGCD30 (2 x 15 inner steps):
     * Lean-proved convergence bound for 256-bit odd modulus: ceil((188*256+1)/71) = 678 steps <= 23 batches.
     * Eliminates per-step (u,v,q,r) tracking, Wave-1 predicate stall, and cb warp-shuffle (10.33 SASS/step vs 19). */
    int32_t delta = 0;
    const int is_de = (gl >= 2u) ? 1 : 0;
    #pragma unroll 1
    for (int batch = 0; batch < 23; ++batch) {
        if (batch >= 17) {
            int g_zero = (gl == 1u)
                ? ((x[0] | x[1] | x[2] | x[3] | x[4] | x[5] | x[6] | x[7] | x[8]) == 0)
                : 1;
            if (__all_sync(0xFFFFFFFFu, g_zero)) break;
        }
        uint32_t f0 = (uint32_t)__shfl_sync(0xFFFFFFFFu, x[0], (int)base);
        uint32_t g0 = (uint32_t)__shfl_sync(0xFFFFFFFFu, x[0], (int)(base | 1u));
#define KNG_P3A_S0 \
    "and.b32 _t, _b, 1;\n\t" \
    "shr.s32 _b0, _b, 1;\n\t" \
    "neg.s32 _cn, _c;\n\t" \
    "setp.ne.u32 _podd, _t, 0;\n\t" \
    "setp.ne.and.u32 _pswap, _t, 0, _pcge;\n\t" \
    "sub.s32 _b1, _b0, _a0;\n\t" \
    "selp.s32 _a0, _b0, _a0, _pswap;\n\t" \
    "selp.s32 _b, _b1, _b0, _podd;\n\t" \
    "selp.s32 _c, _cn, _c, _pswap;\n\t" \
    "setp.ge.s32 _pcge, _c, 0;\n\t"
#define KNG_P3A_S1 \
    "and.b32 _t, _b, 1;\n\t" \
    "shr.s32 _b0, _b, 1;\n\t" \
    "add.s32 _ck, _c, 1;\n\t" \
    "setp.ne.u32 _podd, _t, 0;\n\t" \
    "setp.ne.and.u32 _pswap, _t, 0, _pcge;\n\t" \
    "sub.s32 _b1, _b0, _a0;\n\t" \
    "selp.s32 _a0, _b0, _a0, _pswap;\n\t" \
    "selp.s32 _b, _b1, _b0, _podd;\n\t" \
    "selp.s32 _c, _cn, _ck, _pswap;\n\t" \
    "setp.ge.s32 _pcge, _c, 0;\n\t"
#define KNG_P3A_S2 \
    "and.b32 _t, _b, 1;\n\t" \
    "shr.s32 _b0, _b, 1;\n\t" \
    "neg.s32 _cn, _c;\n\t" \
    "add.s32 _ck, _c, 1;\n\t" \
    "setp.ne.u32 _podd, _t, 0;\n\t" \
    "setp.ne.and.u32 _pswap, _t, 0, _pcge;\n\t" \
    "add.s32 _b1, _b0, _a0;\n\t" \
    "add.s32 _b1, _b1, 1;\n\t" \
    "selp.s32 _a0, _b0, _a0, _pswap;\n\t" \
    "selp.s32 _b, _b1, _b0, _podd;\n\t" \
    "selp.s32 _c, _cn, _ck, _pswap;\n\t" \
    "setp.ge.s32 _pcge, _c, 0;\n\t"
#define KNG_P3A_T3  KNG_P3A_S0 KNG_P3A_S1 KNG_P3A_S2
#define KNG_P3A_T15 KNG_P3A_T3 KNG_P3A_T3 KNG_P3A_T3 KNG_P3A_T3 KNG_P3A_T3
        const uint32_t f_lo = f0 & 0x7FFFu;
        const uint32_t g_lo = g0 & 0x7FFFu;
        const int32_t  f_hi = (int32_t)(f0 >> 15);
        const int32_t  g_hi = (int32_t)(g0 >> 15);
        int32_t c_val = delta;
        int32_t A0_1, B1;
        const int32_t a0_in1 = (int32_t)(f_lo >> 1);
        asm(
            "{\n\t"
            ".reg .s32 _c, _cn, _ck, _a0, _b, _b0, _b1;\n\t"
            ".reg .u32 _t;\n\t"
            ".reg .pred _pcge, _podd, _pswap;\n\t"
            "mov.s32 _c, %0;\n\tmov.s32 _a0, %3;\n\tor.b32 _b, %4, 0x80000000;\n\t"
            "setp.ge.s32 _pcge, _c, 0;\n\t"
            KNG_P3A_T15
            "mov.s32 %0, _c;\n\tmov.s32 %1, _a0;\n\tmov.s32 %2, _b;\n\t"
            "}\n\t"
            : "+r"(c_val), "=r"(A0_1), "=r"(B1)
            : "r"(a0_in1), "r"(g_lo)
        );
        const int32_t A1 = (int32_t)(((uint32_t)A0_1 << 1) | 1u);
        const int32_t f1 = (int32_t)(int16_t)A1;
        const int32_t g1 = (int32_t)(int16_t)B1;
        const int32_t v1 = -(A1 >> 16) - ((A1 >> 15) & 1);
        const int32_t r1 = -(B1 >> 16) - ((B1 >> 15) & 1);
        uint32_t w1 = (3u * f_lo) ^ 2u;
        w1 *= (2u - f_lo * w1);
        w1 *= (2u - f_lo * w1);
        const int32_t u1 = ((int32_t)(((uint32_t)((f1 << 15) - v1 * (int32_t)g_lo)) * w1) << 15) >> 15;
        const int32_t q1 = ((int32_t)(((uint32_t)((g1 << 15) - r1 * (int32_t)g_lo)) * w1) << 15) >> 15;
        const uint32_t f2_lo = (uint32_t)(f1 + u1 * f_hi + v1 * g_hi) & 0x7FFFu;
        const uint32_t g2_lo = (uint32_t)(g1 + q1 * f_hi + r1 * g_hi) & 0x7FFFu;
        int32_t A0_2, B2;
        const int32_t a0_in2 = (int32_t)(f2_lo >> 1);
        asm(
            "{\n\t"
            ".reg .s32 _c, _cn, _ck, _a0, _b, _b0, _b1;\n\t"
            ".reg .u32 _t;\n\t"
            ".reg .pred _pcge, _podd, _pswap;\n\t"
            "mov.s32 _c, %0;\n\tmov.s32 _a0, %3;\n\tor.b32 _b, %4, 0x80000000;\n\t"
            "setp.ge.s32 _pcge, _c, 0;\n\t"
            KNG_P3A_T15
            "mov.s32 %0, _c;\n\tmov.s32 %1, _a0;\n\tmov.s32 %2, _b;\n\t"
            "}\n\t"
            : "+r"(c_val), "=r"(A0_2), "=r"(B2)
            : "r"(a0_in2), "r"(g2_lo)
        );
#undef KNG_P3A_T15
#undef KNG_P3A_T3
#undef KNG_P3A_S2
#undef KNG_P3A_S1
#undef KNG_P3A_S0
        delta = c_val;
        uint32_t w2 = (3u * f2_lo) ^ 2u;
        w2 *= (2u - f2_lo * w2);
        w2 *= (2u - f2_lo * w2);
        const int32_t A2   = (int32_t)(((uint32_t)A0_2 << 1) | 1u);
        const int32_t R2   = (gl & 1u) ? B2 : A2;
        const int32_t t2   = (int32_t)(int16_t)R2;
        const int32_t m2   = -(R2 >> 16) - ((R2 >> 15) & 1);
        const int32_t k2   = ((int32_t)(((uint32_t)((t2 << 15) - m2 * (int32_t)g2_lo)) * w2) << 15) >> 15;
        const int32_t row0 = k2 * u1 + m2 * q1;
        const int32_t row1 = k2 * v1 + m2 * r1;
        int32_t ca = (gl & 1u) ? row1 : row0;
        int32_t cb = (gl & 1u) ? row0 : row1;

        int32_t peer[9];
        #pragma unroll
        for (int i = 0; i < 9; ++i) peer[i] = __shfl_xor_sync(0xFFFFFFFFu, x[i], 1);

        int32_t lo[9], hi[9];
        #pragma unroll
        for (int i = 0; i < 9; ++i) {
            int64_t p = (int64_t)ca * x[i] + (int64_t)cb * peer[i];
            lo[i] = (int32_t)p & 0x3FFFFFFF;
            hi[i] = (int32_t)(p >> 30);
        }
        /* Zero-sub_p hi[8]-signed fused single-chain /2^30 update:
         * Picks m in (-2^30, 2^30) directly from lo[0] and hi[8]>=0 (both ready before any carry!),
         * preserving |d|,|e| < (1 + 1/32768)*p across all 25 batches with ZERO per-batch sub_p fixup! */
        int32_t m_raw = (int32_t)(((uint32_t)lo[0] * KNG_P_INV30) & 0x3FFFFFFFu);
        int32_t m = is_de ? ((hi[8] >= 0 && m_raw != 0) ? (m_raw - (1 << 30)) : m_raw) : 0;
        int64_t acc1 = (((int64_t)lo[0] - (int64_t)m * 977) >> 30)
                     + (int64_t)(lo[1] + hi[0]) - (int64_t)m * 4;
        x[0] = (int32_t)acc1 & 0x3FFFFFFF;
        int32_t c = (int32_t)(acc1 >> 30);
        {
            int64_t s2 = (int64_t)(lo[2] + hi[1]) + (int64_t)c;
            x[1] = (int32_t)s2 & 0x3FFFFFFF;
            c = (int32_t)(s2 >> 30);
        }
        #pragma unroll
        for (int i = 3; i < 8; ++i) {
            int32_t s = (lo[i] + hi[i - 1]) + c;
            x[i - 1] = s & 0x3FFFFFFF;
            c = s >> 30;
        }
        int64_t acc8 = (int64_t)(lo[8] + hi[7]) + (int64_t)c + ((int64_t)m << 16);
        x[7] = (int32_t)acc8 & 0x3FFFFFFF;
        x[8] = (int32_t)(acc8 >> 30) + hi[8];
    }

    int32_t f8 = __shfl_sync(0xFFFFFFFFu, x[8], (int)base);
    Fe256 out = fe_zero_dev();
    if (gl == 2u && !is_z) {
        if (f8 < 0) {
            int64_t acc = 0;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                acc -= x[i];
                x[i] = (int32_t)(acc & 0x3FFFFFFF);
                acc >>= 30;
            }
            x[8] = (int32_t)(acc - x[8]);
        }
        while (x[8] < 0) {
            int64_t acc = 0;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                acc += (int64_t)x[i] + P30[i];
                x[i] = (int32_t)(acc & 0x3FFFFFFF);
                acc >>= 30;
            }
            x[8] = (int32_t)(acc + x[8] + P30[8]);
        }
        if (x[8] >= 0x10000) {
            int64_t acc = 0;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                acc += (int64_t)x[i] - P30[i];
                x[i] = (int32_t)(acc & 0x3FFFFFFF);
                acc >>= 30;
            }
            x[8] = (int32_t)(acc + x[8] - P30[8]);
        }
        out.d[0] = (uint32_t)x[0] | ((uint32_t)x[1] << 30);
        out.d[1] = ((uint32_t)x[1] >> 2)  | ((uint32_t)x[2] << 28);
        out.d[2] = ((uint32_t)x[2] >> 4)  | ((uint32_t)x[3] << 26);
        out.d[3] = ((uint32_t)x[3] >> 6)  | ((uint32_t)x[4] << 24);
        out.d[4] = ((uint32_t)x[4] >> 8)  | ((uint32_t)x[5] << 22);
        out.d[5] = ((uint32_t)x[5] >> 10) | ((uint32_t)x[6] << 20);
        out.d[6] = ((uint32_t)x[6] >> 12) | ((uint32_t)x[7] << 18);
        out.d[7] = ((uint32_t)x[7] >> 14) | ((uint32_t)x[8] << 16);
        fe_norm_inplace(out);
    }
    if (gl == 2u && root_idx < num_roots) {
        s_roots[root_idx] = out;
    }
}
#endif

/* ==================== Warp Butterfly + 1-Root Block Batch Inversion ==================== */

__device__ __forceinline__ Fe256 fe_shfl_xor(const Fe256 &v, int mask) {
    Fe256 r;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        r.d[i] = __shfl_xor_sync(0xFFFFFFFFu, v.d[i], mask);
    }
    return r;
}

__device__ __forceinline__ Fe256 fe_shfl_idx(const Fe256 &v, int src_lane) {
    Fe256 r;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        r.d[i] = __shfl_sync(0xFFFFFFFFu, v.d[i], src_lane);
    }
    return r;
}

template <uint32_t BLOCK_THREADS>
__device__ __forceinline__ Fe256 block_batch_inv(
    const Fe256 &val,
    Fe256 s_warp_roots[BLOCK_THREADS / 32u]
) {
    static_assert(BLOCK_THREADS >= 64u && (BLOCK_THREADS % 32u) == 0u && BLOCK_THREADS <= 1024u,
                  "BLOCK_THREADS must be a warp multiple in [64..1024]");
    constexpr uint32_t NUM_WARPS = BLOCK_THREADS / 32u;
    constexpr uint32_t ROOT_SPAN = kng_next_pow2_u32(NUM_WARPS);
    const uint32_t tid     = threadIdx.x;
    const uint32_t lane    = tid & 31u;
    const uint32_t warp_id = tid >> 5u;

    /* 5-stage symmetric __shfl_xor_sync butterfly across 32 warp lanes (lazy mod 2^256!) */
    Fe256 cur       = val;
    Fe256 excl_warp = fe_shfl_xor(cur, 1);
    cur             = fe_mul_tpl<0>(cur, excl_warp);
    #pragma unroll
    for (int mask = 2; mask <= 16; mask <<= 1) {
        Fe256 peer = fe_shfl_xor(cur, mask);
        excl_warp  = fe_mul_tpl<0>(excl_warp, peer);
        if (mask < 16 || lane == 0u) {
            cur    = fe_mul_tpl<0>(cur, peer);
        }
    }

    if (lane == 0u) {
        s_warp_roots[warp_id] = cur;
    }
    __syncthreads();

    /* Warp 0 performs parallel butterfly + 1-root inversion over NUM_WARPS warp roots (0 B stack!) */
    if (warp_id == 0u) {
        Fe256 wcur  = (lane < NUM_WARPS) ? s_warp_roots[lane] : fe_one_dev();
        Fe256 wexcl = fe_shfl_xor(wcur, 1);
        wcur        = fe_mul_tpl<0>(wcur, wexcl);
        #pragma unroll
        for (uint32_t mask = 2u; mask < ROOT_SPAN; mask <<= 1u) {
            Fe256 peer = fe_shfl_xor(wcur, (int)mask);
            wexcl      = fe_mul_tpl<0>(wexcl, peer);
            wcur       = fe_mul_tpl<0>(wcur, peer);
        }
        Fe256 inv_tot = fe_inv_sg30_4L(wcur, lane);
        if (lane < NUM_WARPS) {
            s_warp_roots[lane] = fe_mul_tpl<0>(inv_tot, wexcl);
        }
    }
    __syncthreads();

    return fe_mul_tpl<0>(s_warp_roots[warp_id], excl_warp);
}

#ifndef KNG_M2_INV_FULL_WARP
#define KNG_M2_INV_FULL_WARP 0 /* Runpod A40 (sm_86) A/B winner: 3.6158 vs 3.5887 Gops/s (+5.54% vs 3.4259 base) */
#endif

/* 2-lane cooperative m=2 batch inversion (16 pairs/warp -> skips mask=1, saves 2 fe_muls/batch!) */
template <uint32_t BLOCK_THREADS>
__device__ __forceinline__ Fe256 block_batch_inv_m2(
    const Fe256 &pair_val,
    Fe256 *s_warp_roots
) {
    static_assert(BLOCK_THREADS >= 64u && (BLOCK_THREADS % 32u) == 0u && BLOCK_THREADS <= 1024u,
                  "BLOCK_THREADS must be a warp multiple in [64..1024]");
    constexpr uint32_t NUM_WARPS  = BLOCK_THREADS / 32u;
    const uint32_t tid     = threadIdx.x;
    const uint32_t lane    = tid & 31u;
    const uint32_t warp_id = tid >> 5u;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 610)
    const bool odd = ((lane & 1u) != 0u);

    Fe256 p2   = fe_shfl_xor(pair_val, 2);
    Fe256 work = p2;
    if ((lane & 3u) == 3u) {
        work = fe_mul_walk(pair_val, p2);                 /*  8 active lanes/warp */
    }

    Fe256 peer4 = fe_shfl_idx(work, (int)((lane ^ 4u) | 3u));
    if (!odd || ((lane & 7u) == 7u)) {
        work = fe_mul_walk(work, peer4);                  /* 20 active lanes/warp */
    }

    Fe256 peer8 = fe_shfl_idx(work, (int)((lane ^ 8u) | 7u));
    if (!odd || ((lane & 15u) == 15u)) {
        work = fe_mul_walk(work, peer8);                  /* 18 active lanes/warp */
    }

#if KNG_M2_INV_FULL_WARP
    /* Active-lane-gated 32->1 full-warp butterfly (79 thread-muls/warp, -38.3%; halves INV_WARPS): */
    constexpr uint32_t INV_WARPS = (NUM_WARPS + 7u) / 8u;
    Fe256 peer16 = fe_shfl_idx(work, (int)((lane ^ 16u) | 15u));
    if (!odd || (lane == 31u)) {
        work = fe_mul_walk(work, peer16);                 /* 17 active lanes/warp */
    }

    if (lane == 31u) {
        s_warp_roots[warp_id] = work;
    }
    __syncthreads();

    if (warp_id < INV_WARPS) {
        const uint32_t root_idx = warp_id * 8u + (lane >> 2u);
        fe_inv_sg30_4L_8way_smem(s_warp_roots, root_idx, NUM_WARPS, lane);
    }
    __syncthreads();

    if (!odd) {
        work = fe_mul_walk(s_warp_roots[warp_id], work);  /* 16 active lanes/warp */
    }
    return work;
#else
    /* Active-lane-gated 16->1 half-warp butterfly (62 thread-muls/warp, -51.6%): */
    constexpr uint32_t NUM_HALF_WARPS = 2u * NUM_WARPS;
    constexpr uint32_t INV_WARPS      = (NUM_WARPS + 3u) / 4u;
    if (lane == 15u) {
        s_warp_roots[2u * warp_id] = work;
    } else if (lane == 31u) {
        s_warp_roots[2u * warp_id + 1u] = work;
    }
    __syncthreads();

    if (warp_id < INV_WARPS) {
        const uint32_t root_idx = warp_id * 8u + (lane >> 2u);
        fe_inv_sg30_4L_8way_smem(s_warp_roots, root_idx, NUM_HALF_WARPS, lane);
    }
    __syncthreads();

    if (!odd) {
        work = fe_mul_walk(s_warp_roots[2u * warp_id + (lane >> 4u)], work); /* 16 active lanes/warp */
    }
    return work;
#endif
#else
    constexpr uint32_t GROUP_SIZE = (NUM_WARPS <= 4u) ? 1u : ((NUM_WARPS <= 8u) ? 2u : 4u);
    constexpr uint32_t NUM_GROUPS = (NUM_WARPS + GROUP_SIZE - 1u) / GROUP_SIZE;

    Fe256 cur       = pair_val;
    Fe256 excl_warp = fe_shfl_xor(cur, 2);
    cur             = fe_mul_walk(cur, excl_warp);
    #pragma unroll
    for (int mask = 4; mask <= 16; mask <<= 1) {
        Fe256 peer = fe_shfl_xor(cur, mask);
        excl_warp  = fe_mul_walk(excl_warp, peer);
        if (mask < 16 || lane == 0u) {
            cur    = fe_mul_walk(cur, peer);
        }
    }

    if (lane == 0u) {
        s_warp_roots[warp_id] = cur;
    }
    __syncthreads();

    if (warp_id < NUM_GROUPS) {
        const uint32_t wbase = warp_id * GROUP_SIZE;
        Fe256 wcur = (lane < GROUP_SIZE && (wbase + lane) < NUM_WARPS)
            ? s_warp_roots[wbase + lane] : fe_one_dev();
        Fe256 wexcl = fe_one_dev();
        if constexpr (GROUP_SIZE >= 2u) {
            wexcl = fe_shfl_xor(wcur, 1);
            wcur  = fe_mul_walk(wcur, wexcl);
        }
        if constexpr (GROUP_SIZE >= 4u) {
            #pragma unroll
            for (uint32_t mask = 2u; mask < GROUP_SIZE; mask <<= 1u) {
                Fe256 peer = fe_shfl_xor(wcur, (int)mask);
                wexcl      = fe_mul_walk(wexcl, peer);
                wcur       = fe_mul_walk(wcur, peer);
            }
        }
        Fe256 inv_tot = fe_inv_sg30_4L(wcur, lane);
        if (lane < GROUP_SIZE && (wbase + lane) < NUM_WARPS) {
            if constexpr (GROUP_SIZE == 1u) {
                s_warp_roots[wbase + lane] = inv_tot;
            } else {
                s_warp_roots[wbase + lane] = fe_mul_walk(inv_tot, wexcl);
            }
        }
    }
    __syncthreads();

    return fe_mul_walk(s_warp_roots[warp_id], excl_warp);
#endif
}

/* 5-stage butterfly for m=1 walk using fe_mul_walk (__noinline__ fe_mul_sm61_ni on Pascal -> 0 B spills!) */
template <uint32_t BLOCK_THREADS>
__device__ __forceinline__ Fe256 block_batch_inv_walk(
    const Fe256 &val,
    Fe256 *s_warp_roots
) {
    static_assert(BLOCK_THREADS >= 64u && (BLOCK_THREADS % 32u) == 0u && BLOCK_THREADS <= 1024u,
                  "BLOCK_THREADS must be a warp multiple in [64..1024]");
    constexpr uint32_t NUM_WARPS = BLOCK_THREADS / 32u;
    const uint32_t tid     = threadIdx.x;
    const uint32_t lane    = tid & 31u;
    const uint32_t warp_id = tid >> 5u;
#if defined(__CUDA_ARCH__) && ((__CUDA_ARCH__ >= 610 && __CUDA_ARCH__ < 800) || (__CUDA_ARCH__ == 800) || (__CUDA_ARCH__ == 890) || (__CUDA_ARCH__ >= 1000))
    /* Pascal/Turing/Ada/Blackwell active-lane-gated 32-thread full-warp butterfly + 2-warp 8-way SafeGCD30:
     * Halves SafeGCD30 roots/block (32 -> 16, 4 -> 2 warps) AND power-gates redundant odd lanes across
     * steps 1..6 (224 -> 127 active thread-muls/warp, -43% butterfly ALU/RF dynamic energy at TDP cap)! */
    constexpr uint32_t INV_WARPS = (NUM_WARPS + 7u) / 8u;
    const bool odd = ((lane & 1u) != 0u);

    Fe256 p1       = fe_shfl_xor(val, 1);
    Fe256 pair_val = p1;
    if (!odd) {
        pair_val = fe_mul_walk(val, p1);
    }

    Fe256 p2   = fe_shfl_idx(pair_val, (int)((lane ^ 2u) & ~1u));
    Fe256 work = p2;
    pair_val   = fe_shfl_idx(pair_val, (int)(lane & ~1u));
    if ((lane & 3u) == 3u) {
        work = fe_mul_walk(pair_val, p2);
    }

    Fe256 peer4  = fe_shfl_idx(work, (int)((lane ^ 4u) | 3u));
    if (!odd || ((lane & 7u) == 7u)) {
        work = fe_mul_walk(work, peer4);
    }

    Fe256 peer8  = fe_shfl_idx(work, (int)((lane ^ 8u) | 7u));
    if (!odd || ((lane & 15u) == 15u)) {
        work = fe_mul_walk(work, peer8);
    }

    Fe256 peer16 = fe_shfl_idx(work, (int)((lane ^ 16u) | 15u));
    if (!odd || (lane == 31u)) {
        work = fe_mul_walk(work, peer16);
    }

    if (lane == 31u) {
        s_warp_roots[warp_id] = work;
    }
    __syncthreads();

    if (warp_id < INV_WARPS) {
        const uint32_t root_idx = warp_id * 8u + (lane >> 2u);
        fe_inv_sg30_4L_8way_smem(s_warp_roots, root_idx, NUM_WARPS, lane);
    }
    __syncthreads();

    if (!odd) {
        work = fe_mul_walk(s_warp_roots[warp_id], work);
    }
    Fe256 inv_pair = fe_shfl_idx(work, (int)(lane & ~1u));
    return fe_mul_walk(inv_pair, p1);
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    /* Blackwell sm_120 6-mul 2-lane cooperative half-warp butterfly + 4-warp 8-way SafeGCD30:
     * Cuts 2 full fe_muls/batch vs 8-mul naive half-warp butterfly with 0 divergent root mul! */
    constexpr uint32_t NUM_HALF_WARPS = 2u * NUM_WARPS;
    constexpr uint32_t INV_WARPS      = (NUM_HALF_WARPS + 7u) / 8u;
    const bool odd = ((lane & 1u) != 0u);

    Fe256 p1       = fe_shfl_xor(val, 1);
    Fe256 pair_val = fe_mul_walk(val, p1);

    Fe256 p2    = fe_shfl_xor(pair_val, 2);
    Fe256 prod2 = fe_mul_walk(pair_val, p2);
    Fe256 work;
    #pragma unroll
    for (int i = 0; i < 8; ++i) work.d[i] = odd ? prod2.d[i] : p2.d[i];

    Fe256 peer4 = fe_shfl_idx(work, (int)((lane ^ 4u) | 1u));
    work        = fe_mul_walk(work, peer4);

    Fe256 peer8 = fe_shfl_idx(work, (int)((lane ^ 8u) | 1u));
    work        = fe_mul_walk(work, peer8);

    if (lane == 1u) {
        s_warp_roots[2u * warp_id] = work;
    } else if (lane == 17u) {
        s_warp_roots[2u * warp_id + 1u] = work;
    }
    __syncthreads();

    if (warp_id < INV_WARPS) {
        const uint32_t root_idx = warp_id * 8u + (lane >> 2u);
        fe_inv_sg30_4L_8way_smem(s_warp_roots, root_idx, NUM_HALF_WARPS, lane);
    }
    __syncthreads();

    Fe256 inv_pair_e = fe_mul_walk(s_warp_roots[tid >> 4u], work);
    Fe256 inv_pair   = fe_shfl_idx(inv_pair_e, (int)(lane & ~1u));
    return fe_mul_walk(inv_pair, p1);
#else
    constexpr uint32_t ROOT_SPAN = kng_next_pow2_u32(NUM_WARPS);
    Fe256 cur       = val;
    Fe256 excl_warp = fe_shfl_xor(cur, 1);
    cur             = fe_mul_walk(cur, excl_warp);
    #pragma unroll
    for (int mask = 2; mask <= 16; mask <<= 1) {
        Fe256 peer = fe_shfl_xor(cur, mask);
        excl_warp  = fe_mul_walk(excl_warp, peer);
        if (mask < 16 || lane == 0u) {
            cur    = fe_mul_walk(cur, peer);
        }
    }

    if (lane == 0u) {
        s_warp_roots[warp_id] = cur;
    }
    __syncthreads();

    if (warp_id == 0u) {
        Fe256 wcur  = (lane < NUM_WARPS) ? s_warp_roots[lane] : fe_one_dev();
        Fe256 wexcl = fe_shfl_xor(wcur, 1);
        wcur        = fe_mul_walk(wcur, wexcl);
        #pragma unroll
        for (uint32_t mask = 2u; mask < ROOT_SPAN; mask <<= 1u) {
            Fe256 peer = fe_shfl_xor(wcur, (int)mask);
            wexcl      = fe_mul_walk(wexcl, peer);
            wcur       = fe_mul_walk(wcur, peer);
        }
        Fe256 inv_tot = fe_inv_sg30_4L(wcur, lane);
        if (lane < NUM_WARPS) {
            s_warp_roots[lane] = fe_mul_walk(inv_tot, wexcl);
        }
    }
    __syncthreads();

    return fe_mul_walk(s_warp_roots[warp_id], excl_warp);
#endif
}

#ifndef KNG_ENABLE_SM100_WARP_TILE
#  define KNG_ENABLE_SM100_WARP_TILE 0 /* Set to 1 ONLY for B200 A/B benchmark gate */
#endif
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900 || (KNG_ENABLE_SM100_WARP_TILE && __CUDA_ARCH__ == 1000))
#  define KNG_M1_WARP_TILED_PTS 1
#else
#  define KNG_M1_WARP_TILED_PTS 0
#endif

/* ==================== Coalesced Streaming SoA Memory Helpers ==================== */

__device__ __forceinline__ uint4 *hot128_slot_m1(uint4 *base_ptr, uint32_t idx) {
#if KNG_M1_WARP_TILED_PTS
    return base_ptr + ((size_t)(idx >> 5u) << 8u) + 192u + (size_t)(idx & 31u);
#else
    return base_ptr + (size_t)idx;
#endif
}

template <KngLayoutMode LAYOUT>
__device__ __forceinline__ Fe256 load_pts(const uint4 *__restrict__ w_pts, uint32_t base, uint32_t stride, uint32_t idx) {
    uint4 lo, hi;
    if constexpr (LAYOUT == KNG_LAYOUT_M1_LINEAR) {
#if KNG_M1_WARP_TILED_PTS
        if (base != KNG_PTS_WZ) {
            uint32_t slot = (base == KNG_PTS_PREF) ? 4u : base;
            size_t off = ((size_t)(idx >> 5u) << 8u) + ((size_t)slot << 5u) + (size_t)(idx & 31u);
            lo = __ldcg(&w_pts[off]);
            hi = __ldcg(&w_pts[off + 32u]);
        } else {
            size_t off = (size_t)8u * stride + (size_t)idx;
            lo = __ldcg(&w_pts[off]);
            hi = __ldcg(&w_pts[off + (size_t)stride]);
        }
#else
        size_t off = (size_t)base * stride + (size_t)idx;
        lo = __ldcg(&w_pts[off]);
        hi = __ldcg(&w_pts[off + (size_t)stride]);
#endif
    } else {
        if (base < 4u) {
            size_t off = ((size_t)(idx >> 5u) << 7u) + ((size_t)base << 5u) + (size_t)(idx & 31u);
            lo = __ldcg(&w_pts[off]);
            hi = __ldcg(&w_pts[off + 32u]);
        } else {
            size_t off = (size_t)base * stride + (size_t)idx;
            lo = __ldcg(&w_pts[off]);
            hi = __ldcg(&w_pts[off + (size_t)stride]);
        }
    }
    Fe256 r;
    r.d[0] = lo.x; r.d[1] = lo.y; r.d[2] = lo.z; r.d[3] = lo.w;
    r.d[4] = hi.x; r.d[5] = hi.y; r.d[6] = hi.z; r.d[7] = hi.w;
    return r;
}

template <KngLayoutMode LAYOUT>
__device__ __forceinline__ void store_pts(uint4 *__restrict__ w_pts, uint32_t base, uint32_t stride, uint32_t idx, const Fe256 &v) {
    if constexpr (LAYOUT == KNG_LAYOUT_M1_LINEAR) {
#if KNG_M1_WARP_TILED_PTS
        if (base != KNG_PTS_WZ) {
            uint32_t slot = (base == KNG_PTS_PREF) ? 4u : base;
            size_t off = ((size_t)(idx >> 5u) << 8u) + ((size_t)slot << 5u) + (size_t)(idx & 31u);
            __stcg(&w_pts[off],       make_uint4(v.d[0], v.d[1], v.d[2], v.d[3]));
            __stcg(&w_pts[off + 32u], make_uint4(v.d[4], v.d[5], v.d[6], v.d[7]));
        } else {
            size_t off = (size_t)8u * stride + (size_t)idx;
            __stcg(&w_pts[off],                  make_uint4(v.d[0], v.d[1], v.d[2], v.d[3]));
            __stcg(&w_pts[off + (size_t)stride], make_uint4(v.d[4], v.d[5], v.d[6], v.d[7]));
        }
#else
        size_t off = (size_t)base * stride + (size_t)idx;
        __stcg(&w_pts[off],                  make_uint4(v.d[0], v.d[1], v.d[2], v.d[3]));
        __stcg(&w_pts[off + (size_t)stride], make_uint4(v.d[4], v.d[5], v.d[6], v.d[7]));
#endif
    } else {
        if (base < 4u) {
            size_t off = ((size_t)(idx >> 5u) << 7u) + ((size_t)base << 5u) + (size_t)(idx & 31u);
            __stcg(&w_pts[off],       make_uint4(v.d[0], v.d[1], v.d[2], v.d[3]));
            __stcg(&w_pts[off + 32u], make_uint4(v.d[4], v.d[5], v.d[6], v.d[7]));
        } else {
            size_t off = (size_t)base * stride + (size_t)idx;
            __stcg(&w_pts[off],                  make_uint4(v.d[0], v.d[1], v.d[2], v.d[3]));
            __stcg(&w_pts[off + (size_t)stride], make_uint4(v.d[4], v.d[5], v.d[6], v.d[7]));
        }
    }
}

__device__ __forceinline__ Fe256 load_pref_m2_pidx(const uint4 *__restrict__ w_pts, uint32_t stride, size_t pidx) {
    size_t off = (size_t)KNG_PTS_PREF * stride + pidx;
    uint4 lo = __ldcg(&w_pts[off]);
    uint4 hi = __ldcg(&w_pts[off + (size_t)stride]);
    Fe256 r;
    r.d[0] = lo.x; r.d[1] = lo.y; r.d[2] = lo.z; r.d[3] = lo.w;
    r.d[4] = hi.x; r.d[5] = hi.y; r.d[6] = hi.z; r.d[7] = hi.w;
    return r;
}

__device__ __forceinline__ void store_pref_m2_pidx(uint4 *__restrict__ w_pts, uint32_t stride, size_t pidx, const Fe256 &v) {
    size_t off = (size_t)KNG_PTS_PREF * stride + pidx;
    __stcg(&w_pts[off],                  make_uint4(v.d[0], v.d[1], v.d[2], v.d[3]));
    __stcg(&w_pts[off + (size_t)stride], make_uint4(v.d[4], v.d[5], v.d[6], v.d[7]));
}

template <KngLayoutMode LAYOUT>
__device__ __forceinline__ Fe256 load_pref_m2(const uint4 *__restrict__ w_pts, uint32_t stride, uint32_t n_pairs, uint32_t b, uint32_t pair_base) {
    size_t pidx = (size_t)b * n_pairs + (size_t)pair_base;
    if constexpr (LAYOUT == KNG_LAYOUT_M1_LINEAR) {
        return load_pref_m2_pidx(w_pts, stride, pidx);
    } else {
        size_t poff = (size_t)KNG_PTS_PREF * stride + ((pidx >> 4u) << 5u) + (pidx & 15u);
        uint4 lo = __ldcg(&w_pts[poff]);
        uint4 hi = __ldcg(&w_pts[poff + 16u]);
        Fe256 r;
        r.d[0] = lo.x; r.d[1] = lo.y; r.d[2] = lo.z; r.d[3] = lo.w;
        r.d[4] = hi.x; r.d[5] = hi.y; r.d[6] = hi.z; r.d[7] = hi.w;
        return r;
    }
}

template <KngLayoutMode LAYOUT>
__device__ __forceinline__ void store_pref_m2(uint4 *__restrict__ w_pts, uint32_t stride, uint32_t n_pairs, uint32_t b, uint32_t pair_base, const Fe256 &v) {
    size_t pidx = (size_t)b * n_pairs + (size_t)pair_base;
    if constexpr (LAYOUT == KNG_LAYOUT_M1_LINEAR) {
        store_pref_m2_pidx(w_pts, stride, pidx, v);
    } else {
        size_t poff = (size_t)KNG_PTS_PREF * stride + ((pidx >> 4u) << 5u) + (pidx & 15u);
        __stcg(&w_pts[poff],       make_uint4(v.d[0], v.d[1], v.d[2], v.d[3]));
        __stcg(&w_pts[poff + 16u], make_uint4(v.d[4], v.d[5], v.d[6], v.d[7]));
    }
}

__device__ __forceinline__ Fe256 load_lut_fe(const uint32_t *__restrict__ lut, size_t word_off) {
    Fe256 r;
    #pragma unroll
    for (int i = 0; i < 8; ++i) r.d[i] = lut[word_off + (size_t)i];
    return r;
}

__device__ __forceinline__ U128 load_lut_u128(const uint32_t *__restrict__ lut, size_t word_off) {
    U128 r;
    r.w[0] = lut[word_off + 0]; r.w[1] = lut[word_off + 1];
    r.w[2] = lut[word_off + 2]; r.w[3] = lut[word_off + 3];
    return r;
}

__device__ __forceinline__ U128 load_meta_u128(const uint32_t *__restrict__ w_meta, uint32_t plane, uint32_t stride, uint32_t idx) {
    U128 r;
    r.w[0] = w_meta[(size_t)(plane + 0u) * stride + idx];
    r.w[1] = w_meta[(size_t)(plane + 1u) * stride + idx];
    r.w[2] = w_meta[(size_t)(plane + 2u) * stride + idx];
    r.w[3] = w_meta[(size_t)(plane + 3u) * stride + idx];
    return r;
}

__device__ __forceinline__ void store_meta_u128(uint32_t *__restrict__ w_meta, uint32_t plane, uint32_t stride, uint32_t idx, const U128 &v) {
    w_meta[(size_t)(plane + 0u) * stride + idx] = v.w[0];
    w_meta[(size_t)(plane + 1u) * stride + idx] = v.w[1];
    w_meta[(size_t)(plane + 2u) * stride + idx] = v.w[2];
    w_meta[(size_t)(plane + 3u) * stride + idx] = v.w[3];
}

__device__ __forceinline__ S192 load_meta_s192(const uint32_t *__restrict__ w_meta, uint32_t plane, uint32_t stride, uint32_t idx) {
    S192 r;
    #pragma unroll
    for (int i = 0; i < 6; ++i) r.w[i] = w_meta[(size_t)(plane + (uint32_t)i) * stride + idx];
    return r;
}

__device__ __forceinline__ void store_meta_s192(uint32_t *__restrict__ w_meta, uint32_t plane, uint32_t stride, uint32_t idx, const S192 &s) {
    #pragma unroll
    for (int i = 0; i < 6; ++i) w_meta[(size_t)(plane + (uint32_t)i) * stride + idx] = s.w[i];
}

/* ==================== 128-bit & 192-bit Exact Scalar Helpers (k_shift = 0) ==================== */

__device__ __forceinline__ U128 u128_zero_dev() {
    U128 r = {{0u, 0u, 0u, 0u}};
    return r;
}

__device__ __forceinline__ U128 u128_add_dev(const U128 &a, const U128 &b) {
    U128 r;
    asm volatile(
        "{\n\t"
        ".reg .u32 _t0, _t1, _t2, _t3;\n\t"
        "add.cc.u32  _t0, %4, %8;\n\t"
        "addc.cc.u32 _t1, %5, %9;\n\t"
        "addc.cc.u32 _t2, %6, %10;\n\t"
        "addc.u32    _t3, %7, %11;\n\t"
        "mov.u32 %0, _t0; mov.u32 %1, _t1; mov.u32 %2, _t2; mov.u32 %3, _t3;\n\t"
        "}\n\t"
        : "=r"(r.w[0]), "=r"(r.w[1]), "=r"(r.w[2]), "=r"(r.w[3])
        : "r"(a.w[0]), "r"(a.w[1]), "r"(a.w[2]), "r"(a.w[3]),
          "r"(b.w[0]), "r"(b.w[1]), "r"(b.w[2]), "r"(b.w[3])
    );
    return r;
}

__device__ __forceinline__ U128 u128_neg_dev(const U128 &a) {
    U128 r;
    asm volatile(
        "{\n\t"
        ".reg .u32 _t0, _t1, _t2, _t3;\n\t"
        "sub.cc.u32  _t0, 0, %4;\n\t"
        "subc.cc.u32 _t1, 0, %5;\n\t"
        "subc.cc.u32 _t2, 0, %6;\n\t"
        "subc.u32    _t3, 0, %7;\n\t"
        "mov.u32 %0, _t0; mov.u32 %1, _t1; mov.u32 %2, _t2; mov.u32 %3, _t3;\n\t"
        "}\n\t"
        : "=r"(r.w[0]), "=r"(r.w[1]), "=r"(r.w[2]), "=r"(r.w[3])
        : "r"(a.w[0]), "r"(a.w[1]), "r"(a.w[2]), "r"(a.w[3])
    );
    return r;
}

__device__ __forceinline__ S192 s192_zero_dev() {
    S192 r = {{0u, 0u, 0u, 0u, 0u, 0u}};
    return r;
}

__device__ __forceinline__ S192 s192_from_u32_dev(uint32_t v) {
    S192 r = {{v, 0u, 0u, 0u, 0u, 0u}};
    return r;
}

__device__ __forceinline__ bool s192_is_zero_dev(const S192 &a) {
    return (a.w[0] | a.w[1] | a.w[2] | a.w[3] | a.w[4] | a.w[5]) == 0u;
}

__device__ __forceinline__ bool s192_is_neg_dev(const S192 &a) {
    return (a.w[5] & 0x80000000u) != 0u;
}

__device__ __forceinline__ S192 s192_neg_dev(const S192 &a) {
    S192 r;
    uint64_t c = 1;
    #pragma unroll
    for (int i = 0; i < 6; ++i) {
        uint64_t s = (uint64_t)(~a.w[i]) + c;
        r.w[i] = (uint32_t)s;
        c = s >> 32;
    }
    return r;
}

__device__ __forceinline__ S192 s192_add_dev(const S192 &a, const S192 &b) {
    S192 r;
    uint64_t c = 0;
    #pragma unroll
    for (int i = 0; i < 6; ++i) {
        uint64_t s = (uint64_t)a.w[i] + (uint64_t)b.w[i] + c;
        r.w[i] = (uint32_t)s;
        c = s >> 32;
    }
    return r;
}

__device__ __forceinline__ S192 s192_sub_dev(const S192 &a, const S192 &b) {
    return s192_add_dev(a, s192_neg_dev(b));
}

__device__ __forceinline__ S192 s192_mul_u32_dev(const S192 &a, uint32_t m) {
    S192 r;
    uint64_t c = 0;
    #pragma unroll
    for (int i = 0; i < 6; ++i) {
        uint64_t p = (uint64_t)a.w[i] * (uint64_t)m + c;
        r.w[i] = (uint32_t)p;
        c = p >> 32;
    }
    return r;
}

__device__ __forceinline__ int s192_cmp_u_dev(const S192 &a, const S192 &b) {
    #pragma unroll
    for (int i = 5; i >= 0; --i) {
        if (a.w[i] < b.w[i]) return -1;
        if (a.w[i] > b.w[i]) return 1;
    }
    return 0;
}

__device__ __forceinline__ S192 s192_udiv_u32_dev(const S192 &a, uint32_t d) {
    S192 q = s192_zero_dev();
    uint64_t rem = 0;
    #pragma unroll
    for (int i = 5; i >= 0; --i) {
        uint64_t cur = (rem << 32) | (uint64_t)a.w[i];
        q.w[i] = (uint32_t)(cur / d);
        rem = cur % d;
    }
    return q;
}

__device__ __forceinline__ uint32_t s192_umod_u32_dev(const S192 &a, uint32_t d) {
    uint64_t rem = 0;
    #pragma unroll
    for (int i = 5; i >= 0; --i) {
        uint64_t cur = (rem << 32) | (uint64_t)a.w[i];
        rem = cur % d;
    }
    return (uint32_t)rem;
}

__device__ __forceinline__ S192 s192_mask_below_dev(const S192 &cand, const S192 &bound) {
    S192 r = s192_zero_dev();
    bool above = true;
    #pragma unroll
    for (int i = 5; i >= 0; --i) {
        if (!above) {
            r.w[i] = cand.w[i];
        } else if (bound.w[i] != 0u) {
            uint32_t lz = __clz(bound.w[i]);
            uint32_t mask = (lz == 0u) ? 0xFFFFFFFFu : ((1u << (32u - lz)) - 1u);
            r.w[i] = cand.w[i] & mask;
            above = false;
        }
    }
    return r;
}

__device__ __forceinline__ S192 reconstruct_s192_dev(const S192 &s0, uint32_t eps_neg, const U128 &dl, uint32_t L) {
    S192 base = eps_neg ? s192_neg_dev(s0) : s0;
    uint32_t sext = (dl.w[3] & 0x80000000u) ? 0xFFFFFFFFu : 0u;
    S192 dl192 = {{ dl.w[0], dl.w[1], dl.w[2], dl.w[3], sext, sext }};
    return s192_add_dev(base, s192_mul_u32_dev(dl192, L));
}

__device__ __forceinline__ uint32_t rng_step_dev(uint32_t &x0, uint32_t &x1) {
    uint32_t r1_lo = (x0 >> 12u) | (x1 << 20u);
    uint32_t r1_hi = x1 >> 12u;
    x0 ^= r1_lo; x1 ^= r1_hi;
    uint32_t l1_hi = (x1 << 25u) | (x0 >> 7u);
    uint32_t l1_lo = x0 << 25u;
    x0 ^= l1_lo; x1 ^= l1_hi;
    uint32_t r2_lo = (x0 >> 27u) | (x1 << 5u);
    uint32_t r2_hi = x1 >> 27u;
    x0 ^= r2_lo; x1 ^= r2_hi;
    return (x0 * 0x9e3779b9u) ^ (x1 * 0x85ebca6bu);
}

/* ==================== Jacobian Double & Mixed-Add (Spawn Only, Zero-Stack) ==================== */

__device__ __forceinline__ Fe256 fe_mul_spawn_dev(const Fe256 &a, const Fe256 &b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 700)
    Fe256 r = fe_mul_sm61_ni(a, b);
    fe_norm_inplace(r);
    return r;
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700) && (__CUDA_ARCH__ < 900)
    Fe256 r = fe_mul_eo_sm75(a, b);
    fe_norm_inplace(r);
    return r;
#else
    return fe_mul_dev(a, b);
#endif
}

__device__ __forceinline__ Fe256 fe_sqr_spawn_dev(const Fe256 &a) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 700)
    Fe256 r = fe_sqr_sm61_ni(a);
    fe_norm_inplace(r);
    return r;
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700) && (__CUDA_ARCH__ < 900)
    Fe256 r = fe_sqr_eo_sm75(a);
    fe_norm_inplace(r);
    return r;
#else
    return fe_sqr_dev(a);
#endif
}

__device__ __forceinline__ void jac_double_inplace_dev(JacPt &p) {
    if (p.inf || fe_is_zero_dev(p.y)) {
        p.x = fe_zero_dev();
        p.y = fe_zero_dev();
        p.z = fe_one_dev();
        p.inf = 1u;
        return;
    }
    Fe256 xx = fe_sqr_spawn_dev(p.x);
    Fe256 yy = fe_sqr_spawn_dev(p.y);
    Fe256 yyyy = fe_sqr_spawn_dev(yy);
    Fe256 t = fe_mul_spawn_dev(p.x, yy);
    Fe256 s = fe_add_dev(t, t); s = fe_add_dev(s, s);
    Fe256 m = fe_add_dev(xx, xx); m = fe_add_dev(m, xx);
    Fe256 rx = fe_sub_dev(fe_sub_dev(fe_sqr_spawn_dev(m), s), s);
    Fe256 e8 = fe_add_dev(yyyy, yyyy); e8 = fe_add_dev(e8, e8); e8 = fe_add_dev(e8, e8);
    Fe256 ry = fe_sub_dev(fe_mul_spawn_dev(m, fe_sub_dev(s, rx)), e8);
    Fe256 yz = fe_mul_spawn_dev(p.y, p.z);
    Fe256 rz = fe_add_dev(yz, yz);
    p.x = rx;
    p.y = ry;
    p.z = rz;
    p.inf = 0u;
}

__device__ __forceinline__ void jac_madd_inplace_dev(JacPt &p, const Fe256 &qx, const Fe256 &qy) {
    if (p.inf) {
        p.x = qx;
        p.y = qy;
        p.z = fe_one_dev();
        p.inf = 0u;
        return;
    }
    Fe256 z1z1 = fe_sqr_spawn_dev(p.z);
    Fe256 u2 = fe_mul_spawn_dev(qx, z1z1);
    Fe256 s2 = fe_mul_spawn_dev(fe_mul_spawn_dev(qy, p.z), z1z1);
    Fe256 h = fe_sub_dev(u2, p.x);
    Fe256 rr = fe_sub_dev(s2, p.y);
    if (fe_is_zero_dev(h)) {
        if (fe_is_zero_dev(rr)) {
            jac_double_inplace_dev(p);
            return;
        }
        p.x = fe_zero_dev();
        p.y = fe_zero_dev();
        p.z = fe_one_dev();
        p.inf = 1u;
        return;
    }
    Fe256 hh = fe_sqr_spawn_dev(h);
    Fe256 hhh = fe_mul_spawn_dev(h, hh);
    Fe256 v = fe_mul_spawn_dev(p.x, hh);
    Fe256 rx = fe_sub_dev(fe_sub_dev(fe_sub_dev(fe_sqr_spawn_dev(rr), hhh), v), v);
    Fe256 ry = fe_sub_dev(fe_mul_spawn_dev(rr, fe_sub_dev(v, rx)), fe_mul_spawn_dev(p.y, hhh));
    Fe256 rz = fe_mul_spawn_dev(p.z, h);
    p.x = rx;
    p.y = ry;
    p.z = rz;
    p.inf = 0u;
}

__device__ __forceinline__ uint32_t s192_word_sel_dev(const S192 &a, uint32_t w) {
    switch (w) {
    case 0u: return a.w[0];
    case 1u: return a.w[1];
    case 2u: return a.w[2];
    case 3u: return a.w[3];
    case 4u: return a.w[4];
    default: return a.w[5];
    }
}

template <KngLayoutMode LAYOUT>
__device__ __forceinline__ uint32_t spawn_walker_dev(
    uint32_t idx,
    const CudaWalkParams &params,
    const uint32_t *__restrict__ lut,
    const uint32_t *__restrict__ sched,
    uint4 *__restrict__ w_pts,
    uint32_t *__restrict__ w_meta
) {
    if (params.sched_NV == 0u || params.sched_S == 0u || params.sched_R == 0u ||
        params.sched_NbT == 0u || params.sched_NbW == 0u || params.sched_L == 0u) {
        return 0u;
    }
    const uint32_t stride = params.num_walkers;
    uint32_t rlo = w_meta[(size_t)KNG_META_RNG_LO * stride + idx];
    uint32_t rhi = w_meta[(size_t)KNG_META_RNG_HI * stride + idx];

    uint32_t col = rng_step_dev(rlo, rhi) % params.sched_NV;
    float u01 = (float)rng_step_dev(rlo, rhi) * (1.0f / 4294967296.0f);

    uint32_t snv = params.sched_S * params.sched_NV;
    uint32_t safe_stage = (params.stage < params.sched_S) ? params.stage : (params.sched_S - 1u);
    uint32_t aoff = safe_stage * params.sched_NV + col;
    float aprob = __uint_as_float(sched[KNG_SCHED_HEADER_WORDS + aoff]);
    uint32_t aidx = sched[KNG_SCHED_HEADER_WORDS + snv + aoff];
    uint32_t lo = (u01 < aprob) ? col : aidx;
    if (lo >= params.sched_NV) lo = col;

    uint32_t R = params.sched_R;
    uint32_t NbT = params.sched_NbT;
    uint32_t NbW = params.sched_NbW;
    uint32_t ia = 0u, p = 0u, d = 0u;
    if (lo < NbT * R) {
        ia = 0u; p = lo / R; d = lo % R;
    } else {
        uint32_t t = lo - NbT * R;
        uint32_t stride_a = NbW * R;
        ia = 1u + (t / stride_a);
        if (ia >= 4u) ia = 3u;
        uint32_t rem = t % stride_a;
        p = rem / R;
        d = rem % R;
    }

    int32_t ro_off = (int32_t)sched[124u + ia * R + d];
    int32_t cnt    = (int32_t)sched[124u + ia * R + d + 1u] - ro_off;
    uint32_t r_val = 0u;
    uint32_t r_rnd = rng_step_dev(rlo, rhi);
    if (cnt > 0) {
        uint32_t r_idx = (uint32_t)ro_off + (r_rnd % (uint32_t)cnt);
        r_val = sched[KNG_SCHED_HEADER_WORDS + 2u * snv + r_idx];
    }

    uint32_t L = params.sched_L;
    S192 U = s192_zero_dev();

    if (ia == 0u && (params.tame_mode == 0u || (params.tame_mode == 3u && p == 0u))) {
        S192 H_T;
        #pragma unroll
        for (int i = 0; i < 6; ++i) H_T.w[i] = sched[118u + i];
        S192 n_pts_half = s192_udiv_u32_dev(H_T, L);
        S192 q_mag = s192_zero_dev();
        for (uint32_t attempt = 0; attempt < 8u; ++attempt) {
            S192 cand;
            #pragma unroll
            for (int i = 0; i < 6; ++i) cand.w[i] = rng_step_dev(rlo, rhi);
            q_mag = s192_mask_below_dev(cand, n_pts_half);
            if (s192_cmp_u_dev(q_mag, n_pts_half) < 0) break;
        }
        if (s192_cmp_u_dev(q_mag, n_pts_half) >= 0) q_mag = s192_sub_dev(q_mag, n_pts_half);
        S192 mag = s192_add_dev(s192_mul_u32_dev(q_mag, L), s192_from_u32_dev(r_val));
        bool is_neg = (rng_step_dev(rlo, rhi) & 1u) != 0u;
        U = is_neg ? s192_neg_dev(mag) : mag;
        if (s192_is_zero_dev(U)) U = s192_from_u32_dev(L);
    } else {
        uint32_t p_sp = (ia > 0u || params.tame_mode != 3u) ? p : (p - 1u);
        S192 B;
        #pragma unroll
        for (int i = 0; i < 6; ++i) B.w[i] = sched[16u + ia * 6u + i];
        S192 lo_u = s192_mul_u32_dev(B, p_sp);
        uint32_t mod_lo = s192_umod_u32_dev(lo_u, L);
        uint32_t adj = ((r_val + L) - mod_lo) % L;
        S192 first = s192_add_dev(lo_u, s192_from_u32_dev(adj));
        S192 n_pts = s192_udiv_u32_dev(B, L);
        S192 q_off = s192_zero_dev();
        for (uint32_t attempt = 0; attempt < 8u; ++attempt) {
            S192 cand;
            #pragma unroll
            for (int i = 0; i < 6; ++i) cand.w[i] = rng_step_dev(rlo, rhi);
            q_off = s192_mask_below_dev(cand, n_pts);
            if (s192_cmp_u_dev(q_off, n_pts) < 0) break;
        }
        if (s192_cmp_u_dev(q_off, n_pts) >= 0) q_off = s192_sub_dev(q_off, n_pts);
        S192 mag = s192_add_dev(first, s192_mul_u32_dev(q_off, L));
        if (s192_is_zero_dev(mag)) mag = s192_from_u32_dev(L);
        bool is_neg = (rng_step_dev(rlo, rhi) & 1u) != 0u;
        U = is_neg ? s192_neg_dev(mag) : mag;
    }

    int32_t a_cur = (int32_t)sched[ia];
    uint32_t loc_seed = 0u;
    #pragma unroll 1
    for (uint32_t attempt = 0u; attempt < 2u; ++attempt) {
        JacPt jp = { fe_zero_dev(), fe_zero_dev(), fe_one_dev(), 1u };
        if (ia > 0u) {
            jp.x = load_lut_fe(lut, 12160u + (size_t)ia * 8u);
            jp.y = load_lut_fe(lut, 12288u + (size_t)ia * 8u);
            jp.z = fe_one_dev();
            jp.inf = 0u;
        }
        bool neg_u = s192_is_neg_dev(U);
        S192 au = neg_u ? s192_neg_dev(U) : U;
        #pragma unroll 1
        for (uint32_t w = 0u; w < 6u; ++w) {
            uint32_t word = s192_word_sel_dev(au, w);
            #pragma unroll 1
            for (uint32_t b_off = 0u; b_off < 4u; ++b_off) {
                uint32_t nib = (word >> (b_off * 8u)) & 0xFFu;
                if (nib != 0u) {
                    size_t gidx = (size_t)(w * 4u + b_off) * 256u + (size_t)nib;
                    Fe256 gx = load_lut_fe(lut, 12416u + gidx * 8u);
                    Fe256 gy = load_lut_fe(lut, 61568u + gidx * 8u);
                    if (neg_u) gy = fe_neg_dev(gy);
                    jac_madd_inplace_dev(jp, gx, gy);
                    loc_seed++;
                }
            }
        }
        if (!jp.inf && !fe_is_zero_dev(jp.z)) {
            store_pts<LAYOUT>(w_pts, KNG_PTS_WX, stride, idx, jp.x);
            store_pts<LAYOUT>(w_pts, KNG_PTS_WY, stride, idx, jp.y);
            store_pts<LAYOUT>(w_pts, KNG_PTS_WZ, stride, idx, jp.z);
            break;
        }
        U = s192_add_dev(U, s192_from_u32_dev(L));
    }

    store_meta_s192(w_meta, KNG_META_S0_0, stride, idx, U);
    store_meta_u128(w_meta, KNG_META_DL0, stride, idx, u128_zero_dev());
    w_meta[(size_t)KNG_META_FLAGS * stride + idx]  = kng_pack_flags_wh(KNG_MODE_DEAD, 0u, 0u, a_cur, 0u, 0u, 0u, 1u);
    w_meta[(size_t)KNG_META_RNG_LO * stride + idx] = rlo;
    w_meta[(size_t)KNG_META_RNG_HI * stride + idx] = rhi;
    return loc_seed;
}

/* ==================== Wormhole V2 + 20-IMAD Limb-7 Sign Oracle Primitives ==================== */

__device__ __forceinline__ bool fe_eq_prenorm_dev(const Fe256 &a, const Fe256 &b) {
    return ((a.d[0] ^ b.d[0]) | (a.d[1] ^ b.d[1]) | (a.d[2] ^ b.d[2]) | (a.d[3] ^ b.d[3]) |
            (a.d[4] ^ b.d[4]) | (a.d[5] ^ b.d[5]) | (a.d[6] ^ b.d[6]) | (a.d[7] ^ b.d[7])) == 0u;
}

__device__ __forceinline__ bool fe_le_half_p_dev(const Fe256 &y) {
    /* Exact HALF_P = (p - 1) >> 1 = 0x7FFFFFFF_FFFFFFFF_..._FFFFFFFF_7FFFFE17 */
    if (y.d[7] != 0x7FFFFFFFu) return y.d[7] < 0x7FFFFFFFu;
    #pragma unroll
    for (int i = 6; i >= 1; --i) {
        if (y.d[i] != 0xFFFFFFFFu) return true;
    }
    return y.d[0] <= 0x7FFFFE17u;
}

/* Pre-normalized comparison for a, b strictly in [0, p-1] (d[7] resolves 1 - 2^-32 in 2 insts) */
__device__ __forceinline__ bool fe_lt_prenorm_dev(const Fe256 &a, const Fe256 &b) {
    #pragma unroll
    for (int i = 7; i >= 0; --i) {
        if (a.d[i] != b.d[i]) return a.d[i] < b.d[i];
    }
    return false;
}

__device__ __forceinline__ Fe256 fe_sub_walk_dev(const Fe256 &a, const Fe256 &b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 700)
    return fe_sub_opt_sm61(a, b);
#else
    return fe_sub_opt(a, b);
#endif
}

__device__ __forceinline__ void fe_neg_cond_walk_nz(Fe256 &a, uint32_t do_neg) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 700)
    fe_neg_cond_sm61(a, do_neg);
#else
    fe_neg_cond_norm_nz(a, do_neg);
#endif
}

/* Unnormalized mod-p addition when at least one operand is in [0, p-1] (0 second carry!) */
__device__ __forceinline__ Fe256 fe_add_lazy_wh(const Fe256 &a, const Fe256 &b) {
    uint32_t t0, t1, t2, t3, t4, t5, t6, t7, c1;
    asm(
        "add.cc.u32  %0, %9,  %17;\n\t"
        "addc.cc.u32 %1, %10, %18;\n\t"
        "addc.cc.u32 %2, %11, %19;\n\t"
        "addc.cc.u32 %3, %12, %20;\n\t"
        "addc.cc.u32 %4, %13, %21;\n\t"
        "addc.cc.u32 %5, %14, %22;\n\t"
        "addc.cc.u32 %6, %15, %23;\n\t"
        "addc.cc.u32 %7, %16, %24;\n\t"
        "addc.u32    %8, 0,   0;\n\t"
        : "=r"(t0), "=r"(t1), "=r"(t2), "=r"(t3),
          "=r"(t4), "=r"(t5), "=r"(t6), "=r"(t7), "=r"(c1)
        : "r"(a.d[0]), "r"(a.d[1]), "r"(a.d[2]), "r"(a.d[3]),
          "r"(a.d[4]), "r"(a.d[5]), "r"(a.d[6]), "r"(a.d[7]),
          "r"(b.d[0]), "r"(b.d[1]), "r"(b.d[2]), "r"(b.d[3]),
          "r"(b.d[4]), "r"(b.d[5]), "r"(b.d[6]), "r"(b.d[7])
    );
    if (__builtin_expect(c1 != 0u, 0)) {
        asm(
            "add.cc.u32  %0, %0, 977;\n\t"
            "addc.cc.u32 %1, %1, 1;\n\t"
            "addc.cc.u32 %2, %2, 0;\n\t"
            "addc.cc.u32 %3, %3, 0;\n\t"
            "addc.cc.u32 %4, %4, 0;\n\t"
            "addc.cc.u32 %5, %5, 0;\n\t"
            "addc.cc.u32 %6, %6, 0;\n\t"
            "addc.u32    %7, %7, 0;\n\t"
            : "+r"(t0), "+r"(t1), "+r"(t2), "+r"(t3),
              "+r"(t4), "+r"(t5), "+r"(t6), "+r"(t7)
        );
    }
    Fe256 r = {{ t0, t1, t2, t3, t4, t5, t6, t7 }};
    return r;
}

/* Fast normalized mod-p addition without asm-volatile barrier overhead */
__device__ __forceinline__ Fe256 fe_add_wh_norm(const Fe256 &a, const Fe256 &b) {
    uint32_t t0, t1, t2, t3, t4, t5, t6, t7;
    asm(
        "{\n\t"
        ".reg .u32 _t0,_t1,_t2,_t3,_t4,_t5,_t6,_t7,_c,_m,_k0,_k1;\n\t"
        "add.cc.u32  _t0, %8,  %16;\n\t"
        "addc.cc.u32 _t1, %9,  %17;\n\t"
        "addc.cc.u32 _t2, %10, %18;\n\t"
        "addc.cc.u32 _t3, %11, %19;\n\t"
        "addc.cc.u32 _t4, %12, %20;\n\t"
        "addc.cc.u32 _t5, %13, %21;\n\t"
        "addc.cc.u32 _t6, %14, %22;\n\t"
        "addc.cc.u32 _t7, %15, %23;\n\t"
        "addc.u32    _c,  0,   0;\n\t"
        "neg.s32     _m,  _c;\n\t"
        "and.b32     _k0, _m,  977;\n\t"
        "and.b32     _k1, _m,  1;\n\t"
        "add.cc.u32  %0,  _t0, _k0;\n\t"
        "addc.cc.u32 %1,  _t1, _k1;\n\t"
        "addc.cc.u32 %2,  _t2, 0;\n\t"
        "addc.cc.u32 %3,  _t3, 0;\n\t"
        "addc.cc.u32 %4,  _t4, 0;\n\t"
        "addc.cc.u32 %5,  _t5, 0;\n\t"
        "addc.cc.u32 %6,  _t6, 0;\n\t"
        "addc.u32    %7,  _t7, 0;\n\t"
        "}\n\t"
        : "=r"(t0), "=r"(t1), "=r"(t2), "=r"(t3),
          "=r"(t4), "=r"(t5), "=r"(t6), "=r"(t7)
        : "r"(a.d[0]), "r"(a.d[1]), "r"(a.d[2]), "r"(a.d[3]),
          "r"(a.d[4]), "r"(a.d[5]), "r"(a.d[6]), "r"(a.d[7]),
          "r"(b.d[0]), "r"(b.d[1]), "r"(b.d[2]), "r"(b.d[3]),
          "r"(b.d[4]), "r"(b.d[5]), "r"(b.d[6]), "r"(b.d[7])
    );
    Fe256 r = {{ t0, t1, t2, t3, t4, t5, t6, t7 }};
    fe_norm_inplace(r);
    return r;
}

/* Cold 2^-20 exact fallback via device scratch pointer (single leaf __noinline__, ~24 GPRs, 0 B stack frame, 0 uint64 overflow!):
 * Uses exact limb-shifted Horner multiplication mod p = 2^256 - 2^32 - 977:
 *   Step A: (top64 * 2^256 + n7..n0) = r6..r0 * 2^32 + r7 * 2^256 + ai * B
 *           where ai * b_j + r_{j-1} + cy <= (2^32 - 1)^2 + 2*(2^32 - 1) == UINT64_MAX (exact, 0 overflow!).
 *   Step B: fold top64 <= 2^33 - 2 via 2^256 == 2^32 + 977 (mod p). */
__device__ __noinline__ int fe_kronecker_2layer_msb_sign_dev_cold_fb(const Fe256 *g_slot) {
    uint32_t r0 = 0u, r1 = 0u, r2 = 0u, r3 = 0u, r4 = 0u, r5 = 0u, r6 = 0u, r7 = 0u;
    #pragma unroll 1
    for (int i = 7; i >= 0; --i) {
        const uint64_t ai = (uint64_t)g_slot[1].d[i];
        uint64_t acc = ai * (uint64_t)g_slot[2].d[0];
        const uint32_t n0 = (uint32_t)acc;
        acc = (acc >> 32u) + (uint64_t)r0 + ai * (uint64_t)g_slot[2].d[1];
        const uint32_t n1 = (uint32_t)acc;
        acc = (acc >> 32u) + (uint64_t)r1 + ai * (uint64_t)g_slot[2].d[2];
        const uint32_t n2 = (uint32_t)acc;
        acc = (acc >> 32u) + (uint64_t)r2 + ai * (uint64_t)g_slot[2].d[3];
        const uint32_t n3 = (uint32_t)acc;
        acc = (acc >> 32u) + (uint64_t)r3 + ai * (uint64_t)g_slot[2].d[4];
        const uint32_t n4 = (uint32_t)acc;
        acc = (acc >> 32u) + (uint64_t)r4 + ai * (uint64_t)g_slot[2].d[5];
        const uint32_t n5 = (uint32_t)acc;
        acc = (acc >> 32u) + (uint64_t)r5 + ai * (uint64_t)g_slot[2].d[6];
        const uint32_t n6 = (uint32_t)acc;
        acc = (acc >> 32u) + (uint64_t)r6 + ai * (uint64_t)g_slot[2].d[7];
        const uint32_t n7 = (uint32_t)acc;
        uint64_t top = (uint64_t)r7 + (acc >> 32u); /* <= 2^33 - 2 */

        uint64_t t0 = (uint64_t)n0 + top * 977ULL;
        r0 = (uint32_t)t0;
        uint64_t t1 = (uint64_t)n1 + (t0 >> 32u) + top;
        r1 = (uint32_t)t1;
        uint64_t t2 = (uint64_t)n2 + (t1 >> 32u); r2 = (uint32_t)t2;
        uint64_t t3 = (uint64_t)n3 + (t2 >> 32u); r3 = (uint32_t)t3;
        uint64_t t4 = (uint64_t)n4 + (t3 >> 32u); r4 = (uint32_t)t4;
        uint64_t t5 = (uint64_t)n5 + (t4 >> 32u); r5 = (uint32_t)t5;
        uint64_t t6 = (uint64_t)n6 + (t5 >> 32u); r6 = (uint32_t)t6;
        uint64_t t7 = (uint64_t)n7 + (t6 >> 32u); r7 = (uint32_t)t7;
        top = t7 >> 32u;
        if (top != 0ULL) {
            t0 = (uint64_t)r0 + top * 977ULL; r0 = (uint32_t)t0;
            t1 = (uint64_t)r1 + (t0 >> 32u) + top; r1 = (uint32_t)t1;
            t2 = (uint64_t)r2 + (t1 >> 32u); r2 = (uint32_t)t2;
            t3 = (uint64_t)r3 + (t2 >> 32u); r3 = (uint32_t)t3;
            t4 = (uint64_t)r4 + (t3 >> 32u); r4 = (uint32_t)t4;
            t5 = (uint64_t)r5 + (t4 >> 32u); r5 = (uint32_t)t5;
            t6 = (uint64_t)r6 + (t5 >> 32u); r6 = (uint32_t)t6;
            t7 = (uint64_t)r7 + (t6 >> 32u); r7 = (uint32_t)t7;
        }
    }
    uint64_t sc = (uint64_t)r0 + (uint64_t)g_slot[0].d[0]; r0 = (uint32_t)sc;
    sc = (sc >> 32u) + (uint64_t)r1 + (uint64_t)g_slot[0].d[1]; r1 = (uint32_t)sc;
    sc = (sc >> 32u) + (uint64_t)r2 + (uint64_t)g_slot[0].d[2]; r2 = (uint32_t)sc;
    sc = (sc >> 32u) + (uint64_t)r3 + (uint64_t)g_slot[0].d[3]; r3 = (uint32_t)sc;
    sc = (sc >> 32u) + (uint64_t)r4 + (uint64_t)g_slot[0].d[4]; r4 = (uint32_t)sc;
    sc = (sc >> 32u) + (uint64_t)r5 + (uint64_t)g_slot[0].d[5]; r5 = (uint32_t)sc;
    sc = (sc >> 32u) + (uint64_t)r6 + (uint64_t)g_slot[0].d[6]; r6 = (uint32_t)sc;
    sc = (sc >> 32u) + (uint64_t)r7 + (uint64_t)g_slot[0].d[7]; r7 = (uint32_t)sc;
    if ((sc >> 32u) != 0ULL) {
        uint64_t t0 = (uint64_t)r0 + 977ULL; r0 = (uint32_t)t0;
        uint64_t t1 = (uint64_t)r1 + (t0 >> 32u) + 1ULL; r1 = (uint32_t)t1;
        uint64_t t2 = (uint64_t)r2 + (t1 >> 32u); r2 = (uint32_t)t2;
        uint64_t t3 = (uint64_t)r3 + (t2 >> 32u); r3 = (uint32_t)t3;
        uint64_t t4 = (uint64_t)r4 + (t3 >> 32u); r4 = (uint32_t)t4;
        uint64_t t5 = (uint64_t)r5 + (t4 >> 32u); r5 = (uint32_t)t5;
        uint64_t t6 = (uint64_t)r6 + (t5 >> 32u); r6 = (uint32_t)t6;
        uint64_t t7 = (uint64_t)r7 + (t6 >> 32u); r7 = (uint32_t)t7;
    }
    Fe256 u = {{ r0, r1, r2, r3, r4, r5, r6, r7 }};
    fe_norm_inplace(u);
    if (fe_is_zero_dev(u)) return 0;
    return fe_le_half_p_dev(u) ? -1 : 1;
}

/* 1-Layer 20-IMAD Carry-Free 32-Bit Limb-7 Solinas MSB Sign Oracle on GPU:
 * Returns +1 if y in [1, (p-1)/2], -1 if y > (p-1)/2, 0 if y == 0,
 * where y = (-b_signed - a * b) mod p and u = (b_signed + a * b) mod p.
 * Proven over all 2^768 triples (b_signed, a, b) in [0, p-1] x [0, 2^256-1]^2:
 *   (uint32_t)(u.d[7] - w7) in [0, 1977] <= 2048.
 * Single 3-inst guard ((w7 + 2048u) & 0x7FFFFFFFu) <= 2048u resolves 99.9999046%
 * of steps in 20 carry-free 32-bit IMAD/IMAD.HI instructions (0 Layer-2 code, <1e-6 cold fb)! */
__device__ __forceinline__ int fe_limb7_msb_sign_walk_dev(
    const Fe256 &b_signed,
    const Fe256 &a,
    const Fe256 &b,
    Fe256 *g_fb_scratch,
    uint32_t scratch_tid
) {
    const uint32_t a0 = a.d[0], a1 = a.d[1], a2 = a.d[2], a3 = a.d[3];
    const uint32_t a4 = a.d[4], a5 = a.d[5], a6 = a.d[6], a7 = a.d[7];
    const uint32_t b0 = b.d[0], b1 = b.d[1], b2 = b.d[2], b3 = b.d[3];
    const uint32_t b4 = b.d[4], b5 = b.d[5], b6 = b.d[6], b7 = b.d[7];

    uint32_t w7 = b_signed.d[7]
                + a0 * b7 + a1 * b6 + a2 * b5 + a3 * b4
                + a4 * b3 + a5 * b2 + a6 * b1 + a7 * b0
                + __umulhi(a0, b6) + __umulhi(a1, b5) + __umulhi(a2, b4)
                + __umulhi(a3, b3) + __umulhi(a4, b2) + __umulhi(a5, b1)
                + __umulhi(a6, b0) + __umulhi(a6, b7) + __umulhi(a7, b6);
    const uint32_t p77_lo = a7 * b7;
    const uint32_t p77_hi = __umulhi(a7, b7);
    w7 += p77_lo + p77_hi * 977u + __umulhi(p77_lo, 977u);

    if (__builtin_expect(((w7 + 2048u) & 0x7FFFFFFFu) <= 2048u, 0)) {
        Fe256 *slot = g_fb_scratch + (size_t)scratch_tid * 3u;
        slot[0] = b_signed;
        slot[1] = a;
        slot[2] = b;
        return fe_kronecker_2layer_msb_sign_dev_cold_fb(slot);
    }
    return (w7 >= 0x80000000u) ? 1 : -1;
}

/* ==================== Fixed-Orientation 128-bit Hot State Packing (p140-v4 Wormhole V2!) ==================== */
/* uint4 hot = { lo103[31:0], lo103[63:32], lo103[95:64],
 *               lo103[102:96] | mode(3)<<7 | step_neg(1)<<10 | eps_neg(1)<<11 | esc_att(2)<<12 | i_cur(6)<<14 | j_next(6)<<20 }
 * S_abs = (shi32 << 103) + lo103 - 2^102,  delta_L = eps_neg ? -S_abs : +S_abs.
 * Midpoint-biased by 2^102 -> carry/borrow into rare w_shi32 occurs on only ~0.13% of steps! */
#define KNG_HOT_LO7_MASK 0x7Fu
#define KNG_HOT_LO7_BIAS 0x40u

__host__ __device__ __forceinline__ uint32_t kng_hot_pack_w(
    uint32_t lo7,
    uint32_t mode,
    uint32_t step_neg,
    uint32_t eps_neg,
    uint32_t esc_att,
    uint32_t i_cur,
    uint32_t j_next
) {
    return (lo7 & 0x7Fu)
         | ((mode & 0x7u) << 7u)
         | ((step_neg & 0x1u) << 10u)
         | ((eps_neg & 0x1u) << 11u)
         | ((esc_att & 0x3u) << 12u)
         | ((i_cur & 0x3Fu) << 14u)
         | ((j_next & 0x3Fu) << 20u);
}

__host__ __device__ __forceinline__ uint32_t kng_hot_lo7(uint32_t w)      { return w & 0x7Fu; }
__host__ __device__ __forceinline__ uint32_t kng_hot_mode(uint32_t w)     { return (w >> 7u) & 0x7u; }
__host__ __device__ __forceinline__ uint32_t kng_hot_step_neg(uint32_t w) { return (w >> 10u) & 0x1u; }
__host__ __device__ __forceinline__ uint32_t kng_hot_eps_neg(uint32_t w)  { return (w >> 11u) & 0x1u; }
__host__ __device__ __forceinline__ uint32_t kng_hot_esc_att(uint32_t w)  { return (w >> 12u) & 0x3u; }
__host__ __device__ __forceinline__ uint32_t kng_hot_i_cur(uint32_t w)    { return (w >> 14u) & 0x3Fu; }
__host__ __device__ __forceinline__ uint32_t kng_hot_j_next(uint32_t w)   { return (w >> 20u) & 0x3Fu; }

__host__ __device__ __forceinline__ uint4 kng_hot_dead_u4() {
    return make_uint4(0u, 0u, 0u, kng_hot_pack_w(0u, KNG_MODE_DEAD, 0u, 0u, 0u, 0u, 0u));
}

/* ==================== 15-Phase 64-bit Wormhole Hot State + 10-bit Jump Log (m=2 / m=4) ==================== */
/* uint2 hot64 (24 control bits + 4 x 10-bit signed jump codes = 64 bits exact):
 *   .x = i_cur[5:0] | j_next[11:6] | esc_att[13:12] | step_neg[14] | mode[22:20] | eps_neg[23] | code3_hi8[31:24]
 *   .y = code0[9:0] | code1[19:10] | code2[29:20] | code3_lo2[31:30]
 * Each 10-bit code packs j_store[5:0] (0..51 = jump idx, 63 = 0-M bounce no-op) | (eps_in << 9). */

__host__ __device__ __forceinline__ uint32_t kng_hot64_i_cur(uint32_t x)    { return x & 0x3Fu; }
__host__ __device__ __forceinline__ uint32_t kng_hot64_j_next(uint32_t x)   { return (x >> 6u) & 0x3Fu; }
__host__ __device__ __forceinline__ uint32_t kng_hot64_esc_att(uint32_t x)  { return (x >> 12u) & 0x3u; }
__host__ __device__ __forceinline__ uint32_t kng_hot64_step_neg(uint32_t x) { return (x >> 14u) & 0x1u; }
__host__ __device__ __forceinline__ uint32_t kng_hot64_mode(uint32_t x)     { return (x >> 20u) & 0x7u; }
__host__ __device__ __forceinline__ uint32_t kng_hot64_eps_neg(uint32_t x)  { return (x >> 23u) & 0x1u; }

__host__ __device__ __forceinline__ uint32_t kng_hot64_pack_ctrl(
    uint32_t i_cur,
    uint32_t j_next,
    uint32_t esc_att,
    uint32_t step_neg,
    uint32_t mode,
    uint32_t eps_neg
) {
    return (i_cur & 0x3Fu)
         | ((j_next & 0x3Fu) << 6u)
         | ((esc_att & 0x3u) << 12u)
         | ((step_neg & 0x1u) << 14u)
         | ((mode & 0x7u) << 20u)
         | ((eps_neg & 0x1u) << 23u);
}

__host__ __device__ __forceinline__ uint2 kng_hot64_make_empty(
    uint32_t i_cur,
    uint32_t j_next,
    uint32_t esc_att,
    uint32_t step_neg,
    uint32_t mode,
    uint32_t eps_neg
) {
    return make_uint2(kng_hot64_pack_ctrl(i_cur, j_next, esc_att, step_neg, mode, eps_neg), 0u);
}

__host__ __device__ __forceinline__ uint2 kng_hot64_dead() {
    return make_uint2(KNG_MODE_DEAD << 20u, 0u);
}

/* ==================== Pass 1: Separate Spawn & Project Kernel ==================== */

template <KngLayoutMode LAYOUT, uint32_t BLOCK_THREADS>
__global__ __launch_bounds__(BLOCK_THREADS, 1)
void k_spawn_and_project(
    CudaWalkParams params,
    const uint32_t *__restrict__ lut,
    const uint32_t *__restrict__ sched,
    uint4 *__restrict__ w_pts,
    uint32_t *__restrict__ w_meta,
    uint4 *__restrict__ w_hot128,
    uint2 *__restrict__ w_hot64,
    int32_t *__restrict__ w_shi32,
    uint4 *__restrict__ w_rare,
    kng_output_ring_t *__restrict__ dp_out
) {
    constexpr uint32_t NUM_WARPS = BLOCK_THREADS / 32u;
    __shared__ Fe256 s_warp_roots[NUM_WARPS];
    __shared__ uint32_t s_any_need;

    const uint32_t tid          = threadIdx.x;
    const uint32_t stride       = params.num_walkers;
    const uint32_t w_off        = params.walker_offset;
    const uint32_t w_chunk      = params.walker_chunk;
    if (w_chunk == 0u || w_off >= stride) return;
    const uint32_t chunk_end    = (w_chunk <= stride - w_off) ? w_chunk : (stride - w_off);
    const uint32_t stride_chunk = gridDim.x * BLOCK_THREADS;
    const uint32_t idx_base     = blockIdx.x * BLOCK_THREADS + tid;
    const uint32_t b_cnt        = (chunk_end + stride_chunk - 1u) / stride_chunk;

    if (tid == 0u) s_any_need = 0u;
    __syncthreads();

    uint32_t local_need = 0u;
    for (uint32_t b = 0u; b < b_cnt; ++b) {
        uint32_t lidx = b * stride_chunk + idx_base;
        if (lidx < chunk_end) {
            uint32_t idx = w_off + lidx;
            uint32_t mode;
            if constexpr (LAYOUT == KNG_LAYOUT_M1_LINEAR) {
#if KNG_M1_WARP_TILED_PTS
                mode = kng_hot_mode(hot128_slot_m1(w_pts, idx)->w);
#else
                mode = kng_hot_mode(w_hot128[idx].w);
#endif
            } else {
                mode = kng_hot64_mode(w_hot64[idx].x);
            }
            uint32_t m = w_meta[(size_t)KNG_META_FLAGS * stride + idx];
            if (mode == KNG_MODE_DEAD || kng_flag_needs_proj(m) != 0u) {
                local_need = 1u;
            }
        }
    }
    if (local_need != 0u) atomicOr(&s_any_need, 1u);
    __syncthreads();
    if (s_any_need == 0u) return;

    uint32_t loc_seed = 0u;
    for (uint32_t b = 0u; b < b_cnt; ++b) {
        uint32_t lidx = b * stride_chunk + idx_base;
        if (lidx < chunk_end) {
            uint32_t idx = w_off + lidx;
            uint32_t mode;
            if constexpr (LAYOUT == KNG_LAYOUT_M1_LINEAR) {
#if KNG_M1_WARP_TILED_PTS
                mode = kng_hot_mode(hot128_slot_m1(w_pts, idx)->w);
#else
                mode = kng_hot_mode(w_hot128[idx].w);
#endif
            } else {
                mode = kng_hot64_mode(w_hot64[idx].x);
            }
            uint32_t m = w_meta[(size_t)KNG_META_FLAGS * stride + idx];
            if (mode == KNG_MODE_DEAD && kng_flag_needs_proj(m) == 0u) {
                loc_seed += spawn_walker_dev<LAYOUT>(idx, params, lut, sched, w_pts, w_meta);
            }
        }
    }
    #pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) {
        loc_seed += __shfl_down_sync(0xFFFFFFFFu, loc_seed, mask);
    }
    if ((tid & 31u) == 0u && loc_seed != 0u) {
        atomicAdd(&dp_out->seed_steps, loc_seed);
    }

    Fe256 acc = fe_one_dev();
    for (uint32_t b = 0u; b < b_cnt; ++b) {
        uint32_t lidx = b * stride_chunk + idx_base;
        bool in_chunk = (lidx < chunk_end);
        uint32_t idx  = w_off + lidx;
        Fe256 dz = fe_one_dev();
        if (in_chunk) {
            uint32_t m = w_meta[(size_t)KNG_META_FLAGS * stride + idx];
            if (kng_flag_needs_proj(m) != 0u) {
                dz = load_pts<LAYOUT>(w_pts, KNG_PTS_WZ, stride, idx);
                if (fe_is_zero_dev(dz)) dz = fe_one_dev();
            }
        }
        if (b == 0u) {
            acc = dz;
        } else {
            if (in_chunk) store_pts<LAYOUT>(w_pts, KNG_PTS_PREF, stride, idx, acc);
            acc = fe_mul_tpl<0>(acc, dz);
        }
    }

    Fe256 inv_all = block_batch_inv<BLOCK_THREADS>(acc, s_warp_roots);

    for (int b = (int)b_cnt - 1; b >= 0; --b) {
        uint32_t lidx = (uint32_t)b * stride_chunk + idx_base;
        bool in_chunk = (lidx < chunk_end);
        uint32_t idx  = w_off + lidx;
        Fe256 dz = fe_one_dev();
        bool needs_p = false, was_z = false;
        if (in_chunk) {
            uint32_t m = w_meta[(size_t)KNG_META_FLAGS * stride + idx];
            needs_p = (kng_flag_needs_proj(m) != 0u);
            if (needs_p) {
                dz = load_pts<LAYOUT>(w_pts, KNG_PTS_WZ, stride, idx);
                was_z = fe_is_zero_dev(dz);
                if (was_z) dz = fe_one_dev();
            }
        }

        Fe256 inv_b;
        if (b > 0) {
            Fe256 p = in_chunk ? load_pts<LAYOUT>(w_pts, KNG_PTS_PREF, stride, idx) : fe_one_dev();
            inv_b   = fe_mul_tpl<0>(inv_all, p);
            inv_all = fe_mul_tpl<0>(inv_all, dz);
        } else {
            inv_b = inv_all;
        }

        if (in_chunk && needs_p) {
            auto mark_dead = [&]() {
                if constexpr (LAYOUT == KNG_LAYOUT_M1_LINEAR) {
                    (void)w_hot64;
#if KNG_M1_WARP_TILED_PTS
                    *hot128_slot_m1(w_pts, idx) = kng_hot_dead_u4();
#else
                    w_hot128[idx] = kng_hot_dead_u4();
#endif
                    if (w_shi32) w_shi32[idx] = 0;
                } else {
                    (void)w_shi32;
                    if (w_hot128) w_hot128[idx] = make_uint4(0u, 0u, 0u, 0u);
                    w_hot64[idx]  = kng_hot64_dead();
                }
                w_meta[(size_t)KNG_META_FLAGS * stride + idx] = kng_dead_flags();
            };

            if (was_z) {
                mark_dead();
            } else {
                Fe256 z2 = fe_sqr_tpl<0>(inv_b);
                Fe256 z3 = fe_mul_tpl<0>(z2, inv_b);
                Fe256 wx = fe_mul_tpl<1>(load_pts<LAYOUT>(w_pts, KNG_PTS_WX, stride, idx), z2);
                Fe256 wy = fe_mul_tpl<1>(load_pts<LAYOUT>(w_pts, KNG_PTS_WY, stride, idx), z3);
                if (fe_is_zero_dev(wy)) {
                    mark_dead();
                } else {
                    uint32_t mflags  = w_meta[(size_t)KNG_META_FLAGS * stride + idx];
                    int32_t  a0      = kng_flag_a0(mflags);
                    uint32_t eps_neg = fe_le_half_p_dev(wy) ? 0u : 1u;
                    if (eps_neg != 0u) fe_neg_norm_nz(wy);

                    Fe256 jx0 = load_lut_fe(lut, 0u);
                    uint32_t i_cur = fe_eq_prenorm_dev(wx, jx0) ? 1u : 0u;
                    if (i_cur != 0u && fe_eq_prenorm_dev(wx, load_lut_fe(lut, 8u))) {
                        mark_dead();
                    } else {
                        uint32_t j_next = kng_wh_main_j(wx.d[2], wx.d[3]);
                        store_pts<LAYOUT>(w_pts, KNG_PTS_WX, stride, idx, wx);
                        store_pts<LAYOUT>(w_pts, KNG_PTS_WY, stride, idx, wy);
                        store_meta_u128(w_meta, KNG_META_DL0, stride, idx, u128_zero_dev());
                        w_meta[(size_t)KNG_META_FLAGS * stride + idx] =
                            kng_pack_flags_wh(KNG_MODE_NORM, 1u, eps_neg, a0, 0u, i_cur, j_next, 1u);
                    }
                }
            }
        }
    }

    /* Pass 1B: Batch-invert (wx - J_x[i_cur]) to bootstrap implicit chord slope wlam */
    __syncthreads();
    const Fe256 jx0_b = load_lut_fe(lut, 0u);
    const Fe256 jx1_b = load_lut_fe(lut, 8u);
    const Fe256 jy0_b = load_lut_fe(lut, 4096u);
    const Fe256 jy1_b = load_lut_fe(lut, 4104u);

    Fe256 acc2 = fe_one_dev();
    for (uint32_t b = 0u; b < b_cnt; ++b) {
        uint32_t lidx = b * stride_chunk + idx_base;
        bool in_chunk = (lidx < chunk_end);
        uint32_t idx  = w_off + lidx;
        Fe256 dx0 = fe_one_dev();
        if (in_chunk) {
            uint32_t m = w_meta[(size_t)KNG_META_FLAGS * stride + idx];
            if (kng_flag_needs_proj(m) != 0u) {
                Fe256 wx = load_pts<LAYOUT>(w_pts, KNG_PTS_WX, stride, idx);
                uint32_t i_cur = kng_flag_i_cur(m);
                dx0 = fe_sub_dev(wx, (i_cur != 0u) ? jx1_b : jx0_b);
                if (fe_is_zero_dev(dx0)) dx0 = fe_one_dev();
            }
        }
        if (b == 0u) {
            acc2 = dx0;
        } else {
            if (in_chunk) store_pts<LAYOUT>(w_pts, KNG_PTS_PREF, stride, idx, acc2);
            acc2 = fe_mul_tpl<0>(acc2, dx0);
        }
    }

    Fe256 inv_dx_all = block_batch_inv<BLOCK_THREADS>(acc2, s_warp_roots);

    for (int b = (int)b_cnt - 1; b >= 0; --b) {
        uint32_t lidx = (uint32_t)b * stride_chunk + idx_base;
        bool in_chunk = (lidx < chunk_end);
        uint32_t idx  = w_off + lidx;
        Fe256 dx0 = fe_one_dev();
        Fe256 wx  = fe_zero_dev();
        uint32_t m = 0u;
        bool needs_p = false, was_dxz = false;
        if (in_chunk) {
            m = w_meta[(size_t)KNG_META_FLAGS * stride + idx];
            needs_p = (kng_flag_needs_proj(m) != 0u);
            if (needs_p) {
                wx = load_pts<LAYOUT>(w_pts, KNG_PTS_WX, stride, idx);
                uint32_t i_cur = kng_flag_i_cur(m);
                dx0 = fe_sub_dev(wx, (i_cur != 0u) ? jx1_b : jx0_b);
                was_dxz = fe_is_zero_dev(dx0);
                if (was_dxz) dx0 = fe_one_dev();
            }
        }

        Fe256 inv_dx0;
        if (b > 0) {
            Fe256 p    = in_chunk ? load_pts<LAYOUT>(w_pts, KNG_PTS_PREF, stride, idx) : fe_one_dev();
            inv_dx0    = fe_mul_tpl<0>(inv_dx_all, p);
            inv_dx_all = fe_mul_tpl<0>(inv_dx_all, dx0);
        } else {
            inv_dx0 = inv_dx_all;
        }

        if (in_chunk && needs_p) {
            if (was_dxz) {
                if constexpr (LAYOUT == KNG_LAYOUT_M1_LINEAR) {
#if KNG_M1_WARP_TILED_PTS
                    *hot128_slot_m1(w_pts, idx) = kng_hot_dead_u4();
#else
                    w_hot128[idx] = kng_hot_dead_u4();
#endif
                    if (w_shi32) w_shi32[idx] = 0;
                } else {
                    if (w_hot128) w_hot128[idx] = make_uint4(0u, 0u, 0u, 0u);
                    w_hot64[idx] = kng_hot64_dead();
                }
                w_meta[(size_t)KNG_META_FLAGS * stride + idx] = kng_dead_flags();
            } else {
                Fe256    wy      = load_pts<LAYOUT>(w_pts, KNG_PTS_WY, stride, idx);
                int32_t  a0      = kng_flag_a0(m);
                uint32_t eps_neg = kng_flag_eps_neg(m);
                uint32_t i_cur   = kng_flag_i_cur(m);
                uint32_t j_next  = kng_flag_j_next(m);
                Fe256    dy0     = fe_sub_dev(wy, (i_cur != 0u) ? jy1_b : jy0_b);
                Fe256    wlam    = fe_mul_tpl<1>(dy0, inv_dx0);

                store_pts<LAYOUT>(w_pts, KNG_PTS_WLAM, stride, idx, wlam);

                if constexpr (LAYOUT == KNG_LAYOUT_M1_LINEAR) {
                    uint4 h0 = make_uint4(0u, 0u, 0u,
                        kng_hot_pack_w(KNG_HOT_LO7_BIAS, KNG_MODE_NORM, 1u, eps_neg, 0u, i_cur, j_next));
#if KNG_M1_WARP_TILED_PTS
                    *hot128_slot_m1(w_pts, idx) = h0;
#else
                    w_hot128[idx] = h0;
#endif
                    if (w_shi32) w_shi32[idx] = 0;
                } else {
                    if (w_hot128) w_hot128[idx] = make_uint4(0u, 0u, 0u, 0u);
                    w_hot64[idx] = kng_hot64_make_empty(i_cur, j_next, 0u, 1u, KNG_MODE_NORM, eps_neg);
                }

                uint64_t st64  = kng_wh_state64(wx.d[0], wx.d[1], j_next, 0u);
                uint32_t st_lo = (uint32_t)st64;
                uint32_t st_hi = (uint32_t)(st64 >> 32);
                w_rare[idx]                  = make_uint4(st_lo, st_hi, st_lo, st_hi);
                w_rare[(size_t)stride + idx] = make_uint4(1u << 27u, 0u, 0u, 0u);
                w_meta[(size_t)KNG_META_FLAGS  * stride + idx] =
                    kng_pack_flags_wh(KNG_MODE_NORM, 1u, eps_neg, a0, 0u, i_cur, j_next, 0u);
                w_meta[(size_t)KNG_META_RARE_7 * stride + idx] = 0u;
                w_meta[(size_t)KNG_META_RARE_8 * stride + idx] = 0u;
            }
        }
    }
}

template <KngLayoutMode LAYOUT>
__global__ void k_mark_range_dead(
    uint32_t nw,
    uint32_t walker_offset,
    uint32_t walker_count,
    uint32_t *__restrict__ w_meta,
    uint4 *__restrict__ w_hot128,
    uint2 *__restrict__ w_hot64,
    uint2 *__restrict__ w_jlog64,
    int32_t *__restrict__ w_shi32,
    uint4 *__restrict__ w_rare
) {
    uint32_t local_i = blockIdx.x * blockDim.x + threadIdx.x;
    if (local_i >= walker_count) return;
    uint32_t idx = walker_offset + local_i;
    for (uint32_t pl = 0u; pl < KNG_META_RNG_LO; ++pl) {
        w_meta[(size_t)pl * nw + idx] = (pl == KNG_META_FLAGS)
            ? kng_dead_flags()
            : 0u;
    }
    w_rare[idx]              = make_uint4(0u, 0u, 0u, 0u);
    w_rare[(size_t)nw + idx] = make_uint4(0u, 0u, 0u, 0u);
    if constexpr (LAYOUT == KNG_LAYOUT_M1_LINEAR) {
        (void)w_hot64;
        (void)w_jlog64;
        *hot128_slot_m1(w_hot128, idx) = kng_hot_dead_u4();
        if (w_shi32) w_shi32[idx] = 0;
    } else {
        (void)w_shi32;
        w_hot128[idx]              = make_uint4(0u, 0u, 0u, 0u);
        w_hot64[idx]               = kng_hot64_dead();
        w_jlog64[idx]              = make_uint2(0u, 0u);
        w_jlog64[(size_t)nw + idx] = make_uint2(0u, 0u);
    }
}

/* ==================== Cold Out-of-Line Helpers (Keep k_walk_batch 0-Spill!) ==================== */

__device__ __forceinline__ uint32_t reserve_bounded_slot(uint32_t *counter, uint32_t cap) {
    uint32_t cur = atomicAdd(counter, 0u);
    while (cur < cap) {
        uint32_t prev = atomicCAS(counter, cur, cur + 1u);
        if (prev == cur) return cur;
        cur = prev;
    }
    return cap;
}

__device__ __noinline__ bool emit_dp_cold(
    uint32_t sched_L,
    uint32_t k_br_mask,
    const uint32_t *__restrict__ w_meta,
    const int32_t *__restrict__ w_shi32,
    const uint4 *__restrict__ w_rare,
    kng_output_ring_t *__restrict__ dp_out,
    uint32_t stride,
    uint32_t idx,
    Fe256 rx,
    uint32_t eps_neg,
    uint32_t n0,
    uint32_t n1,
    uint32_t n2,
    uint32_t nl3,
    int32_t dp_cy,
    uint32_t is_micro
) {
    uint32_t slot = 0u;
    if (is_micro == 0u) {
        uint32_t full_idx = reserve_bounded_slot(&dp_out->dp_count, KNG_FULL_DP_RING_CAP);
        if (full_idx >= KNG_FULL_DP_RING_CAP) {
            atomicAdd(&dp_out->pad1, 1u);
            return false;
        }
        slot = full_idx;
    } else {
        uint32_t micro_idx = reserve_bounded_slot(&dp_out->micro_count, KNG_MICRO_DP_RING_CAP);
        if (micro_idx >= KNG_MICRO_DP_RING_CAP) {
            return false;
        }
        slot = KNG_FULL_DP_RING_CAP + micro_idx;
    }
    int32_t shi32 = w_shi32[idx] + dp_cy;
    U128 s_abs;
    s_abs.w[0] = n0;
    s_abs.w[1] = n1;
    s_abs.w[2] = n2;
    s_abs.w[3] = ((uint32_t)shi32 << 7u) + nl3 - 64u;
    U128 delta_l = eps_neg ? u128_neg_dev(s_abs) : s_abs;

    int32_t a0 = kng_flag_a0(w_meta[(size_t)KNG_META_FLAGS * stride + idx]);
    S192 s0    = load_meta_s192(w_meta, KNG_META_S0_0, stride, idx);
    S192 s_cur = reconstruct_s192_dev(s0, eps_neg, delta_l, sched_L);
    int32_t a_cur = eps_neg ? -a0 : a0;
    uint4 r1 = w_rare[(size_t)stride + idx];
    uint64_t trl = ((uint64_t)r1.z << 32) | (uint64_t)r1.y;
    uint64_t steps = (trl * ((uint64_t)k_br_mask + 1ULL)) + 1ULL;
    kng_dp_record_t rec;
    #pragma unroll
    for (int i = 0; i < 8; ++i) rec.x.d[i] = rx.d[i];
    #pragma unroll
    for (int i = 0; i < 6; ++i) rec.s.w[i] = s_cur.w[i];
    rec.a_cur     = a_cur;
    rec.walker_id = idx;
    rec.steps_lo  = (uint32_t)(steps & 0xFFFFFFFFULL);
    rec.steps_hi  = (uint32_t)(steps >> 32);
    rec.is_micro  = is_micro;
    rec.pad1      = 0u;
    dp_out->dps[slot] = rec;
    return true;
}

/* Returns packed (next_mode | (j_next_out << 8u)) by value -> 0 B caller stack frame! */
__device__ __noinline__ uint32_t step_canon_or_rare_cold(
    uint64_t max_trail_ticks,
    uint32_t *__restrict__ w_meta,
    uint4 *__restrict__ w_rare,
    kng_output_ring_t *__restrict__ dp_out,
    uint32_t stride,
    uint32_t idx,
    uint32_t mode,
    uint32_t j_next,
    uint32_t esc_att,
    uint32_t cur_x0,
    uint32_t cur_x1,
    bool do_rare
) {
    uint64_t st64      = kng_wh_state64(cur_x0, cur_x1, j_next, esc_att);
    uint32_t st_lo     = (uint32_t)st64;
    uint32_t st_hi     = (uint32_t)(st64 >> 32);
    uint32_t next_mode = mode;
    uint32_t j_out     = j_next;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint64_t pol_first = 0ULL;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol_first));
    auto ld_rare = [pol_first](const uint4 *ptr) -> uint4 {
        uint4 v;
        asm volatile("ld.global.cs.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
            : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
            : "l"(ptr), "l"(pol_first));
        return v;
    };
    auto st_rare = [pol_first](uint4 *ptr, uint4 v) {
        asm volatile("st.global.cs.L2::cache_hint.v4.u32 [%0], {%1,%2,%3,%4}, %5;"
            :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "l"(pol_first)
            : "memory");
    };
#else
    auto ld_rare = [](const uint4 *ptr) -> uint4 { return __ldcg(ptr); };
    auto st_rare = [](uint4 *ptr, uint4 v) { __stcg(ptr, v); };
#endif
    uint4 r0 = ld_rare(&w_rare[idx]);
    uint4 r1 = ld_rare(&w_rare[(size_t)stride + idx]);

    if (mode == KNG_MODE_CANON_ESC) {
        if (do_rare) {
            uint64_t trl = (((uint64_t)r1.z << 32) | (uint64_t)r1.y) + 1ULL;
            if (max_trail_ticks > 0ULL && trl >= max_trail_ticks) {
                atomicAdd(&dp_out->ovf_respawns, 1u);
                return KNG_MODE_DEAD;
            }
            r1.y = (uint32_t)trl;
            r1.z = (uint32_t)(trl >> 32);
        }
        uint32_t reentry = (r1.x >> 16u) & 31u;
        st_rare(&w_rare[idx],                  make_uint4(st_lo, st_hi, st_lo, st_hi));
        st_rare(&w_rare[(size_t)stride + idx], make_uint4((reentry << 16u) | (1u << 27u), r1.y, r1.z, 0u));
        return KNG_MODE_NORM | (j_out << 8u);
    }

    if (mode == KNG_MODE_CANON_FIND) {
        uint32_t cy_steps = (r1.x & 0xffffu) + 1u;
        uint32_t reentry  = (r1.x >> 16u) & 31u;
        uint64_t tort_s   = ((uint64_t)r0.y << 32) | (uint64_t)r0.x;
        uint64_t tort_f   = ((uint64_t)r0.w << 32) | (uint64_t)r0.z;
        if (st64 < tort_f) {
            tort_f = st64;
            r0.z = st_lo;
            r0.w = st_hi;
        }
        if (st64 == tort_s) {
            uint64_t hist = ((uint64_t)w_meta[(size_t)KNG_META_RARE_8 * stride + idx] << 32)
                          | (uint64_t)w_meta[(size_t)KNG_META_RARE_7 * stride + idx];
            uint32_t h21  = ((uint32_t)((tort_f ^ (tort_f >> 21) ^ (tort_f >> 42)) & 0x1fffffu)) | 1u;
            uint32_t h0   = (uint32_t)(hist & 0x1fffffu);
            uint32_t h1   = (uint32_t)((hist >> 21) & 0x1fffffu);
            uint32_t h2   = (uint32_t)((hist >> 42) & 0x1fffffu);
            if (h21 == h0 || h21 == h1 || h21 == h2) {
                reentry = (reentry + 1u) & 31u;
            } else {
                reentry = 0u;
            }
            if (h21 != h0) {
                hist = ((hist << 21) | (uint64_t)h21) & 0x7fffffffffffffffULL;
                w_meta[(size_t)KNG_META_RARE_7 * stride + idx] = (uint32_t)hist;
                w_meta[(size_t)KNG_META_RARE_8 * stride + idx] = (uint32_t)(hist >> 32);
            }
            if (st64 == tort_f) {
                next_mode = KNG_MODE_CANON_ESC;
            } else {
                next_mode = KNG_MODE_CANON_SEEK;
                cy_steps  = 0u;
            }
            r1.x = (cy_steps & 0xffffu) | (reentry << 16u);
        } else if (cy_steps >= 512u) {
            next_mode = KNG_MODE_NORM;
            r0   = make_uint4(st_lo, st_hi, st_lo, st_hi);
            r1.x = (reentry << 16u) | (1u << 27u);
        } else {
            r1.x = (cy_steps & 0xffffu) | (reentry << 16u);
        }
        if (do_rare) {
            uint64_t trl = (((uint64_t)r1.z << 32) | (uint64_t)r1.y) + 1ULL;
            r1.y = (uint32_t)trl;
            r1.z = (uint32_t)(trl >> 32);
            if (max_trail_ticks > 0ULL && trl >= max_trail_ticks) {
                st_rare(&w_rare[idx],                  r0);
                st_rare(&w_rare[(size_t)stride + idx], r1);
                atomicAdd(&dp_out->ovf_respawns, 1u);
                return KNG_MODE_DEAD;
            }
        }
        if (next_mode == KNG_MODE_CANON_ESC) {
            j_out = kng_wh_brent_j(cur_x0, cur_x1, reentry);
        }
        st_rare(&w_rare[idx],                  r0);
        st_rare(&w_rare[(size_t)stride + idx], r1);
        return next_mode | (j_out << 8u);
    }

    if (mode == KNG_MODE_CANON_SEEK) {
        uint32_t cy_steps = (r1.x & 0xffffu) + 1u;
        uint32_t reentry  = (r1.x >> 16u) & 31u;
        uint64_t tort_f   = ((uint64_t)r0.w << 32) | (uint64_t)r0.z;
        if (st64 == tort_f) {
            next_mode = KNG_MODE_CANON_ESC;
            r1.x = (cy_steps & 0xffffu) | (reentry << 16u);
        } else if (cy_steps >= 512u) {
            next_mode = KNG_MODE_NORM;
            r0   = make_uint4(st_lo, st_hi, st_lo, st_hi);
            r1.x = (reentry << 16u) | (1u << 27u);
        } else {
            r1.x = (cy_steps & 0xffffu) | (reentry << 16u);
        }
        if (do_rare) {
            uint64_t trl = (((uint64_t)r1.z << 32) | (uint64_t)r1.y) + 1ULL;
            r1.y = (uint32_t)trl;
            r1.z = (uint32_t)(trl >> 32);
            if (max_trail_ticks > 0ULL && trl >= max_trail_ticks) {
                st_rare(&w_rare[idx],                  r0);
                st_rare(&w_rare[(size_t)stride + idx], r1);
                atomicAdd(&dp_out->ovf_respawns, 1u);
                return KNG_MODE_DEAD;
            }
        }
        if (next_mode == KNG_MODE_CANON_ESC) {
            j_out = kng_wh_brent_j(cur_x0, cur_x1, reentry);
        }
        st_rare(&w_rare[idx],                  r0);
        st_rare(&w_rare[(size_t)stride + idx], r1);
        return next_mode | (j_out << 8u);
    }

    if (do_rare) {
        uint64_t trl = (((uint64_t)r1.z << 32) | (uint64_t)r1.y) + 1ULL;
        if (__builtin_expect(max_trail_ticks > 0ULL && trl >= max_trail_ticks, 0)) {
            atomicAdd(&dp_out->ovf_respawns, 1u);
            return KNG_MODE_DEAD;
        }
        uint32_t blam     = (r1.x & 0xffffu) + 1u;
        uint32_t reentry  = (r1.x >> 16u) & 31u;
        uint32_t bpow_exp = (r1.x >> 27u) & 31u;
        uint64_t tort_s   = ((uint64_t)r0.y << 32) | (uint64_t)r0.x;
        uint64_t tort_f   = ((uint64_t)r0.w << 32) | (uint64_t)r0.z;
        if (__builtin_expect(st64 == tort_f || st64 == tort_s, 0)) {
            st_rare(&w_rare[idx],                  make_uint4(st_lo, st_hi, st_lo, st_hi));
            st_rare(&w_rare[(size_t)stride + idx], make_uint4(reentry << 16u, (uint32_t)trl, (uint32_t)(trl >> 32), 0u));
            return KNG_MODE_CANON_FIND | (j_out << 8u);
        }
        bool write_r0 = false;
        if ((trl & 7ULL) == 0ULL) {
            r0.z = st_lo;
            r0.w = st_hi;
            write_r0 = true;
        }
        if (blam >= (1u << bpow_exp)) {
            r0.x = st_lo;
            r0.y = st_hi;
            write_r0 = true;
            bpow_exp = (bpow_exp >= 9u) ? 1u : (bpow_exp + 1u);
            blam = 0u;
        }
        if (write_r0) st_rare(&w_rare[idx], r0);
        uint32_t nr4 = (blam & 0xffffu) | (reentry << 16u) | ((bpow_exp & 31u) << 27u);
        st_rare(&w_rare[(size_t)stride + idx], make_uint4(nr4, (uint32_t)trl, (uint32_t)(trl >> 32), 0u));
    }

    return next_mode | (j_out << 8u);
}

/* ==================== Pass 2: High-Throughput 0-Spill Wormhole V2 + Limb-7 Walk Kernels ==================== */

__device__ __forceinline__ bool dev_thresh_hit(const Fe256 &x, uint32_t hi, uint32_t lo) {
    return (x.d[5] < hi) || (x.d[5] == hi && x.d[4] < lo);
}

__device__ __forceinline__ void add_signed_u128_limbs(
    uint4 &sa, uint32_t jm0, uint32_t jm1, uint32_t jm2, uint32_t jm3, uint32_t neg
) {
    uint32_t sm = 0u - neg;
    uint32_t x0 = jm0 ^ sm, x1 = jm1 ^ sm, x2 = jm2 ^ sm, x3 = jm3 ^ sm;
    asm(
        "{\n\t"
        ".reg .u32 _cf;\n\t"
        "add.cc.u32  _cf, %8, 1;\n\t"
        "addc.cc.u32 %0,  %0, %4;\n\t"
        "addc.cc.u32 %1,  %1, %5;\n\t"
        "addc.cc.u32 %2,  %2, %6;\n\t"
        "addc.u32    %3,  %3, %7;\n\t"
        "}\n\t"
        : "+r"(sa.x), "+r"(sa.y), "+r"(sa.z), "+r"(sa.w)
        : "r"(x0), "r"(x1), "r"(x2), "r"(x3), "r"(sm)
    );
}

__device__ __forceinline__ void add_lut_jump_u128(
    uint4 &sa, const uint32_t *__restrict__ lut, uint32_t j, uint32_t neg
) {
    if (j >= KNG_LUT_TOT) return;
    U128 lm;
    if (j < KNG_JUMP_COUNT) {
        lm = load_lut_u128(lut, 8192u + (size_t)j * 4u);
    } else if (j < KNG_HOT_JUMP_TOT) {
        lm = load_lut_u128(lut, 11264u + (size_t)(j - KNG_JUMP_COUNT) * 4u);
    } else {
        lm = load_lut_u128(lut, 12032u + (size_t)(j - KNG_HOT_JUMP_TOT) * 4u);
    }
    add_signed_u128_limbs(sa, lm.w[0], lm.w[1], lm.w[2], lm.w[3], neg);
}

__device__ __forceinline__ void add_smem_code_u128(
    uint4 &sa, uint32_t c, const uint32_t *s_jm
) {
    uint32_t j   = c & 0x3Fu;
    uint32_t neg = (c >> 9u) & 1u;
    if (__builtin_expect(j < KNG_LUT_TOT, 1)) {
        add_signed_u128_limbs(
            sa,
            s_jm[0u * KNG_LUT_TOT + j],
            s_jm[1u * KNG_LUT_TOT + j],
            s_jm[2u * KNG_LUT_TOT + j],
            s_jm[3u * KNG_LUT_TOT + j],
            neg);
    }
}

__device__ __forceinline__ void add_lut_jlog5_u128(
    uint4 &sa, const uint32_t *__restrict__ lut, uint2 jl
) {
    uint32_t c0 = jl.x & 1023u;
    uint32_t c1 = (jl.x >> 10u) & 1023u;
    uint32_t c2 = (jl.x >> 20u) & 1023u;
    uint32_t c3 = __funnelshift_r(jl.x, jl.y, 30u) & 1023u;
    uint32_t c4 = (jl.y >> 8u) & 1023u;
    add_lut_jump_u128(sa, lut, c0 & 0x3Fu, (c0 >> 9u) & 1u);
    add_lut_jump_u128(sa, lut, c1 & 0x3Fu, (c1 >> 9u) & 1u);
    add_lut_jump_u128(sa, lut, c2 & 0x3Fu, (c2 >> 9u) & 1u);
    add_lut_jump_u128(sa, lut, c3 & 0x3Fu, (c3 >> 9u) & 1u);
    add_lut_jump_u128(sa, lut, c4 & 0x3Fu, (c4 >> 9u) & 1u);
}

__device__ __noinline__ bool emit_dp_cold_sm75(
    uint32_t sched_L,
    uint32_t k_br_mask,
    uint32_t dp_thresh_hi,
    uint32_t dp_thresh_lo,
    uint32_t micro_dp_hi,
    uint32_t micro_dp_lo,
    uint32_t enable_micro_dp,
    const uint32_t *__restrict__ lut,
    const uint32_t *__restrict__ w_meta,
    const uint4 *__restrict__ w_hot128,
    const uint2 *__restrict__ w_jlog64,
    const uint4 *__restrict__ w_rare,
    kng_output_ring_t *__restrict__ dp_out,
    uint32_t stride,
    uint32_t idx,
    uint32_t phase,
    Fe256 rx,
    uint32_t hot_x,
    uint32_t hot_y,
    uint32_t cur_j,
    uint32_t cur_eps_in,
    uint32_t eps_out
) {
    bool is_full = dev_thresh_hit(rx, dp_thresh_hi, dp_thresh_lo);
    if (!is_full && (enable_micro_dp == 0u || !dev_thresh_hit(rx, micro_dp_hi, micro_dp_lo))) {
        return false;
    }
    uint32_t is_micro = is_full ? 0u : 1u;
    uint32_t slot = 0u;
    if (is_micro == 0u) {
        uint32_t full_idx = reserve_bounded_slot(&dp_out->dp_count, KNG_FULL_DP_RING_CAP);
        if (full_idx >= KNG_FULL_DP_RING_CAP) {
            atomicAdd(&dp_out->pad1, 1u);
            return false;
        }
        slot = full_idx;
    } else {
        uint32_t micro_idx = reserve_bounded_slot(&dp_out->micro_count, KNG_MICRO_DP_RING_CAP);
        if (micro_idx >= KNG_MICRO_DP_RING_CAP) {
            return false;
        }
        slot = KNG_FULL_DP_RING_CAP + micro_idx;
    }
    uint4 sa = w_hot128[idx];
    if (phase >= 5u) {
        add_lut_jlog5_u128(sa, lut, w_jlog64[idx]);
    }
    if (phase >= 10u) {
        add_lut_jlog5_u128(sa, lut, w_jlog64[(size_t)stride + idx]);
    }
    uint32_t sub = phase % 5u;
    if (sub >= 1u) { uint32_t c0 = hot_y & 1023u;                           add_lut_jump_u128(sa, lut, c0 & 0x3Fu, (c0 >> 9u) & 1u); }
    if (sub >= 2u) { uint32_t c1 = (hot_y >> 10u) & 1023u;                  add_lut_jump_u128(sa, lut, c1 & 0x3Fu, (c1 >> 9u) & 1u); }
    if (sub >= 3u) { uint32_t c2 = (hot_y >> 20u) & 1023u;                  add_lut_jump_u128(sa, lut, c2 & 0x3Fu, (c2 >> 9u) & 1u); }
    if (sub >= 4u) { uint32_t c3 = (hot_y >> 30u) | ((hot_x >> 24u) << 2u); add_lut_jump_u128(sa, lut, c3 & 0x3Fu, (c3 >> 9u) & 1u); }
    add_lut_jump_u128(sa, lut, cur_j, cur_eps_in);

    U128 s_abs = {{ sa.x, sa.y, sa.z, sa.w }};
    U128 delta_l = eps_out ? u128_neg_dev(s_abs) : s_abs;

    int32_t a0 = kng_flag_a0(w_meta[(size_t)KNG_META_FLAGS * stride + idx]);
    S192 s0    = load_meta_s192(w_meta, KNG_META_S0_0, stride, idx);
    S192 s_cur = reconstruct_s192_dev(s0, eps_out, delta_l, sched_L);
    int32_t a_cur = eps_out ? -a0 : a0;
    uint4 r1 = w_rare[(size_t)stride + idx];
    uint64_t trl = ((uint64_t)r1.z << 32) | (uint64_t)r1.y;
    uint64_t steps = (trl * ((uint64_t)k_br_mask + 1ULL)) + 1ULL;
    kng_dp_record_t rec;
    #pragma unroll
    for (int i = 0; i < 8; ++i) rec.x.d[i] = rx.d[i];
    #pragma unroll
    for (int i = 0; i < 6; ++i) rec.s.w[i] = s_cur.w[i];
    rec.a_cur     = a_cur;
    rec.walker_id = idx;
    rec.steps_lo  = (uint32_t)(steps & 0xFFFFFFFFULL);
    rec.steps_hi  = (uint32_t)(steps >> 32);
    rec.is_micro  = is_micro;
    rec.pad1      = 0u;
    dp_out->dps[slot] = rec;
    return is_full;
}

__global__ void k_flush_pending_jlog(
    const uint32_t *__restrict__ lut,
    uint2 *__restrict__ w_hot64,
    const uint2 *__restrict__ w_jlog64,
    uint4 *__restrict__ w_hot128,
    uint32_t cur_phase,
    uint32_t nw
) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nw) return;
    uint2 h = w_hot64[idx];
    if (kng_hot64_mode(h.x) == KNG_MODE_DEAD) return;
    uint4 sa = w_hot128[idx];
    if (cur_phase >= 5u) {
        add_lut_jlog5_u128(sa, lut, w_jlog64[idx]);
    }
    if (cur_phase >= 10u) {
        add_lut_jlog5_u128(sa, lut, w_jlog64[(size_t)nw + idx]);
    }
    uint32_t sub = cur_phase % 5u;
    if (sub >= 1u) { uint32_t c0 = h.y & 1023u;                         add_lut_jump_u128(sa, lut, c0 & 0x3Fu, (c0 >> 9u) & 1u); }
    if (sub >= 2u) { uint32_t c1 = (h.y >> 10u) & 1023u;                add_lut_jump_u128(sa, lut, c1 & 0x3Fu, (c1 >> 9u) & 1u); }
    if (sub >= 3u) { uint32_t c2 = (h.y >> 20u) & 1023u;                add_lut_jump_u128(sa, lut, c2 & 0x3Fu, (c2 >> 9u) & 1u); }
    if (sub >= 4u) { uint32_t c3 = (h.y >> 30u) | ((h.x >> 24u) << 2u); add_lut_jump_u128(sa, lut, c3 & 0x3Fu, (c3 >> 9u) & 1u); }
    int32_t hi_s = (int32_t)sa.w;
    if (hi_s >= (1 << 30) || hi_s <= -(1 << 30)) {
        w_hot128[idx] = make_uint4(0u, 0u, 0u, 0u);
        w_hot64[idx]  = kng_hot64_dead();
    } else {
        w_hot128[idx] = sa;
        w_hot64[idx]  = make_uint2(h.x & 0x00ffffffu, 0u);
    }
}

template <uint32_t BLOCK_THREADS, uint32_t MIN_BLOCKS = 1u>
__global__ __launch_bounds__(BLOCK_THREADS, MIN_BLOCKS)
void k_walk_batch(
    CudaWalkParams params,
    const uint32_t *__restrict__ lut,
    uint4 *__restrict__ w_pts,
    uint32_t *__restrict__ w_meta,
    uint4 *__restrict__ w_hot128,
    uint2 *__restrict__ w_hot64,
    uint2 *__restrict__ w_jlog64,
    uint4 *__restrict__ w_rare,
    kng_output_ring_t *__restrict__ dp_out
) {
    constexpr uint32_t NUM_WARPS = BLOCK_THREADS / 32u;
    /* Unified 52-entry Vectorized uint4 SMEM LUT + 128-bit jmult = 4,160 B static SMEM! */
    __shared__ uint4    s_jx_lo[KNG_LUT_TOT];
    __shared__ uint4    s_jx_hi[KNG_LUT_TOT];
    __shared__ uint4    s_jy_lo[KNG_LUT_TOT];
    __shared__ uint4    s_jy_hi[KNG_LUT_TOT];
    __shared__ uint32_t s_jm[4u * KNG_LUT_TOT];
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 610) && !KNG_M2_INV_FULL_WARP
    __shared__ Fe256    s_warp_roots[2u * NUM_WARPS];
#else
    __shared__ Fe256    s_warp_roots[NUM_WARPS];
#endif

    const uint32_t tid            = threadIdx.x;
    const uint32_t stride         = params.num_walkers;
    const uint32_t b_th           = params.b_th;
    const uint32_t n_threads_grid = gridDim.x * BLOCK_THREADS;
    const uint32_t idx_base       = blockIdx.x * BLOCK_THREADS + tid;
    const bool     odd            = ((tid & 1u) != 0u);
    const uint32_t n_pairs_grid   = n_threads_grid >> 1u;
    const uint32_t pair_base      = idx_base >> 1u;

    auto fe_sel = [](bool cond, const Fe256 &a, const Fe256 &b) -> Fe256 {
        Fe256 r;
        #pragma unroll
        for (int i = 0; i < 8; ++i) r.d[i] = cond ? a.d[i] : b.d[i];
        return r;
    };

    /* Cooperative load of ALL 52 entries (16 J + 4 J_esc + 32 J_brent) into SMEM */
    for (uint32_t k = tid; k < KNG_LUT_TOT; k += BLOCK_THREADS) {
        Fe256 lx, ly;
        U128  lm;
        if (k < KNG_JUMP_COUNT) {
            lx = load_lut_fe(lut, (size_t)k * 8u);
            ly = load_lut_fe(lut, 4096u + (size_t)k * 8u);
            lm = load_lut_u128(lut, 8192u + (size_t)k * 4u);
        } else if (k < KNG_HOT_JUMP_TOT) {
            uint32_t e = k - KNG_JUMP_COUNT;
            lx = load_lut_fe(lut, 10240u + (size_t)e * 8u);
            ly = load_lut_fe(lut, 10752u + (size_t)e * 8u);
            lm = load_lut_u128(lut, 11264u + (size_t)e * 4u);
        } else {
            uint32_t br = k - KNG_HOT_JUMP_TOT;
            lx = load_lut_fe(lut, 11520u + (size_t)br * 8u);
            ly = load_lut_fe(lut, 11776u + (size_t)br * 8u);
            lm = load_lut_u128(lut, 12032u + (size_t)br * 4u);
        }
        s_jx_lo[k] = make_uint4(lx.d[0], lx.d[1], lx.d[2], lx.d[3]);
        s_jx_hi[k] = make_uint4(lx.d[4], lx.d[5], lx.d[6], lx.d[7]);
        s_jy_lo[k] = make_uint4(ly.d[0], ly.d[1], ly.d[2], ly.d[3]);
        s_jy_hi[k] = make_uint4(ly.d[4], ly.d[5], ly.d[6], ly.d[7]);
        s_jm[0u * KNG_LUT_TOT + k] = lm.w[0];
        s_jm[1u * KNG_LUT_TOT + k] = lm.w[1];
        s_jm[2u * KNG_LUT_TOT + k] = lm.w[2];
        s_jm[3u * KNG_LUT_TOT + k] = lm.w[3];
    }
    __syncthreads();

    auto ld_smem_jx = [&](uint32_t j) -> Fe256 {
        uint4 lo = s_jx_lo[j];
        uint4 hi = s_jx_hi[j];
        Fe256 o = {{ lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w }};
        return o;
    };
    auto ld_smem_jy = [&](uint32_t j) -> Fe256 {
        uint4 lo = s_jy_lo[j];
        uint4 hi = s_jy_hi[j];
        Fe256 o = {{ lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w }};
        return o;
    };

    uint32_t loc_tot = 0u;
    uint32_t loc_eb  = 0u; /* low 16b = esc, high 16b = brent */
    uint32_t loc_ovf = 0u;

    if (params.steps_per_dispatch == 0u || n_threads_grid == 0u ||
        b_th < 2u || (b_th & 1u) != 0u ||
        (size_t)b_th * n_threads_grid > (size_t)stride) {
        return;
    }

    const size_t inv_tail_base = (size_t)8u * stride;
    Fe256 state_p;
    if (__builtin_expect(params.pref_valid != 0u, 1)) {
        if (!odd) {
            uint4 lo = w_pts[inv_tail_base + (size_t)pair_base];
            uint4 hi = w_pts[inv_tail_base + (size_t)n_pairs_grid + (size_t)pair_base];
            state_p.d[0] = lo.x; state_p.d[1] = lo.y; state_p.d[2] = lo.z; state_p.d[3] = lo.w;
            state_p.d[4] = hi.x; state_p.d[5] = hi.y; state_p.d[6] = hi.z; state_p.d[7] = hi.w;
        } else {
            state_p = fe_one_dev();
        }
    } else {
        Fe256 acc = fe_one_dev();
        #pragma unroll 1
        for (uint32_t b = 0u; b < b_th; ++b) {
            uint32_t idx  = b * n_threads_grid + idx_base;
            uint32_t hx   = __ldcs(&w_hot64[idx]).x;
            Fe256    wx   = load_pts<KNG_LAYOUT_M2_TILED_JLOG>(w_pts, KNG_PTS_WX, stride, idx);
            uint32_t mode = kng_hot64_mode(hx);
            Fe256 dx = fe_one_dev();
            if (__builtin_expect(mode != KNG_MODE_DEAD, 1)) {
                uint32_t jt = kng_hot64_j_next(hx);
                dx = fe_sub_walk_dev(wx, ld_smem_jx(jt));
                if (fe_is_zero_dev(dx)) dx = fe_one_dev();
            }
            Fe256 dx_peer = fe_shfl_xor(dx, 1);
            Fe256 p_pair  = fe_mul_walk(dx, dx_peer);
            if (b == 0u) {
                acc = p_pair;
            } else {
                if (!odd) store_pref_m2<KNG_LAYOUT_M2_TILED_JLOG>(w_pts, stride, n_pairs_grid, b, pair_base, acc);
                acc = fe_mul_walk(acc, p_pair);
            }
        }
        Fe256 inv_tot = block_batch_inv_m2<BLOCK_THREADS>(acc, s_warp_roots);
        state_p = odd ? fe_one_dev() : inv_tot;
    }

    const size_t pref_plane_u4 = (size_t)KNG_PTS_PREF * (size_t)stride;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint64_t pol_last = 0ULL, pol_norm = 0ULL, pol_first = 0ULL;
    asm("createpolicy.fractional.L2::evict_last.b64   %0, 1.0;" : "=l"(pol_last));
    asm("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(pol_norm));
    asm("createpolicy.fractional.L2::evict_first.b64  %0, 1.0;" : "=l"(pol_first));
    const uint64_t pol_wx = ((uint64_t)params.persist_l2_bytes >= (uint64_t)stride * 56ULL)
        ? pol_last : pol_norm;
    auto ld_u4_pol = [](const uint4 *ptr, uint64_t pol) -> uint4 {
        uint4 v;
        asm volatile("ld.global.cs.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
            : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
            : "l"(ptr), "l"(pol));
        return v;
    };
    auto st_u4_pol = [](uint4 *ptr, uint4 v, uint64_t pol) {
        asm volatile("st.global.cs.L2::cache_hint.v4.u32 [%0], {%1,%2,%3,%4}, %5;"
            :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "l"(pol)
            : "memory");
    };
    auto ld_u2_pol = [](const uint2 *ptr, uint64_t pol) -> uint2 {
        uint2 v;
        asm volatile("ld.global.cs.L2::cache_hint.v2.u32 {%0,%1}, [%2], %3;"
            : "=r"(v.x), "=r"(v.y)
            : "l"(ptr), "l"(pol));
        return v;
    };
    auto st_u2_pol = [](uint2 *ptr, uint2 v, uint64_t pol) {
        asm volatile("st.global.cs.L2::cache_hint.v2.u32 [%0], {%1,%2}, %3;"
            :: "l"(ptr), "r"(v.x), "r"(v.y), "l"(pol)
            : "memory");
    };
#endif
    auto load_wx_ptr = [&](const uint4 *ptr) -> Fe256 {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        uint4 lo = ld_u4_pol(ptr,      pol_wx);
        uint4 hi = ld_u4_pol(ptr + 32, pol_wx);
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
        uint4 lo = __ldcg(ptr);
        uint4 hi = __ldcg(ptr + 32);
#else
        uint4 lo = __ldcs(ptr);
        uint4 hi = __ldcs(ptr + 32);
#endif
        Fe256 r = {{ lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w }};
        return r;
    };
    auto store_wx_ptr = [&](uint4 *ptr, const Fe256 &v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        st_u4_pol(ptr,      make_uint4(v.d[0], v.d[1], v.d[2], v.d[3]), pol_wx);
        st_u4_pol(ptr + 32, make_uint4(v.d[4], v.d[5], v.d[6], v.d[7]), pol_wx);
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
        ptr[0]  = make_uint4(v.d[0], v.d[1], v.d[2], v.d[3]);
        ptr[32] = make_uint4(v.d[4], v.d[5], v.d[6], v.d[7]);
#else
        __stwt(ptr,      make_uint4(v.d[0], v.d[1], v.d[2], v.d[3]));
        __stwt(ptr + 32, make_uint4(v.d[4], v.d[5], v.d[6], v.d[7]));
#endif
    };
    auto load_wy_ptr = [&](const uint4 *ptr) -> Fe256 {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        uint4 lo = ld_u4_pol(ptr,      pol_norm);
        uint4 hi = ld_u4_pol(ptr + 32, pol_norm);
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
        uint4 lo = __ldcg(ptr);
        uint4 hi = __ldcg(ptr + 32);
#else
        uint4 lo = __ldcs(ptr);
        uint4 hi = __ldcs(ptr + 32);
#endif
        Fe256 r = {{ lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w }};
        return r;
    };
    auto store_wy_ptr = [&](uint4 *ptr, const Fe256 &v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        st_u4_pol(ptr,      make_uint4(v.d[0], v.d[1], v.d[2], v.d[3]), pol_norm);
        st_u4_pol(ptr + 32, make_uint4(v.d[4], v.d[5], v.d[6], v.d[7]), pol_norm);
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
        ptr[0]  = make_uint4(v.d[0], v.d[1], v.d[2], v.d[3]);
        ptr[32] = make_uint4(v.d[4], v.d[5], v.d[6], v.d[7]);
#else
        __stwt(ptr,      make_uint4(v.d[0], v.d[1], v.d[2], v.d[3]));
        __stwt(ptr + 32, make_uint4(v.d[4], v.d[5], v.d[6], v.d[7]));
#endif
    };
    auto load_pref_ptr = [&](const uint4 *ptr) -> Fe256 {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        uint4 lo = ld_u4_pol(ptr,      pol_last);
        uint4 hi = ld_u4_pol(ptr + 16, pol_last);
#else
        uint4 lo = __ldlu(ptr);
        uint4 hi = __ldlu(ptr + 16);
#endif
        Fe256 r = {{ lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w }};
        return r;
    };
    auto store_pref_ptr = [&](uint4 *ptr, const Fe256 &v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        st_u4_pol(ptr,      make_uint4(v.d[0], v.d[1], v.d[2], v.d[3]), pol_last);
        st_u4_pol(ptr + 16, make_uint4(v.d[4], v.d[5], v.d[6], v.d[7]), pol_last);
#else
        __stcg(ptr,      make_uint4(v.d[0], v.d[1], v.d[2], v.d[3]));
        __stcg(ptr + 16, make_uint4(v.d[4], v.d[5], v.d[6], v.d[7]));
#endif
    };
    auto load_hot_ptr = [&](const uint2 *ptr) -> uint2 {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        return ld_u2_pol(ptr, pol_last);
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
        return __ldcg(ptr);
#else
        return __ldcs(ptr);
#endif
    };
    auto store_hot_ptr = [&](uint2 *ptr, uint2 v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        st_u2_pol(ptr, v, pol_last);
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
        *ptr = v;
#else
        __stwt(ptr, v);
#endif
    };
    auto load_cold_u4 = [&](const uint4 *ptr) -> uint4 {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        return ld_u4_pol(ptr, pol_first);
#else
        return __ldcs(ptr);
#endif
    };
    auto store_cold_u4 = [&](uint4 *ptr, uint4 v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        st_u4_pol(ptr, v, pol_first);
#else
        __stwt(ptr, v);
#endif
    };
    auto load_cold_u2 = [&](const uint2 *ptr) -> uint2 {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        return ld_u2_pol(ptr, pol_first);
#else
        return __ldcs(ptr);
#endif
    };
    auto store_cold_u2 = [&](uint2 *ptr, uint2 v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        st_u2_pol(ptr, v, pol_first);
#else
        __stwt(ptr, v);
#endif
    };

    #pragma unroll 1
    for (uint32_t batch = 0u; batch < params.steps_per_dispatch; ++batch) {
        const bool     do_rare    = (((params.batch_base + (uint64_t)batch) & (uint64_t)params.k_br_mask) == 0ULL);
        const bool     dir_down   = (((params.pref_parity + batch) & 1u) == 0u);
        const uint32_t phase      = (params.jlog_phase + batch) % 15u;
        const uint32_t sub_phase  = phase % 5u;
        const bool     do_spill5  = (phase == 4u || phase == 9u);
        const bool     do_flush15 = (phase == 14u);
        const size_t   spill_off  = (phase == 9u) ? (size_t)stride : 0u;
        const uint32_t b_cur      = dir_down ? (b_th - 1u) : 0u;
        uint32_t idx_step   = dir_down ? (0u - n_threads_grid) : n_threads_grid;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 700)
        uint32_t pidx_step  = dir_down ? (0u - n_pairs_grid) : n_pairs_grid;
        asm("" : "+r"(idx_step), "+r"(pidx_step));

        Fe256 aux_p = fe_one_dev();

        uint32_t idx_cur  = b_cur * n_threads_grid + idx_base;
        uint32_t pidx_cur = b_cur * n_pairs_grid   + pair_base;
        auto xy_ptr_m2   = [&](uint32_t i_idx) -> uint4 * {
            return w_pts + (((size_t)(i_idx >> 5u) << 7u) + (size_t)(i_idx & 31u));
        };
        auto pref_ptr_m2 = [&](uint32_t p_idx) -> uint4 * {
            return w_pts + pref_plane_u4 + (((size_t)(p_idx >> 4u) << 5u) + (size_t)(p_idx & 15u));
        };

        uint2 hot = load_hot_ptr(w_hot64 + (size_t)idx_cur);
        Fe256 wx  = load_wx_ptr(xy_ptr_m2(idx_cur));
#else
        int64_t  bstep_hot  = dir_down ? -((int64_t)n_threads_grid * 8LL)  : ((int64_t)n_threads_grid * 8LL);
        int64_t  bstep_pref = dir_down ? -((int64_t)n_pairs_grid   * 32LL) : ((int64_t)n_pairs_grid   * 32LL);
        int64_t  bstep_xy   = dir_down ? -((int64_t)n_threads_grid * 64LL) : ((int64_t)n_threads_grid * 64LL);
        asm("" : "+r"(idx_step), "+l"(bstep_hot), "+l"(bstep_pref), "+l"(bstep_xy));

        Fe256 aux_p = fe_one_dev();

        uint32_t idx_cur   = b_cur * n_threads_grid + idx_base;
        uint32_t pidx_init = b_cur * n_pairs_grid   + pair_base;
        uint4 *ptr_xy   = w_pts + (((size_t)(idx_cur >> 5u) << 7u) + (size_t)(idx_cur & 31u));
        uint4 *ptr_pref = w_pts + pref_plane_u4 + (((size_t)(pidx_init >> 4u) << 5u) + (size_t)(pidx_init & 15u));
        uint2 *ptr_hot  = w_hot64 + (size_t)idx_cur;

        uint2 hot = load_hot_ptr(ptr_hot);
        Fe256 wx  = load_wx_ptr(ptr_xy);
        Fe256 p   = fe_one_dev();
        if (!odd) {
            p = load_pref_ptr(ptr_pref);
        }
#endif

        #pragma unroll 1
        for (uint32_t s = 0u; s < b_th; ++s) {
            const bool     s_even = ((s & 1u) == 0u);
            const uint32_t idx    = idx_cur;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 700)
            const uint32_t pidx = pidx_cur;
            Fe256 p = fe_one_dev();
            if (!odd && __builtin_expect(s + 1u < b_th, 1)) {
                p = load_pref_ptr(pref_ptr_m2(pidx));
            }
            Fe256 wlam = load_wy_ptr(xy_ptr_m2(idx) + 64);
#else
            uint4 *const cur_xy   = ptr_xy;
            uint4 *const cur_pref = ptr_pref;
            uint2 *const cur_hot  = ptr_hot;

            Fe256 wlam = load_wy_ptr(cur_xy + 64);
#endif

            uint32_t mode  = kng_hot64_mode(hot.x);
            bool     alive = (mode != KNG_MODE_DEAD);
            uint32_t jt    = kng_hot64_j_next(hot.x);
            Fe256    dx    = fe_one_dev();
            bool     was_z = false;
            if (__builtin_expect(alive, 1)) {
                dx    = fe_sub_walk_dev(wx, ld_smem_jx(jt));
                was_z = fe_is_zero_dev(dx);
                loc_ovf += (was_z ? 1u : 0u);
                dx.d[0] |= (was_z ? 1u : 0u);
            }

            Fe256 dx_peer  = fe_shfl_xor(dx, 1);
            Fe256 r1       = fe_mul_walk(fe_sel(odd, dx, state_p), fe_sel(odd, dx_peer, p));
            Fe256 r1_peer  = fe_shfl_xor(r1, 1);
            Fe256 inv_pair = fe_sel(odd, r1_peer, r1);
            if (!odd) aux_p = r1_peer;
            if (__builtin_expect(s_even && s > 0u, 0)) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 700)
                if (odd) store_pref_ptr(pref_ptr_m2(pidx), state_p);
#else
                if (odd) store_pref_ptr(cur_pref, state_p);
#endif
            }

            Fe256 inv_b = fe_mul_walk(inv_pair, dx_peer);

            Fe256    rx         = fe_zero_dev();
            uint32_t j_next_out = 0u;
            bool     keep_next  = false;
            if (__builtin_expect(alive, 1)) {
                uint2 hot_out = kng_hot64_dead();
                if (__builtin_expect(!was_z, 1)) {
                    const uint32_t it       = kng_hot64_i_cur(hot.x);
                    const uint32_t step_neg = kng_hot64_step_neg(hot.x);
                    const uint32_t eps_in   = kng_hot64_eps_neg(hot.x);
                    const uint32_t esc_att  = kng_hot64_esc_att(hot.x);

                    Fe256 da = fe_sub_walk_dev(ld_smem_jx(jt), ld_smem_jx(it));
                    Fe256 db = ld_smem_jy(jt);
                    fe_neg_cond_walk_nz(db, step_neg);
                    db = fe_add_wh_norm(ld_smem_jy(it), db);
                    Fe256 num     = fe_add_lazy_wh(fe_mul_walk(wlam, da), db);
                    Fe256 q       = fe_mul_walk(num, inv_b);
                    Fe256 lam_cur = fe_add_wh_norm(wlam, q);
                    if (__builtin_expect(!fe_is_zero_dev(lam_cur), 1)) {
                        fe_neg_cond_walk_nz(lam_cur, step_neg ^ 1u);
                    }

                    Fe256 lam2 = fe_sqr_walk_m2(lam_cur);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 700)
                    store_wy_ptr(xy_ptr_m2(idx) + 64, lam_cur);
#else
                    store_wy_ptr(cur_xy + 64, lam_cur);
#endif
                    rx = fe_sub2_norm(lam2, wx, ld_smem_jx(jt));
                    Fe256 dx_prev = fe_sub_walk_dev(rx, ld_smem_jx(jt));
                    int sgn = fe_limb7_msb_sign_walk_dev(
                        ld_smem_jy(jt), lam_cur, dx_prev, params.wh_fb_scratch, idx_base);

                    if (__builtin_expect(sgn == 0, 0)) {
                        loc_ovf++;
                    } else {
                        loc_tot++;
                        if (__builtin_expect(jt >= KNG_JUMP_COUNT, 0)) {
                            loc_eb += (jt < KNG_HOT_JUMP_TOT) ? 1u : 0x10000u;
                        }

                        const uint32_t raw_neg  = (sgn < 0) ? 1u : 0u;
                        const uint32_t eps_step = eps_in ^ raw_neg;
                        const uint32_t jc       = kng_wh_main_j(rx.d[2], rx.d[3]);
                        const bool bounced      = (mode != KNG_MODE_CANON_ESC) &&
                                                  (raw_neg == 1u) && (jc == jt) &&
                                                  (jt < KNG_JUMP_COUNT) &&
                                                  fe_lt_prenorm_dev(wx, rx);

                        bool died = false;
                        uint4 sa = make_uint4(0u, 0u, 0u, 0u);
                        if (__builtin_expect(do_flush15, 0)) {
                            sa = load_cold_u4(&w_hot128[idx]);
                            uint2 jl0 = load_cold_u2(&w_jlog64[idx]);
                            uint2 jl1 = load_cold_u2(&w_jlog64[(size_t)stride + idx]);
                            add_smem_code_u128(sa, jl0.x & 1023u, s_jm);
                            add_smem_code_u128(sa, (jl0.x >> 10u) & 1023u, s_jm);
                            add_smem_code_u128(sa, (jl0.x >> 20u) & 1023u, s_jm);
                            add_smem_code_u128(sa, __funnelshift_r(jl0.x, jl0.y, 30u) & 1023u, s_jm);
                            add_smem_code_u128(sa, (jl0.y >> 8u) & 1023u, s_jm);

                            add_smem_code_u128(sa, jl1.x & 1023u, s_jm);
                            add_smem_code_u128(sa, (jl1.x >> 10u) & 1023u, s_jm);
                            add_smem_code_u128(sa, (jl1.x >> 20u) & 1023u, s_jm);
                            add_smem_code_u128(sa, __funnelshift_r(jl1.x, jl1.y, 30u) & 1023u, s_jm);
                            add_smem_code_u128(sa, (jl1.y >> 8u) & 1023u, s_jm);

                            add_smem_code_u128(sa, hot.y & 1023u, s_jm);
                            add_smem_code_u128(sa, (hot.y >> 10u) & 1023u, s_jm);
                            add_smem_code_u128(sa, (hot.y >> 20u) & 1023u, s_jm);
                            add_smem_code_u128(sa, (hot.y >> 30u) | ((hot.x >> 24u) << 2u), s_jm);
                            if (!bounced) {
                                add_smem_code_u128(sa, jt | (eps_in << 9u), s_jm);
                            }
                            int32_t hi_s = (int32_t)sa.w;
                            if (__builtin_expect(hi_s >= (1 << 30) || hi_s <= -(1 << 30), 0)) {
                                loc_ovf++;
                                died = true;
                            }
                        }

                        if (__builtin_expect((rx.d[5] <= params.any_dp_hi) && !died, 0)) {
                            if (emit_dp_cold_sm75(
                                    params.sched_L, params.k_br_mask,
                                    params.dp_thresh_hi, params.dp_thresh_lo,
                                    params.micro_dp_hi, params.micro_dp_lo, params.enable_micro_dp,
                                    lut, w_meta, w_hot128, w_jlog64, w_rare, dp_out,
                                    stride, idx, phase, rx, hot.x, hot.y, jt, eps_in, eps_step)) {
                                died = true;
                            }
                        }

                        if (__builtin_expect(bounced, 0)) {
                            rx = wx;
                        }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 700)
                        store_wx_ptr(xy_ptr_m2(idx), rx);
#else
                        store_wx_ptr(cur_xy, rx);
#endif

                        uint32_t code10 = 0u;
                        if (__builtin_expect(do_flush15 && !died, 0)) {
                            store_cold_u4(&w_hot128[idx], sa);
                        } else if (__builtin_expect(!died, 1)) {
                            uint32_t j_store = bounced ? 63u : jt;
                            code10 = (j_store & 0x3Fu) | (eps_in << 9u);
                            if (__builtin_expect(do_spill5, 0)) {
                                uint2 jl_out = make_uint2(hot.y, (hot.x >> 24u) | (code10 << 8u));
                                store_cold_u2(&w_jlog64[spill_off + idx], jl_out);
                            }
                        }

                        if (__builtin_expect(!died, 1)) {
                            uint32_t step_neg_out, eps_out, esc_att_out;
                            if (__builtin_expect(mode != KNG_MODE_CANON_ESC && raw_neg == 1u && jc == jt, 0)) {
                                if (bounced) {
                                    eps_out      = eps_in;
                                    step_neg_out = 1u;
                                    esc_att_out  = 1u;
                                    j_next_out   = kng_wh_esc_j(rx.d[0], rx.d[1], 0u);
                                } else {
                                    eps_out      = eps_step;
                                    step_neg_out = 1u;
                                    j_next_out   = kng_wh_esc_j(rx.d[0], rx.d[1], esc_att);
                                    esc_att_out  = (esc_att + 1u) & 3u;
                                }
                            } else {
                                eps_out      = eps_step;
                                step_neg_out = raw_neg;
                                esc_att_out  = 0u;
                                j_next_out   = jc;
                            }

                            uint32_t next_mode = mode;
                            if (__builtin_expect(mode != KNG_MODE_NORM || do_rare, 0)) {
                                uint32_t mj = step_canon_or_rare_cold(
                                    params.max_trail_ticks, w_meta, w_rare, dp_out, stride, idx,
                                    mode, j_next_out, esc_att_out, rx.d[0], rx.d[1], do_rare);
                                next_mode  = mj & 0xFFu;
                                j_next_out = mj >> 8u;
                            }

                            if (__builtin_expect(next_mode != KNG_MODE_DEAD, 1)) {
                                uint32_t base_x = kng_hot64_pack_ctrl(
                                    jt, j_next_out, esc_att_out, step_neg_out, next_mode, eps_out);
                                uint32_t out_x = base_x;
                                uint32_t out_y = 0u;
                                if (sub_phase != 4u) {
                                    uint32_t y_shift = sub_phase * 10u;
                                    out_x = base_x | ((sub_phase == 3u ? (code10 >> 2u) : 0u) << 24u);
                                    out_y = hot.y | (code10 << y_shift);
                                }
                                hot_out   = make_uint2(out_x, out_y);
                                keep_next = true;
                            }
                        }
                    }
                }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 700)
                store_hot_ptr(w_hot64 + (size_t)idx, hot_out);
            }

            if (s + 1u < b_th) {
                idx_cur  += idx_step;
                pidx_cur += pidx_step;
                hot = load_hot_ptr(w_hot64 + (size_t)idx_cur);
                wx  = load_wx_ptr(xy_ptr_m2(idx_cur));
            }

            Fe256 ndx = fe_one_dev();
            if (__builtin_expect(keep_next, 1)) {
                ndx = fe_sub_walk_dev(rx, ld_smem_jx(j_next_out));
                ndx.d[0] |= (fe_is_zero_dev(ndx) ? 1u : 0u);
            }
#else
                store_hot_ptr(cur_hot, hot_out);
            }

            if (s + 1u < b_th) {
                idx_cur += idx_step;
                asm("add.s64 %0, %0, %3;\n\t"
                    "add.s64 %1, %1, %4;\n\t"
                    "add.s64 %2, %2, %5;\n\t"
                    : "+l"(ptr_hot), "+l"(ptr_pref), "+l"(ptr_xy)
                    : "l"(bstep_hot), "l"(bstep_pref), "l"(bstep_xy));
                hot = load_hot_ptr(ptr_hot);
                wx  = load_wx_ptr(ptr_xy);
                if (__builtin_expect(s + 2u < b_th, 1)) {
                    if (!odd) {
                        p = load_pref_ptr(ptr_pref);
                    } else {
                        asm("" : "=r"(p.d[0]), "=r"(p.d[1]), "=r"(p.d[2]), "=r"(p.d[3]),
                                 "=r"(p.d[4]), "=r"(p.d[5]), "=r"(p.d[6]), "=r"(p.d[7]));
                    }
                } else {
                    p = fe_one_dev();
                }
            }

            Fe256 ndx = fe_one_dev();
            if (__builtin_expect(keep_next, 1)) {
                ndx = fe_sub_walk_dev(rx, ld_smem_jx(j_next_out));
                ndx.d[0] |= (fe_is_zero_dev(ndx) ? 1u : 0u);
            }
#endif

            Fe256 ndx_peer = fe_shfl_xor(ndx, 1);

            bool  do_state_m5 = (s_even != odd);
            Fe256 r5 = fe_mul_walk(fe_sel(do_state_m5, state_p, ndx), fe_sel(do_state_m5, aux_p, ndx_peer));
            if (s_even) {
                if (!odd) state_p = r5;
                aux_p = r5;
            } else {
                Fe256 r5_peer = fe_shfl_xor(r5, 1);
                if (odd) {
                    state_p = r5;
                    aux_p   = r5_peer;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 700)
                    store_pref_ptr(pref_ptr_m2(pidx), state_p);
#else
                    store_pref_ptr(cur_pref, state_p);
#endif
                }
                state_p = fe_mul_walk(state_p, aux_p);
            }
        }

        Fe256 acc_peer = fe_shfl_xor(state_p, 1);
        Fe256 pair_acc = fe_sel(odd, state_p, acc_peer);
        Fe256 inv_tot  = block_batch_inv_m2<BLOCK_THREADS>(pair_acc, s_warp_roots);
        state_p        = odd ? fe_one_dev() : inv_tot;
    }

    if (!odd) {
        w_pts[inv_tail_base + (size_t)pair_base]                        = make_uint4(state_p.d[0], state_p.d[1], state_p.d[2], state_p.d[3]);
        w_pts[inv_tail_base + (size_t)n_pairs_grid + (size_t)pair_base] = make_uint4(state_p.d[4], state_p.d[5], state_p.d[6], state_p.d[7]);
    }

    /* Warp-level reduction before global atomicAdd (32x fewer global atomics!) */
    uint32_t loc_esc   = loc_eb & 0xFFFFu;
    uint32_t loc_brent = loc_eb >> 16u;
    uint32_t loc_ord   = loc_tot - loc_esc - loc_brent;
    #pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) {
        loc_ord   += __shfl_down_sync(0xFFFFFFFFu, loc_ord, mask);
        loc_esc   += __shfl_down_sync(0xFFFFFFFFu, loc_esc, mask);
        loc_brent += __shfl_down_sync(0xFFFFFFFFu, loc_brent, mask);
        loc_ovf   += __shfl_down_sync(0xFFFFFFFFu, loc_ovf, mask);
    }
    if ((tid & 31u) == 0u) {
        if (loc_ord   != 0u) atomicAdd(&dp_out->ord_steps,    loc_ord);
        if (loc_esc   != 0u) atomicAdd(&dp_out->esc_steps,    loc_esc);
        if (loc_brent != 0u) atomicAdd(&dp_out->brent_steps,  loc_brent);
        if (loc_ovf   != 0u) atomicAdd(&dp_out->ovf_respawns, loc_ovf);
    }
}

/* 4-Lane Cooperative m=4 Zero-Bubble Walk Kernel (6.00M + 1.00S, -50% PREF GDDR6 traffic = 164.27 B/step!):
 * Uses the exact same WX/WY/hot64/jlog64/hot128 storage & checkpoints as m=2, while sharing 1 32-B PREF
 * slot across 4 adjacent warp lanes (8 quads/warp -> 128-B coalesced lo/hi cache lines). */

template <uint32_t BLOCK_THREADS>
__global__ __launch_bounds__(BLOCK_THREADS, 1)
void k_init_pref_m4(
    CudaWalkParams params,
    const uint32_t *__restrict__ lut,
    uint4 *__restrict__ w_pts,
    const uint2 *__restrict__ w_hot64,
    const uint4 *__restrict__ w_rare
) {
    (void)w_rare;
    constexpr uint32_t NUM_WARPS = BLOCK_THREADS / 32u;
    __shared__ uint4 s_jx_lo[KNG_LUT_TOT];
    __shared__ uint4 s_jx_hi[KNG_LUT_TOT];
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 610) && !KNG_M2_INV_FULL_WARP
    __shared__ Fe256 s_warp_roots[2u * NUM_WARPS];
#else
    __shared__ Fe256 s_warp_roots[NUM_WARPS];
#endif

    const uint32_t tid            = threadIdx.x;
    const uint32_t stride         = params.num_walkers;
    const uint32_t b_th           = params.b_th;
    const uint32_t n_threads_grid = gridDim.x * BLOCK_THREADS;
    const uint32_t idx_base       = blockIdx.x * BLOCK_THREADS + tid;
    const uint32_t gl             = tid & 3u;
    const uint32_t n_quads_grid   = n_threads_grid >> 2u;
    const uint32_t quad_base      = idx_base >> 2u;

    for (uint32_t k = tid; k < KNG_LUT_TOT; k += BLOCK_THREADS) {
        Fe256 lx;
        if (k < KNG_JUMP_COUNT) {
            lx = load_lut_fe(lut, (size_t)k * 8u);
        } else if (k < KNG_HOT_JUMP_TOT) {
            lx = load_lut_fe(lut, 10240u + (size_t)(k - KNG_JUMP_COUNT) * 8u);
        } else {
            lx = load_lut_fe(lut, 11520u + (size_t)(k - KNG_HOT_JUMP_TOT) * 8u);
        }
        s_jx_lo[k] = make_uint4(lx.d[0], lx.d[1], lx.d[2], lx.d[3]);
        s_jx_hi[k] = make_uint4(lx.d[4], lx.d[5], lx.d[6], lx.d[7]);
    }
    __syncthreads();

    if (n_threads_grid == 0u || b_th < 2u || (size_t)b_th * n_threads_grid > (size_t)stride) {
        return;
    }

    auto ld_smem_jx = [&](uint32_t j) -> Fe256 {
        uint4 lo = s_jx_lo[j];
        uint4 hi = s_jx_hi[j];
        Fe256 o = {{ lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w }};
        return o;
    };

    const size_t pref_plane_u4 = (size_t)KNG_PTS_PREF * (size_t)stride;
    const size_t inv_tail_base = (size_t)8u * stride;
    auto pref_ptr_m4 = [&](uint32_t qidx) -> uint4 * {
        return w_pts + pref_plane_u4 + (((size_t)(qidx >> 3u) << 4u) + (size_t)(qidx & 7u));
    };

    Fe256 acc = fe_one_dev();
    #pragma unroll 1
    for (uint32_t b = 0u; b < b_th; ++b) {
        uint32_t idx  = b * n_threads_grid + idx_base;
        uint32_t hx   = __ldcs(&w_hot64[idx]).x;
        Fe256    wx   = load_pts<KNG_LAYOUT_M2_TILED_JLOG>(w_pts, KNG_PTS_WX, stride, idx);
        uint32_t mode = kng_hot64_mode(hx);
        Fe256 dx = fe_one_dev();
        if (__builtin_expect(mode != KNG_MODE_DEAD, 1)) {
            uint32_t jt = kng_hot64_j_next(hx);
            dx = fe_sub_walk_dev(wx, ld_smem_jx(jt));
            if (fe_is_zero_dev(dx)) dx = fe_one_dev();
        }
        Fe256 d01 = fe_mul_walk(dx, fe_shfl_xor(dx, 1));
        Fe256 q_b = fe_mul_walk(d01, fe_shfl_xor(d01, 2));
        if (b == 0u) {
            acc = q_b;
        } else {
            if (gl == 0u) {
                uint4 *qp = pref_ptr_m4(b * n_quads_grid + quad_base);
                __stcg(qp,     make_uint4(acc.d[0], acc.d[1], acc.d[2], acc.d[3]));
                __stcg(qp + 8, make_uint4(acc.d[4], acc.d[5], acc.d[6], acc.d[7]));
            }
            acc = fe_mul_walk(acc, q_b);
        }
    }
    Fe256 pair_in = (gl < 2u) ? acc : fe_one_dev();
    Fe256 inv_tot = block_batch_inv_m2<BLOCK_THREADS>(pair_in, s_warp_roots);
    if (gl == 0u) {
        w_pts[inv_tail_base + (size_t)quad_base]                        = make_uint4(inv_tot.d[0], inv_tot.d[1], inv_tot.d[2], inv_tot.d[3]);
        w_pts[inv_tail_base + (size_t)n_quads_grid + (size_t)quad_base] = make_uint4(inv_tot.d[4], inv_tot.d[5], inv_tot.d[6], inv_tot.d[7]);
    }
}

template <uint32_t BLOCK_THREADS, uint32_t MIN_BLOCKS = 1u>
__global__ __launch_bounds__(BLOCK_THREADS, MIN_BLOCKS)
void k_walk_batch_m4(
    CudaWalkParams params,
    const uint32_t *__restrict__ lut,
    uint4 *__restrict__ w_pts,
    uint32_t *__restrict__ w_meta,
    uint4 *__restrict__ w_hot128,
    uint2 *__restrict__ w_hot64,
    uint2 *__restrict__ w_jlog64,
    uint4 *__restrict__ w_rare,
    kng_output_ring_t *__restrict__ dp_out
) {
    constexpr uint32_t NUM_WARPS = BLOCK_THREADS / 32u;
    __shared__ uint4    s_jx_lo[KNG_LUT_TOT];
    __shared__ uint4    s_jx_hi[KNG_LUT_TOT];
    __shared__ uint4    s_jy_lo[KNG_LUT_TOT];
    __shared__ uint4    s_jy_hi[KNG_LUT_TOT];
    __shared__ uint32_t s_jm[4u * KNG_LUT_TOT];
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 610) && !KNG_M2_INV_FULL_WARP
    __shared__ Fe256    s_warp_roots[2u * NUM_WARPS];
#else
    __shared__ Fe256    s_warp_roots[NUM_WARPS];
#endif

    const uint32_t tid            = threadIdx.x;
    const uint32_t stride         = params.num_walkers;
    const uint32_t b_th           = params.b_th;
    const uint32_t n_threads_grid = gridDim.x * BLOCK_THREADS;
    const uint32_t idx_base       = blockIdx.x * BLOCK_THREADS + tid;
    const uint32_t gl             = tid & 3u;
    const uint32_t qbase          = (tid & 31u) & 28u;
    const uint32_t n_quads_grid   = n_threads_grid >> 2u;
    const uint32_t quad_base      = idx_base >> 2u;

    auto fe_sel = [](bool cond, const Fe256 &a, const Fe256 &b) -> Fe256 {
        Fe256 r;
        #pragma unroll
        for (int i = 0; i < 8; ++i) r.d[i] = cond ? a.d[i] : b.d[i];
        return r;
    };

    for (uint32_t k = tid; k < KNG_LUT_TOT; k += BLOCK_THREADS) {
        Fe256 lx, ly;
        U128  lm;
        if (k < KNG_JUMP_COUNT) {
            lx = load_lut_fe(lut, (size_t)k * 8u);
            ly = load_lut_fe(lut, 4096u + (size_t)k * 8u);
            lm = load_lut_u128(lut, 8192u + (size_t)k * 4u);
        } else if (k < KNG_HOT_JUMP_TOT) {
            uint32_t e = k - KNG_JUMP_COUNT;
            lx = load_lut_fe(lut, 10240u + (size_t)e * 8u);
            ly = load_lut_fe(lut, 10752u + (size_t)e * 8u);
            lm = load_lut_u128(lut, 11264u + (size_t)e * 4u);
        } else {
            uint32_t br = k - KNG_HOT_JUMP_TOT;
            lx = load_lut_fe(lut, 11520u + (size_t)br * 8u);
            ly = load_lut_fe(lut, 11776u + (size_t)br * 8u);
            lm = load_lut_u128(lut, 12032u + (size_t)br * 4u);
        }
        s_jx_lo[k] = make_uint4(lx.d[0], lx.d[1], lx.d[2], lx.d[3]);
        s_jx_hi[k] = make_uint4(lx.d[4], lx.d[5], lx.d[6], lx.d[7]);
        s_jy_lo[k] = make_uint4(ly.d[0], ly.d[1], ly.d[2], ly.d[3]);
        s_jy_hi[k] = make_uint4(ly.d[4], ly.d[5], ly.d[6], ly.d[7]);
        s_jm[0u * KNG_LUT_TOT + k] = lm.w[0];
        s_jm[1u * KNG_LUT_TOT + k] = lm.w[1];
        s_jm[2u * KNG_LUT_TOT + k] = lm.w[2];
        s_jm[3u * KNG_LUT_TOT + k] = lm.w[3];
    }
    __syncthreads();

    auto ld_smem_jx = [&](uint32_t j) -> Fe256 {
        uint4 lo = s_jx_lo[j];
        uint4 hi = s_jx_hi[j];
        Fe256 o = {{ lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w }};
        return o;
    };
    auto ld_smem_jy = [&](uint32_t j) -> Fe256 {
        uint4 lo = s_jy_lo[j];
        uint4 hi = s_jy_hi[j];
        Fe256 o = {{ lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w }};
        return o;
    };

    uint32_t loc_tot = 0u;
    uint32_t loc_eb  = 0u;
    uint32_t loc_ovf = 0u;

    if (params.steps_per_dispatch == 0u || n_threads_grid == 0u ||
        b_th < 2u || (size_t)b_th * n_threads_grid > (size_t)stride) {
        return;
    }

    const size_t pref_plane_u4 = (size_t)KNG_PTS_PREF * (size_t)stride;
    const size_t inv_tail_base = (size_t)8u * stride;
    auto pref_ptr_m4 = [&](uint32_t qidx) -> uint4 * {
        return w_pts + pref_plane_u4 + (((size_t)(qidx >> 3u) << 4u) + (size_t)(qidx & 7u));
    };

    Fe256 state_p;
    if (gl == 2u) {
        uint4 lo = w_pts[inv_tail_base + (size_t)quad_base];
        uint4 hi = w_pts[inv_tail_base + (size_t)n_quads_grid + (size_t)quad_base];
        state_p.d[0] = lo.x; state_p.d[1] = lo.y; state_p.d[2] = lo.z; state_p.d[3] = lo.w;
        state_p.d[4] = hi.x; state_p.d[5] = hi.y; state_p.d[6] = hi.z; state_p.d[7] = hi.w;
    } else {
        state_p = fe_one_dev();
    }

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint64_t pol_last = 0ULL, pol_norm = 0ULL, pol_first = 0ULL;
    asm("createpolicy.fractional.L2::evict_last.b64   %0, 1.0;" : "=l"(pol_last));
    asm("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(pol_norm));
    asm("createpolicy.fractional.L2::evict_first.b64  %0, 1.0;" : "=l"(pol_first));
    const uint64_t pol_wx = ((uint64_t)params.persist_l2_bytes >= (uint64_t)stride * 56ULL)
        ? pol_last : pol_norm;
    auto ld_u4_pol = [](const uint4 *ptr, uint64_t pol) -> uint4 {
        uint4 v;
        asm volatile("ld.global.cs.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
            : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
            : "l"(ptr), "l"(pol));
        return v;
    };
    auto st_u4_pol = [](uint4 *ptr, uint4 v, uint64_t pol) {
        asm volatile("st.global.cs.L2::cache_hint.v4.u32 [%0], {%1,%2,%3,%4}, %5;"
            :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "l"(pol)
            : "memory");
    };
    auto ld_u2_pol = [](const uint2 *ptr, uint64_t pol) -> uint2 {
        uint2 v;
        asm volatile("ld.global.cs.L2::cache_hint.v2.u32 {%0,%1}, [%2], %3;"
            : "=r"(v.x), "=r"(v.y)
            : "l"(ptr), "l"(pol));
        return v;
    };
    auto st_u2_pol = [](uint2 *ptr, uint2 v, uint64_t pol) {
        asm volatile("st.global.cs.L2::cache_hint.v2.u32 [%0], {%1,%2}, %3;"
            :: "l"(ptr), "r"(v.x), "r"(v.y), "l"(pol)
            : "memory");
    };
#endif

    auto load_wx_ptr = [&](const uint4 *ptr) -> Fe256 {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        uint4 lo = ld_u4_pol(ptr,      pol_wx);
        uint4 hi = ld_u4_pol(ptr + 32, pol_wx);
#else
        uint4 lo = __ldcs(ptr);
        uint4 hi = __ldcs(ptr + 32);
#endif
        Fe256 r = {{ lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w }};
        return r;
    };
    auto store_wx_ptr = [&](uint4 *ptr, const Fe256 &v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        st_u4_pol(ptr,      make_uint4(v.d[0], v.d[1], v.d[2], v.d[3]), pol_wx);
        st_u4_pol(ptr + 32, make_uint4(v.d[4], v.d[5], v.d[6], v.d[7]), pol_wx);
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
        ptr[0]  = make_uint4(v.d[0], v.d[1], v.d[2], v.d[3]);
        ptr[32] = make_uint4(v.d[4], v.d[5], v.d[6], v.d[7]);
#else
        __stwt(ptr,      make_uint4(v.d[0], v.d[1], v.d[2], v.d[3]));
        __stwt(ptr + 32, make_uint4(v.d[4], v.d[5], v.d[6], v.d[7]));
#endif
    };
    auto load_wy_ptr = [&](const uint4 *ptr) -> Fe256 {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        uint4 lo = ld_u4_pol(ptr,      pol_norm);
        uint4 hi = ld_u4_pol(ptr + 32, pol_norm);
#else
        uint4 lo = __ldcs(ptr);
        uint4 hi = __ldcs(ptr + 32);
#endif
        Fe256 r = {{ lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w }};
        return r;
    };
    auto store_wy_ptr = [&](uint4 *ptr, const Fe256 &v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        st_u4_pol(ptr,      make_uint4(v.d[0], v.d[1], v.d[2], v.d[3]), pol_norm);
        st_u4_pol(ptr + 32, make_uint4(v.d[4], v.d[5], v.d[6], v.d[7]), pol_norm);
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
        ptr[0]  = make_uint4(v.d[0], v.d[1], v.d[2], v.d[3]);
        ptr[32] = make_uint4(v.d[4], v.d[5], v.d[6], v.d[7]);
#else
        __stwt(ptr,      make_uint4(v.d[0], v.d[1], v.d[2], v.d[3]));
        __stwt(ptr + 32, make_uint4(v.d[4], v.d[5], v.d[6], v.d[7]));
#endif
    };
    auto load_pref4_ptr = [&](const uint4 *ptr) -> Fe256 {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        uint4 lo = ld_u4_pol(ptr,     pol_last);
        uint4 hi = ld_u4_pol(ptr + 8, pol_last);
#else
        uint4 lo = __ldcs(ptr);
        uint4 hi = __ldcs(ptr + 8);
#endif
        Fe256 r = {{ lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w }};
        return r;
    };
    auto store_pref4_ptr = [&](uint4 *ptr, const Fe256 &v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        st_u4_pol(ptr,     make_uint4(v.d[0], v.d[1], v.d[2], v.d[3]), pol_last);
        st_u4_pol(ptr + 8, make_uint4(v.d[4], v.d[5], v.d[6], v.d[7]), pol_last);
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
        __stcs(ptr,     make_uint4(v.d[0], v.d[1], v.d[2], v.d[3]));
        __stcs(ptr + 8, make_uint4(v.d[4], v.d[5], v.d[6], v.d[7]));
#else
        __stwt(ptr,     make_uint4(v.d[0], v.d[1], v.d[2], v.d[3]));
        __stwt(ptr + 8, make_uint4(v.d[4], v.d[5], v.d[6], v.d[7]));
#endif
    };
    auto load_hot_ptr = [&](const uint2 *ptr) -> uint2 {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        return ld_u2_pol(ptr, pol_last);
#else
        return __ldcs(ptr);
#endif
    };
    auto store_hot_ptr = [&](uint2 *ptr, uint2 v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        st_u2_pol(ptr, v, pol_last);
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
        *ptr = v;
#else
        __stwt(ptr, v);
#endif
    };
    auto load_cold_u4 = [&](const uint4 *ptr) -> uint4 {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        return ld_u4_pol(ptr, pol_first);
#else
        return __ldcs(ptr);
#endif
    };
    auto store_cold_u4 = [&](uint4 *ptr, uint4 v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        st_u4_pol(ptr, v, pol_first);
#else
        __stwt(ptr, v);
#endif
    };
    auto load_cold_u2 = [&](const uint2 *ptr) -> uint2 {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        return ld_u2_pol(ptr, pol_first);
#else
        return __ldcs(ptr);
#endif
    };
    auto store_cold_u2 = [&](uint2 *ptr, uint2 v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        st_u2_pol(ptr, v, pol_first);
#else
        __stwt(ptr, v);
#endif
    };

    #pragma unroll 1
    for (uint32_t batch = 0u; batch < params.steps_per_dispatch; ++batch) {
        const bool     do_rare    = (((params.batch_base + (uint64_t)batch) & (uint64_t)params.k_br_mask) == 0ULL);
        const bool     dir_down   = (((params.pref_parity + batch) & 1u) == 0u);
        const uint32_t phase      = (params.jlog_phase + batch) % 15u;
        const uint32_t sub_phase  = phase % 5u;
        const bool     do_spill5  = (phase == 4u || phase == 9u);
        const bool     do_flush15 = (phase == 14u);
        const size_t   spill_off  = (phase == 9u) ? (size_t)stride : 0u;
        const uint32_t b_cur      = dir_down ? (b_th - 1u) : 0u;
        uint32_t idx_step   = dir_down ? (0u - n_threads_grid) : n_threads_grid;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 700)
        uint32_t qidx_step  = dir_down ? (0u - n_quads_grid) : n_quads_grid;
        asm("" : "+r"(idx_step), "+r"(qidx_step));

        Fe256 nd_half = fe_one_dev();

        uint32_t idx_cur  = b_cur * n_threads_grid + idx_base;
        uint32_t qidx_cur = b_cur * n_quads_grid   + quad_base;
        auto xy_ptr_m4 = [&](uint32_t i_idx) -> uint4 * {
            return w_pts + (((size_t)(i_idx >> 5u) << 7u) + (size_t)(i_idx & 31u));
        };

        uint2 hot = load_hot_ptr(w_hot64 + (size_t)idx_cur);
        Fe256 wx  = load_wx_ptr(xy_ptr_m4(idx_cur));
#else
        int64_t  bstep_hot  = dir_down ? -((int64_t)n_threads_grid * 8LL)  : ((int64_t)n_threads_grid * 8LL);
        int64_t  bstep_pref = dir_down ? -((int64_t)n_quads_grid   * 32LL) : ((int64_t)n_quads_grid   * 32LL);
        int64_t  bstep_xy   = dir_down ? -((int64_t)n_threads_grid * 64LL) : ((int64_t)n_threads_grid * 64LL);
        asm("" : "+r"(idx_step), "+l"(bstep_hot), "+l"(bstep_pref), "+l"(bstep_xy));

        Fe256 nd_half = fe_one_dev();

        uint32_t idx_cur   = b_cur * n_threads_grid + idx_base;
        uint32_t qidx_init = b_cur * n_quads_grid   + quad_base;
        uint4 *ptr_xy   = w_pts + (((size_t)(idx_cur >> 5u) << 7u) + (size_t)(idx_cur & 31u));
        uint4 *ptr_pref = pref_ptr_m4(qidx_init);
        uint2 *ptr_hot  = w_hot64 + (size_t)idx_cur;

        uint2 hot = load_hot_ptr(ptr_hot);
        Fe256 wx  = load_wx_ptr(ptr_xy);
        Fe256 p   = fe_one_dev();
        if (gl == 2u) {
            p = load_pref4_ptr(ptr_pref);
        }
#endif

        #pragma unroll 1
        for (uint32_t s = 0u; s < b_th; ++s) {
            const uint32_t idx = idx_cur;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 700)
            Fe256 p = fe_one_dev();
            if (gl == 2u && __builtin_expect(s + 1u < b_th, 1)) {
                p = load_pref4_ptr(pref_ptr_m4(qidx_cur));
            }
            Fe256 wlam = load_wy_ptr(xy_ptr_m4(idx) + 64);
#else
            uint4 *const cur_xy   = ptr_xy;
            uint4 *const cur_pref = ptr_pref;
            uint2 *const cur_hot  = ptr_hot;

            Fe256 wlam = load_wy_ptr(cur_xy + 64);
#endif

            uint32_t mode  = kng_hot64_mode(hot.x);
            bool     alive = (mode != KNG_MODE_DEAD);
            uint32_t jt    = kng_hot64_j_next(hot.x);
            Fe256    dx    = fe_one_dev();
            bool     was_z = false;
            if (__builtin_expect(alive, 1)) {
                dx    = fe_sub_walk_dev(wx, ld_smem_jx(jt));
                was_z = fe_is_zero_dev(dx);
                loc_ovf += (was_z ? 1u : 0u);
                dx.d[0] |= (was_z ? 1u : 0u);
            }

            /* Wave 1 (symmetric quad): gl0 = d01, gl1 = nQ_prev, gl2 = inv_Q, gl3 = d23 */
            Fe256 dx_peer1 = fe_shfl_xor(dx, 1);
            Fe256 nd_peer2 = fe_shfl_xor(nd_half, 2);
            Fe256 opA1     = fe_sel(gl == 2u, state_p, fe_sel(gl == 1u, nd_half,  dx));
            Fe256 opB1     = fe_sel(gl == 2u, p,       fe_sel(gl == 1u, nd_peer2, dx_peer1));
            Fe256 w1       = fe_mul_walk(opA1, opB1);

            /* Wave 2 (1-SHFL permutation): gl0 = inv_23, gl1 = acc_new, gl2 = inv_01, gl3 = Q_s */
            Fe256 w1_peer  = fe_shfl_idx(w1, (int)(qbase + ((0x36u >> (gl << 1u)) & 3u)));
            Fe256 opA2     = fe_sel(gl == 1u, state_p, w1);
            Fe256 w2       = fe_mul_walk(opA2, w1_peer);
            if (__builtin_expect(s > 0u, 1)) {
                if (gl == 1u) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 700)
                    store_pref4_ptr(pref_ptr_m4(qidx_cur), w2);
#else
                    store_pref4_ptr(cur_pref, w2);
#endif
                }
            }
            /* Zero-cost Warp Register Parking: gl==3 parks Q_s; gl==1 holds acc_new. */
            state_p = fe_sel((gl == 3u) || (s > 0u && gl == 1u), w2, state_p);

            /* Wave 3: exact dx^-1 across all 4 lanes */
            Fe256 inv_pair = fe_shfl_idx(w2, (int)(qbase + ((gl & 2u) ^ 2u)));
            Fe256 inv_b    = fe_mul_walk(inv_pair, dx_peer1);

            Fe256    rx         = fe_zero_dev();
            uint32_t j_next_out = 0u;
            bool     keep_next  = false;
            if (__builtin_expect(alive, 1)) {
                uint2 hot_out = kng_hot64_dead();
                if (__builtin_expect(!was_z, 1)) {
                    const uint32_t it       = kng_hot64_i_cur(hot.x);
                    const uint32_t step_neg = kng_hot64_step_neg(hot.x);
                    const uint32_t eps_in   = kng_hot64_eps_neg(hot.x);
                    const uint32_t esc_att  = kng_hot64_esc_att(hot.x);

                    Fe256 da = fe_sub_walk_dev(ld_smem_jx(jt), ld_smem_jx(it));
                    Fe256 db = ld_smem_jy(jt);
                    fe_neg_cond_walk_nz(db, step_neg);
                    db = fe_add_wh_norm(ld_smem_jy(it), db);
                    Fe256 num     = fe_add_lazy_wh(fe_mul_walk(wlam, da), db);
                    Fe256 q       = fe_mul_walk(num, inv_b);
                    Fe256 lam_cur = fe_add_wh_norm(wlam, q);
                    if (__builtin_expect(!fe_is_zero_dev(lam_cur), 1)) {
                        fe_neg_cond_walk_nz(lam_cur, step_neg ^ 1u);
                    }

                    Fe256 lam2 = fe_sqr_walk_m2(lam_cur);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 700)
                    store_wy_ptr(xy_ptr_m4(idx) + 64, lam_cur);
#else
                    store_wy_ptr(cur_xy + 64, lam_cur);
#endif
                    rx = fe_sub2_norm(lam2, wx, ld_smem_jx(jt));
                    Fe256 dx_prev = fe_sub_walk_dev(rx, ld_smem_jx(jt));
                    int sgn = fe_limb7_msb_sign_walk_dev(
                        ld_smem_jy(jt), lam_cur, dx_prev, params.wh_fb_scratch, idx_base);

                    if (__builtin_expect(sgn == 0, 0)) {
                        loc_ovf++;
                    } else {
                        loc_tot++;
                        if (__builtin_expect(jt >= KNG_JUMP_COUNT, 0)) {
                            loc_eb += (jt < KNG_HOT_JUMP_TOT) ? 1u : 0x10000u;
                        }

                        const uint32_t raw_neg  = (sgn < 0) ? 1u : 0u;
                        const uint32_t eps_step = eps_in ^ raw_neg;
                        const uint32_t jc       = kng_wh_main_j(rx.d[2], rx.d[3]);
                        const bool bounced      = (mode != KNG_MODE_CANON_ESC) &&
                                                  (raw_neg == 1u) && (jc == jt) &&
                                                  (jt < KNG_JUMP_COUNT) &&
                                                  fe_lt_prenorm_dev(wx, rx);

                        bool died = false;
                        uint4 sa = make_uint4(0u, 0u, 0u, 0u);
                        if (__builtin_expect(do_flush15, 0)) {
                            sa = load_cold_u4(&w_hot128[idx]);
                            uint2 jl0 = load_cold_u2(&w_jlog64[idx]);
                            uint2 jl1 = load_cold_u2(&w_jlog64[(size_t)stride + idx]);
                            add_smem_code_u128(sa, jl0.x & 1023u, s_jm);
                            add_smem_code_u128(sa, (jl0.x >> 10u) & 1023u, s_jm);
                            add_smem_code_u128(sa, (jl0.x >> 20u) & 1023u, s_jm);
                            add_smem_code_u128(sa, __funnelshift_r(jl0.x, jl0.y, 30u) & 1023u, s_jm);
                            add_smem_code_u128(sa, (jl0.y >> 8u) & 1023u, s_jm);

                            add_smem_code_u128(sa, jl1.x & 1023u, s_jm);
                            add_smem_code_u128(sa, (jl1.x >> 10u) & 1023u, s_jm);
                            add_smem_code_u128(sa, (jl1.x >> 20u) & 1023u, s_jm);
                            add_smem_code_u128(sa, __funnelshift_r(jl1.x, jl1.y, 30u) & 1023u, s_jm);
                            add_smem_code_u128(sa, (jl1.y >> 8u) & 1023u, s_jm);

                            add_smem_code_u128(sa, hot.y & 1023u, s_jm);
                            add_smem_code_u128(sa, (hot.y >> 10u) & 1023u, s_jm);
                            add_smem_code_u128(sa, (hot.y >> 20u) & 1023u, s_jm);
                            add_smem_code_u128(sa, (hot.y >> 30u) | ((hot.x >> 24u) << 2u), s_jm);
                            if (!bounced) {
                                add_smem_code_u128(sa, jt | (eps_in << 9u), s_jm);
                            }
                            int32_t hi_s = (int32_t)sa.w;
                            if (__builtin_expect(hi_s >= (1 << 30) || hi_s <= -(1 << 30), 0)) {
                                loc_ovf++;
                                died = true;
                            }
                        }

                        if (__builtin_expect((rx.d[5] <= params.any_dp_hi) && !died, 0)) {
                            if (emit_dp_cold_sm75(
                                    params.sched_L, params.k_br_mask,
                                    params.dp_thresh_hi, params.dp_thresh_lo,
                                    params.micro_dp_hi, params.micro_dp_lo, params.enable_micro_dp,
                                    lut, w_meta, w_hot128, w_jlog64, w_rare, dp_out,
                                    stride, idx, phase, rx, hot.x, hot.y, jt, eps_in, eps_step)) {
                                died = true;
                            }
                        }

                        if (__builtin_expect(bounced, 0)) {
                            rx = wx;
                        }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 700)
                        store_wx_ptr(xy_ptr_m4(idx), rx);
#else
                        store_wx_ptr(cur_xy, rx);
#endif

                        uint32_t code10 = 0u;
                        if (__builtin_expect(do_flush15 && !died, 0)) {
                            store_cold_u4(&w_hot128[idx], sa);
                        } else if (__builtin_expect(!died, 1)) {
                            uint32_t j_store = bounced ? 63u : jt;
                            code10 = (j_store & 0x3Fu) | (eps_in << 9u);
                            if (__builtin_expect(do_spill5, 0)) {
                                uint2 jl_out = make_uint2(hot.y, (hot.x >> 24u) | (code10 << 8u));
                                store_cold_u2(&w_jlog64[spill_off + idx], jl_out);
                            }
                        }

                        if (__builtin_expect(!died, 1)) {
                            uint32_t step_neg_out, eps_out, esc_att_out;
                            if (__builtin_expect(mode != KNG_MODE_CANON_ESC && raw_neg == 1u && jc == jt, 0)) {
                                if (bounced) {
                                    eps_out      = eps_in;
                                    step_neg_out = 1u;
                                    esc_att_out  = 1u;
                                    j_next_out   = kng_wh_esc_j(rx.d[0], rx.d[1], 0u);
                                } else {
                                    eps_out      = eps_step;
                                    step_neg_out = 1u;
                                    j_next_out   = kng_wh_esc_j(rx.d[0], rx.d[1], esc_att);
                                    esc_att_out  = (esc_att + 1u) & 3u;
                                }
                            } else {
                                eps_out      = eps_step;
                                step_neg_out = raw_neg;
                                esc_att_out  = 0u;
                                j_next_out   = jc;
                            }

                            uint32_t next_mode = mode;
                            if (__builtin_expect(mode != KNG_MODE_NORM || do_rare, 0)) {
                                uint32_t mj = step_canon_or_rare_cold(
                                    params.max_trail_ticks, w_meta, w_rare, dp_out, stride, idx,
                                    mode, j_next_out, esc_att_out, rx.d[0], rx.d[1], do_rare);
                                next_mode  = mj & 0xFFu;
                                j_next_out = mj >> 8u;
                            }

                            if (__builtin_expect(next_mode != KNG_MODE_DEAD, 1)) {
                                uint32_t base_x = kng_hot64_pack_ctrl(
                                    jt, j_next_out, esc_att_out, step_neg_out, next_mode, eps_out);
                                uint32_t out_x = base_x;
                                uint32_t out_y = 0u;
                                if (sub_phase != 4u) {
                                    uint32_t y_shift = sub_phase * 10u;
                                    out_x = base_x | ((sub_phase == 3u ? (code10 >> 2u) : 0u) << 24u);
                                    out_y = hot.y | (code10 << y_shift);
                                }
                                hot_out   = make_uint2(out_x, out_y);
                                keep_next = true;
                            }
                        }
                    }
                }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 700)
                store_hot_ptr(w_hot64 + (size_t)idx, hot_out);
            }

            if (s + 1u < b_th) {
                idx_cur  += idx_step;
                qidx_cur += qidx_step;
                hot = load_hot_ptr(w_hot64 + (size_t)idx_cur);
                wx  = load_wx_ptr(xy_ptr_m4(idx_cur));
            }

            Fe256 ndx = fe_one_dev();
            if (__builtin_expect(keep_next, 1)) {
                ndx = fe_sub_walk_dev(rx, ld_smem_jx(j_next_out));
                ndx.d[0] |= (fe_is_zero_dev(ndx) ? 1u : 0u);
            }
#else
                store_hot_ptr(cur_hot, hot_out);
            }

            if (s + 1u < b_th) {
                idx_cur += idx_step;
                asm("add.s64 %0, %0, %3;\n\t"
                    "add.s64 %1, %1, %4;\n\t"
                    "add.s64 %2, %2, %5;\n\t"
                    : "+l"(ptr_hot), "+l"(ptr_pref), "+l"(ptr_xy)
                    : "l"(bstep_hot), "l"(bstep_pref), "l"(bstep_xy));
                hot = load_hot_ptr(ptr_hot);
                wx  = load_wx_ptr(ptr_xy);
                if (__builtin_expect(s + 2u < b_th, 1)) {
                    if (gl == 2u) {
                        p = load_pref4_ptr(ptr_pref);
                    } else {
                        asm("" : "=r"(p.d[0]), "=r"(p.d[1]), "=r"(p.d[2]), "=r"(p.d[3]),
                                 "=r"(p.d[4]), "=r"(p.d[5]), "=r"(p.d[6]), "=r"(p.d[7]));
                    }
                } else {
                    p = fe_one_dev();
                }
            }

            Fe256 ndx = fe_one_dev();
            if (__builtin_expect(keep_next, 1)) {
                ndx = fe_sub_walk_dev(rx, ld_smem_jx(j_next_out));
                ndx.d[0] |= (fe_is_zero_dev(ndx) ? 1u : 0u);
            }
#endif

            /* Wave 6 (1-SHFL): gl0,1 = nd01, gl2 = inv_rem * Q_s, gl3 = nd23 */
            Fe256 peer6     = fe_shfl_xor(fe_sel(gl == 3u, state_p, ndx), 1);
            Fe256 opA6      = fe_sel(gl == 2u, state_p, ndx);
            Fe256 w6        = fe_mul_walk(opA6, peer6);
            state_p         = fe_sel(gl == 2u, w6, state_p);
            nd_half         = w6;
        }

        Fe256 nq_last   = fe_mul_walk(nd_half, fe_shfl_xor(nd_half, 2));
        Fe256 tot_acc   = fe_mul_walk(state_p, nq_last);
        Fe256 bcast_acc = fe_shfl_idx(tot_acc, (int)(qbase + 1u));
        Fe256 pair_in   = (gl >= 2u) ? bcast_acc : fe_one_dev();
        Fe256 inv_tot   = block_batch_inv_m2<BLOCK_THREADS>(pair_in, s_warp_roots);
        state_p         = (gl == 2u) ? inv_tot : fe_one_dev();
    }

    if (gl == 2u) {
        w_pts[inv_tail_base + (size_t)quad_base]                        = make_uint4(state_p.d[0], state_p.d[1], state_p.d[2], state_p.d[3]);
        w_pts[inv_tail_base + (size_t)n_quads_grid + (size_t)quad_base] = make_uint4(state_p.d[4], state_p.d[5], state_p.d[6], state_p.d[7]);
    }

    uint32_t loc_esc   = loc_eb & 0xFFFFu;
    uint32_t loc_brent = loc_eb >> 16u;
    uint32_t loc_ord   = loc_tot - loc_esc - loc_brent;
    #pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) {
        loc_ord   += __shfl_down_sync(0xFFFFFFFFu, loc_ord, mask);
        loc_esc   += __shfl_down_sync(0xFFFFFFFFu, loc_esc, mask);
        loc_brent += __shfl_down_sync(0xFFFFFFFFu, loc_brent, mask);
        loc_ovf   += __shfl_down_sync(0xFFFFFFFFu, loc_ovf, mask);
    }
    if ((tid & 31u) == 0u) {
        if (loc_ord   != 0u) atomicAdd(&dp_out->ord_steps,    loc_ord);
        if (loc_esc   != 0u) atomicAdd(&dp_out->esc_steps,    loc_esc);
        if (loc_brent != 0u) atomicAdd(&dp_out->brent_steps,  loc_brent);
        if (loc_ovf   != 0u) atomicAdd(&dp_out->ovf_respawns, loc_ovf);
    }
}

/* Dedicated TRUE 0-Spill m=1 Wormhole V2 + Limb-7 Walk Kernel (5.0M + 1S, 20-IMAD sign, 0 SHFL, 0 SEL -> 0 B spills!) */
template <uint32_t BLOCK_THREADS, uint32_t MIN_BLOCKS = 1u>
__global__ __launch_bounds__(BLOCK_THREADS, MIN_BLOCKS)
void k_walk_batch_sm61(
    CudaWalkParams params,
    const uint32_t *__restrict__ lut,
    uint4 *__restrict__ w_pts,
    uint32_t *__restrict__ w_meta,
    uint4 *__restrict__ w_hot128,
    int32_t *__restrict__ w_shi32,
    uint4 *__restrict__ w_rare,
    kng_output_ring_t *__restrict__ dp_out
) {
    constexpr uint32_t NUM_WARPS = BLOCK_THREADS / 32u;
    __shared__ uint4 s_jx_lo[KNG_LUT_TOT];
    __shared__ uint4 s_jx_hi[KNG_LUT_TOT];
    __shared__ uint4 s_jy_lo[KNG_LUT_TOT];
    __shared__ uint4 s_jy_hi[KNG_LUT_TOT];
    __shared__ uint4 s_jm[KNG_LUT_TOT];
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    __shared__ Fe256 s_warp_roots[2u * NUM_WARPS];
#else
    __shared__ Fe256 s_warp_roots[NUM_WARPS];
#endif

    const uint32_t tid            = threadIdx.x;
    const uint32_t stride         = params.num_walkers;
    const uint32_t b_th           = params.b_th;
    const uint32_t n_threads_grid = gridDim.x * BLOCK_THREADS;
    const uint32_t idx_base       = blockIdx.x * BLOCK_THREADS + tid;

    for (uint32_t k = tid; k < KNG_LUT_TOT; k += BLOCK_THREADS) {
        Fe256 lx, ly;
        U128  lm;
        if (k < KNG_JUMP_COUNT) {
            lx = load_lut_fe(lut, (size_t)k * 8u);
            ly = load_lut_fe(lut, 4096u + (size_t)k * 8u);
            lm = load_lut_u128(lut, 8192u + (size_t)k * 4u);
        } else if (k < KNG_HOT_JUMP_TOT) {
            uint32_t e = k - KNG_JUMP_COUNT;
            lx = load_lut_fe(lut, 10240u + (size_t)e * 8u);
            ly = load_lut_fe(lut, 10752u + (size_t)e * 8u);
            lm = load_lut_u128(lut, 11264u + (size_t)e * 4u);
        } else {
            uint32_t br = k - KNG_HOT_JUMP_TOT;
            lx = load_lut_fe(lut, 11520u + (size_t)br * 8u);
            ly = load_lut_fe(lut, 11776u + (size_t)br * 8u);
            lm = load_lut_u128(lut, 12032u + (size_t)br * 4u);
        }
        s_jx_lo[k] = make_uint4(lx.d[0], lx.d[1], lx.d[2], lx.d[3]);
        s_jx_hi[k] = make_uint4(lx.d[4], lx.d[5], lx.d[6], lx.d[7]);
        s_jy_lo[k] = make_uint4(ly.d[0], ly.d[1], ly.d[2], ly.d[3]);
        s_jy_hi[k] = make_uint4(ly.d[4], ly.d[5], ly.d[6], ly.d[7]);
        s_jm[k]    = make_uint4(lm.w[0], lm.w[1], lm.w[2], lm.w[3]);
    }
    __syncthreads();

    auto ld_smem_jx = [&](uint32_t j) -> Fe256 {
        uint4 lo = s_jx_lo[j];
        uint4 hi = s_jx_hi[j];
        Fe256 o = {{ lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w }};
        return o;
    };
    auto ld_smem_jy = [&](uint32_t j) -> Fe256 {
        uint4 lo = s_jy_lo[j];
        uint4 hi = s_jy_hi[j];
        Fe256 o = {{ lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w }};
        return o;
    };

    uint32_t loc_tot = 0u;
    uint32_t loc_eb  = 0u;
    uint32_t loc_ovf = 0u;

    if (params.steps_per_dispatch == 0u || n_threads_grid == 0u ||
        b_th == 0u || (size_t)b_th * n_threads_grid > (size_t)stride) {
        return;
    }

#if KNG_M1_WARP_TILED_PTS
    const size_t inv_tail_base = (size_t)10u * stride;
#else
    const size_t inv_tail_base = (size_t)8u * stride;
#endif
    Fe256 inv_all;
    if (__builtin_expect(params.pref_valid != 0u, 1)) {
        uint4 lo = w_pts[inv_tail_base + (size_t)idx_base];
        uint4 hi = w_pts[inv_tail_base + (size_t)n_threads_grid + (size_t)idx_base];
        inv_all.d[0] = lo.x; inv_all.d[1] = lo.y; inv_all.d[2] = lo.z; inv_all.d[3] = lo.w;
        inv_all.d[4] = hi.x; inv_all.d[5] = hi.y; inv_all.d[6] = hi.z; inv_all.d[7] = hi.w;
    } else {
        Fe256 acc = fe_one_dev();
        uint32_t idx = idx_base;
        #pragma unroll 1
        for (uint32_t b = 0u; b < b_th; ++b, idx += n_threads_grid) {
#if KNG_M1_WARP_TILED_PTS
            uint32_t hw   = __ldcs(hot128_slot_m1(w_pts, idx)).w;
#else
            uint32_t hw   = __ldcs(&w_hot128[idx]).w;
#endif
            Fe256    wx   = load_pts<KNG_LAYOUT_M1_LINEAR>(w_pts, KNG_PTS_WX, stride, idx);
            uint32_t mode = kng_hot_mode(hw);
            Fe256 dx = fe_one_dev();
            if (__builtin_expect(mode != KNG_MODE_DEAD, 1)) {
                uint32_t jt = kng_hot_j_next(hw);
                dx = fe_sub_walk_dev(wx, ld_smem_jx(jt));
                if (fe_is_zero_dev(dx)) dx = fe_one_dev();
            }
            if (b == 0u) {
                acc = dx;
            } else {
                store_pts<KNG_LAYOUT_M1_LINEAR>(w_pts, KNG_PTS_PREF, stride, idx, acc);
                acc = fe_mul_walk(acc, dx);
            }
        }
        inv_all = block_batch_inv_walk<BLOCK_THREADS>(acc, s_warp_roots);
    }

    const uint32_t any_dp_hi = (params.enable_micro_dp != 0u && params.micro_dp_hi > params.dp_thresh_hi)
        ? params.micro_dp_hi : params.dp_thresh_hi;
    const size_t wy_base_off   = (size_t)KNG_PTS_WY   * stride;
    const size_t pref_base_off = (size_t)KNG_PTS_PREF * stride;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900 || __CUDA_ARCH__ == 800)
    auto ld_u4_stream = [](const uint4 *ptr) -> uint4 {
        uint4 v;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 800)
        asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];"
            : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
            : "l"(ptr)
            : "memory");
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)
        asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];"
            : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
            : "l"(ptr)
            : "memory");
#else
        asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
            : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
            : "l"(ptr)
            : "memory");
#endif
        return v;
    };
    auto st_u4_stream = [](uint4 *ptr, uint4 v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 800)
        asm volatile("st.global.cg.v4.u32 [%0], {%1,%2,%3,%4};"
            :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
            : "memory");
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)
        asm volatile("st.global.wb.v4.u32 [%0], {%1,%2,%3,%4};"
            :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
            : "memory");
#else
        asm volatile("st.global.wt.v4.u32 [%0], {%1,%2,%3,%4};"
            :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
            : "memory");
#endif
    };
#elif KNG_M1_WARP_TILED_PTS && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 800)
    auto ld_u4_stream = [](const uint4 *ptr) -> uint4 { return __ldcs(ptr); };
    auto st_u4_stream = [](uint4 *ptr, uint4 v)       { __stwt(ptr, v); };
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800 && __CUDA_ARCH__ < 1000)
    uint64_t pol_last = 0ULL, pol_norm = 0ULL;
    asm("createpolicy.fractional.L2::evict_last.b64   %0, 1.0;" : "=l"(pol_last));
    asm("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(pol_norm));
    uint64_t pol_hot  = pol_norm;
    uint64_t pol_pref = pol_norm;
    {
        const uint64_t wx_wy_bytes = (uint64_t)stride * 64ULL;
        if ((uint64_t)params.persist_l2_bytes > wx_wy_bytes) {
            const uint64_t spare_bytes = (uint64_t)params.persist_l2_bytes - wx_wy_bytes;
            const uint64_t hot_per_blk = (uint64_t)b_th * (uint64_t)BLOCK_THREADS * 16ULL;
            const uint64_t hot_total   = (uint64_t)stride * 16ULL;
            if (spare_bytes >= hot_total) {
                pol_hot = pol_last;
                const uint64_t pref_per_blk = (uint64_t)b_th * (uint64_t)BLOCK_THREADS * 32ULL;
                if (((uint64_t)blockIdx.x + 1ULL) * pref_per_blk <= (spare_bytes - hot_total)) {
                    pol_pref = pol_last;
                }
            } else if (((uint64_t)blockIdx.x + 1ULL) * hot_per_blk <= spare_bytes) {
                pol_hot = pol_last;
            }
        }
    }
    auto ld_u4_pol = [](const uint4 *ptr, uint64_t pol) -> uint4 {
        uint4 v;
        asm volatile("ld.global.cs.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
            : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
            : "l"(ptr), "l"(pol));
        return v;
    };
    auto st_u4_pol = [](uint4 *ptr, uint4 v, uint64_t pol) {
        asm volatile("st.global.cs.L2::cache_hint.v4.u32 [%0], {%1,%2,%3,%4}, %5;"
            :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "l"(pol)
            : "memory");
    };
#endif
    auto load_pts_off_ptr = [&](const uint4 *ptr) -> Fe256 {
#if KNG_M1_WARP_TILED_PTS
        uint4 lo = ld_u4_stream(ptr);
        uint4 hi = ld_u4_stream(ptr + 32u);
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 800)
        uint4 lo = ld_u4_stream(ptr);
        uint4 hi = ld_u4_stream(ptr + (size_t)stride);
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800 && __CUDA_ARCH__ < 1000)
        uint4 lo = ld_u4_pol(ptr,                  pol_pref);
        uint4 hi = ld_u4_pol(ptr + (size_t)stride, pol_pref);
#else
        uint4 lo = __ldcs(ptr);
        uint4 hi = __ldcs(ptr + (size_t)stride);
#endif
        Fe256 r = {{ lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w }};
        return r;
    };
    auto store_pts_off_ptr = [&](uint4 *ptr, const Fe256 &v) {
#if KNG_M1_WARP_TILED_PTS
        st_u4_stream(ptr,       make_uint4(v.d[0], v.d[1], v.d[2], v.d[3]));
        st_u4_stream(ptr + 32u, make_uint4(v.d[4], v.d[5], v.d[6], v.d[7]));
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 800)
        st_u4_stream(ptr,                  make_uint4(v.d[0], v.d[1], v.d[2], v.d[3]));
        st_u4_stream(ptr + (size_t)stride, make_uint4(v.d[4], v.d[5], v.d[6], v.d[7]));
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800 && __CUDA_ARCH__ < 1000)
        st_u4_pol(ptr,                  make_uint4(v.d[0], v.d[1], v.d[2], v.d[3]), pol_pref);
        st_u4_pol(ptr + (size_t)stride, make_uint4(v.d[4], v.d[5], v.d[6], v.d[7]), pol_pref);
#else
        __stwt(ptr,                  make_uint4(v.d[0], v.d[1], v.d[2], v.d[3]));
        __stwt(ptr + (size_t)stride, make_uint4(v.d[4], v.d[5], v.d[6], v.d[7]));
#endif
    };
    auto load_pts_cs_ptr = [&](const uint4 *ptr) -> Fe256 {
#if KNG_M1_WARP_TILED_PTS
        uint4 lo = ld_u4_stream(ptr);
        uint4 hi = ld_u4_stream(ptr + 32u);
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 800)
        uint4 lo = ld_u4_stream(ptr);
        uint4 hi = ld_u4_stream(ptr + (size_t)stride);
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800 && __CUDA_ARCH__ < 1000)
        uint4 lo = ld_u4_pol(ptr,                  pol_last);
        uint4 hi = ld_u4_pol(ptr + (size_t)stride, pol_last);
#else
        uint4 lo = __ldcs(ptr);
        uint4 hi = __ldcs(ptr + (size_t)stride);
#endif
        Fe256 r = {{ lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w }};
        return r;
    };
    auto store_pts_wt_ptr = [&](uint4 *ptr, const Fe256 &v) {
#if KNG_M1_WARP_TILED_PTS
        st_u4_stream(ptr,       make_uint4(v.d[0], v.d[1], v.d[2], v.d[3]));
        st_u4_stream(ptr + 32u, make_uint4(v.d[4], v.d[5], v.d[6], v.d[7]));
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 800)
        st_u4_stream(ptr,                  make_uint4(v.d[0], v.d[1], v.d[2], v.d[3]));
        st_u4_stream(ptr + (size_t)stride, make_uint4(v.d[4], v.d[5], v.d[6], v.d[7]));
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800 && __CUDA_ARCH__ < 1000)
        st_u4_pol(ptr,                  make_uint4(v.d[0], v.d[1], v.d[2], v.d[3]), pol_last);
        st_u4_pol(ptr + (size_t)stride, make_uint4(v.d[4], v.d[5], v.d[6], v.d[7]), pol_last);
#else
        __stwt(ptr,                  make_uint4(v.d[0], v.d[1], v.d[2], v.d[3]));
        __stwt(ptr + (size_t)stride, make_uint4(v.d[4], v.d[5], v.d[6], v.d[7]));
#endif
    };
    auto load_hot128_ptr = [&](const uint4 *ptr) -> uint4 {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900 || __CUDA_ARCH__ == 800)
        return ld_u4_stream(ptr);
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800 && __CUDA_ARCH__ < 1000)
        return ld_u4_pol(ptr, pol_hot);
#else
        return __ldcs(ptr);
#endif
    };
    auto store_hot128_ptr = [&](uint4 *ptr, uint4 v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900 || __CUDA_ARCH__ == 800)
        st_u4_stream(ptr, v);
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800 && __CUDA_ARCH__ < 1000)
        st_u4_pol(ptr, v, pol_hot);
#else
        __stwt(ptr, v);
#endif
    };

#if !KNG_M1_WARP_TILED_PTS && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800 && __CUDA_ARCH__ < 1000)
    const uint64_t wy_bytes = (uint64_t)wy_base_off * 16ULL;
#endif
    #pragma unroll 1
    for (uint32_t batch = 0u; batch < params.steps_per_dispatch; ++batch) {
        const uint32_t do_rare  = (((params.batch_base + (uint64_t)batch) & (uint64_t)params.k_br_mask) == 0ULL) ? 1u : 0u;
        const bool dir_down = (((params.pref_parity + batch) & 1u) == 0u);
        const uint32_t b_start  = dir_down ? (b_th - 1u) : 0u;
        uint32_t idx_step = dir_down ? (0u - n_threads_grid) : n_threads_grid;
#if KNG_M1_WARP_TILED_PTS
        int64_t  bstep_pts = dir_down ? -((int64_t)(n_threads_grid >> 5u) * 4096LL) : ((int64_t)(n_threads_grid >> 5u) * 4096LL);
        asm("" : "+r"(idx_step), "+l"(bstep_pts));

        uint32_t idx_cur = b_start * n_threads_grid + idx_base;
        uint4 *ptr_pts   = w_pts + ((size_t)(idx_cur >> 5u) << 8u) + (size_t)(idx_cur & 31u);

        uint4 hot = load_hot128_ptr(ptr_pts + 192u);
        Fe256 wx  = load_pts_cs_ptr(ptr_pts);
        Fe256 p   = (b_th > 1u) ? load_pts_off_ptr(ptr_pts + 128u) : fe_one_dev();
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800 && __CUDA_ARCH__ < 1000)
        int64_t  bstep_u4 = dir_down ? -((int64_t)n_threads_grid * 16LL) : ((int64_t)n_threads_grid * 16LL);
        asm("" : "+r"(idx_step), "+l"(bstep_u4));

        uint32_t idx_cur = b_start * n_threads_grid + idx_base;
        uint4 *ptr_wx   = w_pts + (size_t)idx_cur;
        uint4 *ptr_pref = w_pts + pref_base_off + (size_t)idx_cur;
        uint4 *ptr_hot  = w_hot128 + (size_t)idx_cur;

        uint4 hot = load_hot128_ptr(ptr_hot);
        Fe256 wx  = load_pts_cs_ptr(ptr_wx);
        Fe256 p   = (b_th > 1u) ? load_pts_off_ptr(ptr_pref) : fe_one_dev();
#else
        asm("" : "+r"(idx_step));
        uint32_t idx_cur = b_start * n_threads_grid + idx_base;
        uint4 hot = load_hot128_ptr(w_hot128 + (size_t)idx_cur);
        Fe256 wx  = load_pts_cs_ptr(w_pts + (size_t)idx_cur);
#endif
        Fe256 acc_next = fe_one_dev();

        #pragma unroll 1
        for (uint32_t s = 0u; s < b_th; ++s) {
            const uint32_t idx = idx_cur;
#if KNG_M1_WARP_TILED_PTS
            uint4 *const cur_wx   = ptr_pts;
            uint4 *const cur_wy   = ptr_pts + 64u;
            uint4 *const cur_pref = ptr_pts + 128u;
            uint4 *const cur_hot  = ptr_pts + 192u;
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800 && __CUDA_ARCH__ < 1000)
            uint4 *const cur_wx   = ptr_wx;
            uint4 *cur_wy;
            asm("add.u64 %0, %1, %2;" : "=l"(cur_wy) : "l"(cur_wx), "l"(wy_bytes));
            uint4 *const cur_pref = ptr_pref;
            uint4 *const cur_hot  = ptr_hot;
#else
            uint4 *const cur_wx   = w_pts + (size_t)idx;
            uint4 *const cur_wy   = w_pts + wy_base_off + (size_t)idx;
            uint4 *const cur_pref = w_pts + pref_base_off + (size_t)idx;
            uint4 *const cur_hot  = w_hot128 + (size_t)idx;
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ < 1000)
            Fe256 p;
            if (__builtin_expect(s + 1u < b_th, 1)) {
                p = load_pts_off_ptr(cur_pref);
            }
#endif
#endif
            uint32_t mode  = kng_hot_mode(hot.w);
            uint32_t alive = (mode != KNG_MODE_DEAD) ? 1u : 0u;
            uint32_t jt    = kng_hot_j_next(hot.w);
            uint32_t was_z = 0u;
            Fe256 inv_b;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
            {
                Fe256 dx = fe_one_dev();
                if (__builtin_expect(alive != 0u, 1)) {
                    dx    = fe_sub_walk_dev(wx, ld_smem_jx(jt));
                    was_z = fe_is_zero_dev(dx) ? 1u : 0u;
                    dx.d[0] |= was_z;
                }
                if (__builtin_expect(s + 1u < b_th, 1)) {
                    Fe256 inv_next = fe_mul_walk(inv_all, dx);
                    asm volatile("" ::: "memory");
                    inv_b = fe_mul_walk(inv_all, load_pts_off_ptr(cur_pref));
                    asm volatile("" ::: "memory");
                    inv_all = inv_next;
                } else {
                    inv_b = inv_all;
                }
            }
            Fe256 wlam = load_pts_cs_ptr(cur_wy);
#else
            Fe256 wlam = load_pts_cs_ptr(cur_wy);
            Fe256 dx;
            if (__builtin_expect(alive != 0u, 1)) {
                dx    = fe_sub_walk_dev(wx, ld_smem_jx(jt));
                was_z = fe_is_zero_dev(dx) ? 1u : 0u;
                dx.d[0] |= was_z;
            } else {
                dx = fe_one_dev();
            }

            /* Issue inv_next = inv_all*dx FIRST (dx already in regs!) so p's latency is 100% hidden! */
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900 || __CUDA_ARCH__ == 800)
            Fe256 inv_next = fe_mul_walk(inv_all, dx);
            inv_b          = fe_mul_walk(inv_all, p);
            inv_all        = inv_next;
#else
            if (__builtin_expect(s + 1u < b_th, 1)) {
                Fe256 inv_next = fe_mul_walk(inv_all, dx);
                inv_b          = fe_mul_walk(inv_all, p);
                inv_all        = inv_next;
            } else {
                inv_b          = inv_all;
            }
#endif
#endif

            Fe256    rx         = fe_zero_dev();
            uint32_t j_next_out = 0u;
            uint32_t keep_next  = 0u;
            if (__builtin_expect((alive & (was_z ^ 1u)) != 0u, 1)) {
                const uint32_t it       = kng_hot_i_cur(hot.w);
                const uint32_t step_neg = kng_hot_step_neg(hot.w);
                const uint32_t eps_in   = kng_hot_eps_neg(hot.w);
                const uint32_t esc_att  = kng_hot_esc_att(hot.w);
                const uint32_t l3_in    = kng_hot_lo7(hot.w);

                Fe256 num = fe_mul_walk(wlam, fe_sub_walk_dev(ld_smem_jx(jt), ld_smem_jx(it)));
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
                asm volatile("" ::: "memory");
#endif
                {
                    Fe256 db = ld_smem_jy(jt);
                    fe_neg_cond_walk_nz(db, step_neg);
                    db = fe_add_wh_norm(ld_smem_jy(it), db);
                    num = fe_add_lazy_wh(num, db);
                }
                Fe256 q = fe_mul_walk(num, inv_b);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
                asm volatile("" ::: "memory");
#endif
                Fe256 lam_cur = fe_add_wh_norm(wlam, q);
                if (__builtin_expect(!fe_is_zero_dev(lam_cur), 1)) {
                    fe_neg_cond_walk_nz(lam_cur, step_neg ^ 1u);
                }

                Fe256 lam2 = fe_sqr_walk(lam_cur);
                store_pts_wt_ptr(cur_wy, lam_cur);
#if KNG_M1_WARP_TILED_PTS
                if (__builtin_expect(s + 1u < b_th, 1)) {
                    const uint4 *nxt;
                    asm("add.s64 %0, %1, %2;" : "=l"(nxt) : "l"(ptr_pts), "l"(bstep_pts));
                    asm volatile(
                        "prefetch.global.L2 [%0];\n\t"
                        "prefetch.global.L2 [%0+512];\n\t"
                        "prefetch.global.L2 [%0+1024];\n\t"
                        "prefetch.global.L2 [%0+1536];\n\t"
                        "prefetch.global.L2 [%0+2048];\n\t"
                        "prefetch.global.L2 [%0+2560];\n\t"
                        "prefetch.global.L2 [%0+3072];\n\t"
                        :: "l"(nxt));
                }
#endif
                rx = fe_sub2_norm(lam2, wx, ld_smem_jx(jt));
                Fe256 dx_prev = fe_sub_walk_dev(rx, ld_smem_jx(jt));
                int sgn = fe_limb7_msb_sign_walk_dev(
                    ld_smem_jy(jt), lam_cur, dx_prev, params.wh_fb_scratch, idx_base);

                if (__builtin_expect(sgn == 0, 0)) {
                    loc_ovf++;
                    store_hot128_ptr(cur_hot, kng_hot_dead_u4());
                } else {
                    uint4 jm = s_jm[jt];
                    loc_tot++;
                    if (__builtin_expect(jt >= KNG_JUMP_COUNT, 0)) {
                        loc_eb += (jt < KNG_HOT_JUMP_TOT) ? 1u : 0x10000u;
                    }

                    uint32_t raw_neg  = (sgn < 0) ? 1u : 0u;
                    uint32_t eps_step = eps_in ^ raw_neg;
                    uint32_t smask    = 0u - eps_in;
                    uint32_t x0 = jm.x ^ smask, x1 = jm.y ^ smask, x2 = jm.z ^ smask, x3 = jm.w ^ smask;
                    uint32_t n0, n1, n2, n3;
                    asm(
                        "{\n\t"
                        ".reg .u32 _cf;\n\t"
                        "add.cc.u32  _cf, %12, 1;\n\t"
                        "addc.cc.u32 %0,  %4,  %8;\n\t"
                        "addc.cc.u32 %1,  %5,  %9;\n\t"
                        "addc.cc.u32 %2,  %6,  %10;\n\t"
                        "addc.u32    %3,  %7,  %11;\n\t"
                        "}\n\t"
                        : "=r"(n0), "=r"(n1), "=r"(n2), "=r"(n3)
                        : "r"(hot.x), "r"(hot.y), "r"(hot.z), "r"(l3_in),
                          "r"(x0), "r"(x1), "r"(x2), "r"(x3), "r"(smask)
                    );
                    uint32_t nl3 = n3 & KNG_HOT_LO7_MASK;
                    int32_t  cy  = ((int32_t)n3) >> 7;

                    uint32_t jc = kng_wh_main_j(rx.d[2], rx.d[3]);
                    bool bounced = (mode != KNG_MODE_CANON_ESC) &&
                                   (raw_neg == 1u) && (jc == jt) &&
                                   (jt < KNG_JUMP_COUNT) &&
                                   fe_lt_prenorm_dev(wx, rx);

                    uint32_t died = 0u;
                    if (__builtin_expect(!bounced && cy != 0, 0)) {
                        int32_t nhi = w_shi32[idx] + cy;
                        w_shi32[idx] = nhi;
                        if (__builtin_expect(nhi >= (1 << 23) || nhi <= -(1 << 23), 0)) {
                            loc_ovf++;
                            died = 1u;
                        }
                    }

                    if (__builtin_expect(rx.d[5] <= any_dp_hi && died == 0u, 0)) {
                        int32_t dp_cy = bounced ? cy : 0;
                        if (dev_thresh_hit(rx, params.dp_thresh_hi, params.dp_thresh_lo)) {
                            if (emit_dp_cold(params.sched_L, params.k_br_mask, w_meta, w_shi32, w_rare, dp_out,
                                             stride, idx, rx, eps_step, n0, n1, n2, nl3, dp_cy, 0u)) {
                                died = 1u;
                            }
                        } else if (params.enable_micro_dp != 0u && dev_thresh_hit(rx, params.micro_dp_hi, params.micro_dp_lo)) {
                            (void)emit_dp_cold(params.sched_L, params.k_br_mask, w_meta, w_shi32, w_rare, dp_out,
                                               stride, idx, rx, eps_step, n0, n1, n2, nl3, dp_cy, 1u);
                        }
                    }

                    if (__builtin_expect(bounced, 0)) {
                        rx  = wx;
                        n0  = hot.x;
                        n1  = hot.y;
                        n2  = hot.z;
                        nl3 = l3_in;
                    }
                    store_pts_wt_ptr(cur_wx, rx);

                    if (__builtin_expect(died == 0u, 1)) {
                        uint32_t step_neg_out, eps_out, esc_att_out;
                        if (__builtin_expect(mode != KNG_MODE_CANON_ESC && raw_neg == 1u && jc == jt, 0)) {
                            if (bounced) {
                                eps_out      = eps_in;
                                step_neg_out = 1u;
                                esc_att_out  = 1u;
                                j_next_out   = kng_wh_esc_j(rx.d[0], rx.d[1], 0u);
                            } else {
                                eps_out      = eps_step;
                                step_neg_out = 1u;
                                j_next_out   = kng_wh_esc_j(rx.d[0], rx.d[1], esc_att);
                                esc_att_out  = (esc_att + 1u) & 3u;
                            }
                        } else {
                            eps_out      = eps_step;
                            step_neg_out = raw_neg;
                            esc_att_out  = 0u;
                            j_next_out   = jc;
                        }

                        uint32_t next_mode = mode;
                        if (__builtin_expect(mode != KNG_MODE_NORM || do_rare != 0u, 0)) {
                            uint32_t mj = step_canon_or_rare_cold(
                                params.max_trail_ticks, w_meta, w_rare, dp_out, stride, idx,
                                mode, j_next_out, esc_att_out, rx.d[0], rx.d[1], do_rare != 0u);
                            next_mode  = mj & 0xFFu;
                            j_next_out = mj >> 8u;
                        }

                        if (__builtin_expect(next_mode == KNG_MODE_DEAD, 0)) {
                            died = 1u;
                        } else {
                            store_hot128_ptr(cur_hot, make_uint4(n0, n1, n2,
                                kng_hot_pack_w(nl3, next_mode, step_neg_out, eps_out, esc_att_out, jt, j_next_out)));
                        }
                    }

                    if (__builtin_expect(died != 0u, 0)) {
                        store_hot128_ptr(cur_hot, kng_hot_dead_u4());
                    } else {
                        keep_next = 1u;
                    }
                }
            } else if (alive != 0u) {
                loc_ovf++;
                store_hot128_ptr(cur_hot, kng_hot_dead_u4());
            }

#if KNG_M1_WARP_TILED_PTS
            if (__builtin_expect(s != 0u, 1)) {
                store_pts_off_ptr(cur_pref, acc_next);
            }
#endif
            if (__builtin_expect(s + 1u < b_th, 1)) {
                idx_cur += idx_step;
#if KNG_M1_WARP_TILED_PTS
                asm("add.s64 %0, %0, %1;\n\t"
                    : "+l"(ptr_pts)
                    : "l"(bstep_pts));
                hot = load_hot128_ptr(ptr_pts + 192u);
                wx  = load_pts_cs_ptr(ptr_pts);
                if (__builtin_expect(s + 2u < b_th, 1)) {
                    p = load_pts_off_ptr(ptr_pts + 128u);
                } else {
                    p = fe_one_dev();
                }
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800 && __CUDA_ARCH__ < 1000)
                asm("add.s64 %0, %0, %3;\n\t"
                    "add.s64 %1, %1, %3;\n\t"
                    "add.s64 %2, %2, %3;\n\t"
                    : "+l"(ptr_wx), "+l"(ptr_pref), "+l"(ptr_hot)
                    : "l"(bstep_u4));
                hot = load_hot128_ptr(ptr_hot);
                wx  = load_pts_cs_ptr(ptr_wx);
                if (__builtin_expect(s + 2u < b_th, 1)) {
                    p = load_pts_off_ptr(ptr_pref);
                }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900 || __CUDA_ARCH__ == 800)
                else {
                    p = fe_one_dev();
                }
#endif
#else
                hot = load_hot128_ptr(w_hot128 + (size_t)idx_cur);
                wx  = load_pts_cs_ptr(w_pts + (size_t)idx_cur);
#endif
            }

            Fe256 ndx;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900 || __CUDA_ARCH__ == 800)
            {
                ndx = fe_sub_walk_dev(rx, ld_smem_jx(j_next_out));
                ndx.d[0] |= (fe_is_zero_dev(ndx) ? 1u : 0u);
                if (__builtin_expect(keep_next == 0u, 0)) {
                    ndx = fe_one_dev();
                }
            }
#else
            if (__builtin_expect(keep_next != 0u, 1)) {
                ndx = fe_sub_walk_dev(rx, ld_smem_jx(j_next_out));
                ndx.d[0] |= (fe_is_zero_dev(ndx) ? 1u : 0u);
            } else {
                ndx = fe_one_dev();
            }
#endif

#if KNG_M1_WARP_TILED_PTS
            acc_next = fe_mul_walk_inl(acc_next, ndx);
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 800)
            if (__builtin_expect(s != 0u, 1)) {
                store_pts_off_ptr(cur_pref, acc_next);
            }
            acc_next = fe_mul_walk_inl(acc_next, ndx);
#else
            if (__builtin_expect(s == 0u, 0)) {
                acc_next = ndx;
            } else {
                store_pts_off_ptr(cur_pref, acc_next);
                acc_next = fe_mul_walk_inl(acc_next, ndx);
            }
#endif
        }

        inv_all = block_batch_inv_walk<BLOCK_THREADS>(acc_next, s_warp_roots);
    }

    w_pts[inv_tail_base + (size_t)idx_base]                          = make_uint4(inv_all.d[0], inv_all.d[1], inv_all.d[2], inv_all.d[3]);
    w_pts[inv_tail_base + (size_t)n_threads_grid + (size_t)idx_base] = make_uint4(inv_all.d[4], inv_all.d[5], inv_all.d[6], inv_all.d[7]);

    uint32_t loc_esc   = loc_eb & 0xFFFFu;
    uint32_t loc_brent = loc_eb >> 16u;
    uint32_t loc_ord   = loc_tot - loc_esc - loc_brent;
    #pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) {
        loc_ord   += __shfl_down_sync(0xFFFFFFFFu, loc_ord, mask);
        loc_esc   += __shfl_down_sync(0xFFFFFFFFu, loc_esc, mask);
        loc_brent += __shfl_down_sync(0xFFFFFFFFu, loc_brent, mask);
        loc_ovf   += __shfl_down_sync(0xFFFFFFFFu, loc_ovf, mask);
    }
    if ((tid & 31u) == 0u) {
        if (loc_ord   != 0u) atomicAdd(&dp_out->ord_steps,    loc_ord);
        if (loc_esc   != 0u) atomicAdd(&dp_out->esc_steps,    loc_esc);
        if (loc_brent != 0u) atomicAdd(&dp_out->brent_steps,  loc_brent);
        if (loc_ovf   != 0u) atomicAdd(&dp_out->ovf_respawns, loc_ovf);
    }
}

#include "cuda_onchip_walk.cuh"
#include "cuda_async_split.cuh"

/* ==================== Host CUDA Backend Context & VTable ==================== */

struct CudaBackendCtx {
    int                   device_index;
    KngLayoutMode         layout_mode;
    uint32_t              sm_count;
    uint32_t              block_threads;
    uint32_t              min_blocks_per_sm;
    uint32_t              b_th;
    uint32_t              num_walkers;
    uint32_t              grid_blocks;
    size_t                pts_words;
    size_t                meta_words;
    uint64_t              batch_base;
    bool                  enable_micro_dp;
    bool                  m1_warp_tiled_pts;
    bool                  use_m4_walk;
    bool                  pref_valid;
    uint32_t              pref_parity;
    uint32_t              jlog_phase;
    uint32_t              persist_l2_bytes;
    uint32_t              onchip_pin;
    uint32_t              smem_pref_slots;
    uint32_t              reg_pref_slots;
    uint32_t              async_consumer_sms;
    bool                  use_onchip_kernel;
    bool                  use_asm_engine;
    KngCudaAsmHandle      asm_walk;
    kng_puzzle_config_t   puzzle;
    kng_sched_meta_t      sched_meta;

    uint32_t             *d_lut;
    uint32_t             *d_sched;
    uint4                *d_w_pts;
    uint32_t             *d_w_meta;
    uint4                *d_w_hot128;
    uint2                *d_w_hot64;
    uint2                *d_w_jlog64;
    int32_t              *d_w_shi32;
    uint4                *d_w_rare;
    Fe256                *d_wh_fb_scratch;
    kng_output_ring_t    *d_dp_out;
    kng_output_ring_t    *h_dp_out; /* Pinned host-mapped ring buffer */
    KngAsyncInvSlot      *d_async_inv_slots;
    uint32_t             *d_async_abort;

    cudaStream_t          stream;
    cudaEvent_t           ev_start;
    cudaEvent_t           ev_stop;
};

template <KngLayoutMode LAYOUT>
__global__ void k_init_dead_walkers(
    uint32_t nw,
    uint64_t base_seed,
    uint32_t dead_flags,
    uint32_t *__restrict__ w_meta,
    uint4 *__restrict__ w_hot128,
    uint2 *__restrict__ w_hot64
) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nw) return;

    uint64_t z = base_seed + ((uint64_t)(idx + 1u) * 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    z = z ^ (z >> 31);
    uint32_t rlo = (uint32_t)(z & 0xFFFFFFFFULL);
    uint32_t rhi = (uint32_t)(z >> 32);
    if (rlo == 0u && rhi == 0u) rlo = 1u;

    w_meta[(size_t)KNG_META_FLAGS  * nw + idx] = dead_flags;
    w_meta[(size_t)KNG_META_RNG_LO * nw + idx] = rlo;
    w_meta[(size_t)KNG_META_RNG_HI * nw + idx] = rhi;
    if constexpr (LAYOUT == KNG_LAYOUT_M1_LINEAR) {
        (void)w_hot64;
        *hot128_slot_m1(w_hot128, idx) = kng_hot_dead_u4();
    } else {
        w_hot128[idx] = make_uint4(0u, 0u, 0u, 0u);
        w_hot64[idx]  = kng_hot64_dead();
    }
}

static bool substr_ci(const char *haystack, const char *needle) {
    if (!needle || !needle[0]) return true;
    if (!haystack) return false;
    size_t nlen = strlen(needle);
    for (const char *p = haystack; *p; ++p) {
        size_t i = 0;
        while (i < nlen && p[i] && tolower((unsigned char)p[i]) == tolower((unsigned char)needle[i])) {
            i++;
        }
        if (i == nlen) return true;
    }
    return false;
}

static uint64_t cuda_vram_budget_auto(uint64_t free_vram, uint64_t total_vram) {
    uint64_t cap_free  = (free_vram * 75ULL) / 100ULL;
    uint64_t cap_total = (total_vram * 72ULL) / 100ULL;
    uint64_t base      = (cap_free < cap_total) ? cap_free : cap_total;
    const uint64_t margin = 256ULL * 1024ULL * 1024ULL;
    if (base > margin) {
        return base - margin;
    }
    uint64_t fallback = (free_vram * 60ULL) / 100ULL;
    return (fallback > (128ULL * 1024ULL * 1024ULL)) ? (fallback - 64ULL * 1024ULL * 1024ULL) : fallback;
}

static uint64_t cuda_vram_budget_override(uint64_t free_vram, uint64_t total_vram) {
    uint64_t cap_free  = (free_vram * 85ULL) / 100ULL;
    uint64_t cap_total = (total_vram * 85ULL) / 100ULL;
    uint64_t base      = (cap_free < cap_total) ? cap_free : cap_total;
    const uint64_t margin = 256ULL * 1024ULL * 1024ULL;
    if (base > margin) {
        return base - margin;
    }
    return (free_vram * 75ULL) / 100ULL;
}

static uint64_t cuda_estimate_vram_bytes(
    KngLayoutMode layout_mode,
    bool m1_warp_tiled_pts,
    uint32_t nw,
    uint32_t grid_blocks,
    uint32_t block_threads
) {
    uint64_t per_walker = (layout_mode == KNG_LAYOUT_M1_LINEAR)
        ? (m1_warp_tiled_pts ? 284ULL : 268ULL)
        : 288ULL;
    uint64_t tail_bytes = (uint64_t)grid_blocks * (uint64_t)block_threads * (32ULL + 96ULL);
    uint64_t fixed_misc = 8ULL * 1024ULL * 1024ULL;
    return (uint64_t)nw * per_walker + tail_bytes + fixed_misc;
}

static bool cuda_parse_env_u32(
    const char *name,
    uint32_t min_v,
    uint32_t max_v,
    uint32_t *out_v
) {
    const char *raw = getenv(name);
    if (!raw || !raw[0]) return false;
    if (raw[0] == '-' || raw[0] == '+') {
        fprintf(stderr, "[cuda] Ignoring invalid %s=\"%s\" (expected unsigned integer in [%u..%u]).\n",
                name, raw, min_v, max_v);
        return false;
    }
    char *end = NULL;
    unsigned long long parsed = strtoull(raw, &end, 10);
    if (!end || *end != '\0' || parsed < (unsigned long long)min_v || parsed > (unsigned long long)max_v) {
        fprintf(stderr, "[cuda] Ignoring invalid %s=\"%s\" (expected integer in [%u..%u]).\n",
                name, raw, min_v, max_v);
        return false;
    }
    *out_v = (uint32_t)parsed;
    return true;
}

typedef struct {
    uint32_t    block_threads;  /* 128, 256, or 512 */
    uint32_t    default_b_th;   /* default walkers per thread */
    uint32_t    blocks_per_sm;  /* 1..4 blocks per SM */
    const char *profile_name;
    bool        is_tuned;
    bool        env_overridden;
} CudaArchProfile;

static KngLayoutMode cuda_select_layout_mode(
    uint32_t cc_major,
    uint32_t cc_minor,
    uint64_t l2_cache_bytes,
    bool apply_env_overrides,
    bool *out_env_overridden
) {
    /* Hardware-verified layout selection across 10 CUDA architectures:
     * - m=1 (linear, 5M+1S, 0 SHFL/SEL/jlog, 0 B spills):
     *   - sm_61 Pascal (cc < 7)
     *   - sm_80 A100 HBM2e (6.91 Gops/s active, 6.62 Gops/s rig sustained at b_th=1024)
     *   - sm_89 Ada large-L2 (>=24 MiB, e.g. RTX 4090: 12.60 Gops/s active)
     *   - sm_90 Hopper H100/H200 HBM3 (12.33 Gops/s active, 11.81 Gops/s rig sustained at b_th=1024)
     *   - sm_100 Blackwell DC (8 TB/s HBM3e B200: 15.70 Gops/s active)
     *   - sm_120 Blackwell Consumer/Workstation (RTX 5090 17.42, RTX 5080 9.28 Gops/s)
     * - m=2 (2-KiB tiled + jlog, 20% less HBM/VRAM traffic, 0 B spills):
     *   - sm_70/sm_75 Volta/Turing (RTX 2070: 2.07 Gops/s active)
     *   - sm_86 Ampere small-L2 (A40/RTX 3090: 3.43 Gops/s at b_th=6)
     *   - sm_89 Ada small-L2 (<24 MiB) */
    const bool has_large_l2 = (l2_cache_bytes >= 24ULL * 1024ULL * 1024ULL);
    const bool prefer_m1 = (cc_major < 7u) ||
                           (cc_major >= 9u) ||
                           (cc_major == 8u && cc_minor == 0u) ||
                           (cc_major == 8u && cc_minor == 9u && has_large_l2);
    KngLayoutMode mode = prefer_m1 ? KNG_LAYOUT_M1_LINEAR : KNG_LAYOUT_M2_TILED_JLOG;
    if (out_env_overridden) *out_env_overridden = false;
    if (apply_env_overrides) {
        const char *raw = getenv("KNG_CUDA_LAYOUT");
        if (raw && raw[0]) {
            if (strcmp(raw, "m1") == 0 || strcmp(raw, "M1") == 0 || strcmp(raw, "1") == 0) {
                mode = KNG_LAYOUT_M1_LINEAR;
                if (out_env_overridden) *out_env_overridden = true;
            } else if (strcmp(raw, "m2") == 0 || strcmp(raw, "M2") == 0 || strcmp(raw, "2") == 0 ||
                       strcmp(raw, "m4") == 0 || strcmp(raw, "M4") == 0 || strcmp(raw, "4") == 0) {
                mode = KNG_LAYOUT_M2_TILED_JLOG;
                if (out_env_overridden) *out_env_overridden = true;
            } else {
                fprintf(stderr, "[cuda] Ignoring invalid KNG_CUDA_LAYOUT=\"%s\" (expected m1, m2, or m4).\n", raw);
            }
        }
    }
    return mode;
}

static uint32_t cuda_l2_b_th_m1(
    uint32_t sm_count,
    uint64_t l2_cache_bytes,
    uint64_t fill_pct,
    uint32_t threads_per_sm
) {
    if (sm_count == 0u || l2_cache_bytes == 0ULL) return 13u;
    /* m=1 hot state = 112 B/walker (WX 32 + WY 32 + PREF 32 + hot128 16, 0 cold arrays).
     * At default 512 threads/SM:
     * - sm_120 (fill_pct=96): RTX 5090 (96 MiB/170 SMs) -> 9 (17.42 Gops/s),
     *                         RTX 5080 (64 MiB/84 SMs)  -> 13 (9.31 Gops/s),
     *                         RTX PRO 4500 (64 MiB/82 SMs) -> 13,
     *                         RTX PRO 4000 / 5070 Ti (48 MiB/70 SMs) -> 12 (4.96 Gops/s, +2.2% vs 11).
     * - sm_89  (>=64 MiB fill_pct=98, <64 MiB fill_pct=85):
     *                         RTX 4090 (72 MiB/128 SMs) -> 10 (12.60 Gops/s),
     *                         NVIDIA L4 (48 MiB/58 SMs) -> 12 (3.10 Gops/s, +6.2% vs 14). */
    uint64_t t_per_sm = (threads_per_sm > 0u) ? (uint64_t)threads_per_sm : 512ULL;
    uint64_t denom    = (uint64_t)sm_count * t_per_sm * 112ULL;
    uint32_t b        = (uint32_t)(((l2_cache_bytes * fill_pct) / 100ULL) / denom);
    if (b < 6u)  b = 6u;
    if (b > 64u) b = 64u;
    return b;
}

static uint32_t cuda_l2_b_th_m2_large(
    uint32_t sm_count,
    uint64_t l2_cache_bytes,
    uint32_t threads_per_sm
) {
    if (sm_count == 0u || l2_cache_bytes == 0ULL) return 12u;
    /* m=2 hot state = 88 B/walker (WX 32 + WY 32 + PREF 16 + hot64 8).
     * Target 95% L2 footprint, floor-even (12 on RTX 4090, 18 on 4080, 12 on 5090 at 512 threads/SM). */
    uint64_t t_per_sm = (threads_per_sm > 0u) ? (uint64_t)threads_per_sm : 512ULL;
    uint64_t denom    = (uint64_t)sm_count * t_per_sm * 88ULL;
    uint32_t b        = (uint32_t)(((l2_cache_bytes * 95ULL) / 100ULL) / denom);
    b = (b / 2u) * 2u;
    if (b < 4u)  b = 4u;
    if (b > 64u) b = 64u;
    return b;
}

static uint32_t cuda_l2_b_th_m2_small(
    uint32_t sm_count,
    uint64_t l2_cache_bytes,
    uint32_t threads_per_sm
) {
    if (sm_count == 0u || l2_cache_bytes == 0ULL) return 6u;
    /* Small-L2 Ampere (sm_86, 4-6 MiB L2): fit PREF + hot64 (24 B/walker) in L2 (6 on A40/3090/3080 at 512 t/SM). */
    uint64_t t_per_sm = (threads_per_sm > 0u) ? (uint64_t)threads_per_sm : 512ULL;
    uint64_t denom    = (uint64_t)sm_count * t_per_sm * 24ULL;
    uint32_t b        = (uint32_t)(l2_cache_bytes / denom);
    b = (b / 2u) * 2u;
    if (b < 6u)  b = 6u;
    if (b > 32u) b = 32u;
    return b;
}

static uint32_t cuda_l2_b_th_m2_hopper(
    uint32_t sm_count,
    uint64_t l2_cache_bytes,
    uint32_t threads_per_sm
) {
    if (sm_count == 0u || l2_cache_bytes == 0ULL) return 22u;
    /* Hopper H100/H200 (sm_90, 50 MiB L2, 3.35+ TB/s HBM3):
     * Pin PREF + hot64 (24 B/walker) inside ~70% of L2 while WX+WY stream HBM3.
     * H100 SXM5 (132 SMs, 50 MiB) -> 22 (10.52 Gops/s, +18.1% vs full-L2 b_th=8 at 512 t/SM). */
    uint64_t t_per_sm = (threads_per_sm > 0u) ? (uint64_t)threads_per_sm : 512ULL;
    uint64_t denom    = (uint64_t)sm_count * t_per_sm * 24ULL;
    uint32_t b        = (uint32_t)(((l2_cache_bytes * 70ULL) / 100ULL) / denom);
    b = (b / 2u) * 2u;
    if (b < 8u)  b = 8u;
    if (b > 64u) b = 64u;
    return b;
}

static CudaArchProfile cuda_select_arch_profile(
    uint32_t cc_major,
    uint32_t cc_minor,
    uint32_t sm_count,
    uint64_t l2_cache_bytes,
    KngLayoutMode layout_mode,
    bool apply_env_overrides,
    const char *dev_name = NULL
) {
    CudaArchProfile p;
    p.block_threads  = CUDA_DEFAULT_BLOCK_THREADS;
    p.default_b_th   = (layout_mode == KNG_LAYOUT_M1_LINEAR)
        ? CUDA_DEFAULT_B_TH_M1 : CUDA_DEFAULT_B_TH_M2;
    p.blocks_per_sm  = 1u;
    p.profile_name   = "sm_generic-provisional";
    p.is_tuned       = false;
    p.env_overridden = false;

    const bool has_large_l2 = (l2_cache_bytes >= 24ULL * 1024ULL * 1024ULL);

    if (cc_major >= 12u) {
        p.block_threads = 512u;
        p.blocks_per_sm = 1u;
        p.profile_name  = "sm_120-blackwell";
        p.is_tuned      = (cc_major == 12u && cc_minor == 0u);
    } else if (cc_major < 7u) {
        p.block_threads = 512u;
        p.blocks_per_sm = 1u;
        p.profile_name  = "sm_61-pascal";
        p.is_tuned      = (cc_major == 6u && cc_minor == 1u);
    } else if (cc_major == 7u && cc_minor == 0u) {
        /* Volta V100 (sm_70, 900 GB/s HBM2, 6 MiB L2): provisional m=2 streaming profile (0 B spills). */
        p.block_threads = 512u;
        p.blocks_per_sm = 1u;
        p.profile_name  = "sm_70-volta";
        p.is_tuned      = false;
    } else if (cc_major == 7u && cc_minor == 5u) {
        p.block_threads = 512u;
        p.blocks_per_sm = 1u;
        p.profile_name  = "sm_75-turing";
        p.is_tuned      = true;
    } else if (cc_major == 8u && cc_minor == 0u) {
        /* A100 (sm_80, 2 TB/s HBM2e, 40 MiB L2): m=1 HBM2e streaming (5.0M+1S, 0 SHFL/jlog). */
        p.block_threads = 512u;
        p.profile_name  = "sm_80-ampere";
        p.is_tuned      = true;
    } else if (cc_major == 8u && cc_minor == 6u) {
        p.block_threads = 512u;
        p.profile_name  = "sm_86-ampere";
        p.is_tuned      = true;
    } else if (cc_major == 8u && cc_minor == 9u) {
        p.block_threads = 512u;
        p.profile_name  = "sm_89-ada";
        p.is_tuned      = true;
    } else if (cc_major == 9u) {
        /* Hopper H100/H200 (sm_90, 3.35+ TB/s HBM3, 50 MiB L2): m=1 HBM3 streaming (5.0M+1S, 0 SHFL/jlog). */
        p.block_threads = 512u;
        p.profile_name  = "sm_90-hopper";
        p.is_tuned      = (cc_minor == 0u);
    } else if (cc_major == 10u) {
        /* B200/GB200 (sm_100, 8 TB/s HBM3e): test b_th=2048 (155M walkers, 17.4 GiB / 180 GiB HBM3e). */
        p.block_threads = 512u;
        p.profile_name  = "sm_100-blackwell-dc";
        p.is_tuned      = (cc_minor == 0u);
    }

    if (apply_env_overrides) {
        uint32_t v = 0u;
        if (cuda_parse_env_u32("KNG_CUDA_BLOCK_THREADS", 128u, 512u, &v)) {
            if (v == 128u || v == 256u || v == 512u) {
                p.block_threads  = v;
                p.env_overridden = true;
            } else {
                fprintf(stderr, "[cuda] Ignoring KNG_CUDA_BLOCK_THREADS=%u (supported: 128, 256, 512).\n", v);
            }
        }
        if (cuda_parse_env_u32("KNG_CUDA_BLOCKS_PER_SM", 1u, 4u, &v)) {
            p.blocks_per_sm  = v;
            p.env_overridden = true;
        }
    }

    const uint32_t threads_per_sm = p.block_threads * p.blocks_per_sm;
    if (cc_major >= 12u) {
        if (layout_mode == KNG_LAYOUT_M1_LINEAR && cc_major == 12u && cc_minor == 0u &&
            sm_count == 170u && l2_cache_bytes >= 90ULL * 1024ULL * 1024ULL && threads_per_sm == 512u) {
            /* Live Runpod RTX 5090 (170 SMs, 96 MiB L2, 575 W): smem_pref=3 + b_th=11 -> 16.51 Gops/s (+1.14% vs smem=0, b_th=9) */
            p.default_b_th = 11u;
        } else {
            p.default_b_th = (layout_mode == KNG_LAYOUT_M1_LINEAR)
                ? cuda_l2_b_th_m1(sm_count, l2_cache_bytes, 96ULL, threads_per_sm)
                : cuda_l2_b_th_m2_large(sm_count, l2_cache_bytes, threads_per_sm);
        }
    } else if (cc_major < 7u) {
        p.default_b_th = CUDA_DEFAULT_B_TH_M1;
    } else if (cc_major == 7u && cc_minor == 0u) {
        p.default_b_th = CUDA_DEFAULT_B_TH_M2;
    } else if (cc_major == 7u && cc_minor == 5u) {
        p.default_b_th = 1024u;
    } else if (cc_major == 8u && cc_minor == 0u) {
        p.default_b_th = (layout_mode == KNG_LAYOUT_M1_LINEAR) ? 1024u : 256u;
    } else if (cc_major == 8u && cc_minor == 6u) {
        const bool is_gddr6x_ga102 = dev_name &&
            (substr_ci(dev_name, "3090") || substr_ci(dev_name, "3080 Ti"));
        if (layout_mode == KNG_LAYOUT_M2_TILED_JLOG && !has_large_l2 && is_gddr6x_ga102) {
            /* Live Runpod RTX 3090 (82 SMs, 936 GB/s GDDR6X, 310 W): b_th=128 amortizes SafeGCD30 -> 4.32 Gops/s (+9.2% vs b_th=6) */
            p.default_b_th = 128u;
        } else {
            p.default_b_th = (layout_mode == KNG_LAYOUT_M1_LINEAR)
                ? cuda_l2_b_th_m1(sm_count, l2_cache_bytes, 95ULL, threads_per_sm)
                : (has_large_l2 ? cuda_l2_b_th_m2_large(sm_count, l2_cache_bytes, threads_per_sm)
                                : cuda_l2_b_th_m2_small(sm_count, l2_cache_bytes, threads_per_sm));
        }
    } else if (cc_major == 8u && cc_minor == 9u) {
        const uint64_t ada_m1_fill_pct = (l2_cache_bytes >= 64ULL * 1024ULL * 1024ULL) ? 98ULL : 85ULL;
        p.default_b_th = (layout_mode == KNG_LAYOUT_M1_LINEAR)
            ? cuda_l2_b_th_m1(sm_count, l2_cache_bytes, ada_m1_fill_pct, threads_per_sm)
            : (has_large_l2 ? cuda_l2_b_th_m2_large(sm_count, l2_cache_bytes, threads_per_sm)
                            : cuda_l2_b_th_m2_small(sm_count, l2_cache_bytes, threads_per_sm));
    } else if (cc_major == 9u) {
        p.default_b_th = (layout_mode == KNG_LAYOUT_M1_LINEAR)
            ? 1024u
            : (has_large_l2 ? cuda_l2_b_th_m2_hopper(sm_count, l2_cache_bytes, threads_per_sm)
                            : cuda_l2_b_th_m2_small(sm_count, l2_cache_bytes, threads_per_sm));
    } else if (cc_major == 10u) {
        p.default_b_th = (layout_mode == KNG_LAYOUT_M1_LINEAR) ? 2048u : 256u;
    }

    if (apply_env_overrides) {
        uint32_t v = 0u;
        if (cuda_parse_env_u32("KNG_CUDA_B_TH", 2u, 4096u, &v)) {
            if (layout_mode == KNG_LAYOUT_M2_TILED_JLOG) {
                v = (v / 2u) * 2u;
                if (v < 2u) v = 2u;
            }
            p.default_b_th   = v;
            p.env_overridden = true;
        }
    }
    return p;
}

static bool cuda_choose_auto_shape(
    KngLayoutMode layout_mode,
    bool m1_warp_tiled_pts,
    uint32_t sm_count,
    uint32_t block_threads,
    uint32_t default_b_th,
    uint32_t blocks_per_sm,
    uint64_t budget_bytes,
    uint32_t *out_grid_blocks,
    uint32_t *out_b_th,
    uint32_t *out_nw
) {
    if (sm_count == 0u || block_threads == 0u) return false;
    if (blocks_per_sm == 0u) blocks_per_sm = 1u;
    uint32_t min_b      = (layout_mode == KNG_LAYOUT_M2_TILED_JLOG) ? 2u : 1u;
    uint64_t per_walker = (layout_mode == KNG_LAYOUT_M1_LINEAR)
        ? (m1_warp_tiled_pts ? 284ULL : 268ULL)
        : 288ULL;
    uint64_t fixed_misc = 8ULL * 1024ULL * 1024ULL;
    uint64_t unit       = (uint64_t)block_threads * (uint64_t)min_b;

    /* Try requested blocks_per_sm first, then fall back to 1 block/SM if VRAM-constrained. */
    for (uint32_t bps = blocks_per_sm; bps >= 1u; bps = (bps > 1u) ? 1u : 0u) {
        uint64_t target_blocks = (uint64_t)sm_count * (uint64_t)bps;
        uint64_t sm_tail       = target_blocks * (uint64_t)block_threads * 32ULL;
        uint64_t avail_for_walkers = (budget_bytes > sm_tail + fixed_misc)
            ? (budget_bytes - sm_tail - fixed_misc) : 0ULL;
        uint64_t max_nw_vram   = avail_for_walkers / per_walker;
        uint64_t max_nw_cap    = (max_nw_vram < (uint64_t)KNG_MAX_GPU_WALKERS)
            ? max_nw_vram : (uint64_t)KNG_MAX_GPU_WALKERS;
        uint64_t target_threads = target_blocks * (uint64_t)block_threads;
        uint64_t max_b_all      = max_nw_cap / target_threads;

        if (max_b_all >= (uint64_t)min_b) {
            uint32_t b_th;
            if (max_b_all >= (uint64_t)default_b_th) {
                b_th = (default_b_th / min_b) * min_b;
            } else {
                b_th = (uint32_t)max_b_all;
                if (b_th >= 32u) {
                    b_th = (b_th / 32u) * 32u;
                } else {
                    b_th = (b_th / min_b) * min_b;
                }
            }
            if (b_th < min_b) b_th = min_b;
            *out_grid_blocks = (uint32_t)target_blocks;
            *out_b_th        = b_th;
            *out_nw          = (uint32_t)target_blocks * block_threads * b_th;
            return true;
        }
        if (bps == 1u) break;
    }

    uint64_t avail_tiny = (budget_bytes > fixed_misc) ? (budget_bytes - fixed_misc) : 0ULL;
    uint64_t max_nw_tiny = avail_tiny / (per_walker + 16ULL);
    if (max_nw_tiny > (uint64_t)KNG_MAX_GPU_WALKERS) max_nw_tiny = (uint64_t)KNG_MAX_GPU_WALKERS;
    uint64_t min_blocks = max_nw_tiny / unit;
    if (min_blocks == 0ULL) return false;
    if (min_blocks > (uint64_t)sm_count) min_blocks = (uint64_t)sm_count;
    *out_grid_blocks = (uint32_t)min_blocks;
    *out_b_th        = min_b;
    *out_nw          = (uint32_t)min_blocks * block_threads * min_b;
    return true;
}

static bool cuda_choose_override_shape(
    KngLayoutMode layout_mode,
    bool m1_warp_tiled_pts,
    uint32_t sm_count,
    uint32_t block_threads,
    uint32_t req_nw,
    uint64_t free_vram,
    uint64_t total_vram,
    uint32_t *out_grid_blocks,
    uint32_t *out_b_th,
    uint32_t *out_nw
) {
    if (sm_count == 0u || block_threads == 0u || req_nw == 0u) return false;
    if (req_nw > KNG_MAX_GPU_WALKERS) {
        fprintf(stderr, "[cuda] Requested walker count %u exceeds cap %u.\n",
                req_nw, KNG_MAX_GPU_WALKERS);
        return false;
    }

    uint32_t min_b_mult = (layout_mode == KNG_LAYOUT_M2_TILED_JLOG) ? 2u : 1u;
    uint32_t unit       = block_threads * min_b_mult;
    uint64_t nw_u64     = (uint64_t)req_nw;

    if ((req_nw % unit) != 0u) {
        uint64_t align_unit = ((uint64_t)req_nw >= (uint64_t)sm_count * unit)
            ? ((uint64_t)sm_count * unit) : (uint64_t)unit;
        nw_u64 = (((uint64_t)req_nw - 1ULL) / align_unit + 1ULL) * align_unit;
        if (nw_u64 > (uint64_t)KNG_MAX_GPU_WALKERS) {
            nw_u64 = ((uint64_t)KNG_MAX_GPU_WALKERS / align_unit) * align_unit;
        }
        if (nw_u64 == 0ULL) return false;
    }

    uint32_t nw    = (uint32_t)nw_u64;
    uint32_t units = nw / unit;
    uint32_t grid_blocks = 1u;
    if ((units % sm_count) == 0u) {
        uint32_t waves = 1u;
        uint32_t q = units / sm_count;
        while ((q / waves) * min_b_mult > 2048u && (q % (waves + 1u)) == 0u) {
            waves++;
        }
        grid_blocks = sm_count * waves;
    } else {
        for (uint32_t g = sm_count; g >= 1u; --g) {
            if ((units % g) == 0u) {
                grid_blocks = g;
                break;
            }
        }
    }
    uint32_t b_th = (units / grid_blocks) * min_b_mult;
    if (b_th < min_b_mult || (uint64_t)grid_blocks * block_threads * b_th != (uint64_t)nw) {
        return false;
    }

    uint64_t budget = cuda_vram_budget_override(free_vram, total_vram);
    uint64_t needed = cuda_estimate_vram_bytes(layout_mode, m1_warp_tiled_pts, nw, grid_blocks, block_threads);
    if (needed > budget) {
        fprintf(stderr,
                "[cuda] Out of VRAM for %u walkers: needs %.1f MiB, safe GPU budget is %.1f MiB "
                "(free=%.1f MiB / total=%.1f MiB). Reduce --walkers or pass --reset-checkpoint.\n",
                nw, (double)needed / (1024.0 * 1024.0), (double)budget / (1024.0 * 1024.0),
                (double)free_vram / (1024.0 * 1024.0), (double)total_vram / (1024.0 * 1024.0));
        return false;
    }

    *out_grid_blocks = grid_blocks;
    *out_b_th        = b_th;
    *out_nw          = nw;
    return true;
}

static int cuda_list_devices(kng_gpu_device_info_t *out_devs, int max_devices) {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) return 0;
    int written = 0;
    for (int i = 0; i < count && written < max_devices; ++i) {
        cudaDeviceProp prop;
        if (cudaGetDeviceProperties(&prop, i) != cudaSuccess) continue;
        kng_gpu_device_info_t *d = &out_devs[written++];
        memset(d, 0, sizeof(*d));
        d->device_index = i;
        snprintf(d->name, sizeof(d->name), "%.127s", prop.name);
        cudaDeviceGetPCIBusId(d->pci_bus_id, (int)sizeof(d->pci_bus_id), i);
        d->compute_major = (uint32_t)prop.major;
        d->compute_minor = (uint32_t)prop.minor;
        d->sm_count      = (uint32_t)prop.multiProcessorCount;
        d->vram_bytes    = (uint64_t)prop.totalGlobalMem;

        uint64_t l2_bytes = (prop.l2CacheSize > 0) ? (uint64_t)prop.l2CacheSize : 0ULL;
        KngLayoutMode layout = cuda_select_layout_mode(
            d->compute_major, d->compute_minor, l2_bytes, true, NULL);
        CudaArchProfile arch = cuda_select_arch_profile(
            d->compute_major, d->compute_minor, d->sm_count, l2_bytes, layout, true, d->name);
        uint64_t budget = cuda_vram_budget_auto((uint64_t)prop.totalGlobalMem, (uint64_t)prop.totalGlobalMem);
        bool est_m1_tiled = (layout == KNG_LAYOUT_M1_LINEAR) &&
            ((d->compute_major == 9u && d->compute_minor == 0u) ||
             (KNG_ENABLE_SM100_WARP_TILE && d->compute_major == 10u && d->compute_minor == 0u));
        uint32_t gb = 0u, b_th = 0u, rec = 0u;
        if (cuda_choose_auto_shape(layout, est_m1_tiled, d->sm_count, arch.block_threads,
                                   arch.default_b_th, arch.blocks_per_sm,
                                   budget, &gb, &b_th, &rec)) {
            d->block_threads       = arch.block_threads;
            d->walkers_per_thread  = b_th;
            d->recommended_walkers = rec;
        } else {
            d->block_threads       = arch.block_threads;
            d->walkers_per_thread  = 0u;
            d->recommended_walkers = 0u;
        }
    }
    return written;
}

static void cuda_destroy(void *raw_ctx) {
    CudaBackendCtx *ctx = (CudaBackendCtx *)raw_ctx;
    if (!ctx) return;
    cudaSetDevice(ctx->device_index);
    if (ctx->stream)     cudaStreamSynchronize(ctx->stream);
    if (ctx->ev_start)   cudaEventDestroy(ctx->ev_start);
    if (ctx->ev_stop)    cudaEventDestroy(ctx->ev_stop);
    if (ctx->stream)     cudaStreamDestroy(ctx->stream);
    if (ctx->d_lut)      cudaFree(ctx->d_lut);
    if (ctx->d_sched)    cudaFree(ctx->d_sched);
    if (ctx->d_w_pts)    cudaFree(ctx->d_w_pts);
    if (ctx->d_w_meta)   cudaFree(ctx->d_w_meta);
    if (ctx->d_w_hot128) cudaFree(ctx->d_w_hot128);
    if (ctx->d_w_hot64)  cudaFree(ctx->d_w_hot64);
    if (ctx->d_w_jlog64) cudaFree(ctx->d_w_jlog64);
    if (ctx->d_w_shi32)  cudaFree(ctx->d_w_shi32);
    if (ctx->d_w_rare)          cudaFree(ctx->d_w_rare);
    if (ctx->d_wh_fb_scratch)   cudaFree(ctx->d_wh_fb_scratch);
    if (ctx->d_dp_out)          cudaFree(ctx->d_dp_out);
    if (ctx->h_dp_out)          cudaFreeHost(ctx->h_dp_out);
    if (ctx->d_async_inv_slots) cudaFree(ctx->d_async_inv_slots);
    if (ctx->d_async_abort)     cudaFree(ctx->d_async_abort);
    free(ctx);
}

static const void *cuda_m1_kernel_ptr(uint32_t block_threads, uint32_t min_blocks) {
    if (min_blocks >= 2u) {
        if (block_threads == 128u) return (const void *)k_walk_batch_sm61<128u, 2u>;
        if (block_threads == 256u) return (const void *)k_walk_batch_sm61<256u, 2u>;
    }
    if (block_threads == 128u) return (const void *)k_walk_batch_sm61<128u, 1u>;
    if (block_threads == 256u) return (const void *)k_walk_batch_sm61<256u, 1u>;
    return (const void *)k_walk_batch_sm61<512u, 1u>;
}

static const void *cuda_m1_onchip_kernel_ptr(
    uint32_t block_threads,
    uint32_t min_blocks,
    uint32_t onchip_pin,
    uint32_t smem_pref_slots,
    uint32_t reg_pref_slots = 0u
) {
    if (min_blocks < 2u && block_threads == 512u &&
        onchip_pin == 0u && reg_pref_slots == 0u && smem_pref_slots == 3u) {
        return (const void *)k_walk_m1_onchip<512u, 1u, 0u, 3u, 0u>;
    }
#if KNG_CUDA_EXPERIMENTAL_KERNELS
    if (min_blocks >= 2u) {
        if (block_threads == 128u && smem_pref_slots == 0u && reg_pref_slots == 0u) {
            if (onchip_pin == 0u) return (const void *)k_walk_m1_onchip<128u, 2u, 0u, 0u, 0u>;
            if (onchip_pin == 2u) return (const void *)k_walk_m1_onchip<128u, 2u, 2u, 0u, 0u>;
            if (onchip_pin == 3u) return (const void *)k_walk_m1_onchip<128u, 2u, 3u, 0u, 0u>;
            if (onchip_pin == 4u) return (const void *)k_walk_m1_onchip<128u, 2u, 4u, 0u, 0u>;
        }
        return NULL;
    }
    if (block_threads == 512u) {
        if (onchip_pin == 0u && reg_pref_slots == 0u) {
            if (smem_pref_slots == 0u) return (const void *)k_walk_m1_onchip<512u, 1u, 0u, 0u, 0u>;
            if (smem_pref_slots == 1u) return (const void *)k_walk_m1_onchip<512u, 1u, 0u, 1u, 0u>;
        }
        return NULL;
    }
    if (block_threads == 256u) {
        if (reg_pref_slots == 1u) {
            if (onchip_pin == 4u && smem_pref_slots == 2u) return (const void *)k_walk_m1_onchip<256u, 1u, 4u, 2u, 1u>;
            if (onchip_pin == 3u && smem_pref_slots == 2u) return (const void *)k_walk_m1_onchip<256u, 1u, 3u, 2u, 1u>;
            if (onchip_pin == 3u && smem_pref_slots == 0u) return (const void *)k_walk_m1_onchip<256u, 1u, 3u, 0u, 1u>;
            if (onchip_pin == 0u && smem_pref_slots == 2u) return (const void *)k_walk_m1_onchip<256u, 1u, 0u, 2u, 1u>;
            if (onchip_pin == 0u && smem_pref_slots == 0u) return (const void *)k_walk_m1_onchip<256u, 1u, 0u, 0u, 1u>;
            return NULL;
        }
        if (onchip_pin == 0u) {
            if (smem_pref_slots == 0u) return (const void *)k_walk_m1_onchip<256u, 1u, 0u, 0u, 0u>;
            if (smem_pref_slots == 2u) return (const void *)k_walk_m1_onchip<256u, 1u, 0u, 2u, 0u>;
            if (smem_pref_slots == 3u) return (const void *)k_walk_m1_onchip<256u, 1u, 0u, 3u, 0u>;
            if (smem_pref_slots == 6u) return (const void *)k_walk_m1_onchip<256u, 1u, 0u, 6u, 0u>;
        } else if (onchip_pin == 2u) {
            if (smem_pref_slots == 0u) return (const void *)k_walk_m1_onchip<256u, 1u, 2u, 0u, 0u>;
            if (smem_pref_slots == 2u) return (const void *)k_walk_m1_onchip<256u, 1u, 2u, 2u, 0u>;
            if (smem_pref_slots == 3u) return (const void *)k_walk_m1_onchip<256u, 1u, 2u, 3u, 0u>;
            if (smem_pref_slots == 6u) return (const void *)k_walk_m1_onchip<256u, 1u, 2u, 6u, 0u>;
        } else if (onchip_pin == 3u) {
            if (smem_pref_slots == 0u) return (const void *)k_walk_m1_onchip<256u, 1u, 3u, 0u, 0u>;
            if (smem_pref_slots == 2u) return (const void *)k_walk_m1_onchip<256u, 1u, 3u, 2u, 0u>;
            if (smem_pref_slots == 3u) return (const void *)k_walk_m1_onchip<256u, 1u, 3u, 3u, 0u>;
            if (smem_pref_slots == 6u) return (const void *)k_walk_m1_onchip<256u, 1u, 3u, 6u, 0u>;
        } else if (onchip_pin == 4u) {
            if (smem_pref_slots == 0u) return (const void *)k_walk_m1_onchip<256u, 1u, 4u, 0u, 0u>;
            if (smem_pref_slots == 2u) return (const void *)k_walk_m1_onchip<256u, 1u, 4u, 2u, 0u>;
            if (smem_pref_slots == 3u) return (const void *)k_walk_m1_onchip<256u, 1u, 4u, 3u, 0u>;
            if (smem_pref_slots == 6u) return (const void *)k_walk_m1_onchip<256u, 1u, 4u, 6u, 0u>;
        }
    }
#endif
    return NULL;
}

static const void *cuda_m2_kernel_ptr(uint32_t block_threads, uint32_t min_blocks, bool use_m4_walk = false) {
    if (use_m4_walk) {
        if (min_blocks >= 2u) {
            if (block_threads == 128u) return (const void *)k_walk_batch_m4<128u, 2u>;
            if (block_threads == 256u) return (const void *)k_walk_batch_m4<256u, 2u>;
        }
        if (block_threads == 128u) return (const void *)k_walk_batch_m4<128u, 1u>;
        if (block_threads == 256u) return (const void *)k_walk_batch_m4<256u, 1u>;
        return (const void *)k_walk_batch_m4<512u, 1u>;
    }
    if (min_blocks >= 2u) {
        if (block_threads == 128u) return (const void *)k_walk_batch<128u, 2u>;
        if (block_threads == 256u) return (const void *)k_walk_batch<256u, 2u>;
    }
    if (block_threads == 128u) return (const void *)k_walk_batch<128u, 1u>;
    if (block_threads == 256u) return (const void *)k_walk_batch<256u, 1u>;
    return (const void *)k_walk_batch<512u, 1u>;
}

/* Query compiled kernel attributes on the active CUDA device so host buffer layout
 * (`m1_warp_tiled_pts`: 40*nw words in `d_w_pts` with `d_w_hot128 == NULL`) matches
 * the exact `KNG_M1_WARP_TILED_PTS` branch baked into the loaded cubin / JIT'd PTX:
 * - Native sm_90 cubin: `compiled_arch` is 90 -> true.
 * - Native sm_80 cubin: false (A100 same-host A/B: untiled 7.0615 > tiled 6.8900 Gops/s).
 * - Native sm_100 cubin: true iff `KNG_ENABLE_SM100_WARP_TILE != 0`.
 * - PTX JIT of `compute_89` on `sm_90`: `ptxVersion == 89` (`__CUDA_ARCH__ == 890`) -> false.
 * - PTX JIT of `compute_90` on `sm_100`/`sm_120`: `ptxVersion == 90` (`__CUDA_ARCH__ == 900`) -> true. */
static bool cuda_m1_kernel_uses_sm90_tiled_pts(uint32_t block_threads, uint32_t min_blocks) {
    cudaFuncAttributes attr;
    memset(&attr, 0, sizeof(attr));
    const void *fn = cuda_m1_kernel_ptr(block_threads, min_blocks);
    if (cudaFuncGetAttributes(&attr, fn) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    int compiled_arch = (attr.ptxVersion > 0) ? attr.ptxVersion : attr.binaryVersion;
    return (compiled_arch == 90) ||
           (KNG_ENABLE_SM100_WARP_TILE && compiled_arch == 100);
}

static void *cuda_create(
    const kng_gpu_init_opts_t *opts,
    const kng_puzzle_config_t *puzzle,
    const kng_tables_t *tables,
    kng_gpu_device_info_t *out_selected_dev
) {
    kng_gpu_device_info_t devs[16];
    int n_devs = cuda_list_devices(devs, 16);
    if (n_devs <= 0) {
        fprintf(stderr, "[cuda] No CUDA-capable NVIDIA GPU detected.\n");
        return NULL;
    }

    int chosen = -1;
    if (opts->device_name_substr && opts->device_name_substr[0]) {
        for (int i = 0; i < n_devs; ++i) {
            if (substr_ci(devs[i].name, opts->device_name_substr)) {
                chosen = i;
                break;
            }
        }
        if (chosen < 0) {
            fprintf(stderr, "[cuda] No GPU matched --device-name \"%s\". Available GPUs:\n",
                    opts->device_name_substr);
            for (int i = 0; i < n_devs; ++i) {
                fprintf(stderr, "  [%d] %s (sm_%u%u, %u SMs, PCI %s)\n",
                        devs[i].device_index, devs[i].name,
                        devs[i].compute_major, devs[i].compute_minor,
                        devs[i].sm_count, devs[i].pci_bus_id);
            }
            return NULL;
        }
    } else if (opts->device_index >= 0) {
        if (opts->device_index >= n_devs) {
            fprintf(stderr, "[cuda] Requested --device %d out of range [0..%d].\n",
                    opts->device_index, n_devs - 1);
            return NULL;
        }
        chosen = opts->device_index;
    } else {
        chosen = 0;
    }

    const kng_gpu_device_info_t *sel = &devs[chosen];
    CudaBackendCtx *ctx = (CudaBackendCtx *)calloc(1, sizeof(CudaBackendCtx));
    if (!ctx) return NULL;

    int l2_bytes_attr = 0;
    (void)cudaDeviceGetAttribute(&l2_bytes_attr, cudaDevAttrL2CacheSize, sel->device_index);
    uint64_t l2_bytes = (l2_bytes_attr > 0) ? (uint64_t)l2_bytes_attr : 0ULL;
    bool layout_overridden = false;
    KngLayoutMode layout_mode = cuda_select_layout_mode(
        sel->compute_major, sel->compute_minor, l2_bytes, true, &layout_overridden);
    CudaArchProfile arch = cuda_select_arch_profile(
        sel->compute_major, sel->compute_minor, sel->sm_count, l2_bytes, layout_mode, true, sel->name);
    if (layout_overridden) arch.env_overridden = true;
    uint32_t block_threads = arch.block_threads;
    size_t free_vram_sz = 0u, total_vram_sz = 0u;
    uint64_t free_vram = sel->vram_bytes, total_vram = sel->vram_bytes;
    uint32_t grid_blocks = 0u, b_th = 0u, nw = 0u;
    uint32_t auto_gb = 0u, auto_b_th = 0u, auto_nw = 0u;
    uint32_t onchip_pin = 0u, smem_pref_slots = 0u, reg_pref_slots = 0u, async_consumer_sms = 0u;
    bool force_onchip = false;
    bool want_onchip = false;
    size_t pts_alloc_words = 0u;
    bool is_m1 = (layout_mode == KNG_LAYOUT_M1_LINEAR);
    uint64_t seed = opts->rng_seed ? opts->rng_seed : 0x243f6a8885a308d3ULL;
    uint32_t dead_flags = kng_dead_flags();
    uint32_t est_min_blocks =
        (((sel->compute_major >= 7u && block_threads <= 256u) ||
          (sel->compute_major == 6u && sel->compute_minor >= 1u && is_m1 && block_threads == 128u)) &&
         arch.blocks_per_sm >= 2u) ? 2u : 1u;

    ctx->device_index    = sel->device_index;
    ctx->layout_mode     = layout_mode;
    ctx->use_m4_walk     = (layout_mode == KNG_LAYOUT_M2_TILED_JLOG) &&
                           (sel->compute_major == 7u && sel->compute_minor == 5u);
    {
        const char *lraw = getenv("KNG_CUDA_LAYOUT");
        if (layout_mode == KNG_LAYOUT_M2_TILED_JLOG && lraw && lraw[0]) {
            if (strcmp(lraw, "m4") == 0 || strcmp(lraw, "M4") == 0 || strcmp(lraw, "4") == 0) {
                ctx->use_m4_walk = true;
            } else if (strcmp(lraw, "m2") == 0 || strcmp(lraw, "M2") == 0 || strcmp(lraw, "2") == 0) {
                ctx->use_m4_walk = false;
            }
        }
    }
    ctx->sm_count        = sel->sm_count;
    ctx->block_threads   = block_threads;
    ctx->batch_base      = 0ULL;
    ctx->enable_micro_dp = opts->enable_micro_dp;
    ctx->puzzle          = *puzzle;
    ctx->sched_meta      = tables->meta;

    CUDA_CHECK_PTR(cudaSetDevice(ctx->device_index));
    CUDA_CHECK_PTR(cudaFree(0));
    ctx->m1_warp_tiled_pts = (layout_mode == KNG_LAYOUT_M1_LINEAR) &&
                             cuda_m1_kernel_uses_sm90_tiled_pts(block_threads, est_min_blocks);

    /* Resolve pure-ASM vs CUDA-CPP engine before allocating walker buffers or choosing shape. */
    {
        const int32_t engine_mode = kng_cuda_resolve_engine_mode(KNG_CUDA_ENGINE_AUTO);
        const int sm_ver = (int)(sel->compute_major * 10u + sel->compute_minor);
        const char *asm_override = getenv("KNG_CUDA_ASM_KERNEL");
        if (asm_override && !asm_override[0]) asm_override = NULL;
        const bool auto_allows_asm =
            (sm_ver == 61 || sm_ver == 75 || sm_ver == 89 || sm_ver == 90 || sm_ver == 120);
        const bool want_asm =
            (engine_mode == KNG_CUDA_ENGINE_ASM) ||
            (asm_override != NULL) ||
            (engine_mode == KNG_CUDA_ENGINE_AUTO && auto_allows_asm);

        if (want_asm) {
            const bool pref_ada_smem3 =
                is_m1 && !ctx->m1_warp_tiled_pts &&
                ((sel->compute_major == 8u && sel->compute_minor == 9u) ||
                 (sel->compute_major == 12u && sel->compute_minor == 0u && sel->sm_count <= 176u)) &&
                (l2_bytes >= 64ULL * 1024ULL * 1024ULL) &&
                (block_threads == 512u) && (est_min_blocks == 1u);
            const char *pref_id = asm_override
                ? asm_override
                : (is_m1
                    ? (pref_ada_smem3 ? "p140_m1_smem3"
                       : (ctx->m1_warp_tiled_pts ? "p140_m1_tiled" : "p140_m1"))
                    : ((sel->compute_major == 7u && sel->compute_minor == 5u && !layout_overridden)
                        ? "p140_m2"
                        : (ctx->use_m4_walk ? "p140_m4" : "p140_m2")));

            const kng_cuda_asm_entry_t *cand = kng_cuda_asm_find_entry(sm_ver, pref_id);
            if (!cand && !asm_override && is_m1 && strcmp(pref_id, "p140_m1") != 0 &&
                engine_mode == KNG_CUDA_ENGINE_AUTO) {
                cand = kng_cuda_asm_find_entry(sm_ver, "p140_m1");
            }
            if (cand) {
                char asm_err[256] = { 0 };
                if (kng_cuda_asm_load(ctx->device_index, sm_ver, cand->kernel_id,
                                      &ctx->asm_walk, asm_err, sizeof(asm_err))) {
                    if (cand->m_param == 1u) {
                        layout_mode = KNG_LAYOUT_M1_LINEAR;
                        ctx->use_m4_walk = false;
                        ctx->m1_warp_tiled_pts = (strstr(cand->kernel_id, "tiled") != NULL);
                    } else if (cand->m_param == 2u) {
                        layout_mode = KNG_LAYOUT_M2_TILED_JLOG;
                        ctx->use_m4_walk = false;
                        ctx->m1_warp_tiled_pts = false;
                    } else if (cand->m_param == 4u) {
                        layout_mode = KNG_LAYOUT_M2_TILED_JLOG;
                        ctx->use_m4_walk = true;
                        ctx->m1_warp_tiled_pts = false;
                    } else {
                        fprintf(stderr,
                                "[cuda] ERROR: unsupported pure-ASM m_param=%u for kernel='%s' (sm_%d)\n",
                                cand->m_param, cand->kernel_id, sm_ver);
                        goto fail;
                    }
                    ctx->use_asm_engine = true;
                    ctx->layout_mode    = layout_mode;
                    is_m1               = (layout_mode == KNG_LAYOUT_M1_LINEAR);
                    block_threads       = cand->threads;
                    ctx->block_threads  = block_threads;
                    arch.block_threads  = block_threads;
                    arch.blocks_per_sm  = (cand->min_blocks > 0u) ? cand->min_blocks : 1u;
                    est_min_blocks      = arch.blocks_per_sm;
                    if (asm_override) {
                        arch.env_overridden = true;
                    } else if (!arch.env_overridden) {
                        /* Empirically confirmed Pure-ASM default b_th overrides */
                        if (sel->compute_major == 6u && sel->compute_minor == 1u && is_m1) {
                            arch.default_b_th = 2048u;
                        } else if (sel->compute_major == 12u && sel->compute_minor == 0u &&
                                   sel->sm_count <= 84u && is_m1 &&
                                   strcmp(cand->kernel_id, "p140_m1_smem3") == 0) {
                            arch.default_b_th = 12u;
                        }
                    }
                } else if (engine_mode == KNG_CUDA_ENGINE_ASM || asm_override != NULL) {
                    fprintf(stderr, "[cuda] ERROR: %s\n", asm_err);
                    goto fail;
                } else {
                    fprintf(stderr, "[cuda] WARNING: %s; falling back to CUDA-CPP.\n", asm_err);
                }
            } else if (engine_mode == KNG_CUDA_ENGINE_ASM || asm_override != NULL) {
                fprintf(stderr,
                        "[cuda] ERROR: no embedded pure-ASM cubin for sm_%d kernel_id='%s' (embedded entries=%zu)\n",
                        sm_ver, pref_id, KNG_CUDA_ASM_ENTRY_COUNT);
                goto fail;
            }
        }
    }

    if (!ctx->use_asm_engine) {
        const bool cc_ge_61 = (sel->compute_major > 6u) ||
                              (sel->compute_major == 6u && sel->compute_minor >= 1u);
        const bool cc_ge_75 = (sel->compute_major > 7u) ||
                              (sel->compute_major == 7u && sel->compute_minor >= 5u);
        const bool cc_ge_80 = (sel->compute_major >= 8u);
        const bool default_ada_smem3 =
            is_m1 && !ctx->m1_warp_tiled_pts &&
            ((sel->compute_major == 8u && sel->compute_minor == 9u) ||
             (sel->compute_major == 12u && sel->compute_minor == 0u && sel->sm_count <= 176u)) &&
            (l2_bytes >= 64ULL * 1024ULL * 1024ULL) &&
            (block_threads == 512u) && (est_min_blocks == 1u);
#if KNG_CUDA_EXPERIMENTAL_KERNELS
        bool smem_pref_explicit = false;
#endif
        if (default_ada_smem3) {
            smem_pref_slots = 3u;
        }
        uint32_t v = 0u;
        if (cuda_parse_env_u32("KNG_CUDA_SMEM_PREF", 0u, 6u, &v)) {
#if KNG_CUDA_EXPERIMENTAL_KERNELS
            smem_pref_explicit = true;
#endif
            if (v == 0u) {
                smem_pref_slots = 0u;
                arch.env_overridden = true;
            } else if (v == 1u) {
                if (is_m1 && !ctx->m1_warp_tiled_pts && cc_ge_75 &&
                    est_min_blocks == 1u && block_threads == 512u) {
                    smem_pref_slots = 1u;
                    arch.env_overridden = true;
                } else {
                    smem_pref_slots = 0u;
                    fprintf(stderr,
                            "[cuda] Clamping KNG_CUDA_SMEM_PREF=1 to 0 (requires m1, untiled, sm_75+, 1 block/SM, 512 threads).\n");
                }
            } else if (v == 2u) {
                if (is_m1 && !ctx->m1_warp_tiled_pts && cc_ge_75 &&
                    est_min_blocks == 1u && block_threads == 256u) {
                    smem_pref_slots = 2u;
                    arch.env_overridden = true;
                } else {
                    smem_pref_slots = 0u;
                    fprintf(stderr,
                            "[cuda] Clamping KNG_CUDA_SMEM_PREF=2 to 0 (requires m1, untiled, sm_75+, 1 block/SM, 256 threads).\n");
                }
            } else if (v == 3u || v == 6u) {
                const bool valid_bt =
                    (block_threads == 256u && (v == 3u || v == 6u)) ||
                    (block_threads == 512u && v == 3u);
                if (is_m1 && !ctx->m1_warp_tiled_pts && cc_ge_80 &&
                    est_min_blocks == 1u && valid_bt) {
                    smem_pref_slots = v;
                    arch.env_overridden = true;
                } else {
                    smem_pref_slots = 0u;
                    fprintf(stderr,
                            "[cuda] Clamping KNG_CUDA_SMEM_PREF=%u to 0 (requires m1, untiled, sm_80+, 1 block/SM, 256t->{3,6} or 512t->{3}).\n",
                            v);
                }
            } else {
                smem_pref_slots = 0u;
                fprintf(stderr, "[cuda] Ignoring KNG_CUDA_SMEM_PREF=%u (supported: 0, 1, 2, 3, 6).\n", v);
            }
        }
        if (cuda_parse_env_u32("KNG_CUDA_ONCHIP_PIN", 0u, 4u, &v)) {
            if (v == 0u || v == 2u || v == 3u || v == 4u) {
                if (v > 0u) {
                    const bool valid_cc = cc_ge_80 || (cc_ge_75 && smem_pref_slots <= 2u) ||
                                          (cc_ge_61 && smem_pref_slots == 0u);
                    const bool valid_shape =
                        (block_threads == 256u && est_min_blocks == 1u) ||
                        (sel->compute_major == 6u && sel->compute_minor >= 1u &&
                         block_threads == 128u && est_min_blocks == 2u && smem_pref_slots == 0u);
                    if (is_m1 && !ctx->m1_warp_tiled_pts && valid_cc && valid_shape) {
                        uint32_t eff_pin = v;
                        if (sel->compute_major >= 10u) {
                            if (eff_pin == 4u) {
                                eff_pin = (smem_pref_slots >= 3u) ? 3u : 2u;
                                fprintf(stderr,
                                        "[cuda] Clamping KNG_CUDA_ONCHIP_PIN=4 to %u on sm_%u%u (smem_pref=%u) for 0 B spills.\n",
                                        eff_pin, sel->compute_major, sel->compute_minor, smem_pref_slots);
                            } else if (eff_pin == 3u && smem_pref_slots == 0u) {
                                eff_pin = 2u;
                                fprintf(stderr,
                                        "[cuda] Clamping KNG_CUDA_ONCHIP_PIN=3 to 2 on sm_%u%u (smem_pref=0) for 0 B spills.\n",
                                        sel->compute_major, sel->compute_minor);
                            }
                        }
                        onchip_pin = eff_pin;
                        arch.env_overridden = true;
                    } else {
                        fprintf(stderr,
                                "[cuda] Clamping KNG_CUDA_ONCHIP_PIN=%u to 0 (requires m1, untiled, sm_61+ with smem_pref=0 or sm_75+ with smem_pref<=2 or sm_80+, 256t/1blk or sm_61 128t/2blk).\n",
                                v);
                    }
                }
            } else {
                fprintf(stderr, "[cuda] Ignoring KNG_CUDA_ONCHIP_PIN=%u (supported: 0, 2, 3, 4).\n", v);
            }
        }
        if (cuda_parse_env_u32("KNG_CUDA_ONCHIP_FORCE", 0u, 1u, &v)) {
            force_onchip = (v != 0u);
            arch.env_overridden = true;
        }
        if (cuda_parse_env_u32("KNG_CUDA_REG_PREF", 0u, 1u, &v)) {
            if (v == 1u && is_m1 && !ctx->m1_warp_tiled_pts && block_threads == 256u && est_min_blocks == 1u) {
                reg_pref_slots = 1u;
                arch.env_overridden = true;
            } else if (v != 0u) {
                fprintf(stderr, "[cuda] Clamping KNG_CUDA_REG_PREF=%u to 0 (requires m1, untiled, 256 threads, 1 block/SM).\n", v);
            }
        }
        if (sel->sm_count >= 2u &&
            cuda_parse_env_u32("KNG_CUDA_ASYNC_SPLIT_SMS", 0u, sel->sm_count / 2u, &v)) {
            if (v > 0u) {
#if KNG_CUDA_EXPERIMENTAL_KERNELS
                const bool valid_async_bt =
                    (block_threads == 256u) ||
                    (block_threads == 512u && cc_ge_80 && sel->compute_major < 12u);
                const bool smem_ok_for_async =
                    (smem_pref_slots == 0u) || !smem_pref_explicit;
                if (is_m1 && !ctx->m1_warp_tiled_pts && cc_ge_75 &&
                    arch.blocks_per_sm == 1u && valid_async_bt &&
                    onchip_pin == 0u && smem_ok_for_async &&
                    sel->sm_count > v) {
                    if (!smem_pref_explicit && smem_pref_slots > 0u) {
                        smem_pref_slots = 0u;
                    }
                    async_consumer_sms = v;
                    arch.env_overridden = true;
                } else {
                    fprintf(stderr,
                            "[cuda] Ignoring KNG_CUDA_ASYNC_SPLIT_SMS=%u (requires m1, untiled, sm_75+ [256t on sm_75/sm_120+, 256/512t on sm_80..100], 1 block/SM, onchip_pin=0, smem_pref=0).\n",
                            v);
                }
#else
                fprintf(stderr,
                        "[cuda] Ignoring KNG_CUDA_ASYNC_SPLIT_SMS=%u (rebuild with -DKNG_CUDA_EXPERIMENTAL_KERNELS=1 to enable).\n",
                        v);
#endif
            }
        }
    }

    if (sel->compute_major >= 8u && sel->compute_major != 10u &&
        sel->compute_major != 9u &&
        !(sel->compute_major == 8u && sel->compute_minor == 0u)) {
        int persist_l2 = 0;
        if (cudaDeviceGetAttribute(&persist_l2, cudaDevAttrMaxPersistingL2CacheSize, ctx->device_index) == cudaSuccess &&
            persist_l2 > 0) {
            if (cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, (size_t)persist_l2) == cudaSuccess) {
                ctx->persist_l2_bytes = (uint32_t)persist_l2;
            }
        }
    }
    CUDA_CHECK_PTR(cudaStreamCreateWithFlags(&ctx->stream, cudaStreamNonBlocking));
    CUDA_CHECK_PTR(cudaEventCreate(&ctx->ev_start));
    CUDA_CHECK_PTR(cudaEventCreate(&ctx->ev_stop));
    CUDA_CHECK_PTR(cudaMemGetInfo(&free_vram_sz, &total_vram_sz));
    if (total_vram_sz > 0u) {
        free_vram  = (uint64_t)free_vram_sz;
        total_vram = (uint64_t)total_vram_sz;
    }

    for (int attempt = 0; attempt < 2; ++attempt) {
        const uint32_t eff_sm_count = (async_consumer_sms > 0u)
            ? (sel->sm_count - async_consumer_sms) : sel->sm_count;
        uint64_t auto_budget = cuda_vram_budget_auto(free_vram, total_vram);
        bool have_auto = cuda_choose_auto_shape(
            layout_mode, ctx->m1_warp_tiled_pts, eff_sm_count, block_threads,
            arch.default_b_th, arch.blocks_per_sm, auto_budget,
            &auto_gb, &auto_b_th, &auto_nw);

        if (opts->num_walkers > 0u) {
            if (!cuda_choose_override_shape(
                    layout_mode, ctx->m1_warp_tiled_pts, eff_sm_count, block_threads, opts->num_walkers,
                    free_vram, total_vram, &grid_blocks, &b_th, &nw)) {
                goto fail;
            }
        } else {
            if (!have_auto) {
                fprintf(stderr,
                        "[cuda] Insufficient free VRAM (free=%.1f MiB / total=%.1f MiB) on %s.\n",
                        (double)free_vram / (1024.0 * 1024.0),
                        (double)total_vram / (1024.0 * 1024.0),
                        sel->name);
                goto fail;
            }
            grid_blocks = auto_gb;
            b_th        = auto_b_th;
            nw          = auto_nw;
        }

        if (async_consumer_sms > 0u) {
            if ((b_th & 1u) != 0u) {
                if (b_th > 4u) {
                    b_th -= 1u;
                    nw = grid_blocks * block_threads * b_th;
                    if (opts->num_walkers == 0u) {
                        auto_b_th = b_th;
                        auto_nw   = nw;
                    }
                } else if (b_th == 3u) {
                    const uint64_t cand_nw = (uint64_t)grid_blocks * block_threads * 4ULL;
                    const uint64_t cand_budget = (opts->num_walkers > 0u)
                        ? cuda_vram_budget_override(free_vram, total_vram)
                        : auto_budget;
                    if (cand_nw <= (uint64_t)KNG_MAX_GPU_WALKERS &&
                        cuda_estimate_vram_bytes(layout_mode, ctx->m1_warp_tiled_pts,
                                                 (uint32_t)cand_nw, grid_blocks, block_threads) <= cand_budget) {
                        b_th = 4u;
                        nw   = (uint32_t)cand_nw;
                        if (opts->num_walkers == 0u) {
                            auto_b_th = b_th;
                            auto_nw   = nw;
                        }
                    }
                }
            }
            if (grid_blocks != eff_sm_count || b_th < 4u || (b_th & 1u) != 0u) {
                fprintf(stderr,
                        "[cuda] Disabling KNG_CUDA_ASYNC_SPLIT_SMS=%u: requires single-wave blocks==%u and even b_th>=4 (got blocks=%u b_th=%u).\n",
                        async_consumer_sms, eff_sm_count, grid_blocks, b_th);
                async_consumer_sms = 0u;
                continue;
            }
        }

        if (opts->num_walkers == 0u) {
            uint32_t target_blocks = eff_sm_count * arch.blocks_per_sm;
            uint32_t eff_default_b = (async_consumer_sms > 0u && (arch.default_b_th & 1u) != 0u && arch.default_b_th > 4u)
                ? (arch.default_b_th - 1u) : arch.default_b_th;
            if (b_th < eff_default_b || grid_blocks < target_blocks) {
                fprintf(stderr,
                        "[cuda] VRAM-safe launch shape: blocks=%u/%u threads=%u b_th=%u walkers=%u "
                        "(free=%.1f MiB / total=%.1f MiB)\n",
                        grid_blocks, target_blocks, block_threads, b_th, nw,
                        (double)free_vram / (1024.0 * 1024.0),
                        (double)total_vram / (1024.0 * 1024.0));
            }
        }
        break;
    }

    ctx->min_blocks_per_sm = ctx->use_asm_engine
        ? ((grid_blocks >= sel->sm_count * 2u && ctx->asm_walk.entry->min_blocks >= 2u) ? 2u : 1u)
        : ((((sel->compute_major >= 7u && block_threads <= 256u) ||
             (sel->compute_major == 6u && sel->compute_minor >= 1u && is_m1 && block_threads == 128u)) &&
            grid_blocks >= sel->sm_count * 2u) ? 2u : 1u);

    want_onchip = !ctx->use_asm_engine && is_m1 && !ctx->m1_warp_tiled_pts && (async_consumer_sms == 0u) &&
        ((onchip_pin > 0u || smem_pref_slots > 0u || reg_pref_slots > 0u) ||
         (force_onchip && sel->compute_major >= 6u && (sel->compute_major > 6u || sel->compute_minor >= 1u)));
    if (want_onchip &&
        cuda_m1_onchip_kernel_ptr(block_threads, ctx->min_blocks_per_sm, onchip_pin, smem_pref_slots, reg_pref_slots) == NULL) {
        fprintf(stderr,
                "[cuda] Clamping unsupported onchip combo (threads=%u min_blk=%u onchip_pin=%u smem_pref=%u reg_pref=%u) to 0.\n",
                block_threads, ctx->min_blocks_per_sm, onchip_pin, smem_pref_slots, reg_pref_slots);
        onchip_pin = 0u;
        smem_pref_slots = 0u;
        reg_pref_slots = 0u;
        want_onchip = false;
    }

    ctx->onchip_pin         = onchip_pin;
    ctx->smem_pref_slots    = smem_pref_slots;
    ctx->reg_pref_slots     = reg_pref_slots;
    ctx->async_consumer_sms = async_consumer_sms;
    ctx->use_onchip_kernel  = want_onchip;

    /* Request max SMEM carveout on Turing+ when targeting >=2 concurrent blocks/SM (~45.7 KiB/block). */
    if (ctx->use_asm_engine) {
        if (ctx->asm_walk.entry->smem_bytes > 0u || ctx->asm_walk.entry->min_blocks >= 2u) {
            char smem_err[256] = { 0 };
            if (!kng_cuda_asm_set_smem(&ctx->asm_walk, ctx->asm_walk.entry->smem_bytes, 100,
                                       smem_err, sizeof(smem_err))) {
                fprintf(stderr, "[cuda] ERROR: %s\n", smem_err);
                goto fail;
            }
        }
        kng_cuda_asm_print_banner(&ctx->asm_walk);
    } else {
        kng_cuda_cpp_print_banner();
        if (ctx->min_blocks_per_sm >= 2u && !ctx->use_onchip_kernel) {
            const void *walk_fn = is_m1
                ? cuda_m1_kernel_ptr(block_threads, ctx->min_blocks_per_sm)
                : cuda_m2_kernel_ptr(block_threads, ctx->min_blocks_per_sm, ctx->use_m4_walk);
            (void)cudaFuncSetAttribute(
                walk_fn,
                cudaFuncAttributePreferredSharedMemoryCarveout,
                cudaSharedmemCarveoutMaxShared);
        }
        if (ctx->async_consumer_sms > 0u) {
#if KNG_CUDA_EXPERIMENTAL_KERNELS
            cudaError_t prep_err = (block_threads == 256u)
                ? cuda_async_split_prepare_kernel<256u, 1u>()
                : cuda_async_split_prepare_kernel<512u, 1u>();
            CUDA_CHECK_PTR(prep_err);
#endif
        } else if (ctx->use_onchip_kernel) {
            const void *onchip_fn = cuda_m1_onchip_kernel_ptr(
                block_threads, ctx->min_blocks_per_sm, ctx->onchip_pin, ctx->smem_pref_slots, ctx->reg_pref_slots);
            const size_t dyn_bytes = cuda_onchip_dyn_smem_bytes(
                block_threads, ctx->smem_pref_slots);
            if (onchip_fn) {
                (void)cudaFuncSetAttribute(
                    onchip_fn,
                    cudaFuncAttributePreferredSharedMemoryCarveout,
                    cudaSharedmemCarveoutMaxShared);
                if (dyn_bytes > 0u) {
                    CUDA_CHECK_PTR(cudaFuncSetAttribute(
                        onchip_fn,
                        cudaFuncAttributeMaxDynamicSharedMemorySize,
                        (int)dyn_bytes));
                }
            }
        }
    }

    {
        char extra_banner[96];
        if (ctx->use_asm_engine) {
            snprintf(extra_banner, sizeof(extra_banner), " | asm=%s", ctx->asm_walk.entry->kernel_id);
        } else if (ctx->async_consumer_sms > 0u) {
            snprintf(extra_banner, sizeof(extra_banner), " | async_cons_sms=%u", ctx->async_consumer_sms);
        } else if (ctx->use_onchip_kernel) {
            snprintf(extra_banner, sizeof(extra_banner), " | onchip_pin=%u smem_pref=%u reg_pref=%u",
                     ctx->onchip_pin, ctx->smem_pref_slots, ctx->reg_pref_slots);
        } else {
            extra_banner[0] = '\0';
        }
        fprintf(stderr,
                "[cuda] Profile=%s%s (sm_%u%u, %u SMs, L2=%.1fMiB persist=%.1fMiB, layout=%s) | shape: blocks=%u threads=%u b_th=%u walkers=%u%s\n",
                arch.profile_name,
                arch.env_overridden ? "+env" : "",
                sel->compute_major, sel->compute_minor, sel->sm_count,
                (double)l2_bytes / (1024.0 * 1024.0),
                (double)ctx->persist_l2_bytes / (1024.0 * 1024.0),
                is_m1 ? "m1" : (ctx->use_m4_walk ? "m4" : "m2"),
                grid_blocks, block_threads, b_th, nw, extra_banner);
    }

    ctx->b_th        = b_th;
    ctx->num_walkers = nw;
    ctx->grid_blocks = grid_blocks;
    ctx->pts_words   = (size_t)nw * KNG_WALKER_PTS_WORDS_PER_WALKER;
    ctx->meta_words  = (size_t)nw * KNG_WALKER_META_WORDS;
    pts_alloc_words  = (ctx->m1_warp_tiled_pts ? ((size_t)nw * 40u) : ctx->pts_words)
                     + (size_t)ctx->grid_blocks * block_threads * 8u;

    if (out_selected_dev) {
        *out_selected_dev = *sel;
        out_selected_dev->block_threads       = block_threads;
        out_selected_dev->walkers_per_thread  = b_th;
        out_selected_dev->recommended_walkers = (auto_nw > 0u) ? auto_nw : nw;
    }

    CUDA_CHECK_PTR(cudaMalloc(&ctx->d_lut, tables->lut_word_count * sizeof(uint32_t)));
    CUDA_CHECK_PTR(cudaMalloc(&ctx->d_sched, tables->sched_word_count * sizeof(uint32_t)));
    CUDA_CHECK_PTR(cudaMalloc(&ctx->d_w_pts, pts_alloc_words * sizeof(uint32_t)));
    CUDA_CHECK_PTR(cudaMalloc(&ctx->d_w_meta, ctx->meta_words * sizeof(uint32_t)));
    if (!ctx->m1_warp_tiled_pts) {
        CUDA_CHECK_PTR(cudaMalloc(&ctx->d_w_hot128, (size_t)nw * sizeof(uint4)));
    }
    if (is_m1) {
        CUDA_CHECK_PTR(cudaMalloc(&ctx->d_w_shi32, (size_t)nw * sizeof(int32_t)));
        CUDA_CHECK_PTR(cudaMemsetAsync(ctx->d_w_shi32, 0, (size_t)nw * sizeof(int32_t), ctx->stream));
    } else {
        CUDA_CHECK_PTR(cudaMalloc(&ctx->d_w_hot64,  (size_t)nw * sizeof(uint2)));
        CUDA_CHECK_PTR(cudaMalloc(&ctx->d_w_jlog64, (size_t)nw * 2u * sizeof(uint2)));
        CUDA_CHECK_PTR(cudaMemsetAsync(ctx->d_w_jlog64, 0, (size_t)nw * 2u * sizeof(uint2), ctx->stream));
    }
    CUDA_CHECK_PTR(cudaMalloc(&ctx->d_w_rare, (size_t)nw * 2u * sizeof(uint4)));
    CUDA_CHECK_PTR(cudaMalloc(&ctx->d_wh_fb_scratch, (size_t)ctx->grid_blocks * block_threads * 3u * sizeof(Fe256)));
    CUDA_CHECK_PTR(cudaMalloc(&ctx->d_dp_out, sizeof(kng_output_ring_t)));
    CUDA_CHECK_PTR(cudaHostAlloc(&ctx->h_dp_out, sizeof(kng_output_ring_t), cudaHostAllocDefault));
    if (ctx->async_consumer_sms > 0u) {
        const size_t async_slot_bytes =
            (size_t)ctx->grid_blocks * (size_t)(block_threads / 32u) * sizeof(KngAsyncInvSlot);
        CUDA_CHECK_PTR(cudaMalloc(&ctx->d_async_inv_slots, async_slot_bytes));
        CUDA_CHECK_PTR(cudaMemsetAsync(ctx->d_async_inv_slots, 0, async_slot_bytes, ctx->stream));
        CUDA_CHECK_PTR(cudaMalloc(&ctx->d_async_abort, sizeof(uint32_t)));
        CUDA_CHECK_PTR(cudaMemsetAsync(ctx->d_async_abort, 0, sizeof(uint32_t), ctx->stream));
    }

    CUDA_CHECK_PTR(cudaMemcpyAsync(ctx->d_lut, tables->lut_words,
                                   tables->lut_word_count * sizeof(uint32_t),
                                   cudaMemcpyHostToDevice, ctx->stream));
    CUDA_CHECK_PTR(cudaMemcpyAsync(ctx->d_sched, tables->sched_words,
                                   tables->sched_word_count * sizeof(uint32_t),
                                   cudaMemcpyHostToDevice, ctx->stream));
    CUDA_CHECK_PTR(cudaMemsetAsync(ctx->d_w_pts, 0, pts_alloc_words * sizeof(uint32_t), ctx->stream));
    CUDA_CHECK_PTR(cudaMemsetAsync(ctx->d_w_meta, 0, ctx->meta_words * sizeof(uint32_t), ctx->stream));
    CUDA_CHECK_PTR(cudaMemsetAsync(ctx->d_w_rare, 0, (size_t)nw * 2u * sizeof(uint4), ctx->stream));
    CUDA_CHECK_PTR(cudaMemsetAsync(ctx->d_dp_out, 0, 32u, ctx->stream));

    if (is_m1) {
        uint4 *hot_dst = ctx->m1_warp_tiled_pts ? ctx->d_w_pts : ctx->d_w_hot128;
        k_init_dead_walkers<KNG_LAYOUT_M1_LINEAR><<<(nw + 255u) / 256u, 256u, 0, ctx->stream>>>(
            nw, seed, dead_flags, ctx->d_w_meta, hot_dst, NULL);
    } else {
        k_init_dead_walkers<KNG_LAYOUT_M2_TILED_JLOG><<<(nw + 255u) / 256u, 256u, 0, ctx->stream>>>(
            nw, seed, dead_flags, ctx->d_w_meta, ctx->d_w_hot128, ctx->d_w_hot64);
    }
    CUDA_CHECK_PTR(cudaGetLastError());
    CUDA_CHECK_PTR(cudaStreamSynchronize(ctx->stream));
    return ctx;

fail:
    cuda_destroy(ctx);
    return NULL;
}

static bool cuda_copy_hot128_tiled(
    CudaBackendCtx *ctx,
    uint32_t dev_off,
    uint32_t cnt,
    uint4 *h_hot,
    bool is_upload
) {
    uint32_t pos = dev_off;
    uint32_t end = dev_off + cnt;
    uint32_t head_rem = pos & 31u;
    if (head_rem != 0u) {
        uint32_t take = 32u - head_rem;
        if (take > end - pos) take = end - pos;
        uint4 *dev_p = ctx->d_w_pts + ((size_t)(pos >> 5u) << 8u) + 192u + head_rem;
        if (is_upload) {
            CUDA_CHECK(cudaMemcpy(dev_p, h_hot + (pos - dev_off), (size_t)take * sizeof(uint4), cudaMemcpyHostToDevice));
        } else {
            CUDA_CHECK(cudaMemcpy(h_hot + (pos - dev_off), dev_p, (size_t)take * sizeof(uint4), cudaMemcpyDeviceToHost));
        }
        pos += take;
    }
    uint32_t full_warps = (end - pos) >> 5u;
    if (full_warps > 0u) {
        uint4 *dev_p = ctx->d_w_pts + ((size_t)(pos >> 5u) << 8u) + 192u;
        uint4 *hst_p = h_hot + (pos - dev_off);
        if (is_upload) {
            CUDA_CHECK(cudaMemcpy2D(dev_p, 256u * sizeof(uint4), hst_p, 32u * sizeof(uint4),
                                    32u * sizeof(uint4), full_warps, cudaMemcpyHostToDevice));
        } else {
            CUDA_CHECK(cudaMemcpy2D(hst_p, 32u * sizeof(uint4), dev_p, 256u * sizeof(uint4),
                                    32u * sizeof(uint4), full_warps, cudaMemcpyDeviceToHost));
        }
        pos += full_warps * 32u;
    }
    if (pos < end) {
        uint32_t take = end - pos;
        uint4 *dev_p = ctx->d_w_pts + ((size_t)(pos >> 5u) << 8u) + 192u;
        if (is_upload) {
            CUDA_CHECK(cudaMemcpy(dev_p, h_hot + (pos - dev_off), (size_t)take * sizeof(uint4), cudaMemcpyHostToDevice));
        } else {
            CUDA_CHECK(cudaMemcpy(h_hot + (pos - dev_off), dev_p, (size_t)take * sizeof(uint4), cudaMemcpyDeviceToHost));
        }
    }
    return true;
}

static bool cuda_upload_pts_range(
    CudaBackendCtx *ctx,
    uint32_t walker_offset,
    uint32_t walker_count,
    const uint32_t *pts_words
) {
    const uint32_t nw = ctx->num_walkers;
    const uint4 *src_u4 = (const uint4 *)pts_words;
    if (ctx->layout_mode == KNG_LAYOUT_M1_LINEAR && !ctx->m1_warp_tiled_pts) {
        for (uint32_t pl = 0u; pl < 8u; ++pl) {
            CUDA_CHECK(cudaMemcpy(
                ctx->d_w_pts + (size_t)pl * nw + walker_offset,
                src_u4 + (size_t)pl * walker_count,
                (size_t)walker_count * sizeof(uint4),
                cudaMemcpyHostToDevice));
        }
        return true;
    }

    const uint32_t tile_planes = ctx->m1_warp_tiled_pts ? 8u : 4u;
    const uint32_t copy_planes = ctx->m1_warp_tiled_pts ? 6u : 4u;
    const uint32_t warp_u4     = tile_planes * 32u;
    static const uint32_t m1_tile_src[6] = { 0u, 1u, 2u, 3u, 6u, 7u };
    uint32_t tile_w0 = walker_offset & ~31u;
    uint32_t tile_w1 = (walker_offset + walker_count + 31u) & ~31u;
    uint32_t max_span = (tile_w1 - tile_w0 < CUDA_XFER_CHUNK_WALKERS)
        ? (tile_w1 - tile_w0) : CUDA_XFER_CHUNK_WALKERS;
    uint4 *h_tile = (uint4 *)malloc((size_t)max_span * tile_planes * sizeof(uint4));
    if (!h_tile) return false;

    for (uint32_t c0 = tile_w0; c0 < tile_w1; c0 += CUDA_XFER_CHUNK_WALKERS) {
        uint32_t c1 = (tile_w1 - c0 < CUDA_XFER_CHUNK_WALKERS)
            ? tile_w1 : (c0 + CUDA_XFER_CHUNK_WALKERS);
        uint32_t span = c1 - c0;
        if (ctx->m1_warp_tiled_pts) {
            if (cudaMemcpy(h_tile, ctx->d_w_pts + (size_t)c0 * tile_planes,
                           (size_t)span * tile_planes * sizeof(uint4), cudaMemcpyDeviceToHost) != cudaSuccess) {
                free(h_tile);
                return false;
            }
        } else {
            if (c0 < walker_offset) {
                if (cudaMemcpy(h_tile, ctx->d_w_pts + (size_t)c0 * tile_planes,
                               (size_t)warp_u4 * sizeof(uint4), cudaMemcpyDeviceToHost) != cudaSuccess) {
                    free(h_tile);
                    return false;
                }
            }
            if (c1 > walker_offset + walker_count) {
                uint32_t tail_tile_w = c1 - 32u;
                if (!(c0 < walker_offset && tail_tile_w == c0)) {
                    if (cudaMemcpy(h_tile + (size_t)(tail_tile_w - c0) * tile_planes,
                                   ctx->d_w_pts + (size_t)tail_tile_w * tile_planes,
                                   (size_t)warp_u4 * sizeof(uint4), cudaMemcpyDeviceToHost) != cudaSuccess) {
                        free(h_tile);
                        return false;
                    }
                }
            }
        }
        uint32_t fill_lo = (c0 > walker_offset) ? c0 : walker_offset;
        uint32_t fill_hi = (c1 < walker_offset + walker_count) ? c1 : (walker_offset + walker_count);
        for (uint32_t w = fill_lo; w < fill_hi; ++w) {
            uint32_t j_tile = w - c0;
            uint32_t src_i  = w - walker_offset;
            size_t dst_base = (size_t)(j_tile >> 5u) * warp_u4 + (size_t)(j_tile & 31u);
            for (uint32_t pl = 0u; pl < copy_planes; ++pl) {
                uint32_t src_pl = ctx->m1_warp_tiled_pts ? m1_tile_src[pl] : pl;
                h_tile[dst_base + ((size_t)pl << 5u)] = src_u4[(size_t)src_pl * walker_count + src_i];
            }
        }
        if (cudaMemcpy(ctx->d_w_pts + (size_t)c0 * tile_planes, h_tile,
                       (size_t)span * tile_planes * sizeof(uint4), cudaMemcpyHostToDevice) != cudaSuccess) {
            free(h_tile);
            return false;
        }
    }
    free(h_tile);

    if (ctx->m1_warp_tiled_pts) {
        for (uint32_t i = 0u; i < 2u; ++i) {
            CUDA_CHECK(cudaMemcpy(
                ctx->d_w_pts + (size_t)(8u + i) * nw + walker_offset,
                src_u4 + (size_t)(4u + i) * walker_count,
                (size_t)walker_count * sizeof(uint4),
                cudaMemcpyHostToDevice));
        }
        return true;
    }

    for (uint32_t pl = 4u; pl < 8u; ++pl) {
        CUDA_CHECK(cudaMemcpy(
            ctx->d_w_pts + (size_t)pl * nw + walker_offset,
            src_u4 + (size_t)pl * walker_count,
            (size_t)walker_count * sizeof(uint4),
            cudaMemcpyHostToDevice));
    }
    return true;
}

static bool cuda_upload_meta_range(
    CudaBackendCtx *ctx,
    uint32_t walker_offset,
    uint32_t walker_count,
    const uint32_t *meta_words
) {
    const uint32_t nw = ctx->num_walkers;
    const bool is_m1  = (ctx->layout_mode == KNG_LAYOUT_M1_LINEAR);
    const uint32_t alloc_w = (walker_count < CUDA_XFER_CHUNK_WALKERS)
        ? walker_count : CUDA_XFER_CHUNK_WALKERS;

    for (uint32_t pl = 0u; pl < KNG_WALKER_META_WORDS; ++pl) {
        CUDA_CHECK(cudaMemcpy(
            ctx->d_w_meta + (size_t)pl * nw + walker_offset,
            meta_words + (size_t)pl * walker_count,
            (size_t)walker_count * sizeof(uint32_t),
            cudaMemcpyHostToDevice));
    }

    uint4   *h_hot   = (uint4 *)malloc((size_t)alloc_w * sizeof(uint4));
    uint2   *h_hot64 = is_m1 ? NULL : (uint2 *)malloc((size_t)alloc_w * sizeof(uint2));
    int32_t *h_shi   = is_m1 ? (int32_t *)malloc((size_t)alloc_w * sizeof(int32_t)) : NULL;
    uint4   *h_rare  = (uint4 *)malloc((size_t)alloc_w * 2u * sizeof(uint4));
    if (!h_hot || (!is_m1 && !h_hot64) || (is_m1 && !h_shi) || !h_rare) {
        free(h_hot); free(h_hot64); free(h_shi); free(h_rare);
        return false;
    }

    for (uint32_t rel = 0u; rel < walker_count; rel += CUDA_XFER_CHUNK_WALKERS) {
        uint32_t cnt = (walker_count - rel < CUDA_XFER_CHUNK_WALKERS)
            ? (walker_count - rel) : CUDA_XFER_CHUNK_WALKERS;
        uint32_t dev_off = walker_offset + rel;
        for (uint32_t j = 0u; j < cnt; ++j) {
            uint32_t i        = rel + j;
            uint32_t fl       = meta_words[(size_t)KNG_META_FLAGS * walker_count + i];
            uint32_t mode     = kng_flag_mode(fl);
            uint32_t step_neg = kng_flag_step_neg(fl);
            uint32_t eps_neg  = kng_flag_eps_neg(fl);
            uint32_t esc_att  = kng_flag_esc_att(fl);
            uint32_t i_cur    = kng_flag_i_cur(fl);
            uint32_t j_next   = kng_flag_j_next(fl);
            kng_u128_t dl, s_abs;
            for (int k = 0; k < 4; ++k) {
                dl.w[k] = meta_words[(size_t)(KNG_META_DL0 + (uint32_t)k) * walker_count + i];
            }
            if (eps_neg != 0u) kng_u128_neg(&s_abs, &dl);
            else s_abs = dl;

            if (is_m1) {
                if (mode == KNG_MODE_DEAD) {
                    h_hot[j] = kng_hot_dead_u4();
                    h_shi[j] = 0;
                } else {
                    int64_t bw3   = (int64_t)(int32_t)s_abs.w[3] + 64LL;
                    uint32_t lo7  = (uint32_t)(bw3 & 0x7FLL);
                    int32_t shi32 = (int32_t)((bw3 - (int64_t)lo7) / 128LL);
                    h_hot[j] = make_uint4(s_abs.w[0], s_abs.w[1], s_abs.w[2],
                                          kng_hot_pack_w(lo7, mode, step_neg, eps_neg, esc_att, i_cur, j_next));
                    h_shi[j] = shi32;
                }
            } else {
                h_hot[j]   = (mode == KNG_MODE_DEAD)
                           ? make_uint4(0u, 0u, 0u, 0u)
                           : make_uint4(s_abs.w[0], s_abs.w[1], s_abs.w[2], s_abs.w[3]);
                h_hot64[j] = (mode == KNG_MODE_DEAD) ? kng_hot64_dead()
                           : kng_hot64_make_empty(i_cur, j_next, esc_att, step_neg, mode, eps_neg);
            }
            h_rare[j] = make_uint4(
                meta_words[(size_t)KNG_META_RARE_0 * walker_count + i],
                meta_words[(size_t)KNG_META_RARE_1 * walker_count + i],
                meta_words[(size_t)KNG_META_RARE_2 * walker_count + i],
                meta_words[(size_t)KNG_META_RARE_3 * walker_count + i]);
            h_rare[(size_t)cnt + j] = make_uint4(
                meta_words[(size_t)KNG_META_RARE_4 * walker_count + i],
                meta_words[(size_t)KNG_META_RARE_5 * walker_count + i],
                meta_words[(size_t)KNG_META_RARE_6 * walker_count + i],
                0u);
        }

        if (ctx->m1_warp_tiled_pts) {
            if (!cuda_copy_hot128_tiled(ctx, dev_off, cnt, h_hot, true)) {
                free(h_hot); free(h_hot64); free(h_shi); free(h_rare);
                return false;
            }
        } else {
            CUDA_CHECK_PTR(cudaMemcpy(ctx->d_w_hot128 + dev_off, h_hot,
                                      (size_t)cnt * sizeof(uint4), cudaMemcpyHostToDevice));
        }
        if (is_m1) {
            CUDA_CHECK_PTR(cudaMemcpy(ctx->d_w_shi32 + dev_off, h_shi,
                                      (size_t)cnt * sizeof(int32_t), cudaMemcpyHostToDevice));
        } else {
            CUDA_CHECK_PTR(cudaMemcpy(ctx->d_w_hot64 + dev_off, h_hot64,
                                      (size_t)cnt * sizeof(uint2), cudaMemcpyHostToDevice));
            CUDA_CHECK_PTR(cudaMemset(ctx->d_w_jlog64 + dev_off, 0, (size_t)cnt * sizeof(uint2)));
            CUDA_CHECK_PTR(cudaMemset(ctx->d_w_jlog64 + nw + dev_off, 0, (size_t)cnt * sizeof(uint2)));
        }
        CUDA_CHECK_PTR(cudaMemcpy(ctx->d_w_rare + dev_off, h_rare,
                                  (size_t)cnt * sizeof(uint4), cudaMemcpyHostToDevice));
        CUDA_CHECK_PTR(cudaMemcpy(ctx->d_w_rare + nw + dev_off, h_rare + cnt,
                                  (size_t)cnt * sizeof(uint4), cudaMemcpyHostToDevice));
    }

    free(h_hot);
    free(h_hot64);
    free(h_shi);
    free(h_rare);
    return true;

fail:
    free(h_hot);
    free(h_hot64);
    free(h_shi);
    free(h_rare);
    return false;
}

static bool cuda_upload_state_range(
    void *raw_ctx,
    uint32_t walker_offset,
    uint32_t walker_count,
    const uint32_t *pts_words,
    const uint32_t *meta_words,
    uint64_t batch_base
) {
    CudaBackendCtx *ctx = (CudaBackendCtx *)raw_ctx;
    if (!ctx) return false;
    if (walker_offset > ctx->num_walkers || walker_count > ctx->num_walkers - walker_offset) {
        return false;
    }
    CUDA_CHECK(cudaSetDevice(ctx->device_index));
    CUDA_CHECK(cudaStreamSynchronize(ctx->stream));
    if (walker_count > 0u) {
        if (!pts_words && !meta_words) return false;
        if (pts_words && !cuda_upload_pts_range(ctx, walker_offset, walker_count, pts_words)) {
            return false;
        }
        if (meta_words && !cuda_upload_meta_range(ctx, walker_offset, walker_count, meta_words)) {
            return false;
        }
        CUDA_CHECK(cudaStreamSynchronize(0));
    }
    CUDA_CHECK(cudaMemsetAsync(ctx->d_dp_out, 0, 32u, ctx->stream));
    ctx->batch_base  = batch_base;
    ctx->pref_valid  = false;
    ctx->pref_parity = 0u;
    ctx->jlog_phase  = 0u;
    return true;
}

static bool cuda_download_pts_range(
    CudaBackendCtx *ctx,
    uint32_t walker_offset,
    uint32_t walker_count,
    uint32_t *pts_words
) {
    const uint32_t nw = ctx->num_walkers;
    uint4 *dst_u4 = (uint4 *)pts_words;
    if (ctx->layout_mode == KNG_LAYOUT_M1_LINEAR && !ctx->m1_warp_tiled_pts) {
        for (uint32_t pl = 0u; pl < 8u; ++pl) {
            CUDA_CHECK(cudaMemcpy(
                dst_u4 + (size_t)pl * walker_count,
                ctx->d_w_pts + (size_t)pl * nw + walker_offset,
                (size_t)walker_count * sizeof(uint4),
                cudaMemcpyDeviceToHost));
        }
        return true;
    }

    const uint32_t tile_planes = ctx->m1_warp_tiled_pts ? 8u : 4u;
    const uint32_t copy_planes = ctx->m1_warp_tiled_pts ? 6u : 4u;
    const uint32_t warp_u4     = tile_planes * 32u;
    static const uint32_t m1_tile_dst[6] = { 0u, 1u, 2u, 3u, 6u, 7u };
    uint32_t tile_w0 = walker_offset & ~31u;
    uint32_t tile_w1 = (walker_offset + walker_count + 31u) & ~31u;
    uint32_t max_span = (tile_w1 - tile_w0 < CUDA_XFER_CHUNK_WALKERS)
        ? (tile_w1 - tile_w0) : CUDA_XFER_CHUNK_WALKERS;
    uint4 *h_tile = (uint4 *)malloc((size_t)max_span * tile_planes * sizeof(uint4));
    if (!h_tile) return false;

    for (uint32_t c0 = tile_w0; c0 < tile_w1; c0 += CUDA_XFER_CHUNK_WALKERS) {
        uint32_t c1 = (tile_w1 - c0 < CUDA_XFER_CHUNK_WALKERS)
            ? tile_w1 : (c0 + CUDA_XFER_CHUNK_WALKERS);
        uint32_t span = c1 - c0;
        if (cudaMemcpy(h_tile, ctx->d_w_pts + (size_t)c0 * tile_planes,
                       (size_t)span * tile_planes * sizeof(uint4), cudaMemcpyDeviceToHost) != cudaSuccess) {
            free(h_tile);
            return false;
        }
        uint32_t fill_lo = (c0 > walker_offset) ? c0 : walker_offset;
        uint32_t fill_hi = (c1 < walker_offset + walker_count) ? c1 : (walker_offset + walker_count);
        for (uint32_t w = fill_lo; w < fill_hi; ++w) {
            uint32_t j_tile = w - c0;
            uint32_t dst_i  = w - walker_offset;
            size_t src_base = (size_t)(j_tile >> 5u) * warp_u4 + (size_t)(j_tile & 31u);
            for (uint32_t pl = 0u; pl < copy_planes; ++pl) {
                uint32_t dst_pl = ctx->m1_warp_tiled_pts ? m1_tile_dst[pl] : pl;
                dst_u4[(size_t)dst_pl * walker_count + dst_i] = h_tile[src_base + ((size_t)pl << 5u)];
            }
        }
    }
    free(h_tile);

    if (ctx->m1_warp_tiled_pts) {
        for (uint32_t i = 0u; i < 2u; ++i) {
            CUDA_CHECK(cudaMemcpy(
                dst_u4 + (size_t)(4u + i) * walker_count,
                ctx->d_w_pts + (size_t)(8u + i) * nw + walker_offset,
                (size_t)walker_count * sizeof(uint4),
                cudaMemcpyDeviceToHost));
        }
        return true;
    }

    for (uint32_t pl = 4u; pl < 8u; ++pl) {
        CUDA_CHECK(cudaMemcpy(
            dst_u4 + (size_t)pl * walker_count,
            ctx->d_w_pts + (size_t)pl * nw + walker_offset,
            (size_t)walker_count * sizeof(uint4),
            cudaMemcpyDeviceToHost));
    }
    return true;
}

static bool cuda_download_meta_range(
    CudaBackendCtx *ctx,
    uint32_t walker_offset,
    uint32_t walker_count,
    uint32_t *meta_words
) {
    const uint32_t nw = ctx->num_walkers;
    const bool is_m1  = (ctx->layout_mode == KNG_LAYOUT_M1_LINEAR);
    const uint32_t alloc_w = (walker_count < CUDA_XFER_CHUNK_WALKERS)
        ? walker_count : CUDA_XFER_CHUNK_WALKERS;

    for (uint32_t pl = 0u; pl < KNG_WALKER_META_WORDS; ++pl) {
        CUDA_CHECK(cudaMemcpy(
            meta_words + (size_t)pl * walker_count,
            ctx->d_w_meta + (size_t)pl * nw + walker_offset,
            (size_t)walker_count * sizeof(uint32_t),
            cudaMemcpyDeviceToHost));
    }

    uint4   *h_hot   = (uint4 *)malloc((size_t)alloc_w * sizeof(uint4));
    uint2   *h_hot64 = is_m1 ? NULL : (uint2 *)malloc((size_t)alloc_w * sizeof(uint2));
    int32_t *h_shi   = is_m1 ? (int32_t *)malloc((size_t)alloc_w * sizeof(int32_t)) : NULL;
    uint4   *h_rare  = (uint4 *)malloc((size_t)alloc_w * 2u * sizeof(uint4));
    if (!h_hot || (!is_m1 && !h_hot64) || (is_m1 && !h_shi) || !h_rare) {
        free(h_hot); free(h_hot64); free(h_shi); free(h_rare);
        return false;
    }

    for (uint32_t rel = 0u; rel < walker_count; rel += CUDA_XFER_CHUNK_WALKERS) {
        uint32_t cnt = (walker_count - rel < CUDA_XFER_CHUNK_WALKERS)
            ? (walker_count - rel) : CUDA_XFER_CHUNK_WALKERS;
        uint32_t dev_off = walker_offset + rel;

        if (ctx->m1_warp_tiled_pts) {
            if (!cuda_copy_hot128_tiled(ctx, dev_off, cnt, h_hot, false)) {
                free(h_hot); free(h_hot64); free(h_shi); free(h_rare);
                return false;
            }
        } else {
            CUDA_CHECK_PTR(cudaMemcpy(h_hot, ctx->d_w_hot128 + dev_off,
                                      (size_t)cnt * sizeof(uint4), cudaMemcpyDeviceToHost));
        }
        if (is_m1) {
            CUDA_CHECK_PTR(cudaMemcpy(h_shi, ctx->d_w_shi32 + dev_off,
                                      (size_t)cnt * sizeof(int32_t), cudaMemcpyDeviceToHost));
        } else {
            CUDA_CHECK_PTR(cudaMemcpy(h_hot64, ctx->d_w_hot64 + dev_off,
                                      (size_t)cnt * sizeof(uint2), cudaMemcpyDeviceToHost));
        }
        CUDA_CHECK_PTR(cudaMemcpy(h_rare, ctx->d_w_rare + dev_off,
                                  (size_t)cnt * sizeof(uint4), cudaMemcpyDeviceToHost));
        CUDA_CHECK_PTR(cudaMemcpy(h_rare + cnt, ctx->d_w_rare + nw + dev_off,
                                  (size_t)cnt * sizeof(uint4), cudaMemcpyDeviceToHost));

        for (uint32_t j = 0u; j < cnt; ++j) {
            uint32_t i = rel + j;
            uint4 hot = h_hot[j];
            uint32_t mode, step_neg, eps_neg, esc_att, i_cur, j_next;
            kng_u128_t s_abs, dl;
            if (is_m1) {
                mode     = kng_hot_mode(hot.w);
                step_neg = kng_hot_step_neg(hot.w);
                eps_neg  = kng_hot_eps_neg(hot.w);
                esc_att  = kng_hot_esc_att(hot.w);
                i_cur    = kng_hot_i_cur(hot.w);
                j_next   = kng_hot_j_next(hot.w);
                uint32_t lo7 = kng_hot_lo7(hot.w);
                s_abs.w[0] = hot.x;
                s_abs.w[1] = hot.y;
                s_abs.w[2] = hot.z;
                s_abs.w[3] = (mode == KNG_MODE_DEAD) ? 0u : (((uint32_t)h_shi[j] << 7u) + lo7 - 64u);
            } else {
                uint32_t hx = h_hot64[j].x;
                mode     = kng_hot64_mode(hx);
                step_neg = kng_hot64_step_neg(hx);
                eps_neg  = kng_hot64_eps_neg(hx);
                esc_att  = kng_hot64_esc_att(hx);
                i_cur    = kng_hot64_i_cur(hx);
                j_next   = kng_hot64_j_next(hx);
                s_abs.w[0] = hot.x;
                s_abs.w[1] = hot.y;
                s_abs.w[2] = hot.z;
                s_abs.w[3] = hot.w;
            }
            uint32_t old_fl = meta_words[(size_t)KNG_META_FLAGS * walker_count + i];
            int32_t  a0     = kng_flag_a0(old_fl);
            uint32_t nproj  = kng_flag_needs_proj(old_fl);

            if (mode == KNG_MODE_DEAD && nproj == 0u) {
                dl.w[0] = dl.w[1] = dl.w[2] = dl.w[3] = 0u;
            } else if (eps_neg != 0u) {
                kng_u128_neg(&dl, &s_abs);
            } else {
                dl = s_abs;
            }

            for (int k = 0; k < 4; ++k) {
                meta_words[(size_t)(KNG_META_DL0 + (uint32_t)k) * walker_count + i] = dl.w[k];
            }
            meta_words[(size_t)KNG_META_FLAGS * walker_count + i] = (mode == KNG_MODE_DEAD && nproj == 0u)
                ? kng_dead_flags()
                : kng_pack_flags_wh(mode, step_neg, eps_neg, a0, esc_att, i_cur, j_next, nproj);
            uint4 rr0 = h_rare[j];
            uint4 rr1 = h_rare[(size_t)cnt + j];
            meta_words[(size_t)KNG_META_RARE_0 * walker_count + i] = rr0.x;
            meta_words[(size_t)KNG_META_RARE_1 * walker_count + i] = rr0.y;
            meta_words[(size_t)KNG_META_RARE_2 * walker_count + i] = rr0.z;
            meta_words[(size_t)KNG_META_RARE_3 * walker_count + i] = rr0.w;
            meta_words[(size_t)KNG_META_RARE_4 * walker_count + i] = rr1.x;
            meta_words[(size_t)KNG_META_RARE_5 * walker_count + i] = rr1.y;
            meta_words[(size_t)KNG_META_RARE_6 * walker_count + i] = rr1.z;
        }
    }

    free(h_hot);
    free(h_hot64);
    free(h_shi);
    free(h_rare);
    return true;

fail:
    free(h_hot);
    free(h_hot64);
    free(h_shi);
    free(h_rare);
    return false;
}

static bool cuda_download_state_range(
    void *raw_ctx,
    uint32_t walker_offset,
    uint32_t walker_count,
    uint32_t *pts_words,
    uint32_t *meta_words,
    uint64_t *out_batch_base
) {
    CudaBackendCtx *ctx = (CudaBackendCtx *)raw_ctx;
    if (!ctx) return false;
    if (walker_offset > ctx->num_walkers || walker_count > ctx->num_walkers - walker_offset) {
        return false;
    }
    if (walker_count == 0u) {
        if (out_batch_base) *out_batch_base = ctx->batch_base;
        return true;
    }
    if (!pts_words && !meta_words) return false;

    CUDA_CHECK(cudaSetDevice(ctx->device_index));
    if (ctx->layout_mode == KNG_LAYOUT_M2_TILED_JLOG && ctx->jlog_phase != 0u) {
        k_flush_pending_jlog<<<(ctx->num_walkers + 255u) / 256u, 256u, 0, ctx->stream>>>(
            ctx->d_lut, ctx->d_w_hot64, ctx->d_w_jlog64, ctx->d_w_hot128,
            ctx->jlog_phase, ctx->num_walkers);
        CUDA_CHECK(cudaGetLastError());
        ctx->jlog_phase = 0u;
    }
    CUDA_CHECK(cudaStreamSynchronize(ctx->stream));

    if (pts_words && !cuda_download_pts_range(ctx, walker_offset, walker_count, pts_words)) {
        return false;
    }
    if (meta_words && !cuda_download_meta_range(ctx, walker_offset, walker_count, meta_words)) {
        return false;
    }
    if (out_batch_base) *out_batch_base = ctx->batch_base;
    return true;
}

static bool cuda_mark_range_dead(
    void *raw_ctx,
    uint32_t walker_offset,
    uint32_t walker_count
) {
    CudaBackendCtx *ctx = (CudaBackendCtx *)raw_ctx;
    if (!ctx) return false;
    if (walker_offset > ctx->num_walkers || walker_count > ctx->num_walkers - walker_offset) {
        return false;
    }
    if (walker_count == 0u) return true;

    CUDA_CHECK(cudaSetDevice(ctx->device_index));
    if (ctx->layout_mode == KNG_LAYOUT_M2_TILED_JLOG && ctx->jlog_phase != 0u) {
        k_flush_pending_jlog<<<(ctx->num_walkers + 255u) / 256u, 256u, 0, ctx->stream>>>(
            ctx->d_lut, ctx->d_w_hot64, ctx->d_w_jlog64, ctx->d_w_hot128,
            ctx->jlog_phase, ctx->num_walkers);
        CUDA_CHECK(cudaGetLastError());
        ctx->jlog_phase = 0u;
    }
    uint32_t blocks = (walker_count + 255u) / 256u;
    if (ctx->layout_mode == KNG_LAYOUT_M1_LINEAR) {
        uint4 *hot_dst = ctx->m1_warp_tiled_pts ? ctx->d_w_pts : ctx->d_w_hot128;
        k_mark_range_dead<KNG_LAYOUT_M1_LINEAR><<<blocks, 256u, 0, ctx->stream>>>(
            ctx->num_walkers, walker_offset, walker_count,
            ctx->d_w_meta, hot_dst, NULL, NULL, ctx->d_w_shi32, ctx->d_w_rare);
    } else {
        k_mark_range_dead<KNG_LAYOUT_M2_TILED_JLOG><<<blocks, 256u, 0, ctx->stream>>>(
            ctx->num_walkers, walker_offset, walker_count,
            ctx->d_w_meta, ctx->d_w_hot128, ctx->d_w_hot64, ctx->d_w_jlog64, NULL, ctx->d_w_rare);
    }
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaStreamSynchronize(ctx->stream));
    ctx->pref_valid  = false;
    ctx->pref_parity = 0u;
    return true;
}

static bool cuda_upload_state(
    void *raw_ctx,
    const uint32_t *pts_words,
    size_t pts_word_count,
    const uint32_t *meta_words,
    size_t meta_word_count,
    uint64_t batch_base
) {
    CudaBackendCtx *ctx = (CudaBackendCtx *)raw_ctx;
    if (!ctx || pts_word_count != ctx->pts_words || meta_word_count != ctx->meta_words) return false;
    return cuda_upload_state_range(raw_ctx, 0u, ctx->num_walkers, pts_words, meta_words, batch_base);
}

static bool cuda_download_state(
    void *raw_ctx,
    uint32_t *pts_words,
    size_t pts_word_count,
    uint32_t *meta_words,
    size_t meta_word_count,
    uint64_t *out_batch_base
) {
    CudaBackendCtx *ctx = (CudaBackendCtx *)raw_ctx;
    if (!ctx || pts_word_count != ctx->pts_words || meta_word_count != ctx->meta_words) return false;
    return cuda_download_state_range(raw_ctx, 0u, ctx->num_walkers, pts_words, meta_words, out_batch_base);
}

static CudaWalkParams make_cuda_params(const CudaBackendCtx *ctx, uint32_t steps, uint32_t stage) {
    CudaWalkParams p;
    memset(&p, 0, sizeof(p));
    uint32_t k_br = (ctx->puzzle.bit_width - 1u <= 48u) ? 8u : 16u;
    double max_steps = 24.0 * pow(2.0, ctx->puzzle.dp_shift);
    uint64_t max_ticks = (uint64_t)ceil(max_steps / (double)k_br);
    if (max_ticks < 1ULL) max_ticks = 1ULL;

    p.num_walkers        = ctx->num_walkers;
    p.b_th               = ctx->b_th;
    p.steps_per_dispatch = steps;
    p.stage              = stage;
    p.n_bits             = ctx->puzzle.bit_width - 1u;
    p.sched_L            = ctx->sched_meta.L;
    p.sched_R            = ctx->sched_meta.R;
    p.sched_K            = ctx->sched_meta.K;
    p.sched_NbT          = ctx->sched_meta.NbT;
    p.sched_NbW          = ctx->sched_meta.NbW;
    p.sched_S            = ctx->sched_meta.S;
    p.sched_NV           = ctx->sched_meta.NV;
    p.tame_mode          = ctx->sched_meta.tame_mode;
    p.dp_thresh_hi       = ctx->puzzle.dp_thresh_hi;
    p.dp_thresh_lo       = ctx->puzzle.dp_thresh_lo;
    p.micro_dp_hi        = ctx->puzzle.micro_dp_hi;
    p.micro_dp_lo        = ctx->puzzle.micro_dp_lo;
    p.enable_micro_dp    = ctx->enable_micro_dp ? 1u : 0u;
    p.any_dp_hi          = (ctx->enable_micro_dp && ctx->puzzle.micro_dp_hi > ctx->puzzle.dp_thresh_hi)
                         ? ctx->puzzle.micro_dp_hi : ctx->puzzle.dp_thresh_hi;
    p.k_br_mask          = k_br - 1u;
    p.pref_valid         = ctx->pref_valid ? 1u : 0u;
    p.pref_parity        = ctx->pref_parity;
    p.jlog_phase         = ctx->jlog_phase;
    p.persist_l2_bytes   = ctx->persist_l2_bytes;
    p.batch_base         = ctx->batch_base;
    p.max_trail_ticks    = max_ticks;
    p.wh_fb_scratch      = ctx->d_wh_fb_scratch;
    return p;
}

static bool cuda_spawn_range(
    CudaBackendCtx *ctx,
    uint32_t stage,
    uint32_t range_off,
    uint32_t range_count,
    double *out_ms
) {
    if (!ctx) return false;
    const uint32_t nw = ctx->num_walkers;
    if (range_off >= nw || range_count == 0u) {
        if (out_ms) *out_ms = 0.0;
        return true;
    }
    if (range_count > nw - range_off) range_count = nw - range_off;

    CUDA_CHECK(cudaSetDevice(ctx->device_index));
    CUDA_CHECK(cudaMemsetAsync(ctx->d_dp_out, 0, 32u, ctx->stream));
    if (ctx->layout_mode == KNG_LAYOUT_M2_TILED_JLOG && ctx->jlog_phase != 0u) {
        k_flush_pending_jlog<<<(nw + 255u) / 256u, 256u, 0, ctx->stream>>>(
            ctx->d_lut, ctx->d_w_hot64, ctx->d_w_jlog64, ctx->d_w_hot128, ctx->jlog_phase, nw);
        CUDA_CHECK(cudaGetLastError());
        ctx->jlog_phase = 0u;
    }

    CUDA_CHECK(cudaEventRecord(ctx->ev_start, ctx->stream));
    for (uint32_t rel = 0u; rel < range_count; rel += CUDA_SPAWN_CHUNK_WALKERS) {
        uint32_t w_off = range_off + rel;
        uint32_t w_chunk = (range_count - rel < CUDA_SPAWN_CHUNK_WALKERS)
            ? (range_count - rel) : CUDA_SPAWN_CHUNK_WALKERS;
        uint32_t max_needed_blocks = (w_chunk + 255u) / 256u;
        uint32_t spawn_cap = (uint32_t)ctx->sm_count * 4u;
        if (spawn_cap < ctx->grid_blocks) spawn_cap = ctx->grid_blocks;
        uint32_t launch_blocks = (max_needed_blocks < spawn_cap)
            ? max_needed_blocks : spawn_cap;
        if (launch_blocks == 0u) launch_blocks = 1u;

        CudaWalkParams p = make_cuda_params(ctx, 0u, stage);
        p.walker_offset = w_off;
        p.walker_chunk  = w_chunk;
        if (ctx->layout_mode == KNG_LAYOUT_M1_LINEAR) {
            k_spawn_and_project<KNG_LAYOUT_M1_LINEAR, 256u>
                <<<launch_blocks, 256u, 0, ctx->stream>>>(
                    p, ctx->d_lut, ctx->d_sched, ctx->d_w_pts, ctx->d_w_meta,
                    ctx->d_w_hot128, NULL, ctx->d_w_shi32, ctx->d_w_rare, ctx->d_dp_out);
        } else {
            k_spawn_and_project<KNG_LAYOUT_M2_TILED_JLOG, 256u>
                <<<launch_blocks, 256u, 0, ctx->stream>>>(
                    p, ctx->d_lut, ctx->d_sched, ctx->d_w_pts, ctx->d_w_meta,
                    ctx->d_w_hot128, ctx->d_w_hot64, NULL, ctx->d_w_rare, ctx->d_dp_out);
        }
        CUDA_CHECK(cudaGetLastError());
        cudaError_t qerr = cudaStreamQuery(ctx->stream);
        if (qerr != cudaSuccess && qerr != cudaErrorNotReady) {
            CUDA_CHECK(qerr);
        }
    }
    CUDA_CHECK(cudaEventRecord(ctx->ev_stop, ctx->stream));
    CUDA_CHECK(cudaEventSynchronize(ctx->ev_stop));

    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, ctx->ev_start, ctx->ev_stop));
    CUDA_CHECK(cudaMemsetAsync(ctx->d_dp_out, 0, 32u, ctx->stream));
    ctx->pref_valid  = false;
    ctx->pref_parity = 0u;
    ctx->jlog_phase  = 0u;
    if (out_ms) *out_ms = (double)ms;
    return true;
}

static bool cuda_spawn_step(void *raw_ctx, uint32_t stage, double *out_ms) {
    CudaBackendCtx *ctx = (CudaBackendCtx *)raw_ctx;
    if (!ctx) return false;
    return cuda_spawn_range(ctx, stage, 0u, ctx->num_walkers, out_ms);
}

template <uint32_t BT, uint32_t MB>
static inline void launch_m1_walk(CudaBackendCtx *ctx, const CudaWalkParams &p) {
    k_walk_batch_sm61<BT, MB>
        <<<ctx->grid_blocks, BT, 0, ctx->stream>>>(
            p, ctx->d_lut, ctx->d_w_pts, ctx->d_w_meta,
            ctx->d_w_hot128, ctx->d_w_shi32, ctx->d_w_rare, ctx->d_dp_out);
}

template <uint32_t BT, uint32_t MB, uint32_t K_PIN, uint32_t SMEM, uint32_t REG_PREF = 0u>
static inline void launch_m1_onchip(CudaBackendCtx *ctx, const CudaWalkParams &p) {
    const size_t dyn_bytes = cuda_onchip_dyn_smem_bytes(BT, SMEM);
    k_walk_m1_onchip<BT, MB, K_PIN, SMEM, REG_PREF>
        <<<ctx->grid_blocks, BT, dyn_bytes, ctx->stream>>>(
            p, ctx->d_lut, ctx->d_w_pts, ctx->d_w_meta,
            ctx->d_w_hot128, ctx->d_w_shi32, ctx->d_w_rare, ctx->d_dp_out);
}

static inline void launch_m1_onchip_configured(CudaBackendCtx *ctx, const CudaWalkParams &p) {
    const uint32_t pin      = ctx->onchip_pin;
    const uint32_t smem     = ctx->smem_pref_slots;
    const uint32_t reg_pref = ctx->reg_pref_slots;
    if (ctx->min_blocks_per_sm < 2u && ctx->block_threads == 512u &&
        pin == 0u && reg_pref == 0u && smem == 3u) {
        launch_m1_onchip<512u, 1u, 0u, 3u, 0u>(ctx, p);
        return;
    }
#if KNG_CUDA_EXPERIMENTAL_KERNELS
    if (ctx->min_blocks_per_sm >= 2u) {
        if (ctx->block_threads == 128u && smem == 0u && reg_pref == 0u) {
            if (pin == 0u) { launch_m1_onchip<128u, 2u, 0u, 0u, 0u>(ctx, p); return; }
            if (pin == 2u) { launch_m1_onchip<128u, 2u, 2u, 0u, 0u>(ctx, p); return; }
            if (pin == 3u) { launch_m1_onchip<128u, 2u, 3u, 0u, 0u>(ctx, p); return; }
            if (pin == 4u) { launch_m1_onchip<128u, 2u, 4u, 0u, 0u>(ctx, p); return; }
        }
        launch_m1_walk<128u, 2u>(ctx, p);
        return;
    }
    if (ctx->block_threads == 512u) {
        if (pin == 0u && reg_pref == 0u) {
            if (smem == 0u) { launch_m1_onchip<512u, 1u, 0u, 0u, 0u>(ctx, p); return; }
            if (smem == 1u) { launch_m1_onchip<512u, 1u, 0u, 1u, 0u>(ctx, p); return; }
        }
        launch_m1_walk<512u, 1u>(ctx, p);
        return;
    }
    if (ctx->block_threads == 256u) {
        if (reg_pref == 1u) {
            if (pin == 4u && smem == 2u) { launch_m1_onchip<256u, 1u, 4u, 2u, 1u>(ctx, p); return; }
            if (pin == 3u && smem == 2u) { launch_m1_onchip<256u, 1u, 3u, 2u, 1u>(ctx, p); return; }
            if (pin == 3u && smem == 0u) { launch_m1_onchip<256u, 1u, 3u, 0u, 1u>(ctx, p); return; }
            if (pin == 0u && smem == 2u) { launch_m1_onchip<256u, 1u, 0u, 2u, 1u>(ctx, p); return; }
            if (pin == 0u && smem == 0u) { launch_m1_onchip<256u, 1u, 0u, 0u, 1u>(ctx, p); return; }
            launch_m1_walk<256u, 1u>(ctx, p);
            return;
        }
        if (pin == 0u) {
            if (smem == 0u) { launch_m1_onchip<256u, 1u, 0u, 0u, 0u>(ctx, p); return; }
            if (smem == 2u) { launch_m1_onchip<256u, 1u, 0u, 2u, 0u>(ctx, p); return; }
            if (smem == 3u) { launch_m1_onchip<256u, 1u, 0u, 3u, 0u>(ctx, p); return; }
            if (smem == 6u) { launch_m1_onchip<256u, 1u, 0u, 6u, 0u>(ctx, p); return; }
        } else if (pin == 2u) {
            if (smem == 0u) { launch_m1_onchip<256u, 1u, 2u, 0u, 0u>(ctx, p); return; }
            if (smem == 2u) { launch_m1_onchip<256u, 1u, 2u, 2u, 0u>(ctx, p); return; }
            if (smem == 3u) { launch_m1_onchip<256u, 1u, 2u, 3u, 0u>(ctx, p); return; }
            if (smem == 6u) { launch_m1_onchip<256u, 1u, 2u, 6u, 0u>(ctx, p); return; }
        } else if (pin == 3u) {
            if (smem == 0u) { launch_m1_onchip<256u, 1u, 3u, 0u, 0u>(ctx, p); return; }
            if (smem == 2u) { launch_m1_onchip<256u, 1u, 3u, 2u, 0u>(ctx, p); return; }
            if (smem == 3u) { launch_m1_onchip<256u, 1u, 3u, 3u, 0u>(ctx, p); return; }
            if (smem == 6u) { launch_m1_onchip<256u, 1u, 3u, 6u, 0u>(ctx, p); return; }
        } else if (pin == 4u) {
            if (smem == 0u) { launch_m1_onchip<256u, 1u, 4u, 0u, 0u>(ctx, p); return; }
            if (smem == 2u) { launch_m1_onchip<256u, 1u, 4u, 2u, 0u>(ctx, p); return; }
            if (smem == 3u) { launch_m1_onchip<256u, 1u, 4u, 3u, 0u>(ctx, p); return; }
            if (smem == 6u) { launch_m1_onchip<256u, 1u, 4u, 6u, 0u>(ctx, p); return; }
        }
        launch_m1_walk<256u, 1u>(ctx, p);
        return;
    }
    launch_m1_walk<512u, 1u>(ctx, p);
#else
    if (ctx->min_blocks_per_sm >= 2u) {
        if (ctx->block_threads == 128u) { launch_m1_walk<128u, 2u>(ctx, p); return; }
        if (ctx->block_threads == 256u) { launch_m1_walk<256u, 2u>(ctx, p); return; }
    }
    if (ctx->block_threads == 128u) { launch_m1_walk<128u, 1u>(ctx, p); return; }
    if (ctx->block_threads == 256u) { launch_m1_walk<256u, 1u>(ctx, p); return; }
    launch_m1_walk<512u, 1u>(ctx, p);
#endif
}

static inline void launch_m1_async_split(CudaBackendCtx *ctx, const CudaWalkParams &p) {
#if KNG_CUDA_EXPERIMENTAL_KERNELS
    const uint32_t total_blocks = ctx->grid_blocks + ctx->async_consumer_sms;
    if (ctx->block_threads == 256u) {
        k_walk_m1_async_split<256u, 1u>
            <<<total_blocks, 256u, kng_async_split_dyn_smem_bytes<256u>(), ctx->stream>>>(
                p, ctx->d_lut, ctx->d_w_pts, ctx->d_w_meta,
                ctx->d_w_hot128, ctx->d_w_shi32, ctx->d_w_rare, ctx->d_dp_out,
                ctx->grid_blocks, ctx->d_async_inv_slots, ctx->d_async_abort);
    } else {
        k_walk_m1_async_split<512u, 1u>
            <<<total_blocks, 512u, kng_async_split_dyn_smem_bytes<512u>(), ctx->stream>>>(
                p, ctx->d_lut, ctx->d_w_pts, ctx->d_w_meta,
                ctx->d_w_hot128, ctx->d_w_shi32, ctx->d_w_rare, ctx->d_dp_out,
                ctx->grid_blocks, ctx->d_async_inv_slots, ctx->d_async_abort);
    }
#else
    launch_m1_walk<512u, 1u>(ctx, p);
#endif
}

static inline void launch_m4_pref_init(CudaBackendCtx *ctx, const CudaWalkParams &p) {
    if (ctx->block_threads == 128u) {
        k_init_pref_m4<128u><<<ctx->grid_blocks, 128u, 0, ctx->stream>>>(
            p, ctx->d_lut, ctx->d_w_pts, ctx->d_w_hot64, ctx->d_w_rare);
    } else if (ctx->block_threads == 256u) {
        k_init_pref_m4<256u><<<ctx->grid_blocks, 256u, 0, ctx->stream>>>(
            p, ctx->d_lut, ctx->d_w_pts, ctx->d_w_hot64, ctx->d_w_rare);
    } else {
        k_init_pref_m4<512u><<<ctx->grid_blocks, 512u, 0, ctx->stream>>>(
            p, ctx->d_lut, ctx->d_w_pts, ctx->d_w_hot64, ctx->d_w_rare);
    }
}

template <uint32_t BT, uint32_t MB>
static inline void launch_m2_walk(CudaBackendCtx *ctx, const CudaWalkParams &p) {
    if (ctx->use_m4_walk) {
        k_walk_batch_m4<BT, MB>
            <<<ctx->grid_blocks, BT, 0, ctx->stream>>>(
                p, ctx->d_lut, ctx->d_w_pts, ctx->d_w_meta,
                ctx->d_w_hot128, ctx->d_w_hot64, ctx->d_w_jlog64, ctx->d_w_rare, ctx->d_dp_out);
        return;
    }
    k_walk_batch<BT, MB>
        <<<ctx->grid_blocks, BT, 0, ctx->stream>>>(
            p, ctx->d_lut, ctx->d_w_pts, ctx->d_w_meta,
            ctx->d_w_hot128, ctx->d_w_hot64, ctx->d_w_jlog64, ctx->d_w_rare, ctx->d_dp_out);
}

static bool cuda_walk_slice(
    void *raw_ctx,
    uint32_t steps_per_dispatch,
    uint32_t stage,
    kng_dp_record_t *out_dps,
    size_t max_dps,
    kng_dp_record_t *out_micro_dps,
    size_t max_micro_dps,
    kng_dispatch_stats_t *out_stats
) {
    CudaBackendCtx *ctx = (CudaBackendCtx *)raw_ctx;
    if (!ctx || steps_per_dispatch == 0u) return false;

    const bool use_async_split =
        !ctx->use_asm_engine &&
        (ctx->layout_mode == KNG_LAYOUT_M1_LINEAR) &&
        (ctx->async_consumer_sms > 0u) &&
        (steps_per_dispatch >= 2u) &&
        (ctx->grid_blocks + ctx->async_consumer_sms <= ctx->sm_count) &&
        (ctx->b_th >= 4u) && ((ctx->b_th & 1u) == 0u) &&
        (ctx->d_async_inv_slots != NULL) && (ctx->d_async_abort != NULL);
    const bool use_onchip =
        !ctx->use_asm_engine &&
        (ctx->layout_mode == KNG_LAYOUT_M1_LINEAR) &&
        !use_async_split &&
        ctx->use_onchip_kernel;

    CUDA_CHECK(cudaSetDevice(ctx->device_index));
    if (ctx->layout_mode == KNG_LAYOUT_M1_LINEAR) {
        CUDA_CHECK(cudaMemsetAsync(ctx->d_dp_out, 0, 32u, ctx->stream));
    }
    if (use_async_split) {
        const size_t async_slot_bytes =
            (size_t)ctx->grid_blocks * (size_t)(ctx->block_threads / 32u) * sizeof(KngAsyncInvSlot);
        CUDA_CHECK(cudaMemsetAsync(ctx->d_async_inv_slots, 0, async_slot_bytes, ctx->stream));
        CUDA_CHECK(cudaMemsetAsync(ctx->d_async_abort, 0, sizeof(uint32_t), ctx->stream));
    }

    CudaWalkParams p = make_cuda_params(ctx, steps_per_dispatch, stage);
    CUDA_CHECK(cudaEventRecord(ctx->ev_start, ctx->stream));
    const bool two_blk = (ctx->min_blocks_per_sm >= 2u);
    if (ctx->use_asm_engine) {
        char asm_err[256] = { 0 };
        if (ctx->use_m4_walk && !ctx->pref_valid) {
            launch_m4_pref_init(ctx, p);
            p.pref_valid = 1u;
        }
        int launch_ok = 0;
        if (ctx->asm_walk.entry->m_param == 1u) {
            void *args[8] = {
                &p, &ctx->d_lut, &ctx->d_w_pts, &ctx->d_w_meta,
                &ctx->d_w_hot128, &ctx->d_w_shi32, &ctx->d_w_rare, &ctx->d_dp_out
            };
            launch_ok = kng_cuda_asm_launch(
                &ctx->asm_walk, ctx->grid_blocks, ctx->asm_walk.entry->threads,
                ctx->asm_walk.entry->smem_bytes, (void *)ctx->stream,
                args, asm_err, sizeof(asm_err));
        } else {
            void *args[9] = {
                &p, &ctx->d_lut, &ctx->d_w_pts, &ctx->d_w_meta,
                &ctx->d_w_hot128, &ctx->d_w_hot64, &ctx->d_w_jlog64,
                &ctx->d_w_rare, &ctx->d_dp_out
            };
            launch_ok = kng_cuda_asm_launch(
                &ctx->asm_walk, ctx->grid_blocks, ctx->asm_walk.entry->threads,
                ctx->asm_walk.entry->smem_bytes, (void *)ctx->stream,
                args, asm_err, sizeof(asm_err));
        }
        if (!launch_ok) {
            fprintf(stderr, "[cuda] ERROR: %s\n", asm_err);
            return false;
        }
    } else if (ctx->layout_mode == KNG_LAYOUT_M1_LINEAR) {
        if (use_async_split) {
            launch_m1_async_split(ctx, p);
        } else if (use_onchip) {
            launch_m1_onchip_configured(ctx, p);
        } else if (ctx->block_threads == 128u) {
            if (two_blk) launch_m1_walk<128u, 2u>(ctx, p);
            else         launch_m1_walk<128u, 1u>(ctx, p);
        } else if (ctx->block_threads == 256u) {
            if (two_blk) launch_m1_walk<256u, 2u>(ctx, p);
            else         launch_m1_walk<256u, 1u>(ctx, p);
        } else {
            launch_m1_walk<512u, 1u>(ctx, p);
        }
    } else {
        if (ctx->use_m4_walk && !ctx->pref_valid) {
            launch_m4_pref_init(ctx, p);
            p.pref_valid = 1u;
        }
        if (ctx->block_threads == 128u) {
            if (two_blk) launch_m2_walk<128u, 2u>(ctx, p);
            else         launch_m2_walk<128u, 1u>(ctx, p);
        } else if (ctx->block_threads == 256u) {
            if (two_blk) launch_m2_walk<256u, 2u>(ctx, p);
            else         launch_m2_walk<256u, 1u>(ctx, p);
        } else {
            launch_m2_walk<512u, 1u>(ctx, p);
        }
    }
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(ctx->ev_stop, ctx->stream));

    /* Copy header first; copy DP records only if any emitted! */
    CUDA_CHECK(cudaMemcpyAsync(ctx->h_dp_out, ctx->d_dp_out, 32u,
                               cudaMemcpyDeviceToHost, ctx->stream));
    CUDA_CHECK(cudaStreamSynchronize(ctx->stream));

    if (use_async_split) {
        uint32_t h_async_abort = 0u;
        CUDA_CHECK(cudaMemcpy(&h_async_abort, ctx->d_async_abort, sizeof(uint32_t),
                              cudaMemcpyDeviceToHost));
        if (h_async_abort != 0u) {
            fprintf(stderr,
                    "[cuda] ERROR: k_walk_m1_async_split aborted (abort_flag=%u, prod=%u cons=%u steps=%u b_th=%u)!\n",
                    h_async_abort, ctx->grid_blocks, ctx->async_consumer_sms, steps_per_dispatch, ctx->b_th);
            ctx->pref_valid  = false;
            ctx->pref_parity = 0u;
            return false;
        }
    }

    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, ctx->ev_start, ctx->ev_stop));
    ctx->batch_base  += (uint64_t)steps_per_dispatch;
    if (use_async_split) {
        ctx->pref_valid  = false;
        ctx->pref_parity = 0u;
    } else {
        ctx->pref_valid  = true;
        ctx->pref_parity = (ctx->pref_parity + steps_per_dispatch) & 1u;
    }
    if (ctx->layout_mode == KNG_LAYOUT_M2_TILED_JLOG) {
        ctx->jlog_phase = (ctx->jlog_phase + steps_per_dispatch) % 15u;
    }

    uint32_t n_full_ring = ctx->h_dp_out->dp_count;
    if (n_full_ring > KNG_FULL_DP_RING_CAP) n_full_ring = KNG_FULL_DP_RING_CAP;
    uint32_t n_micro_ring = ctx->h_dp_out->micro_count;
    if (n_micro_ring > KNG_MICRO_DP_RING_CAP) n_micro_ring = KNG_MICRO_DP_RING_CAP;

    if (n_full_ring > 0u) {
        CUDA_CHECK(cudaMemcpy(ctx->h_dp_out->dps, ctx->d_dp_out->dps,
                              (size_t)n_full_ring * sizeof(kng_dp_record_t),
                              cudaMemcpyDeviceToHost));
    }
    if (n_micro_ring > 0u) {
        CUDA_CHECK(cudaMemcpy(ctx->h_dp_out->dps + KNG_FULL_DP_RING_CAP,
                              ctx->d_dp_out->dps + KNG_FULL_DP_RING_CAP,
                              (size_t)n_micro_ring * sizeof(kng_dp_record_t),
                              cudaMemcpyDeviceToHost));
    }
    if (ctx->h_dp_out->pad1 > 0u) {
        fprintf(stderr, "[cuda] WARNING: %u Full-DP ring overflow drop(s) in dispatch!\n",
                ctx->h_dp_out->pad1);
    }

    size_t n_full = 0, n_micro = 0;
    for (uint32_t i = 0; i < n_full_ring; ++i) {
        const kng_dp_record_t *rec = &ctx->h_dp_out->dps[i];
        if (rec->is_micro == 0u && out_dps && n_full < max_dps) {
            out_dps[n_full++] = *rec;
        }
    }
    for (uint32_t i = 0; i < n_micro_ring; ++i) {
        const kng_dp_record_t *rec = &ctx->h_dp_out->dps[KNG_FULL_DP_RING_CAP + i];
        if (rec->is_micro != 0u && out_micro_dps && n_micro < max_micro_dps) {
            out_micro_dps[n_micro++] = *rec;
        }
    }

    if (out_stats) {
        out_stats->ord_steps      = ctx->h_dp_out->ord_steps;
        out_stats->esc_steps      = ctx->h_dp_out->esc_steps;
        out_stats->brent_steps    = ctx->h_dp_out->brent_steps;
        out_stats->seed_steps     = ctx->h_dp_out->seed_steps;
        out_stats->ovf_respawns   = ctx->h_dp_out->ovf_respawns;
        out_stats->slice_ms       = (double)ms;
        out_stats->dp_count       = n_full;
        out_stats->micro_dp_count = n_micro;
    }

    /* Respawn any dead walkers cleanly via targeted O(1) span when all deaths are in DP ring */
    if (n_full > 0 || ctx->h_dp_out->ovf_respawns > 0u) {
        double respawn_ms = 0.0;
        if (n_full > 0 && n_full == n_full_ring &&
            ctx->h_dp_out->ovf_respawns == 0u && ctx->h_dp_out->pad1 == 0u) {
            uint32_t min_wid = out_dps[0].walker_id;
            uint32_t max_wid = min_wid;
            for (size_t i = 1; i < n_full; ++i) {
                uint32_t wid = out_dps[i].walker_id;
                if (wid < min_wid) min_wid = wid;
                if (wid > max_wid) max_wid = wid;
            }
            uint32_t span = max_wid - min_wid + 1u;
            if (max_wid < ctx->num_walkers && span <= CUDA_SPAWN_CHUNK_WALKERS) {
                if (!cuda_spawn_range(ctx, stage, min_wid, span, &respawn_ms)) return false;
            } else {
                if (!cuda_spawn_step(raw_ctx, stage, &respawn_ms)) return false;
            }
        } else {
            if (!cuda_spawn_step(raw_ctx, stage, &respawn_ms)) return false;
        }
    } else if (ctx->layout_mode == KNG_LAYOUT_M2_TILED_JLOG) {
        CUDA_CHECK(cudaMemsetAsync(ctx->d_dp_out, 0, 32u, ctx->stream));
    }
    return true;
}

static void cuda_get_layout(
    void *raw_ctx,
    uint32_t *out_num_walkers,
    size_t *out_pts_words,
    size_t *out_meta_words
) {
    CudaBackendCtx *ctx = (CudaBackendCtx *)raw_ctx;
    if (!ctx) return;
    if (out_num_walkers) *out_num_walkers = ctx->num_walkers;
    if (out_pts_words)   *out_pts_words   = ctx->pts_words;
    if (out_meta_words)  *out_meta_words  = ctx->meta_words;
}

static const kng_gpu_vtable_t CUDA_VTABLE = {
    "cuda",
    cuda_list_devices,
    cuda_create,
    cuda_destroy,
    cuda_upload_state,
    cuda_download_state,
    cuda_spawn_step,
    cuda_walk_slice,
    cuda_get_layout,
    cuda_download_state_range,
    cuda_upload_state_range,
    cuda_mark_range_dead
};

extern "C" const kng_gpu_vtable_t *kng_cuda_backend_vtable(void) {
    return &CUDA_VTABLE;
}

/* ============================================================================
 * CUDA Wormhole Implicit-y + Two-Layer Kronecker-Filtration 6-Mul Sign Oracle
 * (`--wormhole-bench [sec] [--device <idx>] [--device-name <str>]`)
 *
 *   - Implements the Codex-certified FLT-Short / Spectral Height Two-Layer
 *     Kronecker-Filtration 6-u64mul Solinas MSB Sign Oracle on GPU (`__umul64hi`
 *     degree-2 packing at X = 2^26 + 32-bit exact Solinas C_SOL fold).
 *   - Eliminates explicit WY and W_prev_x global memory completely:
 *       * Inline register 0-M 2-cycle bounce while old_x is still in registers;
 *       * +J0 (convex optimum 61730 / 65536) & i==j 1-M fast-path;
 *       * SMEM-resident ping-pong Montgomery prefix table (`s_pref[B_TH-1][256]`,
 *         24 KiB SMEM, 0 B PREF global traffic) + L2-pinned walker fleet
 *         (`sm_count * 256 * 4` = 36,864 walkers = 2.81 MiB < 4.0 MiB RTX 2070 L2!).
 *   - End-to-end host 256-bit secp256k1 `scalar * G == (x_t, eps_t * y_raw_t)`
 *     cryptographic verification across sampled walkers from every GPU block.
 * ============================================================================ */

#define KNG_WH_MJ              16u
#define KNG_WH_NESC            4u
#define KNG_WH_MTOT            (KNG_WH_MJ + KNG_WH_NESC)
#define KNG_WH_JUNC_TH         61730u
#define KNG_WH_TARGET_STEPS    2048u
#define KNG_WH_SMEM_SLOTS      13u

struct WhCudaTables {
    Fe256    jx[KNG_WH_MTOT];
    Fe256    jy_bi[2u * KNG_WH_MTOT]; /* [0..19] = +J_y, [20..39] = -J_y (0-ALU sign select!) */
    Fe256    tan_lam[KNG_WH_MTOT];
    uint64_t jm[KNG_WH_MTOT];
};

struct WhCudaStats {
    unsigned long long steps;
    unsigned long long bounces;
    unsigned long long runs_j0;
    unsigned long long sign_evals;
    unsigned long long l2_evals;
    unsigned long long fallbacks;
};

__device__ __forceinline__ Fe256 fe_sel_wh(bool cond, const Fe256 &t, const Fe256 &f) {
    Fe256 r;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        r.d[i] = cond ? t.d[i] : f.d[i];
    }
    return r;
}

/* 1-Layer 20-IMAD Carry-Free 32-Bit Limb-7 Solinas MSB Sign Oracle on GPU:
 * Returns +1 if y in [1, (p-1)/2], -1 if y > (p-1)/2, 0 if y == 0,
 * where y = (-b_signed - a * b) mod p and u = (b_signed + a * b) mod p.
 * Proven over all 2^768 triples (b_signed, a, b) in [0, p-1] x [0, 2^256-1]^2:
 *   (uint32_t)(u.d[7] - w7) in [0, 1977] <= 2048.
 * Single 3-inst guard ((w7 + 2048u) & 0x7FFFFFFFu) <= 2048u resolves 99.9999046%
 * of steps in 20 carry-free 32-bit IMAD/IMAD.HI instructions (0 Layer-2 code, <1e-6 cold fb)! */
__device__ __forceinline__ int fe_limb7_msb_sign_dev(
    const Fe256 &b_signed,
    const Fe256 &a,
    const Fe256 &b,
    uint32_t &loc_slf,
    Fe256 *g_fb_scratch,
    uint32_t scratch_tid
) {
    const uint32_t a0 = a.d[0], a1 = a.d[1], a2 = a.d[2], a3 = a.d[3];
    const uint32_t a4 = a.d[4], a5 = a.d[5], a6 = a.d[6], a7 = a.d[7];
    const uint32_t b0 = b.d[0], b1 = b.d[1], b2 = b.d[2], b3 = b.d[3];
    const uint32_t b4 = b.d[4], b5 = b.d[5], b6 = b.d[6], b7 = b.d[7];

    uint32_t w7 = b_signed.d[7]
                + a0 * b7 + a1 * b6 + a2 * b5 + a3 * b4
                + a4 * b3 + a5 * b2 + a6 * b1 + a7 * b0
                + __umulhi(a0, b6) + __umulhi(a1, b5) + __umulhi(a2, b4)
                + __umulhi(a3, b3) + __umulhi(a4, b2) + __umulhi(a5, b1)
                + __umulhi(a6, b0) + __umulhi(a6, b7) + __umulhi(a7, b6);
    const uint32_t p77_lo = a7 * b7;
    const uint32_t p77_hi = __umulhi(a7, b7);
    w7 += p77_lo + p77_hi * 977u + __umulhi(p77_lo, 977u);

    if (__builtin_expect(((w7 + 2048u) & 0x7FFFFFFFu) <= 2048u, 0)) {
        loc_slf += (1u << 24u);
        Fe256 *slot = g_fb_scratch + (size_t)scratch_tid * 3u;
        slot[0] = b_signed;
        slot[1] = a;
        slot[2] = b;
        return fe_kronecker_2layer_msb_sign_dev_cold_fb(slot);
    }
    return (w7 >= 0x80000000u) ? 1 : -1;
}

/* Warp-tiled 2 KiB DRAM page layout & multi-arch L2/SMEM helpers:
 *   w_pts[(idx>>5)*128 + (idx&31) + {0, 32, 64, 96}] = {wx_lo, wx_hi, lam_lo, lam_hi}
 *   d_pref_m1[(idx>>5)*64  + (idx&31)  + {0, 32}]    = {pref_lo, pref_hi}
 *   d_pref_m2[(pidx>>4)*32 + (pidx&15) + {0, 16}]    = {pref_lo, pref_hi}
 *   d_pref_m4[(qidx>>3)*16 + (qidx&7)  + {0, 8}]     = {pref_lo, pref_hi}
 *
 * L2_MODE:
 *   0 (STREAM):    __ldcs / write-back (sm_75+) or __stwt (sm_61) / __stcs (best when nw*72B >> L2, e.g. RTX 2070 b_th=512)
 *   1 (SPLIT_HOT): WX+WLAM stream via __ldcs/__stcs (no L2 pollution!), w_hot + overflow d_pref cached in persisting L2 (RTX 3090 6 MiB L2)
 *   2 (CACHED):    Full walker working set cached in L2 via normal LDG.E/STG.E (RTX 4090 72 MiB L2 & RTX 5090 96 MiB L2) */
template <uint32_t L2_MODE>
__device__ __forceinline__ Fe256 wh_ld_pts(const uint4 *ptr) {
    uint4 lo, hi;
    if constexpr (L2_MODE == 2u) {
        lo = ptr[0];
        hi = ptr[32];
    } else {
        lo = __ldcs(ptr);
        hi = __ldcs(ptr + 32);
    }
    Fe256 r = {{ lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w }};
    return r;
}

template <uint32_t L2_MODE>
__device__ __forceinline__ void wh_st_pts(uint4 *ptr, const Fe256 &v) {
    uint4 lo = make_uint4(v.d[0], v.d[1], v.d[2], v.d[3]);
    uint4 hi = make_uint4(v.d[4], v.d[5], v.d[6], v.d[7]);
    if constexpr (L2_MODE == 2u) {
        ptr[0]  = lo;
        ptr[32] = hi;
    } else if constexpr (L2_MODE == 1u) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
        __stcs(ptr,      lo);
        __stcs(ptr + 32, hi);
#else
        __stwt(ptr,      lo);
        __stwt(ptr + 32, hi);
#endif
    } else {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
        ptr[0]  = lo;
        ptr[32] = hi;
#else
        __stwt(ptr,      lo);
        __stwt(ptr + 32, hi);
#endif
    }
}

template <uint32_t L2_MODE>
__device__ __forceinline__ uint2 wh_ld_hot(const uint2 *ptr) {
    if constexpr (L2_MODE >= 1u) {
        return *ptr;
    } else {
        return __ldcs(ptr);
    }
}

template <uint32_t L2_MODE>
__device__ __forceinline__ void wh_st_hot(uint2 *ptr, uint2 v) {
    if constexpr (L2_MODE >= 1u) {
        *ptr = v;
    } else {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
        *ptr = v;
#else
        __stwt(ptr, v);
#endif
    }
}

template <uint32_t STRIDE_U4, uint32_t L2_MODE>
__device__ __forceinline__ Fe256 wh_ld_pref_gmem(const uint4 *ptr) {
    uint4 lo, hi;
    if constexpr (L2_MODE >= 1u) {
        lo = ptr[0];
        hi = ptr[STRIDE_U4];
    } else {
        lo = __ldcs(ptr);
        hi = __ldcs(ptr + STRIDE_U4);
    }
    Fe256 r = {{ lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w }};
    return r;
}

template <uint32_t STRIDE_U4, uint32_t L2_MODE>
__device__ __forceinline__ void wh_st_pref_gmem(uint4 *ptr, const Fe256 &v) {
    uint4 lo = make_uint4(v.d[0], v.d[1], v.d[2], v.d[3]);
    uint4 hi = make_uint4(v.d[4], v.d[5], v.d[6], v.d[7]);
    if constexpr (L2_MODE >= 1u) {
        ptr[0]         = lo;
        ptr[STRIDE_U4] = hi;
    } else {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
        __stcs(ptr,             lo);
        __stcs(ptr + STRIDE_U4, hi);
#else
        __stwt(ptr,             lo);
        __stwt(ptr + STRIDE_U4, hi);
#endif
    }
}

/* Bank-conflict-free dynamic Shared-Memory PREF helpers for m=1 (GROUPS=512, STRIDE=32),
 * m=2 (GROUPS=256, STRIDE=16), and m=4 (GROUPS=128, STRIDE=8) */
template <uint32_t GROUPS_PER_BLK, uint32_t TILE_W>
__device__ __forceinline__ size_t wh_smem_pref_off(uint32_t b_slot, uint32_t lgrp) {
    return (size_t)b_slot * (2u * GROUPS_PER_BLK)
         + (((size_t)(lgrp / TILE_W)) * (2u * TILE_W))
         + (size_t)(lgrp & (TILE_W - 1u));
}

template <uint32_t GROUPS_PER_BLK, uint32_t TILE_W>
__device__ __forceinline__ Fe256 wh_ld_pref_smem(const uint4 *s_dyn, uint32_t b_slot, uint32_t lgrp) {
    size_t off = wh_smem_pref_off<GROUPS_PER_BLK, TILE_W>(b_slot, lgrp);
    uint4 lo = s_dyn[off];
    uint4 hi = s_dyn[off + TILE_W];
    Fe256 r  = {{ lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w }};
    return r;
}

template <uint32_t GROUPS_PER_BLK, uint32_t TILE_W>
__device__ __forceinline__ void wh_st_pref_smem(uint4 *s_dyn, uint32_t b_slot, uint32_t lgrp, const Fe256 &v) {
    size_t off = wh_smem_pref_off<GROUPS_PER_BLK, TILE_W>(b_slot, lgrp);
    s_dyn[off]          = make_uint4(v.d[0], v.d[1], v.d[2], v.d[3]);
    s_dyn[off + TILE_W] = make_uint4(v.d[4], v.d[5], v.d[6], v.d[7]);
}

/* Shared curve + Two-Layer Kronecker-6 sign-oracle step body (0 B stack frame, 0 divergence!)
 * Packed counters save 4 live registers across inner loop -> 0 B spill on sm_75..sm_120!
 * slf packing: bits[0..13]=signs (0..16383), bits[14..23]=l2 (0..1023), bits[24..31]=fb (0..255) */
template <uint32_t L2_MODE>
__device__ __forceinline__ void wh_curve_and_kronecker_step(
    const Fe256 &old_x,
    const Fe256 &lam,
    uint2        hot2,
    bool         dz,
    const Fe256 &inv_dx,
    uint4       *cur_xy,
    uint2       *cur_hot,
    const Fe256 *s_jx,
    const Fe256 *s_jy_bi,
    const Fe256 *g_tan_lam,
    const uint32_t *s_jm,
    Fe256       *g_fb_scratch,
    uint32_t     idx_base,
    uint32_t    &loc_bj,
    uint32_t    &loc_slf,
    Fe256       &out_dx_next
) {
    uint64_t pkd     = (uint64_t)hot2.x | ((uint64_t)hot2.y << 32u);
    uint64_t scalar  = (uint64_t)((int64_t)pkd >> 13);
    uint32_t it      = (uint32_t)pkd & 0x1Fu;
    uint32_t jt      = ((uint32_t)pkd >> 5u) & 0x1Fu;
    uint32_t eps_neg = ((uint32_t)pkd >> 10u) & 1u;
    uint32_t esc_att = ((uint32_t)pkd >> 11u) & 3u;

    Fe256 da  = fe_sub_opt(s_jx[jt], s_jx[it]);
    Fe256 db  = fe_add_lazy_wh(s_jy_bi[it], s_jy_bi[eps_neg * KNG_WH_MTOT + jt]);
    Fe256 num = fe_add_lazy_wh(fe_mul_walk(lam, da), db);
    Fe256 q   = fe_mul_walk(num, inv_dx);
    Fe256 sum = fe_add_wh_norm(lam, q);
    if (__builtin_expect(!fe_is_zero_dev(sum), 1)) {
        fe_neg_cond_norm_nz(sum, eps_neg ^ 1u);
    }
    Fe256 lam_cur = __builtin_expect(dz, 0) ? g_tan_lam[jt] : sum;

    Fe256 x_cur    = fe_sub2_norm(fe_sqr_walk(lam_cur), old_x, s_jx[jt]);
    /* Drain WLAM write mid-step while Limb-7 sign oracle + bounce + Wave 5/6 execute! */
    wh_st_pts<L2_MODE>(cur_xy + 64, lam_cur);

    scalar        += (uint64_t)s_jm[jt];
    uint32_t i_cur = jt;
    uint32_t can_b = (jt < KNG_WH_MJ && !dz) ? 1u : 0u;

    uint32_t j_next       = 0u;
    uint32_t eps_next_neg = 0u;
    uint32_t junc_h       = (x_cur.d[2] >> 16u) & 0xFFFFu;
    if (junc_h >= KNG_WH_JUNC_TH) {
        eps_next_neg = 0u;
        j_next       = 0u;
        esc_att      = 0u;
        if (i_cur == 0u) loc_bj += 0x10000u;
    } else {
        Fe256 dx_prev = fe_sub_opt(x_cur, s_jx[i_cur]);
        loc_slf += 1u;
        int eps = fe_limb7_msb_sign_dev(
            s_jy_bi[i_cur], lam_cur, dx_prev, loc_slf, g_fb_scratch, idx_base);
        if (eps < 0) scalar = 0ULL - scalar;

        uint64_t x0 = (uint64_t)x_cur.d[0] | ((uint64_t)x_cur.d[1] << 32);
        uint64_t x1 = (uint64_t)x_cur.d[2] | ((uint64_t)x_cur.d[3] << 32);
        uint32_t jc = (uint32_t)((x0 ^ (x1 * 0x9e3779b97f4a7c15ULL)) & (KNG_WH_MJ - 1u));

        if (eps < 0 && jc == i_cur) {
            if (can_b && fe_lt_prenorm_dev(old_x, x_cur)) {
                x_cur   = old_x;
                scalar += (uint64_t)s_jm[i_cur];
                loc_bj += 1u;

                uint32_t junc_h2 = (x_cur.d[2] >> 16u) & 0xFFFFu;
                if (junc_h2 >= KNG_WH_JUNC_TH) {
                    eps_next_neg = 0u;
                    j_next       = 0u;
                    esc_att      = 0u;
                    if (i_cur == 0u) loc_bj += 0x10000u;
                } else {
                    scalar       = 0ULL - scalar;
                    esc_att      = 1u;
                    j_next       = KNG_WH_MJ + ((x_cur.d[0] >> 12u) & (KNG_WH_NESC - 1u));
                    eps_next_neg = 1u;
                }
            } else {
                uint32_t ei  = ((x_cur.d[0] >> 12u) + esc_att) & (KNG_WH_NESC - 1u);
                esc_att      = (esc_att + 1u) & 3u;
                j_next       = KNG_WH_MJ + ei;
                eps_next_neg = 1u;
            }
        } else {
            esc_att      = 0u;
            j_next       = jc;
            eps_next_neg = (eps < 0) ? 1u : 0u;
        }
    }

    wh_st_pts<L2_MODE>(cur_xy, x_cur);
    uint64_t pkd_out = (scalar << 13u)
                     | (uint64_t)(i_cur & 0x1Fu)
                     | ((uint64_t)(j_next & 0x1Fu) << 5u)
                     | ((uint64_t)eps_next_neg << 10u)
                     | ((uint64_t)(esc_att & 3u) << 11u);
    wh_st_hot<L2_MODE>(cur_hot, make_uint2((uint32_t)pkd_out, (uint32_t)(pkd_out >> 32u)));

    Fe256 dx_next = fe_sub_opt(x_cur, s_jx[j_next]);
    dx_next.d[0] |= (fe_is_zero_dev(dx_next) ? 1u : 0u);
    out_dx_next = dx_next;
}

template <uint32_t BLOCK_THREADS, uint32_t WH_LAYOUT>
__global__ __launch_bounds__(BLOCK_THREADS, 1)
void k_wormhole_init_prefix(
    const uint4 *__restrict__ w_pts,
    const uint2 *__restrict__ w_hot,
    uint4 *__restrict__ d_pref,
    uint4 *__restrict__ d_inv_tail,
    const WhCudaTables *__restrict__ g_tbl,
    uint32_t n_threads_grid,
    uint32_t b_th
) {
    __shared__ Fe256 s_jx[KNG_WH_MTOT];
    __shared__ Fe256 s_warp_roots[2u * (BLOCK_THREADS / 32u)];

    const uint32_t tid      = threadIdx.x;
    const uint32_t idx_base = blockIdx.x * BLOCK_THREADS + tid;
    if (tid < KNG_WH_MTOT) s_jx[tid] = g_tbl->jx[tid];
    __syncthreads();

    if constexpr (WH_LAYOUT == 1u) {
        Fe256 acc = fe_one_dev();
        for (uint32_t b = 0u; b < b_th; ++b) {
            uint32_t idx   = b * n_threads_grid + idx_base;
            size_t   p_off = (((size_t)(idx >> 5u) << 7u) + (size_t)(idx & 31u));
            Fe256    wx    = wh_ld_pts<0u>(w_pts + p_off);
            uint32_t jt    = (w_hot[idx].x >> 5u) & 0x1Fu;
            Fe256    dx    = fe_sub_opt(wx, s_jx[jt]);
            dx.d[0] |= (fe_is_zero_dev(dx) ? 1u : 0u);
            if (b == 0u) {
                acc = dx;
            } else {
                size_t m_off = (((size_t)(idx >> 5u) << 6u) + (size_t)(idx & 31u));
                wh_st_pref_gmem<32u, 2u>(d_pref + m_off, acc);
                acc = fe_mul_walk(acc, dx);
            }
        }
        Fe256 inv_tot = block_batch_inv_walk<BLOCK_THREADS>(acc, s_warp_roots);
        d_inv_tail[idx_base]                  = make_uint4(inv_tot.d[0], inv_tot.d[1], inv_tot.d[2], inv_tot.d[3]);
        d_inv_tail[n_threads_grid + idx_base] = make_uint4(inv_tot.d[4], inv_tot.d[5], inv_tot.d[6], inv_tot.d[7]);
    } else if constexpr (WH_LAYOUT == 2u) {
        const bool     odd          = ((tid & 1u) != 0u);
        const uint32_t pair_base    = idx_base >> 1u;
        const uint32_t n_pairs_grid = n_threads_grid >> 1u;
        Fe256 acc = fe_one_dev();
        for (uint32_t b = 0u; b < b_th; ++b) {
            uint32_t idx   = b * n_threads_grid + idx_base;
            size_t   p_off = (((size_t)(idx >> 5u) << 7u) + (size_t)(idx & 31u));
            Fe256    wx    = wh_ld_pts<0u>(w_pts + p_off);
            uint32_t jt    = (w_hot[idx].x >> 5u) & 0x1Fu;
            Fe256    dx    = fe_sub_opt(wx, s_jx[jt]);
            dx.d[0] |= (fe_is_zero_dev(dx) ? 1u : 0u);
            Fe256 p_pair = fe_mul_walk(dx, fe_shfl_xor(dx, 1));
            if (b == 0u) {
                acc = p_pair;
            } else {
                if (!odd) {
                    uint32_t pidx  = b * n_pairs_grid + pair_base;
                    size_t   m_off = (((size_t)(pidx >> 4u) << 5u) + (size_t)(pidx & 15u));
                    wh_st_pref_gmem<16u, 2u>(d_pref + m_off, acc);
                }
                acc = fe_mul_walk(acc, p_pair);
            }
        }
        Fe256 inv_tot = block_batch_inv_m2<BLOCK_THREADS>(acc, s_warp_roots);
        if (!odd) {
            d_inv_tail[pair_base]                = make_uint4(inv_tot.d[0], inv_tot.d[1], inv_tot.d[2], inv_tot.d[3]);
            d_inv_tail[n_pairs_grid + pair_base] = make_uint4(inv_tot.d[4], inv_tot.d[5], inv_tot.d[6], inv_tot.d[7]);
        }
    } else {
        const uint32_t gl           = tid & 3u;
        const uint32_t quad_base    = idx_base >> 2u;
        const uint32_t n_quads_grid = n_threads_grid >> 2u;
        Fe256 acc = fe_one_dev();
        for (uint32_t b = 0u; b < b_th; ++b) {
            uint32_t idx   = b * n_threads_grid + idx_base;
            size_t   p_off = (((size_t)(idx >> 5u) << 7u) + (size_t)(idx & 31u));
            Fe256    wx    = wh_ld_pts<0u>(w_pts + p_off);
            uint32_t jt    = (w_hot[idx].x >> 5u) & 0x1Fu;
            Fe256    dx    = fe_sub_opt(wx, s_jx[jt]);
            dx.d[0] |= (fe_is_zero_dev(dx) ? 1u : 0u);
            Fe256 d01 = fe_mul_walk(dx, fe_shfl_xor(dx, 1));
            Fe256 q_b = fe_mul_walk(d01, fe_shfl_xor(d01, 2));
            if (b == 0u) {
                acc = q_b;
            } else {
                if (gl == 2u) {
                    uint32_t qidx  = b * n_quads_grid + quad_base;
                    size_t   q_off = (((size_t)(qidx >> 3u) << 4u) + (size_t)(qidx & 7u));
                    wh_st_pref_gmem<8u, 2u>(d_pref + q_off, acc);
                }
                acc = fe_mul_walk(acc, q_b);
            }
        }
        Fe256 pair_in = (gl >= 2u) ? acc : fe_one_dev();
        Fe256 inv_tot = block_batch_inv_m2<BLOCK_THREADS>(pair_in, s_warp_roots);
        if (gl == 2u) {
            d_inv_tail[quad_base]                = make_uint4(inv_tot.d[0], inv_tot.d[1], inv_tot.d[2], inv_tot.d[3]);
            d_inv_tail[n_quads_grid + quad_base] = make_uint4(inv_tot.d[4], inv_tot.d[5], inv_tot.d[6], inv_tot.d[7]);
        }
    }
}

/* Software-pipelined warp-tiled <512, 1> m=1 / m=2 / m=4 + Dynamic-SMEM PREF + L2-Policy Wormhole CUDA kernel */
template <uint32_t BLOCK_THREADS, uint32_t WH_LAYOUT, uint32_t L2_MODE, bool USE_SMEM_PREF>
__global__ __launch_bounds__(BLOCK_THREADS, 1)
void k_wormhole_kronecker_slice(
    uint4 *__restrict__ w_pts,
    uint2 *__restrict__ w_hot,
    uint4 *__restrict__ d_pref,
    uint4 *__restrict__ d_inv_tail,
    Fe256 *__restrict__ g_fb_scratch,
    const WhCudaTables *__restrict__ g_tbl,
    WhCudaStats *__restrict__ g_stats,
    uint32_t n_threads_grid,
    uint32_t b_th,
    uint32_t n_batches,
    uint32_t smem_slots
) {
    extern __shared__ uint4 s_dyn_pref[];
    __shared__ Fe256    s_jx[KNG_WH_MTOT];
    __shared__ Fe256    s_jy_bi[2u * KNG_WH_MTOT];
    __shared__ uint32_t s_jm[KNG_WH_MTOT];
    __shared__ Fe256    s_warp_roots[2u * (BLOCK_THREADS / 32u)];

    const uint32_t tid      = threadIdx.x;
    const uint32_t lane     = tid & 31u;
    const uint32_t idx_base = blockIdx.x * BLOCK_THREADS + tid;

    if (tid < KNG_WH_MTOT) {
        s_jx[tid] = g_tbl->jx[tid];
        s_jm[tid] = (uint32_t)g_tbl->jm[tid];
    }
    if (tid < 2u * KNG_WH_MTOT) {
        s_jy_bi[tid] = g_tbl->jy_bi[tid];
    }
    __syncthreads();

    uint32_t loc_bj  = 0u;
    uint32_t loc_slf = 0u;

    if constexpr (WH_LAYOUT == 1u) {
        /* m=1 Linear 0-SHFL 0-SEL: 5.0 fe_muls/step + Kronecker-6 (ideal for Large-L2 RTX 4090 72 MiB & RTX 5090 96 MiB!) */
        if constexpr (USE_SMEM_PREF) {
            const uint32_t max_b = (smem_slots < b_th) ? smem_slots : b_th;
            for (uint32_t b = 1u; b < max_b; ++b) {
                uint32_t idx   = b * n_threads_grid + idx_base;
                size_t   m_off = (((size_t)(idx >> 5u) << 6u) + (size_t)(idx & 31u));
                wh_st_pref_smem<BLOCK_THREADS, 32u>(s_dyn_pref, b, tid, wh_ld_pref_gmem<32u, L2_MODE>(d_pref + m_off));
            }
            __syncthreads();
        }

        uint4 lo_inv = d_inv_tail[idx_base];
        uint4 hi_inv = d_inv_tail[n_threads_grid + idx_base];
        Fe256 inv_all = {{ lo_inv.x, lo_inv.y, lo_inv.z, lo_inv.w, hi_inv.x, hi_inv.y, hi_inv.z, hi_inv.w }};

        #pragma unroll 1
        for (uint32_t batch = 0u; batch < n_batches; ++batch) {
            const bool     dir_down   = ((batch & 1u) == 0u);
            uint32_t       b_idx      = dir_down ? (b_th - 1u) : 0u;
            const uint32_t b_step_i   = dir_down ? 0xFFFFFFFFu : 1u;
            int64_t        bstep_hot  = dir_down ? -((int64_t)n_threads_grid * 8LL)  : ((int64_t)n_threads_grid * 8LL);
            int64_t        bstep_pref = dir_down ? -((int64_t)n_threads_grid * 32LL) : ((int64_t)n_threads_grid * 32LL);
            int64_t        bstep_xy   = dir_down ? -((int64_t)n_threads_grid * 64LL) : ((int64_t)n_threads_grid * 64LL);
            asm("" : "+l"(bstep_hot), "+l"(bstep_pref), "+l"(bstep_xy));

            uint32_t idx_init = b_idx * n_threads_grid + idx_base;
            uint4 *ptr_xy     = w_pts  + (((size_t)(idx_init >> 5u) << 7u) + (size_t)(idx_init & 31u));
            uint4 *ptr_pref   = d_pref + (((size_t)(idx_init >> 5u) << 6u) + (size_t)(idx_init & 31u));
            uint2 *ptr_hot    = w_hot  + (size_t)idx_init;

            uint2 hot2 = wh_ld_hot<L2_MODE>(ptr_hot);
            Fe256 wx   = wh_ld_pts<L2_MODE>(ptr_xy);
            Fe256 p;
            if (b_th > 1u) {
                if constexpr (USE_SMEM_PREF) {
                    p = (b_idx < smem_slots)
                        ? wh_ld_pref_smem<BLOCK_THREADS, 32u>(s_dyn_pref, b_idx, tid)
                        : wh_ld_pref_gmem<32u, L2_MODE>(ptr_pref);
                } else {
                    p = wh_ld_pref_gmem<32u, L2_MODE>(ptr_pref);
                }
            } else {
                p = fe_one_dev();
            }
            Fe256 acc_next = fe_one_dev();

            #pragma unroll 1
            for (uint32_t s = 0u; s < b_th; ++s) {
                uint4 *const   cur_xy   = ptr_xy;
                uint4 *const   cur_pref = ptr_pref;
                uint2 *const   cur_hot  = ptr_hot;
                const uint32_t cur_b    = b_idx;

                Fe256 lam = wh_ld_pts<L2_MODE>(cur_xy + 64);

                uint32_t jt     = (hot2.x >> 5u) & 0x1Fu;
                Fe256    dx_old = fe_sub_opt(wx, s_jx[jt]);
                bool     dz     = fe_is_zero_dev(dx_old);
                Fe256    dx_unw = dx_old;
                dx_unw.d[0] |= (dz ? 1u : 0u);

                Fe256 inv_dx;
                if (__builtin_expect(s + 1u < b_th, 1)) {
                    Fe256 inv_next = fe_mul_walk(inv_all, dx_unw);
                    inv_dx         = fe_mul_walk(inv_all, p);
                    inv_all        = inv_next;
                } else {
                    inv_dx         = inv_all;
                }

                Fe256 dx_next;
                wh_curve_and_kronecker_step<L2_MODE>(
                    wx, lam, hot2, dz, inv_dx, cur_xy, cur_hot,
                    s_jx, s_jy_bi, g_tbl->tan_lam, s_jm, g_fb_scratch, idx_base,
                    loc_bj, loc_slf, dx_next);

                if (__builtin_expect(s + 1u < b_th, 1)) {
                    b_idx += b_step_i;
                    asm("add.s64 %0, %0, %3;\n\t"
                        "add.s64 %1, %1, %4;\n\t"
                        "add.s64 %2, %2, %5;\n\t"
                        : "+l"(ptr_hot), "+l"(ptr_pref), "+l"(ptr_xy)
                        : "l"(bstep_hot), "l"(bstep_pref), "l"(bstep_xy));
                    hot2 = wh_ld_hot<L2_MODE>(ptr_hot);
                    wx   = wh_ld_pts<L2_MODE>(ptr_xy);
                    if (__builtin_expect(s + 2u < b_th, 1)) {
                        if constexpr (USE_SMEM_PREF) {
                            p = (b_idx < smem_slots)
                                ? wh_ld_pref_smem<BLOCK_THREADS, 32u>(s_dyn_pref, b_idx, tid)
                                : wh_ld_pref_gmem<32u, L2_MODE>(ptr_pref);
                        } else {
                            p = wh_ld_pref_gmem<32u, L2_MODE>(ptr_pref);
                        }
                    } else {
                        p = fe_one_dev();
                    }
                }

                if (__builtin_expect(s == 0u, 0)) {
                    acc_next = dx_next;
                } else {
                    if constexpr (USE_SMEM_PREF) {
                        if (cur_b < smem_slots) {
                            wh_st_pref_smem<BLOCK_THREADS, 32u>(s_dyn_pref, cur_b, tid, acc_next);
                        } else {
                            wh_st_pref_gmem<32u, L2_MODE>(cur_pref, acc_next);
                        }
                    } else {
                        wh_st_pref_gmem<32u, L2_MODE>(cur_pref, acc_next);
                    }
                    acc_next = fe_mul_walk(acc_next, dx_next);
                }
            }

            inv_all = block_batch_inv_walk<BLOCK_THREADS>(acc_next, s_warp_roots);
        }

        d_inv_tail[idx_base]                  = make_uint4(inv_all.d[0], inv_all.d[1], inv_all.d[2], inv_all.d[3]);
        d_inv_tail[n_threads_grid + idx_base] = make_uint4(inv_all.d[4], inv_all.d[5], inv_all.d[6], inv_all.d[7]);

        if constexpr (USE_SMEM_PREF) {
            __syncthreads();
            const uint32_t max_b = (smem_slots < b_th) ? smem_slots : b_th;
            for (uint32_t b = 1u; b < max_b; ++b) {
                uint32_t idx   = b * n_threads_grid + idx_base;
                size_t   m_off = (((size_t)(idx >> 5u) << 6u) + (size_t)(idx & 31u));
                wh_st_pref_gmem<32u, L2_MODE>(d_pref + m_off, wh_ld_pref_smem<BLOCK_THREADS, 32u>(s_dyn_pref, b, tid));
            }
        }
    } else if constexpr (WH_LAYOUT == 2u) {
        /* m=2 Pairwise Warp Shuffle: 5.5 fe_muls/step (-0.5 FULL fe_mul vs Design XIII!) */
        constexpr uint32_t PAIRS_BLK = BLOCK_THREADS / 2u;
        const bool     odd           = ((lane & 1u) != 0u);
        const uint32_t lpair         = tid >> 1u;
        const uint32_t pair_base     = idx_base >> 1u;
        const uint32_t n_pairs_grid  = n_threads_grid >> 1u;

        if constexpr (USE_SMEM_PREF) {
            const uint32_t max_b = (smem_slots < b_th) ? smem_slots : b_th;
            if (!odd) {
                for (uint32_t b = 1u; b < max_b; ++b) {
                    uint32_t pidx  = b * n_pairs_grid + pair_base;
                    size_t   m_off = (((size_t)(pidx >> 4u) << 5u) + (size_t)(pidx & 15u));
                    wh_st_pref_smem<PAIRS_BLK, 16u>(s_dyn_pref, b, lpair, wh_ld_pref_gmem<16u, L2_MODE>(d_pref + m_off));
                }
            }
            __syncthreads();
        }

        Fe256 state_p = fe_one_dev();
        if (!odd) {
            uint4 lo = d_inv_tail[pair_base];
            uint4 hi = d_inv_tail[n_pairs_grid + pair_base];
            state_p = {{ lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w }};
        }

        #pragma unroll 1
        for (uint32_t batch = 0u; batch < n_batches; ++batch) {
            const bool     dir_down   = ((batch & 1u) == 0u);
            uint32_t       b_idx      = dir_down ? (b_th - 1u) : 0u;
            const uint32_t b_step_i   = dir_down ? 0xFFFFFFFFu : 1u;
            int64_t        bstep_hot  = dir_down ? -((int64_t)n_threads_grid * 8LL)  : ((int64_t)n_threads_grid * 8LL);
            int64_t        bstep_pref = dir_down ? -((int64_t)n_pairs_grid   * 32LL) : ((int64_t)n_pairs_grid   * 32LL);
            int64_t        bstep_xy   = dir_down ? -((int64_t)n_threads_grid * 64LL) : ((int64_t)n_threads_grid * 64LL);
            asm("" : "+l"(bstep_hot), "+l"(bstep_pref), "+l"(bstep_xy));

            uint32_t idx_init  = b_idx * n_threads_grid + idx_base;
            uint32_t pidx_init = b_idx * n_pairs_grid   + pair_base;
            uint4 *ptr_xy   = w_pts  + (((size_t)(idx_init  >> 5u) << 7u) + (size_t)(idx_init  & 31u));
            uint4 *ptr_pref = d_pref + (((size_t)(pidx_init >> 4u) << 5u) + (size_t)(pidx_init & 15u));
            uint2 *ptr_hot  = w_hot  + (size_t)idx_init;

            uint2 hot2  = wh_ld_hot<L2_MODE>(ptr_hot);
            Fe256 wx    = wh_ld_pts<L2_MODE>(ptr_xy);
            Fe256 p     = fe_one_dev();
            if (!odd) {
                if constexpr (USE_SMEM_PREF) {
                    p = (b_idx < smem_slots)
                        ? wh_ld_pref_smem<PAIRS_BLK, 16u>(s_dyn_pref, b_idx, lpair)
                        : wh_ld_pref_gmem<16u, L2_MODE>(ptr_pref);
                } else {
                    p = wh_ld_pref_gmem<16u, L2_MODE>(ptr_pref);
                }
            }
            Fe256 aux_p = fe_one_dev();

            #pragma unroll 1
            for (uint32_t s = 0u; s < b_th; ++s) {
                const bool     s_even   = ((s & 1u) == 0u);
                uint4 *const   cur_xy   = ptr_xy;
                uint4 *const   cur_pref = ptr_pref;
                uint2 *const   cur_hot  = ptr_hot;
                const uint32_t cur_b    = b_idx;

                Fe256 lam = wh_ld_pts<L2_MODE>(cur_xy + 64);

                uint32_t jt     = (hot2.x >> 5u) & 0x1Fu;
                Fe256    dx_old = fe_sub_opt(wx, s_jx[jt]);
                bool     dz     = fe_is_zero_dev(dx_old);
                Fe256    dx_unw = dx_old;
                dx_unw.d[0] |= (dz ? 1u : 0u);

                Fe256 dx_peer  = fe_shfl_xor(dx_unw, 1);
                Fe256 r1       = fe_mul_walk(fe_sel_wh(odd, dx_unw, state_p), fe_sel_wh(odd, dx_peer, p));
                Fe256 r1_peer  = fe_shfl_xor(r1, 1);
                Fe256 inv_pair = fe_sel_wh(odd, r1_peer, r1);
                if (!odd) aux_p = r1_peer;
                if (__builtin_expect(s_even && s > 0u, 0)) {
                    if (odd) {
                        if constexpr (USE_SMEM_PREF) {
                            if (cur_b < smem_slots) {
                                wh_st_pref_smem<PAIRS_BLK, 16u>(s_dyn_pref, cur_b, lpair, state_p);
                            } else {
                                wh_st_pref_gmem<16u, L2_MODE>(cur_pref, state_p);
                            }
                        } else {
                            wh_st_pref_gmem<16u, L2_MODE>(cur_pref, state_p);
                        }
                    }
                }
                Fe256 inv_dx = fe_mul_walk(inv_pair, dx_peer);

                Fe256 dx_next;
                wh_curve_and_kronecker_step<L2_MODE>(
                    wx, lam, hot2, dz, inv_dx, cur_xy, cur_hot,
                    s_jx, s_jy_bi, g_tbl->tan_lam, s_jm, g_fb_scratch, idx_base,
                    loc_bj, loc_slf, dx_next);

                if (__builtin_expect(s + 1u < b_th, 1)) {
                    b_idx += b_step_i;
                    asm("add.s64 %0, %0, %3;\n\t"
                        "add.s64 %1, %1, %4;\n\t"
                        "add.s64 %2, %2, %5;\n\t"
                        : "+l"(ptr_hot), "+l"(ptr_pref), "+l"(ptr_xy)
                        : "l"(bstep_hot), "l"(bstep_pref), "l"(bstep_xy));
                    hot2 = wh_ld_hot<L2_MODE>(ptr_hot);
                    wx   = wh_ld_pts<L2_MODE>(ptr_xy);
                    if (__builtin_expect(s + 2u < b_th, 1)) {
                        if (!odd) {
                            if constexpr (USE_SMEM_PREF) {
                                p = (b_idx < smem_slots)
                                    ? wh_ld_pref_smem<PAIRS_BLK, 16u>(s_dyn_pref, b_idx, lpair)
                                    : wh_ld_pref_gmem<16u, L2_MODE>(ptr_pref);
                            } else {
                                p = wh_ld_pref_gmem<16u, L2_MODE>(ptr_pref);
                            }
                        } else {
                            asm("" : "=r"(p.d[0]), "=r"(p.d[1]), "=r"(p.d[2]), "=r"(p.d[3]),
                                     "=r"(p.d[4]), "=r"(p.d[5]), "=r"(p.d[6]), "=r"(p.d[7]));
                        }
                    } else {
                        p = fe_one_dev();
                    }
                }

                Fe256 ndx_peer    = fe_shfl_xor(dx_next, 1);
                bool  do_state_m5 = (s_even != odd);
                Fe256 r5 = fe_mul_walk(fe_sel_wh(do_state_m5, state_p, dx_next),
                                       fe_sel_wh(do_state_m5, aux_p,   ndx_peer));
                if (s_even) {
                    if (!odd) state_p = r5;
                    aux_p = r5;
                } else {
                    Fe256 r5_peer = fe_shfl_xor(r5, 1);
                    if (odd) {
                        state_p = r5;
                        aux_p   = r5_peer;
                        if constexpr (USE_SMEM_PREF) {
                            if (cur_b < smem_slots) {
                                wh_st_pref_smem<PAIRS_BLK, 16u>(s_dyn_pref, cur_b, lpair, state_p);
                            } else {
                                wh_st_pref_gmem<16u, L2_MODE>(cur_pref, state_p);
                            }
                        } else {
                            wh_st_pref_gmem<16u, L2_MODE>(cur_pref, state_p);
                        }
                    }
                    state_p = fe_mul_walk(state_p, aux_p);
                }
            }

            Fe256 acc_peer = fe_shfl_xor(state_p, 1);
            Fe256 pair_acc = fe_sel_wh(odd, state_p, acc_peer);
            Fe256 inv_tot  = block_batch_inv_m2<BLOCK_THREADS>(pair_acc, s_warp_roots);
            state_p        = odd ? fe_one_dev() : inv_tot;
        }

        if (!odd) {
            d_inv_tail[pair_base]                = make_uint4(state_p.d[0], state_p.d[1], state_p.d[2], state_p.d[3]);
            d_inv_tail[n_pairs_grid + pair_base] = make_uint4(state_p.d[4], state_p.d[5], state_p.d[6], state_p.d[7]);
        }

        if constexpr (USE_SMEM_PREF) {
            __syncthreads();
            const uint32_t max_b = (smem_slots < b_th) ? smem_slots : b_th;
            if (!odd) {
                for (uint32_t b = 1u; b < max_b; ++b) {
                    uint32_t pidx  = b * n_pairs_grid + pair_base;
                    size_t   m_off = (((size_t)(pidx >> 4u) << 5u) + (size_t)(pidx & 15u));
                    wh_st_pref_gmem<16u, L2_MODE>(d_pref + m_off, wh_ld_pref_smem<PAIRS_BLK, 16u>(s_dyn_pref, b, lpair));
                }
            }
        }
    } else {
        /* m=4 Quad Warp Shuffle: 160.0 B/step GDDR6 (8 B/walker PREF!) */
        constexpr uint32_t QUADS_BLK = BLOCK_THREADS / 4u;
        const uint32_t gl            = lane & 3u;
        const uint32_t qbase         = lane & ~3u;
        const uint32_t lquad         = tid >> 2u;
        const uint32_t quad_base     = idx_base >> 2u;
        const uint32_t n_quads_grid  = n_threads_grid >> 2u;

        if constexpr (USE_SMEM_PREF) {
            const uint32_t max_b = (smem_slots < b_th) ? smem_slots : b_th;
            if (gl == 2u) {
                for (uint32_t b = 1u; b < max_b; ++b) {
                    uint32_t qidx  = b * n_quads_grid + quad_base;
                    size_t   q_off = (((size_t)(qidx >> 3u) << 4u) + (size_t)(qidx & 7u));
                    wh_st_pref_smem<QUADS_BLK, 8u>(s_dyn_pref, b, lquad, wh_ld_pref_gmem<8u, L2_MODE>(d_pref + q_off));
                }
            }
            __syncthreads();
        }

        Fe256 state_p = fe_one_dev();
        if (gl == 2u) {
            uint4 lo = d_inv_tail[quad_base];
            uint4 hi = d_inv_tail[n_quads_grid + quad_base];
            state_p = {{ lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w }};
        }

        #pragma unroll 1
        for (uint32_t batch = 0u; batch < n_batches; ++batch) {
            const bool     dir_down   = ((batch & 1u) == 0u);
            uint32_t       b_idx      = dir_down ? (b_th - 1u) : 0u;
            const uint32_t b_step_i   = dir_down ? 0xFFFFFFFFu : 1u;
            int64_t        bstep_hot  = dir_down ? -((int64_t)n_threads_grid * 8LL)  : ((int64_t)n_threads_grid * 8LL);
            int64_t        bstep_pref = dir_down ? -((int64_t)n_quads_grid   * 32LL) : ((int64_t)n_quads_grid   * 32LL);
            int64_t        bstep_xy   = dir_down ? -((int64_t)n_threads_grid * 64LL) : ((int64_t)n_threads_grid * 64LL);
            asm("" : "+l"(bstep_hot), "+l"(bstep_pref), "+l"(bstep_xy));

            Fe256 nd_half = fe_one_dev();

            uint32_t idx_init  = b_idx * n_threads_grid + idx_base;
            uint32_t qidx_init = b_idx * n_quads_grid   + quad_base;
            uint4 *ptr_xy   = w_pts  + (((size_t)(idx_init  >> 5u) << 7u) + (size_t)(idx_init  & 31u));
            uint4 *ptr_pref = d_pref + (((size_t)(qidx_init >> 3u) << 4u) + (size_t)(qidx_init & 7u));
            uint2 *ptr_hot  = w_hot  + (size_t)idx_init;

            uint2 hot2 = wh_ld_hot<L2_MODE>(ptr_hot);
            Fe256 wx   = wh_ld_pts<L2_MODE>(ptr_xy);
            Fe256 p    = fe_one_dev();
            if (gl == 2u) {
                if constexpr (USE_SMEM_PREF) {
                    p = (b_idx < smem_slots)
                        ? wh_ld_pref_smem<QUADS_BLK, 8u>(s_dyn_pref, b_idx, lquad)
                        : wh_ld_pref_gmem<8u, L2_MODE>(ptr_pref);
                } else {
                    p = wh_ld_pref_gmem<8u, L2_MODE>(ptr_pref);
                }
            }

            #pragma unroll 1
            for (uint32_t s = 0u; s < b_th; ++s) {
                uint4 *const   cur_xy   = ptr_xy;
                uint4 *const   cur_pref = ptr_pref;
                uint2 *const   cur_hot  = ptr_hot;
                const uint32_t cur_b    = b_idx;

                Fe256 lam = wh_ld_pts<L2_MODE>(cur_xy + 64);

                uint32_t jt     = (hot2.x >> 5u) & 0x1Fu;
                Fe256    dx_old = fe_sub_opt(wx, s_jx[jt]);
                bool     dz     = fe_is_zero_dev(dx_old);
                Fe256    dx_unw = dx_old;
                dx_unw.d[0] |= (dz ? 1u : 0u);

                Fe256 dx_peer1 = fe_shfl_xor(dx_unw, 1);
                Fe256 nd_peer2 = fe_shfl_xor(nd_half, 2);
                Fe256 opA1     = fe_sel_wh(gl == 2u, state_p, fe_sel_wh(gl == 1u, nd_half,  dx_unw));
                Fe256 opB1     = fe_sel_wh(gl == 2u, p,       fe_sel_wh(gl == 1u, nd_peer2, dx_peer1));
                Fe256 w1       = fe_mul_walk(opA1, opB1);

                Fe256 w1_peer  = fe_shfl_idx(w1, (int)(qbase + ((0x36u >> (gl << 1u)) & 3u)));
                Fe256 opA2     = fe_sel_wh(gl == 1u, state_p, w1);
                Fe256 w2       = fe_mul_walk(opA2, w1_peer);
                if (__builtin_expect(s > 0u, 1) && gl == 1u) {
                    if constexpr (USE_SMEM_PREF) {
                        if (cur_b < smem_slots) {
                            wh_st_pref_smem<QUADS_BLK, 8u>(s_dyn_pref, cur_b, lquad, w2);
                        } else {
                            wh_st_pref_gmem<8u, L2_MODE>(cur_pref, w2);
                        }
                    } else {
                        wh_st_pref_gmem<8u, L2_MODE>(cur_pref, w2);
                    }
                }
                state_p = fe_sel_wh((gl == 3u) || (s > 0u && gl == 1u), w2, state_p);

                Fe256 inv_pair = fe_shfl_idx(w2, (int)(qbase + ((gl & 2u) ^ 2u)));
                Fe256 inv_dx   = fe_mul_walk(inv_pair, dx_peer1);

                Fe256 dx_next;
                wh_curve_and_kronecker_step<L2_MODE>(
                    wx, lam, hot2, dz, inv_dx, cur_xy, cur_hot,
                    s_jx, s_jy_bi, g_tbl->tan_lam, s_jm, g_fb_scratch, idx_base,
                    loc_bj, loc_slf, dx_next);

                if (__builtin_expect(s + 1u < b_th, 1)) {
                    b_idx += b_step_i;
                    asm("add.s64 %0, %0, %3;\n\t"
                        "add.s64 %1, %1, %4;\n\t"
                        "add.s64 %2, %2, %5;\n\t"
                        : "+l"(ptr_hot), "+l"(ptr_pref), "+l"(ptr_xy)
                        : "l"(bstep_hot), "l"(bstep_pref), "l"(bstep_xy));
                    hot2 = wh_ld_hot<L2_MODE>(ptr_hot);
                    wx   = wh_ld_pts<L2_MODE>(ptr_xy);
                    if (__builtin_expect(s + 2u < b_th, 1)) {
                        if (gl == 2u) {
                            if constexpr (USE_SMEM_PREF) {
                                p = (b_idx < smem_slots)
                                    ? wh_ld_pref_smem<QUADS_BLK, 8u>(s_dyn_pref, b_idx, lquad)
                                    : wh_ld_pref_gmem<8u, L2_MODE>(ptr_pref);
                            } else {
                                p = wh_ld_pref_gmem<8u, L2_MODE>(ptr_pref);
                            }
                        } else {
                            asm("" : "=r"(p.d[0]), "=r"(p.d[1]), "=r"(p.d[2]), "=r"(p.d[3]),
                                     "=r"(p.d[4]), "=r"(p.d[5]), "=r"(p.d[6]), "=r"(p.d[7]));
                        }
                    } else {
                        p = fe_one_dev();
                    }
                }

                Fe256 peer6 = fe_shfl_xor(fe_sel_wh(gl == 3u, state_p, dx_next), 1);
                Fe256 opA6  = fe_sel_wh(gl == 2u, state_p, dx_next);
                Fe256 w6    = fe_mul_walk(opA6, peer6);
                state_p     = fe_sel_wh(gl == 2u, w6, state_p);
                nd_half     = w6;
            }

            Fe256 nq_last   = fe_mul_walk(nd_half, fe_shfl_xor(nd_half, 2));
            Fe256 tot_acc   = fe_mul_walk(state_p, nq_last);
            Fe256 bcast_acc = fe_shfl_idx(tot_acc, (int)(qbase + 1u));
            Fe256 pair_in   = (gl >= 2u) ? bcast_acc : fe_one_dev();
            Fe256 inv_tot   = block_batch_inv_m2<BLOCK_THREADS>(pair_in, s_warp_roots);
            state_p         = (gl == 2u) ? inv_tot : fe_one_dev();
        }

        if (gl == 2u) {
            d_inv_tail[quad_base]                = make_uint4(state_p.d[0], state_p.d[1], state_p.d[2], state_p.d[3]);
            d_inv_tail[n_quads_grid + quad_base] = make_uint4(state_p.d[4], state_p.d[5], state_p.d[6], state_p.d[7]);
        }

        if constexpr (USE_SMEM_PREF) {
            __syncthreads();
            const uint32_t max_b = (smem_slots < b_th) ? smem_slots : b_th;
            if (gl == 2u) {
                for (uint32_t b = 1u; b < max_b; ++b) {
                    uint32_t qidx  = b * n_quads_grid + quad_base;
                    size_t   q_off = (((size_t)(qidx >> 3u) << 4u) + (size_t)(qidx & 7u));
                    wh_st_pref_gmem<8u, L2_MODE>(d_pref + q_off, wh_ld_pref_smem<QUADS_BLK, 8u>(s_dyn_pref, b, lquad));
                }
            }
        }
    }

    uint32_t loc_bounces = loc_bj & 0xFFFFu;
    uint32_t loc_j0      = loc_bj >> 16u;
    uint32_t loc_steps   = n_batches * b_th + loc_bounces;
    uint32_t loc_signs   = loc_slf & 0x3FFFu;
    uint32_t loc_l2      = (loc_slf >> 14u) & 0x3FFu;
    uint32_t loc_fb      = loc_slf >> 24u;

    #pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) {
        loc_steps   += __shfl_xor_sync(0xFFFFFFFFu, loc_steps, mask);
        loc_bounces += __shfl_xor_sync(0xFFFFFFFFu, loc_bounces, mask);
        loc_j0      += __shfl_xor_sync(0xFFFFFFFFu, loc_j0, mask);
        loc_signs   += __shfl_xor_sync(0xFFFFFFFFu, loc_signs, mask);
        loc_l2      += __shfl_xor_sync(0xFFFFFFFFu, loc_l2, mask);
        loc_fb      += __shfl_xor_sync(0xFFFFFFFFu, loc_fb, mask);
    }
    if ((tid & 31u) == 0u) {
        atomicAdd(&g_stats->steps,      (unsigned long long)loc_steps);
        atomicAdd(&g_stats->bounces,    (unsigned long long)loc_bounces);
        atomicAdd(&g_stats->runs_j0,    (unsigned long long)loc_j0);
        atomicAdd(&g_stats->sign_evals, (unsigned long long)loc_signs);
        atomicAdd(&g_stats->l2_evals,   (unsigned long long)loc_l2);
        atomicAdd(&g_stats->fallbacks,  (unsigned long long)loc_fb);
    }
}

static const void *wh_get_slice_kernel_fn(uint32_t layout, uint32_t l2_mode, bool use_smem) {
    if (!use_smem) {
        if (layout == 1u) {
            if (l2_mode == 2u) return (const void *)k_wormhole_kronecker_slice<512u, 1u, 2u, false>;
            if (l2_mode == 1u) return (const void *)k_wormhole_kronecker_slice<512u, 1u, 1u, false>;
            return (const void *)k_wormhole_kronecker_slice<512u, 1u, 0u, false>;
        }
        if (layout == 2u) {
            if (l2_mode == 2u) return (const void *)k_wormhole_kronecker_slice<512u, 2u, 2u, false>;
            if (l2_mode == 1u) return (const void *)k_wormhole_kronecker_slice<512u, 2u, 1u, false>;
            return (const void *)k_wormhole_kronecker_slice<512u, 2u, 0u, false>;
        }
        if (l2_mode == 2u) return (const void *)k_wormhole_kronecker_slice<512u, 4u, 2u, false>;
        if (l2_mode == 1u) return (const void *)k_wormhole_kronecker_slice<512u, 4u, 1u, false>;
        return (const void *)k_wormhole_kronecker_slice<512u, 4u, 0u, false>;
    }
    if (layout == 1u) {
        if (l2_mode == 2u) return (const void *)k_wormhole_kronecker_slice<512u, 1u, 2u, true>;
        return (const void *)k_wormhole_kronecker_slice<512u, 1u, 1u, true>;
    }
    if (layout == 2u) {
        if (l2_mode == 2u) return (const void *)k_wormhole_kronecker_slice<512u, 2u, 2u, true>;
        return (const void *)k_wormhole_kronecker_slice<512u, 2u, 1u, true>;
    }
    if (l2_mode == 2u) return (const void *)k_wormhole_kronecker_slice<512u, 4u, 2u, true>;
    return (const void *)k_wormhole_kronecker_slice<512u, 4u, 1u, true>;
}

static void wh_launch_slice(
    cudaStream_t stream,
    uint32_t layout,
    uint32_t l2_mode,
    uint32_t smem_slots,
    size_t dyn_smem_bytes,
    uint32_t grid_blocks,
    uint4 *d_pts,
    uint2 *d_hot,
    uint4 *d_pref,
    uint4 *d_inv_tail,
    Fe256 *d_fb_scratch,
    const WhCudaTables *d_tbl,
    WhCudaStats *d_stats,
    uint32_t n_threads_grid,
    uint32_t b_th,
    uint32_t n_batches
) {
    #define WH_CALL(LAY, L2M, SM) \
        k_wormhole_kronecker_slice<512u, (LAY), (L2M), (SM)><<<grid_blocks, 512u, dyn_smem_bytes, stream>>>( \
            d_pts, d_hot, d_pref, d_inv_tail, d_fb_scratch, d_tbl, d_stats, n_threads_grid, b_th, n_batches, smem_slots)
    if (smem_slots == 0u) {
        if (layout == 1u) {
            if (l2_mode == 2u) WH_CALL(1u, 2u, false);
            else if (l2_mode == 1u) WH_CALL(1u, 1u, false);
            else WH_CALL(1u, 0u, false);
        } else if (layout == 2u) {
            if (l2_mode == 2u) WH_CALL(2u, 2u, false);
            else if (l2_mode == 1u) WH_CALL(2u, 1u, false);
            else WH_CALL(2u, 0u, false);
        } else {
            if (l2_mode == 2u) WH_CALL(4u, 2u, false);
            else if (l2_mode == 1u) WH_CALL(4u, 1u, false);
            else WH_CALL(4u, 0u, false);
        }
    } else {
        if (layout == 1u) {
            if (l2_mode == 2u) WH_CALL(1u, 2u, true);
            else WH_CALL(1u, 1u, true);
        } else if (layout == 2u) {
            if (l2_mode == 2u) WH_CALL(2u, 2u, true);
            else WH_CALL(2u, 1u, true);
        } else {
            if (l2_mode == 2u) WH_CALL(4u, 2u, true);
            else WH_CALL(4u, 1u, true);
        }
    }
    #undef WH_CALL
}

static Fe256 wh_host_to_dev_fe(const kng_fe256_t *h) {
    Fe256 r;
    for (int i = 0; i < 8; ++i) r.d[i] = h->d[i];
    return r;
}

extern "C" int kng_run_wormhole_cuda_bench(
    uint32_t bench_seconds,
    int32_t device_index,
    const char *device_name_substr
) {
    if (bench_seconds == 0u) bench_seconds = 5u;

    kng_gpu_device_info_t devs[16];
    int n_devs = cuda_list_devices(devs, 16);
    if (n_devs <= 0) {
        fprintf(stderr, "[wormhole-cuda] No CUDA-capable NVIDIA GPU detected.\n");
        return 1;
    }

    int chosen = -1;
    if (device_name_substr && device_name_substr[0]) {
        for (int i = 0; i < n_devs; ++i) {
            if (substr_ci(devs[i].name, device_name_substr)) {
                chosen = i;
                break;
            }
        }
        if (chosen < 0) {
            fprintf(stderr, "[wormhole-cuda] No GPU matched --device-name \"%s\".\n", device_name_substr);
            return 1;
        }
    } else if (device_index >= 0) {
        if (device_index >= n_devs) {
            fprintf(stderr, "[wormhole-cuda] Requested --device %d out of range [0..%d].\n",
                    device_index, n_devs - 1);
            return 1;
        }
        chosen = device_index;
    } else {
        chosen = 0;
    }

    const kng_gpu_device_info_t *sel = &devs[chosen];
    if (cudaSetDevice(sel->device_index) != cudaSuccess) {
        fprintf(stderr, "[wormhole-cuda] cudaSetDevice(%d) failed.\n", sel->device_index);
        return 1;
    }

    int l2_bytes_attr = 0, max_smem_optin = 0, max_persist_l2 = 0;
    (void)cudaDeviceGetAttribute(&l2_bytes_attr,  cudaDevAttrL2CacheSize,              sel->device_index);
    (void)cudaDeviceGetAttribute(&max_smem_optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, sel->device_index);
    (void)cudaDeviceGetAttribute(&max_persist_l2, cudaDevAttrMaxPersistingL2CacheSize, sel->device_index);
    const uint64_t l2_bytes  = (l2_bytes_attr > 0) ? (uint64_t)l2_bytes_attr : 0ULL;
    const uint32_t sm_cnt    = (sel->sm_count > 0u) ? sel->sm_count : 36u;
    const uint32_t block_threads = 512u;
    const uint32_t grid_blocks   = sm_cnt;
    const uint32_t n_threads_grid = grid_blocks * block_threads;

    /* Auto-select architecture-optimal Wormhole profile across Pascal, Turing, Ampere, Ada, Hopper & Blackwell: */
    uint32_t layout     = 2u;   /* 1 = m=1 (5.0M), 2 = m=2 (5.5M), 4 = m=4 (6.0M) */
    uint32_t b_th       = 512u;
    uint32_t smem_slots = 0u;
    uint32_t l2_mode    = 0u;   /* 0 = STREAM, 1 = SPLIT_HOT, 2 = CACHED */
    uint32_t use_persist = 1u;

    if (l2_bytes >= 32ULL * 1024ULL * 1024ULL && sel->compute_major >= 8u &&
        sel->compute_major != 9u && sel->compute_major != 10u &&
        !(sel->compute_major == 8u && sel->compute_minor == 0u)) {
        /* Large-L2 Ada (RTX 4090 72 MiB -> b_th=10, 13.17 Gops/s @ 0% DRAM) &
         * Blackwell (RTX 5090 96 MiB -> b_th=12, 17.37 Gops/s):
         * m=1 (5.0M + 1S + 20-IMAD Limb-7 Sign Oracle, 0 SHFL, 0 SEL) + 6 SMEM PREF slots (96 KiB) + Persisting L2! */
        layout     = 1u;
        smem_slots = 6u;
        l2_mode    = 2u;
        const uint64_t fill_pct = (sel->compute_major >= 12u) ? 92ULL : 81ULL;
        uint64_t target_l2  = (l2_bytes * fill_pct) / 100ULL;
        uint64_t smem_saved = (uint64_t)smem_slots * (uint64_t)n_threads_grid * 32ULL;
        uint64_t b_est      = (target_l2 + smem_saved) / ((uint64_t)n_threads_grid * 104ULL);
        if (b_est < 8ULL)  b_est = 8ULL;
        if (b_est > 32ULL) b_est = 32ULL;
        b_th = (uint32_t)b_est;
    } else if (sel->compute_major == 8u && sel->compute_minor >= 6u) {
        /* Small-L2 Ampere (RTX 3090 6 MiB L2, 100 KiB SMEM, 936 GB/s GDDR6X -> b_th=14, 4.64 Gops/s):
         * m=2 (5.5M/step) + 12 SMEM PREF slots (96 KiB) + persisting-L2 w_hot! */
        layout     = 2u;
        b_th       = 14u;
        smem_slots = 12u;
        l2_mode    = 1u;
    }

    /* Legacy KNG_WH_MODE=0..3 compatibility + granular KNG_WH_{LAYOUT,B_TH,SMEM,L2,PERSIST} overrides: */
    uint32_t wh_mode = 99u;
    if (cuda_parse_env_u32("KNG_WH_MODE", 0u, 3u, &wh_mode)) {
        smem_slots = 0u;
        l2_mode    = 0u;
        switch (wh_mode) {
            case 0u: layout = 4u; b_th = 512u; break;
            case 1u: layout = 4u; b_th = 256u; break;
            case 2u: layout = 2u; b_th = 256u; break;
            default: layout = 2u; b_th = 512u; break;
        }
    }
    uint32_t env_v = 0u;
    if (cuda_parse_env_u32("KNG_WH_LAYOUT", 1u, 4u, &env_v)) {
        if (env_v == 1u || env_v == 2u || env_v == 4u) layout = env_v;
    }
    if (cuda_parse_env_u32("KNG_WH_B_TH", 2u, 2048u, &env_v)) {
        b_th = env_v;
    }
    if (layout == 2u && (b_th & 1u) != 0u) b_th += 1u;
    if (cuda_parse_env_u32("KNG_WH_L2", 0u, 2u, &env_v)) {
        l2_mode = env_v;
    }
    if (cuda_parse_env_u32("KNG_WH_SMEM", 0u, 32u, &env_v)) {
        smem_slots = env_v;
    }
    if (cuda_parse_env_u32("KNG_WH_PERSIST", 0u, 1u, &env_v)) {
        use_persist = env_v;
    }

    const uint32_t groups_per_blk = block_threads / layout;
    const size_t   bytes_per_slot = (size_t)groups_per_blk * 32u;
    const size_t   avail_dyn_smem = (max_smem_optin > 3072) ? (size_t)(max_smem_optin - 3072) : 0u;
    const uint32_t max_smem_slots = (bytes_per_slot > 0u) ? (uint32_t)(avail_dyn_smem / bytes_per_slot) : 0u;
    if (smem_slots > max_smem_slots) smem_slots = max_smem_slots;
    if (smem_slots > b_th)           smem_slots = b_th;
    if (smem_slots > 0u && l2_mode == 0u) l2_mode = 1u;
    size_t dyn_smem_bytes = (size_t)smem_slots * bytes_per_slot;

    const uint32_t n_groups_grid = n_threads_grid / layout;
    const uint32_t nw            = n_threads_grid * b_th;
    uint32_t n_batches = (2048u / b_th);
    if (n_batches < 2u) n_batches = 2u;
    if ((n_batches & 1u) != 0u) n_batches -= 1u;
    if (n_batches < 2u) n_batches = 2u;

    /* Build jump tables on host */
    kng_affine_t G;
    kng_secp_gen_g(&G);
    kng_fe256_t HALF_P_H = {{
        0x7FFFFE17u, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu,
        0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0x7FFFFFFFu
    }};

    WhCudaTables h_tbl;
    kng_fe256_t h_jx[KNG_WH_MTOT], h_jy[KNG_WH_MTOT];
    for (uint32_t i = 0u; i < KNG_WH_MTOT; ++i) {
        uint64_t m = (i < KNG_WH_MJ)
            ? (7200ULL * (uint64_t)(13u + i * 19u))
            : (7200ULL * (uint64_t)(401u + (i - KNG_WH_MJ) * 53u));
        kng_fe256_t sk;
        kng_fe_zero(&sk);
        sk.d[0] = (uint32_t)m;
        sk.d[1] = (uint32_t)(m >> 32);
        kng_affine_t J;
        kng_scalar_mul_u256(&J, &sk, &G);
        h_jx[i]              = J.x;
        h_jy[i]              = J.y;
        h_tbl.jx[i]          = wh_host_to_dev_fe(&J.x);
        h_tbl.jy_bi[i]       = wh_host_to_dev_fe(&J.y);
        kng_fe256_t neg_jy;
        kng_fe_neg(&neg_jy, &J.y);
        h_tbl.jy_bi[KNG_WH_MTOT + i] = wh_host_to_dev_fe(&neg_jy);
        h_tbl.jm[i]          = m;

        kng_fe256_t two_y, xx, three_xx, inv_2y, tlam;
        kng_fe_add(&two_y, &J.y, &J.y);
        kng_fe_sqr(&xx, &J.x);
        kng_fe_add(&three_xx, &xx, &xx);
        kng_fe_add(&three_xx, &three_xx, &xx);
        kng_fe_inv(&inv_2y, &two_y);
        kng_fe_mul(&tlam, &three_xx, &inv_2y);
        h_tbl.tan_lam[i] = wh_host_to_dev_fe(&tlam);
    }

    /* Fast periodic-seed batched host initialization (generates 4096 distinct verified walkers,
     * replicated across nw with distinct per-block offsets in ~3 ms even for 9.44M walkers!) */
    uint4 *h_pts = (uint4 *)malloc((size_t)nw * 4u * sizeof(uint4));
    uint2 *h_hot = (uint2 *)malloc((size_t)nw * sizeof(uint2));
    if (!h_pts || !h_hot) {
        free(h_pts); free(h_hot);
        return 1;
    }

    const uint32_t SEED_POOL = 4096u;
    uint4 seed_xlo[SEED_POOL], seed_xhi[SEED_POOL], seed_llo[SEED_POOL], seed_lhi[SEED_POOL];
    uint2 seed_hot[SEED_POOL];

    kng_affine_t step_pts[65];
    for (uint32_t m = 1u; m <= 64u; ++m) {
        uint64_t sm = (uint64_t)m * 257ULL;
        kng_fe256_t skm;
        kng_fe_zero(&skm);
        skm.d[0] = (uint32_t)sm;
        skm.d[1] = (uint32_t)(sm >> 32);
        kng_scalar_mul_u256(&step_pts[m], &skm, &G);
    }

    uint64_t s_cur = 0x200000ULL;
    kng_fe256_t sk_base;
    kng_fe_zero(&sk_base);
    sk_base.d[0] = (uint32_t)s_cur;
    sk_base.d[1] = (uint32_t)(s_cur >> 32);
    kng_affine_t P_base;
    kng_scalar_mul_u256(&P_base, &sk_base, &G);

    for (uint32_t base = 0u; base < SEED_POOL; base += 64u) {
        kng_fe256_t dx1[64], inv1[64], p0x[64], p0y[64], dx2[64], inv2[64];
        uint64_t s0_arr[64];

        for (uint32_t m = 0u; m < 64u; ++m) {
            const kng_affine_t *Sp = (m == 0u) ? &step_pts[64] : &step_pts[m];
            kng_fe_sub(&dx1[m], &Sp->x, &P_base.x);
            if (kng_fe_is_zero(&dx1[m])) kng_fe_one(&dx1[m]);
        }
        kng_fe_batch_inv(inv1, dx1, 64u);

        p0x[0] = P_base.x;
        p0y[0] = P_base.y;
        for (uint32_t m = 1u; m < 64u; ++m) {
            kng_fe256_t dy, lm, l2, nx, dx_tmp, ny;
            kng_fe_sub(&dy, &step_pts[m].y, &P_base.y);
            kng_fe_mul(&lm, &dy, &inv1[m]);
            kng_fe_sqr(&l2, &lm);
            kng_fe_sub(&nx, &l2, &P_base.x);
            kng_fe_sub(&nx, &nx, &step_pts[m].x);
            kng_fe_sub(&dx_tmp, &P_base.x, &nx);
            kng_fe_mul(&ny, &lm, &dx_tmp);
            kng_fe_sub(&ny, &ny, &P_base.y);
            p0x[m] = nx;
            p0y[m] = ny;
        }
        {
            kng_fe256_t dy, lm, l2, nx, dx_tmp, ny;
            kng_fe_sub(&dy, &step_pts[64].y, &P_base.y);
            kng_fe_mul(&lm, &dy, &inv1[0]);
            kng_fe_sqr(&l2, &lm);
            kng_fe_sub(&nx, &l2, &P_base.x);
            kng_fe_sub(&nx, &nx, &step_pts[64].x);
            kng_fe_sub(&dx_tmp, &P_base.x, &nx);
            kng_fe_mul(&ny, &lm, &dx_tmp);
            kng_fe_sub(&ny, &ny, &P_base.y);
            P_base.x = nx;
            P_base.y = ny;
        }

        for (uint32_t m = 0u; m < 64u; ++m) {
            uint64_t s0 = s_cur + (uint64_t)m * 257ULL;
            if (kng_fe_cmp(&p0y[m], &HALF_P_H) > 0) {
                kng_fe_neg(&p0y[m], &p0y[m]);
                s0 = 0ULL - s0;
            }
            s0_arr[m] = s0;
            uint32_t i0 = (base + m) & (KNG_WH_MJ - 1u);
            kng_fe_sub(&dx2[m], &h_jx[i0], &p0x[m]);
            if (kng_fe_is_zero(&dx2[m])) kng_fe_one(&dx2[m]);
        }
        kng_fe_batch_inv(inv2, dx2, 64u);

        for (uint32_t m = 0u; m < 64u; ++m) {
            uint32_t idx = base + m;
            uint32_t i0  = idx & (KNG_WH_MJ - 1u);
            kng_fe256_t dy, lam0, l2, x1, dx_prev, prod, u, y_raw;
            kng_fe_sub(&dy, &h_jy[i0], &p0y[m]);
            kng_fe_mul(&lam0, &dy, &inv2[m]);
            kng_fe_sqr(&l2, &lam0);
            kng_fe_sub(&x1, &l2, &p0x[m]);
            kng_fe_sub(&x1, &x1, &h_jx[i0]);
            uint64_t sc = s0_arr[m] + h_tbl.jm[i0];

            uint32_t j_next   = 0u;
            int      eps_next = 1;
            uint32_t esc_att  = 0u;
            uint32_t junc_h   = (x1.d[2] >> 16u) & 0xFFFFu;
            if (junc_h >= KNG_WH_JUNC_TH) {
                eps_next = 1;
                j_next   = 0u;
            } else {
                kng_fe_sub(&dx_prev, &x1, &h_jx[i0]);
                kng_fe_mul(&prod, &lam0, &dx_prev);
                kng_fe_add(&u, &h_jy[i0], &prod);
                kng_fe_neg(&y_raw, &u);
                int eps = (kng_fe_cmp(&y_raw, &HALF_P_H) <= 0) ? 1 : -1;
                if (eps < 0) sc = 0ULL - sc;
                uint64_t x0_w = (uint64_t)x1.d[0] | ((uint64_t)x1.d[1] << 32);
                uint64_t x1_w = (uint64_t)x1.d[2] | ((uint64_t)x1.d[3] << 32);
                uint32_t jc   = (uint32_t)((x0_w ^ (x1_w * 0x9e3779b97f4a7c15ULL)) & (KNG_WH_MJ - 1u));
                if (eps < 0 && jc == i0) {
                    uint32_t ei = (x1.d[0] >> 12u) & (KNG_WH_NESC - 1u);
                    esc_att  = 1u;
                    j_next   = KNG_WH_MJ + ei;
                    eps_next = -1;
                } else {
                    j_next   = jc;
                    eps_next = eps;
                }
            }

            seed_xlo[idx] = make_uint4(x1.d[0], x1.d[1], x1.d[2], x1.d[3]);
            seed_xhi[idx] = make_uint4(x1.d[4], x1.d[5], x1.d[6], x1.d[7]);
            seed_llo[idx] = make_uint4(lam0.d[0], lam0.d[1], lam0.d[2], lam0.d[3]);
            seed_lhi[idx] = make_uint4(lam0.d[4], lam0.d[5], lam0.d[6], lam0.d[7]);
            uint64_t pkd0 = (sc << 13u)
                          | (uint64_t)(i0 & 0x1Fu)
                          | ((uint64_t)(j_next & 0x1Fu) << 5u)
                          | ((uint64_t)((eps_next < 0) ? 1u : 0u) << 10u)
                          | ((uint64_t)(esc_att & 3u) << 11u);
            seed_hot[idx] = make_uint2((uint32_t)pkd0, (uint32_t)(pkd0 >> 32u));
        }
        s_cur += 64ULL * 257ULL;
    }

    for (uint32_t idx = 0u; idx < nw; ++idx) {
        uint32_t s_idx = (idx * 131u + (idx >> 12u) * 17u) & (SEED_POOL - 1u);
        size_t   p_off = (((size_t)(idx >> 5u) << 7u) + (size_t)(idx & 31u));
        h_pts[p_off +  0u] = seed_xlo[s_idx];
        h_pts[p_off + 32u] = seed_xhi[s_idx];
        h_pts[p_off + 64u] = seed_llo[s_idx];
        h_pts[p_off + 96u] = seed_lhi[s_idx];
        h_hot[idx]         = seed_hot[s_idx];
    }

    const size_t n_pref_elems = (size_t)n_groups_grid * b_th;
    const size_t pts_bytes    = (size_t)nw * 4u * sizeof(uint4);
    const size_t hot_bytes    = (((size_t)nw * sizeof(uint2)) + 255u) & ~(size_t)255u;
    const size_t pref_bytes   = n_pref_elems * 2u * sizeof(uint4);
    const size_t arena_bytes  = pts_bytes + hot_bytes + pref_bytes;

    uint8_t      *d_arena      = NULL;
    uint4        *d_pts        = NULL;
    uint2        *d_hot        = NULL;
    uint4        *d_pref       = NULL;
    uint4        *d_inv_tail   = NULL;
    Fe256        *d_fb_scratch = NULL;
    WhCudaTables *d_tbl        = NULL;
    WhCudaStats  *d_stats      = NULL;
    cudaStream_t  stream            = NULL;
    cudaEvent_t   ev0 = NULL, ev1   = NULL;
    size_t        persist_win_bytes = 0u;
    bool          persist_set       = false;
    int           rc                = 1;

    if (cudaMalloc(&d_arena,      arena_bytes) != cudaSuccess ||
        cudaMalloc(&d_inv_tail,   (size_t)n_groups_grid * 2u * sizeof(uint4)) != cudaSuccess ||
        cudaMalloc(&d_fb_scratch, (size_t)n_threads_grid * 3u * sizeof(Fe256)) != cudaSuccess ||
        cudaMalloc(&d_tbl,        sizeof(WhCudaTables)) != cudaSuccess ||
        cudaMalloc(&d_stats,      sizeof(WhCudaStats)) != cudaSuccess ||
        cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess ||
        cudaEventCreate(&ev0) != cudaSuccess ||
        cudaEventCreate(&ev1) != cudaSuccess) {
        fprintf(stderr, "[wormhole-cuda] Device allocation failed.\n");
        goto cleanup;
    }
    d_pts  = (uint4 *)d_arena;
    d_hot  = (uint2 *)(d_arena + pts_bytes);
    d_pref = (uint4 *)(d_arena + pts_bytes + hot_bytes);

    if (smem_slots > 0u) {
        const void *kfn = wh_get_slice_kernel_fn(layout, l2_mode, true);
        (void)cudaFuncSetAttribute(kfn, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        while (smem_slots > 0u) {
            dyn_smem_bytes = (size_t)smem_slots * bytes_per_slot;
            if (cudaFuncSetAttribute(kfn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)dyn_smem_bytes) == cudaSuccess) {
                break;
            }
            smem_slots--;
        }
        if (smem_slots == 0u) dyn_smem_bytes = 0u;
    }

    if (use_persist != 0u && max_persist_l2 > 0 && l2_mode >= 1u) {
        if (cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, (size_t)max_persist_l2) == cudaSuccess) {
            persist_set = true;
            void  *win_base = (l2_mode == 1u) ? (void *)d_hot : (void *)d_pts;
            size_t win_want = (l2_mode == 1u) ? (hot_bytes + pref_bytes) : arena_bytes;
            if (win_want > (size_t)max_persist_l2) win_want = (size_t)max_persist_l2;
            cudaStreamAttrValue attr;
            memset(&attr, 0, sizeof(attr));
            attr.accessPolicyWindow.base_ptr  = win_base;
            attr.accessPolicyWindow.num_bytes = win_want;
            attr.accessPolicyWindow.hitRatio  = 1.0f;
            attr.accessPolicyWindow.hitProp   = cudaAccessPropertyPersisting;
            attr.accessPolicyWindow.missProp  = (l2_mode == 1u)
                ? cudaAccessPropertyStreaming : cudaAccessPropertyNormal;
            if (cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr) == cudaSuccess) {
                persist_win_bytes = win_want;
            }
        }
    }

    if (cudaMemcpy(d_pts, h_pts, pts_bytes, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(d_hot, h_hot, (size_t)nw * sizeof(uint2), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(d_tbl, &h_tbl, sizeof(WhCudaTables), cudaMemcpyHostToDevice) != cudaSuccess) {
        fprintf(stderr, "[wormhole-cuda] Host->Device upload failed.\n");
        goto cleanup;
    }

    printf("=== BTCroo Puzzle #140 Wormhole Implicit-y + 32-Bit Limb-7 Solinas Sign-Oracle CUDA Benchmark (%us) ===\n",
           bench_seconds);
    printf("[wormhole-cuda] GPU: %s (sm_%u%u, %u SMs, L2=%.1fMiB, PCI %s) | m=%u b_th=%u smem_pref=%u (%.0fKiB) l2_mode=%u persist=%.1fMiB | walkers=%u (%.1f MiB)\n",
           sel->name, sel->compute_major, sel->compute_minor, sel->sm_count,
           (double)l2_bytes / (1024.0 * 1024.0), sel->pci_bus_id,
           layout, b_th, smem_slots, (double)dyn_smem_bytes / 1024.0,
           l2_mode, (double)persist_win_bytes / (1024.0 * 1024.0),
           nw, (double)((size_t)nw * 72u + ((b_th > smem_slots) ? ((size_t)n_groups_grid * (b_th - smem_slots) * 32u) : 0u)) / (1024.0 * 1024.0));
    fflush(stdout);

    if (cudaMemsetAsync(d_stats, 0, sizeof(WhCudaStats), stream) != cudaSuccess) goto cleanup;
    if (layout == 1u) {
        k_wormhole_init_prefix<512u, 1u><<<grid_blocks, 512u, 0, stream>>>(
            d_pts, d_hot, d_pref, d_inv_tail, d_tbl, n_threads_grid, b_th);
    } else if (layout == 2u) {
        k_wormhole_init_prefix<512u, 2u><<<grid_blocks, 512u, 0, stream>>>(
            d_pts, d_hot, d_pref, d_inv_tail, d_tbl, n_threads_grid, b_th);
    } else {
        k_wormhole_init_prefix<512u, 4u><<<grid_blocks, 512u, 0, stream>>>(
            d_pts, d_hot, d_pref, d_inv_tail, d_tbl, n_threads_grid, b_th);
    }
    wh_launch_slice(stream, layout, l2_mode, smem_slots, dyn_smem_bytes, grid_blocks,
                    d_pts, d_hot, d_pref, d_inv_tail, d_fb_scratch, d_tbl, d_stats,
                    n_threads_grid, b_th, n_batches);
    if (cudaStreamSynchronize(stream) != cudaSuccess) {
        fprintf(stderr, "[wormhole-cuda] Warmup kernel execution failed: %s\n",
                cudaGetErrorString(cudaGetLastError()));
        goto cleanup;
    }

    if (cudaMemsetAsync(d_stats, 0, sizeof(WhCudaStats), stream) != cudaSuccess ||
        cudaStreamSynchronize(stream) != cudaSuccess) goto cleanup;
    {
        auto wh_monotonic_seconds = []() -> double {
#ifdef _WIN32
            LARGE_INTEGER freq, now;
            QueryPerformanceFrequency(&freq);
            QueryPerformanceCounter(&now);
            return (freq.QuadPart > 0) ? ((double)now.QuadPart / (double)freq.QuadPart) : 0.0;
#else
            struct timespec ts;
            clock_gettime(CLOCK_MONOTONIC, &ts);
            return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
#endif
        };
        double t_start = wh_monotonic_seconds();
        double t_end   = t_start + (double)bench_seconds;
        double kern_ms_tot = 0.0;
        uint64_t slices = 0ULL;
        const uint32_t BURST = 4u;

        while (true) {
            double now = wh_monotonic_seconds();
            if (now >= t_end && slices > 0ULL) break;

            (void)cudaEventRecord(ev0, stream);
            for (uint32_t q = 0u; q < BURST; ++q) {
                wh_launch_slice(stream, layout, l2_mode, smem_slots, dyn_smem_bytes, grid_blocks,
                                d_pts, d_hot, d_pref, d_inv_tail, d_fb_scratch, d_tbl, d_stats,
                                n_threads_grid, b_th, n_batches);
            }
            (void)cudaEventRecord(ev1, stream);
            if (cudaEventSynchronize(ev1) != cudaSuccess) {
                fprintf(stderr, "[wormhole-cuda] Slice execution failed.\n");
                goto cleanup;
            }
            float ms = 0.0f;
            (void)cudaEventElapsedTime(&ms, ev0, ev1);
            kern_ms_tot += (double)ms;
            slices += BURST;
        }

        double wall_s = wh_monotonic_seconds() - t_start;
        double kern_s = kern_ms_tot * 1e-3;

        WhCudaStats h_st;
        memset(&h_st, 0, sizeof(h_st));
        if (cudaMemcpy(&h_st, d_stats, sizeof(WhCudaStats), cudaMemcpyDeviceToHost) != cudaSuccess) {
            fprintf(stderr, "[wormhole-cuda] Stats download failed.\n");
            goto cleanup;
        }

        /* Sampled verification directly from device slices (fast even at 33M+ walkers!) */
        uint32_t verified = 0u;
        bool     all_ok   = true;
        for (uint32_t blk = 0u; blk < grid_blocks && all_ok; ++blk) {
            for (uint32_t sample = 0u; sample < 8u; ++sample) {
                uint32_t tid   = (sample * 73u) % block_threads;
                uint32_t b     = (sample * 31u) % b_th;
                uint32_t idx   = b * n_threads_grid + blk * block_threads + tid;
                size_t   p_off = (((size_t)(idx >> 5u) << 7u) + (size_t)(idx & 31u));

                uint4 xlo, xhi, llo, lhi;
                uint2 hot2;
                if (cudaMemcpy(&xlo,  d_pts + p_off +  0u, sizeof(uint4), cudaMemcpyDeviceToHost) != cudaSuccess ||
                    cudaMemcpy(&xhi,  d_pts + p_off + 32u, sizeof(uint4), cudaMemcpyDeviceToHost) != cudaSuccess ||
                    cudaMemcpy(&llo,  d_pts + p_off + 64u, sizeof(uint4), cudaMemcpyDeviceToHost) != cudaSuccess ||
                    cudaMemcpy(&lhi,  d_pts + p_off + 96u, sizeof(uint4), cudaMemcpyDeviceToHost) != cudaSuccess ||
                    cudaMemcpy(&hot2, d_hot + idx,         sizeof(uint2), cudaMemcpyDeviceToHost) != cudaSuccess) {
                    all_ok = false;
                    break;
                }
                uint64_t pkd = (uint64_t)hot2.x | ((uint64_t)hot2.y << 32u);

                kng_fe256_t x_fe   = {{ xlo.x, xlo.y, xlo.z, xlo.w, xhi.x, xhi.y, xhi.z, xhi.w }};
                kng_fe256_t lam_fe = {{ llo.x, llo.y, llo.z, llo.w, lhi.x, lhi.y, lhi.z, lhi.w }};
                uint64_t    sc_u64 = (uint64_t)((int64_t)pkd >> 13);
                uint32_t    it     = (uint32_t)pkd & 0x1Fu;
                bool        eps_n  = (((uint32_t)pkd >> 10u) & 1u) != 0u;

                kng_fe256_t dx_prev, prod, u, y_exp;
                kng_fe_sub(&dx_prev, &x_fe, &h_jx[it]);
                kng_fe_mul(&prod, &lam_fe, &dx_prev);
                kng_fe_add(&u, &h_jy[it], &prod);
                kng_fe_neg(&y_exp, &u);
                if (eps_n) kng_fe_neg(&y_exp, &y_exp);

                int64_t  sv    = (int64_t)sc_u64;
                bool     neg_s = (sv < 0);
                uint64_t mag   = neg_s ? (uint64_t)(0ULL - (uint64_t)sv) : (uint64_t)sv;
                kng_fe256_t sk;
                kng_fe_zero(&sk);
                sk.d[0] = (uint32_t)mag;
                sk.d[1] = (uint32_t)(mag >> 32);
                kng_affine_t Q;
                kng_scalar_mul_u256(&Q, &sk, &G);
                if (neg_s) kng_fe_neg(&Q.y, &Q.y);

                if (!kng_fe_eq(&Q.x, &x_fe) || !kng_fe_eq(&Q.y, &y_exp)) {
                    fprintf(stderr,
                            "[wormhole-cuda] FAIL at blk=%u tid=%u b=%u idx=%u (it=%u eps_neg=%u)!\n",
                            blk, tid, b, idx, it, (unsigned)eps_n);
                    all_ok = false;
                    break;
                }
                verified++;
            }
        }

        if (!all_ok || h_st.steps == 0ULL) {
            fprintf(stderr, "[wormhole-cuda] FAIL: cryptographic implicit-y k*G invariant check failed!\n");
            goto cleanup;
        }

        double kern_gops = (kern_s > 0.0) ? ((double)h_st.steps / (kern_s * 1e9)) : 0.0;
        double wall_gops = (wall_s > 0.0) ? ((double)h_st.steps / (wall_s * 1e9)) : 0.0;
        double rig_gops  = kern_gops * 0.95;
        double sign_meq  = (h_st.sign_evals > 0ULL)
            ? (((double)h_st.sign_evals * 20.0 + (double)h_st.l2_evals * 12.0 + (double)h_st.fallbacks * 73.0)
               / (73.0 * (double)h_st.sign_evals))
            : 0.0;
        double avg_slice_ms = (slices > 0ULL) ? (kern_ms_tot / (double)slices) : 0.0;

        printf("[wormhole-cuda] PASS: %u/%u sampled GPU walkers across all %u blocks verified k*G==(x_t, y_t)!\n",
               verified, verified, grid_blocks);
        printf("[wormhole-cuda] Steps=%llu in %.3fs (kern %.3fs, %llu slices @ %.2f ms/slice <= 28ms TDR)\n",
               h_st.steps, wall_s, kern_s, (unsigned long long)slices, avg_slice_ms);
        printf("[wormhole-cuda] Throughput: kern=%.4f Gops/s | active_wall=%.4f Gops/s | rig_95pct=%.4f Gops/s\n",
               kern_gops, wall_gops, rig_gops);
        printf("[wormhole-cuda] Limb-7 Sign Oracle: sign_evals=%llu | L2_strip=%llu (%.4f%%) | fallbacks=%llu | sign_cost=%.5f M-equiv\n",
               h_st.sign_evals, h_st.l2_evals,
               (h_st.sign_evals > 0ULL) ? (100.0 * (double)h_st.l2_evals / (double)h_st.sign_evals) : 0.0,
               h_st.fallbacks, sign_meq);
        printf("[wormhole-cuda] Walk gates: 0-M_bounces=%llu (%.3f%%) | 1M_+J0_runs=%llu (%.3f%%)\n",
               h_st.bounces, 100.0 * (double)h_st.bounces / (double)h_st.steps,
               h_st.runs_j0, 100.0 * (double)h_st.runs_j0 / (double)h_st.steps);
        rc = 0;
    }

cleanup:
    if (stream && persist_win_bytes > 0u) {
        cudaStreamAttrValue attr;
        memset(&attr, 0, sizeof(attr));
        attr.accessPolicyWindow.num_bytes = 0u;
        (void)cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr);
    }
    if (ev0)    cudaEventDestroy(ev0);
    if (ev1)    cudaEventDestroy(ev1);
    if (stream) cudaStreamDestroy(stream);
    if (persist_set) (void)cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, 0u);
    if (d_stats)      cudaFree(d_stats);
    if (d_tbl)        cudaFree(d_tbl);
    if (d_fb_scratch) cudaFree(d_fb_scratch);
    if (d_inv_tail)   cudaFree(d_inv_tail);
    if (d_arena)      cudaFree(d_arena);
    free(h_hot);
    free(h_pts);
    return rc;
}
