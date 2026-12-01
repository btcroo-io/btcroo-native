#include "gpu_backend.h"
#include <cuda_runtime.h>
#include <ctype.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ============================================================================
 * Wave 38 Native NVIDIA CUDA Backend (`sm_75..sm_120`, RTX 2070..RTX 5090)
 *
 * Key Architectural Invariants:
 *   1. ZERO `"=&r"` PTX constraints — uses CUDA 12.0+ scoped virtual registers
 *      (`{ .reg .u32 ...; }`) so nvcc V12.0..V12.8 compiles with 0 warnings!
 *   2. Production `k_shift = 0` with exact 128-bit signed `delta_L` (ZERO coset
 *      saturation per Wave 37 Section 3.4!).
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

#define CUDA_BLOCK_THREADS  512u
#define CUDA_NUM_WARPS      16u
#define CUDA_B_TH           32u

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

struct CudaWalkParams {
    uint32_t num_walkers;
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
    uint32_t k_br_mask;
    uint64_t batch_base;
    uint64_t max_trail_ticks;
};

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
    return (a.d[0] | a.d[1] | a.d[2] | a.d[3] |
            a.d[4] | a.d[5] | a.d[6] | a.d[7]) == 0u;
}

/* Branchless canonical normalization: reduces a in [0, 2^256-1] mod p into [0, p-1] */
__device__ __forceinline__ Fe256 fe_norm_dev(const Fe256 &a) {
    Fe256 r;
    asm volatile(
        "{\n\t"
        ".reg .u32 _t0, _t1, _t2, _t3, _t4, _t5, _t6, _t7, _c;\n\t"
        ".reg .pred _p;\n\t"
        "add.cc.u32  _t0, %8,  0x3d1;\n\t"
        "addc.cc.u32 _t1, %9,  1;\n\t"
        "addc.cc.u32 _t2, %10, 0;\n\t"
        "addc.cc.u32 _t3, %11, 0;\n\t"
        "addc.cc.u32 _t4, %12, 0;\n\t"
        "addc.cc.u32 _t5, %13, 0;\n\t"
        "addc.cc.u32 _t6, %14, 0;\n\t"
        "addc.cc.u32 _t7, %15, 0;\n\t"
        "addc.u32    _c,  0,   0;\n\t"
        "setp.ne.u32 _p, _c, 0;\n\t"
        "selp.u32 %0, _t0, %8,  _p;\n\t"
        "selp.u32 %1, _t1, %9,  _p;\n\t"
        "selp.u32 %2, _t2, %10, _p;\n\t"
        "selp.u32 %3, _t3, %11, _p;\n\t"
        "selp.u32 %4, _t4, %12, _p;\n\t"
        "selp.u32 %5, _t5, %13, _p;\n\t"
        "selp.u32 %6, _t6, %14, _p;\n\t"
        "selp.u32 %7, _t7, %15, _p;\n\t"
        "}\n\t"
        : "=r"(r.d[0]), "=r"(r.d[1]), "=r"(r.d[2]), "=r"(r.d[3]),
          "=r"(r.d[4]), "=r"(r.d[5]), "=r"(r.d[6]), "=r"(r.d[7])
        : "r"(a.d[0]), "r"(a.d[1]), "r"(a.d[2]), "r"(a.d[3]),
          "r"(a.d[4]), "r"(a.d[5]), "r"(a.d[6]), "r"(a.d[7])
    );
    return r;
}

__device__ __forceinline__ Fe256 fe_add_dev(const Fe256 &a, const Fe256 &b) {
    Fe256 r;
    asm volatile(
        "{\n\t"
        ".reg .u32 _t0, _t1, _t2, _t3, _t4, _t5, _t6, _t7, _c;\n\t"
        ".reg .u32 _s0, _s1, _s2, _s3, _s4, _s5, _s6, _s7;\n\t"
        ".reg .pred _p;\n\t"
        "add.cc.u32  _t0, %8,  %16;\n\t"
        "addc.cc.u32 _t1, %9,  %17;\n\t"
        "addc.cc.u32 _t2, %10, %18;\n\t"
        "addc.cc.u32 _t3, %11, %19;\n\t"
        "addc.cc.u32 _t4, %12, %20;\n\t"
        "addc.cc.u32 _t5, %13, %21;\n\t"
        "addc.cc.u32 _t6, %14, %22;\n\t"
        "addc.cc.u32 _t7, %15, %23;\n\t"
        "addc.u32    _c,  0,   0;\n\t"
        "setp.ne.u32 _p, _c, 0;\n\t"
        "add.cc.u32  _s0, _t0, 0x3d1;\n\t"
        "addc.cc.u32 _s1, _t1, 1;\n\t"
        "addc.cc.u32 _s2, _t2, 0;\n\t"
        "addc.cc.u32 _s3, _t3, 0;\n\t"
        "addc.cc.u32 _s4, _t4, 0;\n\t"
        "addc.cc.u32 _s5, _t5, 0;\n\t"
        "addc.cc.u32 _s6, _t6, 0;\n\t"
        "addc.u32    _s7, _t7, 0;\n\t"
        "selp.u32 %0, _s0, _t0, _p;\n\t"
        "selp.u32 %1, _s1, _t1, _p;\n\t"
        "selp.u32 %2, _s2, _t2, _p;\n\t"
        "selp.u32 %3, _s3, _t3, _p;\n\t"
        "selp.u32 %4, _s4, _t4, _p;\n\t"
        "selp.u32 %5, _s5, _t5, _p;\n\t"
        "selp.u32 %6, _s6, _t6, _p;\n\t"
        "selp.u32 %7, _s7, _t7, _p;\n\t"
        "}\n\t"
        : "=r"(r.d[0]), "=r"(r.d[1]), "=r"(r.d[2]), "=r"(r.d[3]),
          "=r"(r.d[4]), "=r"(r.d[5]), "=r"(r.d[6]), "=r"(r.d[7])
        : "r"(a.d[0]), "r"(a.d[1]), "r"(a.d[2]), "r"(a.d[3]),
          "r"(a.d[4]), "r"(a.d[5]), "r"(a.d[6]), "r"(a.d[7]),
          "r"(b.d[0]), "r"(b.d[1]), "r"(b.d[2]), "r"(b.d[3]),
          "r"(b.d[4]), "r"(b.d[5]), "r"(b.d[6]), "r"(b.d[7])
    );
    return fe_norm_dev(r);
}

__device__ __forceinline__ Fe256 fe_sub_dev(const Fe256 &a, const Fe256 &b) {
    Fe256 r;
    asm volatile(
        "{\n\t"
        ".reg .u32 _t0, _t1, _t2, _t3, _t4, _t5, _t6, _t7, _brw;\n\t"
        ".reg .u32 _s0, _s1, _s2, _s3, _s4, _s5, _s6, _s7;\n\t"
        ".reg .pred _p;\n\t"
        "sub.cc.u32  _t0, %8,  %16;\n\t"
        "subc.cc.u32 _t1, %9,  %17;\n\t"
        "subc.cc.u32 _t2, %10, %18;\n\t"
        "subc.cc.u32 _t3, %11, %19;\n\t"
        "subc.cc.u32 _t4, %12, %20;\n\t"
        "subc.cc.u32 _t5, %13, %21;\n\t"
        "subc.cc.u32 _t6, %14, %22;\n\t"
        "subc.cc.u32 _t7, %15, %23;\n\t"
        "subc.u32    _brw, 0,  0;\n\t"
        "setp.ne.u32 _p, _brw, 0;\n\t"
        "sub.cc.u32  _s0, _t0, 0x3d1;\n\t"
        "subc.cc.u32 _s1, _t1, 1;\n\t"
        "subc.cc.u32 _s2, _t2, 0;\n\t"
        "subc.cc.u32 _s3, _t3, 0;\n\t"
        "subc.cc.u32 _s4, _t4, 0;\n\t"
        "subc.cc.u32 _s5, _t5, 0;\n\t"
        "subc.cc.u32 _s6, _t6, 0;\n\t"
        "subc.u32    _s7, _t7, 0;\n\t"
        "selp.u32 %0, _s0, _t0, _p;\n\t"
        "selp.u32 %1, _s1, _t1, _p;\n\t"
        "selp.u32 %2, _s2, _t2, _p;\n\t"
        "selp.u32 %3, _s3, _t3, _p;\n\t"
        "selp.u32 %4, _s4, _t4, _p;\n\t"
        "selp.u32 %5, _s5, _t5, _p;\n\t"
        "selp.u32 %6, _s6, _t6, _p;\n\t"
        "selp.u32 %7, _s7, _t7, _p;\n\t"
        "}\n\t"
        : "=r"(r.d[0]), "=r"(r.d[1]), "=r"(r.d[2]), "=r"(r.d[3]),
          "=r"(r.d[4]), "=r"(r.d[5]), "=r"(r.d[6]), "=r"(r.d[7])
        : "r"(a.d[0]), "r"(a.d[1]), "r"(a.d[2]), "r"(a.d[3]),
          "r"(a.d[4]), "r"(a.d[5]), "r"(a.d[6]), "r"(a.d[7]),
          "r"(b.d[0]), "r"(b.d[1]), "r"(b.d[2]), "r"(b.d[3]),
          "r"(b.d[4]), "r"(b.d[5]), "r"(b.d[6]), "r"(b.d[7])
    );
    return fe_norm_dev(r);
}

__device__ __forceinline__ Fe256 fe_neg_dev(const Fe256 &a) {
    if (fe_is_zero_dev(a)) return fe_zero_dev();
    Fe256 r;
    asm volatile(
        "{\n\t"
        ".reg .u32 _t0, _t1, _t2, _t3, _t4, _t5, _t6, _t7;\n\t"
        "sub.cc.u32  _t0, 0xfffffc2f, %8;\n\t"
        "subc.cc.u32 _t1, 0xfffffffe, %9;\n\t"
        "subc.cc.u32 _t2, 0xffffffff, %10;\n\t"
        "subc.cc.u32 _t3, 0xffffffff, %11;\n\t"
        "subc.cc.u32 _t4, 0xffffffff, %12;\n\t"
        "subc.cc.u32 _t5, 0xffffffff, %13;\n\t"
        "subc.cc.u32 _t6, 0xffffffff, %14;\n\t"
        "subc.u32    _t7, 0xffffffff, %15;\n\t"
        "mov.u32 %0, _t0; mov.u32 %1, _t1;\n\t"
        "mov.u32 %2, _t2; mov.u32 %3, _t3;\n\t"
        "mov.u32 %4, _t4; mov.u32 %5, _t5;\n\t"
        "mov.u32 %6, _t6; mov.u32 %7, _t7;\n\t"
        "}\n\t"
        : "=r"(r.d[0]), "=r"(r.d[1]), "=r"(r.d[2]), "=r"(r.d[3]),
          "=r"(r.d[4]), "=r"(r.d[5]), "=r"(r.d[6]), "=r"(r.d[7])
        : "r"(a.d[0]), "r"(a.d[1]), "r"(a.d[2]), "r"(a.d[3]),
          "r"(a.d[4]), "r"(a.d[5]), "r"(a.d[6]), "r"(a.d[7])
    );
    return r;
}

/* Exact 512 -> 256 secp256k1 reduction: lo + hi*(2^32 + 977) mod p */
__device__ __forceinline__ Fe256 fe_reduce_512_dev(const uint32_t lo[8], const uint32_t hi[8]) {
    uint32_t t0, t1, t2, t3, t4, t5, t6, t7;
    uint32_t c_lo, c_hi;

    /* Pass 1: t[0..7] + carry = lo[0..7] + hi[0..7] * 977 */
    asm volatile(
        "{\n\t"
        ".reg .u32 _r0, _r1, _r2, _r3, _r4, _r5, _r6, _r7, _c1, _c2;\n\t"
        "mad.lo.cc.u32  _r0, %18, 977, %10;\n\t"
        "madc.lo.cc.u32 _r1, %19, 977, %11;\n\t"
        "madc.lo.cc.u32 _r2, %20, 977, %12;\n\t"
        "madc.lo.cc.u32 _r3, %21, 977, %13;\n\t"
        "madc.lo.cc.u32 _r4, %22, 977, %14;\n\t"
        "madc.lo.cc.u32 _r5, %23, 977, %15;\n\t"
        "madc.lo.cc.u32 _r6, %24, 977, %16;\n\t"
        "madc.lo.cc.u32 _r7, %25, 977, %17;\n\t"
        "addc.u32       _c1, 0, 0;\n\t"
        "mad.hi.cc.u32  _r1, %18, 977, _r1;\n\t"
        "madc.hi.cc.u32 _r2, %19, 977, _r2;\n\t"
        "madc.hi.cc.u32 _r3, %20, 977, _r3;\n\t"
        "madc.hi.cc.u32 _r4, %21, 977, _r4;\n\t"
        "madc.hi.cc.u32 _r5, %22, 977, _r5;\n\t"
        "madc.hi.cc.u32 _r6, %23, 977, _r6;\n\t"
        "madc.hi.cc.u32 _r7, %24, 977, _r7;\n\t"
        "madc.hi.u32    _c1, %25, 977, _c1;\n\t"
        /* Add (hi << 32): hi[0..6] into _r1.._r7, hi[7] into _c1 (producing 64-bit _c2:_c1) */
        "add.cc.u32     _r1, _r1, %18;\n\t"
        "addc.cc.u32    _r2, _r2, %19;\n\t"
        "addc.cc.u32    _r3, _r3, %20;\n\t"
        "addc.cc.u32    _r4, _r4, %21;\n\t"
        "addc.cc.u32    _r5, _r5, %22;\n\t"
        "addc.cc.u32    _r6, _r6, %23;\n\t"
        "addc.cc.u32    _r7, _r7, %24;\n\t"
        "addc.cc.u32    _c1, _c1, %25;\n\t"
        "addc.u32       _c2, 0, 0;\n\t"
        "mov.u32 %0, _r0; mov.u32 %1, _r1; mov.u32 %2, _r2; mov.u32 %3, _r3;\n\t"
        "mov.u32 %4, _r4; mov.u32 %5, _r5; mov.u32 %6, _r6; mov.u32 %7, _r7;\n\t"
        "mov.u32 %8, _c1; mov.u32 %9, _c2;\n\t"
        "}\n\t"
        : "=r"(t0), "=r"(t1), "=r"(t2), "=r"(t3),
          "=r"(t4), "=r"(t5), "=r"(t6), "=r"(t7),
          "=r"(c_lo), "=r"(c_hi)
        : "r"(lo[0]), "r"(lo[1]), "r"(lo[2]), "r"(lo[3]),
          "r"(lo[4]), "r"(lo[5]), "r"(lo[6]), "r"(lo[7]),
          "r"(hi[0]), "r"(hi[1]), "r"(hi[2]), "r"(hi[3]),
          "r"(hi[4]), "r"(hi[5]), "r"(hi[6]), "r"(hi[7])
    );

    /* Pass 2: Fold 64-bit carry (c_hi:c_lo) * (2^32 + 977) into t0..t7 */
    uint64_t carry_top = ((uint64_t)c_hi << 32) | (uint64_t)c_lo;
    uint64_t c977 = carry_top * 977ULL;
    uint32_t f0 = (uint32_t)c977;
    uint32_t f1 = (uint32_t)(c977 >> 32);

    Fe256 r;
    asm volatile(
        "{\n\t"
        ".reg .u32 _r0, _r1, _r2, _r3, _r4, _r5, _r6, _r7, _ov;\n\t"
        ".reg .u32 _s0, _s1, _s2, _s3, _s4, _s5, _s6, _s7;\n\t"
        ".reg .pred _p;\n\t"
        "add.cc.u32  _r0, %8,  %16;\n\t"
        "addc.cc.u32 _r1, %9,  %17;\n\t"
        "addc.cc.u32 _r2, %10, 0;\n\t"
        "addc.cc.u32 _r3, %11, 0;\n\t"
        "addc.cc.u32 _r4, %12, 0;\n\t"
        "addc.cc.u32 _r5, %13, 0;\n\t"
        "addc.cc.u32 _r6, %14, 0;\n\t"
        "addc.cc.u32 _r7, %15, 0;\n\t"
        "addc.u32    _ov, 0,   0;\n\t"
        "add.cc.u32  _r1, _r1, %18;\n\t"
        "addc.cc.u32 _r2, _r2, %19;\n\t"
        "addc.cc.u32 _r3, _r3, 0;\n\t"
        "addc.cc.u32 _r4, _r4, 0;\n\t"
        "addc.cc.u32 _r5, _r5, 0;\n\t"
        "addc.cc.u32 _r6, _r6, 0;\n\t"
        "addc.cc.u32 _r7, _r7, 0;\n\t"
        "addc.u32    _ov, _ov, 0;\n\t"
        "setp.ne.u32 _p, _ov, 0;\n\t"
        "add.cc.u32  _s0, _r0, 0x3d1;\n\t"
        "addc.cc.u32 _s1, _r1, 1;\n\t"
        "addc.cc.u32 _s2, _r2, 0;\n\t"
        "addc.cc.u32 _s3, _r3, 0;\n\t"
        "addc.cc.u32 _s4, _r4, 0;\n\t"
        "addc.cc.u32 _s5, _r5, 0;\n\t"
        "addc.cc.u32 _s6, _r6, 0;\n\t"
        "addc.u32    _s7, _r7, 0;\n\t"
        "selp.u32 %0, _s0, _r0, _p;\n\t"
        "selp.u32 %1, _s1, _r1, _p;\n\t"
        "selp.u32 %2, _s2, _r2, _p;\n\t"
        "selp.u32 %3, _s3, _r3, _p;\n\t"
        "selp.u32 %4, _s4, _r4, _p;\n\t"
        "selp.u32 %5, _s5, _r5, _p;\n\t"
        "selp.u32 %6, _s6, _r6, _p;\n\t"
        "selp.u32 %7, _s7, _r7, _p;\n\t"
        "}\n\t"
        : "=r"(r.d[0]), "=r"(r.d[1]), "=r"(r.d[2]), "=r"(r.d[3]),
          "=r"(r.d[4]), "=r"(r.d[5]), "=r"(r.d[6]), "=r"(r.d[7])
        : "r"(t0), "r"(t1), "r"(t2), "r"(t3),
          "r"(t4), "r"(t5), "r"(t6), "r"(t7),
          "r"(f0), "r"(f1), "r"(c_lo), "r"(c_hi)
    );
    return fe_norm_dev(r);
}

/* One 8x1 multiply-accumulate row: acc[0..8] += a[0..7] * bi (scoped PTX, zero "=&r") */
__device__ __forceinline__ void mul_row_add(
    uint32_t &p0, uint32_t &p1, uint32_t &p2, uint32_t &p3,
    uint32_t &p4, uint32_t &p5, uint32_t &p6, uint32_t &p7, uint32_t &p8,
    const Fe256 &a, uint32_t bi
) {
    asm volatile(
        "{\n\t"
        ".reg .u32 _r0, _r1, _r2, _r3, _r4, _r5, _r6, _r7, _r8;\n\t"
        "mad.lo.cc.u32  _r0, %18, %26, %9;\n\t"
        "madc.lo.cc.u32 _r1, %19, %26, %10;\n\t"
        "madc.lo.cc.u32 _r2, %20, %26, %11;\n\t"
        "madc.lo.cc.u32 _r3, %21, %26, %12;\n\t"
        "madc.lo.cc.u32 _r4, %22, %26, %13;\n\t"
        "madc.lo.cc.u32 _r5, %23, %26, %14;\n\t"
        "madc.lo.cc.u32 _r6, %24, %26, %15;\n\t"
        "madc.lo.cc.u32 _r7, %25, %26, %16;\n\t"
        "addc.u32       _r8, %17, 0;\n\t"
        "mad.hi.cc.u32  _r1, %18, %26, _r1;\n\t"
        "madc.hi.cc.u32 _r2, %19, %26, _r2;\n\t"
        "madc.hi.cc.u32 _r3, %20, %26, _r3;\n\t"
        "madc.hi.cc.u32 _r4, %21, %26, _r4;\n\t"
        "madc.hi.cc.u32 _r5, %22, %26, _r5;\n\t"
        "madc.hi.cc.u32 _r6, %23, %26, _r6;\n\t"
        "madc.hi.cc.u32 _r7, %24, %26, _r7;\n\t"
        "madc.hi.u32    _r8, %25, %26, _r8;\n\t"
        "mov.u32 %0, _r0; mov.u32 %1, _r1; mov.u32 %2, _r2; mov.u32 %3, _r3;\n\t"
        "mov.u32 %4, _r4; mov.u32 %5, _r5; mov.u32 %6, _r6; mov.u32 %7, _r7;\n\t"
        "mov.u32 %8, _r8;\n\t"
        "}\n\t"
        : "=r"(p0), "=r"(p1), "=r"(p2), "=r"(p3),
          "=r"(p4), "=r"(p5), "=r"(p6), "=r"(p7), "=r"(p8)
        : "r"(p0), "r"(p1), "r"(p2), "r"(p3),
          "r"(p4), "r"(p5), "r"(p6), "r"(p7), "r"(p8),
          "r"(a.d[0]), "r"(a.d[1]), "r"(a.d[2]), "r"(a.d[3]),
          "r"(a.d[4]), "r"(a.d[5]), "r"(a.d[6]), "r"(a.d[7]),
          "r"(bi)
    );
}

__device__ __forceinline__ Fe256 fe_mul_dev(const Fe256 &a, const Fe256 &b) {
    uint32_t lo[8], hi[8];
    uint32_t p0 = 0, p1 = 0, p2 = 0, p3 = 0, p4 = 0, p5 = 0, p6 = 0, p7 = 0, p8 = 0;

    mul_row_add(p0, p1, p2, p3, p4, p5, p6, p7, p8, a, b.d[0]); lo[0] = p0; p0 = 0;
    mul_row_add(p1, p2, p3, p4, p5, p6, p7, p8, p0, a, b.d[1]); lo[1] = p1; p1 = 0;
    mul_row_add(p2, p3, p4, p5, p6, p7, p8, p0, p1, a, b.d[2]); lo[2] = p2; p2 = 0;
    mul_row_add(p3, p4, p5, p6, p7, p8, p0, p1, p2, a, b.d[3]); lo[3] = p3; p3 = 0;
    mul_row_add(p4, p5, p6, p7, p8, p0, p1, p2, p3, a, b.d[4]); lo[4] = p4; p4 = 0;
    mul_row_add(p5, p6, p7, p8, p0, p1, p2, p3, p4, a, b.d[5]); lo[5] = p5; p5 = 0;
    mul_row_add(p6, p7, p8, p0, p1, p2, p3, p4, p5, a, b.d[6]); lo[6] = p6; p6 = 0;
    mul_row_add(p7, p8, p0, p1, p2, p3, p4, p5, p6, a, b.d[7]); lo[7] = p7;

    hi[0] = p8; hi[1] = p0; hi[2] = p1; hi[3] = p2;
    hi[4] = p3; hi[5] = p4; hi[6] = p5; hi[7] = p6;
    return fe_reduce_512_dev(lo, hi);
}

__device__ __forceinline__ Fe256 fe_sqr_dev(const Fe256 &a) {
    return fe_mul_dev(a, a);
}

__device__ __noinline__ Fe256 fe_inv_fermat_dev(const Fe256 &a) {
    if (fe_is_zero_dev(a)) return fe_zero_dev();
    Fe256 x2, x3, x6, x9, x11, x22, x44, x88, x176, x220, x223, t;

    x2  = fe_mul_dev(fe_sqr_dev(a), a);
    x3  = fe_mul_dev(fe_sqr_dev(x2), a);

    t = x3; for (int i = 0; i < 3; ++i) t = fe_sqr_dev(t);
    x6 = fe_mul_dev(t, x3);

    t = x6; for (int i = 0; i < 3; ++i) t = fe_sqr_dev(t);
    x9 = fe_mul_dev(t, x3);

    t = x9; for (int i = 0; i < 2; ++i) t = fe_sqr_dev(t);
    x11 = fe_mul_dev(t, x2);

    t = x11; for (int i = 0; i < 11; ++i) t = fe_sqr_dev(t);
    x22 = fe_mul_dev(t, x11);

    t = x22; for (int i = 0; i < 22; ++i) t = fe_sqr_dev(t);
    x44 = fe_mul_dev(t, x22);

    t = x44; for (int i = 0; i < 44; ++i) t = fe_sqr_dev(t);
    x88 = fe_mul_dev(t, x44);

    t = x88; for (int i = 0; i < 88; ++i) t = fe_sqr_dev(t);
    x176 = fe_mul_dev(t, x88);

    t = x176; for (int i = 0; i < 44; ++i) t = fe_sqr_dev(t);
    x220 = fe_mul_dev(t, x44);

    t = x220; for (int i = 0; i < 3; ++i) t = fe_sqr_dev(t);
    x223 = fe_mul_dev(t, x3);

    t = x223; for (int i = 0; i < 23; ++i) t = fe_sqr_dev(t);
    t = fe_mul_dev(t, x22);
    for (int i = 0; i < 5; ++i) t = fe_sqr_dev(t);
    t = fe_mul_dev(t, a);
    for (int i = 0; i < 3; ++i) t = fe_sqr_dev(t);
    t = fe_mul_dev(t, x2);
    for (int i = 0; i < 2; ++i) t = fe_sqr_dev(t);
    return fe_mul_dev(t, a);
}

/* ==================== Warp Butterfly + 1-Root Block Batch Inversion ==================== */

__device__ __forceinline__ Fe256 fe_shfl_xor(const Fe256 &v, int mask) {
    Fe256 r;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        r.d[i] = __shfl_xor_sync(0xFFFFFFFFu, v.d[i], mask);
    }
    return r;
}

__device__ __forceinline__ Fe256 block_batch_inv(
    const Fe256 &val,
    Fe256 s_warp_roots[CUDA_NUM_WARPS]
) {
    const uint32_t tid     = threadIdx.x;
    const uint32_t lane    = tid & 31u;
    const uint32_t warp_id = tid >> 5u;

    /* 5-stage symmetric __shfl_xor_sync butterfly across 32 warp lanes */
    Fe256 cur       = val;
    Fe256 excl_warp = fe_one_dev();
    #pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        Fe256 peer = fe_shfl_xor(cur, mask);
        excl_warp  = fe_mul_dev(excl_warp, peer);
        cur        = fe_mul_dev(cur, peer);
    }

    if (lane == 0u) {
        s_warp_roots[warp_id] = cur;
    }
    __syncthreads();

    /* Warp 0 performs 4-stage parallel butterfly + 1-root inversion over 16 warp roots (0 B stack!) */
    if (warp_id == 0u) {
        Fe256 wcur  = (lane < CUDA_NUM_WARPS) ? s_warp_roots[lane] : fe_one_dev();
        Fe256 wexcl = fe_one_dev();
        #pragma unroll
        for (int mask = 1; mask <= 8; mask <<= 1) {
            Fe256 peer = fe_shfl_xor(wcur, mask);
            wexcl      = fe_mul_dev(wexcl, peer);
            wcur       = fe_mul_dev(wcur, peer);
        }
        Fe256 inv_tot = (lane == 0u) ? fe_inv_fermat_dev(wcur) : fe_zero_dev();
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            inv_tot.d[i] = __shfl_sync(0xFFFFFFFFu, inv_tot.d[i], 0);
        }
        if (lane < CUDA_NUM_WARPS) {
            s_warp_roots[lane] = fe_mul_dev(inv_tot, wexcl);
        }
    }
    __syncthreads();

    return fe_mul_dev(s_warp_roots[warp_id], excl_warp);
}

/* ==================== Coalesced Streaming SoA Memory Helpers ==================== */

__device__ __forceinline__ Fe256 load_pts(const uint4 *__restrict__ w_pts, uint32_t base, uint32_t stride, uint32_t idx) {
    uint4 lo = __ldcs(&w_pts[(size_t)base * stride + idx]);
    uint4 hi = __ldcs(&w_pts[(size_t)(base + 1u) * stride + idx]);
    Fe256 r;
    r.d[0] = lo.x; r.d[1] = lo.y; r.d[2] = lo.z; r.d[3] = lo.w;
    r.d[4] = hi.x; r.d[5] = hi.y; r.d[6] = hi.z; r.d[7] = hi.w;
    return r;
}

__device__ __forceinline__ void store_pts(uint4 *__restrict__ w_pts, uint32_t base, uint32_t stride, uint32_t idx, const Fe256 &v) {
    __stcs(&w_pts[(size_t)base * stride + idx],        make_uint4(v.d[0], v.d[1], v.d[2], v.d[3]));
    __stcs(&w_pts[(size_t)(base + 1u) * stride + idx], make_uint4(v.d[4], v.d[5], v.d[6], v.d[7]));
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
    for (int i = 5; i >= 0; --i) {
        if (a.w[i] < b.w[i]) return -1;
        if (a.w[i] > b.w[i]) return 1;
    }
    return 0;
}

__device__ __forceinline__ S192 s192_udiv_u32_dev(const S192 &a, uint32_t d) {
    S192 q = s192_zero_dev();
    uint64_t rem = 0;
    for (int i = 5; i >= 0; --i) {
        uint64_t cur = (rem << 32) | (uint64_t)a.w[i];
        q.w[i] = (uint32_t)(cur / d);
        rem = cur % d;
    }
    return q;
}

__device__ __forceinline__ uint32_t s192_umod_u32_dev(const S192 &a, uint32_t d) {
    uint64_t rem = 0;
    for (int i = 5; i >= 0; --i) {
        uint64_t cur = (rem << 32) | (uint64_t)a.w[i];
        rem = cur % d;
    }
    return (uint32_t)rem;
}

__device__ __forceinline__ S192 s192_mask_below_dev(const S192 &cand, const S192 &bound) {
    S192 r = s192_zero_dev();
    int top = -1;
    for (int i = 5; i >= 0; --i) {
        if (bound.w[i] != 0u) { top = i; break; }
    }
    if (top < 0) return r;
    for (int i = 0; i < top; ++i) r.w[i] = cand.w[i];
    uint32_t lz = __clz(bound.w[top]);
    uint32_t mask = (lz == 0u) ? 0xFFFFFFFFu : ((1u << (32u - lz)) - 1u);
    r.w[top] = cand.w[top] & mask;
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

/* ==================== Jacobian Double & Mixed-Add (Spawn Only) ==================== */

__device__ __noinline__ JacPt jac_double_dev(const JacPt &p) {
    if (p.inf || fe_is_zero_dev(p.y)) {
        JacPt r = { fe_zero_dev(), fe_zero_dev(), fe_one_dev(), 1u };
        return r;
    }
    Fe256 xx = fe_sqr_dev(p.x);
    Fe256 yy = fe_sqr_dev(p.y);
    Fe256 yyyy = fe_sqr_dev(yy);
    Fe256 t = fe_mul_dev(p.x, yy);
    Fe256 s = fe_add_dev(t, t); s = fe_add_dev(s, s);
    Fe256 m = fe_add_dev(xx, xx); m = fe_add_dev(m, xx);
    Fe256 rx = fe_sub_dev(fe_sub_dev(fe_sqr_dev(m), s), s);
    Fe256 e8 = fe_add_dev(yyyy, yyyy); e8 = fe_add_dev(e8, e8); e8 = fe_add_dev(e8, e8);
    Fe256 ry = fe_sub_dev(fe_mul_dev(m, fe_sub_dev(s, rx)), e8);
    Fe256 yz = fe_mul_dev(p.y, p.z);
    Fe256 rz = fe_add_dev(yz, yz);
    JacPt r = { rx, ry, rz, 0u };
    return r;
}

__device__ __noinline__ JacPt jac_madd_dev(const JacPt &p, const Fe256 &qx, const Fe256 &qy) {
    if (p.inf) {
        JacPt r = { qx, qy, fe_one_dev(), 0u };
        return r;
    }
    Fe256 z1z1 = fe_sqr_dev(p.z);
    Fe256 u2 = fe_mul_dev(qx, z1z1);
    Fe256 s2 = fe_mul_dev(fe_mul_dev(qy, p.z), z1z1);
    Fe256 h = fe_sub_dev(u2, p.x);
    Fe256 rr = fe_sub_dev(s2, p.y);
    if (fe_is_zero_dev(h)) {
        if (fe_is_zero_dev(rr)) return jac_double_dev(p);
        JacPt r = { fe_zero_dev(), fe_zero_dev(), fe_one_dev(), 1u };
        return r;
    }
    Fe256 hh = fe_sqr_dev(h);
    Fe256 hhh = fe_mul_dev(h, hh);
    Fe256 v = fe_mul_dev(p.x, hh);
    Fe256 rx = fe_sub_dev(fe_sub_dev(fe_sub_dev(fe_sqr_dev(rr), hhh), v), v);
    Fe256 ry = fe_sub_dev(fe_mul_dev(rr, fe_sub_dev(v, rx)), fe_mul_dev(p.y, hhh));
    Fe256 rz = fe_mul_dev(p.z, h);
    JacPt r = { rx, ry, rz, 0u };
    return r;
}

__device__ __noinline__ void spawn_walker_dev(
    uint32_t idx,
    const CudaWalkParams &params,
    const uint32_t *__restrict__ lut,
    const uint32_t *__restrict__ sched,
    uint4 *__restrict__ w_pts,
    uint32_t *__restrict__ w_meta,
    kng_output_ring_t *__restrict__ dp_out
) {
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
    for (uint32_t attempt = 0; attempt < 2u; ++attempt) {
        JacPt jp = { fe_zero_dev(), fe_zero_dev(), fe_one_dev(), 1u };
        if (ia > 0u) {
            jp.x = load_lut_fe(lut, 12160u + (size_t)ia * 8u);
            jp.y = load_lut_fe(lut, 12288u + (size_t)ia * 8u);
            jp.z = fe_one_dev();
            jp.inf = 0u;
        }
        bool neg_u = s192_is_neg_dev(U);
        S192 au = neg_u ? s192_neg_dev(U) : U;
        for (uint32_t w = 0; w < 6u; ++w) {
            uint32_t word = au.w[w];
            for (uint32_t b_off = 0; b_off < 4u; ++b_off) {
                uint32_t nib = (word >> (b_off * 8u)) & 0xFFu;
                if (nib != 0u) {
                    size_t gidx = (size_t)(w * 4u + b_off) * 256u + (size_t)nib;
                    Fe256 gx = load_lut_fe(lut, 12416u + gidx * 8u);
                    Fe256 gy = load_lut_fe(lut, 61568u + gidx * 8u);
                    if (neg_u) gy = fe_neg_dev(gy);
                    jp = jac_madd_dev(jp, gx, gy);
                    loc_seed++;
                }
            }
        }
        if (!jp.inf && !fe_is_zero_dev(jp.z)) {
            store_pts(w_pts, KNG_PTS_WX, stride, idx, jp.x);
            store_pts(w_pts, KNG_PTS_WY, stride, idx, jp.y);
            store_pts(w_pts, KNG_PTS_WZ, stride, idx, jp.z);
            break;
        }
        U = s192_add_dev(U, s192_from_u32_dev(L));
    }

    if (loc_seed != 0u) atomicAdd(&dp_out->seed_steps, loc_seed);
    store_meta_s192(w_meta, KNG_META_S0_0, stride, idx, U);
    store_meta_u128(w_meta, KNG_META_DL0, stride, idx, u128_zero_dev());
    w_meta[(size_t)KNG_META_FLAGS * stride + idx]  = kng_pack_flags(KNG_MODE_DEAD, 0u, 0u, a_cur, 0u, 1u);
    w_meta[(size_t)KNG_META_RNG_LO * stride + idx] = rlo;
    w_meta[(size_t)KNG_META_RNG_HI * stride + idx] = rhi;
}

/* ==================== Pass 1: Separate Spawn & Project Kernel ==================== */

__global__ __launch_bounds__(CUDA_BLOCK_THREADS, 1)
void k_spawn_and_project(
    CudaWalkParams params,
    const uint32_t *__restrict__ lut,
    const uint32_t *__restrict__ sched,
    uint4 *__restrict__ w_pts,
    uint32_t *__restrict__ w_meta,
    kng_output_ring_t *__restrict__ dp_out
) {
    __shared__ Fe256 s_warp_roots[CUDA_NUM_WARPS];
    __shared__ uint32_t s_any_need;

    const uint32_t tid            = threadIdx.x;
    const uint32_t stride         = params.num_walkers;
    const uint32_t n_threads_grid = (stride + CUDA_B_TH - 1u) / CUDA_B_TH;
    const uint32_t idx_base       = blockIdx.x * CUDA_BLOCK_THREADS + tid;
    const bool     active_lane    = (idx_base < n_threads_grid);

    if (tid == 0u) s_any_need = 0u;
    __syncthreads();

    uint32_t local_need = 0u;
    if (active_lane) {
        for (uint32_t b = 0; b < CUDA_B_TH; ++b) {
            uint32_t idx = b * n_threads_grid + idx_base;
            if (idx < stride) {
                uint32_t m = w_meta[(size_t)KNG_META_FLAGS * stride + idx];
                if (kng_flag_mode(m) == KNG_MODE_DEAD || kng_flag_needs_proj(m) != 0u) {
                    local_need = 1u;
                }
            }
        }
    }
    if (local_need != 0u) atomicOr(&s_any_need, 1u);
    __syncthreads();
    if (s_any_need == 0u) return;

    if (active_lane) {
        for (uint32_t b = 0; b < CUDA_B_TH; ++b) {
            uint32_t idx = b * n_threads_grid + idx_base;
            if (idx < stride) {
                uint32_t m = w_meta[(size_t)KNG_META_FLAGS * stride + idx];
                if (kng_flag_mode(m) == KNG_MODE_DEAD && kng_flag_needs_proj(m) == 0u) {
                    spawn_walker_dev(idx, params, lut, sched, w_pts, w_meta, dp_out);
                }
            }
        }
    }

    Fe256 acc = fe_one_dev();
    for (uint32_t b = 0; b < CUDA_B_TH; ++b) {
        uint32_t idx = b * n_threads_grid + idx_base;
        Fe256 dz = fe_one_dev();
        if (active_lane && idx < stride) {
            uint32_t m = w_meta[(size_t)KNG_META_FLAGS * stride + idx];
            if (kng_flag_needs_proj(m) != 0u) {
                dz = load_pts(w_pts, KNG_PTS_WZ, stride, idx);
                if (fe_is_zero_dev(dz)) dz = fe_one_dev();
            }
        }
        if (b == 0u) {
            acc = dz;
        } else {
            if (active_lane && idx < stride) store_pts(w_pts, KNG_PTS_PREF, stride, idx, acc);
            acc = fe_mul_dev(acc, dz);
        }
    }

    Fe256 inv_all = block_batch_inv(acc, s_warp_roots);

    for (int b = (int)CUDA_B_TH - 1; b >= 0; --b) {
        uint32_t idx = (uint32_t)b * n_threads_grid + idx_base;
        Fe256 dz = fe_one_dev();
        bool needs_p = false, was_z = false;
        if (active_lane && idx < stride) {
            uint32_t m = w_meta[(size_t)KNG_META_FLAGS * stride + idx];
            needs_p = (kng_flag_needs_proj(m) != 0u);
            if (needs_p) {
                dz = load_pts(w_pts, KNG_PTS_WZ, stride, idx);
                was_z = fe_is_zero_dev(dz);
                if (was_z) dz = fe_one_dev();
            }
        }

        Fe256 inv_b;
        if (b > 0) {
            Fe256 p = (active_lane && idx < stride) ? load_pts(w_pts, KNG_PTS_PREF, stride, idx) : fe_one_dev();
            inv_b   = fe_mul_dev(inv_all, p);
            inv_all = fe_mul_dev(inv_all, dz);
        } else {
            inv_b = inv_all;
        }

        if (active_lane && idx < stride && needs_p) {
            if (was_z) {
                w_meta[(size_t)KNG_META_FLAGS * stride + idx] = kng_pack_flags(KNG_MODE_DEAD, 0u, 0u, 0, 0u, 0u);
            } else {
                Fe256 z2 = fe_sqr_dev(inv_b);
                Fe256 z3 = fe_mul_dev(z2, inv_b);
                Fe256 wx = fe_mul_dev(load_pts(w_pts, KNG_PTS_WX, stride, idx), z2);
                Fe256 wy = fe_mul_dev(load_pts(w_pts, KNG_PTS_WY, stride, idx), z3);
                uint32_t mflags = w_meta[(size_t)KNG_META_FLAGS * stride + idx];
                int32_t a0 = kng_flag_a0(mflags);
                uint32_t eps_neg = wy.d[0] & 1u;
                if (eps_neg != 0u) wy = fe_neg_dev(wy);

                store_pts(w_pts, KNG_PTS_WX, stride, idx, wx);
                store_pts(w_pts, KNG_PTS_WY, stride, idx, wy);
                store_meta_u128(w_meta, KNG_META_DL0, stride, idx, u128_zero_dev());

                uint32_t x0 = wx.d[0], x1 = wx.d[1];
                w_meta[(size_t)KNG_META_FLAGS  * stride + idx] = kng_pack_flags(KNG_MODE_NORM, 0u, eps_neg, a0, x0 & 0xfffffu, 0u);
                w_meta[(size_t)KNG_META_RARE_0 * stride + idx] = x0;
                w_meta[(size_t)KNG_META_RARE_1 * stride + idx] = x1;
                w_meta[(size_t)KNG_META_RARE_2 * stride + idx] = x0;
                w_meta[(size_t)KNG_META_RARE_3 * stride + idx] = x1;
                w_meta[(size_t)KNG_META_RARE_4 * stride + idx] = (1u << 27u); /* blam=0, reentry=0, bpow_exp=1 */
                w_meta[(size_t)KNG_META_RARE_5 * stride + idx] = 0u;
                w_meta[(size_t)KNG_META_RARE_6 * stride + idx] = 0u;
                w_meta[(size_t)KNG_META_RARE_7 * stride + idx] = 0u;
                w_meta[(size_t)KNG_META_RARE_8 * stride + idx] = 0u;
            }
        }
    }
}

/* ==================== Cold Out-of-Line Helpers (Keep k_walk_batch 0-Spill!) ==================== */

__device__ __noinline__ void emit_dp_cold(
    const CudaWalkParams &params,
    const uint32_t *__restrict__ w_meta,
    kng_output_ring_t *__restrict__ dp_out,
    uint32_t stride,
    uint32_t idx,
    const Fe256 &rx,
    uint32_t eps_neg,
    int32_t a0,
    const U128 &delta_l,
    uint32_t is_micro
) {
    if (is_micro != 0u && dp_out->dp_count >= KNG_MICRO_DP_RING_CAP) {
        return;
    }
    uint32_t slot = atomicAdd(&dp_out->dp_count, 1u);
    if (slot >= KNG_MAX_DPS_PER_DISPATCH) {
        return;
    }
    S192 s0    = load_meta_s192(w_meta, KNG_META_S0_0, stride, idx);
    S192 s_cur = reconstruct_s192_dev(s0, eps_neg, delta_l, params.sched_L);
    int32_t a_cur = eps_neg ? -a0 : a0;
    uint64_t trl = ((uint64_t)w_meta[(size_t)KNG_META_RARE_6 * stride + idx] << 32)
                 | (uint64_t)w_meta[(size_t)KNG_META_RARE_5 * stride + idx];
    uint64_t steps = (trl * ((uint64_t)params.k_br_mask + 1ULL)) + 1ULL;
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
    if (is_micro != 0u) {
        atomicAdd(&dp_out->micro_count, 1u);
    }
}

__device__ __noinline__ uint32_t step_canon_or_rare_cold(
    const CudaWalkParams &params,
    uint32_t *__restrict__ w_meta,
    uint32_t stride,
    uint32_t idx,
    uint32_t mode,
    uint32_t next_esc2,
    uint32_t cur_x0,
    uint32_t cur_x1,
    bool do_rare
) {
    uint64_t cur64 = ((uint64_t)cur_x1 << 32) | (uint64_t)cur_x0;
    uint32_t next_mode = mode;

    if (mode == KNG_MODE_CANON_ESC) {
        if (do_rare) {
            uint64_t trl = (((uint64_t)w_meta[(size_t)KNG_META_RARE_6 * stride + idx] << 32)
                          | (uint64_t)w_meta[(size_t)KNG_META_RARE_5 * stride + idx]) + 1ULL;
            if (trl >= params.max_trail_ticks) {
                return KNG_MODE_DEAD;
            }
            w_meta[(size_t)KNG_META_RARE_5 * stride + idx] = (uint32_t)trl;
            w_meta[(size_t)KNG_META_RARE_6 * stride + idx] = (uint32_t)(trl >> 32);
        }
        uint32_t r4 = w_meta[(size_t)KNG_META_RARE_4 * stride + idx];
        uint32_t reentry = (r4 >> 16u) & 31u;
        w_meta[(size_t)KNG_META_RARE_0 * stride + idx] = cur_x0;
        w_meta[(size_t)KNG_META_RARE_1 * stride + idx] = cur_x1;
        w_meta[(size_t)KNG_META_RARE_2 * stride + idx] = cur_x0;
        w_meta[(size_t)KNG_META_RARE_3 * stride + idx] = cur_x1;
        w_meta[(size_t)KNG_META_RARE_4 * stride + idx] = (reentry << 16u) | (1u << 27u);
        return KNG_MODE_NORM;
    }

    if (mode == KNG_MODE_CANON_FIND) {
        uint32_t r4 = w_meta[(size_t)KNG_META_RARE_4 * stride + idx];
        uint32_t cy_steps = (r4 & 0xffffu) + 1u;
        uint32_t reentry  = (r4 >> 16u) & 31u;
        uint64_t tort_s   = ((uint64_t)w_meta[(size_t)KNG_META_RARE_1 * stride + idx] << 32)
                          | (uint64_t)w_meta[(size_t)KNG_META_RARE_0 * stride + idx];
        uint64_t tort_f   = ((uint64_t)w_meta[(size_t)KNG_META_RARE_3 * stride + idx] << 32)
                          | (uint64_t)w_meta[(size_t)KNG_META_RARE_2 * stride + idx];
        bool reset_norm = false;
        if (next_esc2 == 0u) {
            if (cur64 < tort_f) {
                tort_f = cur64;
                w_meta[(size_t)KNG_META_RARE_2 * stride + idx] = cur_x0;
                w_meta[(size_t)KNG_META_RARE_3 * stride + idx] = cur_x1;
            }
            if (cur64 == tort_s) {
                uint64_t prev_cmin = ((uint64_t)w_meta[(size_t)KNG_META_RARE_8 * stride + idx] << 32)
                                   | (uint64_t)w_meta[(size_t)KNG_META_RARE_7 * stride + idx];
                if (tort_f == prev_cmin) {
                    reentry = (reentry + 1u) & 31u;
                } else {
                    reentry = 0u;
                    w_meta[(size_t)KNG_META_RARE_7 * stride + idx] = (uint32_t)tort_f;
                    w_meta[(size_t)KNG_META_RARE_8 * stride + idx] = (uint32_t)(tort_f >> 32);
                }
                if (cur64 == tort_f) {
                    next_mode = KNG_MODE_CANON_ESC;
                } else {
                    next_mode = KNG_MODE_CANON_SEEK;
                    cy_steps  = 0u;
                }
                w_meta[(size_t)KNG_META_RARE_4 * stride + idx] = (cy_steps & 0xffffu) | (reentry << 16u);
            } else if (cy_steps >= 512u) {
                reset_norm = true;
            } else {
                w_meta[(size_t)KNG_META_RARE_4 * stride + idx] = (cy_steps & 0xffffu) | (reentry << 16u);
            }
        } else if (cy_steps >= 512u) {
            reset_norm = true;
        } else {
            w_meta[(size_t)KNG_META_RARE_4 * stride + idx] = (cy_steps & 0xffffu) | (reentry << 16u);
        }
        if (reset_norm) {
            next_mode = KNG_MODE_NORM;
            w_meta[(size_t)KNG_META_RARE_0 * stride + idx] = cur_x0;
            w_meta[(size_t)KNG_META_RARE_1 * stride + idx] = cur_x1;
            w_meta[(size_t)KNG_META_RARE_2 * stride + idx] = cur_x0;
            w_meta[(size_t)KNG_META_RARE_3 * stride + idx] = cur_x1;
            w_meta[(size_t)KNG_META_RARE_4 * stride + idx] = (reentry << 16u) | (1u << 27u);
        }
        if (do_rare) {
            uint64_t trl = (((uint64_t)w_meta[(size_t)KNG_META_RARE_6 * stride + idx] << 32)
                          | (uint64_t)w_meta[(size_t)KNG_META_RARE_5 * stride + idx]) + 1ULL;
            if (trl >= params.max_trail_ticks) return KNG_MODE_DEAD;
            w_meta[(size_t)KNG_META_RARE_5 * stride + idx] = (uint32_t)trl;
            w_meta[(size_t)KNG_META_RARE_6 * stride + idx] = (uint32_t)(trl >> 32);
        }
        return next_mode;
    }

    if (mode == KNG_MODE_CANON_SEEK) {
        uint32_t r4 = w_meta[(size_t)KNG_META_RARE_4 * stride + idx];
        uint32_t cy_steps = (r4 & 0xffffu) + 1u;
        uint32_t reentry  = (r4 >> 16u) & 31u;
        uint64_t tort_f   = ((uint64_t)w_meta[(size_t)KNG_META_RARE_3 * stride + idx] << 32)
                          | (uint64_t)w_meta[(size_t)KNG_META_RARE_2 * stride + idx];
        if (next_esc2 == 0u && cur64 == tort_f) {
            next_mode = KNG_MODE_CANON_ESC;
            w_meta[(size_t)KNG_META_RARE_4 * stride + idx] = (cy_steps & 0xffffu) | (reentry << 16u);
        } else if (cy_steps >= 512u) {
            next_mode = KNG_MODE_NORM;
            w_meta[(size_t)KNG_META_RARE_0 * stride + idx] = cur_x0;
            w_meta[(size_t)KNG_META_RARE_1 * stride + idx] = cur_x1;
            w_meta[(size_t)KNG_META_RARE_2 * stride + idx] = cur_x0;
            w_meta[(size_t)KNG_META_RARE_3 * stride + idx] = cur_x1;
            w_meta[(size_t)KNG_META_RARE_4 * stride + idx] = (reentry << 16u) | (1u << 27u);
        } else {
            w_meta[(size_t)KNG_META_RARE_4 * stride + idx] = (cy_steps & 0xffffu) | (reentry << 16u);
        }
        if (do_rare) {
            uint64_t trl = (((uint64_t)w_meta[(size_t)KNG_META_RARE_6 * stride + idx] << 32)
                          | (uint64_t)w_meta[(size_t)KNG_META_RARE_5 * stride + idx]) + 1ULL;
            if (trl >= params.max_trail_ticks) return KNG_MODE_DEAD;
            w_meta[(size_t)KNG_META_RARE_5 * stride + idx] = (uint32_t)trl;
            w_meta[(size_t)KNG_META_RARE_6 * stride + idx] = (uint32_t)(trl >> 32);
        }
        return next_mode;
    }

    /* Normal mode on do_rare (K_BR = 16) */
    uint64_t trl = (((uint64_t)w_meta[(size_t)KNG_META_RARE_6 * stride + idx] << 32)
                  | (uint64_t)w_meta[(size_t)KNG_META_RARE_5 * stride + idx]) + 1ULL;
    if (trl >= params.max_trail_ticks) {
        return KNG_MODE_DEAD;
    }
    w_meta[(size_t)KNG_META_RARE_5 * stride + idx] = (uint32_t)trl;
    w_meta[(size_t)KNG_META_RARE_6 * stride + idx] = (uint32_t)(trl >> 32);

    uint64_t tort_s = ((uint64_t)w_meta[(size_t)KNG_META_RARE_1 * stride + idx] << 32)
                    | (uint64_t)w_meta[(size_t)KNG_META_RARE_0 * stride + idx];
    uint64_t tort_f = ((uint64_t)w_meta[(size_t)KNG_META_RARE_3 * stride + idx] << 32)
                    | (uint64_t)w_meta[(size_t)KNG_META_RARE_2 * stride + idx];
    uint32_t r4       = w_meta[(size_t)KNG_META_RARE_4 * stride + idx];
    uint32_t blam     = (r4 & 0xffffu) + 1u;
    uint32_t reentry  = (r4 >> 16u) & 31u;
    uint32_t bpow_exp = (r4 >> 27u) & 31u;

    if (next_esc2 == 0u && (cur64 == tort_f || cur64 == tort_s)) {
        next_mode = KNG_MODE_CANON_FIND;
        w_meta[(size_t)KNG_META_RARE_0 * stride + idx] = cur_x0;
        w_meta[(size_t)KNG_META_RARE_1 * stride + idx] = cur_x1;
        w_meta[(size_t)KNG_META_RARE_2 * stride + idx] = cur_x0;
        w_meta[(size_t)KNG_META_RARE_3 * stride + idx] = cur_x1;
        w_meta[(size_t)KNG_META_RARE_4 * stride + idx] = (reentry << 16u);
    } else {
        if ((trl & 7ULL) == 0ULL && next_esc2 == 0u) {
            w_meta[(size_t)KNG_META_RARE_2 * stride + idx] = cur_x0;
            w_meta[(size_t)KNG_META_RARE_3 * stride + idx] = cur_x1;
        }
        if (blam >= (1u << bpow_exp)) {
            if (next_esc2 == 0u) {
                w_meta[(size_t)KNG_META_RARE_0 * stride + idx] = cur_x0;
                w_meta[(size_t)KNG_META_RARE_1 * stride + idx] = cur_x1;
            }
            bpow_exp = (bpow_exp >= 12u) ? 1u : (bpow_exp + 1u);
            blam = 0u;
        }
        w_meta[(size_t)KNG_META_RARE_4 * stride + idx] =
            (blam & 0xffffu) | (reentry << 16u) | ((bpow_exp & 31u) << 27u);
    }
    return next_mode;
}

/* ==================== Pass 2: High-Throughput 0-Spill Canonical Min-X Walk Kernel ==================== */

__device__ __forceinline__ bool dev_thresh_hit(const Fe256 &x, uint32_t hi, uint32_t lo) {
    return (x.d[5] < hi) || (x.d[5] == hi && x.d[4] < lo);
}

__global__ __launch_bounds__(CUDA_BLOCK_THREADS, 1)
void k_walk_batch(
    CudaWalkParams params,
    const uint32_t *__restrict__ lut,
    uint4 *__restrict__ w_pts,
    uint32_t *__restrict__ w_meta,
    kng_output_ring_t *__restrict__ dp_out
) {
    /* 32.5 KiB Static Shared Memory (fits in 48 KiB default across sm_75..sm_120!) */
    __shared__ Fe256 s_jx[KNG_JUMP_COUNT];
    __shared__ Fe256 s_jy[KNG_JUMP_COUNT];
    __shared__ Fe256 s_warp_roots[CUDA_NUM_WARPS];

    const uint32_t tid            = threadIdx.x;
    const uint32_t stride         = params.num_walkers;
    const uint32_t n_threads_grid = (stride + CUDA_B_TH - 1u) / CUDA_B_TH;
    const uint32_t idx_base       = blockIdx.x * CUDA_BLOCK_THREADS + tid;
    const bool     active_lane    = (idx_base < n_threads_grid);

    /* Cooperative load of 512-entry (jx, jy) LUT into SMEM (1 entry per thread!) */
    s_jx[tid] = load_lut_fe(lut, (size_t)tid * 8u);
    s_jy[tid] = load_lut_fe(lut, 4096u + (size_t)tid * 8u);
    __syncthreads();

    uint32_t loc_ord   = 0u;
    uint32_t loc_esc   = 0u;
    uint32_t loc_brent = 0u;
    uint32_t loc_ovf   = 0u;

    for (uint32_t batch = 0u; batch < params.steps_per_dispatch; ++batch) {
        const bool do_rare = (((params.batch_base + (uint64_t)batch) & (uint64_t)params.k_br_mask) == 0ULL);

        Fe256 acc = fe_one_dev();

        /* Forward prefix product (ZERO pack_j local array!) */
        for (uint32_t b = 0u; b < CUDA_B_TH; ++b) {
            uint32_t idx = b * n_threads_grid + idx_base;
            Fe256 dx = fe_one_dev();
            if (active_lane && idx < stride) {
                uint32_t m    = w_meta[(size_t)KNG_META_FLAGS * stride + idx];
                uint32_t mode = kng_flag_mode(m);
                if (mode != KNG_MODE_DEAD) {
                    Fe256 wx = load_pts(w_pts, KNG_PTS_WX, stride, idx);
                    uint32_t esc2 = kng_flag_esc2(m);
                    Fe256 jx;
                    if (mode == KNG_MODE_CANON_ESC) {
                        uint32_t reentry = (w_meta[(size_t)KNG_META_RARE_4 * stride + idx] >> 16u) & 31u;
                        uint32_t j_idx = ((wx.d[0] ^ (wx.d[1] * 0x2545f491u)) + reentry) & 31u;
                        jx = load_lut_fe(lut, 11520u + (size_t)j_idx * 8u);
                    } else if (esc2 != 0u) {
                        uint32_t j_idx = (wx.d[0] ^ (wx.d[1] * 0x9e3779b9u)) & 63u;
                        jx = load_lut_fe(lut, 10240u + (size_t)j_idx * 8u);
                    } else {
                        uint32_t j_idx = (wx.d[2] ^ (wx.d[3] * 0x9e3779b9u)) & 511u;
                        jx = s_jx[j_idx];
                    }
                    dx = fe_sub_dev(jx, wx);
                    if (fe_is_zero_dev(dx)) dx = fe_one_dev();
                }
            }
            if (b == 0u) {
                acc = dx;
            } else {
                if (active_lane && idx < stride) store_pts(w_pts, KNG_PTS_PREF, stride, idx, acc);
                acc = fe_mul_dev(acc, dx);
            }
        }

        /* 1-root block batch inversion across 16,384 walkers */
        Fe256 inv_all = block_batch_inv(acc, s_warp_roots);

        /* Backward EC affine addition + Delta_L update + DP/Micro-DP + Canonical Min-X */
        for (int b = (int)CUDA_B_TH - 1; b >= 0; --b) {
            uint32_t idx = (uint32_t)b * n_threads_grid + idx_base;
            uint32_t mflags = (active_lane && idx < stride) ? w_meta[(size_t)KNG_META_FLAGS * stride + idx] : 3u;
            uint32_t mode   = kng_flag_mode(mflags);
            bool     st_ok  = (active_lane && idx < stride && mode != KNG_MODE_DEAD);

            Fe256 wx = fe_zero_dev();
            Fe256 jx = fe_zero_dev();
            uint32_t kind  = 0u;
            uint32_t j_idx = 0u;
            uint32_t esc2  = kng_flag_esc2(mflags);
            bool     was_z = false;
            Fe256    dx    = fe_one_dev();

            if (st_ok) {
                wx = load_pts(w_pts, KNG_PTS_WX, stride, idx);
                if (mode == KNG_MODE_CANON_ESC) {
                    uint32_t reentry = (w_meta[(size_t)KNG_META_RARE_4 * stride + idx] >> 16u) & 31u;
                    j_idx = ((wx.d[0] ^ (wx.d[1] * 0x2545f491u)) + reentry) & 31u;
                    jx    = load_lut_fe(lut, 11520u + (size_t)j_idx * 8u);
                    kind  = 2u;
                } else if (esc2 != 0u) {
                    j_idx = (wx.d[0] ^ (wx.d[1] * 0x9e3779b9u)) & 63u;
                    jx    = load_lut_fe(lut, 10240u + (size_t)j_idx * 8u);
                    kind  = 1u;
                } else {
                    j_idx = (wx.d[2] ^ (wx.d[3] * 0x9e3779b9u)) & 511u;
                    jx    = s_jx[j_idx];
                    kind  = 0u;
                }
                dx = fe_sub_dev(jx, wx);
                was_z = fe_is_zero_dev(dx);
                if (was_z) dx = fe_one_dev();
            }

            Fe256 inv_b;
            if (b > 0) {
                Fe256 p = (active_lane && idx < stride) ? load_pts(w_pts, KNG_PTS_PREF, stride, idx) : fe_one_dev();
                inv_b   = fe_mul_dev(inv_all, p);
                inv_all = fe_mul_dev(inv_all, dx);
            } else {
                inv_b = inv_all;
            }

            if (!st_ok) continue;
            if (was_z) {
                w_meta[(size_t)KNG_META_FLAGS * stride + idx] = kng_pack_flags(KNG_MODE_DEAD, 0u, 0u, 0, 0u, 0u);
                continue;
            }

            uint32_t old_x0 = wx.d[0];
            uint32_t old_x1 = wx.d[1];
            Fe256 wy = load_pts(w_pts, KNG_PTS_WY, stride, idx);
            Fe256 jy;
            U128  jmult;
            if (kind == 0u) {
                jy    = s_jy[j_idx];
                jmult = load_lut_u128(lut, 8192u + (size_t)j_idx * 4u);
                loc_ord++;
            } else if (kind == 1u) {
                jy    = load_lut_fe(lut, 10752u + (size_t)j_idx * 8u);
                jmult = load_lut_u128(lut, 11264u + (size_t)j_idx * 4u);
                loc_esc++;
            } else {
                jy    = load_lut_fe(lut, 11776u + (size_t)j_idx * 8u);
                jmult = load_lut_u128(lut, 12032u + (size_t)j_idx * 4u);
                loc_brent++;
            }

            /* Affine EC point addition P' = P + J */
            Fe256 dy   = fe_sub_dev(jy, wy);
            Fe256 lam  = fe_mul_dev(dy, inv_b);
            Fe256 lam2 = fe_sqr_dev(lam);
            Fe256 rx   = fe_sub_dev(fe_sub_dev(lam2, wx), jx);
            Fe256 ry   = fe_sub_dev(fe_mul_dev(lam, fe_sub_dev(wx, rx)), wy);

            uint32_t eps_neg = kng_flag_eps_neg(mflags);
            int32_t  a0      = kng_flag_a0(mflags);
            uint32_t p1_old  = kng_flag_p1(mflags);

            /* Exact k_shift = 0 signed 128-bit delta_L update */
            U128 delta_l = u128_add_dev(load_meta_u128(w_meta, KNG_META_DL0, stride, idx), jmult);
            if ((ry.d[0] & 1u) != 0u) {
                ry = fe_neg_dev(ry);
                eps_neg ^= 1u;
                delta_l = u128_neg_dev(delta_l);
            }

            /* Signed 128-bit overflow guard (|delta_L| >= 2^126) */
            if (delta_l.w[3] >= 0x40000000u && delta_l.w[3] < 0xc0000000u) {
                loc_ovf++;
                w_meta[(size_t)KNG_META_FLAGS * stride + idx] = kng_pack_flags(KNG_MODE_DEAD, 0u, 0u, 0, 0u, 0u);
                continue;
            }

            store_pts(w_pts, KNG_PTS_WX, stride, idx, rx);
            store_pts(w_pts, KNG_PTS_WY, stride, idx, ry);
            store_meta_u128(w_meta, KNG_META_DL0, stride, idx, delta_l);

            /* 1) Full DP (2^40.5) or Native Micro-DP (2^36) — cold out-of-line */
            if (dev_thresh_hit(rx, params.dp_thresh_hi, params.dp_thresh_lo)) {
                emit_dp_cold(params, w_meta, dp_out, stride, idx, rx, eps_neg, a0, delta_l, 0u);
                w_meta[(size_t)KNG_META_FLAGS * stride + idx] = kng_pack_flags(KNG_MODE_DEAD, 0u, 0u, 0, 0u, 0u);
                continue;
            }
            if (params.enable_micro_dp != 0u && dev_thresh_hit(rx, params.micro_dp_hi, params.micro_dp_lo)) {
                emit_dp_cold(params, w_meta, dp_out, stride, idx, rx, eps_neg, a0, delta_l, 1u);
            }

            /* 2) Orthogonal 2-cycle detection */
            uint32_t cur_x0 = rx.d[0];
            uint32_t cur_x1 = rx.d[1];
            uint32_t cur_lo = cur_x0 & 0xfffffu;

            uint32_t next_esc2 = 0u;
            uint32_t next_p1   = cur_lo;
            if (mode != KNG_MODE_CANON_ESC && esc2 == 0u) {
                uint32_t old_lo = old_x0 & 0xfffffu;
                bool cur_lt_old = (cur_x1 < old_x1) || (cur_x1 == old_x1 && cur_x0 < old_x0);
                bool trig_2     = ((cur_lo == p1_old) && cur_lt_old) || (cur_lo == old_lo);
                next_esc2 = trig_2 ? 1u : 0u;
                next_p1   = old_lo;
            }

            /* 3) Canonical Min-X FSM & do_rare Brent — cold out-of-line */
            uint32_t next_mode = mode;
            if (mode != KNG_MODE_NORM || do_rare) {
                next_mode = step_canon_or_rare_cold(
                    params, w_meta, stride, idx, mode, next_esc2, cur_x0, cur_x1, do_rare);
                if (next_mode == KNG_MODE_DEAD) {
                    w_meta[(size_t)KNG_META_FLAGS * stride + idx] = kng_pack_flags(KNG_MODE_DEAD, 0u, 0u, 0, 0u, 0u);
                    continue;
                }
            }

            w_meta[(size_t)KNG_META_FLAGS * stride + idx] =
                kng_pack_flags(next_mode, next_esc2, eps_neg, a0, next_p1, 0u);
        }
    }

    if (loc_ord   != 0u) atomicAdd(&dp_out->ord_steps,    loc_ord);
    if (loc_esc   != 0u) atomicAdd(&dp_out->esc_steps,    loc_esc);
    if (loc_brent != 0u) atomicAdd(&dp_out->brent_steps,  loc_brent);
    if (loc_ovf   != 0u) atomicAdd(&dp_out->ovf_respawns, loc_ovf);
}

/* ==================== Host CUDA Backend Context & VTable ==================== */

struct CudaBackendCtx {
    int                   device_index;
    uint32_t              num_walkers;
    uint32_t              grid_blocks;
    size_t                pts_words;
    size_t                meta_words;
    uint64_t              batch_base;
    bool                  enable_micro_dp;
    kng_puzzle_config_t   puzzle;
    kng_sched_meta_t      sched_meta;

    uint32_t             *d_lut;
    uint32_t             *d_sched;
    uint4                *d_w_pts;
    uint32_t             *d_w_meta;
    kng_output_ring_t    *d_dp_out;
    kng_output_ring_t    *h_dp_out; /* Pinned host-mapped ring buffer */

    cudaStream_t          stream;
    cudaEvent_t           ev_start;
    cudaEvent_t           ev_stop;
};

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

static uint64_t host_splitmix64(uint64_t *s) {
    *s += 0x9e3779b97f4a7c15ULL;
    uint64_t z = *s;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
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
        d->compute_major       = (uint32_t)prop.major;
        d->compute_minor       = (uint32_t)prop.minor;
        d->sm_count            = (uint32_t)prop.multiProcessorCount;
        d->vram_bytes          = (uint64_t)prop.totalGlobalMem;
        d->block_threads       = CUDA_BLOCK_THREADS;
        d->walkers_per_thread  = CUDA_B_TH;
        d->recommended_walkers = d->sm_count * CUDA_BLOCK_THREADS * CUDA_B_TH;
    }
    return written;
}

static void cuda_destroy(void *raw_ctx) {
    CudaBackendCtx *ctx = (CudaBackendCtx *)raw_ctx;
    if (!ctx) return;
    cudaSetDevice(ctx->device_index);
    if (ctx->stream)   cudaStreamSynchronize(ctx->stream);
    if (ctx->ev_start) cudaEventDestroy(ctx->ev_start);
    if (ctx->ev_stop)  cudaEventDestroy(ctx->ev_stop);
    if (ctx->stream)   cudaStreamDestroy(ctx->stream);
    if (ctx->d_lut)    cudaFree(ctx->d_lut);
    if (ctx->d_sched)  cudaFree(ctx->d_sched);
    if (ctx->d_w_pts)  cudaFree(ctx->d_w_pts);
    if (ctx->d_w_meta) cudaFree(ctx->d_w_meta);
    if (ctx->d_dp_out) cudaFree(ctx->d_dp_out);
    if (ctx->h_dp_out) cudaFreeHost(ctx->h_dp_out);
    free(ctx);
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
    if (out_selected_dev) *out_selected_dev = *sel;

    CudaBackendCtx *ctx = (CudaBackendCtx *)calloc(1, sizeof(CudaBackendCtx));
    if (!ctx) return NULL;

    uint32_t walkers_per_block = CUDA_BLOCK_THREADS * CUDA_B_TH;
    uint32_t nw = (opts->num_walkers > 0u) ? opts->num_walkers : sel->recommended_walkers;
    if (nw < walkers_per_block) nw = walkers_per_block;
    /* Round up to multiple of walkers_per_block for full-warp coalescing */
    nw = ((nw + walkers_per_block - 1u) / walkers_per_block) * walkers_per_block;

    ctx->device_index    = sel->device_index;
    ctx->num_walkers     = nw;
    ctx->grid_blocks     = nw / walkers_per_block;
    ctx->pts_words       = (size_t)nw * KNG_WALKER_PTS_WORDS_PER_WALKER;
    ctx->meta_words      = (size_t)nw * KNG_WALKER_META_WORDS;
    ctx->batch_base      = 0ULL;
    ctx->enable_micro_dp = opts->enable_micro_dp;
    ctx->puzzle          = *puzzle;
    ctx->sched_meta      = tables->meta;

    uint32_t *h_init_meta = NULL;

    CUDA_CHECK_PTR(cudaSetDevice(ctx->device_index));
    CUDA_CHECK_PTR(cudaStreamCreate(&ctx->stream));
    CUDA_CHECK_PTR(cudaEventCreate(&ctx->ev_start));
    CUDA_CHECK_PTR(cudaEventCreate(&ctx->ev_stop));

    CUDA_CHECK_PTR(cudaMalloc(&ctx->d_lut, tables->lut_word_count * sizeof(uint32_t)));
    CUDA_CHECK_PTR(cudaMalloc(&ctx->d_sched, tables->sched_word_count * sizeof(uint32_t)));
    CUDA_CHECK_PTR(cudaMalloc(&ctx->d_w_pts, ctx->pts_words * sizeof(uint32_t)));
    CUDA_CHECK_PTR(cudaMalloc(&ctx->d_w_meta, ctx->meta_words * sizeof(uint32_t)));
    CUDA_CHECK_PTR(cudaMalloc(&ctx->d_dp_out, sizeof(kng_output_ring_t)));
    CUDA_CHECK_PTR(cudaHostAlloc(&ctx->h_dp_out, sizeof(kng_output_ring_t), cudaHostAllocDefault));

    CUDA_CHECK_PTR(cudaMemcpy(ctx->d_lut, tables->lut_words,
                              tables->lut_word_count * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK_PTR(cudaMemcpy(ctx->d_sched, tables->sched_words,
                              tables->sched_word_count * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK_PTR(cudaMemset(ctx->d_w_pts, 0, ctx->pts_words * sizeof(uint32_t)));

    /* Initialize all walkers to MODE_DEAD with unique SplitMix64 RNG seeds */
    h_init_meta = (uint32_t *)calloc(ctx->meta_words, sizeof(uint32_t));
    if (!h_init_meta) goto fail;
    {
        uint64_t seed = opts->rng_seed ? opts->rng_seed : 0x243f6a8885a308d3ULL;
        uint32_t dead_flags = kng_pack_flags(KNG_MODE_DEAD, 0u, 0u, 0, 0u, 0u);
        for (uint32_t i = 0; i < nw; ++i) {
            uint64_t r = host_splitmix64(&seed);
            uint32_t rlo = (uint32_t)(r & 0xFFFFFFFFULL);
            uint32_t rhi = (uint32_t)(r >> 32);
            if (rlo == 0u && rhi == 0u) rlo = 1u;
            h_init_meta[(size_t)KNG_META_FLAGS  * nw + i] = dead_flags;
            h_init_meta[(size_t)KNG_META_RNG_LO * nw + i] = rlo;
            h_init_meta[(size_t)KNG_META_RNG_HI * nw + i] = rhi;
        }
    }
    CUDA_CHECK_PTR(cudaMemcpy(ctx->d_w_meta, h_init_meta,
                              ctx->meta_words * sizeof(uint32_t), cudaMemcpyHostToDevice));
    free(h_init_meta);
    return ctx;

fail:
    free(h_init_meta);
    cuda_destroy(ctx);
    return NULL;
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
    CUDA_CHECK(cudaSetDevice(ctx->device_index));
    CUDA_CHECK(cudaMemcpy(ctx->d_w_pts, pts_words, pts_word_count * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(ctx->d_w_meta, meta_words, meta_word_count * sizeof(uint32_t), cudaMemcpyHostToDevice));
    ctx->batch_base = batch_base;
    return true;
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
    CUDA_CHECK(cudaSetDevice(ctx->device_index));
    CUDA_CHECK(cudaStreamSynchronize(ctx->stream));
    CUDA_CHECK(cudaMemcpy(pts_words, ctx->d_w_pts, pts_word_count * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(meta_words, ctx->d_w_meta, meta_word_count * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    if (out_batch_base) *out_batch_base = ctx->batch_base;
    return true;
}

static CudaWalkParams make_cuda_params(const CudaBackendCtx *ctx, uint32_t steps, uint32_t stage) {
    CudaWalkParams p;
    memset(&p, 0, sizeof(p));
    uint32_t k_br = (ctx->puzzle.bit_width - 1u <= 48u) ? 8u : 16u;
    double max_steps = 24.0 * pow(2.0, ctx->puzzle.dp_shift);
    uint64_t max_ticks = (uint64_t)ceil(max_steps / (double)k_br);
    if (max_ticks < 1ULL) max_ticks = 1ULL;

    p.num_walkers        = ctx->num_walkers;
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
    p.k_br_mask          = k_br - 1u;
    p.batch_base         = ctx->batch_base;
    p.max_trail_ticks    = max_ticks;
    return p;
}

static bool cuda_spawn_step(void *raw_ctx, uint32_t stage, double *out_ms) {
    CudaBackendCtx *ctx = (CudaBackendCtx *)raw_ctx;
    if (!ctx) return false;
    CUDA_CHECK(cudaSetDevice(ctx->device_index));
    CUDA_CHECK(cudaMemsetAsync(ctx->d_dp_out, 0, 32u, ctx->stream));

    CudaWalkParams p = make_cuda_params(ctx, 0u, stage);
    CUDA_CHECK(cudaEventRecord(ctx->ev_start, ctx->stream));
    k_spawn_and_project<<<ctx->grid_blocks, CUDA_BLOCK_THREADS, 0, ctx->stream>>>(
        p, ctx->d_lut, ctx->d_sched, ctx->d_w_pts, ctx->d_w_meta, ctx->d_dp_out);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(ctx->ev_stop, ctx->stream));
    CUDA_CHECK(cudaEventSynchronize(ctx->ev_stop));

    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, ctx->ev_start, ctx->ev_stop));
    if (out_ms) *out_ms = (double)ms;
    return true;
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

    CUDA_CHECK(cudaSetDevice(ctx->device_index));
    CUDA_CHECK(cudaMemsetAsync(ctx->d_dp_out, 0, 32u, ctx->stream));

    CudaWalkParams p = make_cuda_params(ctx, steps_per_dispatch, stage);
    CUDA_CHECK(cudaEventRecord(ctx->ev_start, ctx->stream));
    k_walk_batch<<<ctx->grid_blocks, CUDA_BLOCK_THREADS, 0, ctx->stream>>>(
        p, ctx->d_lut, ctx->d_w_pts, ctx->d_w_meta, ctx->d_dp_out);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(ctx->ev_stop, ctx->stream));

    /* Copy header first; copy DP records only if any emitted! */
    CUDA_CHECK(cudaMemcpyAsync(ctx->h_dp_out, ctx->d_dp_out, 32u,
                               cudaMemcpyDeviceToHost, ctx->stream));
    CUDA_CHECK(cudaStreamSynchronize(ctx->stream));

    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, ctx->ev_start, ctx->ev_stop));
    ctx->batch_base += (uint64_t)steps_per_dispatch;

    uint32_t emitted = ctx->h_dp_out->dp_count;
    if (emitted > KNG_MAX_DPS_PER_DISPATCH) emitted = KNG_MAX_DPS_PER_DISPATCH;
    if (emitted > 0u) {
        CUDA_CHECK(cudaMemcpy(ctx->h_dp_out->dps, ctx->d_dp_out->dps,
                              (size_t)emitted * sizeof(kng_dp_record_t),
                              cudaMemcpyDeviceToHost));
    }

    size_t n_full = 0, n_micro = 0;
    for (uint32_t i = 0; i < emitted; ++i) {
        const kng_dp_record_t *rec = &ctx->h_dp_out->dps[i];
        if (rec->is_micro == 0u) {
            if (out_dps && n_full < max_dps) out_dps[n_full++] = *rec;
        } else {
            if (out_micro_dps && n_micro < max_micro_dps) out_micro_dps[n_micro++] = *rec;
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

    /* Respawn any dead walkers cleanly in a separate kernel call if DPs/overflows occurred */
    if (n_full > 0 || ctx->h_dp_out->ovf_respawns > 0u) {
        double respawn_ms = 0.0;
        cuda_spawn_step(raw_ctx, stage, &respawn_ms);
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
    cuda_get_layout
};

extern "C" const kng_gpu_vtable_t *kng_cuda_backend_vtable(void) {
    return &CUDA_VTABLE;
}
