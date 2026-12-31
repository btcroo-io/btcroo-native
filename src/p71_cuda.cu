#include "p71_engine.h"
#include "cuda_asm_loader.h"
#include "safety_watchdog.h"

#include <cuda_runtime.h>
#include <ctype.h>
#include <inttypes.h>
#include <stddef.h>
#if !defined(_WIN32)
#include <fcntl.h>
#include <pthread.h>
#include <sys/stat.h>
#include <unistd.h>
#endif
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if defined(_MSC_VER) && !defined(__CUDA_ARCH__) && !defined(__builtin_expect)
#define __builtin_expect(expr, val) (expr)
#endif

static inline void host_mul_u64_u64_to_u128(uint64_t a, uint64_t b, uint64_t *out_lo, uint64_t *out_hi) {
    uint64_t a0 = (uint32_t)a, a1 = a >> 32;
    uint64_t b0 = (uint32_t)b, b1 = b >> 32;
    uint64_t p00 = a0 * b0;
    uint64_t p01 = a0 * b1;
    uint64_t p10 = a1 * b0;
    uint64_t p11 = a1 * b1;
    uint64_t mid = (p00 >> 32) + (uint32_t)p01 + (uint32_t)p10;
    *out_lo = (p00 & 0xFFFFFFFFULL) | (mid << 32);
    *out_hi = p11 + (p01 >> 32) + (p10 >> 32) + (mid >> 32);
}

static inline void host_mul_u128_u32(uint64_t lo, uint64_t hi, uint32_t c, uint64_t *out_lo, uint64_t *out_hi) {
    uint64_t p0_lo = 0ULL, p0_hi = 0ULL;
    host_mul_u64_u64_to_u128(lo, (uint64_t)c, &p0_lo, &p0_hi);
    *out_lo = p0_lo;
    *out_hi = hi * (uint64_t)c + p0_hi;
}

/* ============================================================================
 * BTCroo Puzzle #71 CUDA Backend (sm_61..sm_120, Single & Multi-GPU)
 *
 * Optimizations integrated from BTCroo v0.3.4 + Wormhole/Autoresearch:
 *   1. Architecture-specialized Scoped-PTX 8x32 secp256k1 arithmetic:
 *        - Turing+ (sm_70..sm_120): Row-Pair Even/Odd IMAD.WIDE.U32.X mul & sqr
 *          + 5-inst IMAD.WIDE Solinas 512->256 fold + cold-borrow fe_sub/fe_sub2_norm
 *        - Pascal (sm_61): 35-inst 4x4 row Karatsuba mul + 30-mul Subtractive
 *          Karatsuba sqr + 16-bit carry-free XMAD Solinas 512->256 reduction
 *   2. Zero-Spill On-Chip SMEM Symmetric P +- G_j Fan-Out (M = 18 -> 37 keys/step sm_75, M = 14 -> 29 sm_61)
 *      + Active-Lane-Gated Warp Butterfly + 8-Way Parallel 4-Lane SafeGCD30:
 *        - Eliminates 100% of the previous 16 KiB/thread local-memory VRAM spill
 *          (32 B/key GDDR traffic -> 0 B/key!) and replaces 270-mul Fermat inv
 *          with warp-cooperative SafeGCD30 (~0.25-0.45 M-equiv/key)
 *        - Midpoint-squared prefix products skip slots 0 & 1 (H - 2 slots in transposed
 *          SMEM: 28.0 KiB/block on sm_75 M=18, 40.0 KiB/block on sm_61 M=14 -> 2 blocks/SM)
 *   3. 1-Instruction PTX lop3.b32 Boolean Logic for SHA-256 & RIPEMD-160
 *      (0x96, 0xCA, 0xE8, 0x59, 0xE4, 0x2D) + w0 32-bit fast-reject + Multi-GPU pthreads.
 * ============================================================================ */

#define P71_MAX_M           72u

#ifndef P71_BBLK_SM61
#define P71_BBLK_SM61       3u
#endif
#ifndef P71_M_SM61
#define P71_M_SM61          36u
#endif
#ifndef P71_THR_SM61
#define P71_THR_SM61        256u
#endif
#ifndef P71_BLK_SM61
#define P71_BLK_SM61        2u
#endif
#ifndef P71_MULT_SM61
#define P71_MULT_SM61       4u
#endif

#ifndef P71_BBLK_SM75
#define P71_BBLK_SM75       3u
#endif
#ifndef P71_M_SM75
#define P71_M_SM75          48u
#endif
#ifndef P71_THR_SM75
#define P71_THR_SM75        128u
#endif
#ifndef P71_BLK_SM75
#define P71_BLK_SM75        2u
#endif
#ifndef P71_MULT_SM75
#define P71_MULT_SM75       4u
#endif

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 700)
#define P71_DEV_BBLK        P71_BBLK_SM61
#define P71_DEV_M           P71_M_SM61
#define P71_DEV_THR         P71_THR_SM61
#define P71_DEV_BLK         P71_BLK_SM61
#else
#define P71_DEV_BBLK        P71_BBLK_SM75
#define P71_DEV_M           P71_M_SM75
#define P71_DEV_THR         P71_THR_SM75
#define P71_DEV_BLK         P71_BLK_SM75
#endif
#define P71_DEV_H           (P71_DEV_M / 2u)
#define P71_DEV_NB          (P71_DEV_H / P71_DEV_BBLK)
#define P71_DEV_BATCH_KEYS  (2u * P71_DEV_M + 1u)

#ifndef P71_CUDA_STEPS_CALL
#define P71_CUDA_STEPS_CALL 128u
#endif
#define P71_LANE_POW_BITS   24u

#define P71_CUDA_CHECK(call)                                                    \
    do {                                                                        \
        cudaError_t _e = (call);                                                \
        if (_e != cudaSuccess) {                                                \
            snprintf(out->error_msg, sizeof(out->error_msg),                    \
                     "CUDA %s failed (%s:%d): %s",                              \
                     #call, __FILE__, __LINE__, cudaGetErrorString(_e));        \
            goto cleanup;                                                       \
        }                                                                       \
    } while (0)

struct P71Fe256 {
    uint32_t d[8];
};

struct P71AffPt {
    P71Fe256 x;
    P71Fe256 y;
    uint32_t inf;
};

static_assert(sizeof(P71AffPt) == 68u, "P71AffPt ABI size mismatch");
static_assert(offsetof(P71AffPt, y) == 32u && offsetof(P71AffPt, inf) == 64u, "P71AffPt ABI offset mismatch");

struct P71FoundBuf {
    uint32_t found;
    uint32_t key_d[8];
};

__constant__ uint32_t c_target_w[5];
__constant__ uint32_t c_target_w2_sub;
__constant__ P71Fe256 c_Gx[P71_MAX_M];
__constant__ P71Fe256 c_Gy[P71_MAX_M];
__constant__ P71Fe256 c_mid_x[P71_MAX_M / 2u];
__constant__ P71Fe256 c_hdiff2[P71_MAX_M / 2u];
__constant__ P71Fe256 c_step_x;
__constant__ P71Fe256 c_step_y;
__constant__ P71Fe256 c_p0_x;
__constant__ P71Fe256 c_p0_y;
__constant__ uint32_t c_k0[8];
__constant__ P71Fe256 c_lane_pow_x[P71_LANE_POW_BITS];
__constant__ P71Fe256 c_lane_pow_y[P71_LANE_POW_BITS];

/* ==================== Scoped-PTX 256-bit secp256k1 Field Math ==================== */

__device__ __forceinline__ P71Fe256 p71_fe_zero() {
    P71Fe256 r = {{ 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u }};
    return r;
}

__device__ __forceinline__ P71Fe256 p71_fe_one() {
    P71Fe256 r = {{ 1u, 0u, 0u, 0u, 0u, 0u, 0u, 0u }};
    return r;
}

__device__ __forceinline__ bool p71_fe_is_zero(const P71Fe256 &a) {
    if (__builtin_expect(a.d[0] != 0u, 1)) return false;
    return (a.d[0] | a.d[1] | a.d[2] | a.d[3] |
            a.d[4] | a.d[5] | a.d[6] | a.d[7]) == 0u;
}

__device__ __forceinline__ void p71_fe_norm_inplace(P71Fe256 &a) {
    if (__builtin_expect(a.d[7] != 0xFFFFFFFFu, 1)) return;
    if ((a.d[2] & a.d[3] & a.d[4] & a.d[5] & a.d[6] & a.d[7]) != 0xFFFFFFFFu) return;
    uint32_t u0, u1, u2, u3, u4, u5, u6, u7, c;
    asm volatile(
        "{\n\t"
        ".reg .u32 _t0,_t1,_t2,_t3,_t4,_t5,_t6,_t7,_c;\n\t"
        "add.cc.u32  _t0, %9,  0x3d1;\n\t"
        "addc.cc.u32 _t1, %10, 1;\n\t"
        "addc.cc.u32 _t2, %11, 0;\n\t"
        "addc.cc.u32 _t3, %12, 0;\n\t"
        "addc.cc.u32 _t4, %13, 0;\n\t"
        "addc.cc.u32 _t5, %14, 0;\n\t"
        "addc.cc.u32 _t6, %15, 0;\n\t"
        "addc.cc.u32 _t7, %16, 0;\n\t"
        "addc.u32    _c,  0,   0;\n\t"
        "mov.u32 %0,_t0; mov.u32 %1,_t1; mov.u32 %2,_t2; mov.u32 %3,_t3;\n\t"
        "mov.u32 %4,_t4; mov.u32 %5,_t5; mov.u32 %6,_t6; mov.u32 %7,_t7;\n\t"
        "mov.u32 %8,_c;\n\t"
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

__device__ __forceinline__ P71Fe256 p71_fe_add(const P71Fe256 &a, const P71Fe256 &b) {
    uint32_t t0, t1, t2, t3, t4, t5, t6, t7, c1;
    asm(
        "{\n\t"
        ".reg .u32 _t0,_t1,_t2,_t3,_t4,_t5,_t6,_t7,_c;\n\t"
        "add.cc.u32  _t0, %9,  %17;\n\t"
        "addc.cc.u32 _t1, %10, %18;\n\t"
        "addc.cc.u32 _t2, %11, %19;\n\t"
        "addc.cc.u32 _t3, %12, %20;\n\t"
        "addc.cc.u32 _t4, %13, %21;\n\t"
        "addc.cc.u32 _t5, %14, %22;\n\t"
        "addc.cc.u32 _t6, %15, %23;\n\t"
        "addc.cc.u32 _t7, %16, %24;\n\t"
        "addc.u32    _c,  0,   0;\n\t"
        "mov.u32 %0,_t0; mov.u32 %1,_t1; mov.u32 %2,_t2; mov.u32 %3,_t3;\n\t"
        "mov.u32 %4,_t4; mov.u32 %5,_t5; mov.u32 %6,_t6; mov.u32 %7,_t7;\n\t"
        "mov.u32 %8,_c;\n\t"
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
    asm(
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
    P71Fe256 r = {{ t0, t1, t2, t3, t4, t5, t6, t7 }};
    p71_fe_norm_inplace(r);
    return r;
}

__device__ __forceinline__ P71Fe256 p71_fe_sub(const P71Fe256 &a, const P71Fe256 &b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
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
        "mov.u32 %2,_t2; mov.u32 %3,_t3; mov.u32 %4,_t4;\n\t"
        "mov.u32 %5,_t5; mov.u32 %6,_t6; mov.u32 %7,_t7;\n\t"
        "}\n\t"
        : "=r"(t0), "=r"(t1), "=r"(t2), "=r"(t3),
          "=r"(t4), "=r"(t5), "=r"(t6), "=r"(t7), "=r"(b2)
        : "r"(a.d[0]), "r"(a.d[1]), "r"(a.d[2]), "r"(a.d[3]),
          "r"(a.d[4]), "r"(a.d[5]), "r"(a.d[6]), "r"(a.d[7]),
          "r"(b.d[0]), "r"(b.d[1]), "r"(b.d[2]), "r"(b.d[3]),
          "r"(b.d[4]), "r"(b.d[5]), "r"(b.d[6]), "r"(b.d[7])
    );
    if (__builtin_expect(b2 != 0u, 0)) {
        asm volatile(
            "sub.cc.u32  %0, %0, 1;\n\t"
            "subc.cc.u32 %1, %1, 0;\n\t"
            "subc.cc.u32 %2, %2, 0;\n\t"
            "subc.cc.u32 %3, %3, 0;\n\t"
            "subc.cc.u32 %4, %4, 0;\n\t"
            "subc.u32    %5, %5, 0;\n\t"
            : "+r"(t2), "+r"(t3), "+r"(t4), "+r"(t5), "+r"(t6), "+r"(t7)
        );
    }
    P71Fe256 r = {{ t0, t1, t2, t3, t4, t5, t6, t7 }};
    return r;
#else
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
    P71Fe256 r = {{ t0, t1, t2, t3, t4, t5, t6, t7 }};
    return r;
#endif
}

/* Fused 3-operand modular double subtraction (a - b - c) mod p -> canonical [0, p-1]
 * Exact for any a in [0, 2^256-1] and canonical b, c in [0, p-1]. */
__device__ __forceinline__ P71Fe256 p71_fe_sub2_norm(const P71Fe256 &a, const P71Fe256 &b, const P71Fe256 &c) {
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
    P71Fe256 r = {{ t0, t1, t2, t3, t4, t5, t6, t7 }};
    p71_fe_norm_inplace(r);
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
    P71Fe256 r = {{ t0, t1, t2, t3, t4, t5, t6, t7 }};
    p71_fe_norm_inplace(r);
    return r;
#endif
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 700)
__device__ __forceinline__ void dev_sel_fe(
    P71Fe256 &dst, const P71Fe256 &a, const P71Fe256 &b, bool pick_a
) {
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        dst.d[w] = pick_a ? a.d[w] : b.d[w];
    }
}
#endif

/* Parity ((u - py) mod p) & 1 without computing difference limbs (u, py in [0, p-1]) */
__device__ __forceinline__ uint32_t dev_fe_sub_yodd(const P71Fe256 &u, const P71Fe256 &py) {
    uint32_t br;
    asm(
        "{\n\t"
        ".reg .u32 _t;\n\t"
        "sub.cc.u32  _t, %1, %9;\n\t"
        "subc.cc.u32 _t, %2, %10;\n\t"
        "subc.cc.u32 _t, %3, %11;\n\t"
        "subc.cc.u32 _t, %4, %12;\n\t"
        "subc.cc.u32 _t, %5, %13;\n\t"
        "subc.cc.u32 _t, %6, %14;\n\t"
        "subc.cc.u32 _t, %7, %15;\n\t"
        "subc.cc.u32 _t, %8, %16;\n\t"
        "subc.u32    %0, 0,  0;\n\t"
        "}\n\t"
        : "=r"(br)
        : "r"(u.d[0]), "r"(u.d[1]), "r"(u.d[2]), "r"(u.d[3]),
          "r"(u.d[4]), "r"(u.d[5]), "r"(u.d[6]), "r"(u.d[7]),
          "r"(py.d[0]), "r"(py.d[1]), "r"(py.d[2]), "r"(py.d[3]),
          "r"(py.d[4]), "r"(py.d[5]), "r"(py.d[6]), "r"(py.d[7])
    );
    return (u.d[0] ^ py.d[0] ^ br) & 1u;
}

template <int DO_NORM>
__device__ __forceinline__ P71Fe256 p71_fe_reduce_512(
    uint32_t t0, uint32_t t1, uint32_t t2, uint32_t t3,
    uint32_t t4, uint32_t t5, uint32_t t6, uint32_t t7,
    uint32_t t8, uint32_t t9, uint32_t t10, uint32_t t11,
    uint32_t t12, uint32_t t13, uint32_t t14, uint32_t t15
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 700)
    uint32_t c1, c2;
    asm(
        "{\n\t"
        ".reg .u16 _l, _h;\n\t"
        ".reg .u32 _a, _b, _lo, _c;\n\t"
        "mov.b32      {_l, _h}, %10;\n\t"
        "mul.wide.u16 _a, _l, 977;\n\tshr.u32 _b, _a, 16;\n\t"
        "mad.wide.u16 _b, _h, 977, _b;\n\tprmt.b32 _lo, _a, _b, 0x5410;\n\t"
        "shr.u32 _c, _b, 16;\n\tadd.cc.u32 %0, %0, _lo;\n\t"
        "mov.b32      {_l, _h}, %11;\n\t"
        "mad.wide.u16 _a, _l, 977, _c;\n\tshr.u32 _b, _a, 16;\n\t"
        "mad.wide.u16 _b, _h, 977, _b;\n\tprmt.b32 _lo, _a, _b, 0x5410;\n\t"
        "shr.u32 _c, _b, 16;\n\taddc.cc.u32 %1, %1, _lo;\n\t"
        "mov.b32      {_l, _h}, %12;\n\t"
        "mad.wide.u16 _a, _l, 977, _c;\n\tshr.u32 _b, _a, 16;\n\t"
        "mad.wide.u16 _b, _h, 977, _b;\n\tprmt.b32 _lo, _a, _b, 0x5410;\n\t"
        "shr.u32 _c, _b, 16;\n\taddc.cc.u32 %2, %2, _lo;\n\t"
        "mov.b32      {_l, _h}, %13;\n\t"
        "mad.wide.u16 _a, _l, 977, _c;\n\tshr.u32 _b, _a, 16;\n\t"
        "mad.wide.u16 _b, _h, 977, _b;\n\tprmt.b32 _lo, _a, _b, 0x5410;\n\t"
        "shr.u32 _c, _b, 16;\n\taddc.cc.u32 %3, %3, _lo;\n\t"
        "mov.b32      {_l, _h}, %14;\n\t"
        "mad.wide.u16 _a, _l, 977, _c;\n\tshr.u32 _b, _a, 16;\n\t"
        "mad.wide.u16 _b, _h, 977, _b;\n\tprmt.b32 _lo, _a, _b, 0x5410;\n\t"
        "shr.u32 _c, _b, 16;\n\taddc.cc.u32 %4, %4, _lo;\n\t"
        "mov.b32      {_l, _h}, %15;\n\t"
        "mad.wide.u16 _a, _l, 977, _c;\n\tshr.u32 _b, _a, 16;\n\t"
        "mad.wide.u16 _b, _h, 977, _b;\n\tprmt.b32 _lo, _a, _b, 0x5410;\n\t"
        "shr.u32 _c, _b, 16;\n\taddc.cc.u32 %5, %5, _lo;\n\t"
        "mov.b32      {_l, _h}, %16;\n\t"
        "mad.wide.u16 _a, _l, 977, _c;\n\tshr.u32 _b, _a, 16;\n\t"
        "mad.wide.u16 _b, _h, 977, _b;\n\tprmt.b32 _lo, _a, _b, 0x5410;\n\t"
        "shr.u32 _c, _b, 16;\n\taddc.cc.u32 %6, %6, _lo;\n\t"
        "mov.b32      {_l, _h}, %17;\n\t"
        "mad.wide.u16 _a, _l, 977, _c;\n\tshr.u32 _b, _a, 16;\n\t"
        "mad.wide.u16 _b, _h, 977, _b;\n\tprmt.b32 _lo, _a, _b, 0x5410;\n\t"
        "shr.u32 _c, _b, 16;\n\taddc.cc.u32 %7, %7, _lo;\n\t"
        "addc.u32     _c, _c, 0;\n\t"
        "add.cc.u32   %1, %1, %10;\n\taddc.cc.u32 %2, %2, %11;\n\t"
        "addc.cc.u32  %3, %3, %12;\n\taddc.cc.u32 %4, %4, %13;\n\t"
        "addc.cc.u32  %5, %5, %14;\n\taddc.cc.u32 %6, %6, %15;\n\t"
        "addc.cc.u32  %7, %7, %16;\n\taddc.cc.u32 %8, _c, %17;\n\t"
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
        ".reg .u16 _l, _h;\n\t"
        ".reg .u32 _a, _b, _w0, _w1, _w2, _m, _cf;\n\t"
        "mov.b32      {_l, _h}, %9;\n\t"
        "mul.wide.u16 _a, _l, 977;\n\tshr.u32 _b, _a, 16;\n\t"
        "mad.wide.u16 _b, _h, 977, _b;\n\tprmt.b32 _w0, _a, _b, 0x5410;\n\t"
        "shr.u32      _w1, _b, 16;\n\tneg.s32 _m, %10;\n\t"
        "and.b32      _m,  _m, 977;\n\tadd.u32 _w1, _w1, _m;\n\t"
        "add.cc.u32   _w1, _w1, %9;\n\taddc.u32 _w2, %10, 0;\n\t"
        "add.cc.u32   %0, %0, _w0;\n\taddc.cc.u32 %1, %1, _w1;\n\t"
        "addc.cc.u32  %2, %2, _w2;\n\taddc.cc.u32 %3, %3, 0;\n\t"
        "addc.cc.u32  %4, %4, 0;\n\taddc.cc.u32 %5, %5, 0;\n\t"
        "addc.cc.u32  %6, %6, 0;\n\taddc.cc.u32 %7, %7, 0;\n\t"
        "addc.u32     _cf, 0, 0;\n\tmov.u32 %8, _cf;\n\t"
        "}\n\t"
        : "+r"(t0), "+r"(t1), "+r"(t2), "+r"(t3),
          "+r"(t4), "+r"(t5), "+r"(t6), "+r"(t7), "=r"(cf)
        : "r"(c1), "r"(c2)
    );
    if (__builtin_expect(cf != 0u, 0)) {
        asm("add.cc.u32  %0, %0, 977;\n\taddc.cc.u32 %1, %1, 1;\n\t"
            "addc.cc.u32 %2, %2, 0;\n\taddc.cc.u32 %3, %3, 0;\n\t"
            "addc.cc.u32 %4, %4, 0;\n\taddc.cc.u32 %5, %5, 0;\n\t"
            "addc.cc.u32 %6, %6, 0;\n\taddc.u32    %7, %7, 0;\n\t"
            : "+r"(t0), "+r"(t1), "+r"(t2), "+r"(t3),
              "+r"(t4), "+r"(t5), "+r"(t6), "+r"(t7));
    }
    P71Fe256 r = {{ t0, t1, t2, t3, t4, t5, t6, t7 }};
    if (DO_NORM) p71_fe_norm_inplace(r);
    return r;
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 750)
    /* Branchless Turing sm_75 IMAD.WIDE fold (< 32 KiB L1I): since 2^32*_c2 + _c1 <= 2^32 + 977,
     * _c2 == 1 => _c1 <= 977 => _c1 + 977*_c2 <= 1954 < 2^32 (0 overflow!). */
    uint32_t r0, r1, r2, r3, r4, r5, r6, r7;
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
    P71Fe256 r = {{ r0, r1, r2, r3, r4, r5, r6, r7 }};
    if (DO_NORM) p71_fe_norm_inplace(r);
    return r;
#else
    uint32_t r0, r1, r2, r3, r4, r5, r6, r7, c3;
    asm(
        "{\n\t"
        ".reg .u64 _e0,_e1,_e2,_e3, _o0,_o1,_o2,_o3, _p, _f;\n\t"
        ".reg .u32 _ce,_co,_c1,_c2,_w1,_w2;\n\t"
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
        "mov.b64     _f,  {%0,  %1};\n\t"
        "mul.wide.u32 _p, _c1,  977;\n\tadd.cc.u64  _f,  _f,  _p;\n\t"
        "addc.u32    _w2, 0,    0;\n\t"
        "mov.b64     {%0, _w1}, _f;\n\t"
        "add.cc.u32  %1,  _w1,  _c1;\n\t"
        "addc.cc.u32 %2,  %2,   _w2;\n\t"
        "addc.u32    %8,  _c2,  _c2;\n\t"
        "}\n\t"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3), "=r"(r4), "=r"(r5), "=r"(r6), "=r"(r7), "=r"(c3)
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
            asm("add.cc.u32  %0, %0, 977;\n\t"
                "addc.cc.u32 %1, %1, 1;\n\t"
                "addc.u32    %2, %2, 0;\n\t"
                : "+r"(r0), "+r"(r1), "+r"(r2));
        }
    }
    P71Fe256 r = {{ r0, r1, r2, r3, r4, r5, r6, r7 }};
    if (DO_NORM) p71_fe_norm_inplace(r);
    return r;
#endif
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 700)
__device__ __forceinline__ void p71_mul128_row_sm61(
    uint32_t &p0, uint32_t &p1, uint32_t &p2, uint32_t &p3,
    uint32_t &p4, uint32_t &p5, uint32_t &p6, uint32_t &p7,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1, uint32_t b2, uint32_t b3
) {
    asm(
        "{\n\t"
        ".reg .u32 _p0,_p1,_p2,_p3,_p4,_p5,_p6,_p7;\n\t"
        "mul.lo.u32     _p0, %8,  %12;\n\tmul.lo.u32     _p1, %9,  %12;\n\t"
        "mul.lo.u32     _p2, %10, %12;\n\tmul.lo.u32     _p3, %11, %12;\n\t"
        "mad.hi.cc.u32  _p1, %8,  %12, _p1;\n\tmadc.hi.cc.u32 _p2, %9,  %12, _p2;\n\t"
        "madc.hi.cc.u32 _p3, %10, %12, _p3;\n\tmadc.hi.u32    _p4, %11, %12, 0;\n\t"
        "mad.lo.cc.u32  _p1, %8,  %13, _p1;\n\tmadc.lo.cc.u32 _p2, %9,  %13, _p2;\n\t"
        "madc.lo.cc.u32 _p3, %10, %13, _p3;\n\tmadc.lo.cc.u32 _p4, %11, %13, _p4;\n\t"
        "addc.u32       _p5, 0,   0;\n\t"
        "mad.hi.cc.u32  _p2, %8,  %13, _p2;\n\tmadc.hi.cc.u32 _p3, %9,  %13, _p3;\n\t"
        "madc.hi.cc.u32 _p4, %10, %13, _p4;\n\tmadc.hi.u32    _p5, %11, %13, _p5;\n\t"
        "mad.lo.cc.u32  _p2, %8,  %14, _p2;\n\tmadc.lo.cc.u32 _p3, %9,  %14, _p3;\n\t"
        "madc.lo.cc.u32 _p4, %10, %14, _p4;\n\tmadc.lo.cc.u32 _p5, %11, %14, _p5;\n\t"
        "addc.u32       _p6, 0,   0;\n\t"
        "mad.hi.cc.u32  _p3, %8,  %14, _p3;\n\tmadc.hi.cc.u32 _p4, %9,  %14, _p4;\n\t"
        "madc.hi.cc.u32 _p5, %10, %14, _p5;\n\tmadc.hi.u32    _p6, %11, %14, _p6;\n\t"
        "mad.lo.cc.u32  _p3, %8,  %15, _p3;\n\tmadc.lo.cc.u32 _p4, %9,  %15, _p4;\n\t"
        "madc.lo.cc.u32 _p5, %10, %15, _p5;\n\tmadc.lo.cc.u32 _p6, %11, %15, _p6;\n\t"
        "addc.u32       _p7, 0,   0;\n\t"
        "mad.hi.cc.u32  _p4, %8,  %15, _p4;\n\tmadc.hi.cc.u32 _p5, %9,  %15, _p5;\n\t"
        "madc.hi.cc.u32 _p6, %10, %15, _p6;\n\tmadc.hi.u32    _p7, %11, %15, _p7;\n\t"
        "mov.u32 %0, _p0; mov.u32 %1, _p1; mov.u32 %2, _p2; mov.u32 %3, _p3;\n\t"
        "mov.u32 %4, _p4; mov.u32 %5, _p5; mov.u32 %6, _p6; mov.u32 %7, _p7;\n\t"
        "}\n\t"
        : "=r"(p0), "=r"(p1), "=r"(p2), "=r"(p3),
          "=r"(p4), "=r"(p5), "=r"(p6), "=r"(p7)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1), "r"(b2), "r"(b3)
    );
}
#endif

#define P71_RP_M0(dst, x, y)     "mul.wide.u32 " dst ", " x ", " y ";\n\t"
#define P71_RP_MACC(dst, x, y)   "mul.wide.u32 _p, " x ", " y ";\n\tadd.cc.u64 " dst ", " dst ", _p;\n\t"
#define P71_RP_MACCC(dst, x, y)  "mul.wide.u32 _p, " x ", " y ";\n\taddc.cc.u64 " dst ", " dst ", _p;\n\t"
#define P71_RP_MACEND(dst, x, y) "mul.wide.u32 _p, " x ", " y ";\n\taddc.u64 " dst ", " dst ", _p;\n\t"
#define P71_RP_MCINIT(dst, x, y) "mul.wide.u32 _p, " x ", " y ";\n\taddc.u64 " dst ", _p, 0;\n\t"

template <int DO_NORM>
__device__ __forceinline__ P71Fe256 p71_fe_mul_tpl(const P71Fe256 &a, const P71Fe256 &b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 700)
    uint32_t a0 = a.d[0], a1 = a.d[1], a2 = a.d[2], a3 = a.d[3];
    uint32_t a4 = a.d[4], a5 = a.d[5], a6 = a.d[6], a7 = a.d[7];
    uint32_t b0 = b.d[0], b1 = b.d[1], b2 = b.d[2], b3 = b.d[3];
    uint32_t b4 = b.d[4], b5 = b.d[5], b6 = b.d[6], b7 = b.d[7];
    uint32_t t0, t1, t2, t3, t4, t5, t6, t7;
    p71_mul128_row_sm61(t0, t1, t2, t3, t4, t5, t6, t7, a0, a1, a2, a3, b0, b1, b2, b3);
    uint32_t sa0, sa1, sa2, sa3, ca, sb0, sb1, sb2, sb3, cb;
    asm("add.cc.u32 %0,%5,%9;\n\taddc.cc.u32 %1,%6,%10;\n\taddc.cc.u32 %2,%7,%11;\n\taddc.cc.u32 %3,%8,%12;\n\taddc.u32 %4,0,0;\n\t"
        : "=r"(sa0), "=r"(sa1), "=r"(sa2), "=r"(sa3), "=r"(ca)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(a4), "r"(a5), "r"(a6), "r"(a7));
    asm("add.cc.u32 %0,%5,%9;\n\taddc.cc.u32 %1,%6,%10;\n\taddc.cc.u32 %2,%7,%11;\n\taddc.cc.u32 %3,%8,%12;\n\taddc.u32 %4,0,0;\n\t"
        : "=r"(sb0), "=r"(sb1), "=r"(sb2), "=r"(sb3), "=r"(cb)
        : "r"(b0), "r"(b1), "r"(b2), "r"(b3), "r"(b4), "r"(b5), "r"(b6), "r"(b7));
    uint32_t t8, t9, t10, t11, t12, t13, t14, t15;
    p71_mul128_row_sm61(t8, t9, t10, t11, t12, t13, t14, t15, a4, a5, a6, a7, b4, b5, b6, b7);
    uint32_t p0, p1, p2, p3, p4, p5, p6, p7;
    p71_mul128_row_sm61(p0, p1, p2, p3, p4, p5, p6, p7, sa0, sa1, sa2, sa3, sb0, sb1, sb2, sb3);
    uint32_t ma = 0u - ca, mb = 0u - cb, p8 = ca & cb;
    uint32_t u0 = sb0 & ma, u1 = sb1 & ma, u2 = sb2 & ma, u3 = sb3 & ma;
    uint32_t v0 = sa0 & mb, v1 = sa1 & mb, v2 = sa2 & mb, v3 = sa3 & mb;
    asm("add.cc.u32 %0,%0,%5;\n\taddc.cc.u32 %1,%1,%6;\n\taddc.cc.u32 %2,%2,%7;\n\taddc.cc.u32 %3,%3,%8;\n\taddc.u32 %4,%4,0;\n\t"
        "add.cc.u32 %0,%0,%9;\n\taddc.cc.u32 %1,%1,%10;\n\taddc.cc.u32 %2,%2,%11;\n\taddc.cc.u32 %3,%3,%12;\n\taddc.u32 %4,%4,0;\n\t"
        : "+r"(p4), "+r"(p5), "+r"(p6), "+r"(p7), "+r"(p8)
        : "r"(u0), "r"(u1), "r"(u2), "r"(u3), "r"(v0), "r"(v1), "r"(v2), "r"(v3));
    uint32_t s0, s1, s2, s3, s4, s5, s6, s7, s8;
    asm("add.cc.u32 %0,%9,%17;\n\taddc.cc.u32 %1,%10,%18;\n\taddc.cc.u32 %2,%11,%19;\n\taddc.cc.u32 %3,%12,%20;\n\t"
        "addc.cc.u32 %4,%13,%21;\n\taddc.cc.u32 %5,%14,%22;\n\taddc.cc.u32 %6,%15,%23;\n\taddc.cc.u32 %7,%16,%24;\n\taddc.u32 %8,0,0;\n\t"
        : "=r"(s0), "=r"(s1), "=r"(s2), "=r"(s3), "=r"(s4), "=r"(s5), "=r"(s6), "=r"(s7), "=r"(s8)
        : "r"(t0), "r"(t1), "r"(t2), "r"(t3), "r"(t4), "r"(t5), "r"(t6), "r"(t7),
          "r"(t8), "r"(t9), "r"(t10), "r"(t11), "r"(t12), "r"(t13), "r"(t14), "r"(t15));
    asm("sub.cc.u32 %0,%0,%9;\n\tsubc.cc.u32 %1,%1,%10;\n\tsubc.cc.u32 %2,%2,%11;\n\tsubc.cc.u32 %3,%3,%12;\n\t"
        "subc.cc.u32 %4,%4,%13;\n\tsubc.cc.u32 %5,%5,%14;\n\tsubc.cc.u32 %6,%6,%15;\n\tsubc.cc.u32 %7,%7,%16;\n\tsubc.u32 %8,%8,%17;\n\t"
        : "+r"(p0), "+r"(p1), "+r"(p2), "+r"(p3), "+r"(p4), "+r"(p5), "+r"(p6), "+r"(p7), "+r"(p8)
        : "r"(s0), "r"(s1), "r"(s2), "r"(s3), "r"(s4), "r"(s5), "r"(s6), "r"(s7), "r"(s8));
    asm("add.cc.u32 %0,%0,%12;\n\taddc.cc.u32 %1,%1,%13;\n\taddc.cc.u32 %2,%2,%14;\n\taddc.cc.u32 %3,%3,%15;\n\t"
        "addc.cc.u32 %4,%4,%16;\n\taddc.cc.u32 %5,%5,%17;\n\taddc.cc.u32 %6,%6,%18;\n\taddc.cc.u32 %7,%7,%19;\n\t"
        "addc.cc.u32 %8,%8,%20;\n\taddc.cc.u32 %9,%9,0;\n\taddc.cc.u32 %10,%10,0;\n\taddc.u32 %11,%11,0;\n\t"
        : "+r"(t4), "+r"(t5), "+r"(t6), "+r"(t7), "+r"(t8), "+r"(t9),
          "+r"(t10), "+r"(t11), "+r"(t12), "+r"(t13), "+r"(t14), "+r"(t15)
        : "r"(p0), "r"(p1), "r"(p2), "r"(p3), "r"(p4), "r"(p5), "r"(p6), "r"(p7), "r"(p8));
    return p71_fe_reduce_512<DO_NORM>(t0, t1, t2, t3, t4, t5, t6, t7,
                                      t8, t9, t10, t11, t12, t13, t14, t15);
#else
    uint32_t t0, t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11, t12, t13, t14, t15;
    asm(
        "{\n\t"
        ".reg .u64 _e0,_e1,_e2,_e3,_e4,_e5,_e6,_e7, _o0,_o1,_o2,_o3,_o4,_o5,_o6, _p;\n\t"
        ".reg .u32 _o15;\n\t"
        ".reg .u32 _el0,_eh0,_el1,_eh1,_el2,_eh2,_el3,_eh3,_el4,_eh4,_el5,_eh5,_el6,_eh6,_el7,_eh7;\n\t"
        ".reg .u32 _ol0,_oh0,_ol1,_oh1,_ol2,_oh2,_ol3,_oh3,_ol4,_oh4,_ol5,_oh5,_ol6,_oh6;\n\t"
        P71_RP_M0("_e0", "%16", "%24") P71_RP_M0("_e1", "%16", "%26") P71_RP_M0("_e2", "%16", "%28") P71_RP_M0("_e3", "%16", "%30")
        P71_RP_MACC("_e1", "%18", "%24") P71_RP_MACCC("_e2", "%18", "%26") P71_RP_MACCC("_e3", "%18", "%28") P71_RP_MCINIT("_e4", "%18", "%30")
        P71_RP_MACC("_e1", "%17", "%25") P71_RP_MACCC("_e2", "%17", "%27") P71_RP_MACCC("_e3", "%17", "%29") P71_RP_MACCC("_e4", "%17", "%31")
        "addc.u64 _e5, 0, 0;\n\t"
        P71_RP_MACC("_e2", "%20", "%24") P71_RP_MACCC("_e3", "%20", "%26") P71_RP_MACCC("_e4", "%20", "%28") P71_RP_MACEND("_e5", "%20", "%30")
        P71_RP_MACC("_e2", "%19", "%25") P71_RP_MACCC("_e3", "%19", "%27") P71_RP_MACCC("_e4", "%19", "%29") P71_RP_MACCC("_e5", "%19", "%31")
        "addc.u64 _e6, 0, 0;\n\t"
        P71_RP_MACC("_e3", "%22", "%24") P71_RP_MACCC("_e4", "%22", "%26") P71_RP_MACCC("_e5", "%22", "%28") P71_RP_MACEND("_e6", "%22", "%30")
        P71_RP_MACC("_e3", "%21", "%25") P71_RP_MACCC("_e4", "%21", "%27") P71_RP_MACCC("_e5", "%21", "%29") P71_RP_MACCC("_e6", "%21", "%31")
        P71_RP_MCINIT("_e7", "%23", "%31")
        P71_RP_MACC("_e4", "%23", "%25") P71_RP_MACCC("_e5", "%23", "%27") P71_RP_MACCC("_e6", "%23", "%29") "addc.u64 _e7, _e7, 0;\n\t"
        P71_RP_M0("_o0", "%16", "%25") P71_RP_M0("_o1", "%16", "%27") P71_RP_M0("_o2", "%16", "%29") P71_RP_M0("_o3", "%16", "%31")
        P71_RP_MACC("_o0", "%17", "%24") P71_RP_MACCC("_o1", "%17", "%26") P71_RP_MACCC("_o2", "%17", "%28") P71_RP_MACCC("_o3", "%17", "%30")
        "addc.u64 _o4, 0, 0;\n\t"
        P71_RP_MACC("_o1", "%18", "%25") P71_RP_MACCC("_o2", "%18", "%27") P71_RP_MACCC("_o3", "%18", "%29") P71_RP_MACEND("_o4", "%18", "%31")
        P71_RP_MACC("_o1", "%19", "%24") P71_RP_MACCC("_o2", "%19", "%26") P71_RP_MACCC("_o3", "%19", "%28") P71_RP_MACCC("_o4", "%19", "%30")
        "addc.u64 _o5, 0, 0;\n\t"
        P71_RP_MACC("_o2", "%20", "%25") P71_RP_MACCC("_o3", "%20", "%27") P71_RP_MACCC("_o4", "%20", "%29") P71_RP_MACEND("_o5", "%20", "%31")
        P71_RP_MACC("_o2", "%21", "%24") P71_RP_MACCC("_o3", "%21", "%26") P71_RP_MACCC("_o4", "%21", "%28") P71_RP_MACCC("_o5", "%21", "%30")
        "addc.u64 _o6, 0, 0;\n\t"
        P71_RP_MACC("_o3", "%22", "%25") P71_RP_MACCC("_o4", "%22", "%27") P71_RP_MACCC("_o5", "%22", "%29") P71_RP_MACEND("_o6", "%22", "%31")
        P71_RP_MACC("_o3", "%23", "%24") P71_RP_MACCC("_o4", "%23", "%26") P71_RP_MACCC("_o5", "%23", "%28") P71_RP_MACCC("_o6", "%23", "%30")
        "addc.u32 _o15, 0, 0;\n\t"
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
    return p71_fe_reduce_512<DO_NORM>(t0, t1, t2, t3, t4, t5, t6, t7,
                                      t8, t9, t10, t11, t12, t13, t14, t15);
#endif
}

template <int DO_NORM>
__device__ __forceinline__ P71Fe256 p71_fe_sqr_tpl(const P71Fe256 &a) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    uint32_t u0, u1, u2, u3, u4, u5, u6, u7, u8, u9, u10, u11, u12, u13, u14, u15;
    asm(
        "{\n\t"
        ".reg .u64 _e1,_e2,_e3,_e4,_e5,_e6, _o0,_o1,_o2,_o3,_o4,_o5,_o6, _p;\n\t"
        ".reg .u32 _e14, _dh0;\n\t"
        ".reg .u32 _el1,_eh1,_el2,_eh2,_el3,_eh3,_el4,_eh4,_el5,_eh5,_el6,_eh6;\n\t"
        ".reg .u32 _ol0,_oh0,_ol1,_oh1,_ol2,_oh2,_ol3,_oh3,_ol4,_oh4,_ol5,_oh5,_ol6,_oh6;\n\t"
        P71_RP_M0("_e1", "%16", "%18") P71_RP_M0("_e2", "%16", "%20") P71_RP_M0("_e3", "%16", "%22")
        P71_RP_MACC("_e2", "%17", "%19") P71_RP_MACCC("_e3", "%17", "%21") P71_RP_MCINIT("_e4", "%17", "%23")
        P71_RP_MACC("_e3", "%18", "%20") P71_RP_MACCC("_e4", "%18", "%22") "addc.u64 _e5, 0, 0;\n\t"
        P71_RP_MACC("_e4", "%19", "%21") P71_RP_MACEND("_e5", "%19", "%23")
        P71_RP_MACC("_e5", "%20", "%22") P71_RP_MCINIT("_e6", "%21", "%23")
        P71_RP_M0("_o0", "%16", "%17") P71_RP_M0("_o1", "%16", "%19") P71_RP_M0("_o2", "%16", "%21") P71_RP_M0("_o3", "%16", "%23")
        P71_RP_MACC("_o1", "%17", "%18") P71_RP_MACCC("_o2", "%17", "%20") P71_RP_MACCC("_o3", "%17", "%22") "addc.u64 _o4, 0, 0;\n\t"
        P71_RP_MACC("_o2", "%18", "%19") P71_RP_MACCC("_o3", "%18", "%21") P71_RP_MACEND("_o4", "%18", "%23")
        P71_RP_MACC("_o3", "%19", "%20") P71_RP_MACCC("_o4", "%19", "%22") "addc.u64 _o5, 0, 0;\n\t"
        P71_RP_MACC("_o4", "%20", "%21") P71_RP_MACEND("_o5", "%20", "%23")
        P71_RP_MACC("_o5", "%21", "%22") P71_RP_MCINIT("_o6", "%22", "%23")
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
        "mov.b64 _o0, {%2, %3};  mov.b64 _o1, {%4, %5};   mov.b64 _o2, {%6, %7};   mov.b64 _o3, {%8, %9};\n\t"
        "mov.b64 _o4, {%10,%11}; mov.b64 _o5, {%12,%13};  mov.b64 _o6, {%14,%15};\n\t"
        "mul.wide.u32 _p, %16, %16;\n\tmov.b64 {%0, _dh0}, _p;\n\t"
        "add.cc.u32 %1, %1, _dh0;\n\t"
        P71_RP_MACCC("_o0", "%17", "%17")
        P71_RP_MACCC("_o1", "%18", "%18")
        P71_RP_MACCC("_o2", "%19", "%19")
        P71_RP_MACCC("_o3", "%20", "%20")
        P71_RP_MACCC("_o4", "%21", "%21")
        P71_RP_MACCC("_o5", "%22", "%22")
        P71_RP_MACEND("_o6", "%23", "%23")
        "mov.b64 {%2, %3},  _o0; mov.b64 {%4, %5},  _o1; mov.b64 {%6, %7},  _o2; mov.b64 {%8, %9}, _o3;\n\t"
        "mov.b64 {%10,%11}, _o4; mov.b64 {%12,%13}, _o5; mov.b64 {%14,%15}, _o6;\n\t"
        "}\n\t"
        : "=r"(u0), "=r"(u1), "=r"(u2), "=r"(u3), "=r"(u4), "=r"(u5), "=r"(u6), "=r"(u7),
          "=r"(u8), "=r"(u9), "=r"(u10), "=r"(u11), "=r"(u12), "=r"(u13), "=r"(u14), "=r"(u15)
        : "r"(a.d[0]), "r"(a.d[1]), "r"(a.d[2]), "r"(a.d[3]),
          "r"(a.d[4]), "r"(a.d[5]), "r"(a.d[6]), "r"(a.d[7])
    );
    return p71_fe_reduce_512<DO_NORM>(u0, u1, u2, u3, u4, u5, u6, u7,
                                      u8, u9, u10, u11, u12, u13, u14, u15);
#else
    uint32_t u0, u1, u2, u3, u4, u5, u6, u7, u8, u9, u10, u11, u12, u13, u14, u15;
    asm(
        "{\n\t"
        ".reg .u32 _u0,_u1,_u2,_u3,_u4,_u5,_u6,_u7,_u8,_u9,_u10,_u11,_u12,_u13,_u14,_u15;\n\t"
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
        "mad.lo.cc.u32  _u7,  %19, %20, _u7;\n\t"
        "madc.lo.cc.u32 _u8,  %19, %21, _u8;\n\t"
        "madc.lo.cc.u32 _u9,  %19, %22, _u9;\n\t"
        "madc.lo.cc.u32 _u10, %19, %23, _u10;\n\t"
        "addc.u32       _u11, 0,   0;\n\t"
        "mad.hi.cc.u32  _u8,  %19, %20, _u8;\n\t"
        "madc.hi.cc.u32 _u9,  %19, %21, _u9;\n\t"
        "madc.hi.cc.u32 _u10, %19, %22, _u10;\n\t"
        "madc.hi.u32    _u11, %19, %23, _u11;\n\t"
        "mad.lo.cc.u32  _u9,  %20, %21, _u9;\n\t"
        "madc.lo.cc.u32 _u10, %20, %22, _u10;\n\t"
        "madc.lo.cc.u32 _u11, %20, %23, _u11;\n\t"
        "addc.u32       _u12, 0,   0;\n\t"
        "mad.hi.cc.u32  _u10, %20, %21, _u10;\n\t"
        "madc.hi.cc.u32 _u11, %20, %22, _u11;\n\t"
        "madc.hi.u32    _u12, %20, %23, _u12;\n\t"
        "mad.lo.cc.u32  _u11, %21, %22, _u11;\n\t"
        "madc.lo.cc.u32 _u12, %21, %23, _u12;\n\t"
        "addc.u32       _u13, 0,   0;\n\t"
        "mad.hi.cc.u32  _u12, %21, %22, _u12;\n\t"
        "madc.hi.u32    _u13, %21, %23, _u13;\n\t"
        "mad.lo.cc.u32  _u13, %22, %23, _u13;\n\t"
        "madc.hi.u32    _u14, %22, %23, 0;\n\t"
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
        "mov.u32 %0,_u0;   mov.u32 %1,_u1;   mov.u32 %2,_u2;   mov.u32 %3,_u3;\n\t"
        "mov.u32 %4,_u4;   mov.u32 %5,_u5;   mov.u32 %6,_u6;   mov.u32 %7,_u7;\n\t"
        "mov.u32 %8,_u8;   mov.u32 %9,_u9;   mov.u32 %10,_u10; mov.u32 %11,_u11;\n\t"
        "mov.u32 %12,_u12; mov.u32 %13,_u13; mov.u32 %14,_u14; mov.u32 %15,_u15;\n\t"
        "}\n\t"
        : "=r"(u0), "=r"(u1), "=r"(u2), "=r"(u3), "=r"(u4), "=r"(u5), "=r"(u6), "=r"(u7),
          "=r"(u8), "=r"(u9), "=r"(u10), "=r"(u11), "=r"(u12), "=r"(u13), "=r"(u14), "=r"(u15)
        : "r"(a.d[0]), "r"(a.d[1]), "r"(a.d[2]), "r"(a.d[3]),
          "r"(a.d[4]), "r"(a.d[5]), "r"(a.d[6]), "r"(a.d[7])
    );
    return p71_fe_reduce_512<DO_NORM>(u0, u1, u2, u3, u4, u5, u6, u7,
                                      u8, u9, u10, u11, u12, u13, u14, u15);
#endif
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 700)
__device__ __noinline__ P71Fe256 p71_fe_mul_sm61_ni(P71Fe256 a, P71Fe256 b) {
    return p71_fe_mul_tpl<0>(a, b);
}
#endif

__device__ __forceinline__ P71Fe256 p71_fe_mul_walk(const P71Fe256 &a, const P71Fe256 &b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 700)
    return p71_fe_mul_sm61_ni(a, b);
#else
    return p71_fe_mul_tpl<0>(a, b);
#endif
}

__device__ __forceinline__ P71Fe256 p71_fe_mul_walk_norm(const P71Fe256 &a, const P71Fe256 &b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 700)
    P71Fe256 r = p71_fe_mul_sm61_ni(a, b);
    p71_fe_norm_inplace(r);
    return r;
#else
    return p71_fe_mul_tpl<1>(a, b);
#endif
}

__device__ __forceinline__ P71Fe256 p71_fe_sqr_walk(const P71Fe256 &a) {
    return p71_fe_sqr_tpl<0>(a);
}

/* ==================== Warp-Cooperative 8-Way 4-Lane SafeGCD30 Batch Inversion ==================== */
#define P71_P_INV30 0x12253531u

__device__ __noinline__ void p71_fe_inv_sg30_4L_8way_smem(
    P71Fe256 *s_roots, uint32_t root_idx, uint32_t num_roots, uint32_t lane
) {
    const int32_t P30[9] = {
        0x3FFFFC2F, 0x3FFFFFFB, 0x3FFFFFFF, 0x3FFFFFFF,
        0x3FFFFFFF, 0x3FFFFFFF, 0x3FFFFFFF, 0x3FFFFFFF, 0xFFFF
    };
    const uint32_t base = lane & ~3u;
    const uint32_t gl   = lane & 3u;
    P71Fe256 a = (gl == 0u && root_idx < num_roots) ? s_roots[root_idx] : p71_fe_one();
    int z_flag = 0;
    if (gl == 0u) {
        p71_fe_norm_inplace(a);
        z_flag = (int)p71_fe_is_zero(a);
        if (z_flag) a = p71_fe_one();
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
     * Drops per-step (u,v,q,r) tracking and cb warp-shuffle; 10.33 SASS insts/step vs 19 baseline. */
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
#define P71_P3A_S0 \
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
#define P71_P3A_S1 \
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
#define P71_P3A_S2 \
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
#define P71_P3A_T3  P71_P3A_S0 P71_P3A_S1 P71_P3A_S2
#define P71_P3A_T15 P71_P3A_T3 P71_P3A_T3 P71_P3A_T3 P71_P3A_T3 P71_P3A_T3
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
            P71_P3A_T15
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
            P71_P3A_T15
            "mov.s32 %0, _c;\n\tmov.s32 %1, _a0;\n\tmov.s32 %2, _b;\n\t"
            "}\n\t"
            : "+r"(c_val), "=r"(A0_2), "=r"(B2)
            : "r"(a0_in2), "r"(g2_lo)
        );
#undef P71_P3A_T15
#undef P71_P3A_T3
#undef P71_P3A_S2
#undef P71_P3A_S1
#undef P71_P3A_S0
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
        int32_t m_raw = (int32_t)(((uint32_t)lo[0] * P71_P_INV30) & 0x3FFFFFFFu);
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
    P71Fe256 out = p71_fe_zero();
    if (gl == 2u && !is_z) {
        if (f8 < 0) {
            int64_t acc = 0;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                acc -= x[i]; x[i] = (int32_t)(acc & 0x3FFFFFFF); acc >>= 30;
            }
            x[8] = (int32_t)(acc - x[8]);
        }
        while (x[8] < 0) {
            int64_t acc = 0;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                acc += (int64_t)x[i] + P30[i]; x[i] = (int32_t)(acc & 0x3FFFFFFF); acc >>= 30;
            }
            x[8] = (int32_t)(acc + x[8] + P30[8]);
        }
        if (x[8] >= 0x10000) {
            int64_t acc = 0;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                acc += (int64_t)x[i] - P30[i]; x[i] = (int32_t)(acc & 0x3FFFFFFF); acc >>= 30;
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
        p71_fe_norm_inplace(out);
    }
    if (gl == 2u && root_idx < num_roots) {
        s_roots[root_idx] = out;
    }
}

__device__ __forceinline__ P71Fe256 p71_fe_shfl_xor(const P71Fe256 &v, int mask) {
    P71Fe256 r;
    #pragma unroll
    for (int i = 0; i < 8; ++i) r.d[i] = __shfl_xor_sync(0xFFFFFFFFu, v.d[i], mask);
    return r;
}

__device__ __forceinline__ P71Fe256 p71_fe_shfl_idx(const P71Fe256 &v, int src_lane) {
    P71Fe256 r;
    #pragma unroll
    for (int i = 0; i < 8; ++i) r.d[i] = __shfl_sync(0xFFFFFFFFu, v.d[i], src_lane);
    return r;
}

template <uint32_t BLOCK_THREADS>
__device__ __forceinline__ P71Fe256 p71_block_batch_inv(
    const P71Fe256 &val,
    P71Fe256 *s_warp_roots
) {
    constexpr uint32_t NUM_WARPS = BLOCK_THREADS / 32u;
    constexpr uint32_t INV_WARPS = (NUM_WARPS + 7u) / 8u;
    const uint32_t tid     = threadIdx.x;
    const uint32_t lane    = tid & 31u;
    const uint32_t warp_id = tid >> 5u;
    const bool odd = ((lane & 1u) != 0u);

    P71Fe256 p1       = p71_fe_shfl_xor(val, 1);
    P71Fe256 pair_val = p1;
    if (!odd) pair_val = p71_fe_mul_walk(val, p1);

    P71Fe256 p2   = p71_fe_shfl_idx(pair_val, (int)((lane ^ 2u) & ~1u));
    P71Fe256 work = p2;
    pair_val      = p71_fe_shfl_idx(pair_val, (int)(lane & ~1u));
    if ((lane & 3u) == 3u) work = p71_fe_mul_walk(pair_val, p2);

    P71Fe256 peer4 = p71_fe_shfl_idx(work, (int)((lane ^ 4u) | 3u));
    if (!odd || ((lane & 7u) == 7u)) work = p71_fe_mul_walk(work, peer4);

    P71Fe256 peer8 = p71_fe_shfl_idx(work, (int)((lane ^ 8u) | 7u));
    if (!odd || ((lane & 15u) == 15u)) work = p71_fe_mul_walk(work, peer8);

    P71Fe256 peer16 = p71_fe_shfl_idx(work, (int)((lane ^ 16u) | 15u));
    if (!odd || (lane == 31u)) work = p71_fe_mul_walk(work, peer16);

    if (lane == 31u) s_warp_roots[warp_id] = work;
    __syncthreads();

    if (warp_id < INV_WARPS) {
        const uint32_t root_idx = warp_id * 8u + (lane >> 2u);
        p71_fe_inv_sg30_4L_8way_smem(s_warp_roots, root_idx, NUM_WARPS, lane);
    }
    __syncthreads();

    if (!odd) work = p71_fe_mul_walk(s_warp_roots[warp_id], work);
    P71Fe256 inv_pair = p71_fe_shfl_idx(work, (int)(lane & ~1u));
    return p71_fe_mul_walk(inv_pair, p1);
}

/* Addition-chain modular inverse a^(p-2) mod p (255 sqr + 15 mul, called ONCE per 2,080 keys!) */
__device__ __noinline__ P71Fe256 p71_fe_inv(P71Fe256 a) {
    p71_fe_norm_inplace(a);
    if (p71_fe_is_zero(a)) return p71_fe_zero();
    P71Fe256 x2  = p71_fe_mul_tpl<0>(p71_fe_sqr_tpl<0>(a), a);
    P71Fe256 x3  = p71_fe_mul_tpl<0>(p71_fe_sqr_tpl<0>(x2), a);
    P71Fe256 t   = x3;
    for (int i = 0; i < 3; ++i) t = p71_fe_sqr_tpl<0>(t);
    P71Fe256 x6  = p71_fe_mul_tpl<0>(t, x3);
    t = x6;
    for (int i = 0; i < 3; ++i) t = p71_fe_sqr_tpl<0>(t);
    P71Fe256 x9  = p71_fe_mul_tpl<0>(t, x3);
    t = x9;
    for (int i = 0; i < 2; ++i) t = p71_fe_sqr_tpl<0>(t);
    P71Fe256 x11 = p71_fe_mul_tpl<0>(t, x2);
    t = x11;
    for (int i = 0; i < 11; ++i) t = p71_fe_sqr_tpl<0>(t);
    P71Fe256 x22 = p71_fe_mul_tpl<0>(t, x11);
    t = x22;
    for (int i = 0; i < 22; ++i) t = p71_fe_sqr_tpl<0>(t);
    P71Fe256 x44 = p71_fe_mul_tpl<0>(t, x22);
    t = x44;
    for (int i = 0; i < 44; ++i) t = p71_fe_sqr_tpl<0>(t);
    P71Fe256 x88 = p71_fe_mul_tpl<0>(t, x44);
    t = x88;
    for (int i = 0; i < 88; ++i) t = p71_fe_sqr_tpl<0>(t);
    P71Fe256 x176 = p71_fe_mul_tpl<0>(t, x88);
    t = x176;
    for (int i = 0; i < 44; ++i) t = p71_fe_sqr_tpl<0>(t);
    t = p71_fe_mul_tpl<0>(t, x44);
    for (int i = 0; i < 3; ++i) t = p71_fe_sqr_tpl<0>(t);
    P71Fe256 x223 = p71_fe_mul_tpl<0>(t, x3);
    t = x223;
    for (int i = 0; i < 23; ++i) t = p71_fe_sqr_tpl<0>(t);
    t = p71_fe_mul_tpl<0>(t, x22);
    for (int i = 0; i < 5; ++i) t = p71_fe_sqr_tpl<0>(t);
    t = p71_fe_mul_tpl<0>(t, a);
    for (int i = 0; i < 3; ++i) t = p71_fe_sqr_tpl<0>(t);
    t = p71_fe_mul_tpl<0>(t, x2);
    for (int i = 0; i < 2; ++i) t = p71_fe_sqr_tpl<0>(t);
    t = p71_fe_mul_tpl<1>(t, a);
    return t;
}

/* ==================== Specialized 33-Byte SHA-256 + 32-Byte RIPEMD-160 ==================== */

__device__ __forceinline__ uint32_t dev_rotr32(uint32_t x, uint32_t n) {
    return __funnelshift_r(x, x, n);
}

__device__ __forceinline__ uint32_t dev_rotl32(uint32_t x, uint32_t n) {
    return __funnelshift_l(x, x, n);
}

__device__ __forceinline__ uint32_t dev_bswap32(uint32_t x) {
    return __byte_perm(x, 0u, 0x0123u);
}

/* 1-instruction PTX LOP3.LUT 3-input boolean primitives (sm_50..sm_120) */
template <uint32_t IMM8>
__device__ __forceinline__ uint32_t dev_lop3(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t r;
    asm("lop3.b32 %0, %1, %2, %3, %4;" : "=r"(r) : "r"(a), "r"(b), "r"(c), "n"(IMM8));
    return r;
}

__device__ __forceinline__ void dev_sha256_pub33_to_le8(
    uint32_t &s0, uint32_t &s1, uint32_t &s2, uint32_t &s3,
    uint32_t &s4, uint32_t &s5, uint32_t &s6, uint32_t &s7,
    uint32_t d0, uint32_t d1, uint32_t d2, uint32_t d3,
    uint32_t d4, uint32_t d5, uint32_t d6, uint32_t d7,
    uint32_t y_odd
) {
    const uint32_t x0 = d7, x1 = d6, x2 = d5, x3 = d4;
    const uint32_t x4 = d3, x5 = d2, x6 = d1, x7 = d0;
    uint32_t w0 = __funnelshift_r(x0, 0x02u | (y_odd & 1u), 8u);
    uint32_t w1 = __funnelshift_r(x1, x0, 8u);
    uint32_t w2 = __funnelshift_r(x2, x1, 8u);
    uint32_t w3 = __funnelshift_r(x3, x2, 8u);
    uint32_t w4 = __funnelshift_r(x4, x3, 8u);
    uint32_t w5 = __funnelshift_r(x5, x4, 8u);
    uint32_t w6 = __funnelshift_r(x6, x5, 8u);
    uint32_t w7 = __funnelshift_r(x7, x6, 8u);
    uint32_t w8 = __funnelshift_r(0x80000000u, x7, 8u);

    /* Round 0 collapsed from compile-time IV constants without lop3 on constants */
    const uint32_t r0_t1 = 0xf377ed68u + w0;
    uint32_t a = 0x6a09e667u, b = 0xbb67ae85u, c = 0x3c6ef372u;
    uint32_t d = 0xa54ff53au + r0_t1;
    uint32_t e = 0x510e527fu, f = 0x9b05688cu, g = 0x1f83d9abu;
    uint32_t h = r0_t1 + 0x08909ae5u;

#define DEV_SHA_S0(v) dev_lop3<0x96u>(dev_rotr32((v), 7u),  dev_rotr32((v), 18u), (v) >> 3)
#define DEV_SHA_S1(v) dev_lop3<0x96u>(dev_rotr32((v), 17u), dev_rotr32((v), 19u), (v) >> 10)
#define DEV_SHA_R(A, B, C, D, E, F, G, H, KW) do { \
    uint32_t _S1 = dev_lop3<0x96u>(dev_rotr32((E), 6u), dev_rotr32((E), 11u), dev_rotr32((E), 25u)); \
    uint32_t _ch = dev_lop3<0xCAu>((E), (F), (G)); \
    uint32_t _t1 = ((H) + (KW)) + _ch + _S1; \
    uint32_t _S0 = dev_lop3<0x96u>(dev_rotr32((A), 2u), dev_rotr32((A), 13u), dev_rotr32((A), 22u)); \
    uint32_t _mj = dev_lop3<0xE8u>((A), (B), (C)); \
    (D) += _t1; \
    (H) = _t1 + _S0 + _mj; \
} while (0)

    /* Rounds 1..8: scalar w1..w8 */
    DEV_SHA_R(h, a, b, c, d, e, f, g, 0x71374491u + w1);
    DEV_SHA_R(g, h, a, b, c, d, e, f, 0xb5c0fbcfu + w2);
    DEV_SHA_R(f, g, h, a, b, c, d, e, 0xe9b5dba5u + w3);
    DEV_SHA_R(e, f, g, h, a, b, c, d, 0x3956c25bu + w4);
    DEV_SHA_R(d, e, f, g, h, a, b, c, 0x59f111f1u + w5);
    DEV_SHA_R(c, d, e, f, g, h, a, b, 0x923f82a4u + w6);
    DEV_SHA_R(b, c, d, e, f, g, h, a, 0xab1c5ed5u + w7);
    DEV_SHA_R(a, b, c, d, e, f, g, h, 0xd807aa98u + w8);

    /* Rounds 9..14: W[9..14] == 0; Round 15: W[15] == 0x108u pre-added */
    DEV_SHA_R(h, a, b, c, d, e, f, g, 0x12835b01u);
    DEV_SHA_R(g, h, a, b, c, d, e, f, 0x243185beu);
    DEV_SHA_R(f, g, h, a, b, c, d, e, 0x550c7dc3u);
    DEV_SHA_R(e, f, g, h, a, b, c, d, 0x72be5d74u);
    DEV_SHA_R(d, e, f, g, h, a, b, c, 0x80deb1feu);
    DEV_SHA_R(c, d, e, f, g, h, a, b, 0x9bdc06a7u);
    DEV_SHA_R(b, c, d, e, f, g, h, a, 0xc19bf27cu);

    /* Rounds 16..31: specialized schedule omitting W[9..14]=0 and folding s0/s1(0x108) */
    w0  += DEV_SHA_S0(w1);                                              DEV_SHA_R(a, b, c, d, e, f, g, h, 0xe49b69c1u + w0);
    w1  += DEV_SHA_S0(w2) + 0x00a50000u;                                DEV_SHA_R(h, a, b, c, d, e, f, g, 0xefbe4786u + w1);
    w2  += DEV_SHA_S0(w3) + DEV_SHA_S1(w0);                             DEV_SHA_R(g, h, a, b, c, d, e, f, 0x0fc19dc6u + w2);
    w3  += DEV_SHA_S0(w4) + DEV_SHA_S1(w1);                             DEV_SHA_R(f, g, h, a, b, c, d, e, 0x240ca1ccu + w3);
    w4  += DEV_SHA_S0(w5) + DEV_SHA_S1(w2);                             DEV_SHA_R(e, f, g, h, a, b, c, d, 0x2de92c6fu + w4);
    w5  += DEV_SHA_S0(w6) + DEV_SHA_S1(w3);                             DEV_SHA_R(d, e, f, g, h, a, b, c, 0x4a7484aau + w5);
    w6  += DEV_SHA_S0(w7) + 0x00000108u + DEV_SHA_S1(w4);               DEV_SHA_R(c, d, e, f, g, h, a, b, 0x5cb0a9dcu + w6);
    w7  += DEV_SHA_S0(w8) + w0 + DEV_SHA_S1(w5);                        DEV_SHA_R(b, c, d, e, f, g, h, a, 0x76f988dau + w7);
    w8  += w1 + DEV_SHA_S1(w6);                                         DEV_SHA_R(a, b, c, d, e, f, g, h, 0x983e5152u + w8);
    uint32_t w9  = w2 + DEV_SHA_S1(w7);                                 DEV_SHA_R(h, a, b, c, d, e, f, g, 0xa831c66du + w9);
    uint32_t w10 = w3 + DEV_SHA_S1(w8);                                 DEV_SHA_R(g, h, a, b, c, d, e, f, 0xb00327c8u + w10);
    uint32_t w11 = w4 + DEV_SHA_S1(w9);                                 DEV_SHA_R(f, g, h, a, b, c, d, e, 0xbf597fc7u + w11);
    uint32_t w12 = w5 + DEV_SHA_S1(w10);                                DEV_SHA_R(e, f, g, h, a, b, c, d, 0xc6e00bf3u + w12);
    uint32_t w13 = w6 + DEV_SHA_S1(w11);                                DEV_SHA_R(d, e, f, g, h, a, b, c, 0xd5a79147u + w13);
    uint32_t w14 = 0x10420023u + w7 + DEV_SHA_S1(w12);                  DEV_SHA_R(c, d, e, f, g, h, a, b, 0x06ca6351u + w14);
    uint32_t w15 = 0x00000108u + DEV_SHA_S0(w0) + w8 + DEV_SHA_S1(w13); DEV_SHA_R(b, c, d, e, f, g, h, a, 0x14292967u + w15);

    /* Rounds 32..63: full 16-register schedule ring with immediate K literals */
    w0  += DEV_SHA_S0(w1 ) + w9  + DEV_SHA_S1(w14); DEV_SHA_R(a, b, c, d, e, f, g, h, 0x27b70a85u + w0);
    w1  += DEV_SHA_S0(w2 ) + w10 + DEV_SHA_S1(w15); DEV_SHA_R(h, a, b, c, d, e, f, g, 0x2e1b2138u + w1);
    w2  += DEV_SHA_S0(w3 ) + w11 + DEV_SHA_S1(w0 ); DEV_SHA_R(g, h, a, b, c, d, e, f, 0x4d2c6dfcu + w2);
    w3  += DEV_SHA_S0(w4 ) + w12 + DEV_SHA_S1(w1 ); DEV_SHA_R(f, g, h, a, b, c, d, e, 0x53380d13u + w3);
    w4  += DEV_SHA_S0(w5 ) + w13 + DEV_SHA_S1(w2 ); DEV_SHA_R(e, f, g, h, a, b, c, d, 0x650a7354u + w4);
    w5  += DEV_SHA_S0(w6 ) + w14 + DEV_SHA_S1(w3 ); DEV_SHA_R(d, e, f, g, h, a, b, c, 0x766a0abbu + w5);
    w6  += DEV_SHA_S0(w7 ) + w15 + DEV_SHA_S1(w4 ); DEV_SHA_R(c, d, e, f, g, h, a, b, 0x81c2c92eu + w6);
    w7  += DEV_SHA_S0(w8 ) + w0  + DEV_SHA_S1(w5 ); DEV_SHA_R(b, c, d, e, f, g, h, a, 0x92722c85u + w7);
    w8  += DEV_SHA_S0(w9 ) + w1  + DEV_SHA_S1(w6 ); DEV_SHA_R(a, b, c, d, e, f, g, h, 0xa2bfe8a1u + w8);
    w9  += DEV_SHA_S0(w10) + w2  + DEV_SHA_S1(w7 ); DEV_SHA_R(h, a, b, c, d, e, f, g, 0xa81a664bu + w9);
    w10 += DEV_SHA_S0(w11) + w3  + DEV_SHA_S1(w8 ); DEV_SHA_R(g, h, a, b, c, d, e, f, 0xc24b8b70u + w10);
    w11 += DEV_SHA_S0(w12) + w4  + DEV_SHA_S1(w9 ); DEV_SHA_R(f, g, h, a, b, c, d, e, 0xc76c51a3u + w11);
    w12 += DEV_SHA_S0(w13) + w5  + DEV_SHA_S1(w10); DEV_SHA_R(e, f, g, h, a, b, c, d, 0xd192e819u + w12);
    w13 += DEV_SHA_S0(w14) + w6  + DEV_SHA_S1(w11); DEV_SHA_R(d, e, f, g, h, a, b, c, 0xd6990624u + w13);
    w14 += DEV_SHA_S0(w15) + w7  + DEV_SHA_S1(w12); DEV_SHA_R(c, d, e, f, g, h, a, b, 0xf40e3585u + w14);
    w15 += DEV_SHA_S0(w0 ) + w8  + DEV_SHA_S1(w13); DEV_SHA_R(b, c, d, e, f, g, h, a, 0x106aa070u + w15);

    w0  += DEV_SHA_S0(w1 ) + w9  + DEV_SHA_S1(w14); DEV_SHA_R(a, b, c, d, e, f, g, h, 0x19a4c116u + w0);
    w1  += DEV_SHA_S0(w2 ) + w10 + DEV_SHA_S1(w15); DEV_SHA_R(h, a, b, c, d, e, f, g, 0x1e376c08u + w1);
    w2  += DEV_SHA_S0(w3 ) + w11 + DEV_SHA_S1(w0 ); DEV_SHA_R(g, h, a, b, c, d, e, f, 0x2748774cu + w2);
    w3  += DEV_SHA_S0(w4 ) + w12 + DEV_SHA_S1(w1 ); DEV_SHA_R(f, g, h, a, b, c, d, e, 0x34b0bcb5u + w3);
    w4  += DEV_SHA_S0(w5 ) + w13 + DEV_SHA_S1(w2 ); DEV_SHA_R(e, f, g, h, a, b, c, d, 0x391c0cb3u + w4);
    w5  += DEV_SHA_S0(w6 ) + w14 + DEV_SHA_S1(w3 ); DEV_SHA_R(d, e, f, g, h, a, b, c, 0x4ed8aa4au + w5);
    w6  += DEV_SHA_S0(w7 ) + w15 + DEV_SHA_S1(w4 ); DEV_SHA_R(c, d, e, f, g, h, a, b, 0x5b9cca4fu + w6);
    w7  += DEV_SHA_S0(w8 ) + w0  + DEV_SHA_S1(w5 ); DEV_SHA_R(b, c, d, e, f, g, h, a, 0x682e6ff3u + w7);
    w8  += DEV_SHA_S0(w9 ) + w1  + DEV_SHA_S1(w6 ); DEV_SHA_R(a, b, c, d, e, f, g, h, 0x748f82eeu + w8);
    w9  += DEV_SHA_S0(w10) + w2  + DEV_SHA_S1(w7 ); DEV_SHA_R(h, a, b, c, d, e, f, g, 0x78a5636fu + w9);
    w10 += DEV_SHA_S0(w11) + w3  + DEV_SHA_S1(w8 ); DEV_SHA_R(g, h, a, b, c, d, e, f, 0x84c87814u + w10);
    w11 += DEV_SHA_S0(w12) + w4  + DEV_SHA_S1(w9 ); DEV_SHA_R(f, g, h, a, b, c, d, e, 0x8cc70208u + w11);
    w12 += DEV_SHA_S0(w13) + w5  + DEV_SHA_S1(w10); DEV_SHA_R(e, f, g, h, a, b, c, d, 0x90befffau + w12);
    w13 += DEV_SHA_S0(w14) + w6  + DEV_SHA_S1(w11); DEV_SHA_R(d, e, f, g, h, a, b, c, 0xa4506cebu + w13);
    w14 += DEV_SHA_S0(w15) + w7  + DEV_SHA_S1(w12); DEV_SHA_R(c, d, e, f, g, h, a, b, 0xbef9a3f7u + w14);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 700)
    /* Round 63 (Pascal sm_61 lacks 3-input IADD3): r63_iv4 absorbs IV[4] into K[63] (-1 IADD/key) */
    w15 += DEV_SHA_S0(w0 ) + w8  + DEV_SHA_S1(w13); DEV_SHA_R(b, c, d, e, f, g, h, a, 0x177fcb71u + w15);
#else
    /* Turing+ (sm_70+): IADD3 fuses (d + t1 + IV[4]) in 1 inst; keep native K[63] schedule */
    w15 += DEV_SHA_S0(w0 ) + w8  + DEV_SHA_S1(w13); DEV_SHA_R(b, c, d, e, f, g, h, a, 0xc67178f2u + w15);
#endif

#undef DEV_SHA_S0
#undef DEV_SHA_S1
#undef DEV_SHA_R

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 700)
    s0 = dev_bswap32(0x18fb93e8u + a);
    s1 = dev_bswap32(0xbb67ae85u + b);
    s2 = dev_bswap32(0x3c6ef372u + c);
    s3 = dev_bswap32(0xa54ff53au + d);
    s4 = dev_bswap32(e);
#else
    s0 = dev_bswap32(0x6a09e667u + a);
    s1 = dev_bswap32(0xbb67ae85u + b);
    s2 = dev_bswap32(0x3c6ef372u + c);
    s3 = dev_bswap32(0xa54ff53au + d);
    s4 = dev_bswap32(0x510e527fu + e);
#endif
    s5 = dev_bswap32(0x9b05688cu + f);
    s6 = dev_bswap32(0x1f83d9abu + g);
    s7 = dev_bswap32(0x5be0cd19u + h);
}

#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 700)
/* 2-way round-by-round interleaved 33-byte SHA-256 for (P + G_j, P - G_j) on Turing+ (sm_70+) */
__device__ __forceinline__ void dev_sha256_pair_pub33_to_le8(
    uint32_t &s0_0, uint32_t &s0_1, uint32_t &s0_2, uint32_t &s0_3,
    uint32_t &s0_4, uint32_t &s0_5, uint32_t &s0_6, uint32_t &s0_7,
    uint32_t &s1_0, uint32_t &s1_1, uint32_t &s1_2, uint32_t &s1_3,
    uint32_t &s1_4, uint32_t &s1_5, uint32_t &s1_6, uint32_t &s1_7,
    const P71Fe256 &xp, uint32_t yp_odd,
    const P71Fe256 &xm, uint32_t ym_odd
) {
    uint32_t w0_0, w0_1, w0_2, w0_3, w0_4, w0_5, w0_6, w0_7, w0_8;
    {
        const uint32_t x0 = xp.d[7], x1 = xp.d[6], x2 = xp.d[5], x3 = xp.d[4];
        const uint32_t x4 = xp.d[3], x5 = xp.d[2], x6 = xp.d[1], x7 = xp.d[0];
        w0_0 = __funnelshift_r(x0, 0x02u | (yp_odd & 1u), 8u);
        w0_1 = __funnelshift_r(x1, x0, 8u);
        w0_2 = __funnelshift_r(x2, x1, 8u);
        w0_3 = __funnelshift_r(x3, x2, 8u);
        w0_4 = __funnelshift_r(x4, x3, 8u);
        w0_5 = __funnelshift_r(x5, x4, 8u);
        w0_6 = __funnelshift_r(x6, x5, 8u);
        w0_7 = __funnelshift_r(x7, x6, 8u);
        w0_8 = __funnelshift_r(0x80000000u, x7, 8u);
    }
    uint32_t w1_0, w1_1, w1_2, w1_3, w1_4, w1_5, w1_6, w1_7, w1_8;
    {
        const uint32_t x0 = xm.d[7], x1 = xm.d[6], x2 = xm.d[5], x3 = xm.d[4];
        const uint32_t x4 = xm.d[3], x5 = xm.d[2], x6 = xm.d[1], x7 = xm.d[0];
        w1_0 = __funnelshift_r(x0, 0x02u | (ym_odd & 1u), 8u);
        w1_1 = __funnelshift_r(x1, x0, 8u);
        w1_2 = __funnelshift_r(x2, x1, 8u);
        w1_3 = __funnelshift_r(x3, x2, 8u);
        w1_4 = __funnelshift_r(x4, x3, 8u);
        w1_5 = __funnelshift_r(x5, x4, 8u);
        w1_6 = __funnelshift_r(x6, x5, 8u);
        w1_7 = __funnelshift_r(x7, x6, 8u);
        w1_8 = __funnelshift_r(0x80000000u, x7, 8u);
    }

    const uint32_t r0_t1_0 = 0xf377ed68u + w0_0;
    const uint32_t r0_t1_1 = 0xf377ed68u + w1_0;
    uint32_t a0 = 0x6a09e667u, b0 = 0xbb67ae85u, c0 = 0x3c6ef372u;
    uint32_t d0 = 0xa54ff53au + r0_t1_0;
    uint32_t e0 = 0x510e527fu, f0 = 0x9b05688cu, g0 = 0x1f83d9abu;
    uint32_t h0 = r0_t1_0 + 0x08909ae5u;

    uint32_t a1 = 0x6a09e667u, b1 = 0xbb67ae85u, c1 = 0x3c6ef372u;
    uint32_t d1 = 0xa54ff53au + r0_t1_1;
    uint32_t e1 = 0x510e527fu, f1 = 0x9b05688cu, g1 = 0x1f83d9abu;
    uint32_t h1 = r0_t1_1 + 0x08909ae5u;

#define DEV_SHA_S0(v) dev_lop3<0x96u>(dev_rotr32((v), 7u),  dev_rotr32((v), 18u), (v) >> 3)
#define DEV_SHA_S1(v) dev_lop3<0x96u>(dev_rotr32((v), 17u), dev_rotr32((v), 19u), (v) >> 10)
#define DEV_SHA_R2(A0, B0, C0, D0, E0, F0, G0, H0, KW0, A1, B1, C1, D1, E1, F1, G1, H1, KW1) do { \
    uint32_t _S1_0 = dev_lop3<0x96u>(dev_rotr32((E0), 6u), dev_rotr32((E0), 11u), dev_rotr32((E0), 25u)); \
    uint32_t _S1_1 = dev_lop3<0x96u>(dev_rotr32((E1), 6u), dev_rotr32((E1), 11u), dev_rotr32((E1), 25u)); \
    uint32_t _ch0  = dev_lop3<0xCAu>((E0), (F0), (G0)); \
    uint32_t _ch1  = dev_lop3<0xCAu>((E1), (F1), (G1)); \
    uint32_t _t1_0 = ((H0) + (KW0)) + _ch0 + _S1_0; \
    uint32_t _t1_1 = ((H1) + (KW1)) + _ch1 + _S1_1; \
    uint32_t _S0_0 = dev_lop3<0x96u>(dev_rotr32((A0), 2u), dev_rotr32((A0), 13u), dev_rotr32((A0), 22u)); \
    uint32_t _S0_1 = dev_lop3<0x96u>(dev_rotr32((A1), 2u), dev_rotr32((A1), 13u), dev_rotr32((A1), 22u)); \
    uint32_t _mj0  = dev_lop3<0xE8u>((A0), (B0), (C0)); \
    uint32_t _mj1  = dev_lop3<0xE8u>((A1), (B1), (C1)); \
    (D0) += _t1_0; \
    (D1) += _t1_1; \
    (H0)  = _t1_0 + _S0_0 + _mj0; \
    (H1)  = _t1_1 + _S0_1 + _mj1; \
} while (0)
#define DEV_SHA_F2(A0, B0, C0, D0, E0, F0, G0, H0, A1, B1, C1, D1, E1, F1, G1, H1, i, i1, i9, i14, K) do { \
    w0_##i += DEV_SHA_S0(w0_##i1) + w0_##i9 + DEV_SHA_S1(w0_##i14); \
    w1_##i += DEV_SHA_S0(w1_##i1) + w1_##i9 + DEV_SHA_S1(w1_##i14); \
    DEV_SHA_R2(A0, B0, C0, D0, E0, F0, G0, H0, (K) + w0_##i, \
               A1, B1, C1, D1, E1, F1, G1, H1, (K) + w1_##i); \
} while (0)

    /* Rounds 1..8 */
    DEV_SHA_R2(h0, a0, b0, c0, d0, e0, f0, g0, 0x71374491u + w0_1, h1, a1, b1, c1, d1, e1, f1, g1, 0x71374491u + w1_1);
    DEV_SHA_R2(g0, h0, a0, b0, c0, d0, e0, f0, 0xb5c0fbcfu + w0_2, g1, h1, a1, b1, c1, d1, e1, f1, 0xb5c0fbcfu + w1_2);
    DEV_SHA_R2(f0, g0, h0, a0, b0, c0, d0, e0, 0xe9b5dba5u + w0_3, f1, g1, h1, a1, b1, c1, d1, e1, 0xe9b5dba5u + w1_3);
    DEV_SHA_R2(e0, f0, g0, h0, a0, b0, c0, d0, 0x3956c25bu + w0_4, e1, f1, g1, h1, a1, b1, c1, d1, 0x3956c25bu + w1_4);
    DEV_SHA_R2(d0, e0, f0, g0, h0, a0, b0, c0, 0x59f111f1u + w0_5, d1, e1, f1, g1, h1, a1, b1, c1, 0x59f111f1u + w1_5);
    DEV_SHA_R2(c0, d0, e0, f0, g0, h0, a0, b0, 0x923f82a4u + w0_6, c1, d1, e1, f1, g1, h1, a1, b1, 0x923f82a4u + w1_6);
    DEV_SHA_R2(b0, c0, d0, e0, f0, g0, h0, a0, 0xab1c5ed5u + w0_7, b1, c1, d1, e1, f1, g1, h1, a1, 0xab1c5ed5u + w1_7);
    DEV_SHA_R2(a0, b0, c0, d0, e0, f0, g0, h0, 0xd807aa98u + w0_8, a1, b1, c1, d1, e1, f1, g1, h1, 0xd807aa98u + w1_8);

    /* Rounds 9..15 */
    DEV_SHA_R2(h0, a0, b0, c0, d0, e0, f0, g0, 0x12835b01u, h1, a1, b1, c1, d1, e1, f1, g1, 0x12835b01u);
    DEV_SHA_R2(g0, h0, a0, b0, c0, d0, e0, f0, 0x243185beu, g1, h1, a1, b1, c1, d1, e1, f1, 0x243185beu);
    DEV_SHA_R2(f0, g0, h0, a0, b0, c0, d0, e0, 0x550c7dc3u, f1, g1, h1, a1, b1, c1, d1, e1, 0x550c7dc3u);
    DEV_SHA_R2(e0, f0, g0, h0, a0, b0, c0, d0, 0x72be5d74u, e1, f1, g1, h1, a1, b1, c1, d1, 0x72be5d74u);
    DEV_SHA_R2(d0, e0, f0, g0, h0, a0, b0, c0, 0x80deb1feu, d1, e1, f1, g1, h1, a1, b1, c1, 0x80deb1feu);
    DEV_SHA_R2(c0, d0, e0, f0, g0, h0, a0, b0, 0x9bdc06a7u, c1, d1, e1, f1, g1, h1, a1, b1, 0x9bdc06a7u);
    DEV_SHA_R2(b0, c0, d0, e0, f0, g0, h0, a0, 0xc19bf27cu, b1, c1, d1, e1, f1, g1, h1, a1, 0xc19bf27cu);

    /* Rounds 16..31 */
    w0_0 += DEV_SHA_S0(w0_1);                                w1_0 += DEV_SHA_S0(w1_1);                                DEV_SHA_R2(a0,b0,c0,d0,e0,f0,g0,h0, 0xe49b69c1u + w0_0, a1,b1,c1,d1,e1,f1,g1,h1, 0xe49b69c1u + w1_0);
    w0_1 += DEV_SHA_S0(w0_2) + 0x00a50000u;                  w1_1 += DEV_SHA_S0(w1_2) + 0x00a50000u;                  DEV_SHA_R2(h0,a0,b0,c0,d0,e0,f0,g0, 0xefbe4786u + w0_1, h1,a1,b1,c1,d1,e1,f1,g1, 0xefbe4786u + w1_1);
    w0_2 += DEV_SHA_S0(w0_3) + DEV_SHA_S1(w0_0);             w1_2 += DEV_SHA_S0(w1_3) + DEV_SHA_S1(w1_0);             DEV_SHA_R2(g0,h0,a0,b0,c0,d0,e0,f0, 0x0fc19dc6u + w0_2, g1,h1,a1,b1,c1,d1,e1,f1, 0x0fc19dc6u + w1_2);
    w0_3 += DEV_SHA_S0(w0_4) + DEV_SHA_S1(w0_1);             w1_3 += DEV_SHA_S0(w1_4) + DEV_SHA_S1(w1_1);             DEV_SHA_R2(f0,g0,h0,a0,b0,c0,d0,e0, 0x240ca1ccu + w0_3, f1,g1,h1,a1,b1,c1,d1,e1, 0x240ca1ccu + w1_3);
    w0_4 += DEV_SHA_S0(w0_5) + DEV_SHA_S1(w0_2);             w1_4 += DEV_SHA_S0(w1_5) + DEV_SHA_S1(w1_2);             DEV_SHA_R2(e0,f0,g0,h0,a0,b0,c0,d0, 0x2de92c6fu + w0_4, e1,f1,g1,h1,a1,b1,c1,d1, 0x2de92c6fu + w1_4);
    w0_5 += DEV_SHA_S0(w0_6) + DEV_SHA_S1(w0_3);             w1_5 += DEV_SHA_S0(w1_6) + DEV_SHA_S1(w1_3);             DEV_SHA_R2(d0,e0,f0,g0,h0,a0,b0,c0, 0x4a7484aau + w0_5, d1,e1,f1,g1,h1,a1,b1,c1, 0x4a7484aau + w1_5);
    w0_6 += DEV_SHA_S0(w0_7) + 0x00000108u + DEV_SHA_S1(w0_4); w1_6 += DEV_SHA_S0(w1_7) + 0x00000108u + DEV_SHA_S1(w1_4); DEV_SHA_R2(c0,d0,e0,f0,g0,h0,a0,b0, 0x5cb0a9dcu + w0_6, c1,d1,e1,f1,g1,h1,a1,b1, 0x5cb0a9dcu + w1_6);
    w0_7 += DEV_SHA_S0(w0_8) + w0_0 + DEV_SHA_S1(w0_5);      w1_7 += DEV_SHA_S0(w1_8) + w1_0 + DEV_SHA_S1(w1_5);      DEV_SHA_R2(b0,c0,d0,e0,f0,g0,h0,a0, 0x76f988dau + w0_7, b1,c1,d1,e1,f1,g1,h1,a1, 0x76f988dau + w1_7);
    w0_8 += w0_1 + DEV_SHA_S1(w0_6);                         w1_8 += w1_1 + DEV_SHA_S1(w1_6);                         DEV_SHA_R2(a0,b0,c0,d0,e0,f0,g0,h0, 0x983e5152u + w0_8, a1,b1,c1,d1,e1,f1,g1,h1, 0x983e5152u + w1_8);
    uint32_t w0_9  = w0_2 + DEV_SHA_S1(w0_7);                uint32_t w1_9  = w1_2 + DEV_SHA_S1(w1_7);                DEV_SHA_R2(h0,a0,b0,c0,d0,e0,f0,g0, 0xa831c66du + w0_9,  h1,a1,b1,c1,d1,e1,f1,g1, 0xa831c66du + w1_9 );
    uint32_t w0_10 = w0_3 + DEV_SHA_S1(w0_8);                uint32_t w1_10 = w1_3 + DEV_SHA_S1(w1_8);                DEV_SHA_R2(g0,h0,a0,b0,c0,d0,e0,f0, 0xb00327c8u + w0_10, g1,h1,a1,b1,c1,d1,e1,f1, 0xb00327c8u + w1_10);
    uint32_t w0_11 = w0_4 + DEV_SHA_S1(w0_9);                uint32_t w1_11 = w1_4 + DEV_SHA_S1(w1_9);                DEV_SHA_R2(f0,g0,h0,a0,b0,c0,d0,e0, 0xbf597fc7u + w0_11, f1,g1,h1,a1,b1,c1,d1,e1, 0xbf597fc7u + w1_11);
    uint32_t w0_12 = w0_5 + DEV_SHA_S1(w0_10);               uint32_t w1_12 = w1_5 + DEV_SHA_S1(w1_10);               DEV_SHA_R2(e0,f0,g0,h0,a0,b0,c0,d0, 0xc6e00bf3u + w0_12, e1,f1,g1,h1,a1,b1,c1,d1, 0xc6e00bf3u + w1_12);
    uint32_t w0_13 = w0_6 + DEV_SHA_S1(w0_11);               uint32_t w1_13 = w1_6 + DEV_SHA_S1(w1_11);               DEV_SHA_R2(d0,e0,f0,g0,h0,a0,b0,c0, 0xd5a79147u + w0_13, d1,e1,f1,g1,h1,a1,b1,c1, 0xd5a79147u + w1_13);
    uint32_t w0_14 = 0x10420023u + w0_7 + DEV_SHA_S1(w0_12); uint32_t w1_14 = 0x10420023u + w1_7 + DEV_SHA_S1(w1_12); DEV_SHA_R2(c0,d0,e0,f0,g0,h0,a0,b0, 0x06ca6351u + w0_14, c1,d1,e1,f1,g1,h1,a1,b1, 0x06ca6351u + w1_14);
    uint32_t w0_15 = 0x00000108u + DEV_SHA_S0(w0_0) + w0_8 + DEV_SHA_S1(w0_13);
    uint32_t w1_15 = 0x00000108u + DEV_SHA_S0(w1_0) + w1_8 + DEV_SHA_S1(w1_13);
    DEV_SHA_R2(b0,c0,d0,e0,f0,g0,h0,a0, 0x14292967u + w0_15, b1,c1,d1,e1,f1,g1,h1,a1, 0x14292967u + w1_15);

    /* Rounds 32..63 */
    DEV_SHA_F2(a0,b0,c0,d0,e0,f0,g0,h0, a1,b1,c1,d1,e1,f1,g1,h1,  0,  1,  9, 14, 0x27b70a85u);
    DEV_SHA_F2(h0,a0,b0,c0,d0,e0,f0,g0, h1,a1,b1,c1,d1,e1,f1,g1,  1,  2, 10, 15, 0x2e1b2138u);
    DEV_SHA_F2(g0,h0,a0,b0,c0,d0,e0,f0, g1,h1,a1,b1,c1,d1,e1,f1,  2,  3, 11,  0, 0x4d2c6dfcu);
    DEV_SHA_F2(f0,g0,h0,a0,b0,c0,d0,e0, f1,g1,h1,a1,b1,c1,d1,e1,  3,  4, 12,  1, 0x53380d13u);
    DEV_SHA_F2(e0,f0,g0,h0,a0,b0,c0,d0, e1,f1,g1,h1,a1,b1,c1,d1,  4,  5, 13,  2, 0x650a7354u);
    DEV_SHA_F2(d0,e0,f0,g0,h0,a0,b0,c0, d1,e1,f1,g1,h1,a1,b1,c1,  5,  6, 14,  3, 0x766a0abbu);
    DEV_SHA_F2(c0,d0,e0,f0,g0,h0,a0,b0, c1,d1,e1,f1,g1,h1,a1,b1,  6,  7, 15,  4, 0x81c2c92eu);
    DEV_SHA_F2(b0,c0,d0,e0,f0,g0,h0,a0, b1,c1,d1,e1,f1,g1,h1,a1,  7,  8,  0,  5, 0x92722c85u);
    DEV_SHA_F2(a0,b0,c0,d0,e0,f0,g0,h0, a1,b1,c1,d1,e1,f1,g1,h1,  8,  9,  1,  6, 0xa2bfe8a1u);
    DEV_SHA_F2(h0,a0,b0,c0,d0,e0,f0,g0, h1,a1,b1,c1,d1,e1,f1,g1,  9, 10,  2,  7, 0xa81a664bu);
    DEV_SHA_F2(g0,h0,a0,b0,c0,d0,e0,f0, g1,h1,a1,b1,c1,d1,e1,f1, 10, 11,  3,  8, 0xc24b8b70u);
    DEV_SHA_F2(f0,g0,h0,a0,b0,c0,d0,e0, f1,g1,h1,a1,b1,c1,d1,e1, 11, 12,  4,  9, 0xc76c51a3u);
    DEV_SHA_F2(e0,f0,g0,h0,a0,b0,c0,d0, e1,f1,g1,h1,a1,b1,c1,d1, 12, 13,  5, 10, 0xd192e819u);
    DEV_SHA_F2(d0,e0,f0,g0,h0,a0,b0,c0, d1,e1,f1,g1,h1,a1,b1,c1, 13, 14,  6, 11, 0xd6990624u);
    DEV_SHA_F2(c0,d0,e0,f0,g0,h0,a0,b0, c1,d1,e1,f1,g1,h1,a1,b1, 14, 15,  7, 12, 0xf40e3585u);
    DEV_SHA_F2(b0,c0,d0,e0,f0,g0,h0,a0, b1,c1,d1,e1,f1,g1,h1,a1, 15,  0,  8, 13, 0x106aa070u);

    DEV_SHA_F2(a0,b0,c0,d0,e0,f0,g0,h0, a1,b1,c1,d1,e1,f1,g1,h1,  0,  1,  9, 14, 0x19a4c116u);
    DEV_SHA_F2(h0,a0,b0,c0,d0,e0,f0,g0, h1,a1,b1,c1,d1,e1,f1,g1,  1,  2, 10, 15, 0x1e376c08u);
    DEV_SHA_F2(g0,h0,a0,b0,c0,d0,e0,f0, g1,h1,a1,b1,c1,d1,e1,f1,  2,  3, 11,  0, 0x2748774cu);
    DEV_SHA_F2(f0,g0,h0,a0,b0,c0,d0,e0, f1,g1,h1,a1,b1,c1,d1,e1,  3,  4, 12,  1, 0x34b0bcb5u);
    DEV_SHA_F2(e0,f0,g0,h0,a0,b0,c0,d0, e1,f1,g1,h1,a1,b1,c1,d1,  4,  5, 13,  2, 0x391c0cb3u);
    DEV_SHA_F2(d0,e0,f0,g0,h0,a0,b0,c0, d1,e1,f1,g1,h1,a1,b1,c1,  5,  6, 14,  3, 0x4ed8aa4au);
    DEV_SHA_F2(c0,d0,e0,f0,g0,h0,a0,b0, c1,d1,e1,f1,g1,h1,a1,b1,  6,  7, 15,  4, 0x5b9cca4fu);
    DEV_SHA_F2(b0,c0,d0,e0,f0,g0,h0,a0, b1,c1,d1,e1,f1,g1,h1,a1,  7,  8,  0,  5, 0x682e6ff3u);
    DEV_SHA_F2(a0,b0,c0,d0,e0,f0,g0,h0, a1,b1,c1,d1,e1,f1,g1,h1,  8,  9,  1,  6, 0x748f82eeu);
    DEV_SHA_F2(h0,a0,b0,c0,d0,e0,f0,g0, h1,a1,b1,c1,d1,e1,f1,g1,  9, 10,  2,  7, 0x78a5636fu);
    DEV_SHA_F2(g0,h0,a0,b0,c0,d0,e0,f0, g1,h1,a1,b1,c1,d1,e1,f1, 10, 11,  3,  8, 0x84c87814u);
    DEV_SHA_F2(f0,g0,h0,a0,b0,c0,d0,e0, f1,g1,h1,a1,b1,c1,d1,e1, 11, 12,  4,  9, 0x8cc70208u);
    DEV_SHA_F2(e0,f0,g0,h0,a0,b0,c0,d0, e1,f1,g1,h1,a1,b1,c1,d1, 12, 13,  5, 10, 0x90befffau);
    DEV_SHA_F2(d0,e0,f0,g0,h0,a0,b0,c0, d1,e1,f1,g1,h1,a1,b1,c1, 13, 14,  6, 11, 0xa4506cebu);
    DEV_SHA_F2(c0,d0,e0,f0,g0,h0,a0,b0, c1,d1,e1,f1,g1,h1,a1,b1, 14, 15,  7, 12, 0xbef9a3f7u);
    DEV_SHA_F2(b0,c0,d0,e0,f0,g0,h0,a0, b1,c1,d1,e1,f1,g1,h1,a1, 15,  0,  8, 13, 0xc67178f2u);

#undef DEV_SHA_F2
#undef DEV_SHA_R2
#undef DEV_SHA_S1
#undef DEV_SHA_S0

    s0_0 = dev_bswap32(0x6a09e667u + a0);
    s0_1 = dev_bswap32(0xbb67ae85u + b0);
    s0_2 = dev_bswap32(0x3c6ef372u + c0);
    s0_3 = dev_bswap32(0xa54ff53au + d0);
    s0_4 = dev_bswap32(0x510e527fu + e0);
    s0_5 = dev_bswap32(0x9b05688cu + f0);
    s0_6 = dev_bswap32(0x1f83d9abu + g0);
    s0_7 = dev_bswap32(0x5be0cd19u + h0);

    s1_0 = dev_bswap32(0x6a09e667u + a1);
    s1_1 = dev_bswap32(0xbb67ae85u + b1);
    s1_2 = dev_bswap32(0x3c6ef372u + c1);
    s1_3 = dev_bswap32(0xa54ff53au + d1);
    s1_4 = dev_bswap32(0x510e527fu + e1);
    s1_5 = dev_bswap32(0x9b05688cu + f1);
    s1_6 = dev_bswap32(0x1f83d9abu + g1);
    s1_7 = dev_bswap32(0x5be0cd19u + h1);
}
#endif

#define DEV_RMD_F0(x,y,z) dev_lop3<0x96u>((x), (y), (z))
#define DEV_RMD_F1(x,y,z) dev_lop3<0xCAu>((x), (y), (z))
#define DEV_RMD_F2(x,y,z) dev_lop3<0x59u>((x), (y), (z))
#define DEV_RMD_F3(x,y,z) dev_lop3<0xE4u>((x), (y), (z))
#define DEV_RMD_F4(x,y,z) dev_lop3<0x2Du>((x), (y), (z))

#define DEV_RMD_R0(F, a, b, c, d, e, s) do { \
    uint32_t _t = dev_rotl32((a) + F((b),(c),(d)), (s)) + (e); \
    (a) = (e); (e) = (d); (d) = dev_rotl32((c), 10u); (c) = (b); (b) = _t; \
} while (0)

#define DEV_RMD_RK(F, a, b, c, d, e, ck, s) do { \
    uint32_t _t = dev_rotl32(((a) + (ck)) + F((b),(c),(d)), (s)) + (e); \
    (a) = (e); (e) = (d); (d) = dev_rotl32((c), 10u); (c) = (b); (b) = _t; \
} while (0)

#define DEV_RMD_RK_NOROT10(F, a, b, c, d, e, ck, s) do { \
    uint32_t _t = dev_rotl32(((a) + (ck)) + F((b),(c),(d)), (s)) + (e); \
    (a) = (e); (e) = (d); (d) = (c); (c) = (b); (b) = _t; \
} while (0)

#define DEV_RMD_RX(F, a, b, c, d, e, xv, s) do { \
    uint32_t _t = dev_rotl32(((a) + (xv)) + F((b),(c),(d)), (s)) + (e); \
    (a) = (e); (e) = (d); (d) = dev_rotl32((c), 10u); (c) = (b); (b) = _t; \
} while (0)

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 700)
#define DEV_RMD_RXK(F, a, b, c, d, e, xv, k, s) do { \
    uint32_t _axk = ((a) + (k)) + (xv); \
    uint32_t _t   = dev_rotl32(_axk + F((b),(c),(d)), (s)) + (e); \
    (a) = (e); (e) = (d); (d) = dev_rotl32((c), 10u); (c) = (b); (b) = _t; \
} while (0)
#else
/* Turing+ IADD3: group the 3 register operands ((a) + (xv) + F) into 1 IADD3 + 1 immediate IADD */
#define DEV_RMD_RXK(F, a, b, c, d, e, xv, k, s) do { \
    uint32_t _t = dev_rotl32((((a) + (xv) + F((b),(c),(d))) + (k)), (s)) + (e); \
    (a) = (e); (e) = (d); (d) = dev_rotl32((c), 10u); (c) = (b); (b) = _t; \
} while (0)
#endif

#define RMD_OP_0( a, b, c, d, e, XP, F, XI, K, S) DEV_RMD_R0 (DEV_RMD_##F, a, b, c, d, e, S)
#define RMD_OP_K( a, b, c, d, e, XP, F, XI, K, S) DEV_RMD_RK (DEV_RMD_##F, a, b, c, d, e, K, S)
#define RMD_OP_KN(a, b, c, d, e, XP, F, XI, K, S) DEV_RMD_RK_NOROT10(DEV_RMD_##F, a, b, c, d, e, K, S)
#define RMD_OP_X( a, b, c, d, e, XP, F, XI, K, S) DEV_RMD_RX (DEV_RMD_##F, a, b, c, d, e, XP##XI, S)
#define RMD_OP_XK(a, b, c, d, e, XP, F, XI, K, S) DEV_RMD_RXK(DEV_RMD_##F, a, b, c, d, e, XP##XI, K, S)

#define DEV_RMD_STEPS_2_TO_76(STEP_2, STEP_L76) do { \
    /*  2 */ STEP_2(X,  F0, 2, 0u,          15u, XK, F4, 7, 0x50a28be6u,  9u); \
    /*  3 */ STEP_2(X,  F0, 3, 0u,          12u, XK, F4, 0, 0x50a28be6u, 11u); \
    /*  4 */ STEP_2(X,  F0, 4, 0u,           5u, K,  F4, 0, 0x50a28be6u, 13u); \
    /*  5 */ STEP_2(X,  F0, 5, 0u,           8u, XK, F4, 2, 0x50a28be6u, 15u); \
    /*  6 */ STEP_2(X,  F0, 6, 0u,           7u, K,  F4, 0, 0x50a28be6u, 15u); \
    /*  7 */ STEP_2(X,  F0, 7, 0u,           9u, XK, F4, 4, 0x50a28be6u,  5u); \
    /*  8 */ STEP_2(K,  F0, 0, 0x00000080u, 11u, K,  F4, 0, 0x50a28be6u,  7u); \
    /*  9 */ STEP_2(0,  F0, 0, 0u,          13u, XK, F4, 6, 0x50a28be6u,  7u); \
    /* 10 */ STEP_2(0,  F0, 0, 0u,          14u, K,  F4, 0, 0x50a28be6u,  8u); \
    /* 11 */ STEP_2(0,  F0, 0, 0u,          15u, K,  F4, 0, 0x50a28c66u, 11u); \
    /* 12 */ STEP_2(0,  F0, 0, 0u,           6u, XK, F4, 1, 0x50a28be6u, 14u); \
    /* 13 */ STEP_2(0,  F0, 0, 0u,           7u, K,  F4, 0, 0x50a28be6u, 14u); \
    /* 14 */ STEP_2(K,  F0, 0, 0x00000100u,  9u, XK, F4, 3, 0x50a28be6u, 12u); \
    /* 15 */ STEP_2(0,  F0, 0, 0u,           8u, K,  F4, 0, 0x50a28be6u,  6u); \
    /* 16 */ STEP_2(XK, F1, 7, 0x5a827999u,  7u, XK, F3, 6, 0x5c4dd124u,  9u); \
    /* 17 */ STEP_2(XK, F1, 4, 0x5a827999u,  6u, K,  F3, 0, 0x5c4dd124u, 13u); \
    /* 18 */ STEP_2(K,  F1, 0, 0x5a827999u,  8u, XK, F3, 3, 0x5c4dd124u, 15u); \
    /* 19 */ STEP_2(XK, F1, 1, 0x5a827999u, 13u, XK, F3, 7, 0x5c4dd124u,  7u); \
    /* 20 */ STEP_2(K,  F1, 0, 0x5a827999u, 11u, XK, F3, 0, 0x5c4dd124u, 12u); \
    /* 21 */ STEP_2(XK, F1, 6, 0x5a827999u,  9u, K,  F3, 0, 0x5c4dd124u,  8u); \
    /* 22 */ STEP_2(K,  F1, 0, 0x5a827999u,  7u, XK, F3, 5, 0x5c4dd124u,  9u); \
    /* 23 */ STEP_2(XK, F1, 3, 0x5a827999u, 15u, K,  F3, 0, 0x5c4dd124u, 11u); \
    /* 24 */ STEP_2(K,  F1, 0, 0x5a827999u,  7u, K,  F3, 0, 0x5c4dd224u,  7u); \
    /* 25 */ STEP_2(XK, F1, 0, 0x5a827999u, 12u, K,  F3, 0, 0x5c4dd124u,  7u); \
    /* 26 */ STEP_2(K,  F1, 0, 0x5a827999u, 15u, K,  F3, 0, 0x5c4dd1a4u, 12u); \
    /* 27 */ STEP_2(XK, F1, 5, 0x5a827999u,  9u, K,  F3, 0, 0x5c4dd124u,  7u); \
    /* 28 */ STEP_2(XK, F1, 2, 0x5a827999u, 11u, XK, F3, 4, 0x5c4dd124u,  6u); \
    /* 29 */ STEP_2(K,  F1, 0, 0x5a827a99u,  7u, K,  F3, 0, 0x5c4dd124u, 15u); \
    /* 30 */ STEP_2(K,  F1, 0, 0x5a827999u, 13u, XK, F3, 1, 0x5c4dd124u, 13u); \
    /* 31 */ STEP_2(K,  F1, 0, 0x5a827a19u, 12u, XK, F3, 2, 0x5c4dd124u, 11u); \
    /* 32 */ STEP_2(XK, F2, 3, 0x6ed9eba1u, 11u, K,  F2, 0, 0x6d703ef3u,  9u); \
    /* 33 */ STEP_2(K,  F2, 0, 0x6ed9eba1u, 13u, XK, F2, 5, 0x6d703ef3u,  7u); \
    /* 34 */ STEP_2(K,  F2, 0, 0x6ed9eca1u,  6u, XK, F2, 1, 0x6d703ef3u, 15u); \
    /* 35 */ STEP_2(XK, F2, 4, 0x6ed9eba1u,  7u, XK, F2, 3, 0x6d703ef3u, 11u); \
    /* 36 */ STEP_2(K,  F2, 0, 0x6ed9eba1u, 14u, XK, F2, 7, 0x6d703ef3u,  8u); \
    /* 37 */ STEP_2(K,  F2, 0, 0x6ed9eba1u,  9u, K,  F2, 0, 0x6d703ff3u,  6u); \
    /* 38 */ STEP_2(K,  F2, 0, 0x6ed9ec21u, 13u, XK, F2, 6, 0x6d703ef3u,  6u); \
    /* 39 */ STEP_2(XK, F2, 1, 0x6ed9eba1u, 15u, K,  F2, 0, 0x6d703ef3u, 14u); \
    /* 40 */ STEP_2(XK, F2, 2, 0x6ed9eba1u, 14u, K,  F2, 0, 0x6d703ef3u, 12u); \
    /* 41 */ STEP_2(XK, F2, 7, 0x6ed9eba1u,  8u, K,  F2, 0, 0x6d703f73u, 13u); \
    /* 42 */ STEP_2(XK, F2, 0, 0x6ed9eba1u, 13u, K,  F2, 0, 0x6d703ef3u,  5u); \
    /* 43 */ STEP_2(XK, F2, 6, 0x6ed9eba1u,  6u, XK, F2, 2, 0x6d703ef3u, 14u); \
    /* 44 */ STEP_2(K,  F2, 0, 0x6ed9eba1u,  5u, K,  F2, 0, 0x6d703ef3u, 13u); \
    /* 45 */ STEP_2(K,  F2, 0, 0x6ed9eba1u, 12u, XK, F2, 0, 0x6d703ef3u, 13u); \
    /* 46 */ STEP_2(XK, F2, 5, 0x6ed9eba1u,  7u, XK, F2, 4, 0x6d703ef3u,  7u); \
    /* 47 */ STEP_2(K,  F2, 0, 0x6ed9eba1u,  5u, K,  F2, 0, 0x6d703ef3u,  5u); \
    /* 48 */ STEP_2(XK, F3, 1, 0x8f1bbcdcu, 11u, K,  F1, 0, 0x7a6d7769u, 15u); \
    /* 49 */ STEP_2(K,  F3, 0, 0x8f1bbcdcu, 12u, XK, F1, 6, 0x7a6d76e9u,  5u); \
    /* 50 */ STEP_2(K,  F3, 0, 0x8f1bbcdcu, 14u, XK, F1, 4, 0x7a6d76e9u,  8u); \
    /* 51 */ STEP_2(K,  F3, 0, 0x8f1bbcdcu, 15u, XK, F1, 1, 0x7a6d76e9u, 11u); \
    /* 52 */ STEP_2(XK, F3, 0, 0x8f1bbcdcu, 14u, XK, F1, 3, 0x7a6d76e9u, 14u); \
    /* 53 */ STEP_2(K,  F3, 0, 0x8f1bbd5cu, 15u, K,  F1, 0, 0x7a6d76e9u, 14u); \
    /* 54 */ STEP_2(K,  F3, 0, 0x8f1bbcdcu,  9u, K,  F1, 0, 0x7a6d76e9u,  6u); \
    /* 55 */ STEP_2(XK, F3, 4, 0x8f1bbcdcu,  8u, XK, F1, 0, 0x7a6d76e9u, 14u); \
    /* 56 */ STEP_2(K,  F3, 0, 0x8f1bbcdcu,  9u, XK, F1, 5, 0x7a6d76e9u,  6u); \
    /* 57 */ STEP_2(XK, F3, 3, 0x8f1bbcdcu, 14u, K,  F1, 0, 0x7a6d76e9u,  9u); \
    /* 58 */ STEP_2(XK, F3, 7, 0x8f1bbcdcu,  5u, XK, F1, 2, 0x7a6d76e9u, 12u); \
    /* 59 */ STEP_2(K,  F3, 0, 0x8f1bbcdcu,  6u, K,  F1, 0, 0x7a6d76e9u,  9u); \
    /* 60 */ STEP_2(K,  F3, 0, 0x8f1bbddcu,  8u, K,  F1, 0, 0x7a6d76e9u, 12u); \
    /* 61 */ STEP_2(XK, F3, 5, 0x8f1bbcdcu,  6u, XK, F1, 7, 0x7a6d76e9u,  5u); \
    /* 62 */ STEP_2(XK, F3, 6, 0x8f1bbcdcu,  5u, K,  F1, 0, 0x7a6d76e9u, 15u); \
    /* 63 */ STEP_2(XK, F3, 2, 0x8f1bbcdcu, 12u, K,  F1, 0, 0x7a6d77e9u,  8u); \
    /* 64 */ STEP_2(XK, F4, 4, 0xa953fd4eu,  9u, 0,  F0, 0, 0u,          8u); \
    /* 65 */ STEP_2(XK, F4, 0, 0xa953fd4eu, 15u, 0,  F0, 0, 0u,          5u); \
    /* 66 */ STEP_2(XK, F4, 5, 0xa953fd4eu,  5u, 0,  F0, 0, 0u,         12u); \
    /* 67 */ STEP_2(K,  F4, 0, 0xa953fd4eu, 11u, X,  F0, 4, 0u,          9u); \
    /* 68 */ STEP_2(XK, F4, 7, 0xa953fd4eu,  6u, X,  F0, 1, 0u,         12u); \
    /* 69 */ STEP_2(K,  F4, 0, 0xa953fd4eu,  8u, X,  F0, 5, 0u,          5u); \
    /* 70 */ STEP_2(XK, F4, 2, 0xa953fd4eu, 13u, K,  F0, 0, 0x00000080u, 14u); \
    /* 71 */ STEP_2(K,  F4, 0, 0xa953fd4eu, 12u, X,  F0, 7, 0u,          6u); \
    /* 72 */ STEP_2(K,  F4, 0, 0xa953fe4eu,  5u, X,  F0, 6, 0u,          8u); \
    /* 73 */ STEP_2(XK, F4, 1, 0xa953fd4eu, 12u, X,  F0, 2, 0u,         13u); \
    /* 74 */ STEP_2(XK, F4, 3, 0xa953fd4eu, 13u, 0,  F0, 0, 0u,          6u); \
    /* 75 */ STEP_2(K,  F4, 0, 0xa953fdceu, 14u, KN, F0, 0, 0x00000100u,  5u); \
    /* 76 */ STEP_L76(KN, F4, 0, 0xa953fd4eu, 11u); \
} while (0)

__device__ __forceinline__ bool dev_ripemd160_finish_le8(
    uint32_t al, uint32_t bl, uint32_t cl, uint32_t dl, uint32_t el,
    uint32_t ar, uint32_t br, uint32_t cr, uint32_t dr, uint32_t er,
    uint32_t x_0, uint32_t x_3, uint32_t x_6
) {
    /* Complete deferred dl/dr rotl10 + 3 Left steps (77..79) + 4 Right steps (76..79) on 2^-32 pass path */
    dl = dev_rotl32(dl, 10u);
    dr = dev_rotl32(dr, 10u);
    DEV_RMD_RXK(DEV_RMD_F4, al, bl, cl, dl, el, x_6, 0xa953fd4eu,  8u);
    DEV_RMD_RK (DEV_RMD_F4, al, bl, cl, dl, el,      0xa953fd4eu,  5u);
    DEV_RMD_RK (DEV_RMD_F4, al, bl, cl, dl, el,      0xa953fd4eu,  6u);

    DEV_RMD_RX (DEV_RMD_F0, ar, br, cr, dr, er, x_0, 15u);
    DEV_RMD_RX (DEV_RMD_F0, ar, br, cr, dr, er, x_3, 13u);
    DEV_RMD_R0 (DEV_RMD_F0, ar, br, cr, dr, er,      11u);
    DEV_RMD_R0 (DEV_RMD_F0, ar, br, cr, dr, er,      11u);

    return ((0xefcdab89u + cl + dr) == c_target_w[0]) &&
           ((0x98badcfeu + dl + er) == c_target_w[1]) &&
           ((0xc3d2e1f0u + al + br) == c_target_w[3]) &&
           ((0x67452301u + bl + cr) == c_target_w[4]);
}

__device__ __forceinline__ bool dev_ripemd160_match_le8(
    uint32_t x_0, uint32_t x_1, uint32_t x_2, uint32_t x_3,
    uint32_t x_4, uint32_t x_5, uint32_t x_6, uint32_t x_7
) {
    /* Step 0 folded without lop3 on IV constants */
    uint32_t al = 0xc3d2e1f0u;
    uint32_t bl = dev_rotl32(0xce8a4602u + x_0, 11u) + 0xc3d2e1f0u;
    uint32_t cl = 0xefcdab89u;
    uint32_t dl = 0xeb73fa62u;
    uint32_t el = 0x10325476u;

    uint32_t ar = 0xc3d2e1f0u;
    uint32_t br = dev_rotl32(0xc81a035du + x_5, 8u) + 0xc3d2e1f0u;
    uint32_t cr = 0xefcdab89u;
    uint32_t dr = 0xeb73fa62u;
    uint32_t er = 0x10325476u;

    /* Step 1 folded without lop3 on step-1 constants, then pairwise interleaved steps 2..75 + Left 76 (153 steps total) */
    {
        uint32_t tl = dev_rotl32((0xc3d2e1f0u + x_1) + (bl ^ 0x04be51ebu), 14u) + 0x10325476u;
        al = 0x10325476u; el = 0xeb73fa62u; dl = 0x36ae27bfu; cl = bl; bl = tl;
        uint32_t tr = dev_rotl32(0x14756ed6u + (br ^ 0xffcdaf9du), 9u) + 0x10325476u;
        ar = 0x10325476u; er = 0xeb73fa62u; dr = 0x36ae27bfu; cr = br; br = tr;
    }

#define RMD_1_PAIR(LT, LF, LX, LK, LS, RT, RF, RX, RK, RS) do { \
    RMD_OP_##LT(al, bl, cl, dl, el, x_, LF, LX, LK, LS); \
    RMD_OP_##RT(ar, br, cr, dr, er, x_, RF, RX, RK, RS); \
} while (0)
#define RMD_1_L76(LT, LF, LX, LK, LS) \
    RMD_OP_##LT(al, bl, cl, dl, el, x_, LF, LX, LK, LS)

    DEV_RMD_STEPS_2_TO_76(RMD_1_PAIR, RMD_1_L76);

#undef RMD_1_L76
#undef RMD_1_PAIR

    /* 153-step T_2 fast-reject: el_{80} = rotl32(bl, 10), ar_{80} = rotl32(br, 10) */
    if (__builtin_expect((dev_rotl32(bl, 10u) + dev_rotl32(br, 10u)) != c_target_w2_sub, 1)) {
        return false;
    }

    return dev_ripemd160_finish_le8(al, bl, cl, dl, el, ar, br, cr, dr, er, x_0, x_3, x_6);
}

#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 700)
/* 4-chain (L0, R0, L1, R1) interleaved 153-step T_2 early-reject RIPEMD-160 on Turing+ */
__device__ __forceinline__ uint32_t dev_ripemd160_match_pair_le8(
    uint32_t x0_0, uint32_t x0_1, uint32_t x0_2, uint32_t x0_3,
    uint32_t x0_4, uint32_t x0_5, uint32_t x0_6, uint32_t x0_7,
    uint32_t x1_0, uint32_t x1_1, uint32_t x1_2, uint32_t x1_3,
    uint32_t x1_4, uint32_t x1_5, uint32_t x1_6, uint32_t x1_7
) {
    uint32_t al0 = 0xc3d2e1f0u, bl0 = dev_rotl32(0xce8a4602u + x0_0, 11u) + 0xc3d2e1f0u, cl0 = 0xefcdab89u, dl0 = 0xeb73fa62u, el0 = 0x10325476u;
    uint32_t ar0 = 0xc3d2e1f0u, br0 = dev_rotl32(0xc81a035du + x0_5,  8u) + 0xc3d2e1f0u, cr0 = 0xefcdab89u, dr0 = 0xeb73fa62u, er0 = 0x10325476u;
    uint32_t al1 = 0xc3d2e1f0u, bl1 = dev_rotl32(0xce8a4602u + x1_0, 11u) + 0xc3d2e1f0u, cl1 = 0xefcdab89u, dl1 = 0xeb73fa62u, el1 = 0x10325476u;
    uint32_t ar1 = 0xc3d2e1f0u, br1 = dev_rotl32(0xc81a035du + x1_5,  8u) + 0xc3d2e1f0u, cr1 = 0xefcdab89u, dr1 = 0xeb73fa62u, er1 = 0x10325476u;

    {
        uint32_t tl0 = dev_rotl32((0xc3d2e1f0u + x0_1) + (bl0 ^ 0x04be51ebu), 14u) + 0x10325476u;
        uint32_t tr0 = dev_rotl32(0x14756ed6u + (br0 ^ 0xffcdaf9du), 9u) + 0x10325476u;
        uint32_t tl1 = dev_rotl32((0xc3d2e1f0u + x1_1) + (bl1 ^ 0x04be51ebu), 14u) + 0x10325476u;
        uint32_t tr1 = dev_rotl32(0x14756ed6u + (br1 ^ 0xffcdaf9du), 9u) + 0x10325476u;
        al0 = 0x10325476u; el0 = 0xeb73fa62u; dl0 = 0x36ae27bfu; cl0 = bl0; bl0 = tl0;
        ar0 = 0x10325476u; er0 = 0xeb73fa62u; dr0 = 0x36ae27bfu; cr0 = br0; br0 = tr0;
        al1 = 0x10325476u; el1 = 0xeb73fa62u; dl1 = 0x36ae27bfu; cl1 = bl1; bl1 = tl1;
        ar1 = 0x10325476u; er1 = 0xeb73fa62u; dr1 = 0x36ae27bfu; cr1 = br1; br1 = tr1;
    }

#define RMD_2_QUAD(LT, LF, LX, LK, LS, RT, RF, RX, RK, RS) do { \
    RMD_OP_##LT(al0, bl0, cl0, dl0, el0, x0_, LF, LX, LK, LS); \
    RMD_OP_##RT(ar0, br0, cr0, dr0, er0, x0_, RF, RX, RK, RS); \
    RMD_OP_##LT(al1, bl1, cl1, dl1, el1, x1_, LF, LX, LK, LS); \
    RMD_OP_##RT(ar1, br1, cr1, dr1, er1, x1_, RF, RX, RK, RS); \
} while (0)
#define RMD_2_L76(LT, LF, LX, LK, LS) do { \
    RMD_OP_##LT(al0, bl0, cl0, dl0, el0, x0_, LF, LX, LK, LS); \
    RMD_OP_##LT(al1, bl1, cl1, dl1, el1, x1_, LF, LX, LK, LS); \
} while (0)

    DEV_RMD_STEPS_2_TO_76(RMD_2_QUAD, RMD_2_L76);

#undef RMD_2_L76
#undef RMD_2_QUAD

    bool m0 = ((dev_rotl32(bl0, 10u) + dev_rotl32(br0, 10u)) == c_target_w2_sub);
    bool m1 = ((dev_rotl32(bl1, 10u) + dev_rotl32(br1, 10u)) == c_target_w2_sub);
    if (__builtin_expect(!(m0 || m1), 1)) {
        return 0u;
    }

    uint32_t hit = 0u;
    if (m0 && dev_ripemd160_finish_le8(al0, bl0, cl0, dl0, el0, ar0, br0, cr0, dr0, er0, x0_0, x0_3, x0_6)) {
        hit |= 1u;
    }
    if (m1 && dev_ripemd160_finish_le8(al1, bl1, cl1, dl1, el1, ar1, br1, cr1, dr1, er1, x1_0, x1_3, x1_6)) {
        hit |= 2u;
    }
    return hit;
}
#endif

#undef DEV_RMD_STEPS_2_TO_76
#undef RMD_OP_0
#undef RMD_OP_K
#undef RMD_OP_KN
#undef RMD_OP_X
#undef RMD_OP_XK
#undef DEV_RMD_R0
#undef DEV_RMD_RK
#undef DEV_RMD_RK_NOROT10
#undef DEV_RMD_RX
#undef DEV_RMD_RXK
#undef DEV_RMD_F0
#undef DEV_RMD_F1
#undef DEV_RMD_F2
#undef DEV_RMD_F3
#undef DEV_RMD_F4

__device__ __forceinline__ bool dev_hash160_match_limbs(
    uint32_t d0, uint32_t d1, uint32_t d2, uint32_t d3,
    uint32_t d4, uint32_t d5, uint32_t d6, uint32_t d7,
    uint32_t y_odd
) {
    uint32_t s0, s1, s2, s3, s4, s5, s6, s7;
    dev_sha256_pub33_to_le8(s0, s1, s2, s3, s4, s5, s6, s7,
                            d0, d1, d2, d3, d4, d5, d6, d7, y_odd);
    return dev_ripemd160_match_le8(s0, s1, s2, s3, s4, s5, s6, s7);
}

__device__ __forceinline__ bool dev_hash160_match_pub33(const P71Fe256 &x, uint32_t y_odd) {
    return dev_hash160_match_limbs(x.d[0], x.d[1], x.d[2], x.d[3],
                                   x.d[4], x.d[5], x.d[6], x.d[7], y_odd);
}

#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 700)
__device__ __forceinline__ uint32_t dev_hash160_match_pair_pub33(
    const P71Fe256 &xp, uint32_t yp_odd,
    const P71Fe256 &xm, uint32_t ym_odd
) {
    uint32_t s0_0, s0_1, s0_2, s0_3, s0_4, s0_5, s0_6, s0_7;
    uint32_t s1_0, s1_1, s1_2, s1_3, s1_4, s1_5, s1_6, s1_7;
    dev_sha256_pair_pub33_to_le8(
        s0_0, s0_1, s0_2, s0_3, s0_4, s0_5, s0_6, s0_7,
        s1_0, s1_1, s1_2, s1_3, s1_4, s1_5, s1_6, s1_7,
        xp, yp_odd, xm, ym_odd
    );
    return dev_ripemd160_match_pair_le8(
        s0_0, s0_1, s0_2, s0_3, s0_4, s0_5, s0_6, s0_7,
        s1_0, s1_1, s1_2, s1_3, s1_4, s1_5, s1_6, s1_7
    );
}
#endif

__device__ __forceinline__ void dev_u256_add_u128(
    uint32_t out[8],
    const uint32_t base[8],
    uint64_t lo,
    uint64_t hi
) {
    uint64_t c = (uint64_t)base[0] + (uint32_t)lo; out[0] = (uint32_t)c; c >>= 32;
    c += (uint64_t)base[1] + (uint32_t)(lo >> 32); out[1] = (uint32_t)c; c >>= 32;
    c += (uint64_t)base[2] + (uint32_t)hi;         out[2] = (uint32_t)c; c >>= 32;
    c += (uint64_t)base[3] + (uint32_t)(hi >> 32); out[3] = (uint32_t)c; c >>= 32;
    #pragma unroll
    for (int i = 4; i < 8; ++i) {
        c += (uint64_t)base[i]; out[i] = (uint32_t)c; c >>= 32;
    }
}

__device__ __forceinline__ void dev_u256_add_i64(uint32_t out[8], const uint32_t base[8], int64_t delta) {
    if (delta >= 0) {
        uint64_t v = (uint64_t)delta;
        uint64_t c = (uint64_t)base[0] + (uint32_t)v; out[0] = (uint32_t)c; c >>= 32;
        c += (uint64_t)base[1] + (uint32_t)(v >> 32); out[1] = (uint32_t)c; c >>= 32;
        #pragma unroll
        for (int i = 2; i < 8; ++i) {
            c += (uint64_t)base[i]; out[i] = (uint32_t)c; c >>= 32;
        }
    } else {
        uint64_t v = (uint64_t)(-delta);
        uint32_t v0 = (uint32_t)v, v1 = (uint32_t)(v >> 32);
        uint64_t br = (base[0] < v0) ? 1ULL : 0ULL;
        out[0] = base[0] - v0;
        uint64_t rhs1 = (uint64_t)v1 + br;
        br = ((uint64_t)base[1] < rhs1) ? 1ULL : 0ULL;
        out[1] = (uint32_t)((uint64_t)base[1] - rhs1);
        #pragma unroll
        for (int i = 2; i < 8; ++i) {
            uint64_t av = (uint64_t)base[i];
            out[i] = (uint32_t)(av - br);
            br = (av < br) ? 1ULL : 0ULL;
        }
    }
}

__device__ __noinline__ void dev_report_hit_global(
    P71FoundBuf    *d_found,
    const uint32_t *g_center,
    int64_t         delta
) {
    if (atomicCAS(&d_found->found, 0u, 1u) == 0u) {
        uint32_t base[8], k[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) base[i] = g_center[i];
        dev_u256_add_i64(k, base, delta);
        #pragma unroll
        for (int i = 0; i < 8; ++i) d_found->key_d[i] = k[i];
    }
}

/* ==================== Fast GPU Anchor Initialization Kernel ==================== */

__device__ __forceinline__ void p71_jac_add_aff(
    P71Fe256       &rx,
    P71Fe256       &ry,
    P71Fe256       &rz,
    const P71Fe256 &qx,
    const P71Fe256 &qy
) {
    P71Fe256 z1z1 = p71_fe_sqr_tpl<0>(rz);
    P71Fe256 u2   = p71_fe_mul_tpl<0>(qx, z1z1);
    P71Fe256 s2   = p71_fe_mul_tpl<0>(qy, p71_fe_mul_tpl<0>(rz, z1z1));
    P71Fe256 h    = p71_fe_sub(u2, rx);
    p71_fe_norm_inplace(h);
    P71Fe256 r    = p71_fe_sub(s2, ry);
    p71_fe_norm_inplace(r);

    if (__builtin_expect(p71_fe_is_zero(h), 0)) {
        if (p71_fe_is_zero(r)) {
            /* Point doubling in Jacobian coordinates (a = 0) */
            P71Fe256 yy   = p71_fe_sqr_tpl<0>(ry);
            P71Fe256 yyyy = p71_fe_sqr_tpl<0>(yy);
            P71Fe256 xx   = p71_fe_sqr_tpl<0>(rx);
            P71Fe256 m    = p71_fe_add(p71_fe_add(xx, xx), xx);
            P71Fe256 s2v  = p71_fe_mul_tpl<0>(rx, yy);
            P71Fe256 s    = p71_fe_add(s2v, s2v);
            s             = p71_fe_add(s, s);
            P71Fe256 x3   = p71_fe_sub(p71_fe_sqr_tpl<0>(m), p71_fe_add(s, s));
            p71_fe_norm_inplace(x3);
            P71Fe256 y8   = p71_fe_add(yyyy, yyyy);
            y8            = p71_fe_add(y8, y8);
            y8            = p71_fe_add(y8, y8);
            P71Fe256 y3   = p71_fe_sub(p71_fe_mul_tpl<0>(m, p71_fe_sub(s, x3)), y8);
            p71_fe_norm_inplace(y3);
            P71Fe256 z3   = p71_fe_mul_tpl<0>(p71_fe_add(ry, ry), rz);
            p71_fe_norm_inplace(z3);
            rx = x3; ry = y3; rz = z3;
        }
        return;
    }

    P71Fe256 hh  = p71_fe_sqr_tpl<0>(h);
    P71Fe256 hhh = p71_fe_mul_tpl<0>(h, hh);
    P71Fe256 v   = p71_fe_mul_tpl<0>(rx, hh);
    P71Fe256 x3  = p71_fe_sub(p71_fe_sub(p71_fe_sqr_tpl<0>(r), hhh), p71_fe_add(v, v));
    p71_fe_norm_inplace(x3);
    P71Fe256 y3  = p71_fe_sub(p71_fe_mul_tpl<0>(r, p71_fe_sub(v, x3)), p71_fe_mul_tpl<0>(ry, hhh));
    p71_fe_norm_inplace(y3);
    P71Fe256 z3  = p71_fe_mul_tpl<0>(rz, h);
    p71_fe_norm_inplace(z3);
    rx = x3; ry = y3; rz = z3;
}

__global__ __launch_bounds__(P71_DEV_THR, 1)
void k_p71_init_anchors(
    P71AffPt *d_anchors,
    uint32_t *d_center_keys,
    uint32_t  active_threads,
    uint64_t  lane_span
) {
    __shared__ P71Fe256 s_warp_roots[P71_DEV_THR / 32u];
    uint32_t tid = blockIdx.x * P71_DEV_THR + threadIdx.x;
    P71Fe256 rx = c_p0_x;
    P71Fe256 ry = c_p0_y;
    P71Fe256 rz = p71_fe_one();

    if (tid < active_threads && tid > 0u) {
        uint32_t bits = tid;
        for (uint32_t b = 0u; b < P71_LANE_POW_BITS && bits != 0u; ++b) {
            if (bits & 1u) {
                p71_jac_add_aff(rx, ry, rz, c_lane_pow_x[b], c_lane_pow_y[b]);
            }
            bits >>= 1;
        }
    }

    p71_fe_norm_inplace(rz);
    bool     rz_zero = p71_fe_is_zero(rz);
    P71Fe256 rz_safe = rz_zero ? p71_fe_one() : rz;
    P71Fe256 zinv    = p71_block_batch_inv<P71_DEV_THR>(rz_safe, s_warp_roots);
    if (__builtin_expect(rz_zero, 0)) zinv = p71_fe_zero();
    P71Fe256 z2   = p71_fe_sqr_tpl<0>(zinv);
    P71Fe256 z3   = p71_fe_mul_tpl<0>(z2, zinv);
    P71Fe256 ax   = p71_fe_mul_tpl<1>(rx, z2);
    P71Fe256 ay   = p71_fe_mul_tpl<1>(ry, z3);

    d_anchors[tid].x   = ax;
    d_anchors[tid].y   = ay;
    d_anchors[tid].inf = rz_zero ? 1u : 0u;

    uint32_t base[8], ck[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) base[i] = c_k0[i];
    if (tid < active_threads) {
        uint64_t lo = (uint64_t)tid * lane_span;
        uint64_t hi = __umul64hi((uint64_t)tid, lane_span);
        dev_u256_add_u128(ck, base, lo, hi);
    } else {
        #pragma unroll
        for (int i = 0; i < 8; ++i) ck[i] = base[i];
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) d_center_keys[tid * 8u + (uint32_t)i] = ck[i];
}

/* ==================== Main P2PKH On-Chip SMEM Symmetric Fan-Out Kernel ==================== */

#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 700)
__device__ __forceinline__ void p71_check_sym_pair(
    const P71Fe256 &px,
    const P71Fe256 &py,
    const P71Fe256 &gx,
    const P71Fe256 &gy,
    const P71Fe256 &inv_j,
    int             j,
    uint32_t        step,
    uint32_t        tid,
    const uint32_t *d_center_keys,
    P71FoundBuf    *d_found
) {
    P71Fe256 s_sum = p71_fe_add(px, gx);

    /* P + G_j: lambda = (gy - py) * inv_j */
    P71Fe256 lp     = p71_fe_mul_walk(p71_fe_sub(gy, py), inv_j);
    P71Fe256 xp     = p71_fe_sub(p71_fe_sqr_walk(lp), s_sum);
    p71_fe_norm_inplace(xp);
    uint32_t yp_odd = dev_fe_sub_yodd(p71_fe_mul_walk_norm(lp, p71_fe_sub(px, xp)), py);

    /* P - G_j: L = (gy + py) * inv_j = -lambda_m => xm = L^2 - s_sum, ym = L*(xm - px) - py */
    P71Fe256 lm     = p71_fe_mul_walk(p71_fe_add(gy, py), inv_j);
    P71Fe256 xm     = p71_fe_sub(p71_fe_sqr_walk(lm), s_sum);
    p71_fe_norm_inplace(xm);
    uint32_t ym_odd = dev_fe_sub_yodd(p71_fe_mul_walk_norm(lm, p71_fe_sub(xm, px)), py);

    uint32_t hit_mask = dev_hash160_match_pair_pub33(xp, yp_odd, xm, ym_odd);
    if (__builtin_expect(hit_mask != 0u, 0)) {
        if (hit_mask & 1u) {
            dev_report_hit_global(d_found, d_center_keys + tid * 8u,
                                  (int64_t)step * (int64_t)P71_DEV_BATCH_KEYS + (int64_t)(j + 1));
        }
        if (hit_mask & 2u) {
            dev_report_hit_global(d_found, d_center_keys + tid * 8u,
                                  (int64_t)step * (int64_t)P71_DEV_BATCH_KEYS - (int64_t)(j + 1));
        }
    }
}

__device__ __forceinline__ P71Fe256 p71_eval_q_safe(const P71Fe256 &px, int c) {
    P71Fe256 u_c = p71_fe_sub(px, c_mid_x[c]);
    P71Fe256 q_c = p71_fe_sub(p71_fe_sqr_walk(u_c), c_hdiff2[c]);
    p71_fe_norm_inplace(q_c);
    if (__builtin_expect(p71_fe_is_zero(q_c), 0)) q_c = p71_fe_one();
    return q_c;
}

__device__ __forceinline__ void p71_unwind_and_check_pair_sm75(
    const P71Fe256 &px,
    const P71Fe256 &py,
    const P71Fe256 &pref_c,
    P71Fe256       &inv_acc,
    int             c,
    bool            lane_active,
    uint32_t        step,
    uint32_t        tid,
    const uint32_t *d_center_keys,
    P71FoundBuf    *d_found
) {
    const int j0 = 2 * c;
    const int j1 = j0 + 1;
    P71Fe256 gx0 = c_Gx[j0];
    P71Fe256 gx1 = c_Gx[j1];
    /* Both c_Gx[j] and px are strictly canonical in [0, p-1], so p71_fe_sub is already in [0, p-1]! */
    P71Fe256 dx0 = p71_fe_sub(gx0, px);
    P71Fe256 dx1 = p71_fe_sub(gx1, px);
    bool z0 = p71_fe_is_zero(dx0);
    bool z1 = p71_fe_is_zero(dx1);
    P71Fe256 inv0, inv1;
    if (__builtin_expect(!z0 && !z1, 1)) {
        P71Fe256 inv_qc = p71_fe_mul_walk(inv_acc, pref_c);
        inv0 = p71_fe_mul_walk(inv_qc, dx1);
        inv1 = p71_fe_mul_walk(inv_qc, dx0);
        P71Fe256 q_c = p71_fe_mul_walk(dx0, dx1);
        inv_acc = p71_fe_mul_walk(inv_acc, q_c);
    } else {
        z0 = true;
        z1 = true;
        inv0 = p71_fe_zero();
        inv1 = p71_fe_zero();
    }
    if (__builtin_expect(lane_active && !z1, 1)) {
        p71_check_sym_pair(px, py, gx1, c_Gy[j1], inv1, j1, step, tid, d_center_keys, d_found);
    }
    if (__builtin_expect(lane_active && !z0, 1)) {
        p71_check_sym_pair(px, py, gx0, c_Gy[j0], inv0, j0, step, tid, d_center_keys, d_found);
    }
}
#endif

__global__ __launch_bounds__(P71_DEV_THR, P71_DEV_BLK)
void k_p71_scan_fanout(
    P71AffPt    *d_anchors,
    uint32_t    *d_center_keys, /* 8 u32 words per thread */
    uint32_t     active_threads,
    uint32_t     steps_per_call,
    P71FoundBuf *d_found
) {
    static_assert((P71_DEV_M % 2u) == 0u && P71_DEV_M >= 2u && P71_DEV_M <= P71_MAX_M,
                  "P71_DEV_M must be even in [2, P71_MAX_M]");
    static_assert(P71_DEV_BBLK >= 1u && P71_DEV_BBLK <= 3u && (P71_DEV_H % P71_DEV_BBLK) == 0u,
                  "P71_DEV_H must be divisible by P71_DEV_BBLK in [1, 3]");
    extern __shared__ uint32_t s_dyn_pref[];
    uint32_t (*s_pref)[P71_DEV_THR] = (uint32_t (*)[P71_DEV_THR])s_dyn_pref;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 700)
    __shared__ P71Fe256 s_warp_roots[P71_DEV_THR / 32u];
    __shared__ uint32_t s_stop;

    const uint32_t ltid = threadIdx.x;
    if (ltid == 0u) {
        s_stop = d_found->found;
    }
    __syncthreads();
    if (s_stop != 0u) return;

    const uint32_t tid         = blockIdx.x * P71_DEV_THR + ltid;
    const bool     lane_active = (tid < active_threads);

    P71Fe256 px = lane_active ? d_anchors[tid].x : c_p0_x;
    P71Fe256 py = lane_active ? d_anchors[tid].y : c_p0_y;
    p71_fe_norm_inplace(px);
    p71_fe_norm_inplace(py);
    uint32_t steps_done = 0u;

    for (uint32_t step = 0u; step < steps_per_call; ++step) {
        /* Pascal (sm_61): Multi-pair block-product prefix tree (NB - 1 SMEM slots -> 2 blocks/SM) */
        P71Fe256 acc = p71_fe_sub(c_step_x, px);
        p71_fe_norm_inplace(acc);
        if (__builtin_expect(p71_fe_is_zero(acc), 0)) acc = p71_fe_one();

        #pragma unroll
        for (uint32_t b = 0u; b < P71_DEV_NB; ++b) {
            if (b > 0u) {
                const uint32_t base_r = (b - 1u) * 8u;
                #pragma unroll
                for (uint32_t w = 0u; w < 8u; ++w) {
                    s_pref[base_r + w][ltid] = acc.d[w];
                }
            }
            #pragma unroll
            for (uint32_t r = 0u; r < P71_DEV_BBLK; ++r) {
                const uint32_t c = b * P71_DEV_BBLK + r;
                P71Fe256 u_c = p71_fe_sub(px, c_mid_x[c]);
                P71Fe256 q_c = p71_fe_sub(p71_fe_sqr_walk(u_c), c_hdiff2[c]);
                p71_fe_norm_inplace(q_c);
                if (__builtin_expect(p71_fe_is_zero(q_c), 0)) q_c = p71_fe_one();
                acc = p71_fe_mul_walk(acc, q_c);
            }
        }

        if (ltid == 0u) s_stop = d_found->found;
        P71Fe256 inv_acc  = p71_block_batch_inv<P71_DEV_THR>(acc, s_warp_roots);
        P71Fe256 inv_even = p71_fe_zero();

        #pragma unroll 1
        for (int j = (int)P71_DEV_M - 1; j >= 0; --j) {
            P71Fe256 gx   = c_Gx[j];
            P71Fe256 dx_j = p71_fe_sub(gx, px);
            p71_fe_norm_inplace(dx_j);
            bool     z_j  = p71_fe_is_zero(dx_j);
            P71Fe256 inv_j;
            if ((j & 1) != 0) {
                const int c = j >> 1;
                const int b = c / (int)P71_DEV_BBLK;
                const int r = c - b * (int)P71_DEV_BBLK;
                P71Fe256 pref_c;
                if (b > 0) {
                    const uint32_t slot_base = (uint32_t)(b - 1) * 8u;
                    #pragma unroll
                    for (uint32_t w = 0u; w < 8u; ++w) {
                        pref_c.d[w] = s_pref[slot_base + w][ltid];
                    }
                } else {
                    pref_c = p71_fe_sub(c_step_x, px);
                    p71_fe_norm_inplace(pref_c);
                    if (__builtin_expect(p71_fe_is_zero(pref_c), 0)) pref_c = p71_fe_one();
                }
                for (int rr = 0; rr < r; ++rr) {
                    const int c_sub = b * (int)P71_DEV_BBLK + rr;
                    P71Fe256 u_s = p71_fe_sub(px, c_mid_x[c_sub]);
                    P71Fe256 q_s = p71_fe_sub(p71_fe_sqr_walk(u_s), c_hdiff2[c_sub]);
                    p71_fe_norm_inplace(q_s);
                    if (__builtin_expect(p71_fe_is_zero(q_s), 0)) q_s = p71_fe_one();
                    pref_c = p71_fe_mul_walk(pref_c, q_s);
                }
                P71Fe256 d0 = p71_fe_sub(c_Gx[j - 1], px);
                p71_fe_norm_inplace(d0);
                bool z0 = p71_fe_is_zero(d0);
                if (__builtin_expect(z_j || z0, 0)) {
                    inv_j    = p71_fe_zero();
                    inv_even = p71_fe_zero();
                } else {
                    P71Fe256 inv_qc = p71_fe_mul_walk(inv_acc, pref_c);
                    inv_j    = p71_fe_mul_walk(inv_qc, d0);
                    inv_even = p71_fe_mul_walk(inv_qc, dx_j);
                    P71Fe256 q_c = p71_fe_mul_walk(d0, dx_j);
                    inv_acc = p71_fe_mul_walk(inv_acc, q_c);
                }
            } else {
                inv_j = inv_even;
                if (__builtin_expect(p71_fe_is_zero(inv_j), 0)) z_j = true;
            }

            if (__builtin_expect(lane_active, 1)) {
                const int c_end = (j == 0) ? 3 : 2;
                #pragma unroll 1
                for (int c = 0; c < c_end; ++c) {
                    uint32_t cd0, cd1, cd2, cd3, cd4, cd5, cd6, cd7, cy_odd;
                    bool do_hash = true;
                    if (c < 2) {
                        if (__builtin_expect(z_j, 0)) {
                            do_hash = false;
                        } else {
                            P71Fe256 gy = c_Gy[j];
                            P71Fe256 dy;
                            if (c == 0) {
                                dy = p71_fe_sub(gy, py);
                            } else {
                                dy = p71_fe_add(gy, py);
                            }
                            P71Fe256 lam   = p71_fe_mul_walk(dy, inv_j);
                            P71Fe256 s_sum = p71_fe_add(px, c_Gx[j]);
                            P71Fe256 xo    = p71_fe_sub(p71_fe_sqr_walk(lam), s_sum);
                            p71_fe_norm_inplace(xo);
                            P71Fe256 sub_a, sub_b;
                            dev_sel_fe(sub_a, px, xo, c == 0);
                            dev_sel_fe(sub_b, xo, px, c == 0);
                            P71Fe256 dxy = p71_fe_sub(sub_a, sub_b);
                            cy_odd = dev_fe_sub_yodd(p71_fe_mul_walk_norm(lam, dxy), py);
                            cd0 = xo.d[0]; cd1 = xo.d[1]; cd2 = xo.d[2]; cd3 = xo.d[3];
                            cd4 = xo.d[4]; cd5 = xo.d[5]; cd6 = xo.d[6]; cd7 = xo.d[7];
                        }
                    } else {
                        cd0 = px.d[0]; cd1 = px.d[1]; cd2 = px.d[2]; cd3 = px.d[3];
                        cd4 = px.d[4]; cd5 = px.d[5]; cd6 = px.d[6]; cd7 = px.d[7];
                        cy_odd = py.d[0] & 1u;
                    }
                    if (__builtin_expect(do_hash, 1)) {
                        if (__builtin_expect(dev_hash160_match_limbs(cd0, cd1, cd2, cd3,
                                                                     cd4, cd5, cd6, cd7, cy_odd), 0)) {
                            int32_t off32 = (c == 0) ? (j + 1) : ((c == 1) ? -(j + 1) : 0);
                            dev_report_hit_global(d_found, d_center_keys + tid * 8u,
                                                  (int64_t)step * (int64_t)P71_DEV_BATCH_KEYS + (int64_t)off32);
                        }
                    }
                }
            }
        }

        P71Fe256 lam_s = p71_fe_mul_walk(p71_fe_sub(c_step_y, py), inv_acc);
        P71Fe256 nx    = p71_fe_sub2_norm(p71_fe_sqr_walk(lam_s), px, c_step_x);
        P71Fe256 ny    = p71_fe_sub(p71_fe_mul_walk(lam_s, p71_fe_sub(px, nx)), py);
        p71_fe_norm_inplace(ny);
        px = nx;
        py = ny;
        steps_done = step + 1u;

        if (__builtin_expect(s_stop != 0u, 0)) break;
    }
#else
    __shared__ P71Fe256 s_warp_roots[P71_DEV_THR / 32u];
    __shared__ uint32_t s_stop;

    const uint32_t ltid = threadIdx.x;
    if (ltid == 0u) {
        s_stop = d_found->found;
    }
    __syncthreads();
    if (s_stop != 0u) return;

    const uint32_t tid         = blockIdx.x * P71_DEV_THR + ltid;
    const bool     lane_active = (tid < active_threads);

    P71Fe256 px = lane_active ? d_anchors[tid].x : c_p0_x;
    P71Fe256 py = lane_active ? d_anchors[tid].y : c_p0_y;
    p71_fe_norm_inplace(px);
    p71_fe_norm_inplace(py);
    uint32_t steps_done = 0u;

    for (uint32_t step = 0u; step < steps_per_call; ++step) {
        /* 1. Check center point P */
        if (lane_active) {
            if (__builtin_expect(dev_hash160_match_pub33(px, py.d[0] & 1u), 0)) {
                dev_report_hit_global(d_found, d_center_keys + tid * 8u,
                                      (int64_t)step * (int64_t)P71_DEV_BATCH_KEYS);
            }
        }

        /* 2. Multi-pair block-product prefix tree in conflict-free transposed SMEM:
         *    stores 1 SMEM slot per B_blk midpoint pairs (12 keys/slot at B_blk=3),
         *    eliding b=0 (pref_0 = c_step_x - px) so M=48 (97 keys/step) fits in
         *    28.1 KiB SMEM/CTA (2 blocks/SM on 64 KiB Turing/Ampere+). */
        P71Fe256 acc = p71_fe_sub(c_step_x, px);
        if (__builtin_expect(p71_fe_is_zero(acc), 0)) acc = p71_fe_one();

        #pragma unroll
        for (uint32_t b = 0u; b < P71_DEV_NB; ++b) {
            if (b > 0u) {
                const uint32_t base_r = (b - 1u) * 8u;
                #pragma unroll
                for (uint32_t w = 0u; w < 8u; ++w) {
                    s_pref[base_r + w][ltid] = acc.d[w];
                }
            }
            #pragma unroll
            for (uint32_t r = 0u; r < P71_DEV_BBLK; ++r) {
                const uint32_t c = b * P71_DEV_BBLK + r;
                acc = p71_fe_mul_walk(acc, p71_eval_q_safe(px, (int)c));
            }
        }

        /* 3. Warp-cooperative butterfly + 8-way 4-lane SafeGCD30 across block */
        if (ltid == 0u) s_stop = d_found->found;
        P71Fe256 inv_acc = p71_block_batch_inv<P71_DEV_THR>(acc, s_warp_roots);

        /* 4. Backward super-block sweep b = NB-1..0: stream-unwind pairs and hash via 2-way SHA/RMD */
        #pragma unroll 1
        for (int b = (int)P71_DEV_NB - 1; b >= 0; --b) {
            P71Fe256 pref_b;
            if (b > 0) {
                const uint32_t base_r = (uint32_t)(b - 1) * 8u;
                #pragma unroll
                for (uint32_t w = 0u; w < 8u; ++w) {
                    pref_b.d[w] = s_pref[base_r + w][ltid];
                }
            } else {
                pref_b = p71_fe_sub(c_step_x, px);
                if (__builtin_expect(p71_fe_is_zero(pref_b), 0)) pref_b = p71_fe_one();
            }

#if P71_DEV_BBLK == 3u
            const int c0 = 3 * b;
            P71Fe256 p1 = p71_fe_mul_walk(pref_b, p71_eval_q_safe(px, c0));
            P71Fe256 p2 = p71_fe_mul_walk(p1,     p71_eval_q_safe(px, c0 + 1));
            p71_unwind_and_check_pair_sm75(px, py, p2,     inv_acc, c0 + 2, lane_active, step, tid, d_center_keys, d_found);
            p71_unwind_and_check_pair_sm75(px, py, p1,     inv_acc, c0 + 1, lane_active, step, tid, d_center_keys, d_found);
            p71_unwind_and_check_pair_sm75(px, py, pref_b, inv_acc, c0,     lane_active, step, tid, d_center_keys, d_found);
#elif P71_DEV_BBLK == 2u
            const int c0 = 2 * b;
            P71Fe256 p1 = p71_fe_mul_walk(pref_b, p71_eval_q_safe(px, c0));
            p71_unwind_and_check_pair_sm75(px, py, p1,     inv_acc, c0 + 1, lane_active, step, tid, d_center_keys, d_found);
            p71_unwind_and_check_pair_sm75(px, py, pref_b, inv_acc, c0,     lane_active, step, tid, d_center_keys, d_found);
#else
            p71_unwind_and_check_pair_sm75(px, py, pref_b, inv_acc, b,      lane_active, step, tid, d_center_keys, d_found);
#endif
        }

        /* 5. inv_acc is now (c_step_x - px)^-1 -> advance anchor P += (2M+1)*G */
        P71Fe256 lam_s = p71_fe_mul_walk(p71_fe_sub(c_step_y, py), inv_acc);
        P71Fe256 nx    = p71_fe_sub2_norm(p71_fe_sqr_walk(lam_s), px, c_step_x);
        P71Fe256 ny    = p71_fe_sub(p71_fe_mul_walk(lam_s, p71_fe_sub(px, nx)), py);
        p71_fe_norm_inplace(ny);
        px = nx;
        py = ny;
        steps_done = step + 1u;

        if (__builtin_expect(s_stop != 0u, 0)) break;
    }
#endif

    if (lane_active) {
        d_anchors[tid].x = px;
        d_anchors[tid].y = py;
        if (steps_done > 0u) {
            uint32_t ckey[8], next_ckey[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) ckey[i] = d_center_keys[tid * 8u + (uint32_t)i];
            dev_u256_add_i64(next_ckey, ckey, (int64_t)steps_done * (int64_t)P71_DEV_BATCH_KEYS);
            #pragma unroll
            for (int i = 0; i < 8; ++i) d_center_keys[tid * 8u + (uint32_t)i] = next_ckey[i];
        }
    }
}

/* ==================== Host-Side CUDA Driver ==================== */

static double p71_cuda_now_ms() {
#if defined(_WIN32)
    static LARGE_INTEGER freq = {0};
    LARGE_INTEGER now;
    if (freq.QuadPart == 0) QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&now);
    return (freq.QuadPart > 0) ? (((double)now.QuadPart * 1000.0) / (double)freq.QuadPart) : 0.0;
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
#endif
}

static int host_u256_cmp(const kng_fe256_t *a, const kng_fe256_t *b) {
    for (int i = 7; i >= 0; --i) {
        if (a->d[i] < b->d[i]) return -1;
        if (a->d[i] > b->d[i]) return 1;
    }
    return 0;
}

static void host_u256_add_u64(kng_fe256_t *out, const kng_fe256_t *a, uint64_t v) {
    uint64_t c = (uint64_t)a->d[0] + (uint32_t)v; out->d[0] = (uint32_t)c; c >>= 32;
    c += (uint64_t)a->d[1] + (uint32_t)(v >> 32); out->d[1] = (uint32_t)c; c >>= 32;
    for (int i = 2; i < 8; ++i) { c += (uint64_t)a->d[i]; out->d[i] = (uint32_t)c; c >>= 32; }
}

static void host_u256_add_u128(kng_fe256_t *out, const kng_fe256_t *a, uint64_t lo, uint64_t hi) {
    uint64_t c = (uint64_t)a->d[0] + (uint32_t)lo; out->d[0] = (uint32_t)c; c >>= 32;
    c += (uint64_t)a->d[1] + (uint32_t)(lo >> 32); out->d[1] = (uint32_t)c; c >>= 32;
    c += (uint64_t)a->d[2] + (uint32_t)hi;         out->d[2] = (uint32_t)c; c >>= 32;
    c += (uint64_t)a->d[3] + (uint32_t)(hi >> 32); out->d[3] = (uint32_t)c; c >>= 32;
    for (int i = 4; i < 8; ++i) { c += (uint64_t)a->d[i]; out->d[i] = (uint32_t)c; c >>= 32; }
}

static bool host_u256_span_u64(uint64_t *out_span, const kng_fe256_t *lo, const kng_fe256_t *hi) {
    uint32_t d[8];
    uint64_t br = 0ULL;
    for (int i = 0; i < 8; ++i) {
        uint64_t av = (uint64_t)hi->d[i];
        uint64_t bv = (uint64_t)lo->d[i] + br;
        d[i] = (uint32_t)(av - bv);
        br = (av < bv) ? 1ULL : 0ULL;
    }
    if (br != 0ULL) return false;
    if ((d[2] | d[3] | d[4] | d[5] | d[6] | d[7]) != 0u) return false;
    uint64_t diff = ((uint64_t)d[1] << 32) | (uint64_t)d[0];
    if (diff == UINT64_MAX) return false;
    *out_span = diff + 1ULL;
    return true;
}

static uint64_t host_splitmix64(uint64_t *s) {
    uint64_t z = (*s += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static void host_random_offset_start(
    kng_fe256_t       *out_start,
    const kng_fe256_t *lo,
    const kng_fe256_t *hi,
    uint64_t          *rng_state
) {
    uint32_t span[8];
    uint64_t br = 0ULL;
    for (int i = 0; i < 8; ++i) {
        uint64_t av = (uint64_t)hi->d[i];
        uint64_t bv = (uint64_t)lo->d[i] + br;
        span[i] = (uint32_t)(av - bv);
        br = (av < bv) ? 1ULL : 0ULL;
    }
    int top_word = 7;
    while (top_word > 0 && span[top_word] == 0u) --top_word;
    uint32_t mask = span[top_word];
    mask |= mask >> 1; mask |= mask >> 2; mask |= mask >> 4;
    mask |= mask >> 8; mask |= mask >> 16;

    kng_fe256_t off;
    for (int tries = 0; tries < 64; ++tries) {
        kng_fe_zero(&off);
        for (int i = 0; i <= top_word; i += 2) {
            uint64_t r = host_splitmix64(rng_state);
            off.d[i] = (uint32_t)r;
            if (i + 1 <= top_word) off.d[i + 1] = (uint32_t)(r >> 32);
        }
        off.d[top_word] &= mask;
        kng_fe256_t span_fe;
        memcpy(span_fe.d, span, 32u);
        if (host_u256_cmp(&off, &span_fe) <= 0) break;
    }
    uint64_t c = 0ULL;
    for (int i = 0; i < 8; ++i) {
        c += (uint64_t)lo->d[i] + (uint64_t)off.d[i];
        out_start->d[i] = (uint32_t)c;
        c >>= 32;
    }
}

static void host_u256_add_fe(kng_fe256_t *out, const kng_fe256_t *a, const kng_fe256_t *b) {
    uint64_t c = 0ULL;
    for (int i = 0; i < 8; ++i) {
        c += (uint64_t)a->d[i] + (uint64_t)b->d[i];
        out->d[i] = (uint32_t)c;
        c >>= 32;
    }
}

static void host_u256_sub_fe(kng_fe256_t *out, const kng_fe256_t *a, const kng_fe256_t *b) {
    uint64_t br = 0ULL;
    for (int i = 0; i < 8; ++i) {
        uint64_t av = (uint64_t)a->d[i];
        uint64_t bv = (uint64_t)b->d[i] + br;
        out->d[i] = (uint32_t)(av - bv);
        br = (av < bv) ? 1ULL : 0ULL;
    }
}

static void host_u256_div_u32(kng_fe256_t *q, const kng_fe256_t *a, uint32_t div) {
    uint64_t rem = 0ULL;
    for (int i = 7; i >= 0; --i) {
        uint64_t cur = (rem << 32) | (uint64_t)a->d[i];
        q->d[i] = (uint32_t)(cur / (uint64_t)div);
        rem     = cur % (uint64_t)div;
    }
}

static int host_ci_contains(const char *hay, const char *needle) {
    if (!hay || !needle || !needle[0]) return 0;
    size_t nlen = strlen(needle);
    for (const char *p = hay; *p; ++p) {
        size_t i = 0u;
        while (i < nlen && p[i] &&
               tolower((unsigned char)p[i]) == tolower((unsigned char)needle[i])) {
            ++i;
        }
        if (i == nlen) return 1;
    }
    return 0;
}

static int p71_resolve_cuda_devices(
    const p71_config_t *cfg,
    int dev_cnt,
    int out_devs[32],
    char *err,
    size_t err_cap
) {
    if (!cfg->cuda_devices_spec[0]) {
        if (cfg->cuda_device < 0) {
            int n = (dev_cnt > 32) ? 32 : dev_cnt;
            for (int i = 0; i < n; ++i) out_devs[i] = i;
            return n;
        }
        if (cfg->cuda_device >= dev_cnt) {
            snprintf(err, err_cap, "CUDA device %d out of range (detected %d GPUs)",
                     cfg->cuda_device, dev_cnt);
            return -1;
        }
        out_devs[0] = cfg->cuda_device;
        return 1;
    }

    if (strcmp(cfg->cuda_devices_spec, "all") == 0 ||
        strcmp(cfg->cuda_devices_spec, "ALL") == 0 ||
        strcmp(cfg->cuda_devices_spec, "*") == 0) {
        int n = (dev_cnt > 32) ? 32 : dev_cnt;
        for (int i = 0; i < n; ++i) out_devs[i] = i;
        return n;
    }

    bool chosen[32] = { false };
    int n_sel = 0;
    char buf[128];
    snprintf(buf, sizeof(buf), "%s", cfg->cuda_devices_spec);
    char *save = nullptr;
#if defined(_WIN32)
    for (char *tok = strtok_s(buf, ",", &save); tok != nullptr; tok = strtok_s(nullptr, ",", &save)) {
#else
    for (char *tok = strtok_r(buf, ",", &save); tok != nullptr; tok = strtok_r(nullptr, ",", &save)) {
#endif
        while (*tok && isspace((unsigned char)*tok)) ++tok;
        size_t tl = strlen(tok);
        while (tl > 0u && isspace((unsigned char)tok[tl - 1u])) tok[--tl] = '\0';
        if (!tok[0]) continue;

        char *endp = nullptr;
        long idx = strtol(tok, &endp, 10);
        if (endp && *endp == '\0') {
            if (idx < 0 || idx >= dev_cnt || idx >= 32) {
                snprintf(err, err_cap, "CUDA device %ld out of range (0..%d)", idx, dev_cnt - 1);
                return -1;
            }
            if (!chosen[idx]) {
                chosen[idx] = true;
                out_devs[n_sel++] = (int)idx;
            }
        } else {
            bool matched = false;
            for (int d = 0; d < dev_cnt && d < 32; ++d) {
                cudaDeviceProp dp;
                if (cudaGetDeviceProperties(&dp, d) == cudaSuccess &&
                    host_ci_contains(dp.name, tok)) {
                    matched = true;
                    if (!chosen[d]) {
                        chosen[d] = true;
                        out_devs[n_sel++] = d;
                    }
                }
            }
            if (!matched) {
                snprintf(err, err_cap, "no CUDA GPU matched '%s'", tok);
                return -1;
            }
        }
    }
    if (n_sel <= 0) {
        snprintf(err, err_cap, "empty --devices specification");
        return -1;
    }
    return n_sel;
}

extern "C" int p71_cuda_device_count(void) {
    int cnt = 0;
    if (cudaGetDeviceCount(&cnt) != cudaSuccess) return 0;
    return cnt;
}

struct P71EpochStageHost {
    P71Fe256 p0x;
    P71Fe256 p0y;
    uint32_t k0[8];
    P71Fe256 pwx[P71_LANE_POW_BITS];
    P71Fe256 pwy[P71_LANE_POW_BITS];
};

struct P71PreparedEpoch {
    bool        valid;
    kng_fe256_t cur_start;
    double      radius_pct;
    uint32_t    active_threads;
    uint32_t    n_blocks;
    uint64_t    lane_batches;
    uint64_t    lane_span;
    uint32_t    stage_idx;
    bool        did_random_jump;
};

struct P71StaticConstTable {
    uint32_t dev_m;
    P71Fe256 Gx[P71_MAX_M];
    P71Fe256 Gy[P71_MAX_M];
    P71Fe256 mid_x[P71_MAX_M / 2u];
    P71Fe256 hdiff2[P71_MAX_M / 2u];
    P71Fe256 sx;
    P71Fe256 sy;
};

struct P71DevCacheSlot {
    bool               inited;
    bool               in_use;
    cudaStream_t       stream;
    P71FoundBuf       *d_found;
    P71FoundBuf       *h_found_pin;
    P71EpochStageHost *h_stages;
};

#if !defined(_WIN32)
static pthread_mutex_t s_p71_const_mu = PTHREAD_MUTEX_INITIALIZER;
#endif
static uint32_t            s_p71_uploaded_dev_m[32] = { 0u };
static KngCUmodule         s_p71_asm_uploaded_mod[32] = { nullptr };
static uint32_t            s_p71_asm_uploaded_dev_m[32] = { 0u };
static P71StaticConstTable s_p71_host_tbl_cache[4];
static P71DevCacheSlot     s_p71_dev_slots[32];

static bool p71_asm_upload_const(
    KngCUmodule mod,
    const char *sym_name,
    const void *src,
    size_t src_bytes,
    cudaStream_t stream,
    char *err,
    size_t err_cap
) {
    KngCUdeviceptr dptr = 0u;
    size_t sym_bytes = 0u;
    if (!kng_cuda_asm_get_global(mod, sym_name, &dptr, &sym_bytes, err, err_cap)) {
        return false;
    }
    if (sym_bytes < src_bytes) {
        if (err && err_cap > 0u) {
            snprintf(err, err_cap, "ASM .const '%s' too small (%zu < %zu bytes)",
                     sym_name, sym_bytes, src_bytes);
        }
        return false;
    }
    cudaError_t ce = cudaMemcpyAsync((void *)(uintptr_t)dptr, src, src_bytes, cudaMemcpyHostToDevice, stream);
    if (ce != cudaSuccess) {
        if (err && err_cap > 0u) {
            snprintf(err, err_cap, "cudaMemcpyAsync('%s') to ASM module failed: %s",
                     sym_name, cudaGetErrorString(ce));
        }
        return false;
    }
    return true;
}

static void p71_get_static_const_table(
    const kng_affine_t  *G,
    uint32_t             dev_m,
    uint32_t             dev_h,
    uint32_t             dev_bkeys,
    P71StaticConstTable *out_tbl
) {
    for (int i = 0; i < 4; ++i) {
        if (s_p71_host_tbl_cache[i].dev_m == dev_m) {
            *out_tbl = s_p71_host_tbl_cache[i];
            return;
        }
    }

    memset(out_tbl, 0, sizeof(*out_tbl));
    out_tbl->dev_m = dev_m;

    kng_affine_t cur = *G, step_pt;
    for (uint32_t j = 0u; j < dev_m; ++j) {
        if (j > 0u) kng_affine_add(&cur, &cur, G);
        memcpy(out_tbl->Gx[j].d, cur.x.d, 32u);
        memcpy(out_tbl->Gy[j].d, cur.y.d, 32u);
    }
    kng_fe256_t s_step;
    kng_fe_zero(&s_step);
    s_step.d[0] = dev_bkeys;
    kng_scalar_mul_u256(&step_pt, &s_step, G);
    memcpy(out_tbl->sx.d, step_pt.x.d, 32u);
    memcpy(out_tbl->sy.d, step_pt.y.d, 32u);

    kng_fe256_t inv2;
    kng_fe_from_hex(&inv2, "7fffffffffffffffffffffffffffffffffffffffffffffffffffffff7ffffe18");
    for (uint32_t c = 0u; c < dev_h; ++c) {
        kng_fe256_t x0, x1, sum, diff, mid, hd, hd2;
        memcpy(x0.d, out_tbl->Gx[2u * c].d, 32u);
        memcpy(x1.d, out_tbl->Gx[2u * c + 1u].d, 32u);
        kng_fe_add(&sum, &x0, &x1);
        kng_fe_sub(&diff, &x1, &x0);
        kng_fe_mul(&mid, &sum, &inv2);
        kng_fe_mul(&hd, &diff, &inv2);
        kng_fe_sqr(&hd2, &hd);
        memcpy(out_tbl->mid_x[c].d, mid.d, 32u);
        memcpy(out_tbl->hdiff2[c].d, hd2.d, 32u);
    }

    for (int i = 0; i < 4; ++i) {
        if (s_p71_host_tbl_cache[i].dev_m == 0u) {
            s_p71_host_tbl_cache[i] = *out_tbl;
            break;
        }
    }
}

static void p71_prepare_epoch(
    const p71_config_t *cfg,
    const kng_affine_t *G,
    const kng_fe256_t  *start_key,
    const kng_fe256_t  *end_key,
    const kng_fe256_t  *seq_cur_start,
    double              t0_ms,
    uint32_t            n_threads,
    uint32_t            max_grid_threads,
    uint32_t            dev_m,
    uint32_t            dev_bkeys,
    uint32_t            stage_idx,
    uint64_t           *rng_state,
    uint64_t           *random_jumps,
    P71EpochStageHost  *stage_buf,
    P71PreparedEpoch   *out_ep
) {
    memset(out_ep, 0, sizeof(*out_ep));
    out_ep->stage_idx  = stage_idx;
    out_ep->radius_pct = 50.0;
    out_ep->cur_start  = *seq_cur_start;

    uint64_t epoch_max_batches = cfg->random_mode ? (1ULL << 14) : (1ULL << 19);
    if (cfg->random_mode && cfg->random_chunk_bits >= 18u) {
        uint64_t target_keys = (cfg->random_chunk_bits < 62u) ? (1ULL << cfg->random_chunk_bits) : (1ULL << 62);
        uint64_t denom = (uint64_t)max_grid_threads * (uint64_t)dev_bkeys;
        uint64_t cb = (denom > 0ULL) ? (target_keys / denom) : (1ULL << 15);
        if (cb < 64ULL) cb = 64ULL;
        if (cb > (1ULL << 20)) cb = (1ULL << 20);
        epoch_max_batches = cb;
    }

    if (cfg->random_mode || cfg->middle_out_mode) {
        kng_fe256_t win_lo = *start_key, win_hi = *end_key;
        if (cfg->middle_out_mode) {
            double el_sec = (p71_cuda_now_ms() - t0_ms) / 1000.0;
            p71_middle_out_window(cfg, start_key, end_key, el_sec, &win_lo, &win_hi, &out_ep->radius_pct);
        }
        uint64_t ep_lo = 0ULL, ep_hi = 0ULL;
        host_mul_u64_u64_to_u128((uint64_t)max_grid_threads, epoch_max_batches, &ep_lo, &ep_hi);
        host_mul_u128_u32(ep_lo, ep_hi, dev_bkeys, &ep_lo, &ep_hi);
        kng_fe256_t ep_fe, hi_clamped = win_hi, span_diff;
        kng_fe_zero(&ep_fe);
        ep_fe.d[0] = (uint32_t)ep_lo;
        ep_fe.d[1] = (uint32_t)(ep_lo >> 32);
        ep_fe.d[2] = (uint32_t)ep_hi;
        ep_fe.d[3] = (uint32_t)(ep_hi >> 32);
        host_u256_sub_fe(&span_diff, &win_hi, &win_lo);
        if (host_u256_cmp(&span_diff, &ep_fe) > 0) {
            host_u256_sub_fe(&hi_clamped, &win_hi, &ep_fe);
        }
        host_random_offset_start(&out_ep->cur_start, &win_lo, &hi_clamped, rng_state);
        if (random_jumps) (*random_jumps)++;
        out_ep->did_random_jump = true;
    }

    if (!cfg->random_mode && host_u256_cmp(&out_ep->cur_start, end_key) > 0) {
        out_ep->valid = false;
        return;
    }

    uint64_t rem_keys = 0ULL;
    bool rem_bounded = host_u256_span_u64(&rem_keys, &out_ep->cur_start, end_key);
    uint64_t lane_batches = epoch_max_batches;

    if (rem_bounded) {
        uint64_t total_batches = (rem_keys + (uint64_t)dev_bkeys - 1ULL) / (uint64_t)dev_bkeys;
        if (total_batches == 0ULL) total_batches = 1ULL;
        if (total_batches <= (uint64_t)max_grid_threads) {
            out_ep->active_threads = (uint32_t)total_batches;
            out_ep->n_blocks       = (out_ep->active_threads + n_threads - 1u) / n_threads;
            lane_batches           = 1ULL;
        } else {
            out_ep->active_threads = max_grid_threads;
            out_ep->n_blocks       = max_grid_threads / n_threads;
            lane_batches           = (total_batches + (uint64_t)out_ep->active_threads - 1ULL)
                                   / (uint64_t)out_ep->active_threads;
            if (lane_batches > epoch_max_batches) lane_batches = epoch_max_batches;
        }
    } else {
        out_ep->active_threads = max_grid_threads;
        out_ep->n_blocks       = max_grid_threads / n_threads;
        lane_batches           = epoch_max_batches;
    }

    out_ep->lane_batches = lane_batches;
    out_ep->lane_span    = lane_batches * (uint64_t)dev_bkeys;

    kng_fe256_t k0, ls;
    host_u256_add_u64(&k0, &out_ep->cur_start, (uint64_t)dev_m);
    kng_affine_t p0, pw;
    kng_scalar_mul_u256(&p0, &k0, G);
    kng_fe_zero(&ls);
    ls.d[0] = (uint32_t)out_ep->lane_span;
    ls.d[1] = (uint32_t)(out_ep->lane_span >> 32);
    kng_scalar_mul_u256(&pw, &ls, G);

    memcpy(stage_buf->p0x.d, p0.x.d, 32u);
    memcpy(stage_buf->p0y.d, p0.y.d, 32u);
    memcpy(stage_buf->k0, k0.d, 32u);
    for (uint32_t b = 0u; b < P71_LANE_POW_BITS; ++b) {
        if (b > 0u) kng_affine_add(&pw, &pw, &pw);
        memcpy(stage_buf->pwx[b].d, pw.x.d, 32u);
        memcpy(stage_buf->pwy[b].d, pw.y.d, 32u);
    }
    out_ep->valid = true;
}

static bool p71_scan_cuda_single(const p71_config_t *cfg, int dev_id, p71_result_t *out) {
    if (!cfg || !out) return false;
    memset(out, 0, sizeof(*out));

    kng_fe256_t start_key, end_key;
    if (!p71_resolve_range(cfg, &start_key, &end_key, out->error_msg, sizeof(out->error_msg))) {
        return false;
    }

    cudaDeviceProp     prop;
    cudaStream_t       stream = nullptr;
    P71AffPt          *d_anchors = nullptr;
    uint32_t          *d_ckeys   = nullptr;
    P71FoundBuf       *d_found   = nullptr;
    P71FoundBuf       *h_found_pin = nullptr;
    P71EpochStageHost *h_stages  = nullptr;
    bool               using_cached_slot = false;
    bool               use_asm = false;
    KngCudaAsmHandle   asm_h;
    memset(&asm_h, 0, sizeof(asm_h));
    uint32_t           n_blocks = 0u, n_threads = 0u, max_grid_threads = 0u, init_thr = 0u, alloc_threads = 0u;
    bool               is_pascal = false;
    uint32_t           dev_m = 0u, dev_h = 0u, dev_bblk = 1u, dev_nb = 1u, dev_bkeys = 0u, dev_thr = 0u, dev_mult = 0u;
    size_t             dyn_smem_bytes = 0u;
    uint64_t           keys_checked = 0ULL;
    double             t0 = 0.0, deadline_ms = 0.0;
    P71FoundBuf        h_found = { 0u, {0} };
    uint64_t           rng_state = cfg->random_seed;
    kng_affine_t       G;
    kng_fe256_t        cur_start = start_key;
    bool               has_u64_span = false;
    uint64_t           span_keys = 0ULL;
    bool               use_wd = false;
    bool               enforce_duty = false;
    double             last_log_ms = 0.0;
    uint64_t           last_log_keys = 0ULL;
    uint32_t           dyn_steps_call = P71_CUDA_STEPS_CALL;
    uint64_t           random_jumps = 0ULL;
    bool               first_log_done = false;
    kng_watchdog_t     wd;
    memset(&wd, 0, sizeof(wd));

    P71_CUDA_CHECK(cudaSetDevice(dev_id));
    P71_CUDA_CHECK(cudaFree(0));
    P71_CUDA_CHECK(cudaGetDeviceProperties(&prop, dev_id));
    snprintf(out->backend_name, sizeof(out->backend_name),
             "CUDA GPU #%d (%.48s, sm_%d%d, %d SMs)",
             dev_id, prop.name, prop.major, prop.minor, prop.multiProcessorCount);

    if (!cfg->quiet) {
        char pci_str[32];
        snprintf(pci_str, sizeof(pci_str), "%04x:%02x:%02x.0",
                 prop.pciDomainID, prop.pciBusID, prop.pciDeviceID);
        kng_safety_profile_id_t pid = KNG_PROFILE_RIG;
        bool acc_rig = true;
        if (cfg->profile_name[0]) {
            kng_safety_profile_t sp;
            if (kng_safety_profile_by_name(cfg->profile_name, &sp)) {
                pid     = sp.id;
                acc_rig = cfg->accept_rig_mode;
            }
            enforce_duty = true;
        }
        if (kng_watchdog_init(&wd, pid, acc_rig, 0, true, pci_str, dev_id)) {
            use_wd = true;
            if (!cfg->quiet) {
                printf("[p71:gpu%d] Selected [%d] %.48s (PCI %s, %d SMs) | safety=%s%s\n",
                       dev_id, dev_id, prop.name, pci_str, prop.multiProcessorCount,
                       enforce_duty ? wd.profile.name : "max-guarded (pause>=84C)",
                       wd.nvml_loaded ? " (NVML active)" : "");
                fflush(stdout);
            }
        }
    }

    is_pascal = (prop.major < 7);
    init_thr  = is_pascal ? P71_THR_SM61 : P71_THR_SM75;

    {
        const int32_t engine_mode = kng_cuda_resolve_engine_mode(cfg->cuda_engine_mode);
        const int sm_ver = prop.major * 10 + prop.minor;
        const char *asm_override = getenv("KNG_CUDA_ASM_KERNEL");
        if (asm_override && !asm_override[0]) asm_override = nullptr;
        const char *asm_kernel_id = asm_override ? asm_override : "p71_fanout";
        const bool auto_allows_asm =
            (sm_ver == 61 || sm_ver == 75 || sm_ver == 86 ||
             sm_ver == 89 || sm_ver == 90 || sm_ver == 120);
        const bool want_asm =
            (engine_mode == KNG_CUDA_ENGINE_ASM) ||
            (asm_override != nullptr) ||
            (engine_mode == KNG_CUDA_ENGINE_AUTO && auto_allows_asm);

        if (want_asm) {
            const kng_cuda_asm_entry_t *cand = kng_cuda_asm_find_entry(sm_ver, asm_kernel_id);
            if (cand) {
                if (kng_cuda_asm_load(dev_id, sm_ver, cand->kernel_id, &asm_h,
                                      out->error_msg, sizeof(out->error_msg))) {
                    if (cand->m_param < 2u || (cand->m_param & 1u) != 0u || cand->m_param > P71_MAX_M ||
                        cand->threads == 0u || cand->min_blocks == 0u || cand->bblk_param == 0u ||
                        ((cand->m_param / 2u) % cand->bblk_param) != 0u) {
                        snprintf(out->error_msg, sizeof(out->error_msg),
                                 "invalid pure-ASM P71 metadata for sm_%d kernel='%s' (m=%u bblk=%u thr=%u blk=%u)",
                                 sm_ver, cand->kernel_id, cand->m_param, cand->bblk_param,
                                 cand->threads, cand->min_blocks);
                        goto cleanup;
                    }
                    use_asm = true;
                    out->error_msg[0] = '\0';
                } else if (engine_mode == KNG_CUDA_ENGINE_ASM || asm_override != nullptr) {
                    goto cleanup;
                } else {
                    fprintf(stderr, "[cuda] WARNING: %s; falling back to CUDA-CPP.\n", out->error_msg);
                    out->error_msg[0] = '\0';
                }
            } else if (engine_mode == KNG_CUDA_ENGINE_ASM || asm_override != nullptr) {
                snprintf(out->error_msg, sizeof(out->error_msg),
                         "no embedded pure-ASM P71 cubin for sm_%d kernel_id='%s' (embedded entries=%zu)",
                         sm_ver, asm_kernel_id, KNG_CUDA_ASM_ENTRY_COUNT);
                goto cleanup;
            }
        }
    }

    if (use_asm) {
        dev_m          = asm_h.entry->m_param;
        dev_h          = dev_m / 2u;
        dev_bblk       = asm_h.entry->bblk_param;
        dev_nb         = dev_h / dev_bblk;
        dev_bkeys      = 2u * dev_m + 1u;
        dev_thr        = asm_h.entry->threads;
        dev_mult       = asm_h.entry->min_blocks;
        dyn_smem_bytes = (size_t)asm_h.entry->smem_bytes;
        const char *mult_env = getenv("KNG_P71_MULT");
        if (mult_env && mult_env[0]) {
            char *ep = nullptr;
            unsigned long mv = strtoul(mult_env, &ep, 10);
            if (ep && *ep == '\0' && mv >= 1ul && mv <= 64ul) {
                dev_mult = (uint32_t)mv;
            }
        }
        kng_cuda_asm_print_banner(&asm_h);
    } else {
        dev_m     = is_pascal ? P71_M_SM61    : P71_M_SM75;
        dev_h     = dev_m / 2u;
        dev_bblk  = is_pascal ? P71_BBLK_SM61 : P71_BBLK_SM75;
        dev_nb    = dev_h / dev_bblk;
        dev_bkeys = 2u * dev_m + 1u;
        dev_thr   = init_thr;
        dev_mult  = is_pascal ? P71_MULT_SM61 : P71_MULT_SM75;
        dyn_smem_bytes = (size_t)((dev_nb > 1u) ? (dev_nb - 1u) : 1u) * 8u * (size_t)dev_thr * sizeof(uint32_t);
        kng_cuda_cpp_print_banner();
    }

    n_threads = dev_thr;
    n_blocks  = (cfg->cuda_blocks > 0u) ? cfg->cuda_blocks : (uint32_t)(prop.multiProcessorCount * (int)dev_mult);
    if (n_blocks == 0u) n_blocks = 1u;
    max_grid_threads = n_blocks * n_threads;
    if (max_grid_threads > (1u << P71_LANE_POW_BITS)) {
        max_grid_threads = (1u << P71_LANE_POW_BITS);
        n_blocks = max_grid_threads / n_threads;
    }
    alloc_threads = ((max_grid_threads + init_thr - 1u) / init_thr) * init_thr;

    if (cfg->random_mode && rng_state == 0ULL) {
        FILE *ur = fopen("/dev/urandom", "rb");
        if (ur) {
            if (fread(&rng_state, sizeof(rng_state), 1, ur) != 1) rng_state = 0ULL;
            fclose(ur);
        }
        if (rng_state == 0ULL) {
            rng_state = (uint64_t)time(nullptr) ^ 0x9e3779b97f4a7c15ULL;
        }
    }

    kng_secp_gen_g(&G);

    /* Acquire or reuse per-device stream & pinned buffers before constant uploads */
    if (dev_id >= 0 && dev_id < 32) {
#if !defined(_WIN32)
        pthread_mutex_lock(&s_p71_const_mu);
#endif
        if (!s_p71_dev_slots[dev_id].in_use) {
            s_p71_dev_slots[dev_id].in_use = true;
            using_cached_slot = true;
            if (s_p71_dev_slots[dev_id].inited) {
                stream      = s_p71_dev_slots[dev_id].stream;
                d_found     = s_p71_dev_slots[dev_id].d_found;
                h_found_pin = s_p71_dev_slots[dev_id].h_found_pin;
                h_stages    = s_p71_dev_slots[dev_id].h_stages;
            }
        }
#if !defined(_WIN32)
        pthread_mutex_unlock(&s_p71_const_mu);
#endif
    }
    if (!stream)      P71_CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    if (!h_found_pin) P71_CUDA_CHECK(cudaHostAlloc((void **)&h_found_pin, sizeof(P71FoundBuf), cudaHostAllocDefault));
    if (!h_stages) {
        P71_CUDA_CHECK(cudaHostAlloc((void **)&h_stages, 2u * sizeof(P71EpochStageHost), cudaHostAllocDefault));
        memset(h_stages, 0, 2u * sizeof(P71EpochStageHost));
    }
    if (!d_found)     P71_CUDA_CHECK(cudaMalloc(&d_found, sizeof(P71FoundBuf)));
    memset(h_found_pin, 0, sizeof(P71FoundBuf));

    /* Precompute G_1..G_M, midpoint tables, and target words; cache static G-tables per (dev_id, dev_m) */
    {
        uint32_t tw[5];
        for (int i = 0; i < 5; ++i) {
            tw[i] = ((uint32_t)cfg->target_h160[4 * i])
                  | ((uint32_t)cfg->target_h160[4 * i + 1] << 8)
                  | ((uint32_t)cfg->target_h160[4 * i + 2] << 16)
                  | ((uint32_t)cfg->target_h160[4 * i + 3] << 24);
        }
        uint32_t tw2_sub = tw[2] - 0x10325476u;
        if (use_asm) {
            if (!p71_asm_upload_const(asm_h.mod, "c_target_w", tw, sizeof(tw), stream, out->error_msg, sizeof(out->error_msg)) ||
                !p71_asm_upload_const(asm_h.mod, "c_target_w2_sub", &tw2_sub, sizeof(tw2_sub), stream, out->error_msg, sizeof(out->error_msg))) {
                goto cleanup;
            }
        } else {
            P71_CUDA_CHECK(cudaMemcpyToSymbolAsync(c_target_w, tw, sizeof(tw), 0, cudaMemcpyHostToDevice, stream));
            P71_CUDA_CHECK(cudaMemcpyToSymbolAsync(c_target_w2_sub, &tw2_sub, sizeof(tw2_sub), 0, cudaMemcpyHostToDevice, stream));
        }

        bool need_static_upload = true;
        P71StaticConstTable static_tbl;
#if !defined(_WIN32)
        pthread_mutex_lock(&s_p71_const_mu);
#endif
        if (use_asm) {
            if (dev_id >= 0 && dev_id < 32 &&
                s_p71_asm_uploaded_mod[dev_id] == asm_h.mod &&
                s_p71_asm_uploaded_dev_m[dev_id] == dev_m) {
                need_static_upload = false;
            } else {
                p71_get_static_const_table(&G, dev_m, dev_h, dev_bkeys, &static_tbl);
            }
        } else {
            if (dev_id >= 0 && dev_id < 32 && s_p71_uploaded_dev_m[dev_id] == dev_m) {
                need_static_upload = false;
            } else {
                p71_get_static_const_table(&G, dev_m, dev_h, dev_bkeys, &static_tbl);
            }
        }
#if !defined(_WIN32)
        pthread_mutex_unlock(&s_p71_const_mu);
#endif

        if (need_static_upload) {
            if (use_asm) {
                if (!p71_asm_upload_const(asm_h.mod, "c_Gx", static_tbl.Gx, (size_t)dev_m * sizeof(P71Fe256), stream, out->error_msg, sizeof(out->error_msg)) ||
                    !p71_asm_upload_const(asm_h.mod, "c_Gy", static_tbl.Gy, (size_t)dev_m * sizeof(P71Fe256), stream, out->error_msg, sizeof(out->error_msg)) ||
                    !p71_asm_upload_const(asm_h.mod, "c_mid_x", static_tbl.mid_x, (size_t)dev_h * sizeof(P71Fe256), stream, out->error_msg, sizeof(out->error_msg)) ||
                    !p71_asm_upload_const(asm_h.mod, "c_hdiff2", static_tbl.hdiff2, (size_t)dev_h * sizeof(P71Fe256), stream, out->error_msg, sizeof(out->error_msg)) ||
                    !p71_asm_upload_const(asm_h.mod, "c_step_x", &static_tbl.sx, sizeof(static_tbl.sx), stream, out->error_msg, sizeof(out->error_msg)) ||
                    !p71_asm_upload_const(asm_h.mod, "c_step_y", &static_tbl.sy, sizeof(static_tbl.sy), stream, out->error_msg, sizeof(out->error_msg))) {
                    goto cleanup;
                }
                if (dev_id >= 0 && dev_id < 32) {
#if !defined(_WIN32)
                    pthread_mutex_lock(&s_p71_const_mu);
#endif
                    s_p71_asm_uploaded_mod[dev_id]   = asm_h.mod;
                    s_p71_asm_uploaded_dev_m[dev_id] = dev_m;
#if !defined(_WIN32)
                    pthread_mutex_unlock(&s_p71_const_mu);
#endif
                }
            } else {
                P71_CUDA_CHECK(cudaMemcpyToSymbolAsync(c_Gx, static_tbl.Gx, (size_t)dev_m * sizeof(P71Fe256), 0, cudaMemcpyHostToDevice, stream));
                P71_CUDA_CHECK(cudaMemcpyToSymbolAsync(c_Gy, static_tbl.Gy, (size_t)dev_m * sizeof(P71Fe256), 0, cudaMemcpyHostToDevice, stream));
                P71_CUDA_CHECK(cudaMemcpyToSymbolAsync(c_mid_x, static_tbl.mid_x, (size_t)dev_h * sizeof(P71Fe256), 0, cudaMemcpyHostToDevice, stream));
                P71_CUDA_CHECK(cudaMemcpyToSymbolAsync(c_hdiff2, static_tbl.hdiff2, (size_t)dev_h * sizeof(P71Fe256), 0, cudaMemcpyHostToDevice, stream));
                P71_CUDA_CHECK(cudaMemcpyToSymbolAsync(c_step_x, &static_tbl.sx, sizeof(static_tbl.sx), 0, cudaMemcpyHostToDevice, stream));
                P71_CUDA_CHECK(cudaMemcpyToSymbolAsync(c_step_y, &static_tbl.sy, sizeof(static_tbl.sy), 0, cudaMemcpyHostToDevice, stream));
                if (dev_id >= 0 && dev_id < 32) {
#if !defined(_WIN32)
                    pthread_mutex_lock(&s_p71_const_mu);
#endif
                    s_p71_uploaded_dev_m[dev_id] = dev_m;
#if !defined(_WIN32)
                    pthread_mutex_unlock(&s_p71_const_mu);
#endif
                }
            }
        }
    }

    has_u64_span = host_u256_span_u64(&span_keys, &start_key, &end_key);

    P71_CUDA_CHECK(cudaMalloc(&d_anchors, (size_t)alloc_threads * sizeof(P71AffPt)));
    P71_CUDA_CHECK(cudaMalloc(&d_ckeys,   (size_t)alloc_threads * 8u * sizeof(uint32_t)));
    P71_CUDA_CHECK(cudaMemsetAsync(d_found, 0, sizeof(P71FoundBuf), stream));

    if (use_asm) {
        if (!kng_cuda_asm_set_smem(&asm_h, (uint32_t)dyn_smem_bytes, is_pascal ? -1 : 100,
                                   out->error_msg, sizeof(out->error_msg))) {
            goto cleanup;
        }
    } else if (!is_pascal) {
        (void)cudaFuncSetAttribute(k_p71_scan_fanout, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        (void)cudaFuncSetAttribute(k_p71_scan_fanout, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)dyn_smem_bytes);
        (void)cudaGetLastError();
    }

    t0 = p71_cuda_now_ms();
    deadline_ms = (cfg->duration_sec > 0.0) ? (t0 + cfg->duration_sec * 1000.0) : 0.0;
    last_log_ms = t0;
    dyn_steps_call = enforce_duty ? 32u : P71_CUDA_STEPS_CALL;

    {
        P71PreparedEpoch cur_ep;
        p71_prepare_epoch(cfg, &G, &start_key, &end_key, &cur_start, t0,
                          n_threads, max_grid_threads, dev_m, dev_bkeys, 0u,
                          &rng_state, &random_jumps, &h_stages[0], &cur_ep);

        while (cur_ep.valid && !p71_stop_requested()) {
            if (deadline_ms > 0.0 && p71_cuda_now_ms() >= deadline_ms) break;
            if (cfg->max_keys > 0ULL && keys_checked >= cfg->max_keys) break;

            const P71EpochStageHost *stg = &h_stages[cur_ep.stage_idx];
            P71_CUDA_CHECK(cudaMemcpyToSymbolAsync(c_p0_x, &stg->p0x, sizeof(stg->p0x), 0, cudaMemcpyHostToDevice, stream));
            P71_CUDA_CHECK(cudaMemcpyToSymbolAsync(c_p0_y, &stg->p0y, sizeof(stg->p0y), 0, cudaMemcpyHostToDevice, stream));
            P71_CUDA_CHECK(cudaMemcpyToSymbolAsync(c_k0, stg->k0, 32u, 0, cudaMemcpyHostToDevice, stream));
            P71_CUDA_CHECK(cudaMemcpyToSymbolAsync(c_lane_pow_x, stg->pwx, sizeof(stg->pwx), 0, cudaMemcpyHostToDevice, stream));
            P71_CUDA_CHECK(cudaMemcpyToSymbolAsync(c_lane_pow_y, stg->pwy, sizeof(stg->pwy), 0, cudaMemcpyHostToDevice, stream));
            if (use_asm) {
                if (!p71_asm_upload_const(asm_h.mod, "c_p0_x", &stg->p0x, sizeof(stg->p0x), stream, out->error_msg, sizeof(out->error_msg)) ||
                    !p71_asm_upload_const(asm_h.mod, "c_p0_y", &stg->p0y, sizeof(stg->p0y), stream, out->error_msg, sizeof(out->error_msg)) ||
                    !p71_asm_upload_const(asm_h.mod, "c_k0", stg->k0, 32u, stream, out->error_msg, sizeof(out->error_msg)) ||
                    !p71_asm_upload_const(asm_h.mod, "c_lane_pow_x", stg->pwx, sizeof(stg->pwx), stream, out->error_msg, sizeof(out->error_msg)) ||
                    !p71_asm_upload_const(asm_h.mod, "c_lane_pow_y", stg->pwy, sizeof(stg->pwy), stream, out->error_msg, sizeof(out->error_msg))) {
                    goto cleanup;
                }
            }

            {
                const uint32_t init_blocks = (cur_ep.active_threads + init_thr - 1u) / init_thr;
                k_p71_init_anchors<<<init_blocks, init_thr, 0, stream>>>(
                    d_anchors, d_ckeys, cur_ep.active_threads, cur_ep.lane_span
                );
            }
            P71_CUDA_CHECK(cudaGetLastError());

            P71PreparedEpoch next_ep;
            memset(&next_ep, 0, sizeof(next_ep));
            uint64_t lane_batches_done = 0ULL;

            while (!p71_stop_requested() && lane_batches_done < cur_ep.lane_batches) {
                if (deadline_ms > 0.0 && p71_cuda_now_ms() >= deadline_ms) break;
                if (cfg->max_keys > 0ULL && keys_checked >= cfg->max_keys) break;

                if (use_wd) {
                    kng_watchdog_action_t act = kng_watchdog_tick(&wd, kng_monotonic_ms());
                    if (act != KNG_WD_RUN) {
                        if (!cfg->quiet) {
                            printf("[p71:gpu%d] [safety] PAUSED (%s, temp=%dC fan=%d%%) — cooling 2s...\n",
                                   dev_id,
                                   (act == KNG_WD_PAUSE_THERMAL) ? "thermal>=cap" :
                                   (act == KNG_WD_PAUSE_FAN_FAULT) ? "fan-fault" : "battery",
                                   wd.last_telemetry.temp_c, wd.last_telemetry.fan_pct);
                            fflush(stdout);
                        }
                        kng_sleep_ms(2000u);
                        continue;
                    }
                }

                uint64_t rem_b = cur_ep.lane_batches - lane_batches_done;
                uint32_t steps_cap = enforce_duty ? dyn_steps_call : P71_CUDA_STEPS_CALL;
                uint32_t steps_now = (rem_b < (uint64_t)steps_cap) ? (uint32_t)rem_b : steps_cap;

                double slice_t0 = p71_cuda_now_ms();
                if (use_asm) {
                    void *kargs[5] = {
                        &d_anchors, &d_ckeys, &cur_ep.active_threads, &steps_now, &d_found
                    };
                    if (!kng_cuda_asm_launch(&asm_h, cur_ep.n_blocks, n_threads,
                                             (uint32_t)dyn_smem_bytes, (void *)stream,
                                             kargs, out->error_msg, sizeof(out->error_msg))) {
                        goto cleanup;
                    }
                } else {
                    k_p71_scan_fanout<<<cur_ep.n_blocks, n_threads, dyn_smem_bytes, stream>>>(
                        d_anchors, d_ckeys, cur_ep.active_threads, steps_now, d_found
                    );
                    P71_CUDA_CHECK(cudaGetLastError());
                }
                P71_CUDA_CHECK(cudaMemcpyAsync(&h_found_pin->found, &d_found->found,
                                               sizeof(uint32_t), cudaMemcpyDeviceToHost, stream));

                uint64_t next_batches_done = lane_batches_done + (uint64_t)steps_now;
                uint64_t batch_keys = (uint64_t)cur_ep.active_threads * (uint64_t)steps_now * (uint64_t)dev_bkeys;
                uint64_t next_keys_checked = keys_checked + batch_keys;

                if (next_batches_done >= cur_ep.lane_batches &&
                    !next_ep.valid &&
                    (deadline_ms == 0.0 || p71_cuda_now_ms() < deadline_ms) &&
                    (cfg->max_keys == 0ULL || next_keys_checked < cfg->max_keys) &&
                    (cfg->random_mode || cfg->middle_out_mode)) {
                    uint32_t next_stage_idx = cur_ep.stage_idx ^ 1u;
                    p71_prepare_epoch(cfg, &G, &start_key, &end_key, &cur_start, t0,
                                      n_threads, max_grid_threads, dev_m, dev_bkeys, next_stage_idx,
                                      &rng_state, &random_jumps, &h_stages[next_stage_idx], &next_ep);
                }

                P71_CUDA_CHECK(cudaStreamSynchronize(stream));
                double slice_ms = p71_cuda_now_ms() - slice_t0;

                lane_batches_done = next_batches_done;
                keys_checked      = next_keys_checked;

                if (h_found_pin->found != 0u) {
                    P71_CUDA_CHECK(cudaMemcpy(&h_found, d_found, sizeof(h_found), cudaMemcpyDeviceToHost));
                    break;
                }

                if (use_wd && enforce_duty) {
                    dyn_steps_call = kng_watchdog_tune_steps(&wd, dyn_steps_call, slice_ms, 4u, 512u);
                    double rest_ms = kng_watchdog_rest_ms(&wd, slice_ms);
                    if (rest_ms >= 1.0 && !p71_stop_requested()) {
                        kng_sleep_ms((uint32_t)(rest_ms + 0.5));
                    }
                }

                if (!cfg->quiet) {
                    double now_ms = p71_cuda_now_ms();
                    double log_iv_ms = first_log_done ? 15000.0 : 3000.0;
                    if (now_ms - last_log_ms >= log_iv_ms) {
                        first_log_done = true;
                        double win_mkeys_s = (double)(keys_checked - last_log_keys) / ((now_ms - last_log_ms) * 1000.0);
                        char cur_hex[65];
                        p71_u256_to_compact_hex(cur_hex, &cur_ep.cur_start);
                        if (use_wd && wd.last_telemetry.nvml_ok) {
                            printf("[p71:gpu%d] %.2f Mkeys/s | slice=%.1fms (steps=%u) | duty=%.0f%% | temp=%dC fan=%d%% pwr=%.1fW | cur=0x%s%s",
                                   dev_id, win_mkeys_s, slice_ms, steps_now,
                                   enforce_duty ? (wd.current_duty * 100.0) : 100.0,
                                   wd.last_telemetry.temp_c, wd.last_telemetry.fan_pct,
                                   (double)wd.last_telemetry.power_mw / 1000.0,
                                   cur_hex, cfg->random_mode ? "" : "\n");
                            if (cfg->middle_out_mode) {
                                printf(" (rad=%.2f%% jumps=%" PRIu64 " checked=%.3e)\n",
                                       cur_ep.radius_pct, random_jumps, (double)keys_checked);
                            } else if (cfg->random_mode) {
                                printf(" (jumps=%" PRIu64 " checked=%.3e)\n",
                                       random_jumps, (double)keys_checked);
                            }
                        } else {
                            printf("[p71:gpu%d] %.2f Mkeys/s | slice=%.1fms | cur=0x%s | checked=%.3e\n",
                                   dev_id, win_mkeys_s, slice_ms, cur_hex, (double)keys_checked);
                        }
                        fflush(stdout);
                        last_log_ms   = now_ms;
                        last_log_keys = keys_checked;
                    }
                }
            }

            if (h_found.found != 0u) break;

            if (!cfg->random_mode) {
                uint64_t ep_lo = 0ULL, ep_hi = 0ULL;
                host_mul_u64_u64_to_u128((uint64_t)cur_ep.active_threads, cur_ep.lane_span, &ep_lo, &ep_hi);
                cur_start = cur_ep.cur_start;
                host_u256_add_u128(&cur_start, &cur_start, ep_lo, ep_hi);
                if (has_u64_span && keys_checked >= span_keys && host_u256_cmp(&cur_start, &end_key) > 0) {
                    break;
                }
            }

            if (next_ep.valid) {
                cur_ep = next_ep;
            } else {
                uint32_t next_stage_idx = cur_ep.stage_idx ^ 1u;
                p71_prepare_epoch(cfg, &G, &start_key, &end_key, &cur_start, t0,
                                  n_threads, max_grid_threads, dev_m, dev_bkeys, next_stage_idx,
                                  &rng_state, &random_jumps, &h_stages[next_stage_idx], &cur_ep);
            }
        }
    }

    out->elapsed_ms    = p71_cuda_now_ms() - t0;
    out->keys_checked  = keys_checked;
    out->mkeys_per_sec = (out->elapsed_ms > 0.0) ? ((double)keys_checked / (out->elapsed_ms * 1000.0)) : 0.0;
    out->interrupted   = p71_stop_requested() && (h_found.found == 0u);

    if (h_found.found != 0u) {
        kng_fe256_t cand;
        memcpy(cand.d, h_found.key_d, 32u);
        if (host_u256_cmp(&cand, &start_key) >= 0 && host_u256_cmp(&cand, &end_key) <= 0) {
            kng_affine_t pt;
            kng_scalar_mul_u256(&pt, &cand, &G);
            uint8_t check_h160[20];
            p71_pubkey_to_hash160(check_h160, &pt);
            if (memcmp(check_h160, cfg->target_h160, 20u) == 0) {
                out->found   = true;
                out->privkey = cand;
                p71_u256_to_compact_hex(out->privkey_hex, &cand);
                p71_privkey_to_wif(out->wif, &cand);
                p71_encode_p2pkh_address(out->matched_address, cfg->target_h160);
#if !defined(_WIN32)
                if (!cfg->quiet) {
                    const char *fpath = cfg->found_path[0] ? cfg->found_path : "FOUND_PUZZLE71_KEY.txt";
                    char rec[512];
                    int rn = snprintf(rec, sizeof(rec),
                                      "=== BTCROO PUZZLE #71 GPU #%d HIT (ts=%lld) ===\n"
                                      "Address    : %s\n"
                                      "PrivateKey : 0x%s\n"
                                      "WIF (comp) : %s\n\n",
                                      dev_id, (long long)time(nullptr),
                                      out->matched_address, out->privkey_hex, out->wif);
                    if (rn > 0) {
                        int fd = open(fpath, O_WRONLY | O_CREAT | O_APPEND, 0600);
                        if (fd >= 0) {
                            (void)fchmod(fd, 0600);
                            ssize_t wr = write(fd, rec, (size_t)rn);
                            (void)wr;
                            (void)fsync(fd);
                            (void)close(fd);
                        }
                    }
                }
#endif
                p71_request_stop();
            }
        }
    }

cleanup:
    if (use_wd) kng_watchdog_shutdown(&wd);
    if (stream) (void)cudaStreamSynchronize(stream);
    if (d_anchors) cudaFree(d_anchors);
    if (d_ckeys)   cudaFree(d_ckeys);
    if (using_cached_slot) {
#if !defined(_WIN32)
        pthread_mutex_lock(&s_p71_const_mu);
#endif
        if (stream && d_found && h_found_pin && h_stages) {
            s_p71_dev_slots[dev_id].stream      = stream;
            s_p71_dev_slots[dev_id].d_found     = d_found;
            s_p71_dev_slots[dev_id].h_found_pin = h_found_pin;
            s_p71_dev_slots[dev_id].h_stages    = h_stages;
            s_p71_dev_slots[dev_id].inited      = true;
            s_p71_dev_slots[dev_id].in_use      = false;
#if !defined(_WIN32)
            pthread_mutex_unlock(&s_p71_const_mu);
#endif
            return (out->error_msg[0] == '\0');
        }
        s_p71_dev_slots[dev_id].inited = false;
        s_p71_dev_slots[dev_id].in_use = false;
#if !defined(_WIN32)
        pthread_mutex_unlock(&s_p71_const_mu);
#endif
    }
    if (d_found)     cudaFree(d_found);
    if (h_found_pin) cudaFreeHost(h_found_pin);
    if (h_stages)    cudaFreeHost(h_stages);
    if (stream)      cudaStreamDestroy(stream);
    return (out->error_msg[0] == '\0');
}

struct P71GpuWorkerArg {
    p71_config_t cfg;
    int          dev_id;
    p71_result_t res;
    bool         ok;
};

#if !defined(_WIN32)
static void *p71_gpu_worker_fn(void *p) {
    P71GpuWorkerArg *arg = (P71GpuWorkerArg *)p;
    arg->ok = p71_scan_cuda_single(&arg->cfg, arg->dev_id, &arg->res);
    return nullptr;
}
#endif

extern "C" bool p71_scan_cuda(const p71_config_t *cfg, p71_result_t *out) {
    if (!cfg || !out) return false;
    memset(out, 0, sizeof(*out));

    int dev_cnt = p71_cuda_device_count();
    if (dev_cnt <= 0) {
        snprintf(out->error_msg, sizeof(out->error_msg), "no CUDA-capable GPU detected");
        return false;
    }

    int sel_devs[32];
    int n_sel = p71_resolve_cuda_devices(cfg, dev_cnt, sel_devs, out->error_msg, sizeof(out->error_msg));
    if (n_sel <= 0) return false;

    if (n_sel == 1) {
        return p71_scan_cuda_single(cfg, sel_devs[0], out);
    }

#if defined(_WIN32)
    return p71_scan_cuda_single(cfg, sel_devs[0], out);
#else
    kng_fe256_t start_key, end_key;
    if (!p71_resolve_range(cfg, &start_key, &end_key, out->error_msg, sizeof(out->error_msg))) {
        return false;
    }

    uint64_t tiny_span = 0ULL;
    if (!cfg->random_mode && host_u256_span_u64(&tiny_span, &start_key, &end_key) &&
        tiny_span < (uint64_t)n_sel * (uint64_t)(2u * P71_MAX_M + 1u)) {
        return p71_scan_cuda_single(cfg, sel_devs[0], out);
    }

    uint64_t base_seed = cfg->random_seed;
    const bool is_rand = cfg->random_mode || cfg->middle_out_mode;
    if (is_rand && base_seed == 0ULL) {
        FILE *ur = fopen("/dev/urandom", "rb");
        if (ur) {
            if (fread(&base_seed, sizeof(base_seed), 1, ur) != 1) base_seed = 0ULL;
            fclose(ur);
        }
        if (base_seed == 0ULL) {
            base_seed = ((uint64_t)time(nullptr) ^ ((uint64_t)kng_monotonic_ms() << 21)) ^ 0x9e3779b97f4a7c15ULL;
        }
    }

    kng_fe256_t diff, chunk, cur_lo = start_key;
    host_u256_sub_fe(&diff, &end_key, &start_key);
    host_u256_div_u32(&chunk, &diff, (uint32_t)n_sel);

    P71GpuWorkerArg *args = (P71GpuWorkerArg *)calloc((size_t)n_sel, sizeof(P71GpuWorkerArg));
    pthread_t       *ths  = (pthread_t *)calloc((size_t)n_sel, sizeof(pthread_t));
    if (!args || !ths) {
        free(args);
        free(ths);
        snprintf(out->error_msg, sizeof(out->error_msg), "out of memory launching multi-GPU threads");
        return false;
    }

    double t0 = p71_cuda_now_ms();
    for (int g = 0; g < n_sel; ++g) {
        args[g].cfg    = *cfg;
        args[g].dev_id = sel_devs[g];
        args[g].cfg.cuda_device = sel_devs[g];
        args[g].cfg.cuda_devices_spec[0] = '\0';

        if (cfg->max_keys > 0ULL) {
            args[g].cfg.max_keys = (cfg->max_keys + (uint64_t)n_sel - 1ULL) / (uint64_t)n_sel;
        }
        if (is_rand) {
            args[g].cfg.random_mode = true;
            args[g].cfg.random_seed = base_seed ^ ((uint64_t)(g + 1) * 0x9e3779b97f4a7c15ULL);
        } else {
            args[g].cfg.has_start      = true;
            args[g].cfg.has_end        = true;
            args[g].cfg.skip_start_pct = 0.0;
            args[g].cfg.skip_end_pct   = 0.0;
            args[g].cfg.start_key      = cur_lo;
            if (g + 1 < n_sel) {
                host_u256_add_fe(&args[g].cfg.end_key, &cur_lo, &chunk);
                host_u256_add_u64(&cur_lo, &args[g].cfg.end_key, 1ULL);
            } else {
                args[g].cfg.end_key = end_key;
            }
        }
        pthread_create(&ths[g], nullptr, p71_gpu_worker_fn, &args[g]);
    }

    for (int g = 0; g < n_sel; ++g) {
        pthread_join(ths[g], nullptr);
    }
    double elapsed_ms = p71_cuda_now_ms() - t0;

    uint64_t total_keys = 0ULL;
    int      hit_idx    = -1;
    for (int g = 0; g < n_sel; ++g) {
        if (!args[g].ok && out->error_msg[0] == '\0') {
            snprintf(out->error_msg, sizeof(out->error_msg), "%s", args[g].res.error_msg);
        }
        total_keys += args[g].res.keys_checked;
        if (args[g].res.found && hit_idx < 0) hit_idx = g;
    }

    if (out->error_msg[0] != '\0') {
        free(args);
        free(ths);
        return false;
    }

    if (hit_idx >= 0) {
        *out = args[hit_idx].res;
    }

    size_t pos = (size_t)snprintf(out->backend_name, sizeof(out->backend_name),
                                  "CUDA Multi-GPU (%d GPUs: ", n_sel);
    for (int g = 0; g < n_sel && pos + 8u < sizeof(out->backend_name); ++g) {
        cudaDeviceProp dp;
        const char *gname = (cudaGetDeviceProperties(&dp, sel_devs[g]) == cudaSuccess) ? dp.name : "GPU";
        pos += (size_t)snprintf(out->backend_name + pos, sizeof(out->backend_name) - pos,
                                "%s#%d %.28s", (g > 0) ? " + " : "", sel_devs[g], gname);
    }
    if (pos + 2u < sizeof(out->backend_name)) {
        snprintf(out->backend_name + pos, sizeof(out->backend_name) - pos, ")");
    }

    out->keys_checked  = total_keys;
    out->elapsed_ms    = elapsed_ms;
    out->mkeys_per_sec = (elapsed_ms > 0.0) ? ((double)total_keys / (elapsed_ms * 1000.0)) : 0.0;
    out->interrupted   = p71_stop_requested() && (hit_idx < 0);

    free(args);
    free(ths);
    return true;
#endif
}
