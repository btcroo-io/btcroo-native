#include "glv6_engine.h"
#include "p71_engine.h"
#include "protocol.h"
#include "safety_watchdog.h"

#include <cuda_runtime.h>
#include <atomic>
#include <ctype.h>
#include <inttypes.h>
#include <mutex>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <thread>
#include <time.h>
#include <vector>

#if defined(_WIN32)
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <windows.h>
#else
#  include <fcntl.h>
#  include <sys/stat.h>
#  include <unistd.h>
#endif

#if defined(_MSC_VER) && !defined(__CUDA_ARCH__) && !defined(__builtin_expect)
#define __builtin_expect(expr, val) (expr)
#endif

/* ============================================================================
 * BTCroo Full-Curve 256-Bit secp256k1 Covariant GLV-6 (mu_6) CUDA Backend
 *   - Supports sm_61..sm_120 (Pascal, Volta, Turing, Ampere, Ada, Hopper, Blackwell)
 *   - Single-GPU & Multi-GPU C++17 threads sharing a 64-shard host DP table
 *   - ZERO "=&r" PTX constraints: scoped {.reg .u32 ...;} virtual registers
 *   - 32-bit/64-bit Hybrid Solinas MSB GLV-3 Argmin Oracle (< 0.04% fallback)
 *   - < 2 KiB SMEM-cached 48-jump rotated jump table + Warp-Butterfly SafeGCD30
 *   - Exact 0-M pre-inversion 2-cycle & mu_3 3-cycle canonical x_min escape
 *   - Read-only NVML PI thermal governor + WDDM TDR <= 28 ms slice cap
 * ============================================================================ */

#define GLV6_CUDA_DEF_THR      256u
#define GLV6_CUDA_STEPS_CALL   64u
#define GLV6_CUDA_DP_RING_CAP  32768u
#define GLV6_CUDA_DP_SHARDS    64u
#define GLV6_CUDA_SHARD_INIT   4096u
#define GLV6_CUDA_SHARD_MAX    (1u << 20)
#define GLV6_CUDA_MAX_GPUS     32

#define GLV6_CUDA_CHECK(call)                                                   \
    do {                                                                        \
        cudaError_t _e = (call);                                                \
        if (_e != cudaSuccess) {                                                \
            snprintf(err_buf, err_cap, "CUDA %s failed (%s:%d): %s",            \
                     #call, __FILE__, __LINE__, cudaGetErrorString(_e));        \
            goto cleanup;                                                       \
        }                                                                       \
    } while (0)

struct Glv6Fe256 {
    uint32_t d[8];
};

struct Glv6AffNoInf {
    Glv6Fe256 x;
    Glv6Fe256 y;
};

struct Glv6RawDp {
    Glv6Fe256 x;
    Glv6Fe256 y;
    Glv6Fe256 wa;
    Glv6Fe256 wb;
    uint32_t  walker_id;
};

struct Glv6DpRing {
    uint32_t  count;
    Glv6RawDp recs[GLV6_CUDA_DP_RING_CAP];
};

/* Lossless L2-resident 16B ulonglong2 bucket pre-filter (4 x ulonglong2 = 64B cache line = 16x32b tags) */
#define GLV6_L2_BKT_VEC        4u
#define GLV6_L2_BKT_SLOTS      16u
#define GLV6_HOST_RING_CAP     (GLV6_CUDA_DP_RING_CAP * 2u)

struct Glv6HostRing {
    Glv6RawDp recs[GLV6_HOST_RING_CAP];
};

struct Glv6L2Ctrl {
    uint32_t           host_cnt;
    uint32_t           l2_ins_cnt;
    uint32_t           same_bkt_flag;
    uint32_t           n_dp;
    unsigned long long steps_total;
};

struct Glv6SpawnItem {
    uint32_t  tid;
    uint32_t  inf;
    Glv6Fe256 x;
    Glv6Fe256 y;
    Glv6Fe256 wa;
    Glv6Fe256 wb;
};

/* Constant device tables (< 3 KiB total) */
__constant__ Glv6Fe256 c_glv6_beta;
__constant__ Glv6Fe256 c_glv6_beta2;
__constant__ Glv6Fe256 c_glv6_lambda;
__constant__ Glv6Fe256 c_glv6_jx[GLV6_MJ][3];
__constant__ Glv6Fe256 c_glv6_jy[GLV6_MJ];
__constant__ Glv6Fe256 c_glv6_j_neg_y[GLV6_MJ];
__constant__ Glv6Fe256 c_glv6_ja_rot[GLV6_MJ][3];
__constant__ Glv6Fe256 c_glv6_jb_rot[GLV6_MJ][3];
__constant__ uint32_t  c_glv6_ja_is_zero[GLV6_MJ];
__constant__ uint32_t  c_glv6_jb_is_zero[GLV6_MJ];
__constant__ uint32_t  c_glv6_dp_bits;
__constant__ uint32_t  c_glv6_dp_mask;
__constant__ uint32_t  c_glv6_dp_mask_hi;
__constant__ uint32_t  c_glv6_max_trail;
__constant__ uint32_t  c_glv6_bench_only;

/* ==================== Scoped-PTX 256-bit secp256k1 Field Math ==================== */

__device__ __forceinline__ Glv6Fe256 glv6_dev_fe_zero() {
    Glv6Fe256 r = {{ 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u }};
    return r;
}

__device__ __forceinline__ Glv6Fe256 glv6_dev_fe_one() {
    Glv6Fe256 r = {{ 1u, 0u, 0u, 0u, 0u, 0u, 0u, 0u }};
    return r;
}

__device__ __forceinline__ bool glv6_dev_fe_is_zero(const Glv6Fe256 &a) {
    if (__builtin_expect(a.d[0] != 0u, 1)) return false;
    return (a.d[0] | a.d[1] | a.d[2] | a.d[3] |
            a.d[4] | a.d[5] | a.d[6] | a.d[7]) == 0u;
}

__device__ __forceinline__ int glv6_dev_fe_cmp(const Glv6Fe256 &a, const Glv6Fe256 &b) {
    #pragma unroll
    for (int i = 7; i >= 0; --i) {
        if (a.d[i] != b.d[i]) return (a.d[i] < b.d[i]) ? -1 : 1;
    }
    return 0;
}

__device__ __forceinline__ void glv6_dev_fe_norm_inplace(Glv6Fe256 &a) {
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

__device__ __forceinline__ Glv6Fe256 glv6_dev_fe_add(const Glv6Fe256 &a, const Glv6Fe256 &b) {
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
    Glv6Fe256 r = {{ t0, t1, t2, t3, t4, t5, t6, t7 }};
    glv6_dev_fe_norm_inplace(r);
    return r;
}

__device__ __forceinline__ Glv6Fe256 glv6_dev_fe_sub(const Glv6Fe256 &a, const Glv6Fe256 &b) {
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
    Glv6Fe256 r = {{ t0, t1, t2, t3, t4, t5, t6, t7 }};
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
    Glv6Fe256 r = {{ t0, t1, t2, t3, t4, t5, t6, t7 }};
    return r;
#endif
}

__device__ __forceinline__ Glv6Fe256 glv6_dev_fe_neg(const Glv6Fe256 &a) {
    Glv6Fe256 t = a;
    glv6_dev_fe_norm_inplace(t);
    if (glv6_dev_fe_is_zero(t)) return t;
    const Glv6Fe256 p = {{
        0xFFFFFC2Fu, 0xFFFFFFFEu, 0xFFFFFFFFu, 0xFFFFFFFFu,
        0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu
    }};
    return glv6_dev_fe_sub(p, t);
}

__device__ __forceinline__ Glv6Fe256 glv6_dev_fe_sub2_norm(
    const Glv6Fe256 &a,
    const Glv6Fe256 &b,
    const Glv6Fe256 &c
) {
    Glv6Fe256 r = glv6_dev_fe_sub(glv6_dev_fe_sub(a, b), c);
    glv6_dev_fe_norm_inplace(r);
    return r;
}

template <int DO_NORM>
__device__ __forceinline__ Glv6Fe256 glv6_dev_fe_reduce_512(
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
    Glv6Fe256 r = {{ t0, t1, t2, t3, t4, t5, t6, t7 }};
    if (DO_NORM) glv6_dev_fe_norm_inplace(r);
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
    Glv6Fe256 r = {{ r0, r1, r2, r3, r4, r5, r6, r7 }};
    if (DO_NORM) glv6_dev_fe_norm_inplace(r);
    return r;
#endif
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 700)
__device__ __forceinline__ void glv6_mul128_row_sm61(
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

#define GLV6_RP_M0(dst, x, y)     "mul.wide.u32 " dst ", " x ", " y ";\n\t"
#define GLV6_RP_MACC(dst, x, y)   "mul.wide.u32 _p, " x ", " y ";\n\tadd.cc.u64 " dst ", " dst ", _p;\n\t"
#define GLV6_RP_MACCC(dst, x, y)  "mul.wide.u32 _p, " x ", " y ";\n\taddc.cc.u64 " dst ", " dst ", _p;\n\t"
#define GLV6_RP_MACEND(dst, x, y) "mul.wide.u32 _p, " x ", " y ";\n\taddc.u64 " dst ", " dst ", _p;\n\t"
#define GLV6_RP_MCINIT(dst, x, y) "mul.wide.u32 _p, " x ", " y ";\n\taddc.u64 " dst ", _p, 0;\n\t"

template <int DO_NORM>
__device__ __forceinline__ Glv6Fe256 glv6_dev_fe_mul_tpl(const Glv6Fe256 &a, const Glv6Fe256 &b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 700)
    uint32_t a0 = a.d[0], a1 = a.d[1], a2 = a.d[2], a3 = a.d[3];
    uint32_t a4 = a.d[4], a5 = a.d[5], a6 = a.d[6], a7 = a.d[7];
    uint32_t b0 = b.d[0], b1 = b.d[1], b2 = b.d[2], b3 = b.d[3];
    uint32_t b4 = b.d[4], b5 = b.d[5], b6 = b.d[6], b7 = b.d[7];
    uint32_t t0, t1, t2, t3, t4, t5, t6, t7;
    glv6_mul128_row_sm61(t0, t1, t2, t3, t4, t5, t6, t7, a0, a1, a2, a3, b0, b1, b2, b3);
    uint32_t sa0, sa1, sa2, sa3, ca, sb0, sb1, sb2, sb3, cb;
    asm("add.cc.u32 %0,%5,%9;\n\taddc.cc.u32 %1,%6,%10;\n\taddc.cc.u32 %2,%7,%11;\n\taddc.cc.u32 %3,%8,%12;\n\taddc.u32 %4,0,0;\n\t"
        : "=r"(sa0), "=r"(sa1), "=r"(sa2), "=r"(sa3), "=r"(ca)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(a4), "r"(a5), "r"(a6), "r"(a7));
    asm("add.cc.u32 %0,%5,%9;\n\taddc.cc.u32 %1,%6,%10;\n\taddc.cc.u32 %2,%7,%11;\n\taddc.cc.u32 %3,%8,%12;\n\taddc.u32 %4,0,0;\n\t"
        : "=r"(sb0), "=r"(sb1), "=r"(sb2), "=r"(sb3), "=r"(cb)
        : "r"(b0), "r"(b1), "r"(b2), "r"(b3), "r"(b4), "r"(b5), "r"(b6), "r"(b7));
    uint32_t t8, t9, t10, t11, t12, t13, t14, t15;
    glv6_mul128_row_sm61(t8, t9, t10, t11, t12, t13, t14, t15, a4, a5, a6, a7, b4, b5, b6, b7);
    uint32_t p0, p1, p2, p3, p4, p5, p6, p7;
    glv6_mul128_row_sm61(p0, p1, p2, p3, p4, p5, p6, p7, sa0, sa1, sa2, sa3, sb0, sb1, sb2, sb3);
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
    return glv6_dev_fe_reduce_512<DO_NORM>(t0, t1, t2, t3, t4, t5, t6, t7,
                                           t8, t9, t10, t11, t12, t13, t14, t15);
#else
    uint32_t t0, t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11, t12, t13, t14, t15;
    asm(
        "{\n\t"
        ".reg .u64 _e0,_e1,_e2,_e3,_e4,_e5,_e6,_e7, _o0,_o1,_o2,_o3,_o4,_o5,_o6, _p;\n\t"
        ".reg .u32 _o15;\n\t"
        ".reg .u32 _el0,_eh0,_el1,_eh1,_el2,_eh2,_el3,_eh3,_el4,_eh4,_el5,_eh5,_el6,_eh6,_el7,_eh7;\n\t"
        ".reg .u32 _ol0,_oh0,_ol1,_oh1,_ol2,_oh2,_ol3,_oh3,_ol4,_oh4,_ol5,_oh5,_ol6,_oh6;\n\t"
        GLV6_RP_M0("_e0", "%16", "%24") GLV6_RP_M0("_e1", "%16", "%26") GLV6_RP_M0("_e2", "%16", "%28") GLV6_RP_M0("_e3", "%16", "%30")
        GLV6_RP_MACC("_e1", "%18", "%24") GLV6_RP_MACCC("_e2", "%18", "%26") GLV6_RP_MACCC("_e3", "%18", "%28") GLV6_RP_MCINIT("_e4", "%18", "%30")
        GLV6_RP_MACC("_e1", "%17", "%25") GLV6_RP_MACCC("_e2", "%17", "%27") GLV6_RP_MACCC("_e3", "%17", "%29") GLV6_RP_MACCC("_e4", "%17", "%31")
        "addc.u64 _e5, 0, 0;\n\t"
        GLV6_RP_MACC("_e2", "%20", "%24") GLV6_RP_MACCC("_e3", "%20", "%26") GLV6_RP_MACCC("_e4", "%20", "%28") GLV6_RP_MACEND("_e5", "%20", "%30")
        GLV6_RP_MACC("_e2", "%19", "%25") GLV6_RP_MACCC("_e3", "%19", "%27") GLV6_RP_MACCC("_e4", "%19", "%29") GLV6_RP_MACCC("_e5", "%19", "%31")
        "addc.u64 _e6, 0, 0;\n\t"
        GLV6_RP_MACC("_e3", "%22", "%24") GLV6_RP_MACCC("_e4", "%22", "%26") GLV6_RP_MACCC("_e5", "%22", "%28") GLV6_RP_MACEND("_e6", "%22", "%30")
        GLV6_RP_MACC("_e3", "%21", "%25") GLV6_RP_MACCC("_e4", "%21", "%27") GLV6_RP_MACCC("_e5", "%21", "%29") GLV6_RP_MACCC("_e6", "%21", "%31")
        GLV6_RP_MCINIT("_e7", "%23", "%31")
        GLV6_RP_MACC("_e4", "%23", "%25") GLV6_RP_MACCC("_e5", "%23", "%27") GLV6_RP_MACCC("_e6", "%23", "%29") "addc.u64 _e7, _e7, 0;\n\t"
        GLV6_RP_M0("_o0", "%16", "%25") GLV6_RP_M0("_o1", "%16", "%27") GLV6_RP_M0("_o2", "%16", "%29") GLV6_RP_M0("_o3", "%16", "%31")
        GLV6_RP_MACC("_o0", "%17", "%24") GLV6_RP_MACCC("_o1", "%17", "%26") GLV6_RP_MACCC("_o2", "%17", "%28") GLV6_RP_MACCC("_o3", "%17", "%30")
        "addc.u64 _o4, 0, 0;\n\t"
        GLV6_RP_MACC("_o1", "%18", "%25") GLV6_RP_MACCC("_o2", "%18", "%27") GLV6_RP_MACCC("_o3", "%18", "%29") GLV6_RP_MACEND("_o4", "%18", "%31")
        GLV6_RP_MACC("_o1", "%19", "%24") GLV6_RP_MACCC("_o2", "%19", "%26") GLV6_RP_MACCC("_o3", "%19", "%28") GLV6_RP_MACCC("_o4", "%19", "%30")
        "addc.u64 _o5, 0, 0;\n\t"
        GLV6_RP_MACC("_o2", "%20", "%25") GLV6_RP_MACCC("_o3", "%20", "%27") GLV6_RP_MACCC("_o4", "%20", "%29") GLV6_RP_MACEND("_o5", "%20", "%31")
        GLV6_RP_MACC("_o2", "%21", "%24") GLV6_RP_MACCC("_o3", "%21", "%26") GLV6_RP_MACCC("_o4", "%21", "%28") GLV6_RP_MACCC("_o5", "%21", "%30")
        "addc.u64 _o6, 0, 0;\n\t"
        GLV6_RP_MACC("_o3", "%22", "%25") GLV6_RP_MACCC("_o4", "%22", "%27") GLV6_RP_MACCC("_o5", "%22", "%29") GLV6_RP_MACEND("_o6", "%22", "%31")
        GLV6_RP_MACC("_o3", "%23", "%24") GLV6_RP_MACCC("_o4", "%23", "%26") GLV6_RP_MACCC("_o5", "%23", "%28") GLV6_RP_MACCC("_o6", "%23", "%30")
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
    return glv6_dev_fe_reduce_512<DO_NORM>(t0, t1, t2, t3, t4, t5, t6, t7,
                                           t8, t9, t10, t11, t12, t13, t14, t15);
#endif
}

template <int DO_NORM>
__device__ __forceinline__ Glv6Fe256 glv6_dev_fe_sqr_tpl(const Glv6Fe256 &a) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    uint32_t u0, u1, u2, u3, u4, u5, u6, u7, u8, u9, u10, u11, u12, u13, u14, u15;
    asm(
        "{\n\t"
        ".reg .u64 _e1,_e2,_e3,_e4,_e5,_e6, _o0,_o1,_o2,_o3,_o4,_o5,_o6, _p;\n\t"
        ".reg .u32 _e14, _dh0;\n\t"
        ".reg .u32 _el1,_eh1,_el2,_eh2,_el3,_eh3,_el4,_eh4,_el5,_eh5,_el6,_eh6;\n\t"
        ".reg .u32 _ol0,_oh0,_ol1,_oh1,_ol2,_oh2,_ol3,_oh3,_ol4,_oh4,_ol5,_oh5,_ol6,_oh6;\n\t"
        GLV6_RP_M0("_e1", "%16", "%18") GLV6_RP_M0("_e2", "%16", "%20") GLV6_RP_M0("_e3", "%16", "%22")
        GLV6_RP_MACC("_e2", "%17", "%19") GLV6_RP_MACCC("_e3", "%17", "%21") GLV6_RP_MCINIT("_e4", "%17", "%23")
        GLV6_RP_MACC("_e3", "%18", "%20") GLV6_RP_MACCC("_e4", "%18", "%22") "addc.u64 _e5, 0, 0;\n\t"
        GLV6_RP_MACC("_e4", "%19", "%21") GLV6_RP_MACEND("_e5", "%19", "%23")
        GLV6_RP_MACC("_e5", "%20", "%22") GLV6_RP_MCINIT("_e6", "%21", "%23")
        GLV6_RP_M0("_o0", "%16", "%17") GLV6_RP_M0("_o1", "%16", "%19") GLV6_RP_M0("_o2", "%16", "%21") GLV6_RP_M0("_o3", "%16", "%23")
        GLV6_RP_MACC("_o1", "%17", "%18") GLV6_RP_MACCC("_o2", "%17", "%20") GLV6_RP_MACCC("_o3", "%17", "%22") "addc.u64 _o4, 0, 0;\n\t"
        GLV6_RP_MACC("_o2", "%18", "%19") GLV6_RP_MACCC("_o3", "%18", "%21") GLV6_RP_MACEND("_o4", "%18", "%23")
        GLV6_RP_MACC("_o3", "%19", "%20") GLV6_RP_MACCC("_o4", "%19", "%22") "addc.u64 _o5, 0, 0;\n\t"
        GLV6_RP_MACC("_o4", "%20", "%21") GLV6_RP_MACEND("_o5", "%20", "%23")
        GLV6_RP_MACC("_o5", "%21", "%22") GLV6_RP_MCINIT("_o6", "%22", "%23")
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
        GLV6_RP_MACCC("_o0", "%17", "%17")
        GLV6_RP_MACCC("_o1", "%18", "%18")
        GLV6_RP_MACCC("_o2", "%19", "%19")
        GLV6_RP_MACCC("_o3", "%20", "%20")
        GLV6_RP_MACCC("_o4", "%21", "%21")
        GLV6_RP_MACCC("_o5", "%22", "%22")
        GLV6_RP_MACEND("_o6", "%23", "%23")
        "mov.b64 {%2, %3},  _o0; mov.b64 {%4, %5},  _o1; mov.b64 {%6, %7},  _o2; mov.b64 {%8, %9}, _o3;\n\t"
        "mov.b64 {%10,%11}, _o4; mov.b64 {%12,%13}, _o5; mov.b64 {%14,%15}, _o6;\n\t"
        "}\n\t"
        : "=r"(u0), "=r"(u1), "=r"(u2), "=r"(u3), "=r"(u4), "=r"(u5), "=r"(u6), "=r"(u7),
          "=r"(u8), "=r"(u9), "=r"(u10), "=r"(u11), "=r"(u12), "=r"(u13), "=r"(u14), "=r"(u15)
        : "r"(a.d[0]), "r"(a.d[1]), "r"(a.d[2]), "r"(a.d[3]),
          "r"(a.d[4]), "r"(a.d[5]), "r"(a.d[6]), "r"(a.d[7])
    );
    return glv6_dev_fe_reduce_512<DO_NORM>(u0, u1, u2, u3, u4, u5, u6, u7,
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
    return glv6_dev_fe_reduce_512<DO_NORM>(u0, u1, u2, u3, u4, u5, u6, u7,
                                           u8, u9, u10, u11, u12, u13, u14, u15);
#endif
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 700)
__device__ __noinline__ Glv6Fe256 glv6_dev_fe_mul_sm61_ni(Glv6Fe256 a, Glv6Fe256 b) {
    return glv6_dev_fe_mul_tpl<0>(a, b);
}
#endif

__device__ __forceinline__ Glv6Fe256 glv6_dev_fe_mul_walk(const Glv6Fe256 &a, const Glv6Fe256 &b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 700)
    return glv6_dev_fe_mul_sm61_ni(a, b);
#else
    return glv6_dev_fe_mul_tpl<0>(a, b);
#endif
}

__device__ __forceinline__ Glv6Fe256 glv6_dev_fe_sqr_walk(const Glv6Fe256 &a) {
    return glv6_dev_fe_sqr_tpl<0>(a);
}

/* ==================== Warp-Cooperative 8-Way 4-Lane SafeGCD30 Batch Inversion ==================== */
#define GLV6_P_INV30 0x12253531u

__device__ __noinline__ void glv6_fe_inv_sg30_4L_8way_smem(
    Glv6Fe256 *s_roots,
    uint32_t   root_idx,
    uint32_t   num_roots,
    uint32_t   lane
) {
    const int32_t P30[9] = {
        0x3FFFFC2F, 0x3FFFFFFB, 0x3FFFFFFF, 0x3FFFFFFF,
        0x3FFFFFFF, 0x3FFFFFFF, 0x3FFFFFFF, 0x3FFFFFFF, 0xFFFF
    };
    const uint32_t base = lane & ~3u;
    const uint32_t gl   = lane & 3u;
    Glv6Fe256 a = (gl == 0u && root_idx < num_roots) ? s_roots[root_idx] : glv6_dev_fe_one();
    int z_flag = 0;
    if (gl == 0u) {
        glv6_dev_fe_norm_inplace(a);
        z_flag = (int)glv6_dev_fe_is_zero(a);
        if (z_flag) a = glv6_dev_fe_one();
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
#define GLV6_P3A_S0 \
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
#define GLV6_P3A_S1 \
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
#define GLV6_P3A_S2 \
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
#define GLV6_P3A_T3  GLV6_P3A_S0 GLV6_P3A_S1 GLV6_P3A_S2
#define GLV6_P3A_T15 GLV6_P3A_T3 GLV6_P3A_T3 GLV6_P3A_T3 GLV6_P3A_T3 GLV6_P3A_T3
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
            GLV6_P3A_T15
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
            GLV6_P3A_T15
            "mov.s32 %0, _c;\n\tmov.s32 %1, _a0;\n\tmov.s32 %2, _b;\n\t"
            "}\n\t"
            : "+r"(c_val), "=r"(A0_2), "=r"(B2)
            : "r"(a0_in2), "r"(g2_lo)
        );
#undef GLV6_P3A_T15
#undef GLV6_P3A_T3
#undef GLV6_P3A_S2
#undef GLV6_P3A_S1
#undef GLV6_P3A_S0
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
        int32_t m_raw = (int32_t)(((uint32_t)lo[0] * GLV6_P_INV30) & 0x3FFFFFFFu);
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
    Glv6Fe256 out = glv6_dev_fe_zero();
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
        glv6_dev_fe_norm_inplace(out);
    }
    if (gl == 2u && root_idx < num_roots) {
        s_roots[root_idx] = out;
    }
}

__device__ __forceinline__ Glv6Fe256 glv6_dev_fe_shfl_xor(const Glv6Fe256 &v, int mask) {
    Glv6Fe256 r;
    #pragma unroll
    for (int i = 0; i < 8; ++i) r.d[i] = __shfl_xor_sync(0xFFFFFFFFu, v.d[i], mask);
    return r;
}

__device__ __forceinline__ Glv6Fe256 glv6_dev_fe_shfl_idx(const Glv6Fe256 &v, int src_lane) {
    Glv6Fe256 r;
    #pragma unroll
    for (int i = 0; i < 8; ++i) r.d[i] = __shfl_sync(0xFFFFFFFFu, v.d[i], src_lane);
    return r;
}

template <uint32_t BLOCK_THREADS>
__device__ __forceinline__ Glv6Fe256 glv6_block_batch_inv(
    const Glv6Fe256 &val,
    Glv6Fe256 *s_warp_roots
) {
    constexpr uint32_t NUM_WARPS = BLOCK_THREADS / 32u;
    constexpr uint32_t INV_WARPS = (NUM_WARPS + 7u) / 8u;
    const uint32_t tid     = threadIdx.x;
    const uint32_t lane    = tid & 31u;
    const uint32_t warp_id = tid >> 5u;
    const bool odd = ((lane & 1u) != 0u);

    Glv6Fe256 p1       = glv6_dev_fe_shfl_xor(val, 1);
    Glv6Fe256 pair_val = p1;
    if (!odd) pair_val = glv6_dev_fe_mul_walk(val, p1);

    Glv6Fe256 p2   = glv6_dev_fe_shfl_idx(pair_val, (int)((lane ^ 2u) & ~1u));
    Glv6Fe256 work = p2;
    pair_val       = glv6_dev_fe_shfl_idx(pair_val, (int)(lane & ~1u));
    if ((lane & 3u) == 3u) work = glv6_dev_fe_mul_walk(pair_val, p2);

    Glv6Fe256 peer4 = glv6_dev_fe_shfl_idx(work, (int)((lane ^ 4u) | 3u));
    if (!odd || ((lane & 7u) == 7u)) work = glv6_dev_fe_mul_walk(work, peer4);

    Glv6Fe256 peer8 = glv6_dev_fe_shfl_idx(work, (int)((lane ^ 8u) | 7u));
    if (!odd || ((lane & 15u) == 15u)) work = glv6_dev_fe_mul_walk(work, peer8);

    Glv6Fe256 peer16 = glv6_dev_fe_shfl_idx(work, (int)((lane ^ 16u) | 15u));
    if (!odd || (lane == 31u)) work = glv6_dev_fe_mul_walk(work, peer16);

    if (lane == 31u) s_warp_roots[warp_id] = work;
    __syncthreads();

    if (warp_id < INV_WARPS) {
        const uint32_t root_idx = warp_id * 8u + (lane >> 2u);
        glv6_fe_inv_sg30_4L_8way_smem(s_warp_roots, root_idx, NUM_WARPS, lane);
    }
    __syncthreads();

    if (!odd) work = glv6_dev_fe_mul_walk(s_warp_roots[warp_id], work);
    Glv6Fe256 inv_pair = glv6_dev_fe_shfl_idx(work, (int)(lane & ~1u));
    return glv6_dev_fe_mul_walk(inv_pair, p1);
}

/* Addition-chain fallback modular inverse (only for rare 2^-255 dx == 0 tangent doubling) */
__device__ __noinline__ Glv6Fe256 glv6_dev_fe_inv(Glv6Fe256 a) {
    glv6_dev_fe_norm_inplace(a);
    if (glv6_dev_fe_is_zero(a)) return glv6_dev_fe_zero();
    Glv6Fe256 x2  = glv6_dev_fe_mul_tpl<0>(glv6_dev_fe_sqr_tpl<0>(a), a);
    Glv6Fe256 x3  = glv6_dev_fe_mul_tpl<0>(glv6_dev_fe_sqr_tpl<0>(x2), a);
    Glv6Fe256 t   = x3;
    for (int i = 0; i < 3; ++i) t = glv6_dev_fe_sqr_tpl<0>(t);
    Glv6Fe256 x6  = glv6_dev_fe_mul_tpl<0>(t, x3);
    t = x6;
    for (int i = 0; i < 3; ++i) t = glv6_dev_fe_sqr_tpl<0>(t);
    Glv6Fe256 x9  = glv6_dev_fe_mul_tpl<0>(t, x3);
    t = x9;
    for (int i = 0; i < 2; ++i) t = glv6_dev_fe_sqr_tpl<0>(t);
    Glv6Fe256 x11 = glv6_dev_fe_mul_tpl<0>(t, x2);
    t = x11;
    for (int i = 0; i < 11; ++i) t = glv6_dev_fe_sqr_tpl<0>(t);
    Glv6Fe256 x22 = glv6_dev_fe_mul_tpl<0>(t, x11);
    t = x22;
    for (int i = 0; i < 22; ++i) t = glv6_dev_fe_sqr_tpl<0>(t);
    Glv6Fe256 x44 = glv6_dev_fe_mul_tpl<0>(t, x22);
    t = x44;
    for (int i = 0; i < 44; ++i) t = glv6_dev_fe_sqr_tpl<0>(t);
    Glv6Fe256 x88 = glv6_dev_fe_mul_tpl<0>(t, x44);
    t = x88;
    for (int i = 0; i < 88; ++i) t = glv6_dev_fe_sqr_tpl<0>(t);
    Glv6Fe256 x176 = glv6_dev_fe_mul_tpl<0>(t, x88);
    t = x176;
    for (int i = 0; i < 44; ++i) t = glv6_dev_fe_sqr_tpl<0>(t);
    t = glv6_dev_fe_mul_tpl<0>(t, x44);
    for (int i = 0; i < 3; ++i) t = glv6_dev_fe_sqr_tpl<0>(t);
    Glv6Fe256 x223 = glv6_dev_fe_mul_tpl<0>(t, x3);
    t = x223;
    for (int i = 0; i < 23; ++i) t = glv6_dev_fe_sqr_tpl<0>(t);
    t = glv6_dev_fe_mul_tpl<0>(t, x22);
    for (int i = 0; i < 5; ++i) t = glv6_dev_fe_sqr_tpl<0>(t);
    t = glv6_dev_fe_mul_tpl<0>(t, a);
    for (int i = 0; i < 3; ++i) t = glv6_dev_fe_sqr_tpl<0>(t);
    t = glv6_dev_fe_mul_tpl<0>(t, x2);
    for (int i = 0; i < 2; ++i) t = glv6_dev_fe_sqr_tpl<0>(t);
    t = glv6_dev_fe_mul_tpl<1>(t, a);
    return t;
}

/* ==================== 256-Bit Scalar Arithmetic Modulo SECP_N ==================== */

__device__ __forceinline__ Glv6Fe256 glv6_dev_sc256_add(const Glv6Fe256 &a, const Glv6Fe256 &b) {
    uint32_t t0, t1, t2, t3, t4, t5, t6, t7, c1;
    uint32_t u0, u1, u2, u3, u4, u5, u6, u7, c2;
    asm(
        "{\n\t"
        ".reg .u32 _t0,_t1,_t2,_t3,_t4,_t5,_t6,_t7,_c1;\n\t"
        ".reg .u32 _u0,_u1,_u2,_u3,_u4,_u5,_u6,_u7,_c2;\n\t"
        "add.cc.u32  _t0, %17, %25;\n\t"
        "addc.cc.u32 _t1, %18, %26;\n\t"
        "addc.cc.u32 _t2, %19, %27;\n\t"
        "addc.cc.u32 _t3, %20, %28;\n\t"
        "addc.cc.u32 _t4, %21, %29;\n\t"
        "addc.cc.u32 _t5, %22, %30;\n\t"
        "addc.cc.u32 _t6, %23, %31;\n\t"
        "addc.cc.u32 _t7, %24, %32;\n\t"
        "addc.u32    _c1, 0,   0;\n\t"
        "add.cc.u32  _u0, _t0, 0x2fc9bebf;\n\t"
        "addc.cc.u32 _u1, _t1, 0x402da173;\n\t"
        "addc.cc.u32 _u2, _t2, 0x50b75fc4;\n\t"
        "addc.cc.u32 _u3, _t3, 0x45512319;\n\t"
        "addc.cc.u32 _u4, _t4, 1;\n\t"
        "addc.cc.u32 _u5, _t5, 0;\n\t"
        "addc.cc.u32 _u6, _t6, 0;\n\t"
        "addc.cc.u32 _u7, _t7, 0;\n\t"
        "addc.u32    _c2, _c1, 0;\n\t"
        "mov.u32 %0,_t0; mov.u32 %1,_t1; mov.u32 %2,_t2; mov.u32 %3,_t3;\n\t"
        "mov.u32 %4,_t4; mov.u32 %5,_t5; mov.u32 %6,_t6; mov.u32 %7,_t7;\n\t"
        "mov.u32 %8,_u0; mov.u32 %9,_u1; mov.u32 %10,_u2; mov.u32 %11,_u3;\n\t"
        "mov.u32 %12,_u4; mov.u32 %13,_u5; mov.u32 %14,_u6; mov.u32 %15,_u7;\n\t"
        "mov.u32 %16,_c2;\n\t"
        "}\n\t"
        : "=r"(t0), "=r"(t1), "=r"(t2), "=r"(t3),
          "=r"(t4), "=r"(t5), "=r"(t6), "=r"(t7),
          "=r"(u0), "=r"(u1), "=r"(u2), "=r"(u3),
          "=r"(u4), "=r"(u5), "=r"(u6), "=r"(u7), "=r"(c2)
        : "r"(a.d[0]), "r"(a.d[1]), "r"(a.d[2]), "r"(a.d[3]),
          "r"(a.d[4]), "r"(a.d[5]), "r"(a.d[6]), "r"(a.d[7]),
          "r"(b.d[0]), "r"(b.d[1]), "r"(b.d[2]), "r"(b.d[3]),
          "r"(b.d[4]), "r"(b.d[5]), "r"(b.d[6]), "r"(b.d[7])
    );
    (void)c1;
    Glv6Fe256 r;
    if (c2 != 0u) {
        r.d[0] = u0; r.d[1] = u1; r.d[2] = u2; r.d[3] = u3;
        r.d[4] = u4; r.d[5] = u5; r.d[6] = u6; r.d[7] = u7;
    } else {
        r.d[0] = t0; r.d[1] = t1; r.d[2] = t2; r.d[3] = t3;
        r.d[4] = t4; r.d[5] = t5; r.d[6] = t6; r.d[7] = t7;
    }
    return r;
}

__device__ __forceinline__ Glv6Fe256 glv6_dev_sc256_sub(const Glv6Fe256 &a, const Glv6Fe256 &b) {
    uint32_t d0, d1, d2, d3, d4, d5, d6, d7;
    asm(
        "{\n\t"
        ".reg .u32 _t0,_t1,_t2,_t3,_t4,_t5,_t6,_t7,_br;\n\t"
        ".reg .u32 _k0,_k1,_k2,_k3,_k4;\n\t"
        "sub.cc.u32  _t0, %8,  %16;\n\t"
        "subc.cc.u32 _t1, %9,  %17;\n\t"
        "subc.cc.u32 _t2, %10, %18;\n\t"
        "subc.cc.u32 _t3, %11, %19;\n\t"
        "subc.cc.u32 _t4, %12, %20;\n\t"
        "subc.cc.u32 _t5, %13, %21;\n\t"
        "subc.cc.u32 _t6, %14, %22;\n\t"
        "subc.cc.u32 _t7, %15, %23;\n\t"
        "subc.u32    _br, 0,   0;\n\t"
        "and.b32     _k0, _br, 0x2fc9bebf;\n\t"
        "and.b32     _k1, _br, 0x402da173;\n\t"
        "and.b32     _k2, _br, 0x50b75fc4;\n\t"
        "and.b32     _k3, _br, 0x45512319;\n\t"
        "and.b32     _k4, _br, 1;\n\t"
        "sub.cc.u32  %0,  _t0, _k0;\n\t"
        "subc.cc.u32 %1,  _t1, _k1;\n\t"
        "subc.cc.u32 %2,  _t2, _k2;\n\t"
        "subc.cc.u32 %3,  _t3, _k3;\n\t"
        "subc.cc.u32 %4,  _t4, _k4;\n\t"
        "subc.cc.u32 %5,  _t5, 0;\n\t"
        "subc.cc.u32 %6,  _t6, 0;\n\t"
        "subc.u32    %7,  _t7, 0;\n\t"
        "}\n\t"
        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3),
          "=r"(d4), "=r"(d5), "=r"(d6), "=r"(d7)
        : "r"(a.d[0]), "r"(a.d[1]), "r"(a.d[2]), "r"(a.d[3]),
          "r"(a.d[4]), "r"(a.d[5]), "r"(a.d[6]), "r"(a.d[7]),
          "r"(b.d[0]), "r"(b.d[1]), "r"(b.d[2]), "r"(b.d[3]),
          "r"(b.d[4]), "r"(b.d[5]), "r"(b.d[6]), "r"(b.d[7])
    );
    Glv6Fe256 r = {{ d0, d1, d2, d3, d4, d5, d6, d7 }};
    return r;
}

__device__ __forceinline__ Glv6Fe256 glv6_dev_sc256_neg(const Glv6Fe256 &a) {
    if (glv6_dev_fe_is_zero(a)) return glv6_dev_fe_zero();
    const Glv6Fe256 n = {{
        0xD0364141u, 0xBFD25E8Cu, 0xAF48A03Bu, 0xBAAEDCE6u,
        0xFFFFFFFEu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu
    }};
    return glv6_dev_sc256_sub(n, a);
}

/* ==================== GLV-3 Solinas MSB Argmin, Half-p, & Mix64 ==================== */

__device__ __forceinline__ uint64_t glv6_mix64_dev(uint64_t x) {
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

__device__ __forceinline__ bool glv6_gt_half_p_dev(Glv6Fe256 y) {
    glv6_dev_fe_norm_inplace(y);
    if (y.d[7] != 0x7FFFFFFFu) return y.d[7] > 0x7FFFFFFFu;
    if ((y.d[1] & y.d[2] & y.d[3] & y.d[4] & y.d[5] & y.d[6]) != 0xFFFFFFFFu) return false;
    return y.d[0] > 0x7FFFFE17u;
}

__device__ __forceinline__ Glv6Fe256 glv6_apply_beta_pow_dev(const Glv6Fe256 &x, uint32_t a_star) {
    if (a_star == 0u) return x;
    return glv6_dev_fe_mul_tpl<1>(x, (a_star == 1u) ? c_glv6_beta : c_glv6_beta2);
}

__device__ __forceinline__ uint32_t glv6_solinas_glv3_argmin_dev(
    Glv6Fe256 x,
    uint32_t *top16_xmin_out
) {
    glv6_dev_fe_norm_inplace(x);
    const uint64_t x0 = ((uint64_t)x.d[1] << 32) | (uint64_t)x.d[0];
    const uint64_t x1 = ((uint64_t)x.d[3] << 32) | (uint64_t)x.d[2];
    const uint64_t x2 = ((uint64_t)x.d[5] << 32) | (uint64_t)x.d[4];
    const uint64_t x3 = ((uint64_t)x.d[7] << 32) | (uint64_t)x.d[6];

    const uint64_t b0 = 0xc1396c28719501eeULL;
    const uint64_t b1 = 0x9cf0497512f58995ULL;
    const uint64_t b2 = 0x6e64479eac3434e9ULL;
    const uint64_t b3 = 0x7ae96a2b657c0710ULL;

    uint64_t p02_lo = x0 * b2, p02_hi = __umul64hi(x0, b2);
    uint64_t p11_lo = x1 * b1, p11_hi = __umul64hi(x1, b1);
    uint64_t p20_lo = x2 * b0, p20_hi = __umul64hi(x2, b0);
    uint64_t s01    = p02_lo + p11_lo;
    uint64_t c01    = (s01 < p02_lo) ? 1ULL : 0ULL;
    uint64_t s012   = s01 + p20_lo;
    uint64_t c012   = (s012 < s01) ? 1ULL : 0ULL;
    uint64_t c_uv2  = p02_hi + p11_hi + p20_hi + c01 + c012;

    uint64_t s_uv3 = (x0 * b3) + (x1 * b2) + (x2 * b1) + (x3 * b0);

    uint64_t p33_lo = x3 * b3;
    uint64_t p33_hi = __umul64hi(x3, b3);
    uint64_t c_uv6  = __umul64hi(p33_lo, 0x1000003D1ULL) + (p33_hi * 0x1000003D1ULL);

    const uint64_t ERR = (1ULL << 36);
    uint64_t w1_lo = c_uv2 + s_uv3 + c_uv6;

    if (__builtin_expect(w1_lo >= ERR && w1_lo <= (UINT64_MAX - ERR - 4ULL), 1)) {
        uint64_t w1_hi = w1_lo + ERR;
        uint64_t sum_lo64 = x3 + w1_lo;
        uint64_t c_lo = (sum_lo64 < x3) ? 1ULL : 0ULL;
        uint64_t sum_hi_tmp = x3 + w1_hi;
        uint64_t c_hi1 = (sum_hi_tmp < x3) ? 1ULL : 0ULL;
        uint64_t sum_hi64 = sum_hi_tmp + 2ULL;
        uint64_t c_hi2 = (sum_hi64 < sum_hi_tmp) ? 1ULL : 0ULL;
        uint64_t c_hi = c_hi1 + c_hi2;

        if (__builtin_expect(c_lo == c_hi && sum_hi64 < (UINT64_MAX - 4ULL) && sum_hi64 >= sum_lo64, 1)) {
            uint64_t w2_lo = UINT64_MAX - sum_hi64;
            uint64_t w2_hi = UINT64_MAX - sum_lo64;
            uint64_t lo[3] = { x3, w1_lo, w2_lo };
            uint64_t hi[3] = { x3, w1_hi, w2_hi };

            uint32_t best = 0u;
            if (lo[1] < lo[best]) best = 1u;
            if (lo[2] < lo[best]) best = 2u;

            bool ok = true;
            if (best != 0u && hi[best] >= lo[0]) ok = false;
            if (best != 1u && hi[best] >= lo[1]) ok = false;
            if (best != 2u && hi[best] >= lo[2]) ok = false;
            if ((lo[best] >> 48) != (hi[best] >> 48)) ok = false;

            if (__builtin_expect(ok, 1)) {
                if (top16_xmin_out) *top16_xmin_out = (uint32_t)(lo[best] >> 48);
                return best;
            }
        }
    }

    Glv6Fe256 fx1  = glv6_dev_fe_mul_tpl<1>(x, c_glv6_beta);
    Glv6Fe256 fx01 = glv6_dev_fe_add(x, fx1);
    Glv6Fe256 fx2  = glv6_dev_fe_neg(fx01);

    Glv6Fe256 xmin = x;
    uint32_t best = 0u;
    if (glv6_dev_fe_cmp(fx1, xmin) < 0) { xmin = fx1; best = 1u; }
    if (glv6_dev_fe_cmp(fx2, xmin) < 0) { xmin = fx2; best = 2u; }
    if (top16_xmin_out) *top16_xmin_out = xmin.d[7] >> 16;
    return best;
}

/* ==================== SoA Global Load / Store & GPU Spawn Helpers ==================== */

__device__ __forceinline__ Glv6Fe256 glv6_load_fe_soa(
    const uint4 *base,
    uint32_t     plane,
    uint32_t     stride,
    uint32_t     tid
) {
    uint4 lo = base[(size_t)(plane * 2u) * stride + tid];
    uint4 hi = base[(size_t)(plane * 2u + 1u) * stride + tid];
    Glv6Fe256 r;
    r.d[0] = lo.x; r.d[1] = lo.y; r.d[2] = lo.z; r.d[3] = lo.w;
    r.d[4] = hi.x; r.d[5] = hi.y; r.d[6] = hi.z; r.d[7] = hi.w;
    return r;
}

__device__ __forceinline__ void glv6_store_fe_soa(
    uint4           *base,
    uint32_t         plane,
    uint32_t         stride,
    uint32_t         tid,
    const Glv6Fe256 &v
) {
    base[(size_t)(plane * 2u) * stride + tid]      = make_uint4(v.d[0], v.d[1], v.d[2], v.d[3]);
    base[(size_t)(plane * 2u + 1u) * stride + tid] = make_uint4(v.d[4], v.d[5], v.d[6], v.d[7]);
}

__device__ __forceinline__ void glv6_jac_add_aff(
    Glv6Fe256          &rx,
    Glv6Fe256          &ry,
    Glv6Fe256          &rz,
    uint32_t           &r_inf,
    const Glv6AffNoInf &q
) {
    if (r_inf != 0u) {
        rx = q.x;
        ry = q.y;
        rz = glv6_dev_fe_one();
        r_inf = 0u;
        return;
    }

    Glv6Fe256 z1z1 = glv6_dev_fe_sqr_tpl<0>(rz);
    Glv6Fe256 u2   = glv6_dev_fe_mul_tpl<0>(q.x, z1z1);
    Glv6Fe256 s2   = glv6_dev_fe_mul_tpl<0>(q.y, glv6_dev_fe_mul_tpl<0>(rz, z1z1));
    Glv6Fe256 h    = glv6_dev_fe_sub(u2, rx);
    glv6_dev_fe_norm_inplace(h);
    Glv6Fe256 r    = glv6_dev_fe_sub(s2, ry);
    glv6_dev_fe_norm_inplace(r);

    if (__builtin_expect(glv6_dev_fe_is_zero(h), 0)) {
        if (glv6_dev_fe_is_zero(r)) {
            Glv6Fe256 yy   = glv6_dev_fe_sqr_tpl<0>(ry);
            Glv6Fe256 yyyy = glv6_dev_fe_sqr_tpl<0>(yy);
            Glv6Fe256 xx   = glv6_dev_fe_sqr_tpl<0>(rx);
            Glv6Fe256 m    = glv6_dev_fe_add(glv6_dev_fe_add(xx, xx), xx);
            Glv6Fe256 s2v  = glv6_dev_fe_mul_tpl<0>(rx, yy);
            Glv6Fe256 s    = glv6_dev_fe_add(s2v, s2v);
            s              = glv6_dev_fe_add(s, s);
            Glv6Fe256 x3   = glv6_dev_fe_sub2_norm(glv6_dev_fe_sqr_tpl<0>(m), s, s);
            Glv6Fe256 y8   = glv6_dev_fe_add(yyyy, yyyy);
            y8             = glv6_dev_fe_add(y8, y8);
            y8             = glv6_dev_fe_add(y8, y8);
            Glv6Fe256 y3   = glv6_dev_fe_sub(glv6_dev_fe_mul_tpl<0>(m, glv6_dev_fe_sub(s, x3)), y8);
            glv6_dev_fe_norm_inplace(y3);
            Glv6Fe256 z3   = glv6_dev_fe_mul_tpl<0>(glv6_dev_fe_add(ry, ry), rz);
            glv6_dev_fe_norm_inplace(z3);
            rx = x3; ry = y3; rz = z3;
        } else {
            rx = glv6_dev_fe_zero();
            ry = glv6_dev_fe_zero();
            rz = glv6_dev_fe_one();
            r_inf = 1u;
        }
        return;
    }

    Glv6Fe256 hh  = glv6_dev_fe_sqr_tpl<0>(h);
    Glv6Fe256 hhh = glv6_dev_fe_mul_tpl<0>(h, hh);
    Glv6Fe256 v   = glv6_dev_fe_mul_tpl<0>(rx, hh);
    Glv6Fe256 x3  = glv6_dev_fe_sub2_norm(glv6_dev_fe_sqr_tpl<0>(r), hhh, glv6_dev_fe_add(v, v));
    Glv6Fe256 y3  = glv6_dev_fe_sub(glv6_dev_fe_mul_tpl<0>(r, glv6_dev_fe_sub(v, x3)),
                                    glv6_dev_fe_mul_tpl<0>(ry, hhh));
    glv6_dev_fe_norm_inplace(y3);
    Glv6Fe256 z3  = glv6_dev_fe_mul_tpl<0>(rz, h);
    glv6_dev_fe_norm_inplace(z3);
    rx = x3; ry = y3; rz = z3;
}

__device__ __forceinline__ uint64_t glv6_splitmix64_dev(uint64_t &state) {
    uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

__device__ __forceinline__ Glv6Fe256 glv6_rand_sc256_dev(uint64_t &rng) {
    Glv6Fe256 r;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint64_t w = glv6_splitmix64_dev(rng);
        r.d[i * 2]     = (uint32_t)w;
        r.d[i * 2 + 1] = (uint32_t)(w >> 32);
    }
    const Glv6Fe256 n = {{
        0xD0364141u, 0xBFD25E8Cu, 0xAF48A03Bu, 0xBAAEDCE6u,
        0xFFFFFFFEu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu
    }};
    if (glv6_dev_fe_cmp(r, n) >= 0) r = glv6_dev_sc256_sub(r, n);
    if (glv6_dev_fe_is_zero(r)) r.d[0] = 1u;
    return r;
}

static __host__ __device__ __forceinline__ uint64_t glv6_eisenstein_radius_u64(uint32_t eisenstein_bits) {
    if (eisenstein_bits < 2u) return 1ULL;
    uint32_t half_b = eisenstein_bits >> 1u;
    if (half_b >= 63u) return 1ULL << 62;
    uint64_t r = 1ULL << half_b;
    if ((eisenstein_bits & 1u) != 0u) {
        uint64_t hi = r >> 32u;
        uint64_t lo = r & 0xFFFFFFFFULL;
        r = ((hi * 3037000499ULL) << 1u) + ((lo * 3037000499ULL) >> 31u);
    }
    return (r == 0ULL) ? 1ULL : r;
}

__global__ __launch_bounds__(GLV6_CUDA_DEF_THR, 2)
void k_glv6_spawn_walkers(
    uint4              *d_walkers_u4,
    uint32_t           *d_hist_meta,
    uint32_t           *d_steps_since_spawn,
    const Glv6AffNoInf *d_win_g,
    const Glv6AffNoInf *d_win_q,
    uint32_t            active_walkers,
    uint32_t            global_offset,
    uint32_t            eisenstein_bits,
    uint64_t            seed
) {
    __shared__ Glv6Fe256 s_warp_roots[GLV6_CUDA_DEF_THR / 32u];
    const uint32_t tid = blockIdx.x * GLV6_CUDA_DEF_THR + threadIdx.x;
    const bool active  = (tid < active_walkers);

    Glv6Fe256 wa = glv6_dev_fe_zero();
    Glv6Fe256 wb = glv6_dev_fe_zero();
    Glv6Fe256 rx = glv6_dev_fe_zero();
    Glv6Fe256 ry = glv6_dev_fe_zero();
    Glv6Fe256 rz = glv6_dev_fe_one();
    uint32_t  r_inf = 1u;

    if (active) {
        const uint32_t gid = global_offset + tid;
        uint64_t rng = seed ^ ((uint64_t)(gid + 1u) * 0x9e3779b97f4a7c15ULL);
        (void)glv6_splitmix64_dev(rng);

        if (eisenstein_bits == 0u) {
            wa = glv6_rand_sc256_dev(rng);
            wb = glv6_rand_sc256_dev(rng);
        } else {
            uint64_t r_full = glv6_eisenstein_radius_u64(eisenstein_bits);
            uint64_t half_r = r_full >> 1u;
            if (half_r == 0ULL) half_r = 1ULL;
            if (half_r > (1ULL << 31)) half_r = (1ULL << 31);
            uint64_t span   = 2ULL * half_r + 1ULL;
            int64_t  c0        = (int64_t)(glv6_splitmix64_dev(rng) % span) - (int64_t)half_r;
            int64_t  c1        = (int64_t)(glv6_splitmix64_dev(rng) % span) - (int64_t)half_r;
            if (c0 == 0 && c1 == 0) c0 = 1;

            uint64_t mag1 = (c1 < 0) ? (uint64_t)(-c1) : (uint64_t)c1;
            Glv6Fe256 t = glv6_dev_fe_zero();
            for (int bit = 31; bit >= 0; --bit) {
                t = glv6_dev_sc256_add(t, t);
                if ((mag1 >> (uint32_t)bit) & 1ULL) {
                    t = glv6_dev_sc256_add(t, c_glv6_lambda);
                }
            }
            if (c1 < 0) t = glv6_dev_sc256_neg(t);

            uint64_t mag0 = (c0 < 0) ? (uint64_t)(-c0) : (uint64_t)c0;
            Glv6Fe256 f0 = glv6_dev_fe_zero();
            f0.d[0] = (uint32_t)mag0;
            f0.d[1] = (uint32_t)(mag0 >> 32);
            wa = (c0 < 0) ? glv6_dev_sc256_sub(t, f0) : glv6_dev_sc256_add(t, f0);
            if ((gid & 1u) != 0u) wb.d[0] = 1u;
        }

        for (uint32_t win = 0u; win < 64u; ++win) {
            uint32_t word_idx = win >> 3u;
            uint32_t shift    = (win & 7u) * 4u;
            uint32_t nib_a    = (wa.d[word_idx] >> shift) & 0xFu;
            if (nib_a != 0u) {
                glv6_jac_add_aff(rx, ry, rz, r_inf, d_win_g[win * 15u + (nib_a - 1u)]);
            }
            uint32_t nib_b = (wb.d[word_idx] >> shift) & 0xFu;
            if (nib_b != 0u) {
                glv6_jac_add_aff(rx, ry, rz, r_inf, d_win_q[win * 15u + (nib_b - 1u)]);
            }
        }
    }

    Glv6Fe256 z_safe = (!active || r_inf != 0u || glv6_dev_fe_is_zero(rz)) ? glv6_dev_fe_one() : rz;
    Glv6Fe256 zinv   = glv6_block_batch_inv<GLV6_CUDA_DEF_THR>(z_safe, s_warp_roots);

    if (active) {
        Glv6Fe256 wx = glv6_dev_fe_zero();
        Glv6Fe256 wy = glv6_dev_fe_zero();
        if (r_inf == 0u) {
            Glv6Fe256 z2 = glv6_dev_fe_sqr_walk(zinv);
            Glv6Fe256 z3 = glv6_dev_fe_mul_walk(z2, zinv);
            wx = glv6_dev_fe_mul_tpl<1>(rx, z2);
            wy = glv6_dev_fe_mul_tpl<1>(ry, z3);
        }
        glv6_store_fe_soa(d_walkers_u4, 0u, active_walkers, tid, wx);
        glv6_store_fe_soa(d_walkers_u4, 1u, active_walkers, tid, wy);
        glv6_store_fe_soa(d_walkers_u4, 2u, active_walkers, tid, wa);
        glv6_store_fe_soa(d_walkers_u4, 3u, active_walkers, tid, wb);
        d_hist_meta[tid]         = (r_inf != 0u) ? (1u << 15) : 0u;
        d_steps_since_spawn[tid] = 0u;
    }
}

__global__ void k_glv6_upload_walkers(
    uint4               *d_walkers_u4,
    uint32_t            *d_hist_meta,
    uint32_t            *d_steps_since_spawn,
    uint32_t             active_walkers,
    const Glv6SpawnItem *d_items,
    uint32_t             n_items
) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_items) return;
    const Glv6SpawnItem &it = d_items[idx];
    uint32_t tid = it.tid;
    if (tid >= active_walkers) return;
    glv6_store_fe_soa(d_walkers_u4, 0u, active_walkers, tid, it.x);
    glv6_store_fe_soa(d_walkers_u4, 1u, active_walkers, tid, it.y);
    glv6_store_fe_soa(d_walkers_u4, 2u, active_walkers, tid, it.wa);
    glv6_store_fe_soa(d_walkers_u4, 3u, active_walkers, tid, it.wb);
    d_hist_meta[tid]         = (it.inf != 0u) ? (1u << 15) : 0u;
    d_steps_since_spawn[tid] = 0u;
}

/* ==================== Main Covariant GLV-6 Walk Kernel (< 2 KiB SMEM, 0 Spills) ==================== */

__global__ __launch_bounds__(GLV6_CUDA_DEF_THR, 2)
void k_glv6_walk(
    uint4              *d_walkers_u4,
    uint32_t           *d_hist_tags,
    uint32_t           *d_hist_meta,
    uint32_t           *d_steps_since_spawn,
    uint32_t            active_walkers,
    uint32_t            steps_per_call,
    Glv6DpRing         *d_dp_ring,
    uint32_t           *d_respawn_count,
    uint32_t           *d_respawn_ids,
    const uint32_t     *d_stop_flag,
    unsigned long long *d_steps_total
) {
    __shared__ Glv6Fe256 s_jx[GLV6_MJ][3];
    __shared__ Glv6Fe256 s_jy[GLV6_MJ];
    __shared__ Glv6Fe256 s_j_neg_y[GLV6_MJ];
    __shared__ Glv6Fe256 s_warp_roots[GLV6_CUDA_DEF_THR / 32u];
    __shared__ uint32_t  s_stop;
    __shared__ uint32_t  s_blk_steps;

    const uint32_t ltid = threadIdx.x;
    if (ltid < GLV6_U) {
        uint32_t hh = (ltid * 43u) >> 7u;
        uint32_t rr = ltid - hh * 3u;
        s_jx[hh][rr] = c_glv6_jx[hh][rr];
    }
    if (ltid < GLV6_MJ) {
        s_jy[ltid]      = c_glv6_jy[ltid];
        s_j_neg_y[ltid] = c_glv6_j_neg_y[ltid];
    }
    if (ltid == 0u) {
        s_stop      = *d_stop_flag;
        s_blk_steps = 0u;
    }
    __syncthreads();
    if (s_stop != 0u) return;

    const uint32_t tid         = blockIdx.x * GLV6_CUDA_DEF_THR + ltid;
    const bool     lane_active = (tid < active_walkers);

    Glv6Fe256 wx = lane_active ? glv6_load_fe_soa(d_walkers_u4, 0u, active_walkers, tid) : glv6_dev_fe_zero();
    Glv6Fe256 wy = lane_active ? glv6_load_fe_soa(d_walkers_u4, 1u, active_walkers, tid) : glv6_dev_fe_zero();
    Glv6Fe256 wa = lane_active ? glv6_load_fe_soa(d_walkers_u4, 2u, active_walkers, tid) : glv6_dev_fe_zero();
    Glv6Fe256 wb = lane_active ? glv6_load_fe_soa(d_walkers_u4, 3u, active_walkers, tid) : glv6_dev_fe_zero();
    uint32_t  meta        = lane_active ? d_hist_meta[tid] : (1u << 16);
    uint32_t  spawn_steps = lane_active ? d_steps_since_spawn[tid] : 0u;

    uint32_t prev_sj  = meta & 0x3Fu;
    uint32_t prev2_sj = (meta >> 6) & 0x3Fu;
    uint32_t has_prev = (meta >> 12) & 3u;
    uint32_t head     = (meta >> 14) & 1u;
    uint32_t w_inf    = (meta >> 15) & 1u;
    uint32_t w_dead   = (meta >> 16) & 1u;
    uint32_t local_steps = 0u;

    for (uint32_t step = 0u; step < steps_per_call; ++step) {
        uint32_t a_star     = 0u;
        uint32_t top16_xmin = 0u;
        uint32_t rot        = 0u;
        uint32_t h          = 0u;
        uint32_t s_bit      = 0u;
        uint32_t sj         = 0u;
        bool     did_escape = false;
        bool     dx_zero    = false;
        bool     need_inv   = false;
        Glv6Fe256 dx_safe   = glv6_dev_fe_one();
        Glv6Fe256 jx        = s_jx[0][0];
        Glv6Fe256 jy_signed = s_jy[0];

        if (lane_active && w_dead == 0u) {
            if (w_inf == 0u) {
                a_star = glv6_solinas_glv3_argmin_dev(wx, &top16_xmin);

                /* Distinguished-Point emission check (before stepping) */
                if (!c_glv6_bench_only) {
                    bool is_dp = false;
                    if (c_glv6_dp_bits <= 16u) {
                        is_dp = ((top16_xmin & c_glv6_dp_mask) == 0u);
                    } else if ((top16_xmin & 0xFFFFu) == 0u) {
                        Glv6Fe256 xmin = glv6_apply_beta_pow_dev(wx, a_star);
                        glv6_dev_fe_norm_inplace(xmin);
                        is_dp = ((xmin.d[7] & c_glv6_dp_mask_hi) == 0u);
                    }
                    if (__builtin_expect(is_dp, 0)) {
                        uint32_t slot = atomicAdd(&d_dp_ring->count, 1u);
                        if (slot < GLV6_CUDA_DP_RING_CAP) {
                            d_dp_ring->recs[slot].x         = wx;
                            d_dp_ring->recs[slot].y         = wy;
                            d_dp_ring->recs[slot].wa        = wa;
                            d_dp_ring->recs[slot].wb        = wb;
                            d_dp_ring->recs[slot].walker_id = tid;
                        }
                        if (c_glv6_max_trail == 0u) spawn_steps = 0u;
                    }
                }

                if (c_glv6_max_trail > 0u && spawn_steps > c_glv6_max_trail) {
                    w_dead = 1u;
                    uint32_t rslot = atomicAdd(d_respawn_count, 1u);
                    if (rslot < active_walkers) {
                        d_respawn_ids[rslot] = tid;
                    }
                }
            }

            if (w_dead == 0u) {
                if (w_inf != 0u) {
                    h = 0u; rot = 0u; s_bit = 0u; sj = 0u;
                    did_escape = true;
                    jx = s_jx[0][0];
                    jy_signed = s_jy[0];
                } else {
                    bool neg_y = glv6_gt_half_p_dev(wy);
                    s_bit = neg_y ? 1u : 0u;
                    rot   = (a_star == 0u) ? 0u : (3u - a_star);
                    h     = (uint32_t)(glv6_mix64_dev((uint64_t)top16_xmin) & 7u);
                    sj    = ((h * 3u + rot) << 1) | s_bit;

                    /* 0-M Pre-Inversion 2-Cycle Escape */
                    if (__builtin_expect(has_prev >= 1u && sj == (prev_sj ^ 1u), 0)) {
                        uint32_t p_plane = 4u + head * 4u;
                        Glv6Fe256 px = glv6_load_fe_soa(d_walkers_u4, p_plane + 0u, active_walkers, tid);
                        uint32_t p_tag    = d_hist_tags[(size_t)head * active_walkers + tid];
                        uint32_t p_top16  = p_tag & 0xFFFFu;
                        uint32_t p_astar  = (p_tag >> 16) & 3u;
                        bool pick_prev = false;
                        if (p_top16 < top16_xmin) {
                            pick_prev = true;
                        } else if (p_top16 == top16_xmin) {
                            Glv6Fe256 xmp = glv6_apply_beta_pow_dev(px, p_astar);
                            Glv6Fe256 xmc = glv6_apply_beta_pow_dev(wx, a_star);
                            if (glv6_dev_fe_cmp(xmp, xmc) < 0) pick_prev = true;
                        }
                        if (pick_prev) {
                            wx = px;
                            wy = glv6_load_fe_soa(d_walkers_u4, p_plane + 1u, active_walkers, tid);
                            wa = glv6_load_fe_soa(d_walkers_u4, p_plane + 2u, active_walkers, tid);
                            wb = glv6_load_fe_soa(d_walkers_u4, p_plane + 3u, active_walkers, tid);
                            top16_xmin = p_top16;
                            a_star     = p_astar;
                            neg_y      = glv6_gt_half_p_dev(wy);
                            s_bit      = neg_y ? 1u : 0u;
                            rot        = (a_star == 0u) ? 0u : (3u - a_star);
                        }
                        h  = ((uint32_t)(glv6_mix64_dev((uint64_t)top16_xmin) & 7u) + 1u) & 7u;
                        sj = ((h * 3u + rot) << 1) | s_bit;
                        did_escape = true;
                    } else if (__builtin_expect(has_prev >= 2u, 1)) {
                        /* mu_3 3-Cycle Check: (1 + phi + phi^2) J_h = O */
                        uint32_t pu   = prev_sj >> 1u;
                        uint32_t ps   = prev_sj & 1u;
                        uint32_t ph   = (pu * 43u) >> 7u;
                        uint32_t prot = pu - ph * 3u;

                        uint32_t p2u   = prev2_sj >> 1u;
                        uint32_t p2s   = prev2_sj & 1u;
                        uint32_t p2h   = (p2u * 43u) >> 7u;
                        uint32_t p2rot = p2u - p2h * 3u;

                        if (__builtin_expect(
                                h == ph && h == p2h && s_bit == ps && s_bit == p2s &&
                                (((1u << rot) | (1u << prot) | (1u << p2rot)) == 7u), 0)) {
                            uint32_t slot1 = head;
                            uint32_t slot2 = head ^ 1u;
                            uint32_t pl1   = 4u + slot1 * 4u;
                            uint32_t pl2   = 4u + slot2 * 4u;

                            Glv6Fe256 px1 = glv6_load_fe_soa(d_walkers_u4, pl1 + 0u, active_walkers, tid);
                            Glv6Fe256 px2 = glv6_load_fe_soa(d_walkers_u4, pl2 + 0u, active_walkers, tid);
                            uint32_t tag1 = d_hist_tags[(size_t)slot1 * active_walkers + tid];
                            uint32_t tag2 = d_hist_tags[(size_t)slot2 * active_walkers + tid];
                            uint32_t t16_1 = tag1 & 0xFFFFu, as1 = (tag1 >> 16) & 3u;
                            uint32_t t16_2 = tag2 & 0xFFFFu, as2 = (tag2 >> 16) & 3u;

                            uint32_t best_idx = 0u;
                            uint32_t best_t16 = top16_xmin;
                            uint32_t best_as  = a_star;
                            Glv6Fe256 best_x  = wx;

                            if (t16_1 < best_t16) {
                                best_idx = 1u; best_t16 = t16_1; best_as = as1; best_x = px1;
                            } else if (t16_1 == best_t16) {
                                Glv6Fe256 x1m = glv6_apply_beta_pow_dev(px1, as1);
                                Glv6Fe256 xbm = glv6_apply_beta_pow_dev(best_x, best_as);
                                if (glv6_dev_fe_cmp(x1m, xbm) < 0) {
                                    best_idx = 1u; best_t16 = t16_1; best_as = as1; best_x = px1;
                                }
                            }
                            if (t16_2 < best_t16) {
                                best_idx = 2u; best_t16 = t16_2; best_as = as2;
                            } else if (t16_2 == best_t16) {
                                Glv6Fe256 x2m = glv6_apply_beta_pow_dev(px2, as2);
                                Glv6Fe256 xbm = glv6_apply_beta_pow_dev(best_x, best_as);
                                if (glv6_dev_fe_cmp(x2m, xbm) < 0) {
                                    best_idx = 2u; best_t16 = t16_2; best_as = as2;
                                }
                            }

                            if (best_idx != 0u) {
                                uint32_t bslot = (best_idx == 1u) ? slot1 : slot2;
                                uint32_t bpl   = 4u + bslot * 4u;
                                wx = (best_idx == 1u) ? px1 : px2;
                                wy = glv6_load_fe_soa(d_walkers_u4, bpl + 1u, active_walkers, tid);
                                wa = glv6_load_fe_soa(d_walkers_u4, bpl + 2u, active_walkers, tid);
                                wb = glv6_load_fe_soa(d_walkers_u4, bpl + 3u, active_walkers, tid);
                                top16_xmin = best_t16;
                                a_star     = best_as;
                                neg_y      = glv6_gt_half_p_dev(wy);
                                s_bit      = neg_y ? 1u : 0u;
                                rot        = (a_star == 0u) ? 0u : (3u - a_star);
                            }
                            h  = ((uint32_t)(glv6_mix64_dev((uint64_t)top16_xmin) & 7u) + 1u) & 7u;
                            sj = ((h * 3u + rot) << 1) | s_bit;
                            did_escape = true;
                        }
                    }

                    if (!did_escape) {
                        uint32_t wslot  = head ^ 1u;
                        uint32_t wplane = 4u + wslot * 4u;
                        glv6_store_fe_soa(d_walkers_u4, wplane + 0u, active_walkers, tid, wx);
                        glv6_store_fe_soa(d_walkers_u4, wplane + 1u, active_walkers, tid, wy);
                        glv6_store_fe_soa(d_walkers_u4, wplane + 2u, active_walkers, tid, wa);
                        glv6_store_fe_soa(d_walkers_u4, wplane + 3u, active_walkers, tid, wb);
                        d_hist_tags[(size_t)wslot * active_walkers + tid] = top16_xmin | (a_star << 16);
                    }

                    jx        = s_jx[h][rot];
                    jy_signed = s_bit ? s_j_neg_y[h] : s_jy[h];
                    Glv6Fe256 dx = glv6_dev_fe_sub(jx, wx);
                    dx_zero  = glv6_dev_fe_is_zero(dx);
                    need_inv = !dx_zero;
                    if (need_inv) dx_safe = dx;
                }
            }
        }

        Glv6Fe256 inv_dx = glv6_block_batch_inv<GLV6_CUDA_DEF_THR>(dx_safe, s_warp_roots);

        if (lane_active && w_dead == 0u) {
            if (w_inf != 0u) {
                wx    = jx;
                wy    = jy_signed;
                w_inf = 0u;
            } else if (__builtin_expect(dx_zero, 0)) {
                Glv6Fe256 ysum = glv6_dev_fe_add(wy, jy_signed);
                if (glv6_dev_fe_is_zero(ysum)) {
                    wx = glv6_dev_fe_zero();
                    wy = glv6_dev_fe_zero();
                    w_inf = 1u;
                } else {
                    Glv6Fe256 xx  = glv6_dev_fe_sqr_walk(wx);
                    Glv6Fe256 num = glv6_dev_fe_add(glv6_dev_fe_add(xx, xx), xx);
                    Glv6Fe256 den = glv6_dev_fe_add(wy, wy);
                    Glv6Fe256 lam = glv6_dev_fe_mul_walk(num, glv6_dev_fe_inv(den));
                    Glv6Fe256 nx  = glv6_dev_fe_sub2_norm(glv6_dev_fe_sqr_walk(lam), wx, wx);
                    Glv6Fe256 ny  = glv6_dev_fe_sub(glv6_dev_fe_mul_walk(lam, glv6_dev_fe_sub(wx, nx)), wy);
                    glv6_dev_fe_norm_inplace(ny);
                    wx = nx; wy = ny;
                }
            } else {
                Glv6Fe256 lam = glv6_dev_fe_mul_walk(glv6_dev_fe_sub(jy_signed, wy), inv_dx);
                Glv6Fe256 nx  = glv6_dev_fe_sub2_norm(glv6_dev_fe_sqr_walk(lam), wx, jx);
                Glv6Fe256 ny  = glv6_dev_fe_sub(glv6_dev_fe_mul_walk(lam, glv6_dev_fe_sub(wx, nx)), wy);
                glv6_dev_fe_norm_inplace(ny);
                wx = nx; wy = ny;
            }

            if (!c_glv6_ja_is_zero[h]) {
                wa = s_bit ? glv6_dev_sc256_sub(wa, c_glv6_ja_rot[h][rot])
                           : glv6_dev_sc256_add(wa, c_glv6_ja_rot[h][rot]);
            }
            if (!c_glv6_jb_is_zero[h]) {
                wb = s_bit ? glv6_dev_sc256_sub(wb, c_glv6_jb_rot[h][rot])
                           : glv6_dev_sc256_add(wb, c_glv6_jb_rot[h][rot]);
            }

            if (did_escape || w_inf != 0u) {
                has_prev = 0u;
            } else {
                prev2_sj = prev_sj;
                prev_sj  = sj;
                head     ^= 1u;
                if (has_prev < 2u) has_prev++;
            }

            spawn_steps++;
            local_steps++;
        }
    }

    if (lane_active) {
        glv6_store_fe_soa(d_walkers_u4, 0u, active_walkers, tid, wx);
        glv6_store_fe_soa(d_walkers_u4, 1u, active_walkers, tid, wy);
        glv6_store_fe_soa(d_walkers_u4, 2u, active_walkers, tid, wa);
        glv6_store_fe_soa(d_walkers_u4, 3u, active_walkers, tid, wb);
        d_hist_meta[tid] = (prev_sj & 0x3Fu)
                         | ((prev2_sj & 0x3Fu) << 6)
                         | ((has_prev & 3u) << 12)
                         | ((head & 1u) << 14)
                         | ((w_inf & 1u) << 15)
                         | ((w_dead & 1u) << 16);
        d_steps_since_spawn[tid] = spawn_steps;
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_steps += __shfl_down_sync(0xFFFFFFFFu, local_steps, off);
    }
    if ((ltid & 31u) == 0u && local_steps > 0u) {
        atomicAdd(&s_blk_steps, local_steps);
    }
    __syncthreads();
    if (ltid == 0u && s_blk_steps > 0u) {
        atomicAdd(d_steps_total, (unsigned long long)s_blk_steps);
    }
}

/* ==================== Lossless L2-Resident 16B ulonglong2 Bucket Pre-Filter ==================== */

__device__ __forceinline__ bool glv6_dev_fe_eq_u32(const Glv6Fe256 &a, const Glv6Fe256 &b) {
    uint32_t diff = (a.d[0] ^ b.d[0]) | (a.d[1] ^ b.d[1])
                  | (a.d[2] ^ b.d[2]) | (a.d[3] ^ b.d[3])
                  | (a.d[4] ^ b.d[4]) | (a.d[5] ^ b.d[5])
                  | (a.d[6] ^ b.d[6]) | (a.d[7] ^ b.d[7]);
    return diff == 0u;
}

__device__ __forceinline__ uint64_t glv6_dp_hash_xmin_dev(const Glv6Fe256 &x) {
    uint64_t lo = ((uint64_t)x.d[1] << 32) | (uint64_t)x.d[0];
    uint64_t mi = ((uint64_t)x.d[5] << 32) | (uint64_t)x.d[4];
    uint64_t hi = ((uint64_t)x.d[7] << 32) | (uint64_t)x.d[6];
    return glv6_mix64_dev(lo ^ (mi * 0x9e3779b97f4a7c15ULL)) ^ glv6_mix64_dev(hi);
}

/* Pass 1: 100% read-only __ldg 128-bit ulonglong2 L2 cache-line probe (zero spinlocks, grid-stride) */
__global__ void k_glv6_l2_probe(
    const Glv6DpRing *__restrict__ d_dp_ring,
    const ulonglong2 *__restrict__ d_l2_tags,
    const uint32_t   *__restrict__ d_l2_cnt,
    const Glv6Fe256  *__restrict__ d_l2_xmin,
    const Glv6RawDp  *__restrict__ d_l2_recs,
    uint32_t                       bkt_mask,
    uint32_t                       allow_insert,
    Glv6Fe256        *__restrict__ d_batch_xmin,
    uint32_t         *__restrict__ d_batch_bkt,
    uint32_t         *__restrict__ d_batch_tag,
    uint32_t         *__restrict__ d_batch_prev_cnt,
    uint32_t         *__restrict__ d_batch_slot,
    Glv6HostRing     *__restrict__ d_host_ring,
    Glv6L2Ctrl       *__restrict__ d_ctrl
) {
    uint32_t n_dp = d_dp_ring->count;
    if (n_dp > GLV6_CUDA_DP_RING_CAP) n_dp = GLV6_CUDA_DP_RING_CAP;
    if (blockIdx.x == 0u && threadIdx.x == 0u) {
        d_ctrl->n_dp = n_dp;
    }
    if (n_dp == 0u) return;

    const uint32_t tid    = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t idx = tid; idx < n_dp; idx += stride) {
        const Glv6Fe256 rx     = d_dp_ring->recs[idx].x;
        const uint32_t  a_star = glv6_solinas_glv3_argmin_dev(rx, nullptr);
        Glv6Fe256       xmin   = glv6_apply_beta_pow_dev(rx, a_star);
        glv6_dev_fe_norm_inplace(xmin);

        const uint64_t h        = glv6_dp_hash_xmin_dev(xmin);
        const uint32_t b        = (uint32_t)(h & (uint64_t)bkt_mask);
        const uint32_t tag      = (uint32_t)(h >> 32) | 1u;
        const uint32_t prev_cnt = __ldg(d_l2_cnt + b);

        /* Load entire 64-byte L2 bucket (16 x 32-bit micro-tags) via 4 x 128-bit __ldg */
        const ulonglong2 *bkt_ptr = d_l2_tags + ((size_t)b << 2);
        const ulonglong2 v0 = __ldg(bkt_ptr + 0);
        const ulonglong2 v1 = __ldg(bkt_ptr + 1);
        const ulonglong2 v2 = __ldg(bkt_ptr + 2);
        const ulonglong2 v3 = __ldg(bkt_ptr + 3);

        /* Register-only 16-slot match mask (empty slots == 0u, stored tags have | 1u != 0u) */
        uint32_t mm = 0u;
        mm |= ((uint32_t)v0.x == tag)         ? (1u << 0)  : 0u;
        mm |= ((uint32_t)(v0.x >> 32) == tag) ? (1u << 1)  : 0u;
        mm |= ((uint32_t)v0.y == tag)         ? (1u << 2)  : 0u;
        mm |= ((uint32_t)(v0.y >> 32) == tag) ? (1u << 3)  : 0u;
        mm |= ((uint32_t)v1.x == tag)         ? (1u << 4)  : 0u;
        mm |= ((uint32_t)(v1.x >> 32) == tag) ? (1u << 5)  : 0u;
        mm |= ((uint32_t)v1.y == tag)         ? (1u << 6)  : 0u;
        mm |= ((uint32_t)(v1.y >> 32) == tag) ? (1u << 7)  : 0u;
        mm |= ((uint32_t)v2.x == tag)         ? (1u << 8)  : 0u;
        mm |= ((uint32_t)(v2.x >> 32) == tag) ? (1u << 9)  : 0u;
        mm |= ((uint32_t)v2.y == tag)         ? (1u << 10) : 0u;
        mm |= ((uint32_t)(v2.y >> 32) == tag) ? (1u << 11) : 0u;
        mm |= ((uint32_t)v3.x == tag)         ? (1u << 12) : 0u;
        mm |= ((uint32_t)(v3.x >> 32) == tag) ? (1u << 13) : 0u;
        mm |= ((uint32_t)v3.y == tag)         ? (1u << 14) : 0u;
        mm |= ((uint32_t)(v3.y >> 32) == tag) ? (1u << 15) : 0u;

        bool hit = false;
        if (__builtin_expect(mm != 0u, 0)) {
            const size_t base = (size_t)b * GLV6_L2_BKT_SLOTS;
            while (mm != 0u) {
                const uint32_t s = (uint32_t)(__ffs((int)mm) - 1);
                mm &= mm - 1u;
                if (glv6_dev_fe_eq_u32(xmin, d_l2_xmin[base + s])) {
                    const Glv6RawDp stored = d_l2_recs[base + s];
                    const Glv6RawDp raw    = d_dp_ring->recs[idx];
                    /* Provably fruitless duplicate check (identical canonical cb => db == 0 mod r):
                     * Case 1: identical (x, y, wb); Case 2: negated (x, -y, -wb mod n). */
                    bool same_x = glv6_dev_fe_eq_u32(raw.x, stored.x);
                    bool fruitless = false;
                    if (same_x) {
                        if (glv6_dev_fe_eq_u32(raw.y, stored.y)) {
                            fruitless = glv6_dev_fe_eq_u32(raw.wb, stored.wb);
                        } else {
                            fruitless = glv6_dev_fe_eq_u32(raw.wb, glv6_dev_sc256_neg(stored.wb));
                        }
                    }
                    if (!fruitless) {
                        uint32_t pos = atomicAdd(&d_ctrl->host_cnt, 2u);
                        if (pos + 1u < GLV6_HOST_RING_CAP) {
                            d_host_ring->recs[pos]      = stored;
                            d_host_ring->recs[pos + 1u] = raw;
                        }
                    }
                    d_batch_slot[idx] = 0xFFFFFFFEu; /* handled (dropped if fruitless, emitted if valid) */
                    hit = true;
                    break;
                }
            }
        }
        if (hit) continue;

        if (!allow_insert || prev_cnt >= GLV6_L2_BKT_SLOTS) {
            /* Bucket overflowed or L2 table saturated: forward losslessly to host shard table */
            uint32_t pos = atomicAdd(&d_ctrl->host_cnt, 1u);
            if (pos < GLV6_HOST_RING_CAP) {
                d_host_ring->recs[pos] = d_dp_ring->recs[idx];
            }
            d_batch_prev_cnt[idx] = prev_cnt;
            d_batch_slot[idx]     = 0xFFFFFFFDu;
            continue;
        }

        d_batch_xmin[idx]     = xmin;
        d_batch_bkt[idx]      = b;
        d_batch_tag[idx]      = tag;
        d_batch_prev_cnt[idx] = prev_cnt;
        d_batch_slot[idx]     = 0xFFFFFFFFu; /* ready for Pass 2 L2 insert */
    }
}

/* Pass 2: Lock-free atomic slot claim & L2 tag publish (overflow spills losslessly to host) */
__global__ void k_glv6_l2_insert(
    const Glv6DpRing *__restrict__ d_dp_ring,
    ulonglong2       *__restrict__ d_l2_tags,
    uint32_t         *__restrict__ d_l2_cnt,
    Glv6Fe256        *__restrict__ d_l2_xmin,
    Glv6RawDp        *__restrict__ d_l2_recs,
    const Glv6Fe256  *__restrict__ d_batch_xmin,
    const uint32_t   *__restrict__ d_batch_bkt,
    const uint32_t   *__restrict__ d_batch_tag,
    const uint32_t   *__restrict__ d_batch_prev_cnt,
    uint32_t         *__restrict__ d_batch_slot,
    Glv6HostRing     *__restrict__ d_host_ring,
    Glv6L2Ctrl       *__restrict__ d_ctrl
) {
    const uint32_t n_dp = d_ctrl->n_dp;
    if (n_dp == 0u) return;

    const uint32_t tid    = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t idx = tid; idx < n_dp; idx += stride) {
        if (d_batch_slot[idx] != 0xFFFFFFFFu) continue;

        const uint32_t b        = d_batch_bkt[idx];
        const uint32_t tag      = d_batch_tag[idx];
        const uint32_t prev_cnt = d_batch_prev_cnt[idx];
        const uint32_t s        = atomicAdd(&d_l2_cnt[b], 1u);

        if (s < GLV6_L2_BKT_SLOTS) {
            const size_t pos = (size_t)b * GLV6_L2_BKT_SLOTS + s;
            d_l2_recs[pos] = d_dp_ring->recs[idx];
            d_l2_xmin[pos] = d_batch_xmin[idx];
            ((uint32_t *)d_l2_tags)[pos] = tag;
            d_batch_slot[idx] = s;
            atomicAdd(&d_ctrl->l2_ins_cnt, 1u);
            if (s > prev_cnt) {
                d_ctrl->same_bkt_flag = 1u;
            }
        } else {
            uint32_t hpos = atomicAdd(&d_ctrl->host_cnt, 1u);
            if (hpos < GLV6_HOST_RING_CAP) {
                d_host_ring->recs[hpos] = d_dp_ring->recs[idx];
            }
            d_batch_slot[idx] = 0xFFFFFFFDu;
            if (prev_cnt < GLV6_L2_BKT_SLOTS) {
                d_ctrl->same_bkt_flag = 1u;
            }
        }
    }
}

/* Pass 3: GPU-side steps snapshot, ring reset, and rare same-slice same-bucket cross-check */
__global__ void k_glv6_l2_same_batch_check(
    Glv6DpRing                 *__restrict__ d_dp_ring,
    const unsigned long long   *__restrict__ d_steps_total,
    const Glv6Fe256            *__restrict__ d_l2_xmin,
    const Glv6RawDp            *__restrict__ d_l2_recs,
    const Glv6Fe256            *__restrict__ d_batch_xmin,
    const uint32_t             *__restrict__ d_batch_bkt,
    const uint32_t             *__restrict__ d_batch_prev_cnt,
    const uint32_t             *__restrict__ d_batch_slot,
    Glv6HostRing               *__restrict__ d_host_ring,
    Glv6L2Ctrl                 *__restrict__ d_ctrl
) {
    if (blockIdx.x == 0u && threadIdx.x == 0u) {
        d_ctrl->steps_total = *d_steps_total;
        d_dp_ring->count    = 0u;
    }
    if (d_ctrl->same_bkt_flag == 0u) return;

    const uint32_t n_dp   = d_ctrl->n_dp;
    const uint32_t tid    = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t idx = tid; idx < n_dp; idx += stride) {
        const uint32_t slot = d_batch_slot[idx];
        if (slot == 0xFFFFFFFEu) continue;
        const uint32_t prev_cnt = d_batch_prev_cnt[idx];
        if (prev_cnt >= GLV6_L2_BKT_SLOTS) continue;

        const uint32_t end_s = (slot < GLV6_L2_BKT_SLOTS) ? slot : GLV6_L2_BKT_SLOTS;
        if (end_s <= prev_cnt) continue;

        const uint32_t  b    = d_batch_bkt[idx];
        const Glv6Fe256 xmin = d_batch_xmin[idx];
        const size_t    base = (size_t)b * GLV6_L2_BKT_SLOTS;
        for (uint32_t k = prev_cnt; k < end_s; ++k) {
            if (glv6_dev_fe_eq_u32(xmin, d_l2_xmin[base + k])) {
                const Glv6RawDp stored = d_l2_recs[base + k];
                const Glv6RawDp raw    = d_dp_ring->recs[idx];
                bool same_x = glv6_dev_fe_eq_u32(raw.x, stored.x);
                bool fruitless = false;
                if (same_x) {
                    if (glv6_dev_fe_eq_u32(raw.y, stored.y)) {
                        fruitless = glv6_dev_fe_eq_u32(raw.wb, stored.wb);
                    } else {
                        fruitless = glv6_dev_fe_eq_u32(raw.wb, glv6_dev_sc256_neg(stored.wb));
                    }
                }
                if (!fruitless) {
                    uint32_t hpos = atomicAdd(&d_ctrl->host_cnt, 2u);
                    if (hpos + 1u < GLV6_HOST_RING_CAP) {
                        d_host_ring->recs[hpos]      = stored;
                        d_host_ring->recs[hpos + 1u] = raw;
                    }
                }
                break;
            }
        }
    }
}

/* ==================== Host-Side Multi-GPU Driver & Sharded DP Table ==================== */

static double glv6_cuda_now_ms() {
#if defined(_WIN32)
    static LARGE_INTEGER freq = {0};
    LARGE_INTEGER now;
    if (freq.QuadPart == 0) QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&now);
    return ((double)now.QuadPart * 1000.0) / (double)freq.QuadPart;
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
#endif
}

static uint64_t glv6_host_csprng64() {
    uint64_t s = 0ULL;
#if !defined(_WIN32)
    FILE *ur = fopen("/dev/urandom", "rb");
    if (ur) {
        if (fread(&s, sizeof(s), 1, ur) != 1) s = 0ULL;
        fclose(ur);
    }
#endif
    if (s == 0ULL) {
        s = ((uint64_t)time(nullptr) ^ ((uint64_t)kng_monotonic_ms() << 21)) ^ 0x9e3779b97f4a7c15ULL;
        if (s == 0ULL) s = 0x243f6a8885a308d3ULL;
    }
    return s;
}

static inline uint64_t glv6_host_mix64(uint64_t x) {
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

static inline uint64_t glv6_dp_hash_xmin(const kng_fe256_t *x) {
    uint64_t lo = ((uint64_t)x->d[1] << 32) | (uint64_t)x->d[0];
    uint64_t mi = ((uint64_t)x->d[5] << 32) | (uint64_t)x->d[4];
    uint64_t hi = ((uint64_t)x->d[7] << 32) | (uint64_t)x->d[6];
    return glv6_host_mix64(lo ^ (mi * 0x9e3779b97f4a7c15ULL)) ^ glv6_host_mix64(hi);
}

struct Glv6DpSlot {
    glv6_dp_t dp;
    uint32_t  used;
};

struct Glv6DpShard {
    std::mutex  mu;
    Glv6DpSlot *slots;
    uint32_t    cap;
    uint32_t    count;
};

struct Glv6SharedCtx {
    const glv6_config_t  *cfg;
    kng_affine_t          target_Q;
    glv6_jump_table_t     jtbl;
    uint64_t              base_seed;
    uint32_t              dp_bits;
    uint32_t              max_trail;
    double                walk_start_ms;
    double                deadline_ms;
    Glv6DpShard           shards[GLV6_CUDA_DP_SHARDS];
    std::mutex            sym_mu;
    std::mutex            result_mu;
    std::atomic<bool>     solved{false};
    kng_fe256_t           found_privkey{};
    std::atomic<uint64_t> total_steps{0};
    std::atomic<uint64_t> total_dps{0};
};

static bool glv6_dp_table_init(Glv6SharedCtx *ctx) {
    for (uint32_t s = 0u; s < GLV6_CUDA_DP_SHARDS; ++s) {
        ctx->shards[s].cap   = GLV6_CUDA_SHARD_INIT;
        ctx->shards[s].count = 0u;
        ctx->shards[s].slots = (Glv6DpSlot *)calloc(GLV6_CUDA_SHARD_INIT, sizeof(Glv6DpSlot));
        if (!ctx->shards[s].slots) return false;
    }
    return true;
}

static void glv6_dp_table_free(Glv6SharedCtx *ctx) {
    for (uint32_t s = 0u; s < GLV6_CUDA_DP_SHARDS; ++s) {
        free(ctx->shards[s].slots);
        ctx->shards[s].slots = nullptr;
        ctx->shards[s].cap   = 0u;
        ctx->shards[s].count = 0u;
    }
}

static void glv6_dp_shard_grow_locked(Glv6DpShard *sh) {
    if (sh->cap >= GLV6_CUDA_SHARD_MAX) return;
    uint32_t new_cap = sh->cap * 2u;
    Glv6DpSlot *ns = (Glv6DpSlot *)calloc(new_cap, sizeof(Glv6DpSlot));
    if (!ns) return;
    uint32_t mask = new_cap - 1u;
    for (uint32_t i = 0u; i < sh->cap; ++i) {
        if (sh->slots[i].used == 0u) continue;
        uint64_t h   = glv6_dp_hash_xmin(&sh->slots[i].dp.x_min);
        uint32_t pos = (uint32_t)(h >> 6) & mask;
        while (ns[pos].used != 0u) pos = (pos + 1u) & mask;
        ns[pos] = sh->slots[i];
    }
    free(sh->slots);
    sh->slots = ns;
    sh->cap   = new_cap;
}

static void glv6_dp_process_raw(Glv6SharedCtx *ctx, const Glv6RawDp *raw) {
    if (ctx->solved.load(std::memory_order_relaxed)) return;
    kng_affine_t pt;
    kng_fe256_t wa, wb;
    memcpy(pt.x.d, raw->x.d, 32u);
    memcpy(pt.y.d, raw->y.d, 32u);
    pt.inf = 0u;
    memcpy(wa.d, raw->wa.d, 32u);
    memcpy(wb.d, raw->wb.d, 32u);

    glv6_dp_t dp;
    glv6_canonicalize_dp(&dp, &pt, &wa, &wb);

    uint64_t h  = glv6_dp_hash_xmin(&dp.x_min);
    uint32_t si = (uint32_t)(h & (GLV6_CUDA_DP_SHARDS - 1u));
    Glv6DpShard *sh = &ctx->shards[si];

    std::lock_guard<std::mutex> lk(sh->mu);
    if (ctx->solved.load(std::memory_order_relaxed)) return;

    if ((uint64_t)(sh->count + 1u) * 10ULL >= (uint64_t)sh->cap * 7ULL) {
        glv6_dp_shard_grow_locked(sh);
    }

    uint32_t mask = sh->cap - 1u;
    uint32_t pos  = (uint32_t)(h >> 6) & mask;
    for (uint32_t probe = 0u; probe < sh->cap; ++probe) {
        Glv6DpSlot *sl = &sh->slots[pos];
        if (sl->used == 0u) {
            sl->dp   = dp;
            sl->used = 1u;
            sh->count++;
            ctx->total_dps.fetch_add(1ULL, std::memory_order_relaxed);
            return;
        }
        if (kng_fe_eq(&sl->dp.x_min, &dp.x_min)) {
            if (!kng_fe_eq(&sl->dp.cb, &dp.cb)) {
                kng_fe256_t cand_k;
                if (glv6_solve_collision(&cand_k, &sl->dp, &dp, &ctx->target_Q)) {
                    std::lock_guard<std::mutex> rlk(ctx->result_mu);
                    if (!ctx->solved.load(std::memory_order_relaxed)) {
                        ctx->found_privkey = cand_k;
                        ctx->solved.store(true, std::memory_order_release);
                    }
                }
            }
            return;
        }
        pos = (pos + 1u) & mask;
    }
}

static bool glv6_build_window_tables_host(
    const kng_affine_t &base,
    Glv6AffNoInf       *out_tbl /* 64 * 15 entries */
) {
    kng_jac_t *jacs = (kng_jac_t *)malloc(64u * 15u * sizeof(kng_jac_t));
    kng_affine_t *affs = (kng_affine_t *)malloc(64u * 15u * sizeof(kng_affine_t));
    if (!jacs || !affs) {
        free(jacs);
        free(affs);
        return false;
    }

    /* Compute exact 64 window bases in affine with ONE batch inversion, then 64 * 14 madds + ONE batch inv */
    kng_jac_t win_bases[64];
    kng_affine_t win_base_aff[64];
    win_bases[0].x = base.x;
    win_bases[0].y = base.y;
    kng_fe_one(&win_bases[0].z);
    win_bases[0].inf = base.inf;
    for (uint32_t w = 1u; w < 64u; ++w) {
        kng_jac_t t = win_bases[w - 1u];
        kng_jac_double(&t, &t);
        kng_jac_double(&t, &t);
        kng_jac_double(&t, &t);
        kng_jac_double(&t, &t);
        win_bases[w] = t;
    }
    kng_batch_jac_to_affine(win_base_aff, win_bases, 64u);

    for (uint32_t w = 0u; w < 64u; ++w) {
        kng_jac_t acc;
        acc.x = win_base_aff[w].x;
        acc.y = win_base_aff[w].y;
        kng_fe_one(&acc.z);
        acc.inf = win_base_aff[w].inf;
        jacs[w * 15u + 0u] = acc;
        for (uint32_t m = 1u; m < 15u; ++m) {
            kng_jac_madd(&acc, &acc, &win_base_aff[w]);
            jacs[w * 15u + m] = acc;
        }
    }
    kng_batch_jac_to_affine(affs, jacs, 64u * 15u);

    for (uint32_t i = 0u; i < 64u * 15u; ++i) {
        memcpy(out_tbl[i].x.d, affs[i].x.d, 32u);
        memcpy(out_tbl[i].y.d, affs[i].y.d, 32u);
    }

    free(jacs);
    free(affs);
    return true;
}

static int glv6_ci_contains(const char *hay, const char *needle) {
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

static int glv6_resolve_cuda_devices(
    const glv6_config_t *cfg,
    int dev_cnt,
    int out_devs[GLV6_CUDA_MAX_GPUS],
    char *err,
    size_t err_cap
) {
    if (!cfg->cuda_devices_spec[0]) {
        if (cfg->cuda_device < 0) {
            if (cfg->eisenstein_bits > 0u && cfg->eisenstein_bits <= 26u && !cfg->bench_only) {
                out_devs[0] = 0;
                return 1;
            }
            int n = (dev_cnt > GLV6_CUDA_MAX_GPUS) ? GLV6_CUDA_MAX_GPUS : dev_cnt;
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
        int n = (dev_cnt > GLV6_CUDA_MAX_GPUS) ? GLV6_CUDA_MAX_GPUS : dev_cnt;
        for (int i = 0; i < n; ++i) out_devs[i] = i;
        return n;
    }

    bool chosen[GLV6_CUDA_MAX_GPUS] = { false };
    int  n_sel = 0;
    char buf[128];
    snprintf(buf, sizeof(buf), "%s", cfg->cuda_devices_spec);
    char *p = buf;
    while (*p) {
        char *comma = strchr(p, ',');
        if (comma) *comma = '\0';
        char *tok = p;
        while (*tok && isspace((unsigned char)*tok)) ++tok;
        size_t tl = strlen(tok);
        while (tl > 0u && isspace((unsigned char)tok[tl - 1u])) tok[--tl] = '\0';

        if (tok[0]) {
            char *endp = nullptr;
            long idx = strtol(tok, &endp, 10);
            if (endp && *endp == '\0') {
                if (idx < 0 || idx >= dev_cnt || idx >= GLV6_CUDA_MAX_GPUS) {
                    snprintf(err, err_cap, "CUDA device %ld out of range (0..%d)", idx, dev_cnt - 1);
                    return -1;
                }
                if (!chosen[idx]) {
                    chosen[idx] = true;
                    out_devs[n_sel++] = (int)idx;
                }
            } else {
                bool matched = false;
                for (int d = 0; d < dev_cnt && d < GLV6_CUDA_MAX_GPUS; ++d) {
                    cudaDeviceProp dp;
                    if (cudaGetDeviceProperties(&dp, d) == cudaSuccess &&
                        glv6_ci_contains(dp.name, tok)) {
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
        if (!comma) break;
        p = comma + 1;
    }

    if (n_sel <= 0) {
        snprintf(err, err_cap, "empty --devices specification");
        return -1;
    }
    return n_sel;
}

static uint32_t glv6_pick_gpu_blocks(const glv6_config_t *cfg, const cudaDeviceProp *prop, int n_sel) {
    if (cfg->cuda_blocks > 0u) return cfg->cuda_blocks;
    uint32_t full_blocks = (uint32_t)(prop->multiProcessorCount * 4);
    if (full_blocks == 0u) full_blocks = 1u;
    if (cfg->bench_only || cfg->eisenstein_bits == 0u) return full_blocks;

    uint64_t r_approx = glv6_eisenstein_radius_u64(cfg->eisenstein_bits);
    uint64_t total_cap = r_approx / 256ULL;
    if (total_cap < 256ULL) total_cap = 256ULL;
    uint64_t per_gpu_w = total_cap / (uint64_t)((n_sel > 0) ? n_sel : 1);
    uint32_t b = (uint32_t)((per_gpu_w + GLV6_CUDA_DEF_THR - 1u) / GLV6_CUDA_DEF_THR);
    if (b < 1u) b = 1u;
    if (b > full_blocks) b = full_blocks;
    return b;
}

struct Glv6GpuWorkerArg {
    Glv6SharedCtx *shared;
    int            dev_id;
    uint32_t       n_blocks;
    uint32_t       global_offset;
    uint64_t       steps_done;
    double         walk_ms;
    bool           use_l2_filter;
    bool           ok;
    char           error_msg[256];
    char           gpu_name[64];
    int            sm_major;
    int            sm_minor;
    int            sm_count;
};

static void glv6_cuda_worker(Glv6GpuWorkerArg *warg) {
    Glv6SharedCtx       *ctx = warg->shared;
    const glv6_config_t *cfg = ctx->cfg;
    char                *err_buf = warg->error_msg;
    size_t               err_cap = sizeof(warg->error_msg);
    const int            dev_id  = warg->dev_id;

    cudaDeviceProp  prop;
    uint4          *d_walkers_u4   = nullptr;
    uint32_t       *d_hist_tags    = nullptr;
    uint32_t       *d_hist_meta    = nullptr;
    uint32_t       *d_spawn_steps  = nullptr;
    Glv6DpRing     *d_dp_ring      = nullptr;
    Glv6RawDp      *h_dp_buf       = nullptr;
    uint32_t       *d_respawn_cnt  = nullptr;
    uint32_t       *d_respawn_ids  = nullptr;
    uint32_t       *h_respawn_ids  = nullptr;
    Glv6SpawnItem  *d_spawn_items  = nullptr;
    Glv6SpawnItem  *h_spawn_items  = nullptr;
    Glv6AffNoInf   *d_win_g        = nullptr;
    Glv6AffNoInf   *d_win_q        = nullptr;
    uint32_t       *d_stop_flag    = nullptr;
    unsigned long long *d_steps_total = nullptr;

    /* Lossless L2-resident 16B ulonglong2 bucket pre-filter buffers (single-GPU solve fast path) */
    bool            l2_active       = false;
    uint32_t        l2_s_bits       = 0u;
    uint32_t        l2_bkt_mask     = 0u;
    uint64_t        l2_slot_cap     = 0ULL;
    uint64_t        l2_filled       = 0ULL;
    ulonglong2     *d_l2_tags       = nullptr;
    uint32_t       *d_l2_cnt        = nullptr;
    Glv6Fe256      *d_l2_xmin       = nullptr;
    Glv6RawDp      *d_l2_recs       = nullptr;
    Glv6Fe256      *d_batch_xmin    = nullptr;
    uint32_t       *d_batch_bkt     = nullptr;
    uint32_t       *d_batch_tag     = nullptr;
    uint32_t       *d_batch_prev    = nullptr;
    uint32_t       *d_batch_slot    = nullptr;
    Glv6HostRing   *d_host_ring     = nullptr;
    Glv6L2Ctrl     *d_l2_ctrl       = nullptr;
    Glv6L2Ctrl     *h_l2_ctrl       = nullptr;

    bool            use_wd         = false;
    bool            enforce_duty   = false;
    kng_watchdog_t  wd;
    memset(&wd, 0, sizeof(wd));

    const uint32_t n_blocks       = warg->n_blocks;
    const uint32_t active_walkers = n_blocks * GLV6_CUDA_DEF_THR;
    uint32_t       dyn_steps_call = GLV6_CUDA_STEPS_CALL;
    uint64_t       respawn_seq    = 0ULL;
    double         walk_t0        = 0.0;
    double         last_log_ms    = 0.0;
    uint64_t       last_log_steps = 0ULL;
    bool           first_log_done = false;
    uint64_t       gpu_steps      = 0ULL;
    kng_affine_t   G_host;
    kng_secp_gen_g(&G_host);

    GLV6_CUDA_CHECK(cudaSetDevice(dev_id));
    GLV6_CUDA_CHECK(cudaGetDeviceProperties(&prop, dev_id));
    snprintf(warg->gpu_name, sizeof(warg->gpu_name), "%.63s", prop.name);
    warg->sm_major = prop.major;
    warg->sm_minor = prop.minor;
    warg->sm_count = prop.multiProcessorCount;

    {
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
                printf("[glv6:gpu%d] Selected [%d] %.48s (PCI %s, sm_%d%d, %d SMs, %u walkers) | safety=%s%s\n",
                       dev_id, dev_id, prop.name, pci_str, prop.major, prop.minor,
                       prop.multiProcessorCount, active_walkers,
                       enforce_duty ? wd.profile.name : "max-guarded (pause>=84C)",
                       wd.nvml_loaded ? " (NVML active)" : "");
                fflush(stdout);
            }
        }
    }

    /* Upload shared constants to this GPU */
    {
        kng_fe256_t b1, b2, l1, l2;
        glv6_get_beta(&b1, &b2);
        glv6_get_lambda(&l1, &l2);
        Glv6Fe256 hb1, hb2, hl1;
        memcpy(hb1.d, b1.d, 32u);
        memcpy(hb2.d, b2.d, 32u);
        memcpy(hl1.d, l1.d, 32u);

        Glv6Fe256 hjx[GLV6_MJ][3], hjy[GLV6_MJ], hjny[GLV6_MJ];
        Glv6Fe256 hja[GLV6_MJ][3], hjb[GLV6_MJ][3];
        uint32_t  hjaz[GLV6_MJ], hjbz[GLV6_MJ];
        for (uint32_t h = 0u; h < GLV6_MJ; ++h) {
            memcpy(hjy[h].d,  ctx->jtbl.j_rot[h][0].y.d, 32u);
            memcpy(hjny[h].d, ctx->jtbl.j_neg_y[h].d, 32u);
            hjaz[h] = kng_fe_is_zero(&ctx->jtbl.ja_rot[h][0]) ? 1u : 0u;
            hjbz[h] = kng_fe_is_zero(&ctx->jtbl.jb_rot[h][0]) ? 1u : 0u;
            for (uint32_t r = 0u; r < 3u; ++r) {
                memcpy(hjx[h][r].d, ctx->jtbl.j_rot[h][r].x.d, 32u);
                memcpy(hja[h][r].d, ctx->jtbl.ja_rot[h][r].d, 32u);
                memcpy(hjb[h][r].d, ctx->jtbl.jb_rot[h][r].d, 32u);
            }
        }
        uint32_t dp_bits    = ctx->dp_bits;
        uint32_t dp_mask    = (dp_bits >= 16u) ? 0xFFFFu : ((1u << dp_bits) - 1u);
        uint32_t dp_mask_hi = (dp_bits > 16u) ? (~((1u << (32u - dp_bits)) - 1u)) : 0u;
        uint32_t bench_u32  = cfg->bench_only ? 1u : 0u;

        std::lock_guard<std::mutex> lk(ctx->sym_mu);
        GLV6_CUDA_CHECK(cudaMemcpyToSymbol(c_glv6_beta, &hb1, sizeof(hb1)));
        GLV6_CUDA_CHECK(cudaMemcpyToSymbol(c_glv6_beta2, &hb2, sizeof(hb2)));
        GLV6_CUDA_CHECK(cudaMemcpyToSymbol(c_glv6_lambda, &hl1, sizeof(hl1)));
        GLV6_CUDA_CHECK(cudaMemcpyToSymbol(c_glv6_jx, hjx, sizeof(hjx)));
        GLV6_CUDA_CHECK(cudaMemcpyToSymbol(c_glv6_jy, hjy, sizeof(hjy)));
        GLV6_CUDA_CHECK(cudaMemcpyToSymbol(c_glv6_j_neg_y, hjny, sizeof(hjny)));
        GLV6_CUDA_CHECK(cudaMemcpyToSymbol(c_glv6_ja_rot, hja, sizeof(hja)));
        GLV6_CUDA_CHECK(cudaMemcpyToSymbol(c_glv6_jb_rot, hjb, sizeof(hjb)));
        GLV6_CUDA_CHECK(cudaMemcpyToSymbol(c_glv6_ja_is_zero, hjaz, sizeof(hjaz)));
        GLV6_CUDA_CHECK(cudaMemcpyToSymbol(c_glv6_jb_is_zero, hjbz, sizeof(hjbz)));
        GLV6_CUDA_CHECK(cudaMemcpyToSymbol(c_glv6_dp_bits, &dp_bits, sizeof(dp_bits)));
        GLV6_CUDA_CHECK(cudaMemcpyToSymbol(c_glv6_dp_mask, &dp_mask, sizeof(dp_mask)));
        GLV6_CUDA_CHECK(cudaMemcpyToSymbol(c_glv6_dp_mask_hi, &dp_mask_hi, sizeof(dp_mask_hi)));
        GLV6_CUDA_CHECK(cudaMemcpyToSymbol(c_glv6_max_trail, &ctx->max_trail, sizeof(ctx->max_trail)));
        GLV6_CUDA_CHECK(cudaMemcpyToSymbol(c_glv6_bench_only, &bench_u32, sizeof(bench_u32)));
    }

    /* Allocate device SoA buffers & pinned host staging */
    GLV6_CUDA_CHECK(cudaMalloc(&d_walkers_u4,  (size_t)active_walkers * 24u * sizeof(uint4)));
    GLV6_CUDA_CHECK(cudaMalloc(&d_hist_tags,   (size_t)active_walkers * 2u  * sizeof(uint32_t)));
    GLV6_CUDA_CHECK(cudaMalloc(&d_hist_meta,   (size_t)active_walkers * sizeof(uint32_t)));
    GLV6_CUDA_CHECK(cudaMalloc(&d_spawn_steps, (size_t)active_walkers * sizeof(uint32_t)));
    GLV6_CUDA_CHECK(cudaMalloc(&d_dp_ring,     sizeof(Glv6DpRing)));
    GLV6_CUDA_CHECK(cudaMemset(d_dp_ring, 0, sizeof(uint32_t)));
    GLV6_CUDA_CHECK(cudaHostAlloc(&h_dp_buf, GLV6_HOST_RING_CAP * sizeof(Glv6RawDp), cudaHostAllocDefault));
    GLV6_CUDA_CHECK(cudaMalloc(&d_respawn_cnt, sizeof(uint32_t)));
    GLV6_CUDA_CHECK(cudaMemset(d_respawn_cnt, 0, sizeof(uint32_t)));
    GLV6_CUDA_CHECK(cudaMalloc(&d_respawn_ids, (size_t)active_walkers * sizeof(uint32_t)));
    GLV6_CUDA_CHECK(cudaHostAlloc(&h_respawn_ids, (size_t)active_walkers * sizeof(uint32_t), cudaHostAllocDefault));
    GLV6_CUDA_CHECK(cudaMalloc(&d_spawn_items, (size_t)active_walkers * sizeof(Glv6SpawnItem)));
    GLV6_CUDA_CHECK(cudaHostAlloc(&h_spawn_items, (size_t)active_walkers * sizeof(Glv6SpawnItem), cudaHostAllocDefault));
    GLV6_CUDA_CHECK(cudaMalloc(&d_stop_flag,   sizeof(uint32_t)));
    GLV6_CUDA_CHECK(cudaMemset(d_stop_flag, 0, sizeof(uint32_t)));
    GLV6_CUDA_CHECK(cudaMalloc(&d_steps_total, sizeof(unsigned long long)));
    GLV6_CUDA_CHECK(cudaMemset(d_steps_total, 0, sizeof(unsigned long long)));

    /* Auto-size lossless L2-resident 16B ulonglong2 bucket pre-filter (<= 50% L2, <= 12.5% free VRAM) */
    if (warg->use_l2_filter && !cfg->bench_only) {
        size_t free_vram = 0u, total_vram = 0u;
        if (cudaMemGetInfo(&free_vram, &total_vram) == cudaSuccess) {
            size_t l2_bytes = (prop.l2CacheSize > 0) ? (size_t)prop.l2CacheSize : (2u << 20);
            size_t vram_cap = free_vram / 8u;
            if (vram_cap > (512ULL << 20)) vram_cap = (512ULL << 20);
            uint32_t s_try = 18u;
            while (s_try >= 12u) {
                size_t nb        = (size_t)1u << s_try;
                size_t tag_bytes = nb * GLV6_L2_BKT_VEC * sizeof(ulonglong2);
                size_t all_bytes = tag_bytes + nb * sizeof(uint32_t)
                                 + nb * GLV6_L2_BKT_SLOTS * (sizeof(Glv6Fe256) + sizeof(Glv6RawDp))
                                 + sizeof(Glv6HostRing)
                                 + (size_t)GLV6_CUDA_DP_RING_CAP * (sizeof(Glv6Fe256) + 4u * sizeof(uint32_t));
                if (tag_bytes <= (l2_bytes / 2u) && all_bytes <= vram_cap) break;
                --s_try;
            }
            if (s_try >= 12u) {
                const size_t nb = (size_t)1u << s_try;
                cudaError_t e1  = cudaMalloc(&d_l2_tags,       nb * GLV6_L2_BKT_VEC * sizeof(ulonglong2));
                cudaError_t e2  = (e1 == cudaSuccess) ? cudaMalloc(&d_l2_cnt,        nb * sizeof(uint32_t)) : e1;
                cudaError_t e3  = (e2 == cudaSuccess) ? cudaMalloc(&d_l2_xmin,       nb * GLV6_L2_BKT_SLOTS * sizeof(Glv6Fe256)) : e2;
                cudaError_t e4  = (e3 == cudaSuccess) ? cudaMalloc(&d_l2_recs,       nb * GLV6_L2_BKT_SLOTS * sizeof(Glv6RawDp)) : e3;
                cudaError_t e5  = (e4 == cudaSuccess) ? cudaMalloc(&d_batch_xmin,    GLV6_CUDA_DP_RING_CAP * sizeof(Glv6Fe256)) : e4;
                cudaError_t e6  = (e5 == cudaSuccess) ? cudaMalloc(&d_batch_bkt,     GLV6_CUDA_DP_RING_CAP * sizeof(uint32_t)) : e5;
                cudaError_t e7  = (e6 == cudaSuccess) ? cudaMalloc(&d_batch_tag,     GLV6_CUDA_DP_RING_CAP * sizeof(uint32_t)) : e6;
                cudaError_t e8  = (e7 == cudaSuccess) ? cudaMalloc(&d_batch_prev,    GLV6_CUDA_DP_RING_CAP * sizeof(uint32_t)) : e7;
                cudaError_t e9  = (e8 == cudaSuccess) ? cudaMalloc(&d_batch_slot,    GLV6_CUDA_DP_RING_CAP * sizeof(uint32_t)) : e8;
                cudaError_t e10 = (e9 == cudaSuccess) ? cudaMalloc(&d_host_ring,     sizeof(Glv6HostRing)) : e9;
                cudaError_t e11 = (e10 == cudaSuccess) ? cudaMalloc(&d_l2_ctrl,      sizeof(Glv6L2Ctrl)) : e10;
                cudaError_t e12 = (e11 == cudaSuccess) ? cudaHostAlloc(&h_l2_ctrl,   sizeof(Glv6L2Ctrl), cudaHostAllocDefault) : e11;
                if (e12 == cudaSuccess) {
                    GLV6_CUDA_CHECK(cudaMemset(d_l2_tags, 0, nb * GLV6_L2_BKT_VEC * sizeof(ulonglong2)));
                    GLV6_CUDA_CHECK(cudaMemset(d_l2_cnt,  0, nb * sizeof(uint32_t)));
                    GLV6_CUDA_CHECK(cudaMemset(d_l2_ctrl, 0, sizeof(Glv6L2Ctrl)));
                    l2_active   = true;
                    l2_s_bits   = s_try;
                    l2_bkt_mask = (uint32_t)(nb - 1u);
                    l2_slot_cap = (uint64_t)nb * (uint64_t)GLV6_L2_BKT_SLOTS;
                    if (!cfg->quiet) {
                        printf("[glv6:gpu%d] Lossless L2 ulonglong2 DP pre-filter: S=%u (%zu buckets, %.2f MiB L2 tags / %.1f MiB L2, %zu slots + host spillover)\n",
                               dev_id, l2_s_bits, nb,
                               (double)(nb * GLV6_L2_BKT_VEC * sizeof(ulonglong2)) / (1024.0 * 1024.0),
                               (double)l2_bytes / (1024.0 * 1024.0),
                               nb * (size_t)GLV6_L2_BKT_SLOTS);
                        fflush(stdout);
                    }
                } else {
                    if (d_l2_tags)    { cudaFree(d_l2_tags);    d_l2_tags = nullptr; }
                    if (d_l2_cnt)     { cudaFree(d_l2_cnt);     d_l2_cnt = nullptr; }
                    if (d_l2_xmin)    { cudaFree(d_l2_xmin);    d_l2_xmin = nullptr; }
                    if (d_l2_recs)    { cudaFree(d_l2_recs);    d_l2_recs = nullptr; }
                    if (d_batch_xmin) { cudaFree(d_batch_xmin); d_batch_xmin = nullptr; }
                    if (d_batch_bkt)  { cudaFree(d_batch_bkt);  d_batch_bkt = nullptr; }
                    if (d_batch_tag)  { cudaFree(d_batch_tag);  d_batch_tag = nullptr; }
                    if (d_batch_prev) { cudaFree(d_batch_prev); d_batch_prev = nullptr; }
                    if (d_batch_slot) { cudaFree(d_batch_slot); d_batch_slot = nullptr; }
                    if (d_host_ring)  { cudaFree(d_host_ring);  d_host_ring = nullptr; }
                    if (d_l2_ctrl)    { cudaFree(d_l2_ctrl);    d_l2_ctrl = nullptr; }
                    if (h_l2_ctrl)    { cudaFreeHost(h_l2_ctrl); h_l2_ctrl = nullptr; }
                    cudaGetLastError(); /* clear sticky alloc error; fall back cleanly to host ring */
                }
            }
        }
    }

    /* Spawn initial walkers */
    if (cfg->eisenstein_bits > 0u && active_walkers <= 2048u) {
        for (uint32_t tid = 0u; tid < active_walkers; ++tid) {
            kng_affine_t pt;
            kng_fe256_t wa, wb;
            glv6_spawn_walker_point(&pt, &wa, &wb, &ctx->target_Q,
                                    cfg->eisenstein_bits, warg->global_offset + tid, ctx->base_seed);
            h_spawn_items[tid].tid = tid;
            h_spawn_items[tid].inf = pt.inf;
            memcpy(h_spawn_items[tid].x.d,  pt.x.d, 32u);
            memcpy(h_spawn_items[tid].y.d,  pt.y.d, 32u);
            memcpy(h_spawn_items[tid].wa.d, wa.d,   32u);
            memcpy(h_spawn_items[tid].wb.d, wb.d,   32u);
        }
        GLV6_CUDA_CHECK(cudaMemcpy(d_spawn_items, h_spawn_items,
                                   (size_t)active_walkers * sizeof(Glv6SpawnItem),
                                   cudaMemcpyHostToDevice));
        k_glv6_upload_walkers<<<n_blocks, GLV6_CUDA_DEF_THR>>>(
            d_walkers_u4, d_hist_meta, d_spawn_steps, active_walkers, d_spawn_items, active_walkers
        );
        GLV6_CUDA_CHECK(cudaGetLastError());
        GLV6_CUDA_CHECK(cudaDeviceSynchronize());
    } else {
        Glv6AffNoInf *h_win_g = (Glv6AffNoInf *)malloc(64u * 15u * sizeof(Glv6AffNoInf));
        Glv6AffNoInf *h_win_q = (Glv6AffNoInf *)malloc(64u * 15u * sizeof(Glv6AffNoInf));
        if (!h_win_g || !h_win_q ||
            !glv6_build_window_tables_host(G_host, h_win_g) ||
            !glv6_build_window_tables_host(ctx->target_Q, h_win_q)) {
            free(h_win_g);
            free(h_win_q);
            snprintf(err_buf, err_cap, "failed to allocate host windowed spawn tables");
            goto cleanup;
        }
        GLV6_CUDA_CHECK(cudaMalloc(&d_win_g, 64u * 15u * sizeof(Glv6AffNoInf)));
        GLV6_CUDA_CHECK(cudaMalloc(&d_win_q, 64u * 15u * sizeof(Glv6AffNoInf)));
        GLV6_CUDA_CHECK(cudaMemcpy(d_win_g, h_win_g, 64u * 15u * sizeof(Glv6AffNoInf), cudaMemcpyHostToDevice));
        GLV6_CUDA_CHECK(cudaMemcpy(d_win_q, h_win_q, 64u * 15u * sizeof(Glv6AffNoInf), cudaMemcpyHostToDevice));
        free(h_win_g);
        free(h_win_q);

        k_glv6_spawn_walkers<<<n_blocks, GLV6_CUDA_DEF_THR>>>(
            d_walkers_u4, d_hist_meta, d_spawn_steps,
            d_win_g, d_win_q, active_walkers, warg->global_offset,
            cfg->eisenstein_bits, ctx->base_seed
        );
        GLV6_CUDA_CHECK(cudaGetLastError());
        GLV6_CUDA_CHECK(cudaDeviceSynchronize());
        cudaFree(d_win_g); d_win_g = nullptr;
        cudaFree(d_win_q); d_win_q = nullptr;
    }

    if (cfg->eisenstein_bits > 0u && cfg->eisenstein_bits <= 30u && !cfg->bench_only) {
        dyn_steps_call = 16u;
    } else if (enforce_duty) {
        dyn_steps_call = 32u;
    } else {
        dyn_steps_call = GLV6_CUDA_STEPS_CALL;
    }

    walk_t0     = glv6_cuda_now_ms();
    last_log_ms = walk_t0;

    while (!glv6_stop_requested() && !ctx->solved.load(std::memory_order_acquire)) {
        if (ctx->deadline_ms > 0.0 && glv6_cuda_now_ms() >= ctx->deadline_ms) break;
        if (cfg->max_steps > 0ULL && ctx->total_steps.load(std::memory_order_relaxed) >= cfg->max_steps) break;

        if (use_wd) {
            kng_watchdog_action_t act = kng_watchdog_tick(&wd, kng_monotonic_ms());
            if (act != KNG_WD_RUN) {
                if (!cfg->quiet) {
                    printf("[glv6:gpu%d] [safety] PAUSED (%s, temp=%dC fan=%d%%) — cooling 2s...\n",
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

        uint32_t steps_now = dyn_steps_call;
        if (cfg->max_steps > 0ULL) {
            uint64_t cur_tot = ctx->total_steps.load(std::memory_order_relaxed);
            if (cur_tot >= cfg->max_steps) break;
            uint64_t rem = cfg->max_steps - cur_tot;
            uint64_t max_s = (rem + (uint64_t)active_walkers - 1ULL) / (uint64_t)active_walkers;
            if (max_s < 1ULL) max_s = 1ULL;
            if ((uint64_t)steps_now > max_s) steps_now = (uint32_t)max_s;
        }
        if (!cfg->bench_only && ctx->dp_bits < 16u) {
            uint64_t exp_per_step = (uint64_t)active_walkers >> ctx->dp_bits;
            if (exp_per_step < 1ULL) exp_per_step = 1ULL;
            uint32_t ring_cap = (uint32_t)((GLV6_CUDA_DP_RING_CAP / 2u) / exp_per_step);
            if (ring_cap < 1u) ring_cap = 1u;
            if (steps_now > ring_cap) steps_now = ring_cap;
        }

        double slice_t0 = glv6_cuda_now_ms();
        unsigned long long dev_steps = 0ULL;
        double slice_ms = 0.0;

        if (l2_active && !cfg->bench_only) {
            /* Single-sync GPU pipeline: walk + 2.5-pass L2 ulonglong2 filter + ring reset + 24B D2H */
            const uint32_t f_thr = 128u;
            const uint32_t f_blk = (prop.multiProcessorCount > 0) ? (uint32_t)prop.multiProcessorCount : 32u;
            const uint32_t allow_ins = (l2_filled < (l2_slot_cap * 3ULL) / 4ULL) ? 1u : 0u;

            GLV6_CUDA_CHECK(cudaMemsetAsync(d_l2_ctrl, 0, sizeof(Glv6L2Ctrl), 0));
            k_glv6_walk<<<n_blocks, GLV6_CUDA_DEF_THR>>>(
                d_walkers_u4, d_hist_tags, d_hist_meta, d_spawn_steps,
                active_walkers, steps_now, d_dp_ring, d_respawn_cnt, d_respawn_ids,
                d_stop_flag, d_steps_total
            );
            k_glv6_l2_probe<<<f_blk, f_thr>>>(
                d_dp_ring, d_l2_tags, d_l2_cnt, d_l2_xmin, d_l2_recs,
                l2_bkt_mask, allow_ins, d_batch_xmin, d_batch_bkt, d_batch_tag,
                d_batch_prev, d_batch_slot, d_host_ring, d_l2_ctrl
            );
            if (allow_ins != 0u) {
                k_glv6_l2_insert<<<f_blk, f_thr>>>(
                    d_dp_ring, d_l2_tags, d_l2_cnt, d_l2_xmin, d_l2_recs,
                    d_batch_xmin, d_batch_bkt, d_batch_tag, d_batch_prev, d_batch_slot,
                    d_host_ring, d_l2_ctrl
                );
            }
            k_glv6_l2_same_batch_check<<<f_blk, f_thr>>>(
                d_dp_ring, d_steps_total, d_l2_xmin, d_l2_recs,
                d_batch_xmin, d_batch_bkt, d_batch_prev, d_batch_slot, d_host_ring, d_l2_ctrl
            );
            GLV6_CUDA_CHECK(cudaGetLastError());
            GLV6_CUDA_CHECK(cudaMemcpy(h_l2_ctrl, d_l2_ctrl, sizeof(Glv6L2Ctrl), cudaMemcpyDeviceToHost));
            slice_ms  = glv6_cuda_now_ms() - slice_t0;
            dev_steps = h_l2_ctrl->steps_total;

            uint64_t delta_steps = (uint64_t)dev_steps - gpu_steps;
            gpu_steps = (uint64_t)dev_steps;
            ctx->total_steps.fetch_add(delta_steps, std::memory_order_relaxed);

            if (h_l2_ctrl->l2_ins_cnt > 0u) {
                l2_filled += (uint64_t)h_l2_ctrl->l2_ins_cnt;
                ctx->total_dps.fetch_add((uint64_t)h_l2_ctrl->l2_ins_cnt, std::memory_order_relaxed);
            }
            if (h_l2_ctrl->host_cnt > 0u) {
                uint32_t n_host = (h_l2_ctrl->host_cnt > GLV6_HOST_RING_CAP) ? GLV6_HOST_RING_CAP : h_l2_ctrl->host_cnt;
                GLV6_CUDA_CHECK(cudaMemcpy(h_dp_buf, d_host_ring->recs,
                                           (size_t)n_host * sizeof(Glv6RawDp),
                                           cudaMemcpyDeviceToHost));
                for (uint32_t i = 0u; i < n_host; ++i) {
                    glv6_dp_process_raw(ctx, &h_dp_buf[i]);
                    if (ctx->solved.load(std::memory_order_relaxed)) break;
                }
            }
        } else {
            k_glv6_walk<<<n_blocks, GLV6_CUDA_DEF_THR>>>(
                d_walkers_u4, d_hist_tags, d_hist_meta, d_spawn_steps,
                active_walkers, steps_now, d_dp_ring, d_respawn_cnt, d_respawn_ids,
                d_stop_flag, d_steps_total
            );
            GLV6_CUDA_CHECK(cudaGetLastError());
            GLV6_CUDA_CHECK(cudaDeviceSynchronize());
            slice_ms = glv6_cuda_now_ms() - slice_t0;

            GLV6_CUDA_CHECK(cudaMemcpy(&dev_steps, d_steps_total, sizeof(dev_steps), cudaMemcpyDeviceToHost));
            uint64_t delta_steps = (uint64_t)dev_steps - gpu_steps;
            gpu_steps = (uint64_t)dev_steps;
            ctx->total_steps.fetch_add(delta_steps, std::memory_order_relaxed);

            if (!cfg->bench_only) {
                uint32_t dp_cnt = 0u;
                GLV6_CUDA_CHECK(cudaMemcpy(&dp_cnt, &d_dp_ring->count, sizeof(uint32_t), cudaMemcpyDeviceToHost));
                if (dp_cnt > 0u) {
                    uint32_t n_copy = (dp_cnt > GLV6_CUDA_DP_RING_CAP) ? GLV6_CUDA_DP_RING_CAP : dp_cnt;
                    GLV6_CUDA_CHECK(cudaMemcpy(h_dp_buf, d_dp_ring->recs,
                                               (size_t)n_copy * sizeof(Glv6RawDp),
                                               cudaMemcpyDeviceToHost));
                    GLV6_CUDA_CHECK(cudaMemset(&d_dp_ring->count, 0, sizeof(uint32_t)));
                    for (uint32_t i = 0u; i < n_copy; ++i) {
                        glv6_dp_process_raw(ctx, &h_dp_buf[i]);
                        if (ctx->solved.load(std::memory_order_relaxed)) break;
                    }
                }
            }
        }

        if (ctx->solved.load(std::memory_order_acquire) || glv6_stop_requested()) {
            uint32_t one = 1u;
            (void)cudaMemcpy(d_stop_flag, &one, sizeof(uint32_t), cudaMemcpyHostToDevice);
            break;
        }

        /* Respawn walkers that exceeded max_trail (Eisenstein disk mode) */
        if (ctx->max_trail > 0u) {
            uint32_t rcnt = 0u;
            GLV6_CUDA_CHECK(cudaMemcpy(&rcnt, d_respawn_cnt, sizeof(uint32_t), cudaMemcpyDeviceToHost));
            if (rcnt > 0u) {
                uint32_t n_resp = (rcnt > active_walkers) ? active_walkers : rcnt;
                GLV6_CUDA_CHECK(cudaMemcpy(h_respawn_ids, d_respawn_ids,
                                           (size_t)n_resp * sizeof(uint32_t),
                                           cudaMemcpyDeviceToHost));
                GLV6_CUDA_CHECK(cudaMemset(d_respawn_cnt, 0, sizeof(uint32_t)));
                ++respawn_seq;
                uint64_t rseed = ctx->base_seed ^ (respawn_seq * 0x9e3779b97f4a7c15ULL);
                for (uint32_t i = 0u; i < n_resp; ++i) {
                    uint32_t wid = h_respawn_ids[i];
                    kng_affine_t pt;
                    kng_fe256_t wa, wb;
                    glv6_spawn_walker_point(&pt, &wa, &wb, &ctx->target_Q,
                                            cfg->eisenstein_bits, warg->global_offset + wid, rseed);
                    h_spawn_items[i].tid = wid;
                    h_spawn_items[i].inf = pt.inf;
                    memcpy(h_spawn_items[i].x.d,  pt.x.d, 32u);
                    memcpy(h_spawn_items[i].y.d,  pt.y.d, 32u);
                    memcpy(h_spawn_items[i].wa.d, wa.d,   32u);
                    memcpy(h_spawn_items[i].wb.d, wb.d,   32u);
                }
                GLV6_CUDA_CHECK(cudaMemcpy(d_spawn_items, h_spawn_items,
                                           (size_t)n_resp * sizeof(Glv6SpawnItem),
                                           cudaMemcpyHostToDevice));
                uint32_t rblk = (n_resp + GLV6_CUDA_DEF_THR - 1u) / GLV6_CUDA_DEF_THR;
                k_glv6_upload_walkers<<<rblk, GLV6_CUDA_DEF_THR>>>(
                    d_walkers_u4, d_hist_meta, d_spawn_steps, active_walkers, d_spawn_items, n_resp
                );
                GLV6_CUDA_CHECK(cudaGetLastError());
                GLV6_CUDA_CHECK(cudaDeviceSynchronize());
            }
        }

        if (use_wd) {
            dyn_steps_call = kng_watchdog_tune_steps(&wd, dyn_steps_call, slice_ms, 4u, 256u);
            if (enforce_duty) {
                double rest_ms = kng_watchdog_rest_ms(&wd, slice_ms);
                if (rest_ms >= 1.0 && !glv6_stop_requested() &&
                    !ctx->solved.load(std::memory_order_relaxed)) {
                    kng_sleep_ms((uint32_t)(rest_ms + 0.5));
                }
            }
        }

        if (!cfg->quiet) {
            double now_ms = glv6_cuda_now_ms();
            double log_iv = first_log_done ? 15000.0 : 3000.0;
            if (now_ms - last_log_ms >= log_iv) {
                first_log_done = true;
                double win_mops = (double)(gpu_steps - last_log_steps) / ((now_ms - last_log_ms) * 1000.0);
                if (use_wd && wd.last_telemetry.nvml_ok) {
                    printf("[glv6:gpu%d] %.2f Mops/s | slice=%.1fms (steps=%u) | duty=%.0f%% | temp=%dC fan=%d%% pwr=%.1fW | steps=%" PRIu64 " | dps=%" PRIu64 "\n",
                           dev_id, win_mops, slice_ms, steps_now,
                           enforce_duty ? (wd.current_duty * 100.0) : 100.0,
                           wd.last_telemetry.temp_c, wd.last_telemetry.fan_pct,
                           (double)wd.last_telemetry.power_mw / 1000.0,
                           gpu_steps, ctx->total_dps.load(std::memory_order_relaxed));
                } else {
                    printf("[glv6:gpu%d] %.2f Mops/s | slice=%.1fms (steps=%u) | steps=%" PRIu64 " | dps=%" PRIu64 "\n",
                           dev_id, win_mops, slice_ms, steps_now,
                           gpu_steps, ctx->total_dps.load(std::memory_order_relaxed));
                }
                fflush(stdout);
                last_log_ms    = now_ms;
                last_log_steps = gpu_steps;
            }
        }
    }

    warg->steps_done = gpu_steps;
    warg->walk_ms    = glv6_cuda_now_ms() - walk_t0;
    warg->ok         = true;

cleanup:
    if (use_wd) kng_watchdog_shutdown(&wd);
    if (d_win_g)        cudaFree(d_win_g);
    if (d_win_q)        cudaFree(d_win_q);
    if (d_walkers_u4)   cudaFree(d_walkers_u4);
    if (d_hist_tags)    cudaFree(d_hist_tags);
    if (d_hist_meta)    cudaFree(d_hist_meta);
    if (d_spawn_steps)  cudaFree(d_spawn_steps);
    if (d_dp_ring)      cudaFree(d_dp_ring);
    if (h_dp_buf)       cudaFreeHost(h_dp_buf);
    if (d_respawn_cnt)  cudaFree(d_respawn_cnt);
    if (d_respawn_ids)  cudaFree(d_respawn_ids);
    if (h_respawn_ids)  cudaFreeHost(h_respawn_ids);
    if (d_spawn_items)  cudaFree(d_spawn_items);
    if (h_spawn_items)  cudaFreeHost(h_spawn_items);
    if (d_stop_flag)     cudaFree(d_stop_flag);
    if (d_steps_total)   cudaFree(d_steps_total);
    if (d_l2_tags)       cudaFree(d_l2_tags);
    if (d_l2_cnt)        cudaFree(d_l2_cnt);
    if (d_l2_xmin)       cudaFree(d_l2_xmin);
    if (d_l2_recs)       cudaFree(d_l2_recs);
    if (d_batch_xmin)    cudaFree(d_batch_xmin);
    if (d_batch_bkt)     cudaFree(d_batch_bkt);
    if (d_batch_tag)     cudaFree(d_batch_tag);
    if (d_batch_prev)    cudaFree(d_batch_prev);
    if (d_batch_slot)    cudaFree(d_batch_slot);
    if (d_host_ring)     cudaFree(d_host_ring);
    if (d_l2_ctrl)       cudaFree(d_l2_ctrl);
    if (h_l2_ctrl)       cudaFreeHost(h_l2_ctrl);
}

static void glv6_persist_found_key_cuda(const char *path, const glv6_result_t *res) {
    const char *fpath = (path && path[0]) ? path : "FOUND_GLV6_KEY.txt";
    char rec[512];
    int rn = snprintf(rec, sizeof(rec),
                      "=== BTCROO COVARIANT GLV-6 HIT (ts=%lld) ===\n"
                      "Backend    : %s\n"
                      "Address    : %s\n"
                      "PrivateKey : 0x%s\n"
                      "WIF (comp) : %s\n\n",
                      (long long)time(nullptr), res->backend_name,
                      res->p2pkh_address, res->privkey_hex, res->wif);
    if (rn <= 0) return;
#if !defined(_WIN32)
    int fd = open(fpath, O_WRONLY | O_CREAT | O_APPEND, 0600);
    if (fd >= 0) {
        (void)fchmod(fd, 0600);
        size_t off = 0u, len = (size_t)rn;
        while (off < len) {
            ssize_t wr = write(fd, rec + off, len - off);
            if (wr <= 0) break;
            off += (size_t)wr;
        }
        (void)fsync(fd);
        (void)close(fd);
    }
#else
    FILE *fp = fopen(fpath, "ab");
    if (fp) {
        (void)fwrite(rec, 1u, (size_t)rn, fp);
        (void)fflush(fp);
        (void)fclose(fp);
    }
#endif
}

extern "C" int glv6_cuda_device_count(void) {
    int cnt = 0;
    if (cudaGetDeviceCount(&cnt) != cudaSuccess) return 0;
    return cnt;
}

extern "C" bool glv6_solve_cuda(const glv6_config_t *cfg, glv6_result_t *out) {
    if (!cfg || !out) return false;
    memset(out, 0, sizeof(*out));

    if (cfg->eisenstein_bits != 0u &&
        (cfg->eisenstein_bits < 16u || cfg->eisenstein_bits > 64u)) {
        snprintf(out->error_msg, sizeof(out->error_msg),
                 "invalid eisenstein_bits=%u (expected 0 or 16..64)", cfg->eisenstein_bits);
        return false;
    }

    int dev_cnt = glv6_cuda_device_count();
    if (dev_cnt <= 0) {
        snprintf(out->error_msg, sizeof(out->error_msg), "no CUDA-capable GPU detected");
        return false;
    }

    int sel_devs[GLV6_CUDA_MAX_GPUS];
    int n_sel = glv6_resolve_cuda_devices(cfg, dev_cnt, sel_devs, out->error_msg, sizeof(out->error_msg));
    if (n_sel <= 0) return false;

    Glv6SharedCtx ctx;
    ctx.cfg = cfg;

    if (cfg->target_pubkey_hex[0]) {
        if (!glv6_parse_pubkey_strict(&ctx.target_Q, cfg->target_pubkey_hex)) {
            snprintf(out->error_msg, sizeof(out->error_msg),
                     "invalid or twist/off-curve secp256k1 public key");
            return false;
        }
    } else if (glv6_is_on_secp256k1(&cfg->target_pubkey)) {
        ctx.target_Q = cfg->target_pubkey;
    } else if (cfg->bench_only) {
        kng_secp_gen_g(&ctx.target_Q);
    } else {
        snprintf(out->error_msg, sizeof(out->error_msg),
                 "invalid or twist/off-curve target public key");
        return false;
    }

    ctx.base_seed = (cfg->seed != 0ULL) ? cfg->seed : glv6_host_csprng64();

    std::vector<Glv6GpuWorkerArg> wargs((size_t)n_sel);
    uint32_t total_walkers = 0u;
    for (int g = 0; g < n_sel; ++g) {
        cudaDeviceProp prop;
        if (cudaGetDeviceProperties(&prop, sel_devs[g]) != cudaSuccess) {
            snprintf(out->error_msg, sizeof(out->error_msg),
                     "cudaGetDeviceProperties failed for GPU #%d", sel_devs[g]);
            return false;
        }
        uint32_t nb = glv6_pick_gpu_blocks(cfg, &prop, n_sel);
        const char *l2_env = getenv("BTCROO_GLV6_L2_FILTER");
        bool allow_l2 = (n_sel == 1 && !cfg->bench_only && !(l2_env && l2_env[0] == '0' && l2_env[1] == '\0'));
        wargs[g].shared        = &ctx;
        wargs[g].dev_id        = sel_devs[g];
        wargs[g].n_blocks      = nb;
        wargs[g].global_offset = total_walkers;
        wargs[g].steps_done    = 0ULL;
        wargs[g].walk_ms       = 0.0;
        wargs[g].use_l2_filter = allow_l2;
        wargs[g].ok            = false;
        wargs[g].error_msg[0]  = '\0';
        snprintf(wargs[g].gpu_name, sizeof(wargs[g].gpu_name), "%.63s", prop.name);
        wargs[g].sm_major = prop.major;
        wargs[g].sm_minor = prop.minor;
        wargs[g].sm_count = prop.multiProcessorCount;
        total_walkers += nb * GLV6_CUDA_DEF_THR;
    }

    if (!glv6_build_jump_table(&ctx.jtbl, &ctx.target_Q, cfg->eisenstein_bits,
                               total_walkers, ctx.base_seed)) {
        snprintf(out->error_msg, sizeof(out->error_msg), "failed to build GLV-6 jump table");
        return false;
    }

    /* Auto-calibrate DP threshold & Eisenstein max_trail */
    if (cfg->dp_bits > 0u) {
        ctx.dp_bits = (cfg->dp_bits > 28u) ? 28u : cfg->dp_bits;
    } else if (cfg->eisenstein_bits > 0u) {
        uint64_t r_approx = glv6_eisenstein_radius_u64(cfg->eisenstein_bits);
        uint64_t budget = r_approx / 16ULL;
        uint32_t b = 2u;
        while (b < 16u && ((uint64_t)total_walkers * (1ULL << (b + 1u))) <= budget) {
            ++b;
        }
        ctx.dp_bits = b;
    } else {
        ctx.dp_bits = 16u;
    }

    if (cfg->eisenstein_bits > 0u) {
        uint64_t r_approx = glv6_eisenstein_radius_u64(cfg->eisenstein_bits);
        uint64_t mt = (6ULL * r_approx) / ((total_walkers > 0u) ? (uint64_t)total_walkers : 1ULL);
        if (mt < 64ULL) mt = 64ULL;
        if (mt > 0xFFFFFFFFULL) mt = 0xFFFFFFFFULL;
        ctx.max_trail = (uint32_t)mt;
    } else {
        ctx.max_trail = 0u;
    }

    if (!cfg->bench_only && !glv6_dp_table_init(&ctx)) {
        glv6_dp_table_free(&ctx);
        snprintf(out->error_msg, sizeof(out->error_msg), "out of memory allocating host DP table");
        return false;
    }

    double t_start_ms = glv6_cuda_now_ms();
    ctx.walk_start_ms = t_start_ms;
    ctx.deadline_ms   = (cfg->duration_sec > 0.0) ? (t_start_ms + cfg->duration_sec * 1000.0) : 0.0;

    if (n_sel == 1) {
        glv6_cuda_worker(&wargs[0]);
    } else {
        std::vector<std::thread> threads;
        threads.reserve((size_t)n_sel);
        for (int g = 0; g < n_sel; ++g) {
            threads.emplace_back(glv6_cuda_worker, &wargs[g]);
        }
        for (int g = 0; g < n_sel; ++g) {
            threads[g].join();
        }
    }

    double wall_ms = glv6_cuda_now_ms() - t_start_ms;
    double max_worker_ms = 0.0;
    for (int g = 0; g < n_sel; ++g) {
        if (!wargs[g].ok && out->error_msg[0] == '\0') {
            snprintf(out->error_msg, sizeof(out->error_msg), "%s", wargs[g].error_msg);
        }
        if (wargs[g].walk_ms > max_worker_ms) max_worker_ms = wargs[g].walk_ms;
    }

    if (!cfg->bench_only) {
        glv6_dp_table_free(&ctx);
    }

    if (out->error_msg[0] != '\0') {
        return false;
    }

    if (n_sel == 1) {
        snprintf(out->backend_name, sizeof(out->backend_name),
                 "CUDA GLV-6 GPU #%d (%.42s, sm_%d%d, %d SMs)",
                 wargs[0].dev_id, wargs[0].gpu_name,
                 wargs[0].sm_major, wargs[0].sm_minor, wargs[0].sm_count);
    } else {
        size_t pos = (size_t)snprintf(out->backend_name, sizeof(out->backend_name),
                                      "CUDA GLV-6 Multi-GPU (%d GPUs: ", n_sel);
        for (int g = 0; g < n_sel && pos + 8u < sizeof(out->backend_name); ++g) {
            pos += (size_t)snprintf(out->backend_name + pos, sizeof(out->backend_name) - pos,
                                    "%s#%d %.24s", (g > 0) ? " + " : "",
                                    wargs[g].dev_id, wargs[g].gpu_name);
        }
        if (pos + 2u < sizeof(out->backend_name)) {
            snprintf(out->backend_name + pos, sizeof(out->backend_name) - pos, ")");
        }
    }

    double report_ms   = (max_worker_ms > 0.0) ? max_worker_ms : wall_ms;
    out->steps_done    = ctx.total_steps.load(std::memory_order_relaxed);
    out->dps_stored    = ctx.total_dps.load(std::memory_order_relaxed);
    out->elapsed_ms    = report_ms;
    out->mops_per_sec  = (report_ms > 0.0) ? ((double)out->steps_done / (report_ms * 1000.0)) : 0.0;
    out->meq_per_step  = 6.50; /* 0.50 M argmin + 3.20 M SafeGCD30 block batch-inv + 2.80 M affine chord */
    out->found         = ctx.solved.load(std::memory_order_acquire);
    out->interrupted   = glv6_stop_requested() && !out->found;

    if (out->found) {
        out->privkey = ctx.found_privkey;
        glv6_fe_to_fixed64_hex(out->privkey_hex, &out->privkey);
        p71_privkey_to_wif(out->wif, &out->privkey);
        uint8_t h160[20];
        p71_pubkey_to_hash160(h160, &ctx.target_Q);
        p71_encode_p2pkh_address(out->p2pkh_address, h160);
        if (!cfg->quiet) {
            glv6_persist_found_key_cuda(cfg->found_path, out);
        }
    }

    return true;
}
