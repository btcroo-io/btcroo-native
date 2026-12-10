#include "p71_engine.h"

#include <cuda_runtime.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* ============================================================================
 * BTCroo Puzzle #71 CUDA Backend (sm_75..sm_120)
 *
 * Optimizations integrated from BTCroo v0.3.4 + Autoresearch:
 *   1. Scoped-PTX 8x32 secp256k1 arithmetic (ZERO "=&r" constraints):
 *        - Turing+ Row-Pair Even/Odd IMAD.WIDE fe_mul_eo_sm75
 *        - 36-mul symmetric fe_sqr_tpl + IMAD.WIDE Solinas 512->256 reduction
 *        - Cold-borrow fe_sub_opt + 1-inst fast-path fe_norm_inplace
 *   2. Symmetric P +- G_j Fan-Out (M = 512 -> 1,025 keys/batch/thread, 3.5M + 1S):
 *        - G_1..G_512 stored in 32 KiB uniform-broadcast __shared__ mem
 *          (P - G_j uses L = (Gy + py)*inv_j = -lambda_m to eliminate neg_Gy table)
 *        - Direct parallel SIMT Montgomery inversion (all 32 lanes invert simultaneously,
 *          1 fe_inv per 1,025 keys, 0 register spills, 110 regs/thread on sm_89)
 *        - Recomputes dx = s_Gx[j] - px on backward sweep to halve local-mem traffic
 *        - Fast GPU Jacobian anchor initializer (k_p71_init_anchors, <0.5 ms)
 *   3. Register-resident specialized 33-byte SHA-256 (W[9..14]=0, W[15]=264,
 *      __funnelshift_r rotates) + specialized 32-byte RIPEMD-160 (X[9..13,15]=0,
 *      32-bit w0 fast-reject deferring left round 79 and right rounds 78-79).
 * ============================================================================ */

#ifndef P71_CUDA_M
#define P71_CUDA_M          512u
#endif
#define P71_CUDA_BATCH_KEYS (2u * P71_CUDA_M + 1u)
#ifndef P71_CUDA_DEF_THR
#define P71_CUDA_DEF_THR    256u
#endif
#ifndef P71_CUDA_STEPS_CALL
#define P71_CUDA_STEPS_CALL 4u                     /* 4 * 1,025 = 4,100 keys/thread/launch */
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

struct P71FoundBuf {
    uint32_t found;
    uint32_t key_d[8];
};

__constant__ uint32_t c_target_w[5];
__constant__ P71Fe256 c_Gx[P71_CUDA_M];
__constant__ P71Fe256 c_Gy[P71_CUDA_M];
__constant__ P71Fe256 c_step_x;
__constant__ P71Fe256 c_step_y;
__constant__ P71Fe256 c_p0_x;
__constant__ P71Fe256 c_p0_y;
__constant__ uint32_t c_k0[8];
__constant__ P71Fe256 c_lane_pow_x[P71_LANE_POW_BITS];
__constant__ P71Fe256 c_lane_pow_y[P71_LANE_POW_BITS];

__constant__ uint32_t c_sha256_k[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u,
    0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
    0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
    0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
    0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
    0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u,
    0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u,
    0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
    0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
};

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
}

template <int DO_NORM>
__device__ __forceinline__ P71Fe256 p71_fe_reduce_512(
    uint32_t t0, uint32_t t1, uint32_t t2, uint32_t t3,
    uint32_t t4, uint32_t t5, uint32_t t6, uint32_t t7,
    uint32_t t8, uint32_t t9, uint32_t t10, uint32_t t11,
    uint32_t t12, uint32_t t13, uint32_t t14, uint32_t t15
) {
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
}

#define P71_RP_M0(dst, x, y)     "mul.wide.u32 " dst ", " x ", " y ";\n\t"
#define P71_RP_MACC(dst, x, y)   "mul.wide.u32 _p, " x ", " y ";\n\tadd.cc.u64 " dst ", " dst ", _p;\n\t"
#define P71_RP_MACCC(dst, x, y)  "mul.wide.u32 _p, " x ", " y ";\n\taddc.cc.u64 " dst ", " dst ", _p;\n\t"
#define P71_RP_MACEND(dst, x, y) "mul.wide.u32 _p, " x ", " y ";\n\taddc.u64 " dst ", " dst ", _p;\n\t"
#define P71_RP_MCINIT(dst, x, y) "mul.wide.u32 _p, " x ", " y ";\n\taddc.u64 " dst ", _p, 0;\n\t"

template <int DO_NORM>
__device__ __forceinline__ P71Fe256 p71_fe_mul_tpl(const P71Fe256 &a, const P71Fe256 &b) {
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
}

template <int DO_NORM>
__device__ __forceinline__ P71Fe256 p71_fe_sqr_tpl(const P71Fe256 &a) {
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

__device__ __forceinline__ void dev_sha256_pub33_to_le8(
    uint32_t out_le[8],
    const P71Fe256 &x,
    uint32_t y_odd
) {
    uint32_t w[16];
    const uint32_t x0 = x.d[7], x1 = x.d[6], x2 = x.d[5], x3 = x.d[4];
    const uint32_t x4 = x.d[3], x5 = x.d[2], x6 = x.d[1], x7 = x.d[0];
    w[0] = ((0x02u | (y_odd & 1u)) << 24) | (x0 >> 8);
    w[1] = (x0 << 24) | (x1 >> 8);
    w[2] = (x1 << 24) | (x2 >> 8);
    w[3] = (x2 << 24) | (x3 >> 8);
    w[4] = (x3 << 24) | (x4 >> 8);
    w[5] = (x4 << 24) | (x5 >> 8);
    w[6] = (x5 << 24) | (x6 >> 8);
    w[7] = (x6 << 24) | (x7 >> 8);
    w[8] = (x7 << 24) | 0x00800000u;
    w[9] = 0u; w[10] = 0u; w[11] = 0u; w[12] = 0u; w[13] = 0u; w[14] = 0u;
    w[15] = 0x00000108u;

    uint32_t a = 0x6a09e667u, b = 0xbb67ae85u, c = 0x3c6ef372u, d = 0xa54ff53au;
    uint32_t e = 0x510e527fu, f = 0x9b05688cu, g = 0x1f83d9abu, h = 0x5be0cd19u;

    #pragma unroll
    for (int i = 0; i < 64; ++i) {
        uint32_t wi;
        if (i < 16) {
            wi = w[i];
        } else {
            uint32_t w15 = w[(i - 15) & 15];
            uint32_t w2v = w[(i - 2)  & 15];
            uint32_t s0  = dev_rotr32(w15, 7u) ^ dev_rotr32(w15, 18u) ^ (w15 >> 3);
            uint32_t s1  = dev_rotr32(w2v, 17u) ^ dev_rotr32(w2v, 19u) ^ (w2v >> 10);
            wi = w[i & 15] + s0 + w[(i - 7) & 15] + s1;
            w[i & 15] = wi;
        }
        uint32_t S1  = dev_rotr32(e, 6u) ^ dev_rotr32(e, 11u) ^ dev_rotr32(e, 25u);
        uint32_t ch  = (e & f) ^ ((~e) & g);
        uint32_t t1  = h + S1 + ch + c_sha256_k[i] + wi;
        uint32_t S0  = dev_rotr32(a, 2u) ^ dev_rotr32(a, 13u) ^ dev_rotr32(a, 22u);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t t2  = S0 + maj;
        h = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }

    out_le[0] = dev_bswap32(0x6a09e667u + a);
    out_le[1] = dev_bswap32(0xbb67ae85u + b);
    out_le[2] = dev_bswap32(0x3c6ef372u + c);
    out_le[3] = dev_bswap32(0xa54ff53au + d);
    out_le[4] = dev_bswap32(0x510e527fu + e);
    out_le[5] = dev_bswap32(0x9b05688cu + f);
    out_le[6] = dev_bswap32(0x1f83d9abu + g);
    out_le[7] = dev_bswap32(0x5be0cd19u + h);
}

#define DEV_RMD_F0(x,y,z) ((x) ^ (y) ^ (z))
#define DEV_RMD_F1(x,y,z) (((x) & (y)) | ((~(x)) & (z)))
#define DEV_RMD_F2(x,y,z) (((x) | (~(y))) ^ (z))
#define DEV_RMD_F3(x,y,z) (((x) & (z)) | ((y) & (~(z))))
#define DEV_RMD_F4(x,y,z) ((x) ^ ((y) | (~(z))))

#define DEV_RMD_R(F, a, b, c, d, e, xval, k, s) do { \
    uint32_t _t = dev_rotl32((a) + F((b),(c),(d)) + (xval) + (k), (s)) + (e); \
    (a) = (e); (e) = (d); (d) = dev_rotl32((c), 10u); (c) = (b); (b) = _t; \
} while (0)

__device__ __forceinline__ bool dev_ripemd160_match_le8(const uint32_t x[8]) {
    uint32_t al = 0x67452301u, bl = 0xefcdab89u, cl = 0x98badcfeu, dl = 0x10325476u, el = 0xc3d2e1f0u;
    uint32_t ar = 0x67452301u, br = 0xefcdab89u, cr = 0x98badcfeu, dr = 0x10325476u, er = 0xc3d2e1f0u;

    /* Left line */
    DEV_RMD_R(DEV_RMD_F0, al, bl, cl, dl, el, x[0], 0u, 11u);
    DEV_RMD_R(DEV_RMD_F0, al, bl, cl, dl, el, x[1], 0u, 14u);
    DEV_RMD_R(DEV_RMD_F0, al, bl, cl, dl, el, x[2], 0u, 15u);
    DEV_RMD_R(DEV_RMD_F0, al, bl, cl, dl, el, x[3], 0u, 12u);
    DEV_RMD_R(DEV_RMD_F0, al, bl, cl, dl, el, x[4], 0u,  5u);
    DEV_RMD_R(DEV_RMD_F0, al, bl, cl, dl, el, x[5], 0u,  8u);
    DEV_RMD_R(DEV_RMD_F0, al, bl, cl, dl, el, x[6], 0u,  7u);
    DEV_RMD_R(DEV_RMD_F0, al, bl, cl, dl, el, x[7], 0u,  9u);
    DEV_RMD_R(DEV_RMD_F0, al, bl, cl, dl, el, 0x80u, 0u, 11u);
    DEV_RMD_R(DEV_RMD_F0, al, bl, cl, dl, el, 0u,    0u, 13u);
    DEV_RMD_R(DEV_RMD_F0, al, bl, cl, dl, el, 0u,    0u, 14u);
    DEV_RMD_R(DEV_RMD_F0, al, bl, cl, dl, el, 0u,    0u, 15u);
    DEV_RMD_R(DEV_RMD_F0, al, bl, cl, dl, el, 0u,    0u,  6u);
    DEV_RMD_R(DEV_RMD_F0, al, bl, cl, dl, el, 0u,    0u,  7u);
    DEV_RMD_R(DEV_RMD_F0, al, bl, cl, dl, el, 256u,  0u,  9u);
    DEV_RMD_R(DEV_RMD_F0, al, bl, cl, dl, el, 0u,    0u,  8u);

    DEV_RMD_R(DEV_RMD_F1, al, bl, cl, dl, el, x[7], 0x5a827999u,  7u);
    DEV_RMD_R(DEV_RMD_F1, al, bl, cl, dl, el, x[4], 0x5a827999u,  6u);
    DEV_RMD_R(DEV_RMD_F1, al, bl, cl, dl, el, 0u,   0x5a827999u,  8u);
    DEV_RMD_R(DEV_RMD_F1, al, bl, cl, dl, el, x[1], 0x5a827999u, 13u);
    DEV_RMD_R(DEV_RMD_F1, al, bl, cl, dl, el, 0u,   0x5a827999u, 11u);
    DEV_RMD_R(DEV_RMD_F1, al, bl, cl, dl, el, x[6], 0x5a827999u,  9u);
    DEV_RMD_R(DEV_RMD_F1, al, bl, cl, dl, el, 0u,   0x5a827999u,  7u);
    DEV_RMD_R(DEV_RMD_F1, al, bl, cl, dl, el, x[3], 0x5a827999u, 15u);
    DEV_RMD_R(DEV_RMD_F1, al, bl, cl, dl, el, 0u,   0x5a827999u,  7u);
    DEV_RMD_R(DEV_RMD_F1, al, bl, cl, dl, el, x[0], 0x5a827999u, 12u);
    DEV_RMD_R(DEV_RMD_F1, al, bl, cl, dl, el, 0u,   0x5a827999u, 15u);
    DEV_RMD_R(DEV_RMD_F1, al, bl, cl, dl, el, x[5], 0x5a827999u,  9u);
    DEV_RMD_R(DEV_RMD_F1, al, bl, cl, dl, el, x[2], 0x5a827999u, 11u);
    DEV_RMD_R(DEV_RMD_F1, al, bl, cl, dl, el, 256u, 0x5a827999u,  7u);
    DEV_RMD_R(DEV_RMD_F1, al, bl, cl, dl, el, 0u,   0x5a827999u, 13u);
    DEV_RMD_R(DEV_RMD_F1, al, bl, cl, dl, el, 0x80u,0x5a827999u, 12u);

    DEV_RMD_R(DEV_RMD_F2, al, bl, cl, dl, el, x[3], 0x6ed9eba1u, 11u);
    DEV_RMD_R(DEV_RMD_F2, al, bl, cl, dl, el, 0u,   0x6ed9eba1u, 13u);
    DEV_RMD_R(DEV_RMD_F2, al, bl, cl, dl, el, 256u, 0x6ed9eba1u,  6u);
    DEV_RMD_R(DEV_RMD_F2, al, bl, cl, dl, el, x[4], 0x6ed9eba1u,  7u);
    DEV_RMD_R(DEV_RMD_F2, al, bl, cl, dl, el, 0u,   0x6ed9eba1u, 14u);
    DEV_RMD_R(DEV_RMD_F2, al, bl, cl, dl, el, 0u,   0x6ed9eba1u,  9u);
    DEV_RMD_R(DEV_RMD_F2, al, bl, cl, dl, el, 0x80u,0x6ed9eba1u, 13u);
    DEV_RMD_R(DEV_RMD_F2, al, bl, cl, dl, el, x[1], 0x6ed9eba1u, 15u);
    DEV_RMD_R(DEV_RMD_F2, al, bl, cl, dl, el, x[2], 0x6ed9eba1u, 14u);
    DEV_RMD_R(DEV_RMD_F2, al, bl, cl, dl, el, x[7], 0x6ed9eba1u,  8u);
    DEV_RMD_R(DEV_RMD_F2, al, bl, cl, dl, el, x[0], 0x6ed9eba1u, 13u);
    DEV_RMD_R(DEV_RMD_F2, al, bl, cl, dl, el, x[6], 0x6ed9eba1u,  6u);
    DEV_RMD_R(DEV_RMD_F2, al, bl, cl, dl, el, 0u,   0x6ed9eba1u,  5u);
    DEV_RMD_R(DEV_RMD_F2, al, bl, cl, dl, el, 0u,   0x6ed9eba1u, 12u);
    DEV_RMD_R(DEV_RMD_F2, al, bl, cl, dl, el, x[5], 0x6ed9eba1u,  7u);
    DEV_RMD_R(DEV_RMD_F2, al, bl, cl, dl, el, 0u,   0x6ed9eba1u,  5u);

    DEV_RMD_R(DEV_RMD_F3, al, bl, cl, dl, el, x[1], 0x8f1bbcdcu, 11u);
    DEV_RMD_R(DEV_RMD_F3, al, bl, cl, dl, el, 0u,   0x8f1bbcdcu, 12u);
    DEV_RMD_R(DEV_RMD_F3, al, bl, cl, dl, el, 0u,   0x8f1bbcdcu, 14u);
    DEV_RMD_R(DEV_RMD_F3, al, bl, cl, dl, el, 0u,   0x8f1bbcdcu, 15u);
    DEV_RMD_R(DEV_RMD_F3, al, bl, cl, dl, el, x[0], 0x8f1bbcdcu, 14u);
    DEV_RMD_R(DEV_RMD_F3, al, bl, cl, dl, el, 0x80u,0x8f1bbcdcu, 15u);
    DEV_RMD_R(DEV_RMD_F3, al, bl, cl, dl, el, 0u,   0x8f1bbcdcu,  9u);
    DEV_RMD_R(DEV_RMD_F3, al, bl, cl, dl, el, x[4], 0x8f1bbcdcu,  8u);
    DEV_RMD_R(DEV_RMD_F3, al, bl, cl, dl, el, 0u,   0x8f1bbcdcu,  9u);
    DEV_RMD_R(DEV_RMD_F3, al, bl, cl, dl, el, x[3], 0x8f1bbcdcu, 14u);
    DEV_RMD_R(DEV_RMD_F3, al, bl, cl, dl, el, x[7], 0x8f1bbcdcu,  5u);
    DEV_RMD_R(DEV_RMD_F3, al, bl, cl, dl, el, 0u,   0x8f1bbcdcu,  6u);
    DEV_RMD_R(DEV_RMD_F3, al, bl, cl, dl, el, 256u, 0x8f1bbcdcu,  8u);
    DEV_RMD_R(DEV_RMD_F3, al, bl, cl, dl, el, x[5], 0x8f1bbcdcu,  6u);
    DEV_RMD_R(DEV_RMD_F3, al, bl, cl, dl, el, x[6], 0x8f1bbcdcu,  5u);
    DEV_RMD_R(DEV_RMD_F3, al, bl, cl, dl, el, x[2], 0x8f1bbcdcu, 12u);

    DEV_RMD_R(DEV_RMD_F4, al, bl, cl, dl, el, x[4], 0xa953fd4eu,  9u);
    DEV_RMD_R(DEV_RMD_F4, al, bl, cl, dl, el, x[0], 0xa953fd4eu, 15u);
    DEV_RMD_R(DEV_RMD_F4, al, bl, cl, dl, el, x[5], 0xa953fd4eu,  5u);
    DEV_RMD_R(DEV_RMD_F4, al, bl, cl, dl, el, 0u,   0xa953fd4eu, 11u);
    DEV_RMD_R(DEV_RMD_F4, al, bl, cl, dl, el, x[7], 0xa953fd4eu,  6u);
    DEV_RMD_R(DEV_RMD_F4, al, bl, cl, dl, el, 0u,   0xa953fd4eu,  8u);
    DEV_RMD_R(DEV_RMD_F4, al, bl, cl, dl, el, x[2], 0xa953fd4eu, 13u);
    DEV_RMD_R(DEV_RMD_F4, al, bl, cl, dl, el, 0u,   0xa953fd4eu, 12u);
    DEV_RMD_R(DEV_RMD_F4, al, bl, cl, dl, el, 256u, 0xa953fd4eu,  5u);
    DEV_RMD_R(DEV_RMD_F4, al, bl, cl, dl, el, x[1], 0xa953fd4eu, 12u);
    DEV_RMD_R(DEV_RMD_F4, al, bl, cl, dl, el, x[3], 0xa953fd4eu, 13u);
    DEV_RMD_R(DEV_RMD_F4, al, bl, cl, dl, el, 0x80u,0xa953fd4eu, 14u);
    DEV_RMD_R(DEV_RMD_F4, al, bl, cl, dl, el, 0u,   0xa953fd4eu, 11u);
    DEV_RMD_R(DEV_RMD_F4, al, bl, cl, dl, el, x[6], 0xa953fd4eu,  8u);
    DEV_RMD_R(DEV_RMD_F4, al, bl, cl, dl, el, 0u,   0xa953fd4eu,  5u);
    /* Defer left round 79 until after w0 fast-reject (final cl == bl here) */

    /* Right line */
    DEV_RMD_R(DEV_RMD_F4, ar, br, cr, dr, er, x[5], 0x50a28be6u,  8u);
    DEV_RMD_R(DEV_RMD_F4, ar, br, cr, dr, er, 256u, 0x50a28be6u,  9u);
    DEV_RMD_R(DEV_RMD_F4, ar, br, cr, dr, er, x[7], 0x50a28be6u,  9u);
    DEV_RMD_R(DEV_RMD_F4, ar, br, cr, dr, er, x[0], 0x50a28be6u, 11u);
    DEV_RMD_R(DEV_RMD_F4, ar, br, cr, dr, er, 0u,   0x50a28be6u, 13u);
    DEV_RMD_R(DEV_RMD_F4, ar, br, cr, dr, er, x[2], 0x50a28be6u, 15u);
    DEV_RMD_R(DEV_RMD_F4, ar, br, cr, dr, er, 0u,   0x50a28be6u, 15u);
    DEV_RMD_R(DEV_RMD_F4, ar, br, cr, dr, er, x[4], 0x50a28be6u,  5u);
    DEV_RMD_R(DEV_RMD_F4, ar, br, cr, dr, er, 0u,   0x50a28be6u,  7u);
    DEV_RMD_R(DEV_RMD_F4, ar, br, cr, dr, er, x[6], 0x50a28be6u,  7u);
    DEV_RMD_R(DEV_RMD_F4, ar, br, cr, dr, er, 0u,   0x50a28be6u,  8u);
    DEV_RMD_R(DEV_RMD_F4, ar, br, cr, dr, er, 0x80u,0x50a28be6u, 11u);
    DEV_RMD_R(DEV_RMD_F4, ar, br, cr, dr, er, x[1], 0x50a28be6u, 14u);
    DEV_RMD_R(DEV_RMD_F4, ar, br, cr, dr, er, 0u,   0x50a28be6u, 14u);
    DEV_RMD_R(DEV_RMD_F4, ar, br, cr, dr, er, x[3], 0x50a28be6u, 12u);
    DEV_RMD_R(DEV_RMD_F4, ar, br, cr, dr, er, 0u,   0x50a28be6u,  6u);

    DEV_RMD_R(DEV_RMD_F3, ar, br, cr, dr, er, x[6], 0x5c4dd124u,  9u);
    DEV_RMD_R(DEV_RMD_F3, ar, br, cr, dr, er, 0u,   0x5c4dd124u, 13u);
    DEV_RMD_R(DEV_RMD_F3, ar, br, cr, dr, er, x[3], 0x5c4dd124u, 15u);
    DEV_RMD_R(DEV_RMD_F3, ar, br, cr, dr, er, x[7], 0x5c4dd124u,  7u);
    DEV_RMD_R(DEV_RMD_F3, ar, br, cr, dr, er, x[0], 0x5c4dd124u, 12u);
    DEV_RMD_R(DEV_RMD_F3, ar, br, cr, dr, er, 0u,   0x5c4dd124u,  8u);
    DEV_RMD_R(DEV_RMD_F3, ar, br, cr, dr, er, x[5], 0x5c4dd124u,  9u);
    DEV_RMD_R(DEV_RMD_F3, ar, br, cr, dr, er, 0u,   0x5c4dd124u, 11u);
    DEV_RMD_R(DEV_RMD_F3, ar, br, cr, dr, er, 256u, 0x5c4dd124u,  7u);
    DEV_RMD_R(DEV_RMD_F3, ar, br, cr, dr, er, 0u,   0x5c4dd124u,  7u);
    DEV_RMD_R(DEV_RMD_F3, ar, br, cr, dr, er, 0x80u,0x5c4dd124u, 12u);
    DEV_RMD_R(DEV_RMD_F3, ar, br, cr, dr, er, 0u,   0x5c4dd124u,  7u);
    DEV_RMD_R(DEV_RMD_F3, ar, br, cr, dr, er, x[4], 0x5c4dd124u,  6u);
    DEV_RMD_R(DEV_RMD_F3, ar, br, cr, dr, er, 0u,   0x5c4dd124u, 15u);
    DEV_RMD_R(DEV_RMD_F3, ar, br, cr, dr, er, x[1], 0x5c4dd124u, 13u);
    DEV_RMD_R(DEV_RMD_F3, ar, br, cr, dr, er, x[2], 0x5c4dd124u, 11u);

    DEV_RMD_R(DEV_RMD_F2, ar, br, cr, dr, er, 0u,   0x6d703ef3u,  9u);
    DEV_RMD_R(DEV_RMD_F2, ar, br, cr, dr, er, x[5], 0x6d703ef3u,  7u);
    DEV_RMD_R(DEV_RMD_F2, ar, br, cr, dr, er, x[1], 0x6d703ef3u, 15u);
    DEV_RMD_R(DEV_RMD_F2, ar, br, cr, dr, er, x[3], 0x6d703ef3u, 11u);
    DEV_RMD_R(DEV_RMD_F2, ar, br, cr, dr, er, x[7], 0x6d703ef3u,  8u);
    DEV_RMD_R(DEV_RMD_F2, ar, br, cr, dr, er, 256u, 0x6d703ef3u,  6u);
    DEV_RMD_R(DEV_RMD_F2, ar, br, cr, dr, er, x[6], 0x6d703ef3u,  6u);
    DEV_RMD_R(DEV_RMD_F2, ar, br, cr, dr, er, 0u,   0x6d703ef3u, 14u);
    DEV_RMD_R(DEV_RMD_F2, ar, br, cr, dr, er, 0u,   0x6d703ef3u, 12u);
    DEV_RMD_R(DEV_RMD_F2, ar, br, cr, dr, er, 0x80u,0x6d703ef3u, 13u);
    DEV_RMD_R(DEV_RMD_F2, ar, br, cr, dr, er, 0u,   0x6d703ef3u,  5u);
    DEV_RMD_R(DEV_RMD_F2, ar, br, cr, dr, er, x[2], 0x6d703ef3u, 14u);
    DEV_RMD_R(DEV_RMD_F2, ar, br, cr, dr, er, 0u,   0x6d703ef3u, 13u);
    DEV_RMD_R(DEV_RMD_F2, ar, br, cr, dr, er, x[0], 0x6d703ef3u, 13u);
    DEV_RMD_R(DEV_RMD_F2, ar, br, cr, dr, er, x[4], 0x6d703ef3u,  7u);
    DEV_RMD_R(DEV_RMD_F2, ar, br, cr, dr, er, 0u,   0x6d703ef3u,  5u);

    DEV_RMD_R(DEV_RMD_F1, ar, br, cr, dr, er, 0x80u,0x7a6d76e9u, 15u);
    DEV_RMD_R(DEV_RMD_F1, ar, br, cr, dr, er, x[6], 0x7a6d76e9u,  5u);
    DEV_RMD_R(DEV_RMD_F1, ar, br, cr, dr, er, x[4], 0x7a6d76e9u,  8u);
    DEV_RMD_R(DEV_RMD_F1, ar, br, cr, dr, er, x[1], 0x7a6d76e9u, 11u);
    DEV_RMD_R(DEV_RMD_F1, ar, br, cr, dr, er, x[3], 0x7a6d76e9u, 14u);
    DEV_RMD_R(DEV_RMD_F1, ar, br, cr, dr, er, 0u,   0x7a6d76e9u, 14u);
    DEV_RMD_R(DEV_RMD_F1, ar, br, cr, dr, er, 0u,   0x7a6d76e9u,  6u);
    DEV_RMD_R(DEV_RMD_F1, ar, br, cr, dr, er, x[0], 0x7a6d76e9u, 14u);
    DEV_RMD_R(DEV_RMD_F1, ar, br, cr, dr, er, x[5], 0x7a6d76e9u,  6u);
    DEV_RMD_R(DEV_RMD_F1, ar, br, cr, dr, er, 0u,   0x7a6d76e9u,  9u);
    DEV_RMD_R(DEV_RMD_F1, ar, br, cr, dr, er, x[2], 0x7a6d76e9u, 12u);
    DEV_RMD_R(DEV_RMD_F1, ar, br, cr, dr, er, 0u,   0x7a6d76e9u,  9u);
    DEV_RMD_R(DEV_RMD_F1, ar, br, cr, dr, er, 0u,   0x7a6d76e9u, 12u);
    DEV_RMD_R(DEV_RMD_F1, ar, br, cr, dr, er, x[7], 0x7a6d76e9u,  5u);
    DEV_RMD_R(DEV_RMD_F1, ar, br, cr, dr, er, 0u,   0x7a6d76e9u, 15u);
    DEV_RMD_R(DEV_RMD_F1, ar, br, cr, dr, er, 256u, 0x7a6d76e9u,  8u);

    DEV_RMD_R(DEV_RMD_F0, ar, br, cr, dr, er, 0u,   0u,  8u);
    DEV_RMD_R(DEV_RMD_F0, ar, br, cr, dr, er, 0u,   0u,  5u);
    DEV_RMD_R(DEV_RMD_F0, ar, br, cr, dr, er, 0u,   0u, 12u);
    DEV_RMD_R(DEV_RMD_F0, ar, br, cr, dr, er, x[4], 0u,  9u);
    DEV_RMD_R(DEV_RMD_F0, ar, br, cr, dr, er, x[1], 0u, 12u);
    DEV_RMD_R(DEV_RMD_F0, ar, br, cr, dr, er, x[5], 0u,  5u);
    DEV_RMD_R(DEV_RMD_F0, ar, br, cr, dr, er, 0x80u,0u, 14u);
    DEV_RMD_R(DEV_RMD_F0, ar, br, cr, dr, er, x[7], 0u,  6u);
    DEV_RMD_R(DEV_RMD_F0, ar, br, cr, dr, er, x[6], 0u,  8u);
    DEV_RMD_R(DEV_RMD_F0, ar, br, cr, dr, er, x[2], 0u, 13u);
    DEV_RMD_R(DEV_RMD_F0, ar, br, cr, dr, er, 0u,   0u,  6u);
    DEV_RMD_R(DEV_RMD_F0, ar, br, cr, dr, er, 256u, 0u,  5u);
    DEV_RMD_R(DEV_RMD_F0, ar, br, cr, dr, er, x[0], 0u, 15u);
    DEV_RMD_R(DEV_RMD_F0, ar, br, cr, dr, er, x[3], 0u, 13u);

    /* 32-bit w0 fast-reject before executing final 3 rounds (left 79, right 78 & 79) */
    if (__builtin_expect((0xefcdab89u + bl + dev_rotl32(br, 10u)) != c_target_w[0], 1)) {
        return false;
    }
    DEV_RMD_R(DEV_RMD_F4, al, bl, cl, dl, el, 0u,   0xa953fd4eu,  6u);
    DEV_RMD_R(DEV_RMD_F0, ar, br, cr, dr, er, 0u,   0u, 11u);
    DEV_RMD_R(DEV_RMD_F0, ar, br, cr, dr, er, 0u,   0u, 11u);

    return ((0x98badcfeu + dl + er) == c_target_w[1]) &&
           ((0x10325476u + el + ar) == c_target_w[2]) &&
           ((0xc3d2e1f0u + al + br) == c_target_w[3]) &&
           ((0x67452301u + bl + cr) == c_target_w[4]);
}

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

__global__ void k_p71_init_anchors(
    P71AffPt *d_anchors,
    uint32_t *d_center_keys,
    uint32_t  active_threads,
    uint64_t  lane_span
) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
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

    P71Fe256 zinv = p71_fe_inv(rz);
    P71Fe256 z2   = p71_fe_sqr_tpl<0>(zinv);
    P71Fe256 z3   = p71_fe_mul_tpl<0>(z2, zinv);
    P71Fe256 ax   = p71_fe_mul_tpl<1>(rx, z2);
    P71Fe256 ay   = p71_fe_mul_tpl<1>(ry, z3);

    d_anchors[tid].x   = ax;
    d_anchors[tid].y   = ay;
    d_anchors[tid].inf = 0u;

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

/* ==================== Main P2PKH Symmetric Fan-Out Kernel ==================== */

__global__ __launch_bounds__(P71_CUDA_DEF_THR, 2)
void k_p71_scan_fanout(
    P71AffPt    *d_anchors,
    uint32_t    *d_center_keys, /* 8 u32 words per thread */
    uint32_t     active_threads,
    uint32_t     steps_per_call,
    P71FoundBuf *d_found
) {
    __shared__ P71Fe256 s_Gx[P71_CUDA_M];
    __shared__ P71Fe256 s_Gy[P71_CUDA_M];
    for (uint32_t j = threadIdx.x; j < P71_CUDA_M; j += blockDim.x) {
        s_Gx[j] = c_Gx[j];
        s_Gy[j] = c_Gy[j];
    }
    __syncthreads();

    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= active_threads) return;

    P71Fe256 px = d_anchors[tid].x;
    P71Fe256 py = d_anchors[tid].y;
    P71Fe256 pref[P71_CUDA_M];
    uint32_t steps_done = 0u;

    for (uint32_t step = 0u; step < steps_per_call; ++step) {
        if (d_found->found != 0u) break;

        /* 1. Check center point P */
        {
            uint32_t sha_le[8];
            dev_sha256_pub33_to_le8(sha_le, px, py.d[0] & 1u);
            if (__builtin_expect(dev_ripemd160_match_le8(sha_le), 0)) {
                dev_report_hit_global(d_found, d_center_keys + tid * 8u,
                                      (int64_t)step * (int64_t)P71_CUDA_BATCH_KEYS);
            }
        }

        /* 2. Forward Montgomery prefix products: dx_step first, then j = 0..M-1.
         *    Putting dx_step at index 0 frees nx/ny (16 live regs) during the j loop
         *    and leaves inv_acc == inv_step at loop exit (saving 1 fe_mul/batch). */
        P71Fe256 acc = p71_fe_sub(c_step_x, px);
        #pragma unroll 4
        for (uint32_t j = 0u; j < P71_CUDA_M; ++j) {
            pref[j] = acc;
            P71Fe256 dx = p71_fe_sub(s_Gx[j], px);
            acc = p71_fe_mul_tpl<0>(acc, dx);
        }

        /* 3. Parallel per-lane SIMT inversion (all 32 lanes invert simultaneously ->
         *    0 shuffle/prefix-suffix overhead, 1 fe_inv per 2M+1 = 513 keys). */
        P71Fe256 inv_acc = p71_fe_inv(acc);

        /* 4. Backward sweep j = M-1..0: compute P + G_j and P - G_j and hash immediately */
        for (int j = (int)P71_CUDA_M - 1; j >= 0; --j) {
            P71Fe256 inv_j = p71_fe_mul_tpl<0>(inv_acc, pref[j]);
            P71Fe256 gx    = s_Gx[j];
            P71Fe256 gy    = s_Gy[j];
            inv_acc        = p71_fe_mul_tpl<0>(inv_acc, p71_fe_sub(gx, px));
            P71Fe256 s_sum = p71_fe_add(px, gx);

            /* P + G_j: lambda = (gy - py) * inv_j */
            {
                P71Fe256 lp = p71_fe_mul_tpl<0>(p71_fe_sub(gy, py), inv_j);
                P71Fe256 xp = p71_fe_sub(p71_fe_sqr_tpl<0>(lp), s_sum);
                p71_fe_norm_inplace(xp);
                P71Fe256 yp = p71_fe_sub(p71_fe_mul_tpl<0>(lp, p71_fe_sub(px, xp)), py);
                p71_fe_norm_inplace(yp);
                uint32_t sha_le[8];
                dev_sha256_pub33_to_le8(sha_le, xp, yp.d[0] & 1u);
                if (__builtin_expect(dev_ripemd160_match_le8(sha_le), 0)) {
                    dev_report_hit_global(d_found, d_center_keys + tid * 8u,
                                          (int64_t)step * (int64_t)P71_CUDA_BATCH_KEYS + (int64_t)(j + 1));
                }
            }
            /* P - G_j: L = (gy + py) * inv_j = -lambda_m => xm = L^2 - s_sum, ym = L*(xm - px) - py */
            {
                P71Fe256 lm = p71_fe_mul_tpl<0>(p71_fe_add(gy, py), inv_j);
                P71Fe256 xm = p71_fe_sub(p71_fe_sqr_tpl<0>(lm), s_sum);
                p71_fe_norm_inplace(xm);
                P71Fe256 ym = p71_fe_sub(p71_fe_mul_tpl<0>(lm, p71_fe_sub(xm, px)), py);
                p71_fe_norm_inplace(ym);
                uint32_t sha_le[8];
                dev_sha256_pub33_to_le8(sha_le, xm, ym.d[0] & 1u);
                if (__builtin_expect(dev_ripemd160_match_le8(sha_le), 0)) {
                    dev_report_hit_global(d_found, d_center_keys + tid * 8u,
                                          (int64_t)step * (int64_t)P71_CUDA_BATCH_KEYS - (int64_t)(j + 1));
                }
            }
        }

        /* 5. inv_acc is now (c_step_x - px)^-1 -> advance anchor P += (2M+1)*G */
        P71Fe256 lam_s = p71_fe_mul_tpl<0>(p71_fe_sub(c_step_y, py), inv_acc);
        P71Fe256 nx    = p71_fe_sub(p71_fe_sub(p71_fe_sqr_tpl<0>(lam_s), px), c_step_x);
        p71_fe_norm_inplace(nx);
        P71Fe256 ny    = p71_fe_sub(p71_fe_mul_tpl<0>(lam_s, p71_fe_sub(px, nx)), py);
        p71_fe_norm_inplace(ny);
        px = nx;
        py = ny;
        steps_done = step + 1u;
    }

    d_anchors[tid].x = px;
    d_anchors[tid].y = py;
    if (steps_done > 0u) {
        uint32_t ckey[8], next_ckey[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) ckey[i] = d_center_keys[tid * 8u + (uint32_t)i];
        dev_u256_add_i64(next_ckey, ckey, (int64_t)steps_done * (int64_t)P71_CUDA_BATCH_KEYS);
        #pragma unroll
        for (int i = 0; i < 8; ++i) d_center_keys[tid * 8u + (uint32_t)i] = next_ckey[i];
    }
}

/* ==================== Host-Side CUDA Driver ==================== */

static double p71_cuda_now_ms() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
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

extern "C" int p71_cuda_device_count(void) {
    int cnt = 0;
    if (cudaGetDeviceCount(&cnt) != cudaSuccess) return 0;
    return cnt;
}

extern "C" bool p71_scan_cuda(const p71_config_t *cfg, p71_result_t *out) {
    if (!cfg || !out) return false;
    memset(out, 0, sizeof(*out));

    int dev_cnt = p71_cuda_device_count();
    if (dev_cnt <= 0) {
        snprintf(out->error_msg, sizeof(out->error_msg), "no CUDA-capable GPU detected");
        return false;
    }
    int dev_id = (cfg->cuda_device >= 0 && cfg->cuda_device < dev_cnt) ? cfg->cuda_device : 0;

    kng_fe256_t start_key, end_key;
    if (!p71_resolve_range(cfg, &start_key, &end_key, out->error_msg, sizeof(out->error_msg))) {
        return false;
    }

    cudaDeviceProp prop;
    P71AffPt    *d_anchors = nullptr;
    uint32_t    *d_ckeys   = nullptr;
    P71FoundBuf *d_found   = nullptr;
    uint32_t     n_blocks = 0u, n_threads = 0u, max_grid_threads = 0u;
    uint32_t     active_threads = 0u;
    uint64_t     keys_checked = 0ULL;
    double       t0 = 0.0, deadline_ms = 0.0;
    P71FoundBuf  h_found = { 0u, {0} };
    uint64_t     rng_state = cfg->random_seed;
    kng_affine_t G;
    kng_fe256_t  cur_start = start_key;
    bool         has_u64_span = false;
    uint64_t     span_keys = 0ULL;

    P71_CUDA_CHECK(cudaSetDevice(dev_id));
    P71_CUDA_CHECK(cudaGetDeviceProperties(&prop, dev_id));
    snprintf(out->backend_name, sizeof(out->backend_name),
             "CUDA GPU #%d (%.48s, sm_%d%d, %d SMs)",
             dev_id, prop.name, prop.major, prop.minor, prop.multiProcessorCount);

    n_threads = (cfg->cuda_threads > 0u) ? cfg->cuda_threads : P71_CUDA_DEF_THR;
    if (n_threads < 32u) n_threads = 32u;
    n_threads = (n_threads + 31u) & ~31u; /* Must be warp-aligned for p71_warp_inv */
    n_blocks  = (cfg->cuda_blocks > 0u)  ? cfg->cuda_blocks  : (uint32_t)(prop.multiProcessorCount * 8);
    if (n_blocks == 0u) n_blocks = 1u;
    max_grid_threads = n_blocks * n_threads;
    if (max_grid_threads > (1u << P71_LANE_POW_BITS)) {
        max_grid_threads = (1u << P71_LANE_POW_BITS);
        n_blocks = max_grid_threads / n_threads;
    }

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

    /* Precompute G_1..G_M and step_(2M+1) on host & upload to __constant__ */
    {
        kng_affine_t cur, step_pt;
        P71Fe256 h_Gx[P71_CUDA_M], h_Gy[P71_CUDA_M];
        cur = G;
        for (uint32_t j = 0u; j < P71_CUDA_M; ++j) {
            if (j > 0u) kng_affine_add(&cur, &cur, &G);
            memcpy(h_Gx[j].d, cur.x.d, 32u);
            memcpy(h_Gy[j].d, cur.y.d, 32u);
        }
        kng_fe256_t s_step;
        kng_fe_zero(&s_step); s_step.d[0] = P71_CUDA_BATCH_KEYS;
        kng_scalar_mul_u256(&step_pt, &s_step, &G);
        P71Fe256 h_sx, h_sy;
        memcpy(h_sx.d, step_pt.x.d, 32u);
        memcpy(h_sy.d, step_pt.y.d, 32u);

        uint32_t tw[5];
        for (int i = 0; i < 5; ++i) {
            tw[i] = ((uint32_t)cfg->target_h160[4 * i])
                  | ((uint32_t)cfg->target_h160[4 * i + 1] << 8)
                  | ((uint32_t)cfg->target_h160[4 * i + 2] << 16)
                  | ((uint32_t)cfg->target_h160[4 * i + 3] << 24);
        }
        P71_CUDA_CHECK(cudaMemcpyToSymbol(c_target_w, tw, sizeof(tw)));
        P71_CUDA_CHECK(cudaMemcpyToSymbol(c_Gx, h_Gx, sizeof(h_Gx)));
        P71_CUDA_CHECK(cudaMemcpyToSymbol(c_Gy, h_Gy, sizeof(h_Gy)));
        P71_CUDA_CHECK(cudaMemcpyToSymbol(c_step_x, &h_sx, sizeof(h_sx)));
        P71_CUDA_CHECK(cudaMemcpyToSymbol(c_step_y, &h_sy, sizeof(h_sy)));
    }

    has_u64_span = host_u256_span_u64(&span_keys, &start_key, &end_key);

    /* Allocate GPU buffers once for up to max_grid_threads */
    P71_CUDA_CHECK(cudaMalloc(&d_anchors, (size_t)max_grid_threads * sizeof(P71AffPt)));
    P71_CUDA_CHECK(cudaMalloc(&d_ckeys,   (size_t)max_grid_threads * 8u * sizeof(uint32_t)));
    P71_CUDA_CHECK(cudaMalloc(&d_found,   sizeof(P71FoundBuf)));
    P71_CUDA_CHECK(cudaMemset(d_found, 0, sizeof(P71FoundBuf)));

    t0 = p71_cuda_now_ms();
    deadline_ms = (cfg->duration_sec > 0.0) ? (t0 + cfg->duration_sec * 1000.0) : 0.0;

    while (!p71_stop_requested()) {
        if (deadline_ms > 0.0 && p71_cuda_now_ms() >= deadline_ms) break;
        if (cfg->max_keys > 0ULL && keys_checked >= cfg->max_keys) break;
        if (!cfg->random_mode && host_u256_cmp(&cur_start, &end_key) > 0) break;

        if (cfg->random_mode) {
            host_random_offset_start(&cur_start, &start_key, &end_key, &rng_state);
        }

        uint64_t rem_keys = 0ULL;
        bool rem_bounded = host_u256_span_u64(&rem_keys, &cur_start, &end_key);
        const uint64_t epoch_max_batches = 1ULL << 20; /* ~68M keys/thread/epoch */
        uint64_t lane_batches = epoch_max_batches;

        if (rem_bounded) {
            uint64_t total_batches = (rem_keys + (uint64_t)P71_CUDA_BATCH_KEYS - 1ULL)
                                   / (uint64_t)P71_CUDA_BATCH_KEYS;
            if (total_batches == 0ULL) total_batches = 1ULL;
            if (total_batches <= (uint64_t)max_grid_threads) {
                active_threads = (uint32_t)total_batches;
                n_blocks       = (active_threads + n_threads - 1u) / n_threads;
                lane_batches   = 1ULL;
            } else {
                active_threads = max_grid_threads;
                n_blocks       = max_grid_threads / n_threads;
                lane_batches   = (total_batches + (uint64_t)active_threads - 1ULL)
                               / (uint64_t)active_threads;
                if (lane_batches > epoch_max_batches) lane_batches = epoch_max_batches;
            }
        } else {
            active_threads = max_grid_threads;
            n_blocks       = max_grid_threads / n_threads;
            lane_batches   = epoch_max_batches;
        }

        uint64_t lane_span = lane_batches * (uint64_t)P71_CUDA_BATCH_KEYS;

        /* Precompute P0 = (cur_start + M)*G and 2^b * lane_span * G on host (25 ops, <0.2 ms) */
        {
            kng_fe256_t k0, ls;
            host_u256_add_u64(&k0, &cur_start, (uint64_t)P71_CUDA_M);
            kng_affine_t p0, pw;
            kng_scalar_mul_u256(&p0, &k0, &G);
            kng_fe_zero(&ls);
            ls.d[0] = (uint32_t)lane_span;
            ls.d[1] = (uint32_t)(lane_span >> 32);
            kng_scalar_mul_u256(&pw, &ls, &G);

            P71Fe256 h_p0x, h_p0y;
            memcpy(h_p0x.d, p0.x.d, 32u);
            memcpy(h_p0y.d, p0.y.d, 32u);

            P71Fe256 h_pwx[P71_LANE_POW_BITS], h_pwy[P71_LANE_POW_BITS];
            for (uint32_t b = 0u; b < P71_LANE_POW_BITS; ++b) {
                if (b > 0u) kng_affine_add(&pw, &pw, &pw);
                memcpy(h_pwx[b].d, pw.x.d, 32u);
                memcpy(h_pwy[b].d, pw.y.d, 32u);
            }
            P71_CUDA_CHECK(cudaMemcpyToSymbol(c_p0_x, &h_p0x, sizeof(h_p0x)));
            P71_CUDA_CHECK(cudaMemcpyToSymbol(c_p0_y, &h_p0y, sizeof(h_p0y)));
            P71_CUDA_CHECK(cudaMemcpyToSymbol(c_k0, k0.d, 32u));
            P71_CUDA_CHECK(cudaMemcpyToSymbol(c_lane_pow_x, h_pwx, sizeof(h_pwx)));
            P71_CUDA_CHECK(cudaMemcpyToSymbol(c_lane_pow_y, h_pwy, sizeof(h_pwy)));
        }

        k_p71_init_anchors<<<n_blocks, n_threads>>>(
            d_anchors, d_ckeys, active_threads, lane_span
        );
        P71_CUDA_CHECK(cudaGetLastError());

        uint64_t lane_batches_done = 0ULL;
        while (!p71_stop_requested() && lane_batches_done < lane_batches) {
            if (deadline_ms > 0.0 && p71_cuda_now_ms() >= deadline_ms) break;
            if (cfg->max_keys > 0ULL && keys_checked >= cfg->max_keys) break;

            uint64_t rem_b = lane_batches - lane_batches_done;
            uint32_t steps_now = (rem_b < (uint64_t)P71_CUDA_STEPS_CALL)
                               ? (uint32_t)rem_b
                               : P71_CUDA_STEPS_CALL;

            k_p71_scan_fanout<<<n_blocks, n_threads>>>(
                d_anchors, d_ckeys, active_threads, steps_now, d_found
            );
            P71_CUDA_CHECK(cudaGetLastError());
            P71_CUDA_CHECK(cudaDeviceSynchronize());

            lane_batches_done += (uint64_t)steps_now;
            uint64_t batch_keys = (uint64_t)active_threads * (uint64_t)steps_now * (uint64_t)P71_CUDA_BATCH_KEYS;
            keys_checked += batch_keys;

            P71_CUDA_CHECK(cudaMemcpy(&h_found, d_found, sizeof(h_found), cudaMemcpyDeviceToHost));
            if (h_found.found != 0u) break;
        }

        if (h_found.found != 0u) break;

        if (!cfg->random_mode) {
            __uint128_t ep_keys = (__uint128_t)active_threads * (__uint128_t)lane_span;
            host_u256_add_u128(&cur_start, &cur_start, (uint64_t)ep_keys, (uint64_t)(ep_keys >> 64));
            if (has_u64_span && keys_checked >= span_keys && host_u256_cmp(&cur_start, &end_key) > 0) {
                break;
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
            }
        }
    }

cleanup:
    if (d_anchors) cudaFree(d_anchors);
    if (d_ckeys)   cudaFree(d_ckeys);
    if (d_found)   cudaFree(d_found);
    return (out->error_msg[0] == '\0');
}
