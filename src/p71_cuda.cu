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
 *   2. Symmetric P +- G_j Fan-Out (M = 32 -> 65 keys/batch/thread, 3.5M + 1S):
 *        - G_1..G_32 + step_65 stored in 2.1 KiB uniform-broadcast __shared__ mem
 *        - Warp-wide 32-lane Montgomery batch inversion (1 fe_inv per 2,080 keys!)
 *        - Recomputes dx = s_Gx[j] - px on backward sweep to halve local-mem traffic
 *   3. Register-resident specialized 33-byte SHA-256 (W[9..14]=0, W[15]=264,
 *      __funnelshift_r rotates) + specialized 32-byte RIPEMD-160 (X[9..13,15]=0,
 *      32-bit w0 fast-reject before finalizing w1..w4).
 * ============================================================================ */

#define P71_CUDA_M          32u
#define P71_CUDA_BATCH_KEYS (2u * P71_CUDA_M + 1u) /* 65 keys per inner batch */
#define P71_CUDA_DEF_THR    256u
#define P71_CUDA_STEPS_CALL 16u                    /* 16 * 65 = 1,040 keys/thread/launch */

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
__constant__ P71Fe256 c_neg_Gy[P71_CUDA_M];
__constant__ P71Fe256 c_step_x;
__constant__ P71Fe256 c_step_y;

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
    asm volatile(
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
    asm volatile(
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

__device__ __forceinline__ P71Fe256 p71_shfl_fe(const P71Fe256 &a, int src_lane) {
    P71Fe256 r;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        r.d[i] = __shfl_sync(0xFFFFFFFFu, a.d[i], src_lane);
    }
    return r;
}

/* Warp-wide 32-lane Montgomery inversion: 1 fe_inv per 32 threads! */
__device__ __forceinline__ P71Fe256 p71_warp_inv(const P71Fe256 &val) {
    const int lane = (int)(threadIdx.x & 31u);
    P71Fe256 pref = p71_fe_one();
    P71Fe256 acc  = val;
    #pragma unroll
    for (int offset = 1; offset < 32; offset <<= 1) {
        P71Fe256 up = p71_shfl_fe(acc, lane - offset);
        if (lane >= offset) {
            pref = p71_fe_mul_tpl<0>(pref, up);
            acc  = p71_fe_mul_tpl<0>(acc,  up);
        }
    }
    P71Fe256 total = p71_shfl_fe(acc, 31);
    P71Fe256 inv_tot;
    if (lane == 31) {
        inv_tot = p71_fe_inv(total);
    }
    inv_tot = p71_shfl_fe(inv_tot, 31);

    /* Suffix product across upper lanes */
    P71Fe256 suf = p71_fe_one();
    P71Fe256 cur = val;
    #pragma unroll
    for (int offset = 1; offset < 32; offset <<= 1) {
        P71Fe256 dn = p71_shfl_fe(cur, lane + offset);
        if (lane + offset < 32) {
            suf = p71_fe_mul_tpl<0>(suf, dn);
            cur = p71_fe_mul_tpl<0>(cur, dn);
        }
    }
    return p71_fe_mul_tpl<0>(p71_fe_mul_tpl<0>(inv_tot, pref), suf);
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
    DEV_RMD_R(DEV_RMD_F4, al, bl, cl, dl, el, 0u,   0xa953fd4eu,  6u);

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
    DEV_RMD_R(DEV_RMD_F0, ar, br, cr, dr, er, 0u,   0u, 11u);
    DEV_RMD_R(DEV_RMD_F0, ar, br, cr, dr, er, 0u,   0u, 11u);

    /* 32-bit w0 fast-reject */
    if (__builtin_expect((0xefcdab89u + cl + dr) != c_target_w[0], 1)) return false;
    return ((0x98badcfeu + dl + er) == c_target_w[1]) &&
           ((0x10325476u + el + ar) == c_target_w[2]) &&
           ((0xc3d2e1f0u + al + br) == c_target_w[3]) &&
           ((0x67452301u + bl + cr) == c_target_w[4]);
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

__device__ __forceinline__ void dev_report_hit(P71FoundBuf *d_found, const uint32_t center[8], int64_t delta) {
    if (atomicCAS(&d_found->found, 0u, 1u) == 0u) {
        uint32_t k[8];
        dev_u256_add_i64(k, center, delta);
        for (int i = 0; i < 8; ++i) d_found->key_d[i] = k[i];
    }
}

/* ==================== Main P2PKH Symmetric Fan-Out Kernel ==================== */

__global__ __launch_bounds__(P71_CUDA_DEF_THR, 2)
void k_p71_scan_fanout(
    P71AffPt    *d_anchors,
    uint32_t    *d_center_keys, /* 8 u32 words per thread */
    uint32_t     n_threads_total,
    uint32_t     steps_per_call,
    P71FoundBuf *d_found
) {
    __shared__ P71Fe256 s_Gx[P71_CUDA_M];
    __shared__ P71Fe256 s_Gy[P71_CUDA_M];
    __shared__ P71Fe256 s_neg_Gy[P71_CUDA_M];
    if (threadIdx.x < P71_CUDA_M) {
        s_Gx[threadIdx.x]     = c_Gx[threadIdx.x];
        s_Gy[threadIdx.x]     = c_Gy[threadIdx.x];
        s_neg_Gy[threadIdx.x] = c_neg_Gy[threadIdx.x];
    }
    __syncthreads();

    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_threads_total) return;

    P71Fe256 px = d_anchors[tid].x;
    P71Fe256 py = d_anchors[tid].y;
    uint32_t ckey[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) ckey[i] = d_center_keys[tid * 8u + (uint32_t)i];

    P71Fe256 pref[P71_CUDA_M + 1u];

    for (uint32_t step = 0u; step < steps_per_call; ++step) {
        if (d_found->found != 0u) break;

        /* 1. Check center point P */
        {
            uint32_t sha_le[8];
            dev_sha256_pub33_to_le8(sha_le, px, py.d[0] & 1u);
            if (__builtin_expect(dev_ripemd160_match_le8(sha_le), 0)) {
                dev_report_hit(d_found, ckey, 0LL);
            }
        }

        /* 2. Forward Montgomery prefix products across j = 0..M-1 and step_65 */
        P71Fe256 acc = p71_fe_sub(s_Gx[0], px);
        pref[0] = p71_fe_one();
        #pragma unroll 4
        for (uint32_t j = 1u; j < P71_CUDA_M; ++j) {
            pref[j] = acc;
            P71Fe256 dx = p71_fe_sub(s_Gx[j], px);
            acc = p71_fe_mul_tpl<0>(acc, dx);
        }
        pref[P71_CUDA_M] = acc;
        P71Fe256 dx_step = p71_fe_sub(c_step_x, px);
        acc = p71_fe_mul_tpl<0>(acc, dx_step);

        /* 3. Warp-wide 32-lane Montgomery inversion (1 fe_inv per 2,080 keys!) */
        P71Fe256 inv_acc = p71_warp_inv(acc);

        /* 4. Unwind step_65 first to compute next anchor P_next = P + 65*G */
        P71Fe256 inv_step = p71_fe_mul_tpl<0>(inv_acc, pref[P71_CUDA_M]);
        inv_acc = p71_fe_mul_tpl<0>(inv_acc, dx_step);
        P71Fe256 lam_s = p71_fe_mul_tpl<0>(p71_fe_sub(c_step_y, py), inv_step);
        P71Fe256 nx    = p71_fe_sub(p71_fe_sub(p71_fe_sqr_tpl<1>(lam_s), px), c_step_x);
        p71_fe_norm_inplace(nx);
        P71Fe256 ny    = p71_fe_sub(p71_fe_mul_tpl<1>(lam_s, p71_fe_sub(px, nx)), py);
        p71_fe_norm_inplace(ny);

        /* 5. Backward sweep j = M-1..0: compute P + G_j and P - G_j and hash immediately */
        for (int j = (int)P71_CUDA_M - 1; j >= 0; --j) {
            P71Fe256 inv_j = (j > 0) ? p71_fe_mul_tpl<0>(inv_acc, pref[j]) : inv_acc;
            P71Fe256 gx    = s_Gx[j];
            if (j > 0) {
                inv_acc = p71_fe_mul_tpl<0>(inv_acc, p71_fe_sub(gx, px));
            }
            P71Fe256 s_sum = p71_fe_add(px, gx);

            /* P + G_j */
            {
                P71Fe256 lp = p71_fe_mul_tpl<0>(p71_fe_sub(s_Gy[j], py), inv_j);
                P71Fe256 xp = p71_fe_sub(p71_fe_sqr_tpl<1>(lp), s_sum);
                p71_fe_norm_inplace(xp);
                P71Fe256 yp = p71_fe_sub(p71_fe_mul_tpl<1>(lp, p71_fe_sub(px, xp)), py);
                p71_fe_norm_inplace(yp);
                uint32_t sha_le[8];
                dev_sha256_pub33_to_le8(sha_le, xp, yp.d[0] & 1u);
                if (__builtin_expect(dev_ripemd160_match_le8(sha_le), 0)) {
                    dev_report_hit(d_found, ckey, (int64_t)(j + 1));
                }
            }
            /* P - G_j */
            {
                P71Fe256 lm = p71_fe_mul_tpl<0>(p71_fe_sub(s_neg_Gy[j], py), inv_j);
                P71Fe256 xm = p71_fe_sub(p71_fe_sqr_tpl<1>(lm), s_sum);
                p71_fe_norm_inplace(xm);
                P71Fe256 ym = p71_fe_sub(p71_fe_mul_tpl<1>(lm, p71_fe_sub(px, xm)), py);
                p71_fe_norm_inplace(ym);
                uint32_t sha_le[8];
                dev_sha256_pub33_to_le8(sha_le, xm, ym.d[0] & 1u);
                if (__builtin_expect(dev_ripemd160_match_le8(sha_le), 0)) {
                    dev_report_hit(d_found, ckey, -(int64_t)(j + 1));
                }
            }
        }

        px = nx;
        py = ny;
        dev_u256_add_i64(ckey, ckey, (int64_t)P71_CUDA_BATCH_KEYS);
    }

    d_anchors[tid].x = px;
    d_anchors[tid].y = py;
    #pragma unroll
    for (int i = 0; i < 8; ++i) d_center_keys[tid * 8u + (uint32_t)i] = ckey[i];
}

/* ==================== Host-Side CUDA Driver ==================== */

static double p71_cuda_now_ms() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

static void host_u256_add_u64(kng_fe256_t *out, const kng_fe256_t *a, uint64_t v) {
    uint64_t c = (uint64_t)a->d[0] + (uint32_t)v; out->d[0] = (uint32_t)c; c >>= 32;
    c += (uint64_t)a->d[1] + (uint32_t)(v >> 32); out->d[1] = (uint32_t)c; c >>= 32;
    for (int i = 2; i < 8; ++i) { c += (uint64_t)a->d[i]; out->d[i] = (uint32_t)c; c >>= 32; }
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
    P71AffPt    *h_anchors = nullptr;
    uint32_t    *h_ckeys   = nullptr;
    uint32_t     n_blocks = 0u, n_threads = 0u, total_threads = 0u;
    uint64_t     keys_checked = 0ULL;
    double       t0 = 0.0, deadline_ms = 0.0;
    P71FoundBuf  h_found = { 0u, {0} };

    P71_CUDA_CHECK(cudaSetDevice(dev_id));
    P71_CUDA_CHECK(cudaGetDeviceProperties(&prop, dev_id));
    snprintf(out->backend_name, sizeof(out->backend_name),
             "CUDA GPU #%d (%s, sm_%d%d, %d SMs)",
             dev_id, prop.name, prop.major, prop.minor, prop.multiProcessorCount);

    n_threads = (cfg->cuda_threads > 0u) ? cfg->cuda_threads : P71_CUDA_DEF_THR;
    n_blocks  = (cfg->cuda_blocks > 0u)  ? cfg->cuda_blocks  : (uint32_t)(prop.multiProcessorCount * 8);
    total_threads = n_blocks * n_threads;

    /* Precompute G_1..G_32, -G_1..G_32, and step_65 = 65*G on host & upload to __constant__ */
    {
        kng_affine_t G, cur, neg_cur, step65;
        kng_secp_gen_g(&G);
        P71Fe256 h_Gx[P71_CUDA_M], h_Gy[P71_CUDA_M], h_neg_Gy[P71_CUDA_M];
        cur = G;
        for (uint32_t j = 0u; j < P71_CUDA_M; ++j) {
            if (j > 0u) kng_affine_add(&cur, &cur, &G);
            memcpy(h_Gx[j].d, cur.x.d, 32u);
            memcpy(h_Gy[j].d, cur.y.d, 32u);
            neg_cur = cur;
            kng_fe_neg(&neg_cur.y, &neg_cur.y);
            memcpy(h_neg_Gy[j].d, neg_cur.y.d, 32u);
        }
        kng_fe256_t s65;
        kng_fe_zero(&s65); s65.d[0] = P71_CUDA_BATCH_KEYS;
        kng_scalar_mul_u256(&step65, &s65, &G);
        P71Fe256 h_sx, h_sy;
        memcpy(h_sx.d, step65.x.d, 32u);
        memcpy(h_sy.d, step65.y.d, 32u);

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
        P71_CUDA_CHECK(cudaMemcpyToSymbol(c_neg_Gy, h_neg_Gy, sizeof(h_neg_Gy)));
        P71_CUDA_CHECK(cudaMemcpyToSymbol(c_step_x, &h_sx, sizeof(h_sx)));
        P71_CUDA_CHECK(cudaMemcpyToSymbol(c_step_y, &h_sy, sizeof(h_sy)));
    }

    h_anchors = (P71AffPt *)malloc((size_t)total_threads * sizeof(P71AffPt));
    h_ckeys   = (uint32_t *)malloc((size_t)total_threads * 8u * sizeof(uint32_t));
    if (!h_anchors || !h_ckeys) {
        snprintf(out->error_msg, sizeof(out->error_msg), "out of host memory for GPU anchors");
        goto cleanup;
    }

    /* Initialize contiguous thread anchors spaced by thread_stride = steps_per_call * 65 */
    {
        const uint64_t lane_span = 1ULL << 24; /* 16.77M keys per thread lane before re-seeding */
        kng_affine_t G, lane_step, cur_pt;
        kng_secp_gen_g(&G);
        kng_fe256_t k0, ls;
        host_u256_add_u64(&k0, &start_key, (uint64_t)P71_CUDA_M);
        kng_scalar_mul_u256(&cur_pt, &k0, &G);
        kng_fe_zero(&ls); ls.d[0] = (uint32_t)lane_span;
        kng_scalar_mul_u256(&lane_step, &ls, &G);

        for (uint32_t i = 0u; i < total_threads; ++i) {
            if (i > 0u) {
                kng_affine_add(&cur_pt, &cur_pt, &lane_step);
                host_u256_add_u64(&k0, &k0, lane_span);
            }
            memcpy(h_anchors[i].x.d, cur_pt.x.d, 32u);
            memcpy(h_anchors[i].y.d, cur_pt.y.d, 32u);
            h_anchors[i].inf = cur_pt.inf;
            memcpy(&h_ckeys[i * 8u], k0.d, 32u);
        }
    }

    P71_CUDA_CHECK(cudaMalloc(&d_anchors, (size_t)total_threads * sizeof(P71AffPt)));
    P71_CUDA_CHECK(cudaMalloc(&d_ckeys,   (size_t)total_threads * 8u * sizeof(uint32_t)));
    P71_CUDA_CHECK(cudaMalloc(&d_found,   sizeof(P71FoundBuf)));
    P71_CUDA_CHECK(cudaMemcpy(d_anchors, h_anchors, (size_t)total_threads * sizeof(P71AffPt), cudaMemcpyHostToDevice));
    P71_CUDA_CHECK(cudaMemcpy(d_ckeys,   h_ckeys,   (size_t)total_threads * 8u * sizeof(uint32_t), cudaMemcpyHostToDevice));
    P71_CUDA_CHECK(cudaMemset(d_found, 0, sizeof(P71FoundBuf)));

    t0 = p71_cuda_now_ms();
    deadline_ms = (cfg->duration_sec > 0.0) ? (t0 + cfg->duration_sec * 1000.0) : 0.0;

    while (!p71_stop_requested()) {
        if (deadline_ms > 0.0 && p71_cuda_now_ms() >= deadline_ms) break;
        if (cfg->max_keys > 0ULL && keys_checked >= cfg->max_keys) break;

        k_p71_scan_fanout<<<n_blocks, n_threads>>>(
            d_anchors, d_ckeys, total_threads, P71_CUDA_STEPS_CALL, d_found
        );
        P71_CUDA_CHECK(cudaGetLastError());
        P71_CUDA_CHECK(cudaDeviceSynchronize());

        keys_checked += (uint64_t)total_threads * (uint64_t)P71_CUDA_STEPS_CALL * (uint64_t)P71_CUDA_BATCH_KEYS;
        P71_CUDA_CHECK(cudaMemcpy(&h_found, d_found, sizeof(h_found), cudaMemcpyDeviceToHost));
        if (h_found.found != 0u) break;
    }

    out->elapsed_ms    = p71_cuda_now_ms() - t0;
    out->keys_checked  = keys_checked;
    out->mkeys_per_sec = (out->elapsed_ms > 0.0) ? ((double)keys_checked / (out->elapsed_ms * 1000.0)) : 0.0;
    out->interrupted   = p71_stop_requested() && (h_found.found == 0u);

    if (h_found.found != 0u) {
        kng_fe256_t cand;
        memcpy(cand.d, h_found.key_d, 32u);
        kng_affine_t G, pt;
        kng_secp_gen_g(&G);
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

cleanup:
    free(h_anchors);
    free(h_ckeys);
    if (d_anchors) cudaFree(d_anchors);
    if (d_ckeys)   cudaFree(d_ckeys);
    if (d_found)   cudaFree(d_found);
    return (out->error_msg[0] == '\0');
}
