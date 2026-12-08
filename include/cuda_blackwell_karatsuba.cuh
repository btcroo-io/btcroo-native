/*
 * BTCroo Native Solver — Clean-Room MIT Blackwell Unsigned Subtractive Karatsuba
 *
 * Breakthrough #2 (Rank #2): Exploits Blackwell (sm_100 / sm_120) 4:1 IADD3:IMAD.WIDE
 * execution-pipe asymmetry by trading IMAD.WIDE.U32 instructions for branchless 32-bit
 * IADD3/LOP3 carry chains while keeping live GPR footprint tight (0 B register spills).
 *
 * Exact algebraic identities over Z (valid for ALL unsigned 256-bit limb vectors
 * A, B in [0, 2^256 - 1], including lazy unnormalized values in [p, 2^256 - 1]):
 *
 *   1. 1-Level Unsigned Subtractive Karatsuba Multiply (`fe_mul_karatsuba1_sm100`):
 *        A = A_L + 2^128 A_H,  B = B_L + 2^128 B_H
 *        L = A_L * B_L,  H = A_H * B_H,  P = |A_H - A_L| * |B_H - B_L|
 *        M = L + H - sgn(A_H - A_L) * sgn(B_H - B_L) * P  in [0, 2^257 - 1]
 *        T = L + 2^128 M + 2^256 H  ==  A * B  (exact 512-bit product)
 *      Cost: 3 * 16 = 48 mul.wide.u32 + 9 in fe_reduce_512_tpl<0> = 57 IMAD.WIDE
 *      (vs 73 IMAD.WIDE in fe_mul_eo_sm75, -21.9%).
 *
 *   2. 2-Level Unsigned Subtractive Karatsuba Multiply (`fe_mul_karatsuba2_sm100`):
 *        Recurses each 128x128 product into 3 * 4 = 12 mul.wide.u32 via unsigned
 *        64-bit subtractive Karatsuba (ZERO 65-bit overflow).
 *      Cost: 3 * 12 = 36 mul.wide.u32 + 9 in fe_reduce_512_tpl<0> = 45 IMAD.WIDE
 *      (vs 73 IMAD.WIDE in fe_mul_eo_sm75, -38.4%).
 *
 *   3. 1-Level Unsigned Subtractive Karatsuba Squaring (`fe_sqr_karatsuba1_sm100`):
 *        L = A_L^2,  H = A_H^2,  P = |A_H - A_L|^2  (always >= 0, no sign XOR)
 *        M = L + H - P = 2 * A_L * A_H  in [0, 2^257 - 1]
 *        U = L + 2^128 M + 2^256 H  ==  A^2  (exact 512-bit square)
 *      Cost: 3 * 10 = 30 mul.wide.u32 + 9 in fe_reduce_512_tpl<0> = 39 IMAD.WIDE
 *      (vs 45 IMAD.WIDE in fe_sqr_eo_sm75, -13.3%).
 *
 * Because all three routines produce the EXACT 512-bit product/square over Z and feed
 * `fe_reduce_512_tpl<0>`, they are 100% bit-for-bit identical to `fe_mul_eo_sm75` and
 * `fe_sqr_eo_sm75` for every possible `Fe256` input.
 *
 * Empirical Hardware A/B & SASS Audit (`NVIDIA RTX PRO 6000 Blackwell Server Edition`,
 * `sm_120`, 188 SMs, 128 MiB L2, 600 W, CUDA 12.8.1, `cuobjdump --dump-sass`):
 *   - `L0` (`fe_mul_eo_sm75` default, `121` regs, `0 B` spills, `1,560` IMAD.WIDE,
 *     `1,547` IADD3, `293` LOP3):
 *       17.6880 Gops/s active (`kern=17.7116`, `582-591 W`) -> WINNER (kept as default).
 *   - `L1` (`48`-mul `fe_mul_karatsuba1_sm100`, `128` regs, `0 B` spills, `1,236` IMAD.WIDE
 *     `-20.8%`, `2,731` IADD3, `657` LOP3):
 *       16.1909 Gops/s active (`-8.4%`, `591.3 W`); `L1+SQR1`: 15.8776 Gops/s (`595.0 W`).
 *   - `L2+SQR1` (`36`-mul `fe_mul_karatsuba2_sm100`, `127` regs, `0 B` spills, `995` IMAD.WIDE
 *     `-36.2%`, `4,499` IADD3, `1,251` LOP3, `154.8 KiB > 128 KiB` L1I):
 *       12.6552 Gops/s active (`-28.4%`).
 *   - Architectural root cause: multi-precision carry-chain `IADD3.X` (`add.cc`/`addc.cc`/
 *     `subc.cc`) reads/writes the `CC` condition-code register and issues only on Blackwell's
 *     dedicated INT32 sub-partition pipe (the same pipe executing `IMAD.WIDE`), unlike plain
 *     carry-free `IADD3`. Therefore `KNG_BLACKWELL_KARATSUBA_LEVEL` defaults to `0` (`L0`).
 *
 * Inclusion contract:
 *   Included in `native-solver/src/cuda_backend.cu` immediately after `fe_mul_eo_sm75`
 *   (where `Fe256`, `fe_reduce_512_tpl`, and `KNG_RP_*` macros are defined).
 */

#ifndef KNG_CUDA_BLACKWELL_KARATSUBA_CUH
#define KNG_CUDA_BLACKWELL_KARATSUBA_CUH

#ifndef KNG_BLACKWELL_KARATSUBA_LEVEL
#define KNG_BLACKWELL_KARATSUBA_LEVEL 0
#endif

#ifndef KNG_BLACKWELL_KARATSUBA_SQR
#define KNG_BLACKWELL_KARATSUBA_SQR 0
#endif

#ifndef KNG_FORCE_KARATSUBA_ARCH
#define KNG_FORCE_KARATSUBA_ARCH 0
#endif

#if defined(__CUDA_ARCH__) && ((__CUDA_ARCH__ >= 1000) || (KNG_FORCE_KARATSUBA_ARCH && (__CUDA_ARCH__ >= 750)))
#define KNG_USE_BLACKWELL_KARATSUBA_ARCH 1
#else
#define KNG_USE_BLACKWELL_KARATSUBA_ARCH 0
#endif

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)

/* Branchless 128-bit unsigned absolute difference:
 *   (d0..d3) = |X_H - X_L| in [0, 2^128 - 1]
 *   br       = 0x00000000 if X_H >= X_L, 0xFFFFFFFF if X_H < X_L. */
__device__ __forceinline__ void kng_abs_diff128_sm100(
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

/* Branchless 64-bit unsigned absolute difference:
 *   (d0, d1) = |X_1 - X_0| in [0, 2^64 - 1]
 *   br       = 0x00000000 if X_1 >= X_0, 0xFFFFFFFF if X_1 < X_0. */
__device__ __forceinline__ void kng_abs_diff64_sm100(
    uint32_t &d0, uint32_t &d1, uint32_t &br,
    uint32_t xh0, uint32_t xh1,
    uint32_t xl0, uint32_t xl1
) {
    asm(
        "{\n\t"
        ".reg .u32 _d0,_d1,_br,_cf;\n\t"
        "sub.cc.u32  _d0, %3,  %5;\n\t"
        "subc.cc.u32 _d1, %4,  %6;\n\t"
        "subc.u32    _br, 0,   0;\n\t"
        "xor.b32     _d0, _d0, _br;\n\t"
        "xor.b32     _d1, _d1, _br;\n\t"
        "add.cc.u32  _cf, _br, 1;\n\t"
        "addc.cc.u32 %0,  _d0, 0;\n\t"
        "addc.u32    %1,  _d1, 0;\n\t"
        "mov.u32     %2,  _br;\n\t"
        "}\n\t"
        : "=r"(d0), "=r"(d1), "=r"(br)
        : "r"(xh0), "r"(xh1), "r"(xl0), "r"(xl1)
    );
}

/* 16-mul Row-Pair Even/Odd 128x128 -> 256 unsigned product (<= 8 live .u64 regs). */
__device__ __forceinline__ void kng_mul128_eo_sm100(
    uint32_t &z0, uint32_t &z1, uint32_t &z2, uint32_t &z3,
    uint32_t &z4, uint32_t &z5, uint32_t &z6, uint32_t &z7,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1, uint32_t b2, uint32_t b3
) {
    asm(
        "{\n\t"
        ".reg .u64 _e0,_e1,_e2,_e3, _o0,_o1,_o2, _p;\n\t"
        ".reg .u32 _o7;\n\t"
        ".reg .u32 _el0,_eh0,_el1,_eh1,_el2,_eh2,_el3,_eh3;\n\t"
        ".reg .u32 _ol0,_oh0,_ol1,_oh1,_ol2,_oh2;\n\t"
        /* Even-sum rows (8 mul.wide.u32): E = A_even*B_even + B^2*A_odd*B_odd < 2^256 */
        KNG_RP_M0("_e0", "%8",  "%12") KNG_RP_M0("_e1", "%8",  "%14")
        KNG_RP_MACC("_e1", "%10", "%12") KNG_RP_MCINIT("_e2", "%10", "%14")
        KNG_RP_MACC("_e1", "%9",  "%13") KNG_RP_MACCC("_e2", "%9",  "%15")
        KNG_RP_MCINIT("_e3", "%11", "%15")
        KNG_RP_MACC("_e2", "%11", "%13") "addc.u64 _e3, _e3, 0;\n\t"
        /* Odd-sum rows (8 mul.wide.u32): O = A_even*B_odd + A_odd*B_even < 2^193 */
        KNG_RP_M0("_o0", "%8",  "%13") KNG_RP_M0("_o1", "%8",  "%15")
        KNG_RP_MACC("_o0", "%9",  "%12") KNG_RP_MACCC("_o1", "%9",  "%14")
        "addc.u64 _o2, 0, 0;\n\t"
        KNG_RP_MACC("_o1", "%10", "%13") KNG_RP_MACEND("_o2", "%10", "%15")
        KNG_RP_MACC("_o1", "%11", "%12") KNG_RP_MACCC("_o2", "%11", "%14")
        "addc.u32 _o7, 0, 0;\n\t"
        /* Single 7-limb merge: Z = E + 2^32 * O */
        "mov.b64 {_el0,_eh0},_e0; mov.b64 {_el1,_eh1},_e1;\n\t"
        "mov.b64 {_el2,_eh2},_e2; mov.b64 {_el3,_eh3},_e3;\n\t"
        "mov.b64 {_ol0,_oh0},_o0; mov.b64 {_ol1,_oh1},_o1; mov.b64 {_ol2,_oh2},_o2;\n\t"
        "mov.u32     %0, _el0;\n\t"
        "add.cc.u32  %1, _eh0, _ol0;\n\taddc.cc.u32 %2, _el1, _oh0;\n\t"
        "addc.cc.u32 %3, _eh1, _ol1;\n\taddc.cc.u32 %4, _el2, _oh1;\n\t"
        "addc.cc.u32 %5, _eh2, _ol2;\n\taddc.cc.u32 %6, _el3, _oh2;\n\t"
        "addc.u32    %7, _eh3, _o7;\n\t"
        "}\n\t"
        : "=r"(z0), "=r"(z1), "=r"(z2), "=r"(z3),
          "=r"(z4), "=r"(z5), "=r"(z6), "=r"(z7)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1), "r"(b2), "r"(b3)
    );
}

/* 4-mul 64x64 -> 128 unsigned product (4 live .u64 regs). */
__device__ __forceinline__ void kng_mul64_sm100(
    uint32_t &z0, uint32_t &z1, uint32_t &z2, uint32_t &z3,
    uint32_t u0, uint32_t u1,
    uint32_t v0, uint32_t v1
) {
    asm(
        "{\n\t"
        ".reg .u64 _e0,_e1,_o0,_p;\n\t"
        ".reg .u32 _o3,_el0,_eh0,_el1,_eh1,_ol0,_oh0;\n\t"
        "mul.wide.u32 _e0, %4, %6;\n\t"
        "mul.wide.u32 _e1, %5, %7;\n\t"
        "mul.wide.u32 _o0, %4, %7;\n\t"
        "mul.wide.u32 _p,  %5, %6;\n\t"
        "add.cc.u64   _o0, _o0, _p;\n\t"
        "addc.u32     _o3, 0,   0;\n\t"
        "mov.b64 {_el0,_eh0},_e0; mov.b64 {_el1,_eh1},_e1; mov.b64 {_ol0,_oh0},_o0;\n\t"
        "mov.u32     %0, _el0;\n\t"
        "add.cc.u32  %1, _eh0, _ol0;\n\t"
        "addc.cc.u32 %2, _el1, _oh0;\n\t"
        "addc.u32    %3, _eh1, _o3;\n\t"
        "}\n\t"
        : "=r"(z0), "=r"(z1), "=r"(z2), "=r"(z3)
        : "r"(u0), "r"(u1), "r"(v0), "r"(v1)
    );
}

/* 12-mul 1-level 64-bit Unsigned Subtractive Karatsuba 128x128 -> 256 product. */
__device__ __forceinline__ void kng_mul128_k2_sm100(
    uint32_t &z0, uint32_t &z1, uint32_t &z2, uint32_t &z3,
    uint32_t &z4, uint32_t &z5, uint32_t &z6, uint32_t &z7,
    uint32_t x0, uint32_t x1, uint32_t x2, uint32_t x3,
    uint32_t y0, uint32_t y1, uint32_t y2, uint32_t y3
) {
    uint32_t dx0, dx1, br_x, dy0, dy1, br_y;
    kng_abs_diff64_sm100(dx0, dx1, br_x, x2, x3, x0, x1);
    kng_abs_diff64_sm100(dy0, dy1, br_y, y2, y3, y0, y1);
    uint32_t inv = ~(br_x ^ br_y);

    uint32_t p0, p1, p2, p3;
    kng_mul64_sm100(p0, p1, p2, p3, dx0, dx1, dy0, dy1);
    kng_mul64_sm100(z0, z1, z2, z3, x0, x1, y0, y1);
    kng_mul64_sm100(z4, z5, z6, z7, x2, x3, y2, y3);

    asm(
        "{\n\t"
        ".reg .u32 _s0,_s1,_s2,_s3,_s4,_q,_cf;\n\t"
        /* S = L + H = {z0..z3} + {z4..z7} -> _s0.._s4 (_s4 in {0, 1}) */
        "add.cc.u32  _s0, %6,  %2;\n\t"
        "addc.cc.u32 _s1, %7,  %3;\n\t"
        "addc.cc.u32 _s2, %0,  %4;\n\t"
        "addc.cc.u32 _s3, %1,  %5;\n\t"
        "addc.u32    _s4, 0,   0;\n\t"
        /* M = S + (inv ? -P : +P) in [0, 2^129 - 1] (xor.b32 preserves CC) */
        "add.cc.u32  _cf, %12, 1;\n\t"
        "xor.b32     _q,  %8,  %12;\n\taddc.cc.u32 _s0, _s0, _q;\n\t"
        "xor.b32     _q,  %9,  %12;\n\taddc.cc.u32 _s1, _s1, _q;\n\t"
        "xor.b32     _q,  %10, %12;\n\taddc.cc.u32 _s2, _s2, _q;\n\t"
        "xor.b32     _q,  %11, %12;\n\taddc.cc.u32 _s3, _s3, _q;\n\t"
        "addc.u32    _s4, _s4, %12;\n\t"
        /* Z += M << 64 -> z2..z7 */
        "add.cc.u32  %0,  %0,  _s0;\n\t"
        "addc.cc.u32 %1,  %1,  _s1;\n\t"
        "addc.cc.u32 %2,  %2,  _s2;\n\t"
        "addc.cc.u32 %3,  %3,  _s3;\n\t"
        "addc.cc.u32 %4,  %4,  _s4;\n\t"
        "addc.u32    %5,  %5,  0;\n\t"
        "}\n\t"
        : "+r"(z2), "+r"(z3), "+r"(z4), "+r"(z5), "+r"(z6), "+r"(z7)
        : "r"(z0), "r"(z1), "r"(p0), "r"(p1), "r"(p2), "r"(p3), "r"(inv)
    );
}

/* Shared 256-bit outer Subtractive Karatsuba combine:
 *   T += ((L + H) + (inv ? -P : +P)) << 128  where L = t0..t7, H = t8..t15, P = p0..p7. */
__device__ __forceinline__ void kng_karatsuba_combine256_sm100(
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
        /* S = L + H = {t0..t7} + {t8..t15} -> _s0.._s8 (_s8 in {0, 1}) */
        "add.cc.u32  _s0, %12, %4;\n\t"
        "addc.cc.u32 _s1, %13, %5;\n\t"
        "addc.cc.u32 _s2, %14, %6;\n\t"
        "addc.cc.u32 _s3, %15, %7;\n\t"
        "addc.cc.u32 _s4, %0,  %8;\n\t"
        "addc.cc.u32 _s5, %1,  %9;\n\t"
        "addc.cc.u32 _s6, %2,  %10;\n\t"
        "addc.cc.u32 _s7, %3,  %11;\n\t"
        "addc.u32    _s8, 0,   0;\n\t"
        /* M = S + (inv ? -P : +P) in [0, 2^257 - 1] (xor.b32 preserves CC) */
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
        /* T += M << 128 -> t4..t15 */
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

/* 1-Level Unsigned Subtractive Karatsuba MulMod256 (48 + 9 = 57 IMAD.WIDE). */
__device__ __forceinline__ Fe256 fe_mul_karatsuba1_sm100(const Fe256 &a, const Fe256 &b) {
    uint32_t da0, da1, da2, da3, br_a;
    uint32_t db0, db1, db2, db3, br_b;
    kng_abs_diff128_sm100(da0, da1, da2, da3, br_a,
                          a.d[4], a.d[5], a.d[6], a.d[7],
                          a.d[0], a.d[1], a.d[2], a.d[3]);
    kng_abs_diff128_sm100(db0, db1, db2, db3, br_b,
                          b.d[4], b.d[5], b.d[6], b.d[7],
                          b.d[0], b.d[1], b.d[2], b.d[3]);
    uint32_t inv = ~(br_a ^ br_b);

    uint32_t p0, p1, p2, p3, p4, p5, p6, p7;
    kng_mul128_eo_sm100(p0, p1, p2, p3, p4, p5, p6, p7,
                        da0, da1, da2, da3, db0, db1, db2, db3);

    uint32_t t0, t1, t2, t3, t4, t5, t6, t7;
    kng_mul128_eo_sm100(t0, t1, t2, t3, t4, t5, t6, t7,
                        a.d[0], a.d[1], a.d[2], a.d[3],
                        b.d[0], b.d[1], b.d[2], b.d[3]);

    uint32_t t8, t9, t10, t11, t12, t13, t14, t15;
    kng_mul128_eo_sm100(t8, t9, t10, t11, t12, t13, t14, t15,
                        a.d[4], a.d[5], a.d[6], a.d[7],
                        b.d[4], b.d[5], b.d[6], b.d[7]);

    kng_karatsuba_combine256_sm100(t0, t1, t2, t3,
                                   t4, t5, t6, t7, t8, t9, t10, t11, t12, t13, t14, t15,
                                   p0, p1, p2, p3, p4, p5, p6, p7, inv);

    return fe_reduce_512_tpl<0>(t0, t1, t2, t3, t4, t5, t6, t7,
                                t8, t9, t10, t11, t12, t13, t14, t15);
}

/* 2-Level Unsigned Subtractive Karatsuba MulMod256 (36 + 9 = 45 IMAD.WIDE). */
__device__ __forceinline__ Fe256 fe_mul_karatsuba2_sm100(const Fe256 &a, const Fe256 &b) {
    uint32_t da0, da1, da2, da3, br_a;
    uint32_t db0, db1, db2, db3, br_b;
    kng_abs_diff128_sm100(da0, da1, da2, da3, br_a,
                          a.d[4], a.d[5], a.d[6], a.d[7],
                          a.d[0], a.d[1], a.d[2], a.d[3]);
    kng_abs_diff128_sm100(db0, db1, db2, db3, br_b,
                          b.d[4], b.d[5], b.d[6], b.d[7],
                          b.d[0], b.d[1], b.d[2], b.d[3]);
    uint32_t inv = ~(br_a ^ br_b);

    uint32_t p0, p1, p2, p3, p4, p5, p6, p7;
    kng_mul128_k2_sm100(p0, p1, p2, p3, p4, p5, p6, p7,
                        da0, da1, da2, da3, db0, db1, db2, db3);

    uint32_t t0, t1, t2, t3, t4, t5, t6, t7;
    kng_mul128_k2_sm100(t0, t1, t2, t3, t4, t5, t6, t7,
                        a.d[0], a.d[1], a.d[2], a.d[3],
                        b.d[0], b.d[1], b.d[2], b.d[3]);

    uint32_t t8, t9, t10, t11, t12, t13, t14, t15;
    kng_mul128_k2_sm100(t8, t9, t10, t11, t12, t13, t14, t15,
                        a.d[4], a.d[5], a.d[6], a.d[7],
                        b.d[4], b.d[5], b.d[6], b.d[7]);

    kng_karatsuba_combine256_sm100(t0, t1, t2, t3,
                                   t4, t5, t6, t7, t8, t9, t10, t11, t12, t13, t14, t15,
                                   p0, p1, p2, p3, p4, p5, p6, p7, inv);

    return fe_reduce_512_tpl<0>(t0, t1, t2, t3, t4, t5, t6, t7,
                                t8, t9, t10, t11, t12, t13, t14, t15);
}

/* 10-mul Row-Pair 128-bit squaring -> 256-bit (6 upper-tri + double + 4 diag via IMAD.WIDE.U32.X). */
__device__ __forceinline__ void kng_sqr128_eo_sm100(
    uint32_t &u0, uint32_t &u1, uint32_t &u2, uint32_t &u3,
    uint32_t &u4, uint32_t &u5, uint32_t &u6, uint32_t &u7,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3
) {
    asm(
        "{\n\t"
        ".reg .u64 _e1,_e2, _o0,_o1,_o2, _p;\n\t"
        ".reg .u32 _el1,_eh1,_el2,_eh2,_ol0,_oh0,_ol1,_oh1,_ol2,_oh2,_e6,_u0,_u7,_dh0;\n\t"
        /* Even-sum upper-tri (2 wide muls): a0*a2 (B^2), a1*a3 (B^4) */
        KNG_RP_M0("_e1", "%8", "%10")
        KNG_RP_M0("_e2", "%9", "%11")
        /* Odd-sum upper-tri (4 wide muls): a0*a1 (B^1), a0*a3+a1*a2 (B^3), a2*a3 (B^5) */
        KNG_RP_M0("_o0", "%8", "%9")
        KNG_RP_M0("_o1", "%8", "%11")
        KNG_RP_MACC("_o1", "%9", "%10")
        KNG_RP_MCINIT("_o2", "%10", "%11")
        /* Merge upper-tri E + B*O into limbs [1..6] */
        "mov.b64 {_el1,_eh1},_e1; mov.b64 {_el2,_eh2},_e2;\n\t"
        "mov.b64 {_ol0,_oh0},_o0; mov.b64 {_ol1,_oh1},_o1; mov.b64 {_ol2,_oh2},_o2;\n\t"
        "add.cc.u32  _el1, _el1, _oh0;\n\taddc.cc.u32 _eh1, _eh1, _ol1;\n\t"
        "addc.cc.u32 _el2, _el2, _oh1;\n\taddc.cc.u32 _eh2, _eh2, _ol2;\n\t"
        "addc.u32    _e6,  _oh2, 0;\n\t"
        /* Double strictly upper-triangular sum: [1..6] <<= 1 -> [1..7] */
        "add.cc.u32  _ol0, _ol0, _ol0;\n\taddc.cc.u32 _el1, _el1, _el1;\n\t"
        "addc.cc.u32 _eh1, _eh1, _eh1;\n\taddc.cc.u32 _el2, _el2, _el2;\n\t"
        "addc.cc.u32 _eh2, _eh2, _eh2;\n\taddc.cc.u32 _e6,  _e6,  _e6;\n\t"
        "addc.u32    _u7,  0,    0;\n\t"
        /* Fused 4 diagonal wide squares via IMAD.WIDE.U32.X (all inputs read before outputs written) */
        "mov.b64 _o0, {_el1, _eh1}; mov.b64 _o1, {_el2, _eh2}; mov.b64 _o2, {_e6, _u7};\n\t"
        "mul.wide.u32 _p, %8, %8;\n\tmov.b64 {_u0, _dh0}, _p;\n\t"
        "add.cc.u32 _ol0, _ol0, _dh0;\n\t"
        KNG_RP_MACCC("_o0", "%9",  "%9")
        KNG_RP_MACCC("_o1", "%10", "%10")
        KNG_RP_MACEND("_o2", "%11", "%11")
        "mov.u32 %0, _u0; mov.u32 %1, _ol0;\n\t"
        "mov.b64 {%2, %3}, _o0; mov.b64 {%4, %5}, _o1; mov.b64 {%6, %7}, _o2;\n\t"
        "}\n\t"
        : "=r"(u0), "=r"(u1), "=r"(u2), "=r"(u3),
          "=r"(u4), "=r"(u5), "=r"(u6), "=r"(u7)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3)
    );
}

/* 1-Level Unsigned Subtractive Karatsuba SqrMod256 (30 + 9 = 39 IMAD.WIDE). */
__device__ __forceinline__ Fe256 fe_sqr_karatsuba1_sm100(const Fe256 &a) {
    uint32_t d0, d1, d2, d3, br_unused;
    kng_abs_diff128_sm100(d0, d1, d2, d3, br_unused,
                          a.d[4], a.d[5], a.d[6], a.d[7],
                          a.d[0], a.d[1], a.d[2], a.d[3]);
    (void)br_unused;

    uint32_t p0, p1, p2, p3, p4, p5, p6, p7;
    kng_sqr128_eo_sm100(p0, p1, p2, p3, p4, p5, p6, p7, d0, d1, d2, d3);

    uint32_t u0, u1, u2, u3, u4, u5, u6, u7;
    kng_sqr128_eo_sm100(u0, u1, u2, u3, u4, u5, u6, u7, a.d[0], a.d[1], a.d[2], a.d[3]);

    uint32_t u8, u9, u10, u11, u12, u13, u14, u15;
    kng_sqr128_eo_sm100(u8, u9, u10, u11, u12, u13, u14, u15, a.d[4], a.d[5], a.d[6], a.d[7]);

    asm(
        "{\n\t"
        ".reg .u32 _s0,_s1,_s2,_s3,_s4,_s5,_s6,_s7,_s8;\n\t"
        /* M = L + H - P = 2 * A_L * A_H in [0, 2^257 - 1] (always non-negative) */
        "add.cc.u32  _s0, %12, %4;\n\t"
        "addc.cc.u32 _s1, %13, %5;\n\t"
        "addc.cc.u32 _s2, %14, %6;\n\t"
        "addc.cc.u32 _s3, %15, %7;\n\t"
        "addc.cc.u32 _s4, %0,  %8;\n\t"
        "addc.cc.u32 _s5, %1,  %9;\n\t"
        "addc.cc.u32 _s6, %2,  %10;\n\t"
        "addc.cc.u32 _s7, %3,  %11;\n\t"
        "addc.u32    _s8, 0,   0;\n\t"
        "sub.cc.u32  _s0, _s0, %16;\n\t"
        "subc.cc.u32 _s1, _s1, %17;\n\t"
        "subc.cc.u32 _s2, _s2, %18;\n\t"
        "subc.cc.u32 _s3, _s3, %19;\n\t"
        "subc.cc.u32 _s4, _s4, %20;\n\t"
        "subc.cc.u32 _s5, _s5, %21;\n\t"
        "subc.cc.u32 _s6, _s6, %22;\n\t"
        "subc.cc.u32 _s7, _s7, %23;\n\t"
        "subc.u32    _s8, _s8, 0;\n\t"
        /* U += M << 128 -> u4..u15 */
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
        : "+r"(u4), "+r"(u5), "+r"(u6), "+r"(u7),
          "+r"(u8), "+r"(u9), "+r"(u10), "+r"(u11),
          "+r"(u12), "+r"(u13), "+r"(u14), "+r"(u15)
        : "r"(u0), "r"(u1), "r"(u2), "r"(u3),
          "r"(p0), "r"(p1), "r"(p2), "r"(p3),
          "r"(p4), "r"(p5), "r"(p6), "r"(p7)
    );

    return fe_reduce_512_tpl<0>(u0, u1, u2, u3, u4, u5, u6, u7,
                                u8, u9, u10, u11, u12, u13, u14, u15);
}

#endif /* defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700) */

#endif /* KNG_CUDA_BLACKWELL_KARATSUBA_CUH */
