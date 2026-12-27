/* ============================================================================
 * BTCroo Puzzle #140 (p140-v4 Wormhole V2) — Wave64 RDNA 4 (gfx1201) Walk Kernels
 *
 * Compiled with:
 *   clang -target amdgcn-amd-amdhsa -mcpu=gfx1201 -mwavefrontsize64
 *         -mcode-object-version=5 -O3 -emit-llvm -c
 * Linked via llvm-link with Wave32 kng_hip_kernels.bc (single NT_AMDGPU_METADATA
 * note!) and Wave64 kng_rdna4_field.s via ld.lld -shared.
 *
 * Exported entrypoints (matching include/hip_abi.h & src/hip_backend.c):
 *   1. kng_rdna4_walk_asm_k1    (variant=2): Wave64 pure-ASM pipelined K1 calls
 *   2. kng_rdna4_walk_asm_comba (variant=3): Wave64 pure-ASM pipelined Comba calls
 *   3. kng_rdna4_walk_tuned     (variant=4): Wave64 zero-call inlined pipelined
 *      K1 (with kng_rdna4_field_inline_w64.h) + out-of-line Pass 2 & cold helpers
 *
 * Key Pass 3 (Wave64) RDNA 4 Optimizations:
 *   - Wave64 (`wavefront_size = 64`): halves I-cache/front-end/SALU power at
 *     304 W TDP, halves `s_wait_alu` stall penalty (2 slots vs 4), halves
 *     SafeGCD30 inversions (1 / 1,280 steps vs 1 / 640), and executes ALL
 *     butterfly `sg_lane < 16/8/4/2/1` stages as 1-cycle half-waves (`exec_hi=0`).
 *   - SADDR 32-bit VGPR offset loads/stores (`global_load_b128 vd, v_off, s[base]`)
 *     with loop induction (`tile_off +/-= tile_step`, `flag_off +/-= flag_step`)
 *     -> ZERO per-walker multiplies, shifts, or 64-bit pointer arithmetic!
 *   - Default `TH_LOAD_RT` / `TH_STORE_RT` on `wx`/`wlam`/`dl`/`flags`,
 *     `TH_LOAD_LU` on Pass 3 `pref`, `TH_LOAD_NT`/`TH_STORE_NT` on cold `w_rare`/`S0`.
 *   - Single-burst `s_clause` + `s_wait_loadcnt 0x3` -> `0x0` async `wlam`/`dl` overlap.
 *   - Exact 9,984 B LDS (`s_sg[1024]`, 2 Wave64s x 64 slots) -> 6 WGs/CU!
 * ============================================================================ */

#include "hip_abi.h"

_Static_assert(sizeof(kng_hip_params_t) == 112u, "kng_hip_params_t must be 112 bytes");
_Static_assert(sizeof(kng_dp_record_t) == 80u, "kng_dp_record_t must be 80 bytes");
_Static_assert(sizeof(kng_hip_output_ring_t) == 32u + 512u * 80u, "kng_hip_output_ring_t size");

#define KNG_LDS_PTR __attribute__((address_space(3)))
#define KNG_LDS_VAR __attribute__((address_space(3), loader_uninitialized))
#define KNG_DEV_INLINE static __inline__ __attribute__((always_inline))

#define K_SOL_LO       977u
#define KNG_P_INV30    0x12253531u

typedef uint32_t kng_u32x4_t __attribute__((ext_vector_type(4), aligned(16)));

typedef struct {
    uint32_t d[8];
} Fe256;

typedef struct {
    uint32_t w[6];
} S192;

#if defined(KNG_HAVE_INLINE_W64_H)
#  include "kng_rdna4_field_inline_w64.h"
#endif

/* ==================== External Wave64 Pure-ASM Field Functions (kng_rdna4_field.s) ==================== */

extern Fe256 kng_rdna4_fe_mul_k1(Fe256 a, Fe256 b);
extern Fe256 kng_rdna4_fe_sqr_k1(Fe256 a);
extern Fe256 kng_rdna4_fe_mul_comba(Fe256 a, Fe256 b);
extern Fe256 kng_rdna4_fe_sqr_comba(Fe256 a);

/* ==================== LDS Tables (Exact 9,984 B -> 6 WGs/CU in 64 KiB LDS) ==================== */

KNG_LDS_VAR static uint32_t tg_jx[416];   /* 8 limbs x 52 jumps = 1,664 B */
KNG_LDS_VAR static uint32_t tg_jy_s[848]; /* +jy [0..415], -jy [432..847] = 3,392 B */
KNG_LDS_VAR static uint32_t tg_jm[208];   /* 4 uint32s x 52 jumps = 832 B */
KNG_LDS_VAR static uint32_t s_sg[1024];   /* 8 limbs x 128 slots (2 Wave64s x 64) = 4,096 B */

/* ==================== Carry-Chain & Wave64 Helpers ==================== */

KNG_DEV_INLINE uint32_t uadd_carry(uint32_t a, uint32_t b, uint32_t *c_out) {
    return __builtin_addc(a, b, 0u, c_out);
}

KNG_DEV_INLINE uint32_t uadd_carry_in(uint32_t a, uint32_t b, uint32_t c_in, uint32_t *c_out) {
    return __builtin_addc(a, b, c_in, c_out);
}

KNG_DEV_INLINE uint32_t usub_borrow(uint32_t a, uint32_t b, uint32_t *bw_out) {
    return __builtin_subc(a, b, 0u, bw_out);
}

KNG_DEV_INLINE uint32_t usub_borrow_in(uint32_t a, uint32_t b, uint32_t bw_in, uint32_t *bw_out) {
    return __builtin_subc(a, b, bw_in, bw_out);
}

KNG_DEV_INLINE uint32_t u32_mulhi(uint32_t x, uint32_t y) {
    return (uint32_t)(((uint64_t)x * (uint64_t)y) >> 32u);
}

KNG_DEV_INLINE uint32_t sg_shuffle_xor(uint32_t val, uint32_t sg_lane, uint32_t mask) {
    return (uint32_t)__builtin_amdgcn_ds_bpermute((int)((sg_lane ^ mask) << 2u), (int)val);
}

KNG_DEV_INLINE Fe256 fe_sg_shuffle_xor(Fe256 v, uint32_t sg_lane, uint32_t mask) {
    Fe256 r;
    r.d[0] = sg_shuffle_xor(v.d[0], sg_lane, mask);
    r.d[1] = sg_shuffle_xor(v.d[1], sg_lane, mask);
    r.d[2] = sg_shuffle_xor(v.d[2], sg_lane, mask);
    r.d[3] = sg_shuffle_xor(v.d[3], sg_lane, mask);
    r.d[4] = sg_shuffle_xor(v.d[4], sg_lane, mask);
    r.d[5] = sg_shuffle_xor(v.d[5], sg_lane, mask);
    r.d[6] = sg_shuffle_xor(v.d[6], sg_lane, mask);
    r.d[7] = sg_shuffle_xor(v.d[7], sg_lane, mask);
    return r;
}

KNG_DEV_INLINE uint32_t sg_reduce_add_w64(uint32_t val, uint32_t sg_lane) {
    val += sg_shuffle_xor(val, sg_lane, 32u);
    val += sg_shuffle_xor(val, sg_lane, 16u);
    val += sg_shuffle_xor(val, sg_lane, 8u);
    val += sg_shuffle_xor(val, sg_lane, 4u);
    val += sg_shuffle_xor(val, sg_lane, 2u);
    val += sg_shuffle_xor(val, sg_lane, 1u);
    return val;
}

/* ==================== Clang-Scheduled Solinas Field Primitives ==================== */

KNG_DEV_INLINE Fe256 fe_zero(void) {
    Fe256 r = { { 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u } };
    return r;
}

KNG_DEV_INLINE Fe256 fe_one(void) {
    Fe256 r = { { 1u, 0u, 0u, 0u, 0u, 0u, 0u, 0u } };
    return r;
}

KNG_DEV_INLINE bool fe_is_zero(Fe256 a) {
    return (a.d[0] | a.d[1] | a.d[2] | a.d[3] | a.d[4] | a.d[5] | a.d[6] | a.d[7]) == 0u;
}

KNG_DEV_INLINE int32_t fe_cmp(Fe256 a, Fe256 b) {
    if (a.d[7] != b.d[7]) return (a.d[7] < b.d[7]) ? -1 : 1;
    if (a.d[6] != b.d[6]) return (a.d[6] < b.d[6]) ? -1 : 1;
    if (a.d[5] != b.d[5]) return (a.d[5] < b.d[5]) ? -1 : 1;
    if (a.d[4] != b.d[4]) return (a.d[4] < b.d[4]) ? -1 : 1;
    if (a.d[3] != b.d[3]) return (a.d[3] < b.d[3]) ? -1 : 1;
    if (a.d[2] != b.d[2]) return (a.d[2] < b.d[2]) ? -1 : 1;
    if (a.d[1] != b.d[1]) return (a.d[1] < b.d[1]) ? -1 : 1;
    if (a.d[0] != b.d[0]) return (a.d[0] < b.d[0]) ? -1 : 1;
    return 0;
}

KNG_DEV_INLINE bool fe_le_half_p(Fe256 y) {
    if (y.d[7] != 0x7FFFFFFFu) return y.d[7] < 0x7FFFFFFFu;
    if ((y.d[1] & y.d[2] & y.d[3] & y.d[4] & y.d[5] & y.d[6]) != 0xFFFFFFFFu) return true;
    return y.d[0] <= 0x7FFFFE17u;
}

KNG_DEV_INLINE Fe256 fe_norm(Fe256 a) {
    if (__builtin_expect(a.d[7] != 0xFFFFFFFFu, 1)) return a;
    if ((a.d[2] & a.d[3] & a.d[4] & a.d[5] & a.d[6]) != 0xFFFFFFFFu) return a;
    uint32_t c0 = 0u, c1 = 0u;
    uint32_t s0 = uadd_carry(a.d[0], K_SOL_LO, &c0);
    uint32_t s1 = uadd_carry_in(a.d[1], 1u, c0, &c1);
    if (c1 != 0u) {
        Fe256 r = { { s0, s1, 0u, 0u, 0u, 0u, 0u, 0u } };
        return r;
    }
    return a;
}

KNG_DEV_INLINE Fe256 fe_add(Fe256 a, Fe256 b) {
    uint32_t c = 0u;
    uint32_t r0 = uadd_carry(a.d[0], b.d[0], &c);
    uint32_t r1 = uadd_carry_in(a.d[1], b.d[1], c, &c);
    uint32_t r2 = uadd_carry_in(a.d[2], b.d[2], c, &c);
    uint32_t r3 = uadd_carry_in(a.d[3], b.d[3], c, &c);
    uint32_t r4 = uadd_carry_in(a.d[4], b.d[4], c, &c);
    uint32_t r5 = uadd_carry_in(a.d[5], b.d[5], c, &c);
    uint32_t r6 = uadd_carry_in(a.d[6], b.d[6], c, &c);
    uint32_t r7 = uadd_carry_in(a.d[7], b.d[7], c, &c);

    uint32_t m = 0u - c;
    uint32_t fc = 0u;
    r0 = uadd_carry(r0, K_SOL_LO & m, &fc);
    r1 = uadd_carry_in(r1, c, fc, &fc);
    if (__builtin_expect(fc != 0u, 0)) {
        r2 = uadd_carry(r2, fc, &fc);
        r3 = uadd_carry(r3, fc, &fc);
        r4 = uadd_carry(r4, fc, &fc);
        r5 = uadd_carry(r5, fc, &fc);
        r6 = uadd_carry(r6, fc, &fc);
        r7 = uadd_carry(r7, fc, &fc);
        if (fc != 0u) {
            uint32_t fc2 = 0u;
            r0 = uadd_carry(r0, K_SOL_LO, &fc2);
            r1 = r1 + 1u + fc2;
        }
    }
    Fe256 r = { { r0, r1, r2, r3, r4, r5, r6, r7 } };
    return r;
}

KNG_DEV_INLINE Fe256 fe_sub(Fe256 a, Fe256 b) {
    uint32_t bw = 0u;
    uint32_t r0 = usub_borrow(a.d[0], b.d[0], &bw);
    uint32_t r1 = usub_borrow_in(a.d[1], b.d[1], bw, &bw);
    uint32_t r2 = usub_borrow_in(a.d[2], b.d[2], bw, &bw);
    uint32_t r3 = usub_borrow_in(a.d[3], b.d[3], bw, &bw);
    uint32_t r4 = usub_borrow_in(a.d[4], b.d[4], bw, &bw);
    uint32_t r5 = usub_borrow_in(a.d[5], b.d[5], bw, &bw);
    uint32_t r6 = usub_borrow_in(a.d[6], b.d[6], bw, &bw);
    uint32_t r7 = usub_borrow_in(a.d[7], b.d[7], bw, &bw);

    uint32_t m = 0u - bw;
    uint32_t qb = 0u;
    r0 = usub_borrow(r0, K_SOL_LO & m, &qb);
    r1 = usub_borrow_in(r1, bw, qb, &qb);
    if (__builtin_expect(qb != 0u, 0)) {
        r2 = usub_borrow(r2, qb, &qb);
        r3 = usub_borrow(r3, qb, &qb);
        r4 = usub_borrow(r4, qb, &qb);
        r5 = usub_borrow(r5, qb, &qb);
        r6 = usub_borrow(r6, qb, &qb);
        r7 = usub_borrow(r7, qb, &qb);
        if (qb != 0u) {
            uint32_t qb2 = 0u;
            r0 = usub_borrow(r0, K_SOL_LO, &qb2);
            r1 = r1 - 1u - qb2;
        }
    }
    Fe256 r = { { r0, r1, r2, r3, r4, r5, r6, r7 } };
    return r;
}

KNG_DEV_INLINE Fe256 fe_cneg(Fe256 a, bool do_neg) {
    bool act = do_neg && !fe_is_zero(a);
    uint32_t bw = 0u;
    uint32_t n0 = usub_borrow(0xFFFFFC2Fu, a.d[0], &bw);
    uint32_t n1 = usub_borrow_in(0xFFFFFFFEu, a.d[1], bw, &bw);
    uint32_t n2 = usub_borrow_in(0xFFFFFFFFu, a.d[2], bw, &bw);
    uint32_t n3 = usub_borrow_in(0xFFFFFFFFu, a.d[3], bw, &bw);
    uint32_t n4 = usub_borrow_in(0xFFFFFFFFu, a.d[4], bw, &bw);
    uint32_t n5 = usub_borrow_in(0xFFFFFFFFu, a.d[5], bw, &bw);
    uint32_t n6 = usub_borrow_in(0xFFFFFFFFu, a.d[6], bw, &bw);
    uint32_t n7 = 0xFFFFFFFFu - a.d[7] - bw;
    Fe256 r;
    r.d[0] = act ? n0 : a.d[0]; r.d[1] = act ? n1 : a.d[1];
    r.d[2] = act ? n2 : a.d[2]; r.d[3] = act ? n3 : a.d[3];
    r.d[4] = act ? n4 : a.d[4]; r.d[5] = act ? n5 : a.d[5];
    r.d[6] = act ? n6 : a.d[6]; r.d[7] = act ? n7 : a.d[7];
    return r;
}

KNG_DEV_INLINE kng_u32x4_t dl_step_update(kng_u32x4_t old_dl, kng_u32x4_t jm_jt, uint32_t raw_neg) {
    uint32_t dc = 0u;
    uint32_t dl0 = uadd_carry(old_dl[0], jm_jt[0], &dc);
    uint32_t dl1 = uadd_carry_in(old_dl[1], jm_jt[1], dc, &dc);
    uint32_t dl2 = uadd_carry_in(old_dl[2], jm_jt[2], dc, &dc);
    uint32_t dl3 = old_dl[3] + jm_jt[3] + dc;
    uint32_t nmask = 0u - raw_neg;
    dl0 = uadd_carry(dl0 ^ nmask, raw_neg, &dc);
    dl1 = uadd_carry(dl1 ^ nmask, dc, &dc);
    dl2 = uadd_carry(dl2 ^ nmask, dc, &dc);
    dl3 = (dl3 ^ nmask) + dc;
    kng_u32x4_t out = { dl0, dl1, dl2, dl3 };
    return out;
}

/* ==================== 1-Level Subtractive Karatsuba (for kng_rdna4_walk_tuned) ==================== */

KNG_DEV_INLINE void kng_mul128_c(
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1, uint32_t b2, uint32_t b3,
    uint32_t *z0, uint32_t *z1, uint32_t *z2, uint32_t *z3,
    uint32_t *z4, uint32_t *z5, uint32_t *z6, uint32_t *z7
) {
    uint64_t aw, p, c;
    uint32_t r0, r1, r2, r3, r4, r5, r6, r7;

    aw = (uint64_t)a0;
    p = aw * (uint64_t)b0;     r0 = (uint32_t)p; c = p >> 32u;
    p = aw * (uint64_t)b1 + c; r1 = (uint32_t)p; c = p >> 32u;
    p = aw * (uint64_t)b2 + c; r2 = (uint32_t)p; c = p >> 32u;
    p = aw * (uint64_t)b3 + c; r3 = (uint32_t)p; r4 = (uint32_t)(p >> 32u);

    aw = (uint64_t)a1;
    p = aw * (uint64_t)b0 + (uint64_t)r1;       r1 = (uint32_t)p; c = p >> 32u;
    p = aw * (uint64_t)b1 + ((uint64_t)r2 + c); r2 = (uint32_t)p; c = p >> 32u;
    p = aw * (uint64_t)b2 + ((uint64_t)r3 + c); r3 = (uint32_t)p; c = p >> 32u;
    p = aw * (uint64_t)b3 + ((uint64_t)r4 + c); r4 = (uint32_t)p; r5 = (uint32_t)(p >> 32u);

    aw = (uint64_t)a2;
    p = aw * (uint64_t)b0 + (uint64_t)r2;       r2 = (uint32_t)p; c = p >> 32u;
    p = aw * (uint64_t)b1 + ((uint64_t)r3 + c); r3 = (uint32_t)p; c = p >> 32u;
    p = aw * (uint64_t)b2 + ((uint64_t)r4 + c); r4 = (uint32_t)p; c = p >> 32u;
    p = aw * (uint64_t)b3 + ((uint64_t)r5 + c); r5 = (uint32_t)p; r6 = (uint32_t)(p >> 32u);

    aw = (uint64_t)a3;
    p = aw * (uint64_t)b0 + (uint64_t)r3;       r3 = (uint32_t)p; c = p >> 32u;
    p = aw * (uint64_t)b1 + ((uint64_t)r4 + c); r4 = (uint32_t)p; c = p >> 32u;
    p = aw * (uint64_t)b2 + ((uint64_t)r5 + c); r5 = (uint32_t)p; c = p >> 32u;
    p = aw * (uint64_t)b3 + ((uint64_t)r6 + c); r6 = (uint32_t)p; r7 = (uint32_t)(p >> 32u);

    *z0 = r0; *z1 = r1; *z2 = r2; *z3 = r3;
    *z4 = r4; *z5 = r5; *z6 = r6; *z7 = r7;
}

KNG_DEV_INLINE void kng_sqr128_c(
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t *z0, uint32_t *z1, uint32_t *z2, uint32_t *z3,
    uint32_t *z4, uint32_t *z5, uint32_t *z6, uint32_t *z7
) {
    uint64_t aw, p, c;
    aw = (uint64_t)a0;
    p = aw * (uint64_t)a1;     uint32_t t1 = (uint32_t)p; c = p >> 32u;
    p = aw * (uint64_t)a2 + c; uint32_t t2 = (uint32_t)p; c = p >> 32u;
    p = aw * (uint64_t)a3 + c; uint32_t t3 = (uint32_t)p; uint32_t t4 = (uint32_t)(p >> 32u);

    aw = (uint64_t)a1;
    p = aw * (uint64_t)a2 + (uint64_t)t3;       t3 = (uint32_t)p; c = p >> 32u;
    p = aw * (uint64_t)a3 + ((uint64_t)t4 + c); t4 = (uint32_t)p; uint32_t t5 = (uint32_t)(p >> 32u);

    p = (uint64_t)a2 * (uint64_t)a3 + (uint64_t)t5; t5 = (uint32_t)p; uint32_t t6 = (uint32_t)(p >> 32u);

    uint32_t t7 = t6 >> 31u;
    t6 = (t6 << 1u) | (t5 >> 31u);
    t5 = (t5 << 1u) | (t4 >> 31u);
    t4 = (t4 << 1u) | (t3 >> 31u);
    t3 = (t3 << 1u) | (t2 >> 31u);
    t2 = (t2 << 1u) | (t1 >> 31u);
    t1 = (t1 << 1u);

    uint64_t d;
    d = (uint64_t)a0 * (uint64_t)a0;                 *z0 = (uint32_t)d; d >>= 32u;
    d += (uint64_t)t1;                               *z1 = (uint32_t)d; d >>= 32u;
    d += (uint64_t)a1 * (uint64_t)a1 + (uint64_t)t2; *z2 = (uint32_t)d; d >>= 32u;
    d += (uint64_t)t3;                               *z3 = (uint32_t)d; d >>= 32u;
    d += (uint64_t)a2 * (uint64_t)a2 + (uint64_t)t4; *z4 = (uint32_t)d; d >>= 32u;
    d += (uint64_t)t5;                               *z5 = (uint32_t)d; d >>= 32u;
    d += (uint64_t)a3 * (uint64_t)a3 + (uint64_t)t6; *z6 = (uint32_t)d; d >>= 32u;
    *z7 = (uint32_t)((uint64_t)t7 + d);
}

#if !defined(KNG_HAVE_INLINE_W64_H)
KNG_DEV_INLINE Fe256 fe_reduce_512_c(
    uint32_t t0, uint32_t t1, uint32_t t2,  uint32_t t3,
    uint32_t t4, uint32_t t5, uint32_t t6,  uint32_t t7,
    uint32_t t8, uint32_t t9, uint32_t t10, uint32_t t11,
    uint32_t t12, uint32_t t13, uint32_t t14, uint32_t t15
) {
    const uint64_t K977 = 977ULL;
    uint64_t v, c;
    v = (uint64_t)t0 + (uint64_t)t8  * K977;      uint32_t r0 = (uint32_t)v; c = v >> 32u;
    v = (uint64_t)t1 + (uint64_t)t9  * K977 + c;  uint32_t r1 = (uint32_t)v; c = v >> 32u;
    v = (uint64_t)t2 + (uint64_t)t10 * K977 + c;  uint32_t r2 = (uint32_t)v; c = v >> 32u;
    v = (uint64_t)t3 + (uint64_t)t11 * K977 + c;  uint32_t r3 = (uint32_t)v; c = v >> 32u;
    v = (uint64_t)t4 + (uint64_t)t12 * K977 + c;  uint32_t r4 = (uint32_t)v; c = v >> 32u;
    v = (uint64_t)t5 + (uint64_t)t13 * K977 + c;  uint32_t r5 = (uint32_t)v; c = v >> 32u;
    v = (uint64_t)t6 + (uint64_t)t14 * K977 + c;  uint32_t r6 = (uint32_t)v; c = v >> 32u;
    v = (uint64_t)t7 + (uint64_t)t15 * K977 + c;  uint32_t r7 = (uint32_t)v; uint32_t c_hi = (uint32_t)(v >> 32u);

    uint32_t cw = 0u;
    r1 = uadd_carry(r1, t8, &cw);
    r2 = uadd_carry_in(r2, t9,  cw, &cw);
    r3 = uadd_carry_in(r3, t10, cw, &cw);
    r4 = uadd_carry_in(r4, t11, cw, &cw);
    r5 = uadd_carry_in(r5, t12, cw, &cw);
    r6 = uadd_carry_in(r6, t13, cw, &cw);
    r7 = uadd_carry_in(r7, t14, cw, &cw);

    uint64_t hi = (uint64_t)c_hi + (uint64_t)t15 + (uint64_t)cw;
    uint64_t f = (uint64_t)r0 + hi * K977; r0 = (uint32_t)f;
    f = (f >> 32u) + (uint64_t)r1 + hi;    r1 = (uint32_t)f;
    uint32_t c32 = (uint32_t)(f >> 32u);

    uint32_t nf = 0u;
    r2 = uadd_carry(r2, c32, &nf);
    if (__builtin_expect(nf != 0u, 0)) {
        r3 = uadd_carry(r3, nf, &nf);
        r4 = uadd_carry(r4, nf, &nf);
        r5 = uadd_carry(r5, nf, &nf);
        r6 = uadd_carry(r6, nf, &nf);
        r7 = uadd_carry(r7, nf, &nf);
        if (nf != 0u) {
            r0 = uadd_carry(r0, K_SOL_LO, &nf);
            r1 = uadd_carry_in(r1, 1u, nf, &nf);
            r2 = uadd_carry(r2, nf, &nf);
            r3 = uadd_carry(r3, nf, &nf);
            r4 = uadd_carry(r4, nf, &nf);
            r5 = uadd_carry(r5, nf, &nf);
            r6 = uadd_carry(r6, nf, &nf);
            r7 = r7 + nf;
        }
    }
    Fe256 r = { { r0, r1, r2, r3, r4, r5, r6, r7 } };
    return r;
}

KNG_DEV_INLINE void kng_abs_diff128_c(
    uint32_t xh0, uint32_t xh1, uint32_t xh2, uint32_t xh3,
    uint32_t xl0, uint32_t xl1, uint32_t xl2, uint32_t xl3,
    uint32_t *d0, uint32_t *d1, uint32_t *d2, uint32_t *d3, uint32_t *br_out
) {
    uint32_t bw = 0u;
    uint32_t t0 = usub_borrow(xh0, xl0, &bw);
    uint32_t t1 = usub_borrow_in(xh1, xl1, bw, &bw);
    uint32_t t2 = usub_borrow_in(xh2, xl2, bw, &bw);
    uint32_t t3 = usub_borrow_in(xh3, xl3, bw, &bw);
    uint32_t br = 0u - bw;
    t0 ^= br; t1 ^= br; t2 ^= br; t3 ^= br;
    uint32_t c = 0u;
    *d0 = uadd_carry(t0, bw, &c);
    *d1 = uadd_carry(t1, c, &c);
    *d2 = uadd_carry(t2, c, &c);
    *d3 = t3 + c;
    *br_out = br;
}
#endif

KNG_DEV_INLINE Fe256 fe_mul_k1_c(Fe256 a, Fe256 b) {
    uint32_t da0, da1, da2, da3, db0, db1, db2, db3;
#if defined(KNG_HAVE_INLINE_W64_H)
    uint64_t inv;
    kng_abs_diff128_pair_w64_asm(
        a.d[4], a.d[5], a.d[6], a.d[7], a.d[0], a.d[1], a.d[2], a.d[3],
        b.d[4], b.d[5], b.d[6], b.d[7], b.d[0], b.d[1], b.d[2], b.d[3],
        &da0, &da1, &da2, &da3, &db0, &db1, &db2, &db3, &inv
    );
#else
    uint32_t br_a, br_b, inv;
    kng_abs_diff128_c(a.d[4], a.d[5], a.d[6], a.d[7], a.d[0], a.d[1], a.d[2], a.d[3],
                      &da0, &da1, &da2, &da3, &br_a);
    kng_abs_diff128_c(b.d[4], b.d[5], b.d[6], b.d[7], b.d[0], b.d[1], b.d[2], b.d[3],
                      &db0, &db1, &db2, &db3, &br_b);
    inv = ~(br_a ^ br_b);
#endif
    uint32_t t0, t1, t2, t3, t4, t5, t6, t7;
    uint32_t t8, t9, t10, t11, t12, t13, t14, t15;
    uint32_t p0, p1, p2, p3, p4, p5, p6, p7;
#if defined(KNG_HAVE_INLINE_W64_H)
    kng_mul128_c(a.d[0], a.d[1], a.d[2], a.d[3], b.d[0], b.d[1], b.d[2], b.d[3],
                 &t0, &t1, &t2, &t3, &t4, &t5, &t6, &t7);
    kng_mul128_c(a.d[4], a.d[5], a.d[6], a.d[7], b.d[4], b.d[5], b.d[6], b.d[7],
                 &t8, &t9, &t10, &t11, &t12, &t13, &t14, &t15);
    kng_mul128_c(da0, da1, da2, da3, db0, db1, db2, db3,
                 &p0, &p1, &p2, &p3, &p4, &p5, &p6, &p7);

    return kng_karatsuba_finish_w64_asm(
        t0, t1, t2, t3, t4, t5, t6, t7,
        t8, t9, t10, t11, t12, t13, t14, t15,
        p0, p1, p2, p3, p4, p5, p6, p7, inv
    );
#else
    kng_mul128_c(a.d[0], a.d[1], a.d[2], a.d[3], b.d[0], b.d[1], b.d[2], b.d[3],
                 &t0, &t1, &t2, &t3, &t4, &t5, &t6, &t7);
    kng_mul128_c(a.d[4], a.d[5], a.d[6], a.d[7], b.d[4], b.d[5], b.d[6], b.d[7],
                 &t8, &t9, &t10, &t11, &t12, &t13, &t14, &t15);
    kng_mul128_c(da0, da1, da2, da3, db0, db1, db2, db3,
                 &p0, &p1, &p2, &p3, &p4, &p5, &p6, &p7);
    uint32_t c = 0u;
    uint32_t s0 = uadd_carry(t0, t8, &c);
    uint32_t s1 = uadd_carry_in(t1, t9,  c, &c);
    uint32_t s2 = uadd_carry_in(t2, t10, c, &c);
    uint32_t s3 = uadd_carry_in(t3, t11, c, &c);
    uint32_t s4 = uadd_carry_in(t4, t12, c, &c);
    uint32_t s5 = uadd_carry_in(t5, t13, c, &c);
    uint32_t s6 = uadd_carry_in(t6, t14, c, &c);
    uint32_t s7 = uadd_carry_in(t7, t15, c, &c);
    uint32_t s8 = c;

    c = inv & 1u;
    s0 = uadd_carry_in(s0, p0 ^ inv, c, &c);
    s1 = uadd_carry_in(s1, p1 ^ inv, c, &c);
    s2 = uadd_carry_in(s2, p2 ^ inv, c, &c);
    s3 = uadd_carry_in(s3, p3 ^ inv, c, &c);
    s4 = uadd_carry_in(s4, p4 ^ inv, c, &c);
    s5 = uadd_carry_in(s5, p5 ^ inv, c, &c);
    s6 = uadd_carry_in(s6, p6 ^ inv, c, &c);
    s7 = uadd_carry_in(s7, p7 ^ inv, c, &c);
    s8 = s8 + inv + c;

    t4  = uadd_carry(t4, s0, &c);
    t5  = uadd_carry_in(t5,  s1, c, &c);
    t6  = uadd_carry_in(t6,  s2, c, &c);
    t7  = uadd_carry_in(t7,  s3, c, &c);
    t8  = uadd_carry_in(t8,  s4, c, &c);
    t9  = uadd_carry_in(t9,  s5, c, &c);
    t10 = uadd_carry_in(t10, s6, c, &c);
    t11 = uadd_carry_in(t11, s7, c, &c);
    t12 = uadd_carry_in(t12, s8, c, &c);
    t13 = uadd_carry(t13, c, &c);
    t14 = uadd_carry(t14, c, &c);
    t15 = t15 + c;

    return fe_reduce_512_c(t0, t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11, t12, t13, t14, t15);
#endif
}

KNG_DEV_INLINE Fe256 fe_sqr_k1_c(Fe256 a) {
    uint32_t da0, da1, da2, da3;
#if defined(KNG_HAVE_INLINE_W64_H)
    kng_abs_diff128_w64_asm(a.d[4], a.d[5], a.d[6], a.d[7], a.d[0], a.d[1], a.d[2], a.d[3],
                            &da0, &da1, &da2, &da3);
#else
    uint32_t br_a;
    kng_abs_diff128_c(a.d[4], a.d[5], a.d[6], a.d[7], a.d[0], a.d[1], a.d[2], a.d[3],
                      &da0, &da1, &da2, &da3, &br_a);
#endif
    uint32_t t0, t1, t2, t3, t4, t5, t6, t7;
    uint32_t t8, t9, t10, t11, t12, t13, t14, t15;
    uint32_t p0, p1, p2, p3, p4, p5, p6, p7;
#if defined(KNG_HAVE_INLINE_W64_H)
    kng_sqr128_c(a.d[0], a.d[1], a.d[2], a.d[3], &t0, &t1, &t2, &t3, &t4, &t5, &t6, &t7);
    kng_sqr128_c(a.d[4], a.d[5], a.d[6], a.d[7], &t8, &t9, &t10, &t11, &t12, &t13, &t14, &t15);
    kng_sqr128_c(da0, da1, da2, da3, &p0, &p1, &p2, &p3, &p4, &p5, &p6, &p7);

    return kng_karatsuba_finish_sub_w64_asm(
        t0, t1, t2, t3, t4, t5, t6, t7,
        t8, t9, t10, t11, t12, t13, t14, t15,
        p0, p1, p2, p3, p4, p5, p6, p7
    );
#else
    kng_sqr128_c(a.d[0], a.d[1], a.d[2], a.d[3], &t0, &t1, &t2, &t3, &t4, &t5, &t6, &t7);
    kng_sqr128_c(a.d[4], a.d[5], a.d[6], a.d[7], &t8, &t9, &t10, &t11, &t12, &t13, &t14, &t15);
    kng_sqr128_c(da0, da1, da2, da3, &p0, &p1, &p2, &p3, &p4, &p5, &p6, &p7);
    uint32_t c = 0u;
    uint32_t s0 = uadd_carry(t0, t8, &c);
    uint32_t s1 = uadd_carry_in(t1, t9,  c, &c);
    uint32_t s2 = uadd_carry_in(t2, t10, c, &c);
    uint32_t s3 = uadd_carry_in(t3, t11, c, &c);
    uint32_t s4 = uadd_carry_in(t4, t12, c, &c);
    uint32_t s5 = uadd_carry_in(t5, t13, c, &c);
    uint32_t s6 = uadd_carry_in(t6, t14, c, &c);
    uint32_t s7 = uadd_carry_in(t7, t15, c, &c);
    uint32_t s8 = c;

    uint32_t bw = 0u;
    s0 = usub_borrow(s0, p0, &bw);
    s1 = usub_borrow_in(s1, p1, bw, &bw);
    s2 = usub_borrow_in(s2, p2, bw, &bw);
    s3 = usub_borrow_in(s3, p3, bw, &bw);
    s4 = usub_borrow_in(s4, p4, bw, &bw);
    s5 = usub_borrow_in(s5, p5, bw, &bw);
    s6 = usub_borrow_in(s6, p6, bw, &bw);
    s7 = usub_borrow_in(s7, p7, bw, &bw);
    s8 = s8 - bw;

    t4  = uadd_carry(t4, s0, &c);
    t5  = uadd_carry_in(t5,  s1, c, &c);
    t6  = uadd_carry_in(t6,  s2, c, &c);
    t7  = uadd_carry_in(t7,  s3, c, &c);
    t8  = uadd_carry_in(t8,  s4, c, &c);
    t9  = uadd_carry_in(t9,  s5, c, &c);
    t10 = uadd_carry_in(t10, s6, c, &c);
    t11 = uadd_carry_in(t11, s7, c, &c);
    t12 = uadd_carry_in(t12, s8, c, &c);
    t13 = uadd_carry(t13, c, &c);
    t14 = uadd_carry(t14, c, &c);
    t15 = t15 + c;

    return fe_reduce_512_c(t0, t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11, t12, t13, t14, t15);
#endif
}

/* ==================== RDNA 4 (gfx1201) SADDR 32-bit Offset Async Memory Ops ==================== */

/* Pass 1 single-burst SADDR load: flags + wx_lo + wx_hi (default TH_LOAD_RT!) */
KNG_DEV_INLINE void pass1_load_flags_wx_saddr(
    uint64_t fbase, uint32_t foff, uint64_t wbase, uint32_t toff,
    uint32_t *out_flags, Fe256 *out_wx
) {
    uint32_t fl;
    kng_u32x4_t wx0, wx1;
    __asm__ __volatile__(
        "s_clause 0x2\n\t"
        "global_load_b32  %[fl],  %[fo], %[fb]\n\t"
        "global_load_b128 %[wx0], %[to], %[wb]\n\t"
        "global_load_b128 %[wx1], %[to], %[wb] offset:512\n\t"
        "s_wait_loadcnt 0x0"
        : [fl] "=&v"(fl), [wx0] "=&v"(wx0), [wx1] "=&v"(wx1)
        : [fb] "s"(fbase), [fo] "v"(foff), [wb] "s"(wbase), [to] "v"(toff)
        : "memory"
    );
    *out_flags = fl;
    Fe256 wx = { { wx0[0], wx0[1], wx0[2], wx0[3], wx1[0], wx1[1], wx1[2], wx1[3] } };
    *out_wx = wx;
}

/* Pass 3 single-burst 8-load SADDR async issue (b > 0):
 * Default TH_LOAD_RT on flags/wx/wlam/dl, TH_LOAD_LU on pref -> s_wait_loadcnt 0x3! */
KNG_DEV_INLINE void pass3_load_burst_gt0_saddr(
    uint64_t fbase, uint32_t foff, uint64_t wbase, uint32_t toff,
    uint32_t *out_flags, Fe256 *out_wx, Fe256 *out_pref,
    kng_u32x4_t *out_wlam_lo, kng_u32x4_t *out_wlam_hi, kng_u32x4_t *out_dl
) {
    uint32_t fl;
    kng_u32x4_t wx0, wx1, pr0, pr1, lm0, lm1, dl;
    __asm__ __volatile__(
        "s_clause 0x7\n\t"
        "global_load_b32  %[fl],  %[fo], %[fb]\n\t"
        "global_load_b128 %[wx0], %[to], %[wb]\n\t"
        "global_load_b128 %[wx1], %[to], %[wb] offset:512\n\t"
        "global_load_b128 %[pr0], %[to], %[wb] offset:2560 th:TH_LOAD_LU\n\t"
        "global_load_b128 %[pr1], %[to], %[wb] offset:3072 th:TH_LOAD_LU\n\t"
        "global_load_b128 %[lm0], %[to], %[wb] offset:1024\n\t"
        "global_load_b128 %[lm1], %[to], %[wb] offset:1536\n\t"
        "global_load_b128 %[dl],  %[to], %[wb] offset:2048\n\t"
        "s_wait_loadcnt 0x3"
        : [fl] "=&v"(fl),
          [wx0] "=&v"(wx0), [wx1] "=&v"(wx1),
          [pr0] "=&v"(pr0), [pr1] "=&v"(pr1),
          [lm0] "=&v"(lm0), [lm1] "=&v"(lm1),
          [dl]  "=&v"(dl)
        : [fb] "s"(fbase), [fo] "v"(foff), [wb] "s"(wbase), [to] "v"(toff)
        : "memory"
    );
    *out_flags = fl;
    Fe256 wx = { { wx0[0], wx0[1], wx0[2], wx0[3], wx1[0], wx1[1], wx1[2], wx1[3] } };
    Fe256 pr = { { pr0[0], pr0[1], pr0[2], pr0[3], pr1[0], pr1[1], pr1[2], pr1[3] } };
    *out_wx = wx;
    *out_pref = pr;
    *out_wlam_lo = lm0;
    *out_wlam_hi = lm1;
    *out_dl = dl;
}

/* Pass 3 single-burst 6-load SADDR async issue (b == 0) */
KNG_DEV_INLINE void pass3_load_burst_eq0_saddr(
    uint64_t fbase, uint32_t foff, uint64_t wbase, uint32_t toff,
    uint32_t *out_flags, Fe256 *out_wx,
    kng_u32x4_t *out_wlam_lo, kng_u32x4_t *out_wlam_hi, kng_u32x4_t *out_dl
) {
    uint32_t fl;
    kng_u32x4_t wx0, wx1, lm0, lm1, dl;
    __asm__ __volatile__(
        "s_clause 0x5\n\t"
        "global_load_b32  %[fl],  %[fo], %[fb]\n\t"
        "global_load_b128 %[wx0], %[to], %[wb]\n\t"
        "global_load_b128 %[wx1], %[to], %[wb] offset:512\n\t"
        "global_load_b128 %[lm0], %[to], %[wb] offset:1024\n\t"
        "global_load_b128 %[lm1], %[to], %[wb] offset:1536\n\t"
        "global_load_b128 %[dl],  %[to], %[wb] offset:2048\n\t"
        "s_wait_loadcnt 0x3"
        : [fl] "=&v"(fl),
          [wx0] "=&v"(wx0), [wx1] "=&v"(wx1),
          [lm0] "=&v"(lm0), [lm1] "=&v"(lm1),
          [dl]  "=&v"(dl)
        : [fb] "s"(fbase), [fo] "v"(foff), [wb] "s"(wbase), [to] "v"(toff)
        : "memory"
    );
    *out_flags = fl;
    Fe256 wx = { { wx0[0], wx0[1], wx0[2], wx0[3], wx1[0], wx1[1], wx1[2], wx1[3] } };
    *out_wx = wx;
    *out_wlam_lo = lm0;
    *out_wlam_hi = lm1;
    *out_dl = dl;
}

/* Complete async wlam + dl loads before first consumption */
KNG_DEV_INLINE void pass3_wait_wlam_dl(
    kng_u32x4_t *wlam_lo, kng_u32x4_t *wlam_hi, kng_u32x4_t *dl
) {
    __asm__ __volatile__(
        "s_wait_loadcnt 0x0"
        : "+v"(*wlam_lo), "+v"(*wlam_hi), "+v"(*dl)
        :
        : "memory"
    );
}

/* SADDR regular-temporal store for Pass 1 pref */
KNG_DEV_INLINE void whot_store_pref_saddr(uint64_t wbase, uint32_t toff, Fe256 a) {
    kng_u32x4_t lo = { a.d[0], a.d[1], a.d[2], a.d[3] };
    kng_u32x4_t hi = { a.d[4], a.d[5], a.d[6], a.d[7] };
    __asm__ __volatile__(
        "s_clause 0x1\n\t"
        "global_store_b128 %[to], %[lo], %[wb] offset:2560\n\t"
        "global_store_b128 %[to], %[hi], %[wb] offset:3072"
        :
        : [wb] "s"(wbase), [to] "v"(toff), [lo] "v"(lo), [hi] "v"(hi)
        : "memory"
    );
}

/* Batched SADDR default TH_STORE_RT writeback of wx, wlam, dl, and flags */
KNG_DEV_INLINE void whot_store_state_flags_saddr(
    uint64_t wbase, uint32_t toff, uint64_t fbase, uint32_t foff,
    Fe256 wx, Fe256 wlam, kng_u32x4_t dl, uint32_t flags
) {
    kng_u32x4_t wx_lo  = { wx.d[0], wx.d[1], wx.d[2], wx.d[3] };
    kng_u32x4_t wx_hi  = { wx.d[4], wx.d[5], wx.d[6], wx.d[7] };
    kng_u32x4_t lam_lo = { wlam.d[0], wlam.d[1], wlam.d[2], wlam.d[3] };
    kng_u32x4_t lam_hi = { wlam.d[4], wlam.d[5], wlam.d[6], wlam.d[7] };
    __asm__ __volatile__(
        "s_clause 0x5\n\t"
        "global_store_b128 %[to], %[wx0], %[wb]\n\t"
        "global_store_b128 %[to], %[wx1], %[wb] offset:512\n\t"
        "global_store_b128 %[to], %[lm0], %[wb] offset:1024\n\t"
        "global_store_b128 %[to], %[lm1], %[wb] offset:1536\n\t"
        "global_store_b128 %[to], %[dl],  %[wb] offset:2048\n\t"
        "global_store_b32  %[fo], %[fl],  %[fb]"
        :
        : [wb] "s"(wbase), [to] "v"(toff), [fb] "s"(fbase), [fo] "v"(foff),
          [wx0] "v"(wx_lo), [wx1] "v"(wx_hi),
          [lm0] "v"(lam_lo), [lm1] "v"(lam_hi),
          [dl] "v"(dl), [fl] "v"(flags)
        : "memory"
    );
}

KNG_DEV_INLINE void meta_flags_store_saddr(uint64_t fbase, uint32_t foff, uint32_t val) {
    __asm__ __volatile__(
        "global_store_b32 %[fo], %[val], %[fb]"
        :
        : [fb] "s"(fbase), [fo] "v"(foff), [val] "v"(val)
        : "memory"
    );
}

KNG_DEV_INLINE uint32_t meta_rare_load_nt(const uint32_t *meta, uint32_t plane, uint32_t stride, uint32_t idx) {
    uint64_t addr = (uint64_t)meta + ((uint64_t)plane * (uint64_t)stride + (uint64_t)idx) * 4ULL;
    uint32_t val;
    __asm__ __volatile__(
        "global_load_b32 %[val], %[addr], off th:TH_LOAD_NT\n\t"
        "s_wait_loadcnt 0x0"
        : [val] "=&v"(val)
        : [addr] "v"(addr)
        : "memory"
    );
    return val;
}

KNG_DEV_INLINE void meta_rare_store_nt(uint32_t *meta, uint32_t plane, uint32_t stride, uint32_t idx, uint32_t val) {
    uint64_t addr = (uint64_t)meta + ((uint64_t)plane * (uint64_t)stride + (uint64_t)idx) * 4ULL;
    __asm__ __volatile__(
        "global_store_b32 %[addr], %[val], off th:TH_STORE_NT"
        :
        : [addr] "v"(addr), [val] "v"(val)
        : "memory"
    );
}

/* ==================== LDS Accessors (s_sg stride = 128) ==================== */

KNG_DEV_INLINE Fe256 lds_load_jx(KNG_LDS_PTR const uint32_t *lds_jx, uint32_t j) {
    Fe256 r = { {
        lds_jx[  0u + j], lds_jx[ 52u + j], lds_jx[104u + j], lds_jx[156u + j],
        lds_jx[208u + j], lds_jx[260u + j], lds_jx[312u + j], lds_jx[364u + j]
    } };
    return r;
}

KNG_DEV_INLINE Fe256 lds_load_jy(KNG_LDS_PTR const uint32_t *lds_jy_s, uint32_t j) {
    Fe256 r = { {
        lds_jy_s[  0u + j], lds_jy_s[ 52u + j], lds_jy_s[104u + j], lds_jy_s[156u + j],
        lds_jy_s[208u + j], lds_jy_s[260u + j], lds_jy_s[312u + j], lds_jy_s[364u + j]
    } };
    return r;
}

KNG_DEV_INLINE Fe256 lds_load_jy_s(KNG_LDS_PTR const uint32_t *lds_jy_s, uint32_t j, uint32_t neg_bit) {
    uint32_t o = neg_bit * 432u + j;
    Fe256 r = { {
        lds_jy_s[  0u + o], lds_jy_s[ 52u + o], lds_jy_s[104u + o], lds_jy_s[156u + o],
        lds_jy_s[208u + o], lds_jy_s[260u + o], lds_jy_s[312u + o], lds_jy_s[364u + o]
    } };
    return r;
}

KNG_DEV_INLINE kng_u32x4_t lds_load_jm4(KNG_LDS_PTR const uint32_t *lds_jm, uint32_t j) {
    kng_u32x4_t r = { lds_jm[0u + j], lds_jm[52u + j], lds_jm[104u + j], lds_jm[156u + j] };
    return r;
}

KNG_DEV_INLINE Fe256 lds_load_sg(KNG_LDS_PTR const uint32_t *lds_sg, uint32_t slot) {
    Fe256 r = { {
        lds_sg[  0u + slot], lds_sg[128u + slot], lds_sg[256u + slot], lds_sg[384u + slot],
        lds_sg[512u + slot], lds_sg[640u + slot], lds_sg[768u + slot], lds_sg[896u + slot]
    } };
    return r;
}

KNG_DEV_INLINE void lds_store_sg(KNG_LDS_PTR uint32_t *lds_sg, uint32_t slot, Fe256 a) {
    lds_sg[  0u + slot] = a.d[0]; lds_sg[128u + slot] = a.d[1];
    lds_sg[256u + slot] = a.d[2]; lds_sg[384u + slot] = a.d[3];
    lds_sg[512u + slot] = a.d[4]; lds_sg[640u + slot] = a.d[5];
    lds_sg[768u + slot] = a.d[6]; lds_sg[896u + slot] = a.d[7];
}

KNG_DEV_INLINE Fe256 fe_load_lut(const uint32_t *lut, uint32_t word_off) {
    Fe256 r;
    r.d[0] = lut[word_off + 0u]; r.d[1] = lut[word_off + 1u];
    r.d[2] = lut[word_off + 2u]; r.d[3] = lut[word_off + 3u];
    r.d[4] = lut[word_off + 4u]; r.d[5] = lut[word_off + 5u];
    r.d[6] = lut[word_off + 6u]; r.d[7] = lut[word_off + 7u];
    return r;
}

KNG_DEV_INLINE void load_jump_lut(const uint32_t *lut, uint32_t j, Fe256 *jx, Fe256 *jy, kng_u32x4_t *jm) {
    uint32_t x_off = 0u, y_off = 4096u, m_off = 8192u, idx = j;
    if (j >= KNG_HOT_JUMP_TOT) {
        idx = (j - KNG_HOT_JUMP_TOT) & (KNG_BRENT_COUNT - 1u);
        x_off = 11520u; y_off = 11776u; m_off = 12032u;
    } else if (j >= KNG_JUMP_COUNT) {
        idx = (j - KNG_JUMP_COUNT) & (KNG_ESCAPE_COUNT - 1u);
        x_off = 10240u; y_off = 10752u; m_off = 11264u;
    } else {
        idx = j & (KNG_JUMP_COUNT - 1u);
    }
    *jx = fe_load_lut(lut, x_off + idx * 8u);
    *jy = fe_load_lut(lut, y_off + idx * 8u);
    uint32_t mo = m_off + idx * 4u;
    kng_u32x4_t mv = { lut[mo + 0u], lut[mo + 1u], lut[mo + 2u], lut[mo + 3u] };
    *jm = mv;
}

/* ==================== Cold Out-of-Line Wave64 Leaf Helpers (0 B Scratch!) ==================== */

/* 1. SafeGCD30 modular inversion (1x per 1,280 walker steps by sg_lane == 0).
 *    Stashes d[0..7] and e[0..7] in the 16 already-free words of s_sg[sg_base + 0..1]
 *    (0 extra LDS — total LDS stays exact 9,984 B -> 6 WGs/CU, and cuts fe_inv VGPRs
 *    well below 128 so all 3 Wave64 walk kernels hit Occupancy 6 = 6 Wave64s/SIMD!). */
__attribute__((noinline))
static Fe256 fe_inv_safegcd30_w64(Fe256 a_in, KNG_LDS_PTR uint32_t *inv_lds) {
    Fe256 a = fe_norm(a_in);
    if (fe_is_zero(a)) return fe_zero();

    int32_t f0 = 0x3FFFFC2F, f1 = 0x3FFFFFFB, f2 = 0x3FFFFFFF, f3 = 0x3FFFFFFF;
    int32_t f4 = 0x3FFFFFFF, f5 = 0x3FFFFFFF, f6 = 0x3FFFFFFF, f7 = 0x3FFFFFFF, f8 = 0xFFFF;

    int32_t g0 = (int32_t)(a.d[0] & 0x3FFFFFFFu);
    int32_t g1 = (int32_t)(((a.d[0] >> 30u) | (a.d[1] << 2u)) & 0x3FFFFFFFu);
    int32_t g2 = (int32_t)(((a.d[1] >> 28u) | (a.d[2] << 4u)) & 0x3FFFFFFFu);
    int32_t g3 = (int32_t)(((a.d[2] >> 26u) | (a.d[3] << 6u)) & 0x3FFFFFFFu);
    int32_t g4 = (int32_t)(((a.d[3] >> 24u) | (a.d[4] << 8u)) & 0x3FFFFFFFu);
    int32_t g5 = (int32_t)(((a.d[4] >> 22u) | (a.d[5] << 10u)) & 0x3FFFFFFFu);
    int32_t g6 = (int32_t)(((a.d[5] >> 20u) | (a.d[6] << 12u)) & 0x3FFFFFFFu);
    int32_t g7 = (int32_t)(((a.d[6] >> 18u) | (a.d[7] << 14u)) & 0x3FFFFFFFu);
    int32_t g8 = (int32_t)(a.d[7] >> 16u);

    #define KNG_D(k) inv_lds[0u + ((k) << 7u)]
    #define KNG_E(k) inv_lds[1u + ((k) << 7u)]
    KNG_D(0) = 0u; KNG_D(1) = 0u; KNG_D(2) = 0u; KNG_D(3) = 0u;
    KNG_D(4) = 0u; KNG_D(5) = 0u; KNG_D(6) = 0u; KNG_D(7) = 0u;
    KNG_E(0) = 1u; KNG_E(1) = 0u; KNG_E(2) = 0u; KNG_E(3) = 0u;
    KNG_E(4) = 0u; KNG_E(5) = 0u; KNG_E(6) = 0u; KNG_E(7) = 0u;
    int32_t d8 = 0, e8 = 0;
    int32_t delta = 1;

    #pragma clang loop unroll(disable)
    for (uint32_t batch = 0u; batch < 25u; ++batch) {
        if ((g0 | g1 | g2 | g3 | g4 | g5 | g6 | g7 | g8) == 0) break;

        uint32_t ff0 = (uint32_t)f0, gg0 = (uint32_t)g0;
        uint32_t uu = 1u, vv = 0u, qq = 0u, rr = 1u;
        #pragma clang loop unroll(disable)
        for (uint32_t s = 0u; s < 30u; ++s) {
            uint32_t g_odd = gg0 & 1u;
            uint32_t mask  = 0u - g_odd;
            bool swap      = (g_odd != 0u) && (delta > 0);
            delta = swap ? (1 - delta) : (1 + delta);
            uint32_t nf  = swap ? gg0 : ff0;
            uint32_t f_m = ff0 & mask;
            uint32_t u_m = uu & mask;
            uint32_t v_m = vv & mask;
            gg0 = (swap ? (gg0 - f_m) : (gg0 + f_m)) >> 1u;
            ff0 = nf;
            uint32_t nu = (swap ? qq : uu) << 1u;
            uint32_t nv = (swap ? rr : vv) << 1u;
            qq = swap ? (qq - u_m) : (qq + u_m);
            rr = swap ? (rr - v_m) : (rr + v_m);
            uu = nu;
            vv = nv;
        }
        int32_t su = (int32_t)uu, sv = (int32_t)vv, sq = (int32_t)qq, sr = (int32_t)rr;
        int64_t u = (int64_t)su, v = (int64_t)sv, q = (int64_t)sq, r = (int64_t)sr;

        int64_t cf = (u * (int64_t)f0 + v * (int64_t)g0) >> 30;
        int64_t cg = (q * (int64_t)f0 + r * (int64_t)g0) >> 30;
        cf += u * (int64_t)f1 + v * (int64_t)g1; cg += q * (int64_t)f1 + r * (int64_t)g1; f0 = (int32_t)cf & 0x3FFFFFFF; g0 = (int32_t)cg & 0x3FFFFFFF; cf >>= 30; cg >>= 30;
        cf += u * (int64_t)f2 + v * (int64_t)g2; cg += q * (int64_t)f2 + r * (int64_t)g2; f1 = (int32_t)cf & 0x3FFFFFFF; g1 = (int32_t)cg & 0x3FFFFFFF; cf >>= 30; cg >>= 30;
        cf += u * (int64_t)f3 + v * (int64_t)g3; cg += q * (int64_t)f3 + r * (int64_t)g3; f2 = (int32_t)cf & 0x3FFFFFFF; g2 = (int32_t)cg & 0x3FFFFFFF; cf >>= 30; cg >>= 30;
        cf += u * (int64_t)f4 + v * (int64_t)g4; cg += q * (int64_t)f4 + r * (int64_t)g4; f3 = (int32_t)cf & 0x3FFFFFFF; g3 = (int32_t)cg & 0x3FFFFFFF; cf >>= 30; cg >>= 30;
        cf += u * (int64_t)f5 + v * (int64_t)g5; cg += q * (int64_t)f5 + r * (int64_t)g5; f4 = (int32_t)cf & 0x3FFFFFFF; g4 = (int32_t)cg & 0x3FFFFFFF; cf >>= 30; cg >>= 30;
        cf += u * (int64_t)f6 + v * (int64_t)g6; cg += q * (int64_t)f6 + r * (int64_t)g6; f5 = (int32_t)cf & 0x3FFFFFFF; g5 = (int32_t)cg & 0x3FFFFFFF; cf >>= 30; cg >>= 30;
        cf += u * (int64_t)f7 + v * (int64_t)g7; cg += q * (int64_t)f7 + r * (int64_t)g7; f6 = (int32_t)cf & 0x3FFFFFFF; g6 = (int32_t)cg & 0x3FFFFFFF; cf >>= 30; cg >>= 30;
        cf += u * (int64_t)f8 + v * (int64_t)g8; cg += q * (int64_t)f8 + r * (int64_t)g8; f7 = (int32_t)cf & 0x3FFFFFFF; g7 = (int32_t)cg & 0x3FFFFFFF; cf >>= 30; cg >>= 30;
        f8 = (int32_t)cf; g8 = (int32_t)cg;

        int32_t sd = (d8 < 0) ? -1 : 0;
        int32_t se = (e8 < 0) ? -1 : 0;
        int64_t md_init = (int64_t)(su & sd) + (int64_t)(sv & se);
        int64_t me_init = (int64_t)(sq & sd) + (int64_t)(sr & se);
        int64_t dk = (int64_t)(int32_t)KNG_D(0), ek = (int64_t)(int32_t)KNG_E(0);
        int64_t cd = u * dk + v * ek;
        int64_t ce = q * dk + r * ek;
        int64_t md = md_init - (int64_t)(((uint32_t)md_init - (KNG_P_INV30 * (uint32_t)cd)) & 0x3FFFFFFFu);
        int64_t me = me_init - (int64_t)(((uint32_t)me_init - (KNG_P_INV30 * (uint32_t)ce)) & 0x3FFFFFFFu);
        cd = (cd - md * (int64_t)977) >> 30;
        ce = (ce - me * (int64_t)977) >> 30;

        dk = (int64_t)(int32_t)KNG_D(1); ek = (int64_t)(int32_t)KNG_E(1);
        cd += u * dk + v * ek - md * (int64_t)4;
        ce += q * dk + r * ek - me * (int64_t)4;
        KNG_D(0) = (uint32_t)((int32_t)cd & 0x3FFFFFFF);
        KNG_E(0) = (uint32_t)((int32_t)ce & 0x3FFFFFFF);
        cd >>= 30; ce >>= 30;

        #pragma clang loop unroll(disable)
        for (uint32_t k = 2u; k < 8u; ++k) {
            dk = (int64_t)(int32_t)KNG_D(k);
            ek = (int64_t)(int32_t)KNG_E(k);
            cd += u * dk + v * ek;
            ce += q * dk + r * ek;
            KNG_D(k - 1u) = (uint32_t)((int32_t)cd & 0x3FFFFFFF);
            KNG_E(k - 1u) = (uint32_t)((int32_t)ce & 0x3FFFFFFF);
            cd >>= 30; ce >>= 30;
        }

        cd += u * (int64_t)d8 + v * (int64_t)e8 + (md << 16);
        ce += q * (int64_t)d8 + r * (int64_t)e8 + (me << 16);
        KNG_D(7) = (uint32_t)((int32_t)cd & 0x3FFFFFFF);
        KNG_E(7) = (uint32_t)((int32_t)ce & 0x3FFFFFFF);
        cd >>= 30; ce >>= 30;
        d8 = (int32_t)cd; e8 = (int32_t)ce;
    }

    int32_t d0 = (int32_t)KNG_D(0), d1 = (int32_t)KNG_D(1), d2 = (int32_t)KNG_D(2), d3 = (int32_t)KNG_D(3);
    int32_t d4 = (int32_t)KNG_D(4), d5 = (int32_t)KNG_D(5), d6 = (int32_t)KNG_D(6), d7 = (int32_t)KNG_D(7);
    #undef KNG_D
    #undef KNG_E

    if (f8 < 0) {
        int64_t n = 0;
        n -= (int64_t)d0; d0 = (int32_t)n & 0x3FFFFFFF; n >>= 30;
        n -= (int64_t)d1; d1 = (int32_t)n & 0x3FFFFFFF; n >>= 30;
        n -= (int64_t)d2; d2 = (int32_t)n & 0x3FFFFFFF; n >>= 30;
        n -= (int64_t)d3; d3 = (int32_t)n & 0x3FFFFFFF; n >>= 30;
        n -= (int64_t)d4; d4 = (int32_t)n & 0x3FFFFFFF; n >>= 30;
        n -= (int64_t)d5; d5 = (int32_t)n & 0x3FFFFFFF; n >>= 30;
        n -= (int64_t)d6; d6 = (int32_t)n & 0x3FFFFFFF; n >>= 30;
        n -= (int64_t)d7; d7 = (int32_t)n & 0x3FFFFFFF; n >>= 30;
        d8 = (int32_t)(n - (int64_t)d8);
    }
    while (d8 < 0) {
        int64_t p = (int64_t)d0 + (int64_t)0x3FFFFC2F; d0 = (int32_t)p & 0x3FFFFFFF; p >>= 30;
        p += (int64_t)d1 + (int64_t)0x3FFFFFFB;        d1 = (int32_t)p & 0x3FFFFFFF; p >>= 30;
        p += (int64_t)d2 + (int64_t)0x3FFFFFFF;        d2 = (int32_t)p & 0x3FFFFFFF; p >>= 30;
        p += (int64_t)d3 + (int64_t)0x3FFFFFFF;        d3 = (int32_t)p & 0x3FFFFFFF; p >>= 30;
        p += (int64_t)d4 + (int64_t)0x3FFFFFFF;        d4 = (int32_t)p & 0x3FFFFFFF; p >>= 30;
        p += (int64_t)d5 + (int64_t)0x3FFFFFFF;        d5 = (int32_t)p & 0x3FFFFFFF; p >>= 30;
        p += (int64_t)d6 + (int64_t)0x3FFFFFFF;        d6 = (int32_t)p & 0x3FFFFFFF; p >>= 30;
        p += (int64_t)d7 + (int64_t)0x3FFFFFFF;        d7 = (int32_t)p & 0x3FFFFFFF; p >>= 30;
        d8 = (int32_t)(p + (int64_t)d8 + (int64_t)0xFFFF);
    }
    while (d8 >= 0x10000) {
        int64_t p = (int64_t)d0 - (int64_t)0x3FFFFC2F; d0 = (int32_t)p & 0x3FFFFFFF; p >>= 30;
        p += (int64_t)d1 - (int64_t)0x3FFFFFFB;        d1 = (int32_t)p & 0x3FFFFFFF; p >>= 30;
        p += (int64_t)d2 - (int64_t)0x3FFFFFFF;        d2 = (int32_t)p & 0x3FFFFFFF; p >>= 30;
        p += (int64_t)d3 - (int64_t)0x3FFFFFFF;        d3 = (int32_t)p & 0x3FFFFFFF; p >>= 30;
        p += (int64_t)d4 - (int64_t)0x3FFFFFFF;        d4 = (int32_t)p & 0x3FFFFFFF; p >>= 30;
        p += (int64_t)d5 - (int64_t)0x3FFFFFFF;        d5 = (int32_t)p & 0x3FFFFFFF; p >>= 30;
        p += (int64_t)d6 - (int64_t)0x3FFFFFFF;        d6 = (int32_t)p & 0x3FFFFFFF; p >>= 30;
        p += (int64_t)d7 - (int64_t)0x3FFFFFFF;        d7 = (int32_t)p & 0x3FFFFFFF; p >>= 30;
        d8 = (int32_t)(p + (int64_t)d8 - (int64_t)0xFFFF);
    }

    Fe256 res;
    res.d[0] = (uint32_t)d0 | ((uint32_t)d1 << 30u);
    res.d[1] = ((uint32_t)d1 >> 2u)  | ((uint32_t)d2 << 28u);
    res.d[2] = ((uint32_t)d2 >> 4u)  | ((uint32_t)d3 << 26u);
    res.d[3] = ((uint32_t)d3 >> 6u)  | ((uint32_t)d4 << 24u);
    res.d[4] = ((uint32_t)d4 >> 8u)  | ((uint32_t)d5 << 22u);
    res.d[5] = ((uint32_t)d5 >> 10u) | ((uint32_t)d6 << 20u);
    res.d[6] = ((uint32_t)d6 >> 12u) | ((uint32_t)d7 << 18u);
    res.d[7] = ((uint32_t)d7 >> 14u) | ((uint32_t)d8 << 16u);
    return fe_norm(res);
}

/* 2. Cold Wormhole V2 rare-step handler (TH_LOAD_NT / TH_STORE_NT streaming bypass, <= 40 VGPRs). */
__attribute__((noinline))
static uint32_t wh_step_rare_cold(
    uint32_t *meta, uint32_t stride, uint32_t idx,
    uint32_t mode, uint32_t j_next,
    uint32_t cur_x0, uint32_t cur_x1, uint32_t esc_att,
    uint32_t do_rare, uint64_t max_trail_ticks
) {
    uint32_t next_mode = mode;
    uint32_t j_out = j_next;
    uint64_t st64 = kng_wh_state64(cur_x0, cur_x1, j_next, esc_att);
    uint32_t st_lo = (uint32_t)st64;
    uint32_t st_hi = (uint32_t)(st64 >> 32u);

    if (mode == KNG_MODE_CANON_ESC) {
        if (do_rare != 0u) {
            uint32_t r5 = meta_rare_load_nt(meta, KNG_META_RARE_5, stride, idx);
            uint32_t r6 = meta_rare_load_nt(meta, KNG_META_RARE_6, stride, idx);
            uint64_t trl = (((uint64_t)r6 << 32u) | (uint64_t)r5) + 1ULL;
            if (max_trail_ticks > 0ULL && trl >= max_trail_ticks) {
                return KNG_MODE_DEAD | (j_out << 8u);
            }
            meta_rare_store_nt(meta, KNG_META_RARE_5, stride, idx, (uint32_t)trl);
            meta_rare_store_nt(meta, KNG_META_RARE_6, stride, idx, (uint32_t)(trl >> 32u));
        }
        uint32_t r4 = meta_rare_load_nt(meta, KNG_META_RARE_4, stride, idx);
        uint32_t reentry = (r4 >> 16u) & 31u;
        meta_rare_store_nt(meta, KNG_META_RARE_0, stride, idx, st_lo);
        meta_rare_store_nt(meta, KNG_META_RARE_1, stride, idx, st_hi);
        meta_rare_store_nt(meta, KNG_META_RARE_2, stride, idx, st_lo);
        meta_rare_store_nt(meta, KNG_META_RARE_3, stride, idx, st_hi);
        meta_rare_store_nt(meta, KNG_META_RARE_4, stride, idx, (reentry << 16u) | (1u << 27u));
        return KNG_MODE_NORM | (j_out << 8u);
    }

    if (mode == KNG_MODE_CANON_FIND) {
        uint32_t r4 = meta_rare_load_nt(meta, KNG_META_RARE_4, stride, idx);
        uint32_t cy_steps = (r4 & 0xFFFFu) + 1u;
        uint32_t reentry  = (r4 >> 16u) & 31u;
        uint64_t tort_s = ((uint64_t)meta_rare_load_nt(meta, KNG_META_RARE_1, stride, idx) << 32u)
                        | (uint64_t)meta_rare_load_nt(meta, KNG_META_RARE_0, stride, idx);
        uint64_t tort_f = ((uint64_t)meta_rare_load_nt(meta, KNG_META_RARE_3, stride, idx) << 32u)
                        | (uint64_t)meta_rare_load_nt(meta, KNG_META_RARE_2, stride, idx);
        if (st64 < tort_f) {
            tort_f = st64;
            meta_rare_store_nt(meta, KNG_META_RARE_2, stride, idx, st_lo);
            meta_rare_store_nt(meta, KNG_META_RARE_3, stride, idx, st_hi);
        }
        if (st64 == tort_s) {
            uint64_t hist = ((uint64_t)meta_rare_load_nt(meta, KNG_META_RARE_8, stride, idx) << 32u)
                          | (uint64_t)meta_rare_load_nt(meta, KNG_META_RARE_7, stride, idx);
            uint32_t h21 = (uint32_t)((tort_f ^ (tort_f >> 21u) ^ (tort_f >> 42u)) & 0x1FFFFFULL) | 1u;
            uint32_t h0  = (uint32_t)(hist & 0x1FFFFFULL);
            uint32_t h1  = (uint32_t)((hist >> 21u) & 0x1FFFFFULL);
            uint32_t h2  = (uint32_t)((hist >> 42u) & 0x1FFFFFULL);
            if (h21 == h0 || h21 == h1 || h21 == h2) reentry = (reentry + 1u) & 31u;
            else reentry = 0u;
            if (h21 != h0) {
                uint64_t mask63 = 0x7FFFFFFFFFFFFFFFULL;
                hist = ((hist << 21u) | (uint64_t)h21) & mask63;
                meta_rare_store_nt(meta, KNG_META_RARE_7, stride, idx, (uint32_t)hist);
                meta_rare_store_nt(meta, KNG_META_RARE_8, stride, idx, (uint32_t)(hist >> 32u));
            }
            if (st64 == tort_f) next_mode = KNG_MODE_CANON_ESC;
            else { next_mode = KNG_MODE_CANON_SEEK; cy_steps = 0u; }
            meta_rare_store_nt(meta, KNG_META_RARE_4, stride, idx, (cy_steps & 0xFFFFu) | (reentry << 16u));
        } else if (cy_steps >= 512u) {
            next_mode = KNG_MODE_NORM;
            meta_rare_store_nt(meta, KNG_META_RARE_0, stride, idx, st_lo);
            meta_rare_store_nt(meta, KNG_META_RARE_1, stride, idx, st_hi);
            meta_rare_store_nt(meta, KNG_META_RARE_2, stride, idx, st_lo);
            meta_rare_store_nt(meta, KNG_META_RARE_3, stride, idx, st_hi);
            meta_rare_store_nt(meta, KNG_META_RARE_4, stride, idx, (reentry << 16u) | (1u << 27u));
        } else {
            meta_rare_store_nt(meta, KNG_META_RARE_4, stride, idx, (cy_steps & 0xFFFFu) | (reentry << 16u));
        }
        if (do_rare != 0u) {
            uint64_t trl = (((uint64_t)meta_rare_load_nt(meta, KNG_META_RARE_6, stride, idx) << 32u)
                         | (uint64_t)meta_rare_load_nt(meta, KNG_META_RARE_5, stride, idx)) + 1ULL;
            meta_rare_store_nt(meta, KNG_META_RARE_5, stride, idx, (uint32_t)trl);
            meta_rare_store_nt(meta, KNG_META_RARE_6, stride, idx, (uint32_t)(trl >> 32u));
            if (max_trail_ticks > 0ULL && trl >= max_trail_ticks) {
                return KNG_MODE_DEAD | (j_out << 8u);
            }
        }
        if (next_mode == KNG_MODE_CANON_ESC) j_out = kng_wh_brent_j(cur_x0, cur_x1, reentry);
        return (next_mode & 0xFFu) | (j_out << 8u);
    }

    if (mode == KNG_MODE_CANON_SEEK) {
        uint32_t r4 = meta_rare_load_nt(meta, KNG_META_RARE_4, stride, idx);
        uint32_t cy_steps = (r4 & 0xFFFFu) + 1u;
        uint32_t reentry  = (r4 >> 16u) & 31u;
        uint64_t tort_f = ((uint64_t)meta_rare_load_nt(meta, KNG_META_RARE_3, stride, idx) << 32u)
                        | (uint64_t)meta_rare_load_nt(meta, KNG_META_RARE_2, stride, idx);
        if (st64 == tort_f) {
            next_mode = KNG_MODE_CANON_ESC;
            meta_rare_store_nt(meta, KNG_META_RARE_4, stride, idx, (cy_steps & 0xFFFFu) | (reentry << 16u));
        } else if (cy_steps >= 512u) {
            next_mode = KNG_MODE_NORM;
            meta_rare_store_nt(meta, KNG_META_RARE_0, stride, idx, st_lo);
            meta_rare_store_nt(meta, KNG_META_RARE_1, stride, idx, st_hi);
            meta_rare_store_nt(meta, KNG_META_RARE_2, stride, idx, st_lo);
            meta_rare_store_nt(meta, KNG_META_RARE_3, stride, idx, st_hi);
            meta_rare_store_nt(meta, KNG_META_RARE_4, stride, idx, (reentry << 16u) | (1u << 27u));
        } else {
            meta_rare_store_nt(meta, KNG_META_RARE_4, stride, idx, (cy_steps & 0xFFFFu) | (reentry << 16u));
        }
        if (do_rare != 0u) {
            uint64_t trl = (((uint64_t)meta_rare_load_nt(meta, KNG_META_RARE_6, stride, idx) << 32u)
                         | (uint64_t)meta_rare_load_nt(meta, KNG_META_RARE_5, stride, idx)) + 1ULL;
            meta_rare_store_nt(meta, KNG_META_RARE_5, stride, idx, (uint32_t)trl);
            meta_rare_store_nt(meta, KNG_META_RARE_6, stride, idx, (uint32_t)(trl >> 32u));
            if (max_trail_ticks > 0ULL && trl >= max_trail_ticks) {
                return KNG_MODE_DEAD | (j_out << 8u);
            }
        }
        if (next_mode == KNG_MODE_CANON_ESC) j_out = kng_wh_brent_j(cur_x0, cur_x1, reentry);
        return (next_mode & 0xFFu) | (j_out << 8u);
    }

    if (do_rare != 0u) {
        uint64_t trl = (((uint64_t)meta_rare_load_nt(meta, KNG_META_RARE_6, stride, idx) << 32u)
                     | (uint64_t)meta_rare_load_nt(meta, KNG_META_RARE_5, stride, idx)) + 1ULL;
        if (max_trail_ticks > 0ULL && trl >= max_trail_ticks) {
            return KNG_MODE_DEAD | (j_out << 8u);
        }
        meta_rare_store_nt(meta, KNG_META_RARE_5, stride, idx, (uint32_t)trl);
        meta_rare_store_nt(meta, KNG_META_RARE_6, stride, idx, (uint32_t)(trl >> 32u));
        uint64_t tort_s = ((uint64_t)meta_rare_load_nt(meta, KNG_META_RARE_1, stride, idx) << 32u)
                        | (uint64_t)meta_rare_load_nt(meta, KNG_META_RARE_0, stride, idx);
        uint64_t tort_f = ((uint64_t)meta_rare_load_nt(meta, KNG_META_RARE_3, stride, idx) << 32u)
                        | (uint64_t)meta_rare_load_nt(meta, KNG_META_RARE_2, stride, idx);
        uint32_t r4 = meta_rare_load_nt(meta, KNG_META_RARE_4, stride, idx);
        uint32_t blam     = (r4 & 0xFFFFu) + 1u;
        uint32_t reentry  = (r4 >> 16u) & 31u;
        uint32_t bpow_exp = (r4 >> 27u) & 31u;
        if (st64 == tort_f || st64 == tort_s) {
            next_mode = KNG_MODE_CANON_FIND;
            meta_rare_store_nt(meta, KNG_META_RARE_0, stride, idx, st_lo);
            meta_rare_store_nt(meta, KNG_META_RARE_1, stride, idx, st_hi);
            meta_rare_store_nt(meta, KNG_META_RARE_2, stride, idx, st_lo);
            meta_rare_store_nt(meta, KNG_META_RARE_3, stride, idx, st_hi);
            meta_rare_store_nt(meta, KNG_META_RARE_4, stride, idx, (reentry << 16u));
        } else {
            if (((uint32_t)trl & 7u) == 0u) {
                meta_rare_store_nt(meta, KNG_META_RARE_2, stride, idx, st_lo);
                meta_rare_store_nt(meta, KNG_META_RARE_3, stride, idx, st_hi);
            }
            if (blam >= (1u << bpow_exp)) {
                meta_rare_store_nt(meta, KNG_META_RARE_0, stride, idx, st_lo);
                meta_rare_store_nt(meta, KNG_META_RARE_1, stride, idx, st_hi);
                bpow_exp = (bpow_exp >= 9u) ? 1u : (bpow_exp + 1u);
                blam = 0u;
            }
            meta_rare_store_nt(meta, KNG_META_RARE_4, stride, idx,
                               (blam & 0xFFFFu) | (reentry << 16u) | ((bpow_exp & 31u) << 27u));
        }
    }
    return (next_mode & 0xFFu) | (j_out << 8u);
}

/* 3. Cold DP record emitter (S192 reconstruct + ring append, <= 40 VGPRs, 0 B scratch) */
__attribute__((noinline))
static void emit_dp_record_cold(
    const uint32_t *meta,
    kng_hip_output_ring_t *ring,
    uint32_t stride, uint32_t idx, Fe256 rx,
    uint32_t eps_step, int32_t a0, kng_u32x4_t dl_step,
    uint32_t L, uint32_t k_br_mask, uint32_t is_micro
) {
    uint32_t cap = (is_micro == 0u) ? KNG_FULL_DP_RING_CAP : KNG_MICRO_DP_RING_CAP;
    uint32_t slot = (is_micro == 0u)
        ? __atomic_fetch_add(&ring->dp_count, 1u, __ATOMIC_RELAXED)
        : __atomic_fetch_add(&ring->micro_count, 1u, __ATOMIC_RELAXED);
    if (slot >= cap) return;
    uint32_t out_idx = (is_micro == 0u) ? slot : (KNG_FULL_DP_RING_CAP + slot);

    S192 s0;
    for (uint32_t k = 0u; k < 6u; ++k) {
        s0.w[k] = meta_rare_load_nt(meta, KNG_META_S0_0 + k, stride, idx);
    }

    S192 base = s0;
    if (eps_step != 0u) {
        uint64_t c = 1ULL;
        for (int i = 0; i < 6; ++i) {
            uint64_t s = (uint64_t)(~s0.w[i]) + c;
            base.w[i] = (uint32_t)s;
            c = s >> 32u;
        }
    }

    uint32_t s_ext = ((dl_step[3] & 0x80000000u) != 0u) ? 0xFFFFFFFFu : 0u;
    uint32_t dlw[6] = { dl_step[0], dl_step[1], dl_step[2], dl_step[3], s_ext, s_ext };
    uint64_t mc = 0ULL, ac = 0ULL;
    S192 s_cur;
    for (int i = 0; i < 6; ++i) {
        uint64_t p = (uint64_t)dlw[i] * (uint64_t)L + mc;
        mc = p >> 32u;
        uint64_t s = (uint64_t)base.w[i] + (uint32_t)p + ac;
        s_cur.w[i] = (uint32_t)s;
        ac = s >> 32u;
    }

    uint32_t r5 = meta_rare_load_nt(meta, KNG_META_RARE_5, stride, idx);
    uint32_t r6 = meta_rare_load_nt(meta, KNG_META_RARE_6, stride, idx);
    uint64_t trl = ((uint64_t)r6 << 32u) | (uint64_t)r5;
    uint64_t approx_steps = (trl * ((uint64_t)k_br_mask + 1ULL)) + 1ULL;

    Fe256 x_n = fe_norm(rx);
    kng_dp_record_t *dst = &ring->dps[out_idx];
    for (uint32_t k = 0u; k < 8u; ++k) dst->x.d[k] = x_n.d[k];
    for (uint32_t k = 0u; k < 6u; ++k) dst->s.w[k] = s_cur.w[k];
    dst->a_cur     = (eps_step != 0u) ? -a0 : a0;
    dst->walker_id = idx;
    dst->steps_lo  = (uint32_t)approx_steps;
    dst->steps_hi  = (uint32_t)(approx_steps >> 32u);
    dst->is_micro  = is_micro;
    dst->pad1      = 0u;
}

/* ==================== Zero-Hole Wave64 s_swappc_b64 Trampolines ==================== */

KNG_DEV_INLINE Fe256 call_fe_mul_w64_asm(uint64_t fn_pc, Fe256 a, Fe256 b) {
    register uint32_t r0 __asm__("v0")  = a.d[0];
    register uint32_t r1 __asm__("v1")  = a.d[1];
    register uint32_t r2 __asm__("v2")  = a.d[2];
    register uint32_t r3 __asm__("v3")  = a.d[3];
    register uint32_t r4 __asm__("v4")  = a.d[4];
    register uint32_t r5 __asm__("v5")  = a.d[5];
    register uint32_t r6 __asm__("v6")  = a.d[6];
    register uint32_t r7 __asm__("v7")  = a.d[7];
    register uint32_t b0 __asm__("v8")  = b.d[0];
    register uint32_t b1 __asm__("v9")  = b.d[1];
    register uint32_t b2 __asm__("v10") = b.d[2];
    register uint32_t b3 __asm__("v11") = b.d[3];
    register uint32_t b4 __asm__("v12") = b.d[4];
    register uint32_t b5 __asm__("v13") = b.d[5];
    register uint32_t b6 __asm__("v14") = b.d[6];
    register uint32_t b7 __asm__("v15") = b.d[7];
    __asm__ __volatile__(
        "s_wait_alu depctr_sa_sdst(0)\n\t"
        "s_swappc_b64 s[30:31], %[fn]"
        : "+v"(r0), "+v"(r1), "+v"(r2), "+v"(r3), "+v"(r4), "+v"(r5), "+v"(r6), "+v"(r7),
          "+v"(b0), "+v"(b1), "+v"(b2), "+v"(b3), "+v"(b4), "+v"(b5), "+v"(b6), "+v"(b7)
        : [fn] "s"(fn_pc)
        : "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23",
          "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31",
          "v32", "v33", "v34", "v35", "v36", "v37", "v38", "v39",
          "s16", "s17", "s18", "s19", "s20", "s21", "s22", "s23",
          "s24", "s25", "s26", "s27", "s30", "s31", "vcc", "scc"
    );
    Fe256 out = { { r0, r1, r2, r3, r4, r5, r6, r7 } };
    return out;
}

KNG_DEV_INLINE Fe256 call_fe_sqr_w64_asm(uint64_t fn_pc, Fe256 a) {
    register uint32_t r0 __asm__("v0") = a.d[0];
    register uint32_t r1 __asm__("v1") = a.d[1];
    register uint32_t r2 __asm__("v2") = a.d[2];
    register uint32_t r3 __asm__("v3") = a.d[3];
    register uint32_t r4 __asm__("v4") = a.d[4];
    register uint32_t r5 __asm__("v5") = a.d[5];
    register uint32_t r6 __asm__("v6") = a.d[6];
    register uint32_t r7 __asm__("v7") = a.d[7];
    __asm__ __volatile__(
        "s_wait_alu depctr_sa_sdst(0)\n\t"
        "s_swappc_b64 s[30:31], %[fn]"
        : "+v"(r0), "+v"(r1), "+v"(r2), "+v"(r3), "+v"(r4), "+v"(r5), "+v"(r6), "+v"(r7)
        : [fn] "s"(fn_pc)
        : "v8",  "v9",  "v10", "v11", "v12", "v13", "v14", "v15",
          "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23",
          "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31",
          "v32", "v33", "v34", "v35", "v36", "v37", "v38", "v39",
          "s16", "s17", "s18", "s19", "s20", "s21", "s22", "s23",
          "s24", "s25", "s26", "s27", "s30", "s31", "vcc", "scc"
    );
    Fe256 out = { { r0, r1, r2, r3, r4, r5, r6, r7 } };
    return out;
}

#define KNG_WALK_MODE_ASM_K1    0
#define KNG_WALK_MODE_ASM_COMBA 1
#define KNG_WALK_MODE_TUNED     2

#define KNG_HOT_MUL(mode, a, b)                                               \
    (((mode) == KNG_WALK_MODE_TUNED) ? fe_mul_k1_c((a), (b))                  \
                                     : call_fe_mul_w64_asm(fn_mul_pc, (a), (b)))

#define KNG_HOT_SQR(mode, a)                                                  \
    (((mode) == KNG_WALK_MODE_TUNED) ? fe_sqr_k1_c((a))                       \
                                     : call_fe_sqr_w64_asm(fn_sqr_pc, (a)))

#define KNG_COOL_MUL(mode, a, b) call_fe_mul_w64_asm(fn_mul_pc, (a), (b))

/* ==================== Shared Wave64 Walk Core ==================== */

KNG_DEV_INLINE void kng_rdna4_walk_core_w64(
    uint32_t *w_hot,
    uint32_t *meta,
    const uint32_t *lut,
    uint32_t *dp_ring,
    kng_hip_params_t p,
    const int mode
) {
    const uint64_t fn_mul_pc = (mode == KNG_WALK_MODE_ASM_COMBA)
        ? (uint64_t)(uintptr_t)&kng_rdna4_fe_mul_comba
        : (uint64_t)(uintptr_t)&kng_rdna4_fe_mul_k1;
    const uint64_t fn_sqr_pc = (mode == KNG_WALK_MODE_ASM_COMBA)
        ? (uint64_t)(uintptr_t)&kng_rdna4_fe_sqr_comba
        : (uint64_t)(uintptr_t)&kng_rdna4_fe_sqr_k1;

    const uint32_t tid     = __builtin_amdgcn_workitem_id_x();
    const uint32_t wgid    = __builtin_amdgcn_workgroup_id_x();
    const uint32_t local_x = p.local_x;
    const uint32_t b_th    = p.b_th;

    /* 0. Populate bank-conflict-free SoA LDS jump LUT */
    #pragma clang loop unroll(disable)
    for (uint32_t k = tid; k < KNG_LUT_TOT; k += local_x) {
        Fe256 jx, jy;
        kng_u32x4_t jm;
        load_jump_lut(lut, k, &jx, &jy, &jm);
        Fe256 jyn = fe_cneg(jy, true);
        tg_jx[  0u + k] = jx.d[0]; tg_jx[ 52u + k] = jx.d[1];
        tg_jx[104u + k] = jx.d[2]; tg_jx[156u + k] = jx.d[3];
        tg_jx[208u + k] = jx.d[4]; tg_jx[260u + k] = jx.d[5];
        tg_jx[312u + k] = jx.d[6]; tg_jx[364u + k] = jx.d[7];
        tg_jy_s[  0u + k] = jy.d[0]; tg_jy_s[ 52u + k] = jy.d[1];
        tg_jy_s[104u + k] = jy.d[2]; tg_jy_s[156u + k] = jy.d[3];
        tg_jy_s[208u + k] = jy.d[4]; tg_jy_s[260u + k] = jy.d[5];
        tg_jy_s[312u + k] = jy.d[6]; tg_jy_s[364u + k] = jy.d[7];
        tg_jy_s[432u + k] = jyn.d[0]; tg_jy_s[484u + k] = jyn.d[1];
        tg_jy_s[536u + k] = jyn.d[2]; tg_jy_s[588u + k] = jyn.d[3];
        tg_jy_s[640u + k] = jyn.d[4]; tg_jy_s[692u + k] = jyn.d[5];
        tg_jy_s[744u + k] = jyn.d[6]; tg_jy_s[796u + k] = jyn.d[7];
        tg_jm[  0u + k] = jm[0]; tg_jm[ 52u + k] = jm[1];
        tg_jm[104u + k] = jm[2]; tg_jm[156u + k] = jm[3];
    }
    __builtin_amdgcn_s_barrier();

    const uint32_t stride         = p.num_walkers;
    const uint32_t walkers_per_tg = local_x * b_th;
    const uint32_t base           = wgid * walkers_per_tg + tid;
    const uint32_t any_dp_hi      = (p.enable_micro_dp != 0u && p.micro_dp_hi > p.dp_thresh_hi)
                                  ? p.micro_dp_hi : p.dp_thresh_hi;
    const uint64_t max_trail      = ((uint64_t)p.max_trail_ticks_hi << 32u) | (uint64_t)p.max_trail_ticks_lo;
    const uint32_t sg_lane        = __builtin_amdgcn_mbcnt_hi(~0u, __builtin_amdgcn_mbcnt_lo(~0u, 0u));
    const uint32_t sg_base        = __builtin_amdgcn_readfirstlane(tid & ~63u);
    kng_hip_output_ring_t *ring   = (kng_hip_output_ring_t *)dp_ring;

    /* Wave-uniform SADDR bases (2 SGPR pairs) + 32-bit induction step constants!
     * For local_x=128: tile_step=14336 B, flag_step=512 B (zero per-walker mul/shift!). */
    const uint64_t wbase     = (uint64_t)w_hot;
    const uint64_t fbase     = (uint64_t)(meta + (uint64_t)KNG_META_FLAGS * (uint64_t)stride);
    const uint32_t tile_step = (local_x >> 5u) * KNG_HIP_WHOT_TILE_BYTES;
    const uint32_t flag_step = local_x << 2u;
    const uint32_t tile_off0 = ((base >> 5u) * KNG_HIP_WHOT_TILE_U4 + (base & 31u)) << 4u;
    const uint32_t flag_off0 = base << 2u;
    const uint32_t b_last    = b_th - 1u;
    const uint32_t idx_last  = base + b_last * local_x;
    const uint32_t tile_last = tile_off0 + b_last * tile_step;
    const uint32_t flag_last = flag_off0 + b_last * flag_step;

    uint32_t ord_local = 0u, esc_local = 0u, brent_local = 0u, ovf_local = 0u;

    #pragma clang loop unroll(disable)
    for (uint32_t step = 0u; step < p.steps_per_dispatch; ++step) {
        const uint32_t do_rare = (((p.batch_base_lo + step) & p.k_br_mask) == 0u) ? 1u : 0u;

        /* 1. Forward thread prefix pass (b = 0..b_th-1): SADDR induction + 1-burst flags+wx */
        Fe256 acc = fe_one();
        uint64_t alive_mask = 0ULL;
        uint64_t zero_mask  = 0ULL;
        uint32_t idx = base;
        uint32_t toff = tile_off0;
        uint32_t foff = flag_off0;
        #pragma clang loop unroll(disable)
        for (uint32_t b = 0u; b < b_th; ++b, idx += local_x, toff += tile_step, foff += flag_step) {
            Fe256 dx = fe_one();
            if (idx < stride) {
                uint32_t flags;
                Fe256 wx;
                pass1_load_flags_wx_saddr(fbase, foff, wbase, toff, &flags, &wx);
                if (kng_flag_mode(flags) != KNG_MODE_DEAD) {
                    alive_mask |= (1ULL << b);
                    uint32_t jt = kng_flag_j_next(flags);
                    dx = fe_sub(wx, lds_load_jx(tg_jx, jt));
                    if (__builtin_expect(fe_is_zero(dx), 0)) {
                        zero_mask |= (1ULL << b);
                        dx = fe_one();
                    }
                }
                if (b > 0u) whot_store_pref_saddr(wbase, toff, acc);
            }
            acc = (b == 0u) ? dx : KNG_HOT_MUL(mode, acc, dx);
        }

        /* 2. Active-lane-gated Wave64 64->1 butterfly (ALL sz<=16 stages run as 1-cycle half-waves!) */
        Fe256 r0_shuf = fe_sg_shuffle_xor(acc, sg_lane, 1u);
        if ((sg_lane & 1u) == 0u) {
            lds_store_sg(s_sg, sg_base + 32u + (sg_lane >> 1u), KNG_COOL_MUL(mode, acc, r0_shuf));
        }
        #pragma clang loop unroll(disable)
        for (uint32_t sz = 16u; sz >= 2u; sz >>= 1u) {
            __builtin_amdgcn_wave_barrier();
            if (sg_lane < sz) {
                lds_store_sg(s_sg, sg_base + sz + sg_lane, KNG_COOL_MUL(mode,
                    lds_load_sg(s_sg, sg_base + 2u * sz + 2u * sg_lane),
                    lds_load_sg(s_sg, sg_base + 2u * sz + 2u * sg_lane + 1u)
                ));
            }
        }
        __builtin_amdgcn_wave_barrier();
        if (sg_lane == 0u) {
            Fe256 root = KNG_COOL_MUL(mode, lds_load_sg(s_sg, sg_base + 2u), lds_load_sg(s_sg, sg_base + 3u));
            lds_store_sg(s_sg, sg_base + 1u, fe_inv_safegcd30_w64(root, s_sg + sg_base));
        }
        #pragma clang loop unroll(disable)
        for (uint32_t sz = 1u; sz <= 16u; sz <<= 1u) {
            __builtin_amdgcn_wave_barrier();
            if (sg_lane < sz) {
                uint32_t p_idx = sg_base + sz + sg_lane;
                uint32_t l_idx = sg_base + 2u * sz + 2u * sg_lane;
                uint32_t r_idx = l_idx + 1u;
                Fe256 inv_p = lds_load_sg(s_sg, p_idx);
                Fe256 l_val = lds_load_sg(s_sg, l_idx);
                Fe256 r_val = lds_load_sg(s_sg, r_idx);
                lds_store_sg(s_sg, l_idx, KNG_COOL_MUL(mode, inv_p, r_val));
                lds_store_sg(s_sg, r_idx, KNG_COOL_MUL(mode, inv_p, l_val));
            }
        }
        __builtin_amdgcn_wave_barrier();
        Fe256 inv_thread = KNG_COOL_MUL(mode, lds_load_sg(s_sg, sg_base + 32u + (sg_lane >> 1u)), r0_shuf);

        /* 3. Backward suffix & exact Wormhole V2 step pass (b = b_th-1..0): SADDR decrement induction */
        idx  = idx_last;
        toff = tile_last;
        foff = flag_last;
        #pragma clang loop unroll(disable)
        for (int bi = (int)b_last; bi >= 0; --bi, idx -= local_x, toff -= tile_step, foff -= flag_step) {
            uint32_t b = (uint32_t)bi;
            if ((alive_mask & (1ULL << b)) == 0ULL) continue;

            if (__builtin_expect((zero_mask & (1ULL << b)) != 0ULL, 0)) {
                meta_flags_store_saddr(fbase, foff, kng_dead_flags());
                ovf_local++;
                continue;
            }

            /* 1-burst SADDR async load: flags + wx + pref(LU) + wlam + dl -> s_wait_loadcnt 0x3! */
            uint32_t flags;
            Fe256 old_wx, pref_b;
            kng_u32x4_t wlam_lo, wlam_hi, old_dl;
            if (b > 0u) {
                pass3_load_burst_gt0_saddr(fbase, foff, wbase, toff, &flags, &old_wx, &pref_b,
                                           &wlam_lo, &wlam_hi, &old_dl);
            } else {
                pass3_load_burst_eq0_saddr(fbase, foff, wbase, toff, &flags, &old_wx,
                                           &wlam_lo, &wlam_hi, &old_dl);
                pref_b = fe_one();
            }

            uint32_t mode_w   = kng_flag_mode(flags);
            uint32_t step_neg = kng_flag_step_neg(flags);
            uint32_t old_eps  = kng_flag_eps_neg(flags);
            int32_t  a0       = kng_flag_a0(flags);
            uint32_t esc_att  = kng_flag_esc_att(flags);
            uint32_t it       = kng_flag_i_cur(flags);
            uint32_t jt       = kng_flag_j_next(flags);

            /* Straight-line SSA for inv_dx (Vulkan #45-#47 rule!) */
            Fe256 inv_dx = KNG_HOT_MUL(mode, inv_thread, pref_b);
            if (b > 0u) {
                Fe256 dx = fe_sub(old_wx, lds_load_jx(tg_jx, jt));
                inv_thread = KNG_HOT_MUL(mode, inv_thread, dx);
            }

            /* Precompute da and db while async wlam & dl stream behind inv_dx/inv_thread */
            Fe256 jx_jt = lds_load_jx(tg_jx, jt);
            Fe256 da, db;
#if defined(KNG_HAVE_INLINE_W64_H)
            kng_fe_sub_add_pair_w64_asm(
                jx_jt, lds_load_jx(tg_jx, it),
                lds_load_jy(tg_jy_s, it), lds_load_jy_s(tg_jy_s, jt, step_neg),
                &da, &db
            );
#else
            da = fe_sub(jx_jt, lds_load_jx(tg_jx, it));
            db = fe_add(lds_load_jy(tg_jy_s, it), lds_load_jy_s(tg_jy_s, jt, step_neg));
#endif

            pass3_wait_wlam_dl(&wlam_lo, &wlam_hi, &old_dl);
            Fe256 wlam = { { wlam_lo[0], wlam_lo[1], wlam_lo[2], wlam_lo[3],
                             wlam_hi[0], wlam_hi[1], wlam_hi[2], wlam_hi[3] } };

            Fe256 t_mul = KNG_HOT_MUL(mode, wlam, da);
            Fe256 t_num = fe_add(t_mul, db);
            Fe256 t_div = KNG_HOT_MUL(mode, t_num, inv_dx);
            Fe256 lam_cur = fe_cneg(fe_norm(fe_add(wlam, t_div)), step_neg == 0u);

            Fe256 lam2 = KNG_HOT_SQR(mode, lam_cur);
            Fe256 rx = fe_norm(fe_sub(fe_sub(lam2, old_wx), jx_jt));

            /* 20-mul Limb-7 MSB oracle with cold exact fallback via KNG_COOL_MUL */
            Fe256 rx_m_jx = fe_sub(rx, jx_jt);
            uint32_t jy7 = tg_jy_s[364u + jt];
            uint32_t w7 = jy7
                + (lam_cur.d[0] * rx_m_jx.d[7]) + (lam_cur.d[1] * rx_m_jx.d[6])
                + (lam_cur.d[2] * rx_m_jx.d[5]) + (lam_cur.d[3] * rx_m_jx.d[4])
                + (lam_cur.d[4] * rx_m_jx.d[3]) + (lam_cur.d[5] * rx_m_jx.d[2])
                + (lam_cur.d[6] * rx_m_jx.d[1]) + (lam_cur.d[7] * rx_m_jx.d[0])
                + u32_mulhi(lam_cur.d[0], rx_m_jx.d[6]) + u32_mulhi(lam_cur.d[1], rx_m_jx.d[5])
                + u32_mulhi(lam_cur.d[2], rx_m_jx.d[4]) + u32_mulhi(lam_cur.d[3], rx_m_jx.d[3])
                + u32_mulhi(lam_cur.d[4], rx_m_jx.d[2]) + u32_mulhi(lam_cur.d[5], rx_m_jx.d[1])
                + u32_mulhi(lam_cur.d[6], rx_m_jx.d[0]) + u32_mulhi(lam_cur.d[6], rx_m_jx.d[7])
                + u32_mulhi(lam_cur.d[7], rx_m_jx.d[6]);
            uint64_t p77 = (uint64_t)lam_cur.d[7] * (uint64_t)rx_m_jx.d[7];
            uint32_t p77_lo = (uint32_t)p77;
            uint32_t p77_hi = (uint32_t)(p77 >> 32u);
            w7 += p77_lo + (p77_hi * 977u) + u32_mulhi(p77_lo, 977u);
            int32_t sgn = (w7 >= 0x80000000u) ? 1 : -1;
            if (__builtin_expect(((w7 + 2048u) & 0x7FFFFFFFu) <= 2048u, 0)) {
                Fe256 prod = KNG_COOL_MUL(mode, lam_cur, rx_m_jx);
                Fe256 y_ex = fe_cneg(fe_norm(fe_add(lds_load_jy(tg_jy_s, jt), prod)), true);
                sgn = fe_is_zero(y_ex) ? 0 : (fe_le_half_p(y_ex) ? 1 : -1);
            }
            if (__builtin_expect(sgn == 0, 0)) {
                meta_flags_store_saddr(fbase, foff, kng_dead_flags());
                ovf_local++;
                continue;
            }
            uint32_t raw_neg = (sgn < 0) ? 1u : 0u;

            uint32_t is_ord   = (uint32_t)(jt < KNG_JUMP_COUNT);
            uint32_t is_brent = (uint32_t)(jt >= KNG_HOT_JUMP_TOT);
            ord_local   += is_ord;
            esc_local   += (1u - is_ord - is_brent);
            brent_local += is_brent;

            kng_u32x4_t dl_step = dl_step_update(old_dl, lds_load_jm4(tg_jm, jt), raw_neg);
            uint32_t eps_step = old_eps ^ raw_neg;

            uint32_t rx_d5 = rx.d[5];
            if (__builtin_expect(rx_d5 <= any_dp_hi, 0)) {
                uint32_t rx_d4 = rx.d[4];
                bool is_full = (rx_d5 < p.dp_thresh_hi) || (rx_d5 == p.dp_thresh_hi && rx_d4 < p.dp_thresh_lo);
                bool is_micro = !is_full && (p.enable_micro_dp != 0u) &&
                                ((rx_d5 < p.micro_dp_hi) || (rx_d5 == p.micro_dp_hi && rx_d4 < p.micro_dp_lo));
                if (is_full || is_micro) {
                    emit_dp_record_cold(meta, ring, stride, idx, rx, eps_step, a0, dl_step,
                                        p.sched_L, p.k_br_mask, is_full ? 0u : 1u);
                    if (is_full) {
                        whot_store_state_flags_saddr(wbase, toff, fbase, foff, rx, lam_cur, dl_step, kng_dead_flags());
                        continue;
                    }
                }
            }

            uint32_t jc = kng_wh_main_j(rx.d[2], rx.d[3]);
            uint32_t next_mode = mode_w;
            Fe256 wx_out = rx;
            kng_u32x4_t dl_out = dl_step;
            uint32_t step_neg_out = raw_neg;
            uint32_t eps_out = eps_step;
            uint32_t esc_att_out = 0u;
            uint32_t i_cur_out = jt;
            uint32_t j_next_out = jc;

            if (__builtin_expect(mode_w != KNG_MODE_CANON_ESC && raw_neg == 1u && jc == jt, 0)) {
                step_neg_out = 1u;
                if (jt < KNG_JUMP_COUNT && fe_cmp(old_wx, rx) < 0) {
                    wx_out = old_wx; dl_out = old_dl;
                    eps_out = old_eps;
                    esc_att_out = 1u;
                    j_next_out = kng_wh_esc_j(old_wx.d[0], old_wx.d[1], 0u);
                } else {
                    j_next_out = kng_wh_esc_j(rx.d[0], rx.d[1], esc_att);
                    esc_att_out = (esc_att + 1u) & 3u;
                }
            }

            if (__builtin_expect(mode_w != KNG_MODE_NORM || do_rare != 0u, 0)) {
                uint32_t packed = wh_step_rare_cold(
                    meta, stride, idx, next_mode, j_next_out,
                    wx_out.d[0], wx_out.d[1], esc_att_out, do_rare, max_trail
                );
                next_mode  = packed & 0xFFu;
                j_next_out = packed >> 8u;
                if (next_mode == KNG_MODE_DEAD) ovf_local++;
            }

            uint32_t out_flags = (next_mode == KNG_MODE_DEAD)
                ? kng_dead_flags()
                : kng_pack_flags_wh(next_mode, step_neg_out, eps_out, a0, esc_att_out, i_cur_out, j_next_out, 0u);
            whot_store_state_flags_saddr(wbase, toff, fbase, foff, wx_out, lam_cur, dl_out, out_flags);
        }
    }

    /* 4. Wave64 stats reduction */
    uint32_t ord_sum   = sg_reduce_add_w64(ord_local, sg_lane);
    uint32_t esc_sum   = sg_reduce_add_w64(esc_local, sg_lane);
    uint32_t brent_sum = sg_reduce_add_w64(brent_local, sg_lane);
    uint32_t ovf_sum   = sg_reduce_add_w64(ovf_local, sg_lane);
    if (sg_lane == 0u) {
        if (ord_sum   != 0u) __atomic_fetch_add(&ring->ord_steps,    ord_sum,   __ATOMIC_RELAXED);
        if (esc_sum   != 0u) __atomic_fetch_add(&ring->esc_steps,    esc_sum,   __ATOMIC_RELAXED);
        if (brent_sum != 0u) __atomic_fetch_add(&ring->brent_steps,  brent_sum, __ATOMIC_RELAXED);
        if (ovf_sum   != 0u) __atomic_fetch_add(&ring->ovf_respawns, ovf_sum,   __ATOMIC_RELAXED);
    }
}

/* ==================== Exported Wave64 Entrypoints ==================== */

__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(64, 128)))
void kng_rdna4_walk_asm_k1(
    uint32_t *w_hot,
    uint32_t *meta,
    const uint32_t *lut,
    uint32_t *dp_ring,
    kng_hip_params_t p
) {
    kng_rdna4_walk_core_w64(w_hot, meta, lut, dp_ring, p, KNG_WALK_MODE_ASM_K1);
}

__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(64, 128)))
void kng_rdna4_walk_asm_comba(
    uint32_t *w_hot,
    uint32_t *meta,
    const uint32_t *lut,
    uint32_t *dp_ring,
    kng_hip_params_t p
) {
    kng_rdna4_walk_core_w64(w_hot, meta, lut, dp_ring, p, KNG_WALK_MODE_ASM_COMBA);
}

__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(64, 128)))
void kng_rdna4_walk_tuned(
    uint32_t *w_hot,
    uint32_t *meta,
    const uint32_t *lut,
    uint32_t *dp_ring,
    kng_hip_params_t p
) {
    kng_rdna4_walk_core_w64(w_hot, meta, lut, dp_ring, p, KNG_WALK_MODE_TUNED);
}
