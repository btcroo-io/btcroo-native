/* ============================================================================
 * BTCroo Puzzle #140 (p140-v4 Wormhole V2) — AMDGCN (gfx1201) HIP/HSACO Kernels
 *
 * Self-contained LLVM AMDGCN device C compiled with:
 *   clang -target amdgcn-amd-amdhsa -mcpu=gfx1201 -mcode-object-version=5 -O3
 * ZERO ROCm/HIP SDK headers required.
 *
 * Entrypoints (matching include/hip_abi.h):
 *   - kng_hip_mark_dead(uint32_t *meta, kng_hip_params_t p)
 *   - kng_hip_spawn(uint32_t *pts, uint32_t *meta, const uint32_t *lut,
 *                   const uint32_t *sched, uint32_t *w_hot, kng_hip_params_t p)
 *   - kng_hip_walk_ref(uint32_t *w_hot, uint32_t *meta, const uint32_t *lut,
 *                      uint32_t *dp_ring, kng_hip_params_t p)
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
#define KNG_SCHED_HDR  KNG_SCHED_HEADER_WORDS

typedef uint32_t kng_u32x4_t __attribute__((ext_vector_type(4), aligned(16)));

typedef struct {
    uint32_t d[8];
} Fe256;

typedef struct {
    uint32_t w[6];
} S192;

typedef struct {
    Fe256 x;
    Fe256 y;
    Fe256 z;
    uint32_t inf;
} JacPt;

typedef struct {
    int32_t delta;
    int32_t u;
    int32_t v;
    int32_t q;
    int32_t r;
} DivSteps30Out;

/* ==================== AMDGCN Hardware & Carry-Chain Helpers ==================== */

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

KNG_DEV_INLINE uint32_t sg_reduce_add(uint32_t val, uint32_t sg_lane) {
    val += sg_shuffle_xor(val, sg_lane, 16u);
    val += sg_shuffle_xor(val, sg_lane, 8u);
    val += sg_shuffle_xor(val, sg_lane, 4u);
    val += sg_shuffle_xor(val, sg_lane, 2u);
    val += sg_shuffle_xor(val, sg_lane, 1u);
    return val;
}

/* ==================== Solinas Field Arithmetic (secp256k1 p) ==================== */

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

KNG_DEV_INLINE bool fe_eq(Fe256 a, Fe256 b) {
    return ((a.d[0] ^ b.d[0]) | (a.d[1] ^ b.d[1]) | (a.d[2] ^ b.d[2]) | (a.d[3] ^ b.d[3]) |
            (a.d[4] ^ b.d[4]) | (a.d[5] ^ b.d[5]) | (a.d[6] ^ b.d[6]) | (a.d[7] ^ b.d[7])) == 0u;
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

KNG_DEV_INLINE Fe256 fe_norm(Fe256 a) {
    if (a.d[7] != 0xFFFFFFFFu) return a;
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

    /* Branchless Solinas fold: c is ~50% across Wave32 lanes; fc overflow is ~2^-64 */
    uint32_t m = 0u - c;
    uint32_t fc = 0u;
    r0 = uadd_carry(r0, K_SOL_LO & m, &fc);
    r1 = uadd_carry_in(r1, c, fc, &fc);
    if (fc != 0u) {
        r2 = uadd_carry(r2, fc, &fc);
        r3 = uadd_carry(r3, fc, &fc);
        r4 = uadd_carry(r4, fc, &fc);
        r5 = uadd_carry(r5, fc, &fc);
        r6 = uadd_carry(r6, fc, &fc);
        r7 = r7 + fc;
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

    /* Branchless Solinas borrow fold: bw is ~50% across Wave32 lanes; qb underflow is ~2^-64 */
    uint32_t m = 0u - bw;
    uint32_t qb = 0u;
    r0 = usub_borrow(r0, K_SOL_LO & m, &qb);
    r1 = usub_borrow_in(r1, bw, qb, &qb);
    if (qb != 0u) {
        r2 = usub_borrow(r2, qb, &qb);
        r3 = usub_borrow(r3, qb, &qb);
        r4 = usub_borrow(r4, qb, &qb);
        r5 = usub_borrow(r5, qb, &qb);
        r6 = usub_borrow(r6, qb, &qb);
        r7 = r7 - qb;
    }
    Fe256 r = { { r0, r1, r2, r3, r4, r5, r6, r7 } };
    return r;
}

KNG_DEV_INLINE Fe256 fe_neg(Fe256 a) {
    if (fe_is_zero(a)) return a;
    uint32_t bw = 0u;
    Fe256 r;
    r.d[0] = usub_borrow(0xFFFFFC2Fu, a.d[0], &bw);
    r.d[1] = usub_borrow_in(0xFFFFFFFEu, a.d[1], bw, &bw);
    r.d[2] = usub_borrow_in(0xFFFFFFFFu, a.d[2], bw, &bw);
    r.d[3] = usub_borrow_in(0xFFFFFFFFu, a.d[3], bw, &bw);
    r.d[4] = usub_borrow_in(0xFFFFFFFFu, a.d[4], bw, &bw);
    r.d[5] = usub_borrow_in(0xFFFFFFFFu, a.d[5], bw, &bw);
    r.d[6] = usub_borrow_in(0xFFFFFFFFu, a.d[6], bw, &bw);
    r.d[7] = 0xFFFFFFFFu - a.d[7] - bw;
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

KNG_DEV_INLINE Fe256 fe_reduce_512(
    uint32_t t0, uint32_t t1, uint32_t t2,  uint32_t t3,
    uint32_t t4, uint32_t t5, uint32_t t6,  uint32_t t7,
    uint32_t t8, uint32_t t9, uint32_t t10, uint32_t t11,
    uint32_t t12, uint32_t t13, uint32_t t14, uint32_t t15
) {
    const uint64_t K977 = (uint64_t)977u;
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
    if (nf != 0u) {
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

KNG_DEV_INLINE void kng_abs_diff128(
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

KNG_DEV_INLINE void kng_mul128(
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
    p = aw * (uint64_t)b0 + (uint64_t)r1;         r1 = (uint32_t)p; c = p >> 32u;
    p = aw * (uint64_t)b1 + ((uint64_t)r2 + c);   r2 = (uint32_t)p; c = p >> 32u;
    p = aw * (uint64_t)b2 + ((uint64_t)r3 + c);   r3 = (uint32_t)p; c = p >> 32u;
    p = aw * (uint64_t)b3 + ((uint64_t)r4 + c);   r4 = (uint32_t)p; r5 = (uint32_t)(p >> 32u);

    aw = (uint64_t)a2;
    p = aw * (uint64_t)b0 + (uint64_t)r2;         r2 = (uint32_t)p; c = p >> 32u;
    p = aw * (uint64_t)b1 + ((uint64_t)r3 + c);   r3 = (uint32_t)p; c = p >> 32u;
    p = aw * (uint64_t)b2 + ((uint64_t)r4 + c);   r4 = (uint32_t)p; c = p >> 32u;
    p = aw * (uint64_t)b3 + ((uint64_t)r5 + c);   r5 = (uint32_t)p; r6 = (uint32_t)(p >> 32u);

    aw = (uint64_t)a3;
    p = aw * (uint64_t)b0 + (uint64_t)r3;         r3 = (uint32_t)p; c = p >> 32u;
    p = aw * (uint64_t)b1 + ((uint64_t)r4 + c);   r4 = (uint32_t)p; c = p >> 32u;
    p = aw * (uint64_t)b2 + ((uint64_t)r5 + c);   r5 = (uint32_t)p; c = p >> 32u;
    p = aw * (uint64_t)b3 + ((uint64_t)r6 + c);   r6 = (uint32_t)p; r7 = (uint32_t)(p >> 32u);

    *z0 = r0; *z1 = r1; *z2 = r2; *z3 = r3;
    *z4 = r4; *z5 = r5; *z6 = r6; *z7 = r7;
}

KNG_DEV_INLINE void kng_sqr128(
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
    d = (uint64_t)a0 * (uint64_t)a0;                  *z0 = (uint32_t)d; d >>= 32u;
    d += (uint64_t)t1;                                *z1 = (uint32_t)d; d >>= 32u;
    d += (uint64_t)a1 * (uint64_t)a1 + (uint64_t)t2;  *z2 = (uint32_t)d; d >>= 32u;
    d += (uint64_t)t3;                                *z3 = (uint32_t)d; d >>= 32u;
    d += (uint64_t)a2 * (uint64_t)a2 + (uint64_t)t4;  *z4 = (uint32_t)d; d >>= 32u;
    d += (uint64_t)t5;                                *z5 = (uint32_t)d; d >>= 32u;
    d += (uint64_t)a3 * (uint64_t)a3 + (uint64_t)t6;  *z6 = (uint32_t)d; d >>= 32u;
    *z7 = (uint32_t)((uint64_t)t7 + d);
}

KNG_DEV_INLINE Fe256 kng_karatsuba_finish(
    uint32_t t0, uint32_t t1, uint32_t t2, uint32_t t3,
    uint32_t t4, uint32_t t5, uint32_t t6, uint32_t t7,
    uint32_t t8, uint32_t t9, uint32_t t10, uint32_t t11,
    uint32_t t12, uint32_t t13, uint32_t t14, uint32_t t15,
    uint32_t p0, uint32_t p1, uint32_t p2, uint32_t p3,
    uint32_t p4, uint32_t p5, uint32_t p6, uint32_t p7,
    uint32_t inv
) {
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

    return fe_reduce_512(t0, t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11, t12, t13, t14, t15);
}

KNG_DEV_INLINE Fe256 kng_karatsuba_finish_sub(
    uint32_t t0, uint32_t t1, uint32_t t2, uint32_t t3,
    uint32_t t4, uint32_t t5, uint32_t t6, uint32_t t7,
    uint32_t t8, uint32_t t9, uint32_t t10, uint32_t t11,
    uint32_t t12, uint32_t t13, uint32_t t14, uint32_t t15,
    uint32_t p0, uint32_t p1, uint32_t p2, uint32_t p3,
    uint32_t p4, uint32_t p5, uint32_t p6, uint32_t p7
) {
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

    return fe_reduce_512(t0, t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11, t12, t13, t14, t15);
}

KNG_DEV_INLINE Fe256 fe_mul(Fe256 a, Fe256 b) {
    uint32_t da0, da1, da2, da3, br_a;
    uint32_t db0, db1, db2, db3, br_b;
    kng_abs_diff128(a.d[4], a.d[5], a.d[6], a.d[7], a.d[0], a.d[1], a.d[2], a.d[3],
                    &da0, &da1, &da2, &da3, &br_a);
    kng_abs_diff128(b.d[4], b.d[5], b.d[6], b.d[7], b.d[0], b.d[1], b.d[2], b.d[3],
                    &db0, &db1, &db2, &db3, &br_b);
    uint32_t inv = ~(br_a ^ br_b);
    uint32_t t0, t1, t2, t3, t4, t5, t6, t7;
    uint32_t t8, t9, t10, t11, t12, t13, t14, t15;
    uint32_t p0, p1, p2, p3, p4, p5, p6, p7;
    kng_mul128(a.d[0], a.d[1], a.d[2], a.d[3], b.d[0], b.d[1], b.d[2], b.d[3],
               &t0, &t1, &t2, &t3, &t4, &t5, &t6, &t7);
    kng_mul128(a.d[4], a.d[5], a.d[6], a.d[7], b.d[4], b.d[5], b.d[6], b.d[7],
               &t8, &t9, &t10, &t11, &t12, &t13, &t14, &t15);
    kng_mul128(da0, da1, da2, da3, db0, db1, db2, db3,
               &p0, &p1, &p2, &p3, &p4, &p5, &p6, &p7);
    return kng_karatsuba_finish(t0, t1, t2, t3, t4, t5, t6, t7,
                                t8, t9, t10, t11, t12, t13, t14, t15,
                                p0, p1, p2, p3, p4, p5, p6, p7, inv);
}

KNG_DEV_INLINE Fe256 fe_sqr(Fe256 a) {
    uint32_t da0, da1, da2, da3, br_a;
    kng_abs_diff128(a.d[4], a.d[5], a.d[6], a.d[7], a.d[0], a.d[1], a.d[2], a.d[3],
                    &da0, &da1, &da2, &da3, &br_a);
    uint32_t t0, t1, t2, t3, t4, t5, t6, t7;
    uint32_t t8, t9, t10, t11, t12, t13, t14, t15;
    uint32_t p0, p1, p2, p3, p4, p5, p6, p7;
    kng_sqr128(a.d[0], a.d[1], a.d[2], a.d[3], &t0, &t1, &t2, &t3, &t4, &t5, &t6, &t7);
    kng_sqr128(a.d[4], a.d[5], a.d[6], a.d[7], &t8, &t9, &t10, &t11, &t12, &t13, &t14, &t15);
    kng_sqr128(da0, da1, da2, da3, &p0, &p1, &p2, &p3, &p4, &p5, &p6, &p7);
    return kng_karatsuba_finish_sub(t0, t1, t2, t3, t4, t5, t6, t7,
                                    t8, t9, t10, t11, t12, t13, t14, t15,
                                    p0, p1, p2, p3, p4, p5, p6, p7);
}

/* ==================== 9-Limb 30-bit SafeGCD30 Inversion ==================== */

KNG_DEV_INLINE DivSteps30Out safegcd_divsteps30(int32_t delta_in, uint32_t f0_in, uint32_t g0_in) {
    int32_t delta = delta_in;
    uint32_t f0 = f0_in, g0 = g0_in;
    uint32_t uu = 1u, vv = 0u, qq = 0u, rr = 1u;
    for (uint32_t s = 0u; s < 30u; ++s) {
        uint32_t g_odd = g0 & 1u;
        uint32_t mask  = 0u - g_odd;
        bool swap      = (g_odd != 0u) && (delta > 0);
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
    DivSteps30Out out = { delta, (int32_t)uu, (int32_t)vv, (int32_t)qq, (int32_t)rr };
    return out;
}

KNG_DEV_INLINE Fe256 fe_inv_safegcd30(Fe256 a_in) {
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

    int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0, d4 = 0, d5 = 0, d6 = 0, d7 = 0, d8 = 0;
    int32_t e0 = 1, e1 = 0, e2 = 0, e3 = 0, e4 = 0, e5 = 0, e6 = 0, e7 = 0, e8 = 0;
    int32_t delta = 1;

    for (uint32_t batch = 0u; batch < 25u; ++batch) {
        if ((g0 | g1 | g2 | g3 | g4 | g5 | g6 | g7 | g8) == 0) break;

        DivSteps30Out ds = safegcd_divsteps30(delta, (uint32_t)f0, (uint32_t)g0);
        delta = ds.delta;
        int64_t u = (int64_t)ds.u, v = (int64_t)ds.v;
        int64_t q = (int64_t)ds.q, r = (int64_t)ds.r;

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
        int64_t md_init = (int64_t)(ds.u & sd) + (int64_t)(ds.v & se);
        int64_t me_init = (int64_t)(ds.q & sd) + (int64_t)(ds.r & se);
        int64_t cd = u * (int64_t)d0 + v * (int64_t)e0;
        int64_t ce = q * (int64_t)d0 + r * (int64_t)e0;
        int64_t md_adj = (int64_t)(((uint32_t)md_init - (KNG_P_INV30 * (uint32_t)cd)) & 0x3FFFFFFFu);
        int64_t me_adj = (int64_t)(((uint32_t)me_init - (KNG_P_INV30 * (uint32_t)ce)) & 0x3FFFFFFFu);
        int64_t md = md_init - md_adj;
        int64_t me = me_init - me_adj;
        cd = (cd - md * (int64_t)977) >> 30;
        ce = (ce - me * (int64_t)977) >> 30;

        cd += u * (int64_t)d1 + v * (int64_t)e1 - md * (int64_t)4;
        ce += q * (int64_t)d1 + r * (int64_t)e1 - me * (int64_t)4;
        d0 = (int32_t)cd & 0x3FFFFFFF; e0 = (int32_t)ce & 0x3FFFFFFF; cd >>= 30; ce >>= 30;

        cd += u * (int64_t)d2 + v * (int64_t)e2; ce += q * (int64_t)d2 + r * (int64_t)e2; d1 = (int32_t)cd & 0x3FFFFFFF; e1 = (int32_t)ce & 0x3FFFFFFF; cd >>= 30; ce >>= 30;
        cd += u * (int64_t)d3 + v * (int64_t)e3; ce += q * (int64_t)d3 + r * (int64_t)e3; d2 = (int32_t)cd & 0x3FFFFFFF; e2 = (int32_t)ce & 0x3FFFFFFF; cd >>= 30; ce >>= 30;
        cd += u * (int64_t)d4 + v * (int64_t)e4; ce += q * (int64_t)d4 + r * (int64_t)e4; d3 = (int32_t)cd & 0x3FFFFFFF; e3 = (int32_t)ce & 0x3FFFFFFF; cd >>= 30; ce >>= 30;
        cd += u * (int64_t)d5 + v * (int64_t)e5; ce += q * (int64_t)d5 + r * (int64_t)e5; d4 = (int32_t)cd & 0x3FFFFFFF; e4 = (int32_t)ce & 0x3FFFFFFF; cd >>= 30; ce >>= 30;
        cd += u * (int64_t)d6 + v * (int64_t)e6; ce += q * (int64_t)d6 + r * (int64_t)e6; d5 = (int32_t)cd & 0x3FFFFFFF; e5 = (int32_t)ce & 0x3FFFFFFF; cd >>= 30; ce >>= 30;
        cd += u * (int64_t)d7 + v * (int64_t)e7; ce += q * (int64_t)d7 + r * (int64_t)e7; d6 = (int32_t)cd & 0x3FFFFFFF; e6 = (int32_t)ce & 0x3FFFFFFF; cd >>= 30; ce >>= 30;

        cd += u * (int64_t)d8 + v * (int64_t)e8 + (md << 16);
        ce += q * (int64_t)d8 + r * (int64_t)e8 + (me << 16);
        d7 = (int32_t)cd & 0x3FFFFFFF; e7 = (int32_t)ce & 0x3FFFFFFF; cd >>= 30; ce >>= 30;
        d8 = (int32_t)cd; e8 = (int32_t)ce;
    }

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

KNG_DEV_INLINE bool fe_le_half_p(Fe256 y) {
    if (y.d[7] != 0x7FFFFFFFu) return y.d[7] < 0x7FFFFFFFu;
    if ((y.d[1] & y.d[2] & y.d[3] & y.d[4] & y.d[5] & y.d[6]) != 0xFFFFFFFFu) return true;
    return y.d[0] <= 0x7FFFFE17u;
}

KNG_DEV_INLINE int32_t fe_limb7_msb_sign(Fe256 jy, Fe256 a, Fe256 b) {
    uint32_t a0 = a.d[0], a1 = a.d[1], a2 = a.d[2], a3 = a.d[3];
    uint32_t a4 = a.d[4], a5 = a.d[5], a6 = a.d[6], a7 = a.d[7];
    uint32_t b0 = b.d[0], b1 = b.d[1], b2 = b.d[2], b3 = b.d[3];
    uint32_t b4 = b.d[4], b5 = b.d[5], b6 = b.d[6], b7 = b.d[7];
    uint32_t w7 = jy.d[7]
        + (a0 * b7) + (a1 * b6) + (a2 * b5) + (a3 * b4)
        + (a4 * b3) + (a5 * b2) + (a6 * b1) + (a7 * b0)
        + u32_mulhi(a0, b6) + u32_mulhi(a1, b5) + u32_mulhi(a2, b4)
        + u32_mulhi(a3, b3) + u32_mulhi(a4, b2) + u32_mulhi(a5, b1)
        + u32_mulhi(a6, b0) + u32_mulhi(a6, b7) + u32_mulhi(a7, b6);
    uint64_t p77 = (uint64_t)a7 * (uint64_t)b7;
    uint32_t p77_lo = (uint32_t)p77;
    uint32_t p77_hi = (uint32_t)(p77 >> 32u);
    w7 += p77_lo + (p77_hi * 977u) + u32_mulhi(p77_lo, 977u);
    if (((w7 + 2048u) & 0x7FFFFFFFu) <= 2048u) {
        Fe256 y = fe_neg(fe_norm(fe_add(jy, fe_mul(a, b))));
        if (fe_is_zero(y)) return 0;
        return fe_le_half_p(y) ? 1 : -1;
    }
    return (w7 >= 0x80000000u) ? 1 : -1;
}

/* ==================== LUT, Buffer, and S192 Helpers ==================== */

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

KNG_DEV_INLINE void pt_store(uint32_t *pts, uint32_t plane, uint32_t stride, uint32_t idx, Fe256 a) {
    kng_u32x4_t *pts_u4 = (kng_u32x4_t *)pts;
    kng_u32x4_t lo = { a.d[0], a.d[1], a.d[2], a.d[3] };
    kng_u32x4_t hi = { a.d[4], a.d[5], a.d[6], a.d[7] };
    pts_u4[plane * stride + idx]        = lo;
    pts_u4[(plane + 1u) * stride + idx] = hi;
}

KNG_DEV_INLINE Fe256 whot_load_fe(const uint32_t *w_hot, uint32_t tbase, uint32_t sub_off) {
    const kng_u32x4_t *hot_u4 = (const kng_u32x4_t *)w_hot;
    kng_u32x4_t lo = hot_u4[tbase + sub_off];
    kng_u32x4_t hi = hot_u4[tbase + sub_off + 32u];
    Fe256 r = { { lo[0], lo[1], lo[2], lo[3], hi[0], hi[1], hi[2], hi[3] } };
    return r;
}

KNG_DEV_INLINE void whot_store_fe(uint32_t *w_hot, uint32_t tbase, uint32_t sub_off, Fe256 a) {
    kng_u32x4_t *hot_u4 = (kng_u32x4_t *)w_hot;
    kng_u32x4_t lo = { a.d[0], a.d[1], a.d[2], a.d[3] };
    kng_u32x4_t hi = { a.d[4], a.d[5], a.d[6], a.d[7] };
    hot_u4[tbase + sub_off]       = lo;
    hot_u4[tbase + sub_off + 32u] = hi;
}

KNG_DEV_INLINE S192 s192_zero(void) {
    S192 r = { { 0u, 0u, 0u, 0u, 0u, 0u } };
    return r;
}

KNG_DEV_INLINE S192 s192_from_u32(uint32_t v) {
    S192 r = { { v, 0u, 0u, 0u, 0u, 0u } };
    return r;
}

KNG_DEV_INLINE bool s192_is_neg(S192 a) {
    return (a.w[5] & 0x80000000u) != 0u;
}

KNG_DEV_INLINE bool s192_is_zero(S192 a) {
    return (a.w[0] | a.w[1] | a.w[2] | a.w[3] | a.w[4] | a.w[5]) == 0u;
}

KNG_DEV_INLINE S192 s192_neg(S192 a) {
    S192 r;
    uint64_t c = 1ULL;
    for (int i = 0; i < 6; ++i) {
        uint64_t s = (uint64_t)(~a.w[i]) + c;
        r.w[i] = (uint32_t)s;
        c = s >> 32u;
    }
    return r;
}

KNG_DEV_INLINE S192 s192_add(S192 a, S192 b) {
    S192 r;
    uint64_t c = 0ULL;
    for (int i = 0; i < 6; ++i) {
        uint64_t s = (uint64_t)a.w[i] + (uint64_t)b.w[i] + c;
        r.w[i] = (uint32_t)s;
        c = s >> 32u;
    }
    return r;
}

KNG_DEV_INLINE S192 s192_sub(S192 a, S192 b) {
    S192 r;
    uint32_t bw = 0u;
    for (int i = 0; i < 6; ++i) {
        r.w[i] = usub_borrow_in(a.w[i], b.w[i], bw, &bw);
    }
    return r;
}

KNG_DEV_INLINE S192 s192_mul_u32(S192 a, uint32_t m) {
    S192 r;
    uint64_t c = 0ULL;
    uint64_t mw = (uint64_t)m;
    for (int i = 0; i < 6; ++i) {
        uint64_t p = (uint64_t)a.w[i] * mw + c;
        r.w[i] = (uint32_t)p;
        c = p >> 32u;
    }
    return r;
}

KNG_DEV_INLINE void u64_divmod_u32(uint32_t hi_rem, uint32_t lo_word, uint32_t d, uint32_t *q_out, uint32_t *rem_out) {
    uint32_t rem = hi_rem;
    uint32_t q = 0u;
    for (int bit = 31; bit >= 0; --bit) {
        uint32_t top_bit = rem >> 31u;
        rem = (rem << 1u) | ((lo_word >> (uint32_t)bit) & 1u);
        q <<= 1u;
        if (top_bit != 0u || rem >= d) {
            rem -= d;
            q |= 1u;
        }
    }
    *q_out = q;
    *rem_out = rem;
}

KNG_DEV_INLINE S192 s192_udiv_u32(S192 a, uint32_t d) {
    S192 q = s192_zero();
    if (d == 0u) return q;
    uint32_t rem = 0u;
    for (int i = 5; i >= 0; --i) {
        uint32_t qi = 0u, nr = 0u;
        u64_divmod_u32(rem, a.w[i], d, &qi, &nr);
        q.w[i] = qi;
        rem = nr;
    }
    return q;
}

KNG_DEV_INLINE uint32_t s192_umod_u32(S192 a, uint32_t d) {
    if (d == 0u) return 0u;
    uint32_t rem = 0u;
    for (int i = 5; i >= 0; --i) {
        uint32_t qi = 0u, nr = 0u;
        u64_divmod_u32(rem, a.w[i], d, &qi, &nr);
        rem = nr;
    }
    return rem;
}

KNG_DEV_INLINE int32_t s192_cmp_u(S192 a, S192 b) {
    for (int i = 5; i >= 0; --i) {
        if (a.w[i] != b.w[i]) return (a.w[i] < b.w[i]) ? -1 : 1;
    }
    return 0;
}

KNG_DEV_INLINE S192 s192_mask_below(S192 cand, S192 lim) {
    int top = 5;
    if (lim.w[5] == 0u) top = 4;
    if (top == 4 && lim.w[4] == 0u) top = 3;
    if (top == 3 && lim.w[3] == 0u) top = 2;
    if (top == 2 && lim.w[2] == 0u) top = 1;
    if (top == 1 && lim.w[1] == 0u) top = 0;
    uint32_t lw = 0u;
    for (int i = 0; i < 6; ++i) {
        if (i == top) lw = lim.w[i];
    }
    int msb = (lw == 0u) ? -1 : (31 - __builtin_clz(lw));
    uint32_t mask = (msb < 0) ? 0u : ((msb >= 31) ? 0xFFFFFFFFu : ((1u << (uint32_t)(msb + 1)) - 1u));
    S192 res = s192_zero();
    for (int i = 0; i < 6; ++i) {
        if (i < top) res.w[i] = cand.w[i];
        else if (i == top) res.w[i] = cand.w[i] & mask;
    }
    return res;
}

KNG_DEV_INLINE S192 s192_reconstruct(S192 s0, uint32_t eps_neg, uint64_t dlo, uint64_t dhi, uint32_t L) {
    S192 base = (eps_neg != 0u) ? s192_neg(s0) : s0;
    uint32_t w3 = (uint32_t)(dhi >> 32u);
    uint32_t s_ext = ((w3 & 0x80000000u) != 0u) ? 0xFFFFFFFFu : 0u;
    S192 dl192;
    dl192.w[0] = (uint32_t)dlo;        dl192.w[1] = (uint32_t)(dlo >> 32u);
    dl192.w[2] = (uint32_t)dhi;        dl192.w[3] = w3;
    dl192.w[4] = s_ext;                dl192.w[5] = s_ext;
    return s192_add(base, s192_mul_u32(dl192, L));
}

/* ==================== Jacobian Mixed Addition (Spawn) ==================== */

KNG_DEV_INLINE JacPt jac_double(JacPt p) {
    Fe256 py = fe_norm(p.y);
    if (p.inf != 0u || fe_is_zero(py)) {
        JacPt infp = { fe_zero(), fe_zero(), fe_one(), 1u };
        return infp;
    }
    Fe256 xx = fe_sqr(p.x);
    Fe256 yy = fe_sqr(py);
    Fe256 yyyy = fe_sqr(yy);
    Fe256 t = fe_mul(p.x, yy);
    Fe256 s = fe_add(t, t); s = fe_add(s, s);
    Fe256 m = fe_add(xx, xx); m = fe_add(m, xx);
    Fe256 rx = fe_sub(fe_sub(fe_sqr(m), s), s);
    Fe256 ry = fe_mul(m, fe_sub(s, rx));
    Fe256 y8 = fe_add(yyyy, yyyy); y8 = fe_add(y8, y8); y8 = fe_add(y8, y8);
    ry = fe_sub(ry, y8);
    Fe256 rz = fe_mul(py, p.z); rz = fe_add(rz, rz);
    JacPt out = { fe_norm(rx), fe_norm(ry), fe_norm(rz), 0u };
    return out;
}

KNG_DEV_INLINE JacPt jac_madd(JacPt p, Fe256 qx, Fe256 qy) {
    if (p.inf != 0u) {
        JacPt q = { qx, qy, fe_one(), 0u };
        return q;
    }
    Fe256 z1z1 = fe_sqr(p.z);
    Fe256 u2 = fe_mul(qx, z1z1);
    Fe256 s2 = fe_mul(fe_mul(qy, p.z), z1z1);
    Fe256 h = fe_norm(fe_sub(u2, p.x));
    Fe256 rr = fe_norm(fe_sub(s2, p.y));
    if (fe_is_zero(h)) {
        if (fe_is_zero(rr)) return jac_double(p);
        JacPt infp = { fe_zero(), fe_zero(), fe_one(), 1u };
        return infp;
    }
    Fe256 hh = fe_sqr(h);
    Fe256 hhh = fe_mul(h, hh);
    Fe256 v = fe_mul(p.x, hh);
    Fe256 rx = fe_sub(fe_sub(fe_sub(fe_sqr(rr), hhh), v), v);
    Fe256 ry = fe_sub(fe_mul(rr, fe_sub(v, rx)), fe_mul(p.y, hhh));
    Fe256 rz = fe_mul(p.z, h);
    JacPt out = { fe_norm(rx), fe_norm(ry), fe_norm(rz), 0u };
    return out;
}

/* ==================== SplitMix64 RNG & Rare Step ==================== */

KNG_DEV_INLINE uint32_t rng_step(uint32_t *rlo, uint32_t *rhi) {
    uint64_t s = (((uint64_t)(*rhi) << 32u) | (uint64_t)(*rlo)) + 0x9E3779B97F4A7C15ULL;
    *rlo = (uint32_t)s;
    *rhi = (uint32_t)(s >> 32u);
    uint64_t z = s;
    z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27u)) * 0x94D049BB133111EBULL;
    z = z ^ (z >> 31u);
    return (uint32_t)z;
}

KNG_DEV_INLINE void wh_step_rare(
    uint32_t *io_mode, uint32_t *io_j_next,
    uint32_t *r0, uint32_t *r1, uint32_t *r2, uint32_t *r3,
    uint32_t *r4, uint32_t *r5, uint32_t *r6, uint32_t *r7, uint32_t *r8,
    uint32_t cur_x0, uint32_t cur_x1, uint32_t esc_att, bool do_rare, uint64_t max_trail_ticks
) {
    uint32_t mode = *io_mode;
    uint32_t next_mode = mode;
    uint64_t st64 = kng_wh_state64(cur_x0, cur_x1, *io_j_next, esc_att);

    if (mode == KNG_MODE_CANON_ESC) {
        if (do_rare) {
            uint64_t trl = (((uint64_t)(*r6) << 32u) | (uint64_t)(*r5)) + 1ULL;
            if (max_trail_ticks > 0ULL && trl >= max_trail_ticks) { *io_mode = KNG_MODE_DEAD; return; }
            *r5 = (uint32_t)trl; *r6 = (uint32_t)(trl >> 32u);
        }
        uint32_t reentry = (*r4 >> 16u) & 31u;
        *r0 = (uint32_t)st64; *r1 = (uint32_t)(st64 >> 32u);
        *r2 = *r0; *r3 = *r1;
        *r4 = (reentry << 16u) | (1u << 27u);
        *io_mode = KNG_MODE_NORM;
        return;
    }

    if (mode == KNG_MODE_CANON_FIND) {
        uint32_t cy_steps = (*r4 & 0xFFFFu) + 1u;
        uint32_t reentry  = (*r4 >> 16u) & 31u;
        uint64_t tort_s = ((uint64_t)(*r1) << 32u) | (uint64_t)(*r0);
        uint64_t tort_f = ((uint64_t)(*r3) << 32u) | (uint64_t)(*r2);
        if (st64 < tort_f) { tort_f = st64; *r2 = (uint32_t)st64; *r3 = (uint32_t)(st64 >> 32u); }
        if (st64 == tort_s) {
            uint64_t hist = ((uint64_t)(*r8) << 32u) | (uint64_t)(*r7);
            uint32_t h21 = (uint32_t)((tort_f ^ (tort_f >> 21u) ^ (tort_f >> 42u)) & 0x1FFFFFULL) | 1u;
            uint32_t h0  = (uint32_t)(hist & 0x1FFFFFULL);
            uint32_t h1  = (uint32_t)((hist >> 21u) & 0x1FFFFFULL);
            uint32_t h2  = (uint32_t)((hist >> 42u) & 0x1FFFFFULL);
            if (h21 == h0 || h21 == h1 || h21 == h2) reentry = (reentry + 1u) & 31u;
            else reentry = 0u;
            if (h21 != h0) {
                uint64_t mask63 = 0x7FFFFFFFFFFFFFFFULL;
                hist = ((hist << 21u) | (uint64_t)h21) & mask63;
                *r7 = (uint32_t)hist; *r8 = (uint32_t)(hist >> 32u);
            }
            if (st64 == tort_f) next_mode = KNG_MODE_CANON_ESC;
            else { next_mode = KNG_MODE_CANON_SEEK; cy_steps = 0u; }
            *r4 = (cy_steps & 0xFFFFu) | (reentry << 16u);
        } else if (cy_steps >= 512u) {
            next_mode = KNG_MODE_NORM;
            *r0 = (uint32_t)st64; *r1 = (uint32_t)(st64 >> 32u);
            *r2 = *r0; *r3 = *r1;
            *r4 = (reentry << 16u) | (1u << 27u);
        } else {
            *r4 = (cy_steps & 0xFFFFu) | (reentry << 16u);
        }
        if (do_rare) {
            uint64_t trl = (((uint64_t)(*r6) << 32u) | (uint64_t)(*r5)) + 1ULL;
            *r5 = (uint32_t)trl; *r6 = (uint32_t)(trl >> 32u);
            if (max_trail_ticks > 0ULL && trl >= max_trail_ticks) { *io_mode = KNG_MODE_DEAD; return; }
        }
        if (next_mode == KNG_MODE_CANON_ESC) *io_j_next = kng_wh_brent_j(cur_x0, cur_x1, reentry);
        *io_mode = next_mode;
        return;
    }

    if (mode == KNG_MODE_CANON_SEEK) {
        uint32_t cy_steps = (*r4 & 0xFFFFu) + 1u;
        uint32_t reentry  = (*r4 >> 16u) & 31u;
        uint64_t tort_f = ((uint64_t)(*r3) << 32u) | (uint64_t)(*r2);
        if (st64 == tort_f) {
            next_mode = KNG_MODE_CANON_ESC;
            *r4 = (cy_steps & 0xFFFFu) | (reentry << 16u);
        } else if (cy_steps >= 512u) {
            next_mode = KNG_MODE_NORM;
            *r0 = (uint32_t)st64; *r1 = (uint32_t)(st64 >> 32u);
            *r2 = *r0; *r3 = *r1;
            *r4 = (reentry << 16u) | (1u << 27u);
        } else {
            *r4 = (cy_steps & 0xFFFFu) | (reentry << 16u);
        }
        if (do_rare) {
            uint64_t trl = (((uint64_t)(*r6) << 32u) | (uint64_t)(*r5)) + 1ULL;
            *r5 = (uint32_t)trl; *r6 = (uint32_t)(trl >> 32u);
            if (max_trail_ticks > 0ULL && trl >= max_trail_ticks) { *io_mode = KNG_MODE_DEAD; return; }
        }
        if (next_mode == KNG_MODE_CANON_ESC) *io_j_next = kng_wh_brent_j(cur_x0, cur_x1, reentry);
        *io_mode = next_mode;
        return;
    }

    if (do_rare) {
        uint64_t trl = (((uint64_t)(*r6) << 32u) | (uint64_t)(*r5)) + 1ULL;
        if (max_trail_ticks > 0ULL && trl >= max_trail_ticks) { *io_mode = KNG_MODE_DEAD; return; }
        *r5 = (uint32_t)trl; *r6 = (uint32_t)(trl >> 32u);
        uint64_t tort_s = ((uint64_t)(*r1) << 32u) | (uint64_t)(*r0);
        uint64_t tort_f = ((uint64_t)(*r3) << 32u) | (uint64_t)(*r2);
        uint32_t blam     = (*r4 & 0xFFFFu) + 1u;
        uint32_t reentry  = (*r4 >> 16u) & 31u;
        uint32_t bpow_exp = (*r4 >> 27u) & 31u;
        if (st64 == tort_f || st64 == tort_s) {
            next_mode = KNG_MODE_CANON_FIND;
            *r0 = (uint32_t)st64; *r1 = (uint32_t)(st64 >> 32u);
            *r2 = *r0; *r3 = *r1;
            *r4 = (reentry << 16u);
        } else {
            if (((uint32_t)trl & 7u) == 0u) { *r2 = (uint32_t)st64; *r3 = (uint32_t)(st64 >> 32u); }
            if (blam >= (1u << bpow_exp)) {
                *r0 = (uint32_t)st64; *r1 = (uint32_t)(st64 >> 32u);
                bpow_exp = (bpow_exp >= 9u) ? 1u : (bpow_exp + 1u);
                blam = 0u;
            }
            *r4 = (blam & 0xFFFFu) | (reentry << 16u) | ((bpow_exp & 31u) << 27u);
        }
    }
    *io_mode = next_mode;
}

KNG_DEV_INLINE void emit_dp_record(
    const uint32_t *meta,
    kng_hip_output_ring_t *ring,
    uint32_t stride, uint32_t idx, Fe256 rx, uint32_t eps_step, int32_t a0,
    uint64_t dlo, uint64_t dhi, uint32_t L, uint64_t k_br_mask, uint32_t is_micro
) {
    uint32_t cap = (is_micro == 0u) ? KNG_FULL_DP_RING_CAP : KNG_MICRO_DP_RING_CAP;
    uint32_t slot = (is_micro == 0u)
        ? __atomic_fetch_add(&ring->dp_count, 1u, __ATOMIC_RELAXED)
        : __atomic_fetch_add(&ring->micro_count, 1u, __ATOMIC_RELAXED);
    if (slot >= cap) return;
    uint32_t out_idx = (is_micro == 0u) ? slot : (KNG_FULL_DP_RING_CAP + slot);

    S192 s0;
    for (uint32_t k = 0u; k < 6u; ++k) s0.w[k] = meta[(KNG_META_S0_0 + k) * stride + idx];
    S192 s_cur = s192_reconstruct(s0, eps_step, dlo, dhi, L);

    uint64_t trl = ((uint64_t)meta[KNG_META_RARE_6 * stride + idx] << 32u)
                 | (uint64_t)meta[KNG_META_RARE_5 * stride + idx];
    uint64_t approx_steps = (trl * (k_br_mask + 1ULL)) + 1ULL;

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

/* ==================== Kernel 1: kng_hip_mark_dead ==================== */

__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(64, 256)))
void kng_hip_mark_dead(uint32_t *meta, kng_hip_params_t p) {
    uint32_t tid = __builtin_amdgcn_workitem_id_x();
    uint32_t wgid = __builtin_amdgcn_workgroup_id_x();
    uint32_t gid = wgid * KNG_HIP_MARK_DEAD_LOCAL_X + tid;
    if (gid >= p.mark_count) return;
    uint32_t idx = p.mark_offset + gid;
    if (idx < p.num_walkers) {
        meta[KNG_META_FLAGS * p.num_walkers + idx] = kng_dead_flags();
    }
}

/* ==================== Kernel 2: kng_hip_spawn ==================== */

__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(64, 64)))
void kng_hip_spawn(
    uint32_t *pts,
    uint32_t *meta,
    const uint32_t *lut,
    const uint32_t *sched,
    uint32_t *w_hot,
    kng_hip_params_t p
) {
    uint32_t tid = __builtin_amdgcn_workitem_id_x();
    uint32_t wgid = __builtin_amdgcn_workgroup_id_x();
    uint32_t gid = wgid * KNG_HIP_SPAWN_LOCAL_X + tid;
    if (gid >= p.spawn_count) return;
    uint32_t idx = p.spawn_offset + gid;
    const uint32_t stride = p.num_walkers;
    if (idx >= stride) return;
    if (kng_flag_mode(meta[KNG_META_FLAGS * stride + idx]) != KNG_MODE_DEAD) return;

    const uint32_t R     = p.sched_R;
    const uint32_t NbT   = p.sched_NbT;
    const uint32_t NbW   = p.sched_NbW;
    const uint32_t S     = p.sched_S;
    const uint32_t NV    = p.sched_NV;
    const uint32_t L     = p.sched_L;
    const uint32_t tmode = p.sched_tame_mode;

    uint32_t rlo = meta[KNG_META_RNG_LO * stride + idx];
    uint32_t rhi = meta[KNG_META_RNG_HI * stride + idx];
    if (rlo == 0u && rhi == 0u) rlo = idx + 1u;

    uint32_t col = rng_step(&rlo, &rhi) % NV;
    float u01 = (float)rng_step(&rlo, &rhi) * (1.0f / 4294967296.0f);
    uint32_t snv = S * NV;
    uint32_t stg = (p.stage < S) ? p.stage : (S - 1u);
    uint32_t aoff = stg * NV + col;
    union { uint32_t u; float f; } uf;
    uf.u = sched[KNG_SCHED_HDR + aoff];
    float aprob = uf.f;
    uint32_t aidx = sched[KNG_SCHED_HDR + snv + aoff];
    uint32_t lo = (u01 < aprob) ? col : aidx;
    if (lo >= NV) lo = col;

    uint32_t ia = 0u, part = 0u, d = 0u;
    if (lo < NbT * R) {
        ia = 0u; part = lo / R; d = lo % R;
    } else {
        uint32_t t = lo - NbT * R;
        uint32_t sa = NbW * R;
        ia = 1u + (t / sa);
        if (ia >= 4u) ia = 3u;
        uint32_t rem = t % sa;
        part = rem / R;
        d = rem % R;
    }

    int32_t ro_off = (int32_t)sched[124u + ia * R + d];
    int32_t cnt    = (int32_t)sched[124u + ia * R + d + 1u] - ro_off;
    uint32_t r_val = 0u;
    uint32_t r_rnd = rng_step(&rlo, &rhi);
    if (cnt > 0) {
        r_val = sched[KNG_SCHED_HDR + 2u * snv + (uint32_t)ro_off + (r_rnd % (uint32_t)cnt)];
    }

    S192 U = s192_zero();
    if (ia == 0u && (tmode == 0u || (tmode == 3u && part == 0u))) {
        S192 H_T;
        for (uint32_t i = 0u; i < 6u; ++i) H_T.w[i] = sched[118u + i];
        S192 n_pts = s192_udiv_u32(H_T, L);
        S192 q_mag = s192_zero();
        for (int att = 0; att < 8; ++att) {
            S192 cand;
            for (uint32_t i = 0u; i < 6u; ++i) cand.w[i] = rng_step(&rlo, &rhi);
            q_mag = s192_mask_below(cand, n_pts);
            if (s192_cmp_u(q_mag, n_pts) < 0) break;
        }
        if (s192_cmp_u(q_mag, n_pts) >= 0) q_mag = s192_sub(q_mag, n_pts);
        S192 mag = s192_add(s192_mul_u32(q_mag, L), s192_from_u32(r_val));
        U = ((rng_step(&rlo, &rhi) & 1u) != 0u) ? s192_neg(mag) : mag;
        if (s192_is_zero(U)) U = s192_from_u32(L);
    } else {
        uint32_t p_sp = (ia > 0u || tmode != 3u) ? part : (part - 1u);
        S192 B;
        for (uint32_t i = 0u; i < 6u; ++i) B.w[i] = sched[16u + ia * 6u + i];
        S192 lo_u = s192_mul_u32(B, p_sp);
        uint32_t mod_lo = s192_umod_u32(lo_u, L);
        uint32_t adj = ((r_val + L) - mod_lo) % L;
        S192 first = s192_add(lo_u, s192_from_u32(adj));
        S192 n_pts = s192_udiv_u32(B, L);
        S192 q_off = s192_zero();
        for (int att = 0; att < 8; ++att) {
            S192 cand;
            for (uint32_t i = 0u; i < 6u; ++i) cand.w[i] = rng_step(&rlo, &rhi);
            q_off = s192_mask_below(cand, n_pts);
            if (s192_cmp_u(q_off, n_pts) < 0) break;
        }
        if (s192_cmp_u(q_off, n_pts) >= 0) q_off = s192_sub(q_off, n_pts);
        S192 mag = s192_add(first, s192_mul_u32(q_off, L));
        if (s192_is_zero(mag)) mag = s192_from_u32(L);
        U = ((rng_step(&rlo, &rhi) & 1u) != 0u) ? s192_neg(mag) : mag;
    }

    int32_t a0 = (int32_t)sched[ia];
    bool ok = false;
    Fe256 aff_x = fe_zero(), aff_y = fe_zero();
    for (int att = 0; att < 2; ++att) {
        JacPt jp = { fe_zero(), fe_zero(), fe_one(), 1u };
        if (ia > 0u) {
            jp.x = fe_load_lut(lut, 12160u + ia * 8u);
            jp.y = fe_load_lut(lut, 12288u + ia * 8u);
            jp.z = fe_one();
            jp.inf = 0u;
        }
        bool neg_u = s192_is_neg(U);
        S192 au = neg_u ? s192_neg(U) : U;
        for (uint32_t w = 0u; w < 6u; ++w) {
            uint32_t word = au.w[w];
            for (uint32_t b_off = 0u; b_off < 4u; ++b_off) {
                uint32_t nib = (word >> (b_off * 8u)) & 0xFFu;
                if (nib != 0u) {
                    uint32_t gidx = (w * 4u + b_off) * 256u + nib;
                    Fe256 gx = fe_load_lut(lut, 12416u + gidx * 8u);
                    Fe256 gy = fe_load_lut(lut, 61568u + gidx * 8u);
                    if (neg_u) gy = fe_neg(gy);
                    jp = jac_madd(jp, gx, gy);
                }
            }
        }
        if (jp.inf == 0u && !fe_is_zero(fe_norm(jp.z))) {
            Fe256 inv_z  = fe_inv_safegcd30(jp.z);
            Fe256 inv_z2 = fe_sqr(inv_z);
            Fe256 inv_z3 = fe_mul(inv_z2, inv_z);
            aff_x = fe_norm(fe_mul(jp.x, inv_z2));
            aff_y = fe_norm(fe_mul(jp.y, inv_z3));
            if (!fe_is_zero(aff_y)) { ok = true; break; }
        }
        U = s192_add(U, s192_from_u32(L));
    }

    meta[KNG_META_RNG_LO * stride + idx] = rlo;
    meta[KNG_META_RNG_HI * stride + idx] = rhi;
    if (!ok) { meta[KNG_META_FLAGS * stride + idx] = kng_dead_flags(); return; }

    uint32_t eps_neg = fe_le_half_p(aff_y) ? 0u : 1u;
    Fe256 y_pos = (eps_neg != 0u) ? fe_neg(aff_y) : aff_y;
    Fe256 jx0, jy0;
    kng_u32x4_t jm0;
    load_jump_lut(lut, 0u, &jx0, &jy0, &jm0);
    uint32_t i_cur = fe_eq(aff_x, jx0) ? 1u : 0u;
    if (i_cur != 0u) {
        load_jump_lut(lut, 1u, &jx0, &jy0, &jm0);
        if (fe_eq(aff_x, jx0)) { meta[KNG_META_FLAGS * stride + idx] = kng_dead_flags(); return; }
    }
    Fe256 wlam = fe_norm(fe_mul(fe_sub(y_pos, jy0), fe_inv_safegcd30(fe_sub(aff_x, jx0))));
    uint32_t j_next = kng_wh_main_j(aff_x.d[2], aff_x.d[3]);

    pt_store(pts, 0u, stride, idx, aff_x);
    pt_store(pts, 2u, stride, idx, wlam);
    if (p.use_w_hot != 0u) {
        uint32_t tbase = (idx >> 5u) * KNG_HIP_WHOT_TILE_U4 + (idx & 31u);
        whot_store_fe(w_hot, tbase,  0u, aff_x);
        whot_store_fe(w_hot, tbase, 64u, wlam);
        kng_u32x4_t *hot_u4 = (kng_u32x4_t *)w_hot;
        kng_u32x4_t z4 = { 0u, 0u, 0u, 0u };
        hot_u4[tbase + 128u] = z4;
    }

    for (uint32_t k = 0u; k < 6u; ++k) meta[(KNG_META_S0_0 + k) * stride + idx] = U.w[k];
    meta[KNG_META_DL0 * stride + idx] = 0u;
    meta[KNG_META_DL1 * stride + idx] = 0u;
    meta[KNG_META_DL2 * stride + idx] = 0u;
    meta[KNG_META_DL3 * stride + idx] = 0u;

    uint64_t st64 = kng_wh_state64(aff_x.d[0], aff_x.d[1], j_next, 0u);
    meta[KNG_META_FLAGS  * stride + idx] = kng_pack_flags_wh(KNG_MODE_NORM, 1u, eps_neg, a0, 0u, i_cur, j_next, 0u);
    meta[KNG_META_RARE_0 * stride + idx] = (uint32_t)st64;
    meta[KNG_META_RARE_1 * stride + idx] = (uint32_t)(st64 >> 32u);
    meta[KNG_META_RARE_2 * stride + idx] = (uint32_t)st64;
    meta[KNG_META_RARE_3 * stride + idx] = (uint32_t)(st64 >> 32u);
    meta[KNG_META_RARE_4 * stride + idx] = (1u << 27u);
    meta[KNG_META_RARE_5 * stride + idx] = 0u;
    meta[KNG_META_RARE_6 * stride + idx] = 0u;
    meta[KNG_META_RARE_7 * stride + idx] = 0u;
    meta[KNG_META_RARE_8 * stride + idx] = 0u;
}

/* ==================== Kernel 3: kng_hip_walk_ref ==================== */

/* Bank-conflict-free SoA LDS (14,080 B <= 16 KiB -> 4 WGs/CU on gfx1201, supports local_x <= 256) */
KNG_LDS_VAR static uint32_t tg_jx[416];   /* 8 limbs x 52 jumps */
KNG_LDS_VAR static uint32_t tg_jy_s[848]; /* +jy at [0..415], -jy at [432..847] (+16 bank stagger) */
KNG_LDS_VAR static uint32_t tg_jm[208];   /* 4 uint32s x 52 jumps */
KNG_LDS_VAR static uint32_t s_sg[2048];   /* 8 limbs x 256 Wave32 butterfly slots */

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
        lds_sg[   0u + slot], lds_sg[ 256u + slot], lds_sg[ 512u + slot], lds_sg[ 768u + slot],
        lds_sg[1024u + slot], lds_sg[1280u + slot], lds_sg[1536u + slot], lds_sg[1792u + slot]
    } };
    return r;
}

KNG_DEV_INLINE void lds_store_sg(KNG_LDS_PTR uint32_t *lds_sg, uint32_t slot, Fe256 a) {
    lds_sg[   0u + slot] = a.d[0]; lds_sg[ 256u + slot] = a.d[1];
    lds_sg[ 512u + slot] = a.d[2]; lds_sg[ 768u + slot] = a.d[3];
    lds_sg[1024u + slot] = a.d[4]; lds_sg[1280u + slot] = a.d[5];
    lds_sg[1536u + slot] = a.d[6]; lds_sg[1792u + slot] = a.d[7];
}

__attribute__((amdgpu_kernel))
__attribute__((amdgpu_flat_work_group_size(64, 256)))
void kng_hip_walk_ref(
    uint32_t *w_hot,
    uint32_t *meta,
    const uint32_t *lut,
    uint32_t *dp_ring,
    kng_hip_params_t p
) {

    const uint32_t tid     = __builtin_amdgcn_workitem_id_x();
    const uint32_t wgid    = __builtin_amdgcn_workgroup_id_x();
    const uint32_t local_x = p.local_x;
    const uint32_t b_th    = p.b_th;

    for (uint32_t k = tid; k < KNG_LUT_TOT; k += local_x) {
        Fe256 jx, jy;
        kng_u32x4_t jm;
        load_jump_lut(lut, k, &jx, &jy, &jm);
        Fe256 jyn = fe_neg(jy);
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
    const uint32_t sg_lane        = __builtin_amdgcn_mbcnt_lo(~0u, 0u);
    const uint32_t sg_base        = tid & ~31u;
    kng_hip_output_ring_t *ring   = (kng_hip_output_ring_t *)dp_ring;
    kng_u32x4_t *hot_u4           = (kng_u32x4_t *)w_hot;

    uint32_t ord_local = 0u, esc_local = 0u, brent_local = 0u, ovf_local = 0u;

    for (uint32_t step = 0u; step < p.steps_per_dispatch; ++step) {
        const bool do_rare = (((p.batch_base_lo + step) & p.k_br_mask) == 0u);

        /* 1. Forward thread prefix pass (b = 0..b_th-1); store pref in 28-cacheline w_hot [160..223] */
        Fe256 acc = fe_one();
        uint64_t alive_mask = 0ULL;
        uint64_t zero_mask  = 0ULL;
        for (uint32_t b = 0u; b < b_th; ++b) {
            uint32_t idx = base + b * local_x;
            Fe256 dx = fe_one();
            if (idx < stride) {
                uint32_t flags = meta[KNG_META_FLAGS * stride + idx];
                uint32_t tbase = (idx >> 5u) * KNG_HIP_WHOT_TILE_U4 + (idx & 31u);
                if (kng_flag_mode(flags) != KNG_MODE_DEAD) {
                    alive_mask |= (1ULL << b);
                    uint32_t jt = kng_flag_j_next(flags);
                    Fe256 wx = whot_load_fe(w_hot, tbase, 0u);
                    dx = fe_sub(wx, lds_load_jx(tg_jx, jt));
                    if (fe_is_zero(dx)) {
                        zero_mask |= (1ULL << b);
                        dx = fe_one();
                    }
                }
                if (b > 0u) whot_store_fe(w_hot, tbase, 160u, acc);
            }
            acc = (b == 0u) ? dx : fe_mul(acc, dx);
        }

        /* 2. Active-lane-gated Wave32 32->1 butterfly batch inversion */
        Fe256 r0_shuf = fe_sg_shuffle_xor(acc, sg_lane, 1u);
        if ((sg_lane & 1u) == 0u) {
            lds_store_sg(s_sg, sg_base + 16u + (sg_lane >> 1u), fe_mul(acc, r0_shuf));
        }
        __builtin_amdgcn_wave_barrier();
        if (sg_lane < 8u) {
            lds_store_sg(s_sg, sg_base + 8u + sg_lane, fe_mul(
                lds_load_sg(s_sg, sg_base + 16u + 2u * sg_lane),
                lds_load_sg(s_sg, sg_base + 16u + 2u * sg_lane + 1u)
            ));
        }
        __builtin_amdgcn_wave_barrier();
        if (sg_lane < 4u) {
            lds_store_sg(s_sg, sg_base + 4u + sg_lane, fe_mul(
                lds_load_sg(s_sg, sg_base + 8u + 2u * sg_lane),
                lds_load_sg(s_sg, sg_base + 8u + 2u * sg_lane + 1u)
            ));
        }
        __builtin_amdgcn_wave_barrier();
        if (sg_lane < 2u) {
            lds_store_sg(s_sg, sg_base + 2u + sg_lane, fe_mul(
                lds_load_sg(s_sg, sg_base + 4u + 2u * sg_lane),
                lds_load_sg(s_sg, sg_base + 4u + 2u * sg_lane + 1u)
            ));
        }
        __builtin_amdgcn_wave_barrier();
        if (sg_lane == 0u) {
            Fe256 root = fe_mul(lds_load_sg(s_sg, sg_base + 2u), lds_load_sg(s_sg, sg_base + 3u));
            lds_store_sg(s_sg, sg_base + 1u, fe_inv_safegcd30(root));
        }
        for (uint32_t sz = 1u; sz <= 8u; sz <<= 1u) {
            __builtin_amdgcn_wave_barrier();
            if (sg_lane < sz) {
                uint32_t p_idx = sg_base + sz + sg_lane;
                uint32_t l_idx = sg_base + 2u * sz + 2u * sg_lane;
                uint32_t r_idx = l_idx + 1u;
                Fe256 inv_p = lds_load_sg(s_sg, p_idx);
                Fe256 l_val = lds_load_sg(s_sg, l_idx);
                Fe256 r_val = lds_load_sg(s_sg, r_idx);
                lds_store_sg(s_sg, l_idx, fe_mul(inv_p, r_val));
                lds_store_sg(s_sg, r_idx, fe_mul(inv_p, l_val));
            }
        }
        __builtin_amdgcn_wave_barrier();
        Fe256 inv_thread = fe_mul(lds_load_sg(s_sg, sg_base + 16u + (sg_lane >> 1u)), r0_shuf);

        /* 3. Backward suffix & exact Wormhole V2 step pass (b = b_th-1..0) */
        for (int bi = (int)b_th - 1; bi >= 0; --bi) {
            uint32_t b = (uint32_t)bi;
            if ((alive_mask & (1ULL << b)) == 0ULL) continue;

            uint32_t idx = base + b * local_x;
            if ((zero_mask & (1ULL << b)) != 0ULL) {
                meta[KNG_META_FLAGS * stride + idx] = kng_dead_flags();
                ovf_local++;
                continue;
            }

            uint32_t flags    = meta[KNG_META_FLAGS * stride + idx];
            uint32_t mode     = kng_flag_mode(flags);
            uint32_t step_neg = kng_flag_step_neg(flags);
            uint32_t old_eps  = kng_flag_eps_neg(flags);
            int32_t  a0       = kng_flag_a0(flags);
            uint32_t esc_att  = kng_flag_esc_att(flags);
            uint32_t it       = kng_flag_i_cur(flags);
            uint32_t jt       = kng_flag_j_next(flags);

            uint32_t tbase = (idx >> 5u) * KNG_HIP_WHOT_TILE_U4 + (idx & 31u);
            Fe256 old_wx = whot_load_fe(w_hot, tbase, 0u);
            Fe256 wlam   = whot_load_fe(w_hot, tbase, 64u);
            kng_u32x4_t old_dl = hot_u4[tbase + 128u];

            Fe256 jx_it = lds_load_jx(tg_jx, it), jy_it = lds_load_jy(tg_jy_s, it);
            Fe256 jx_jt = lds_load_jx(tg_jx, jt), jy_jt = lds_load_jy(tg_jy_s, jt);
            Fe256 dx = fe_sub(old_wx, jx_jt);
            Fe256 pref_b = (b > 0u) ? whot_load_fe(w_hot, tbase, 160u) : fe_one();
            Fe256 inv_dx = fe_mul(inv_thread, pref_b);
            if (b > 0u) inv_thread = fe_mul(inv_thread, dx);

            Fe256 da = fe_sub(jx_jt, jx_it);
            Fe256 db = fe_add(jy_it, lds_load_jy_s(tg_jy_s, jt, step_neg));
            Fe256 lam_cur = fe_cneg(fe_norm(fe_add(wlam, fe_mul(fe_add(fe_mul(wlam, da), db), inv_dx))), step_neg == 0u);
            Fe256 rx = fe_norm(fe_sub(fe_sub(fe_sqr(lam_cur), old_wx), jx_jt));

            int32_t sgn = fe_limb7_msb_sign(jy_jt, lam_cur, fe_sub(rx, jx_jt));
            if (sgn == 0) {
                meta[KNG_META_FLAGS * stride + idx] = kng_dead_flags();
                ovf_local++;
                continue;
            }
            uint32_t raw_neg = (sgn < 0) ? 1u : 0u;

            uint32_t is_ord   = (uint32_t)(jt < KNG_JUMP_COUNT);
            uint32_t is_brent = (uint32_t)(jt >= KNG_HOT_JUMP_TOT);
            ord_local   += is_ord;
            esc_local   += (1u - is_ord - is_brent);
            brent_local += is_brent;

            kng_u32x4_t jm_jt = lds_load_jm4(tg_jm, jt);
            uint32_t dc = 0u;
            uint32_t dl0 = uadd_carry(old_dl[0], jm_jt[0], &dc);
            uint32_t dl1 = uadd_carry_in(old_dl[1], jm_jt[1], dc, &dc);
            uint32_t dl2 = uadd_carry_in(old_dl[2], jm_jt[2], dc, &dc);
            uint32_t dl3 = old_dl[3] + jm_jt[3] + dc;
            uint32_t eps_step = old_eps ^ raw_neg;
            uint32_t nmask = 0u - raw_neg;
            dl0 = uadd_carry(dl0 ^ nmask, raw_neg, &dc);
            dl1 = uadd_carry(dl1 ^ nmask, dc, &dc);
            dl2 = uadd_carry(dl2 ^ nmask, dc, &dc);
            dl3 = (dl3 ^ nmask) + dc;
            kng_u32x4_t dl_step = { dl0, dl1, dl2, dl3 };

            uint32_t rx_d5 = rx.d[5];
            if (rx_d5 <= any_dp_hi) {
                uint32_t rx_d4 = rx.d[4];
                if ((rx_d5 < p.dp_thresh_hi) || (rx_d5 == p.dp_thresh_hi && rx_d4 < p.dp_thresh_lo)) {
                    uint64_t dlo = (uint64_t)dl_step[0] | ((uint64_t)dl_step[1] << 32u);
                    uint64_t dhi = (uint64_t)dl_step[2] | ((uint64_t)dl_step[3] << 32u);
                    emit_dp_record(meta, ring, stride, idx, rx, eps_step, a0, dlo, dhi, p.sched_L, (uint64_t)p.k_br_mask, 0u);
                    whot_store_fe(w_hot, tbase,  0u, rx);
                    whot_store_fe(w_hot, tbase, 64u, lam_cur);
                    hot_u4[tbase + 128u] = dl_step;
                    meta[KNG_META_FLAGS * stride + idx] = kng_dead_flags();
                    continue;
                } else if (p.enable_micro_dp != 0u &&
                           ((rx_d5 < p.micro_dp_hi) || (rx_d5 == p.micro_dp_hi && rx_d4 < p.micro_dp_lo))) {
                    uint64_t dlo = (uint64_t)dl_step[0] | ((uint64_t)dl_step[1] << 32u);
                    uint64_t dhi = (uint64_t)dl_step[2] | ((uint64_t)dl_step[3] << 32u);
                    emit_dp_record(meta, ring, stride, idx, rx, eps_step, a0, dlo, dhi, p.sched_L, (uint64_t)p.k_br_mask, 1u);
                }
            }

            uint32_t jc = kng_wh_main_j(rx.d[2], rx.d[3]);
            uint32_t next_mode = mode;
            Fe256 wx_out = rx;
            kng_u32x4_t dl_out = dl_step;
            uint32_t step_neg_out = raw_neg;
            uint32_t eps_out = eps_step;
            uint32_t esc_att_out = 0u;
            uint32_t i_cur_out = jt;
            uint32_t j_next_out = jc;

            if (mode != KNG_MODE_CANON_ESC && raw_neg == 1u && jc == jt) {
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

            if (mode != KNG_MODE_NORM || do_rare) {
                uint32_t r0 = meta[KNG_META_RARE_0 * stride + idx];
                uint32_t r1 = meta[KNG_META_RARE_1 * stride + idx];
                uint32_t r2 = meta[KNG_META_RARE_2 * stride + idx];
                uint32_t r3 = meta[KNG_META_RARE_3 * stride + idx];
                uint32_t r4 = meta[KNG_META_RARE_4 * stride + idx];
                uint32_t r5 = meta[KNG_META_RARE_5 * stride + idx];
                uint32_t r6 = meta[KNG_META_RARE_6 * stride + idx];
                uint32_t r7 = meta[KNG_META_RARE_7 * stride + idx];
                uint32_t r8 = meta[KNG_META_RARE_8 * stride + idx];
                wh_step_rare(&next_mode, &j_next_out, &r0, &r1, &r2, &r3, &r4, &r5, &r6, &r7, &r8,
                             wx_out.d[0], wx_out.d[1], esc_att_out, do_rare, max_trail);
                meta[KNG_META_RARE_0 * stride + idx] = r0;
                meta[KNG_META_RARE_1 * stride + idx] = r1;
                meta[KNG_META_RARE_2 * stride + idx] = r2;
                meta[KNG_META_RARE_3 * stride + idx] = r3;
                meta[KNG_META_RARE_4 * stride + idx] = r4;
                meta[KNG_META_RARE_5 * stride + idx] = r5;
                meta[KNG_META_RARE_6 * stride + idx] = r6;
                meta[KNG_META_RARE_7 * stride + idx] = r7;
                meta[KNG_META_RARE_8 * stride + idx] = r8;
                if (next_mode == KNG_MODE_DEAD) ovf_local++;
            }

            whot_store_fe(w_hot, tbase,  0u, wx_out);
            whot_store_fe(w_hot, tbase, 64u, lam_cur);
            hot_u4[tbase + 128u] = dl_out;
            meta[KNG_META_FLAGS * stride + idx] = (next_mode == KNG_MODE_DEAD)
                ? kng_dead_flags()
                : kng_pack_flags_wh(next_mode, step_neg_out, eps_out, a0, esc_att_out, i_cur_out, j_next_out, 0u);
        }
    }

    /* 4. Wave32 stats reduction */
    uint32_t ord_sum   = sg_reduce_add(ord_local, sg_lane);
    uint32_t esc_sum   = sg_reduce_add(esc_local, sg_lane);
    uint32_t brent_sum = sg_reduce_add(brent_local, sg_lane);
    uint32_t ovf_sum   = sg_reduce_add(ovf_local, sg_lane);
    if (sg_lane == 0u) {
        if (ord_sum   != 0u) __atomic_fetch_add(&ring->ord_steps,    ord_sum,   __ATOMIC_RELAXED);
        if (esc_sum   != 0u) __atomic_fetch_add(&ring->esc_steps,    esc_sum,   __ATOMIC_RELAXED);
        if (brent_sum != 0u) __atomic_fetch_add(&ring->brent_steps,  brent_sum, __ATOMIC_RELAXED);
        if (ovf_sum   != 0u) __atomic_fetch_add(&ring->ovf_respawns, ovf_sum,   __ATOMIC_RELAXED);
    }
}
