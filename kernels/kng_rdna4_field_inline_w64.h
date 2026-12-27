/* ============================================================================
 * BTCroo Puzzle #140 (p140-v4 Wormhole V2) — Wave64 Inline ASM Field Helpers
 *
 * Zero-`s_swappc` inlined RDNA 4 (`gfx1201`, Wave64) Solinas/Karatsuba helpers
 * for `kng_rdna4_walk_tuned` (compiled with `-mcpu=gfx1201 -mwavefrontsize64`).
 *
 * Exports (requires `Fe256` with `uint32_t d[8]` defined before `#include`):
 *   - kng_abs_diff128_pair_w64_asm(ah0..3, al0..3, bh0..3, bl0..3,
 *                                  &da0..3, &db0..3, &inv)
 *   - kng_abs_diff128_w64_asm(ah0..3, al0..3, &da0..3)
 *   - kng_mul128_w64_asm(a0..3, b0..3, &z0..7)
 *   - kng_sqr128_w64_asm(a0..3, &z0..7)
 *   - fe_reduce_512_w64_asm(t0..t15) -> Fe256
 *   - kng_karatsuba_finish_w64_asm(t0..t15, p0..p7, inv) -> Fe256
 *   - kng_karatsuba_finish_sub_w64_asm(t0..t15, p0..p7) -> Fe256
 *   - kng_fe_sub_add_pair_w64_asm(a, b, c, d, &sub_out, &add_out)
 *
 * Design invariants:
 *   - ZERO hardcoded VGPR/SGPR numbers: Clang allocates all VGPRs (`v`) and
 *     64-bit Wave64 SGPR pairs (`=&s` of type `uint64_t`) freely.
 *   - Only 2-3 temp VGPRs in 3-way pipelined Karatsuba finish (`s_reg`, `m_reg`,
 *     `inv_v`; T[4..7] reuses dead P[0..3] in-place) -> minimal VGPR pressure!
 *   - 100% GFX12 `VALUReadSGPRHazard` compliant (`s_wait_alu` between every
 *     write and subsequent VALU read; zero `s_or_b32`; zero `s_wait_loadcnt`).
 *   - All inline branch labels use `%=` so multiple inlined instances assemble
 *     cleanly in the same kernel.
 * ============================================================================ */

#ifndef KNG_RDNA4_FIELD_INLINE_W64_H
#define KNG_RDNA4_FIELD_INLINE_W64_H

#include <stdint.h>

#ifndef KNG_RDNA4_W64_INLINE
#  define KNG_RDNA4_W64_INLINE static __inline__ __attribute__((always_inline))
#endif

/* Dual-interleaved 128-bit unsigned abs-diff:
 *   da = |ah - al| (vcc), db = |bh - bl| (s_db), inv = ~(br_a ^ br_b) (SGPR pair)
 * Ping-pongs `vcc` and `s_db` to hide carry latency; skips upper-limb add 99.999997%. */
KNG_RDNA4_W64_INLINE void kng_abs_diff128_pair_w64_asm(
    uint32_t ah0, uint32_t ah1, uint32_t ah2, uint32_t ah3,
    uint32_t al0, uint32_t al1, uint32_t al2, uint32_t al3,
    uint32_t bh0, uint32_t bh1, uint32_t bh2, uint32_t bh3,
    uint32_t bl0, uint32_t bl1, uint32_t bl2, uint32_t bl3,
    uint32_t *da0_out, uint32_t *da1_out, uint32_t *da2_out, uint32_t *da3_out,
    uint32_t *db0_out, uint32_t *db1_out, uint32_t *db2_out, uint32_t *db3_out,
    uint64_t *inv_out
) {
    uint32_t da0, da1, da2, da3;
    uint32_t db0, db1, db2, db3;
    uint32_t ma, mb;
    uint64_t s_db, s_inv;

    __asm__ (
        "v_sub_co_u32        %[da0], vcc,     %[ah0], %[al0]\n\t"
        "v_sub_co_u32        %[db0], %[s_db], %[bh0], %[bl0]\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_sub_co_ci_u32_e32 %[da1], vcc,     %[ah1], %[al1], vcc\n\t"
        "s_wait_alu          depctr_va_sdst(0)\n\t"
        "v_sub_co_ci_u32_e64 %[db1], %[s_db], %[bh1], %[bl1], %[s_db]\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_sub_co_ci_u32_e32 %[da2], vcc,     %[ah2], %[al2], vcc\n\t"
        "s_wait_alu          depctr_va_sdst(0)\n\t"
        "v_sub_co_ci_u32_e64 %[db2], %[s_db], %[bh2], %[bl2], %[s_db]\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_sub_co_ci_u32_e32 %[da3], vcc,     %[ah3], %[al3], vcc\n\t"
        "s_wait_alu          depctr_va_sdst(0)\n\t"
        "v_sub_co_ci_u32_e64 %[db3], %[s_db], %[bh3], %[bl3], %[s_db]\n\t"
        "s_xor_b64           %[s_inv], vcc, %[s_db]\n\t"
        "s_not_b64           %[s_inv], %[s_inv]\n\t"
        "s_wait_alu          depctr_va_sdst(0) & depctr_va_vcc(0)\n\t"
        "v_cndmask_b32_e64   %[ma], 0, -1, vcc\n\t"
        "v_cndmask_b32_e64   %[mb], 0, -1, %[s_db]\n\t"
        "v_xor_b32_e32       %[da0], %[ma], %[da0]\n\t"
        "v_xor_b32_e32       %[db0], %[mb], %[db0]\n\t"
        "v_xor_b32_e32       %[da1], %[ma], %[da1]\n\t"
        "v_xor_b32_e32       %[db1], %[mb], %[db1]\n\t"
        "v_xor_b32_e32       %[da2], %[ma], %[da2]\n\t"
        "v_xor_b32_e32       %[db2], %[mb], %[db2]\n\t"
        "v_xor_b32_e32       %[da3], %[ma], %[da3]\n\t"
        "v_xor_b32_e32       %[db3], %[mb], %[db3]\n\t"
        "v_add_co_ci_u32_e32 %[da0], vcc,     0, %[da0], vcc\n\t"
        "v_add_co_ci_u32_e64 %[db0], %[s_db], 0, %[db0], %[s_db]\n\t"
        "s_cmp_lg_u64        vcc, 0\n\t"
        "s_cbranch_scc1      .Labs_p_cold_%=\n\t"
        "s_cmp_lg_u64        %[s_db], 0\n\t"
        "s_cbranch_scc0      .Labs_p_done_%=\n\t"
        ".Labs_p_cold_%=:\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_add_co_ci_u32_e32 %[da1], vcc,     0, %[da1], vcc\n\t"
        "s_wait_alu          depctr_va_sdst(0)\n\t"
        "v_add_co_ci_u32_e64 %[db1], %[s_db], 0, %[db1], %[s_db]\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_add_co_ci_u32_e32 %[da2], vcc,     0, %[da2], vcc\n\t"
        "s_wait_alu          depctr_va_sdst(0)\n\t"
        "v_add_co_ci_u32_e64 %[db2], %[s_db], 0, %[db2], %[s_db]\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_add_co_ci_u32_e32 %[da3], vcc,     0, %[da3], vcc\n\t"
        "s_wait_alu          depctr_va_sdst(0)\n\t"
        "v_add_co_ci_u32_e64 %[db3], null,    0, %[db3], %[s_db]\n\t"
        ".Labs_p_done_%=:\n\t"
        "s_wait_alu          depctr_sa_sdst(0)"
        : [da0] "=&v"(da0), [da1] "=&v"(da1), [da2] "=&v"(da2), [da3] "=&v"(da3),
          [db0] "=&v"(db0), [db1] "=&v"(db1), [db2] "=&v"(db2), [db3] "=&v"(db3),
          [ma]  "=&v"(ma),  [mb]  "=&v"(mb),
          [s_db] "=&s"(s_db), [s_inv] "=&s"(s_inv)
        : [ah0] "v"(ah0), [ah1] "v"(ah1), [ah2] "v"(ah2), [ah3] "v"(ah3),
          [al0] "v"(al0), [al1] "v"(al1), [al2] "v"(al2), [al3] "v"(al3),
          [bh0] "v"(bh0), [bh1] "v"(bh1), [bh2] "v"(bh2), [bh3] "v"(bh3),
          [bl0] "v"(bl0), [bl1] "v"(bl1), [bl2] "v"(bl2), [bl3] "v"(bl3)
        : "vcc", "scc"
    );

    *da0_out = da0; *da1_out = da1; *da2_out = da2; *da3_out = da3;
    *db0_out = db0; *db1_out = db1; *db2_out = db2; *db3_out = db3;
    *inv_out = s_inv;
}

/* Single 128-bit unsigned abs-diff for fe_sqr_k1: da = |ah - al| (0 SGPR pairs!) */
KNG_RDNA4_W64_INLINE void kng_abs_diff128_w64_asm(
    uint32_t ah0, uint32_t ah1, uint32_t ah2, uint32_t ah3,
    uint32_t al0, uint32_t al1, uint32_t al2, uint32_t al3,
    uint32_t *da0_out, uint32_t *da1_out, uint32_t *da2_out, uint32_t *da3_out
) {
    uint32_t da0, da1, da2, da3, ma;
    __asm__ (
        "v_sub_co_u32        %[da0], vcc, %[ah0], %[al0]\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_sub_co_ci_u32_e32 %[da1], vcc, %[ah1], %[al1], vcc\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_sub_co_ci_u32_e32 %[da2], vcc, %[ah2], %[al2], vcc\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_sub_co_ci_u32_e32 %[da3], vcc, %[ah3], %[al3], vcc\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_cndmask_b32_e64   %[ma], 0, -1, vcc\n\t"
        "v_xor_b32_e32       %[da0], %[ma], %[da0]\n\t"
        "v_xor_b32_e32       %[da1], %[ma], %[da1]\n\t"
        "v_xor_b32_e32       %[da2], %[ma], %[da2]\n\t"
        "v_xor_b32_e32       %[da3], %[ma], %[da3]\n\t"
        "v_add_co_ci_u32_e32 %[da0], vcc, 0, %[da0], vcc\n\t"
        "s_cmp_lg_u64        vcc, 0\n\t"
        "s_cbranch_scc0      .Labs1_done_%=\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_add_co_ci_u32_e32 %[da1], vcc, 0, %[da1], vcc\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_add_co_ci_u32_e32 %[da2], vcc, 0, %[da2], vcc\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_add_co_ci_u32_e32 %[da3], vcc, 0, %[da3], vcc\n\t"
        ".Labs1_done_%=:"
        : [da0] "=&v"(da0), [da1] "=&v"(da1), [da2] "=&v"(da2), [da3] "=&v"(da3),
          [ma]  "=&v"(ma)
        : [ah0] "v"(ah0), [ah1] "v"(ah1), [ah2] "v"(ah2), [ah3] "v"(ah3),
          [al0] "v"(al0), [al1] "v"(al1), [al2] "v"(al2), [al3] "v"(al3)
        : "vcc", "scc"
    );
    *da0_out = da0; *da1_out = da1; *da2_out = da2; *da3_out = da3;
}

/* Even/Odd Seeded 4x4 128x128 Multiply (16 x v_mad_co_u64_u32, ONLY 4 HOT WAITS!)
 * ZERO `v_mov` column shifts, ZERO `v_mov 0` on carries, ZERO `s_or_b32`!
 * Internal column carries are absorbed directly into the next wave's MAD64 seed. */
KNG_RDNA4_W64_INLINE void kng_mul128_w64_asm(
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1, uint32_t b2, uint32_t b3,
    uint32_t *z0_out, uint32_t *z1_out, uint32_t *z2_out, uint32_t *z3_out,
    uint32_t *z4_out, uint32_t *z5_out, uint32_t *z6_out, uint32_t *z7_out
) {
    uint64_t z01, z23, z45, z67, o12, o34, o56;
    uint32_t seed_o3, seed_z4, seed_o5, seed_z6, seed_z7;
    uint64_t s0, s1, s2, s3, s4;

    /* Wave 1 (6 MAD64s, 1 hidden wait): z01=(0,0), o12=(0,1)+(1,0), z23=(0,2)+(1,1)+(2,0) */
    __asm__ (
        "v_mad_co_u64_u32    %[z01], null,  %[a0], %[b0], 0\n\t"
        "v_mad_co_u64_u32    %[o12], null,  %[a0], %[b1], 0\n\t"
        "v_mad_co_u64_u32    %[o12], %[s0], %[a1], %[b0], %[o12]\n\t"
        "v_mad_co_u64_u32    %[z23], null,  %[a0], %[b2], 0\n\t"
        "v_mad_co_u64_u32    %[z23], %[s1], %[a1], %[b1], %[z23]\n\t"
        "v_mad_co_u64_u32    %[z23], %[s2], %[a2], %[b0], %[z23]\n\t"
        "s_wait_alu          depctr_va_sdst(0)\n\t"
        "v_cndmask_b32_e64   %[so3], 0, 1, %[s0]\n\t"
        "v_cndmask_b32_e64   %[sz4], 0, 1, %[s1]\n\t"
        "v_add_co_ci_u32_e64 %[sz4], null, 0, %[sz4], %[s2]"
        : [z01] "=&v"(z01), [o12] "=&v"(o12), [z23] "=&v"(z23),
          [so3] "=&v"(seed_o3), [sz4] "=&v"(seed_z4),
          [s0] "=&s"(s0), [s1] "=&s"(s1), [s2] "=&s"(s2)
        : [a0] "v"(a0), [a1] "v"(a1), [a2] "v"(a2),
          [b0] "v"(b0), [b1] "v"(b1), [b2] "v"(b2)
    );

    o34 = (uint64_t)seed_o3;
    z45 = (uint64_t)seed_z4;

    /* Wave 2 (7 MAD64s, 1 hidden wait): o34=(0,3)+(1,2)+(2,1)+(3,0)+so3, z45=(1,3)+(2,2)+(3,1)+sz4 */
    __asm__ (
        "v_mad_co_u64_u32    %[o34], null,  %[a0], %[b3], %[o34]\n\t"
        "v_mad_co_u64_u32    %[o34], %[s0], %[a1], %[b2], %[o34]\n\t"
        "v_mad_co_u64_u32    %[o34], %[s1], %[a2], %[b1], %[o34]\n\t"
        "v_mad_co_u64_u32    %[o34], %[s2], %[a3], %[b0], %[o34]\n\t"
        "v_mad_co_u64_u32    %[z45], null,  %[a1], %[b3], %[z45]\n\t"
        "v_mad_co_u64_u32    %[z45], %[s3], %[a2], %[b2], %[z45]\n\t"
        "v_mad_co_u64_u32    %[z45], vcc,   %[a3], %[b1], %[z45]\n\t"
        "s_wait_alu          depctr_va_sdst(0) & depctr_va_vcc(0)\n\t"
        "v_cndmask_b32_e64   %[so5], 0, 1, %[s0]\n\t"
        "v_add_co_ci_u32_e64 %[so5], null, 0, %[so5], %[s1]\n\t"
        "v_add_co_ci_u32_e64 %[so5], null, 0, %[so5], %[s2]\n\t"
        "v_cndmask_b32_e64   %[sz6], 0, 1, %[s3]\n\t"
        "v_add_co_ci_u32_e64 %[sz6], null, 0, %[sz6], vcc"
        : [o34] "+v"(o34), [z45] "+v"(z45),
          [so5] "=&v"(seed_o5), [sz6] "=&v"(seed_z6),
          [s0] "=&s"(s0), [s1] "=&s"(s1), [s2] "=&s"(s2), [s3] "=&s"(s3)
        : [a0] "v"(a0), [a1] "v"(a1), [a2] "v"(a2), [a3] "v"(a3),
          [b0] "v"(b0), [b1] "v"(b1), [b2] "v"(b2), [b3] "v"(b3)
        : "vcc"
    );

    o56 = (uint64_t)seed_o5;

    /* Wave 3 (2 MAD64s, 1 wait): o56=(2,3)+(3,2)+so5 -> seed_z7 */
    __asm__ (
        "v_mad_co_u64_u32  %[o56], null,  %[a2], %[b3], %[o56]\n\t"
        "v_mad_co_u64_u32  %[o56], %[s0], %[a3], %[b2], %[o56]\n\t"
        "s_wait_alu        depctr_va_sdst(0)\n\t"
        "v_cndmask_b32_e64 %[sz7], 0, 1, %[s0]"
        : [o56] "+v"(o56), [sz7] "=&v"(seed_z7), [s0] "=&s"(s0)
        : [a2] "v"(a2), [a3] "v"(a3), [b2] "v"(b2), [b3] "v"(b3)
    );

    /* Wave 4 (1 MAD64, 0 carries!): z67 = a3*b3 + (sz7 << 32 | sz6) */
    z67 = (((uint64_t)seed_z7 << 32u) | (uint64_t)seed_z6) + (uint64_t)a3 * (uint64_t)b3;

    /* Free sub-register unpack (0 instructions!) */
    uint32_t z0 = (uint32_t)z01, z1 = (uint32_t)(z01 >> 32u);
    uint32_t z2 = (uint32_t)z23, z3 = (uint32_t)(z23 >> 32u);
    uint32_t z4 = (uint32_t)z45, z5 = (uint32_t)(z45 >> 32u);
    uint32_t z6 = (uint32_t)z67, z7 = (uint32_t)(z67 >> 32u);
    uint32_t o1 = (uint32_t)o12, o2 = (uint32_t)(o12 >> 32u);
    uint32_t o3 = (uint32_t)o34, o4 = (uint32_t)(o34 >> 32u);
    uint32_t o5 = (uint32_t)o56, o6 = (uint32_t)(o56 >> 32u);

    /* Final Merge: z[1..7] += o[1..6] in 1 parallel batch -> 1 WAIT (+ cold ripple ~7e-8)! */
    uint32_t t0, t1, t2;
    __asm__ (
        "v_add_co_u32        %[z1], %[s0], %[z1], %[o1]\n\t"
        "v_add_co_u32        %[z2], %[s1], %[z2], %[o2]\n\t"
        "v_add_co_u32        %[z3], %[s2], %[z3], %[o3]\n\t"
        "v_add_co_u32        %[z4], %[s3], %[z4], %[o4]\n\t"
        "v_add_co_u32        %[z5], %[s4], %[z5], %[o5]\n\t"
        "v_add_co_u32        %[z6], vcc,   %[z6], %[o6]\n\t"
        "s_wait_alu          depctr_va_sdst(0) & depctr_va_vcc(0)\n\t"
        "v_add_co_ci_u32_e64 %[z2], %[s0], 0, %[z2], %[s0]\n\t"
        "v_add_co_ci_u32_e64 %[z3], %[s1], 0, %[z3], %[s1]\n\t"
        "v_add_co_ci_u32_e64 %[z4], %[s2], 0, %[z4], %[s2]\n\t"
        "v_add_co_ci_u32_e64 %[z5], %[s3], 0, %[z5], %[s3]\n\t"
        "v_add_co_ci_u32_e64 %[z6], %[s4], 0, %[z6], %[s4]\n\t"
        "v_add_co_ci_u32_e64 %[z7], null,  0, %[z7], vcc\n\t"
        "s_cmp_lg_u64        %[s0], 0\n\t"
        "s_cbranch_scc1      .Lm128_rip_%=\n\t"
        "s_cmp_lg_u64        %[s1], 0\n\t"
        "s_cbranch_scc1      .Lm128_rip_%=\n\t"
        "s_cmp_lg_u64        %[s2], 0\n\t"
        "s_cbranch_scc1      .Lm128_rip_%=\n\t"
        "s_cmp_lg_u64        %[s3], 0\n\t"
        "s_cbranch_scc1      .Lm128_rip_%=\n\t"
        "s_cmp_lg_u64        %[s4], 0\n\t"
        "s_cbranch_scc0      .Lm128_done_%=\n\t"
        ".Lm128_rip_%=:\n\t"
        "s_wait_alu          depctr_va_sdst(0)\n\t"
        "v_add_co_ci_u32_e64 %[z3], vcc, 0, %[z3], %[s0]\n\t"
        "v_cndmask_b32_e64   %[t0], 0, 1, %[s1]\n\t"
        "v_cndmask_b32_e64   %[t1], 0, 1, %[s2]\n\t"
        "v_cndmask_b32_e64   %[t2], 0, 1, %[s3]\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_add_co_ci_u32_e32 %[z4], vcc, %[t0], %[z4], vcc\n\t"
        "v_cndmask_b32_e64   %[t0], 0, 1, %[s4]\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_add_co_ci_u32_e32 %[z5], vcc, %[t1], %[z5], vcc\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_add_co_ci_u32_e32 %[z6], vcc, %[t2], %[z6], vcc\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_add_co_ci_u32_e32 %[z7], vcc, %[t0], %[z7], vcc\n\t"
        ".Lm128_done_%=:"
        : [z1] "+v"(z1), [z2] "+v"(z2), [z3] "+v"(z3), [z4] "+v"(z4),
          [z5] "+v"(z5), [z6] "+v"(z6), [z7] "+v"(z7),
          [t0] "=&v"(t0), [t1] "=&v"(t1), [t2] "=&v"(t2),
          [s0] "=&s"(s0), [s1] "=&s"(s1), [s2] "=&s"(s2), [s3] "=&s"(s3), [s4] "=&s"(s4)
        : [o1] "v"(o1), [o2] "v"(o2), [o3] "v"(o3), [o4] "v"(o4), [o5] "v"(o5), [o6] "v"(o6)
        : "vcc", "scc"
    );

    *z0_out = z0; *z1_out = z1; *z2_out = z2; *z3_out = z3;
    *z4_out = z4; *z5_out = z5; *z6_out = z6; *z7_out = z7;
}

/* Even/Odd + Parallel In-Place 4-Diagonal 128x128 Squaring (10 x mad64, ONLY 3 HOT WAITS!)
 * ZERO `v_mov` column shifts, ZERO `v_mov 0` on carries, ZERO `s_or_b32`! */
KNG_RDNA4_W64_INLINE void kng_sqr128_w64_asm(
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t *z0_out, uint32_t *z1_out, uint32_t *z2_out, uint32_t *z3_out,
    uint32_t *z4_out, uint32_t *z5_out, uint32_t *z6_out, uint32_t *z7_out
) {
    uint64_t o12, e23, o34, e45, o56;
    uint32_t seed_o5;
    uint64_t s0, s1, s2;

    /* Phase A Wave 1 (5 off-diag MAD64s, 1 hidden wait!):
     *   o12=(0,1), e23=(0,2), o34=(0,3)+(1,2) [carry->s0], e45=(1,3) */
    __asm__ (
        "v_mad_co_u64_u32  %[o12], null,  %[a0], %[a1], 0\n\t"
        "v_mad_co_u64_u32  %[e23], null,  %[a0], %[a2], 0\n\t"
        "v_mad_co_u64_u32  %[o34], null,  %[a0], %[a3], 0\n\t"
        "v_mad_co_u64_u32  %[o34], %[s0], %[a1], %[a2], %[o34]\n\t"
        "v_mad_co_u64_u32  %[e45], null,  %[a1], %[a3], 0\n\t"
        "s_wait_alu        depctr_va_sdst(0)\n\t"
        "v_cndmask_b32_e64 %[so5], 0, 1, %[s0]"
        : [o12] "=&v"(o12), [e23] "=&v"(e23), [o34] "=&v"(o34), [e45] "=&v"(e45),
          [so5] "=&v"(seed_o5), [s0] "=&s"(s0)
        : [a0] "v"(a0), [a1] "v"(a1), [a2] "v"(a2), [a3] "v"(a3)
    );

    /* Phase A Wave 2 (1 MAD64, 0 carries!): o56 = a2*a3 + seed_o5 */
    o56 = (uint64_t)seed_o5 + (uint64_t)a2 * (uint64_t)a3;

    uint32_t z1 = (uint32_t)o12, z2 = (uint32_t)(o12 >> 32u);
    uint32_t z3 = (uint32_t)o34, z4 = (uint32_t)(o34 >> 32u);
    uint32_t z5 = (uint32_t)o56, z6 = (uint32_t)(o56 >> 32u);
    uint32_t e2 = (uint32_t)e23, e3 = (uint32_t)(e23 >> 32u);
    uint32_t e4 = (uint32_t)e45, e5 = (uint32_t)(e45 >> 32u);
    uint32_t z7, t0, t1;

    /* Merge z[2..5] += e[2..5] (1 hidden wait!) + Phase B shift-left-1 (0 waits!) */
    __asm__ (
        "v_add_co_u32        %[z2], %[s0], %[z2], %[e2]\n\t"
        "v_add_co_u32        %[z3], %[s1], %[z3], %[e3]\n\t"
        "v_add_co_u32        %[z4], %[s2], %[z4], %[e4]\n\t"
        "v_add_co_u32        %[z5], vcc,   %[z5], %[e5]\n\t"
        "s_wait_alu          depctr_va_sdst(0) & depctr_va_vcc(0)\n\t"
        "v_add_co_ci_u32_e64 %[z3], %[s0], 0, %[z3], %[s0]\n\t"
        "v_add_co_ci_u32_e64 %[z4], %[s1], 0, %[z4], %[s1]\n\t"
        "v_add_co_ci_u32_e64 %[z5], %[s2], 0, %[z5], %[s2]\n\t"
        "v_add_co_ci_u32_e64 %[z6], null,  0, %[z6], vcc\n\t"
        "s_cmp_lg_u64        %[s0], 0\n\t"
        "s_cbranch_scc1      .Ls128_rip_%=\n\t"
        "s_cmp_lg_u64        %[s1], 0\n\t"
        "s_cbranch_scc1      .Ls128_rip_%=\n\t"
        "s_cmp_lg_u64        %[s2], 0\n\t"
        "s_cbranch_scc0      .Ls128_shl_%=\n\t"
        ".Ls128_rip_%=:\n\t"
        "s_wait_alu          depctr_va_sdst(0)\n\t"
        "v_add_co_ci_u32_e64 %[z4], vcc, 0, %[z4], %[s0]\n\t"
        "v_cndmask_b32_e64   %[t0], 0, 1, %[s1]\n\t"
        "v_cndmask_b32_e64   %[t1], 0, 1, %[s2]\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_add_co_ci_u32_e32 %[z5], vcc, %[t0], %[z5], vcc\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_add_co_ci_u32_e32 %[z6], vcc, %[t1], %[z6], vcc\n\t"
        ".Ls128_shl_%=:\n\t"
        "v_lshrrev_b32_e32   %[z7], 31, %[z6]\n\t"
        "v_alignbit_b32      %[z6], %[z6], %[z5], 31\n\t"
        "v_alignbit_b32      %[z5], %[z5], %[z4], 31\n\t"
        "v_alignbit_b32      %[z4], %[z4], %[z3], 31\n\t"
        "v_alignbit_b32      %[z3], %[z3], %[z2], 31\n\t"
        "v_alignbit_b32      %[z2], %[z2], %[z1], 31\n\t"
        "v_lshlrev_b32_e32   %[z1], 1,     %[z1]"
        : [z1] "+v"(z1), [z2] "+v"(z2), [z3] "+v"(z3), [z4] "+v"(z4),
          [z5] "+v"(z5), [z6] "+v"(z6), [z7] "=&v"(z7),
          [t0] "=&v"(t0), [t1] "=&v"(t1),
          [s0] "=&s"(s0), [s1] "=&s"(s1), [s2] "=&s"(s2)
        : [e2] "v"(e2), [e3] "v"(e3), [e4] "v"(e4), [e5] "v"(e5)
        : "vcc", "scc"
    );

    /* Phase C: All 4 diagonal squares IN-PLACE in 1 parallel batch -> 1 WAIT!
     * Keep a0*a0 as standalone 64-bit mul + v_add_co_u32(z1, d0_hi) to avoid packing z01=(z1<<32). */
    uint64_t d0  = (uint64_t)a0 * (uint64_t)a0;
    uint32_t r0  = (uint32_t)d0, d0_hi = (uint32_t)(d0 >> 32u);
    uint64_t z23 = ((uint64_t)z3 << 32u) | (uint64_t)z2;
    uint64_t z45 = ((uint64_t)z5 << 32u) | (uint64_t)z4;
    uint64_t z67 = ((uint64_t)z7 << 32u) | (uint64_t)z6;

    __asm__ (
        "v_add_co_u32      %[z1],  %[s0], %[z1], %[d0_hi]\n\t"
        "v_mad_co_u64_u32  %[z23], %[s1], %[a1], %[a1], %[z23]\n\t"
        "v_mad_co_u64_u32  %[z45], %[s2], %[a2], %[a2], %[z45]\n\t"
        "v_mad_co_u64_u32  %[z67], null,  %[a3], %[a3], %[z67]"
        : [z1] "+v"(z1), [z23] "+v"(z23), [z45] "+v"(z45), [z67] "+v"(z67),
          [s0] "=&s"(s0), [s1] "=&s"(s1), [s2] "=&s"(s2)
        : [d0_hi] "v"(d0_hi), [a1] "v"(a1), [a2] "v"(a2), [a3] "v"(a3)
    );

    uint32_t r1 = z1;
    uint32_t r2 = (uint32_t)z23, r3 = (uint32_t)(z23 >> 32u);
    uint32_t r4 = (uint32_t)z45, r5 = (uint32_t)(z45 >> 32u);
    uint32_t r6 = (uint32_t)z67, r7 = (uint32_t)(z67 >> 32u);

    /* Fold diagonal carries s0->r2, s1->r4, s2->r6 directly in-place; cold skip (~4e-8)! */
    __asm__ (
        "s_wait_alu          depctr_sa_sdst(0) & depctr_va_sdst(0)\n\t"
        "v_add_co_ci_u32_e64 %[r2], %[s0], 0, %[r2], %[s0]\n\t"
        "v_add_co_ci_u32_e64 %[r4], %[s1], 0, %[r4], %[s1]\n\t"
        "v_add_co_ci_u32_e64 %[r6], %[s2], 0, %[r6], %[s2]\n\t"
        "s_cmp_lg_u64        %[s0], 0\n\t"
        "s_cbranch_scc1      .Ls128_c2_%=\n\t"
        "s_cmp_lg_u64        %[s1], 0\n\t"
        "s_cbranch_scc1      .Ls128_c2_%=\n\t"
        "s_cmp_lg_u64        %[s2], 0\n\t"
        "s_cbranch_scc0      .Ls128_done_%=\n\t"
        ".Ls128_c2_%=:\n\t"
        "s_wait_alu          depctr_va_sdst(0)\n\t"
        "v_add_co_ci_u32_e64 %[r3], vcc, 0, %[r3], %[s0]\n\t"
        "v_cndmask_b32_e64   %[t0], 0, 1, %[s1]\n\t"
        "v_cndmask_b32_e64   %[t1], 0, 1, %[s2]\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_add_co_ci_u32_e32 %[r4], vcc, 0,     %[r4], vcc\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_add_co_ci_u32_e32 %[r5], vcc, %[t0], %[r5], vcc\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_add_co_ci_u32_e32 %[r6], vcc, 0,     %[r6], vcc\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_add_co_ci_u32_e32 %[r7], vcc, %[t1], %[r7], vcc\n\t"
        ".Ls128_done_%=:"
        : [r2] "+v"(r2), [r3] "+v"(r3), [r4] "+v"(r4), [r5] "+v"(r5),
          [r6] "+v"(r6), [r7] "+v"(r7), [t0] "=&v"(t0), [t1] "=&v"(t1),
          [s0] "+s"(s0), [s1] "+s"(s1), [s2] "+s"(s2)
        :
        : "vcc", "scc"
    );

    *z0_out = r0; *z1_out = r1; *z2_out = r2; *z3_out = r3;
    *z4_out = r4; *z5_out = r5; *z6_out = r6; *z7_out = r7;
}

/* Zero-Stage-1 Pipelined Solinas 512->256 Reduction (Wave64):
 * Fuses l_i + (2^32 + 977)*h_i directly via 8 x pure-SSA v_mad_co_u64_u32 with lh_i = (h_i << 32) | l_i,
 * folds ov8 * (2^32 + 977) via v_mad_co_u64_u32 with zero hot v_cndmask, and handles s_ov9|s0|vcc_r2 in cold .Lred_rare.
 * `_sk` accepts a wave-uniform SGPR `s_k977 = 977u` already retired past depctr_sa_sdst(0). */
KNG_RDNA4_W64_INLINE Fe256 fe_reduce_512_w64_asm_sk(
    uint32_t t0, uint32_t t1, uint32_t t2,  uint32_t t3,
    uint32_t t4, uint32_t t5, uint32_t t6,  uint32_t t7,
    uint32_t t8, uint32_t t9, uint32_t t10, uint32_t t11,
    uint32_t t12, uint32_t t13, uint32_t t14, uint32_t t15,
    uint32_t s_k977
) {
    /* Stage 1 + 2 fused: 8 x 1-insn pure-SSA v_mad_co_u64_u32 -> (p_i, sc_i) */
    uint64_t p0, p1, p2, p3, p4, p5, p6, p7;
    uint64_t sc0, sc1, sc2, sc3, sc4, sc5, sc6, sc7;
    uint64_t lh0 = ((uint64_t)t8  << 32u) | (uint64_t)t0;
    uint64_t lh1 = ((uint64_t)t9  << 32u) | (uint64_t)t1;
    uint64_t lh2 = ((uint64_t)t10 << 32u) | (uint64_t)t2;
    uint64_t lh3 = ((uint64_t)t11 << 32u) | (uint64_t)t3;
    uint64_t lh4 = ((uint64_t)t12 << 32u) | (uint64_t)t4;
    uint64_t lh5 = ((uint64_t)t13 << 32u) | (uint64_t)t5;
    uint64_t lh6 = ((uint64_t)t14 << 32u) | (uint64_t)t6;
    uint64_t lh7 = ((uint64_t)t15 << 32u) | (uint64_t)t7;

    __asm__ ("v_mad_co_u64_u32 %[p], %[sc], %[k], %[h], %[lh]" : [p] "=v"(p0), [sc] "=s"(sc0) : [k] "s"(s_k977), [h] "v"(t8),  [lh] "v"(lh0));
    __asm__ ("v_mad_co_u64_u32 %[p], %[sc], %[k], %[h], %[lh]" : [p] "=v"(p1), [sc] "=s"(sc1) : [k] "s"(s_k977), [h] "v"(t9),  [lh] "v"(lh1));
    __asm__ ("v_mad_co_u64_u32 %[p], %[sc], %[k], %[h], %[lh]" : [p] "=v"(p2), [sc] "=s"(sc2) : [k] "s"(s_k977), [h] "v"(t10), [lh] "v"(lh2));
    __asm__ ("v_mad_co_u64_u32 %[p], %[sc], %[k], %[h], %[lh]" : [p] "=v"(p3), [sc] "=s"(sc3) : [k] "s"(s_k977), [h] "v"(t11), [lh] "v"(lh3));
    __asm__ ("v_mad_co_u64_u32 %[p], %[sc], %[k], %[h], %[lh]" : [p] "=v"(p4), [sc] "=s"(sc4) : [k] "s"(s_k977), [h] "v"(t12), [lh] "v"(lh4));
    __asm__ ("v_mad_co_u64_u32 %[p], %[sc], %[k], %[h], %[lh]" : [p] "=v"(p5), [sc] "=s"(sc5) : [k] "s"(s_k977), [h] "v"(t13), [lh] "v"(lh5));
    __asm__ ("v_mad_co_u64_u32 %[p], %[sc], %[k], %[h], %[lh]" : [p] "=v"(p6), [sc] "=s"(sc6) : [k] "s"(s_k977), [h] "v"(t14), [lh] "v"(lh6));
    __asm__ ("v_mad_co_u64_u32 %[p], %[sc], %[k], %[h], %[lh]" : [p] "=v"(p7), [sc] "=s"(sc7) : [k] "s"(s_k977), [h] "v"(t15), [lh] "v"(lh7));

    uint32_t r0 = (uint32_t)p0, c0 = (uint32_t)(p0 >> 32u);
    uint32_t r1 = (uint32_t)p1, c1 = (uint32_t)(p1 >> 32u);
    uint32_t r2 = (uint32_t)p2, c2 = (uint32_t)(p2 >> 32u);
    uint32_t r3 = (uint32_t)p3, c3 = (uint32_t)(p3 >> 32u);
    uint32_t r4 = (uint32_t)p4, c4 = (uint32_t)(p4 >> 32u);
    uint32_t r5 = (uint32_t)p5, c5 = (uint32_t)(p5 >> 32u);
    uint32_t r6 = (uint32_t)p6, c6 = (uint32_t)(p6 >> 32u);
    uint32_t r7 = (uint32_t)p7, ov8 = (uint32_t)(p7 >> 32u);

    /* Stage 3a + 3b: parallel column sums + carry propagation + pairwise-exclusive s_ov9 in sc7 */
    uint32_t tmp0, tmp1, tmp2;
    uint64_t ca1;

    __asm__ (
        "s_wait_alu          depctr_va_sdst(0)\n\t"
        "v_add_co_u32        %[r1],  %[ca1], %[r1],  %[c0]\n\t"
        "v_add_co_ci_u32_e64 %[r2],  %[sc0], %[r2],  %[c1],  %[sc0]\n\t"
        "v_add_co_ci_u32_e64 %[r3],  %[sc1], %[r3],  %[c2],  %[sc1]\n\t"
        "v_add_co_ci_u32_e64 %[r4],  %[sc2], %[r4],  %[c3],  %[sc2]\n\t"
        "v_add_co_ci_u32_e64 %[r5],  %[sc3], %[r5],  %[c4],  %[sc3]\n\t"
        "v_add_co_ci_u32_e64 %[r6],  %[sc4], %[r6],  %[c5],  %[sc4]\n\t"
        "v_add_co_ci_u32_e64 %[r7],  %[sc5], %[r7],  %[c6],  %[sc5]\n\t"
        "v_add_co_ci_u32_e64 %[ov8], %[sc6], 0,      %[ov8], %[sc6]\n\t"
        "s_wait_alu          depctr_va_sdst(0)\n\t"
        "v_add_co_ci_u32_e64 %[r2],  %[ca1], 0,      %[r2],  %[ca1]\n\t"
        "v_add_co_ci_u32_e64 %[r3],  %[sc0], 0,      %[r3],  %[sc0]\n\t"
        "v_add_co_ci_u32_e64 %[r4],  %[sc1], 0,      %[r4],  %[sc1]\n\t"
        "v_add_co_ci_u32_e64 %[r5],  %[sc2], 0,      %[r5],  %[sc2]\n\t"
        "v_add_co_ci_u32_e64 %[r6],  %[sc3], 0,      %[r6],  %[sc3]\n\t"
        "v_add_co_ci_u32_e64 %[r7],  %[sc4], 0,      %[r7],  %[sc4]\n\t"
        "v_add_co_ci_u32_e64 %[ov8], vcc,    0,      %[ov8], %[sc5]\n\t"
        "s_or_b64            %[sc7], %[sc7], %[sc6]\n\t"
        "s_or_b64            %[sc7], %[sc7], vcc\n\t"
        "s_or_b64            %[sc5], %[ca1], %[sc0]\n\t"
        "s_or_b64            %[sc5], %[sc5], %[sc1]\n\t"
        "s_or_b64            %[sc5], %[sc5], %[sc2]\n\t"
        "s_or_b64            %[sc5], %[sc5], %[sc3]\n\t"
        "s_or_b64            %[sc5], %[sc5], %[sc4]\n\t"
        "s_cbranch_scc0      .Lred_s4_%=\n\t"
        "s_wait_alu          depctr_va_sdst(0)\n\t"
        "v_add_co_ci_u32_e64 %[r3],  vcc, 0,      %[r3],  %[ca1]\n\t"
        "v_cndmask_b32_e64   %[t0],  0,   1,      %[sc0]\n\t"
        "v_cndmask_b32_e64   %[t1],  0,   1,      %[sc1]\n\t"
        "v_cndmask_b32_e64   %[t2],  0,   1,      %[sc2]\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_add_co_ci_u32_e32 %[r4],  vcc, %[t0],  %[r4],  vcc\n\t"
        "v_cndmask_b32_e64   %[t0],  0,   1,      %[sc3]\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_add_co_ci_u32_e32 %[r5],  vcc, %[t1],  %[r5],  vcc\n\t"
        "v_cndmask_b32_e64   %[t1],  0,   1,      %[sc4]\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_add_co_ci_u32_e32 %[r6],  vcc, %[t2],  %[r6],  vcc\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_add_co_ci_u32_e32 %[r7],  vcc, %[t0],  %[r7],  vcc\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_add_co_ci_u32_e32 %[ov8], vcc, %[t1],  %[ov8], vcc\n\t"
        "s_or_b64            %[sc7], %[sc7], vcc\n\t"
        ".Lred_s4_%=:"
        : [r1] "+v"(r1), [r2] "+v"(r2), [r3] "+v"(r3), [r4] "+v"(r4),
          [r5] "+v"(r5), [r6] "+v"(r6), [r7] "+v"(r7), [ov8] "+v"(ov8),
          [t0] "=&v"(tmp0), [t1] "=&v"(tmp1), [t2] "=&v"(tmp2),
          [ca1] "=&s"(ca1),
          [sc0] "+s"(sc0), [sc1] "+s"(sc1), [sc2] "+s"(sc2),
          [sc3] "+s"(sc3), [sc4] "+s"(sc4), [sc5] "+s"(sc5),
          [sc6] "+s"(sc6), [sc7] "+s"(sc7)
        : [c0] "v"(c0), [c1] "v"(c1), [c2] "v"(c2), [c3] "v"(c3),
          [c4] "v"(c4), [c5] "v"(c5), [c6] "v"(c6)
        : "vcc", "scc"
    );

    /* Stage 4a: fold ov8 * (2^32 + 977) directly into (r0, f1, s0) with zero hot v_cndmask */
    uint64_t f, s0;
    uint64_t r0_ov8 = ((uint64_t)ov8 << 32u) | (uint64_t)r0;
    __asm__ (
        "v_mad_co_u64_u32 %[f], %[s0], %[k977], %[ov8], %[r0_ov8]"
        : [f] "=v"(f), [s0] "=s"(s0)
        : [k977] "s"(s_k977), [ov8] "v"(ov8), [r0_ov8] "v"(r0_ov8)
    );
    r0 = (uint32_t)f;
    uint32_t f1 = (uint32_t)(f >> 32u);

    /* Stage 4b: add f1 to r1, absorb r1 carry in r2, and exit 99.997%+ via unified s_ov9|s0|vcc_r2 test */
    uint64_t s_rare;
    __asm__ (
        "v_add_co_u32        %[r1], vcc, %[r1], %[f1]\n\t"
        "s_wait_alu          depctr_va_sdst(0) & depctr_va_vcc(0)\n\t"
        "v_add_co_ci_u32_e32 %[r2], vcc, 0,     %[r2], vcc\n\t"
        "s_or_b64            %[s_rare], %[sov9], %[s0]\n\t"
        "s_or_b64            %[s_rare], %[s_rare], vcc\n\t"
        "s_cbranch_scc0      .Lred_done_%=\n\t"
        "s_wait_alu          depctr_sa_sdst(0) & depctr_va_sdst(0) & depctr_va_vcc(0)\n\t"
        "v_cndmask_b32_e64   %[t0], 0, %[k977], %[sov9]\n\t"
        "v_cndmask_b32_e64   %[t1], 0, 1,       %[sov9]\n\t"
        "v_add_co_ci_u32_e64 %[t1], null, 0,    %[t1], %[s0]\n\t"
        "v_cndmask_b32_e64   %[t2], 0, 1,       vcc\n\t"
        "v_add_co_u32        %[r1], vcc, %[r1], %[t0]\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_add_co_ci_u32_e32 %[r2], vcc, %[t1], %[r2], vcc\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_add_co_ci_u32_e32 %[r3], vcc, %[t2], %[r3], vcc\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_add_co_ci_u32_e32 %[r4], vcc, 0,     %[r4], vcc\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_add_co_ci_u32_e32 %[r5], vcc, 0,     %[r5], vcc\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_add_co_ci_u32_e32 %[r6], vcc, 0,     %[r6], vcc\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_add_co_ci_u32_e32 %[r7], vcc, 0,     %[r7], vcc\n\t"
        "s_cbranch_vccz      .Lred_done_%=\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_cndmask_b32_e64   %[t0], 0, %[k977], vcc\n\t"
        "v_cndmask_b32_e64   %[t1], 0, 1,       vcc\n\t"
        "v_add_co_u32        %[r0], vcc, %[r0], %[t0]\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_add_co_ci_u32_e32 %[r1], vcc, %[t1], %[r1], vcc\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_add_co_ci_u32_e32 %[r2], vcc, 0,     %[r2], vcc\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_add_co_ci_u32_e32 %[r3], vcc, 0,     %[r3], vcc\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_add_co_ci_u32_e32 %[r4], vcc, 0,     %[r4], vcc\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_add_co_ci_u32_e32 %[r5], vcc, 0,     %[r5], vcc\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_add_co_ci_u32_e32 %[r6], vcc, 0,     %[r6], vcc\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_add_co_ci_u32_e32 %[r7], vcc, 0,     %[r7], vcc\n\t"
        ".Lred_done_%=:"
        : [r0] "+v"(r0), [r1] "+v"(r1), [r2] "+v"(r2), [r3] "+v"(r3),
          [r4] "+v"(r4), [r5] "+v"(r5), [r6] "+v"(r6), [r7] "+v"(r7),
          [t0] "=&v"(tmp0), [t1] "=&v"(tmp1), [t2] "=&v"(tmp2),
          [s_rare] "=&s"(s_rare)
        : [f1] "v"(f1), [sov9] "s"(sc7), [s0] "s"(s0), [k977] "s"(s_k977)
        : "vcc", "scc"
    );

    Fe256 r = { { r0, r1, r2, r3, r4, r5, r6, r7 } };
    return r;
}

KNG_RDNA4_W64_INLINE Fe256 fe_reduce_512_w64_asm(
    uint32_t t0, uint32_t t1, uint32_t t2,  uint32_t t3,
    uint32_t t4, uint32_t t5, uint32_t t6,  uint32_t t7,
    uint32_t t8, uint32_t t9, uint32_t t10, uint32_t t11,
    uint32_t t12, uint32_t t13, uint32_t t14, uint32_t t15
) {
    uint32_t s_k977 = 977u;
    __asm__ ("s_wait_alu depctr_sa_sdst(0)" : "+s"(s_k977));
    return fe_reduce_512_w64_asm_sk(t0, t1, t2, t3, t4, t5, t6, t7,
                                    t8, t9, t10, t11, t12, t13, t14, t15, s_k977);
}

/* 3-Way Limb-Pipelined Karatsuba Finish (M = L + H +/- P) fused with Solinas Reduce!
 * Uses ONLY 3 temp VGPRs (s_reg, m_reg, inv_v) and reuses dead p0..p3 for T[4..7]! */
KNG_RDNA4_W64_INLINE Fe256 kng_karatsuba_finish_w64_asm(
    uint32_t t0, uint32_t t1, uint32_t t2,  uint32_t t3,
    uint32_t t4, uint32_t t5, uint32_t t6,  uint32_t t7,
    uint32_t t8, uint32_t t9, uint32_t t10, uint32_t t11,
    uint32_t t12, uint32_t t13, uint32_t t14, uint32_t t15,
    uint32_t p0, uint32_t p1, uint32_t p2,  uint32_t p3,
    uint32_t p4, uint32_t p5, uint32_t p6,  uint32_t p7,
    uint64_t inv
) {
    uint32_t s_reg, m_reg, inv_v;
    uint64_t cs, cm, ct;

    __asm__ (
        /* Beat 0: guard any Clang SALU copy of inv, then inv_v, XOR p0, S[0] */
        "s_wait_alu          depctr_sa_sdst(0)\n\t"
        "v_cndmask_b32_e64   %[inv_v], 0, -1, %[inv]\n\t"
        "v_xor_b32_e32       %[p0], %[inv_v], %[p0]\n\t"
        "v_add_co_u32        %[s_reg], %[cs], %[t0], %[t8]\n\t"
        "s_wait_alu          depctr_va_sdst(0)\n\t"
        /* Beat 1: XOR p1, M[0] (reads s_reg, p0; cin=inv), S[1] */
        "v_xor_b32_e32       %[p1], %[inv_v], %[p1]\n\t"
        "v_add_co_ci_u32_e64 %[m_reg], %[cm], %[s_reg], %[p0], %[inv]\n\t"
        "v_add_co_ci_u32_e64 %[s_reg], %[cs], %[t1],    %[t9], %[cs]\n\t"
        "s_wait_alu          depctr_va_sdst(0)\n\t"
        /* Beat 2: XOR p2, T[4]->p0 (dead!), M[1], S[2] */
        "v_xor_b32_e32       %[p2], %[inv_v], %[p2]\n\t"
        "v_add_co_u32        %[p0],    %[ct], %[t4],    %[m_reg]\n\t"
        "v_add_co_ci_u32_e64 %[m_reg], %[cm], %[s_reg], %[p1],  %[cm]\n\t"
        "v_add_co_ci_u32_e64 %[s_reg], %[cs], %[t2],    %[t10], %[cs]\n\t"
        "s_wait_alu          depctr_va_sdst(0)\n\t"
        /* Beat 3: XOR p3, T[5]->p1, M[2], S[3] */
        "v_xor_b32_e32       %[p3], %[inv_v], %[p3]\n\t"
        "v_add_co_ci_u32_e64 %[p1],    %[ct], %[t5],    %[m_reg], %[ct]\n\t"
        "v_add_co_ci_u32_e64 %[m_reg], %[cm], %[s_reg], %[p2],    %[cm]\n\t"
        "v_add_co_ci_u32_e64 %[s_reg], %[cs], %[t3],    %[t11],   %[cs]\n\t"
        "s_wait_alu          depctr_va_sdst(0)\n\t"
        /* Beat 4: XOR p4, T[6]->p2, M[3], S[4] */
        "v_xor_b32_e32       %[p4], %[inv_v], %[p4]\n\t"
        "v_add_co_ci_u32_e64 %[p2],    %[ct], %[t6],    %[m_reg], %[ct]\n\t"
        "v_add_co_ci_u32_e64 %[m_reg], %[cm], %[s_reg], %[p3],    %[cm]\n\t"
        "v_add_co_ci_u32_e64 %[s_reg], %[cs], %[t4],    %[t12],   %[cs]\n\t"
        "s_wait_alu          depctr_va_sdst(0)\n\t"
        /* Beat 5: XOR p5, T[7]->p3, M[4], S[5] */
        "v_xor_b32_e32       %[p5], %[inv_v], %[p5]\n\t"
        "v_add_co_ci_u32_e64 %[p3],    %[ct], %[t7],    %[m_reg], %[ct]\n\t"
        "v_add_co_ci_u32_e64 %[m_reg], %[cm], %[s_reg], %[p4],    %[cm]\n\t"
        "v_add_co_ci_u32_e64 %[s_reg], %[cs], %[t5],    %[t13],   %[cs]\n\t"
        "s_wait_alu          depctr_va_sdst(0)\n\t"
        /* Beat 6: XOR p6, T[8]->t8, M[5], S[6] */
        "v_xor_b32_e32       %[p6], %[inv_v], %[p6]\n\t"
        "v_add_co_ci_u32_e64 %[t8],    %[ct], %[t8],    %[m_reg], %[ct]\n\t"
        "v_add_co_ci_u32_e64 %[m_reg], %[cm], %[s_reg], %[p5],    %[cm]\n\t"
        "v_add_co_ci_u32_e64 %[s_reg], %[cs], %[t6],    %[t14],   %[cs]\n\t"
        "s_wait_alu          depctr_va_sdst(0)\n\t"
        /* Beat 7: XOR p7, T[9]->t9, M[6], S[7] */
        "v_xor_b32_e32       %[p7], %[inv_v], %[p7]\n\t"
        "v_add_co_ci_u32_e64 %[t9],    %[ct], %[t9],    %[m_reg], %[ct]\n\t"
        "v_add_co_ci_u32_e64 %[m_reg], %[cm], %[s_reg], %[p6],    %[cm]\n\t"
        "v_add_co_ci_u32_e64 %[s_reg], %[cs], %[t7],    %[t15],   %[cs]\n\t"
        "s_wait_alu          depctr_va_sdst(0)\n\t"
        /* Beat 8: T[10]->t10, M[7], S[8] */
        "v_add_co_ci_u32_e64 %[t10],   %[ct], %[t10],   %[m_reg], %[ct]\n\t"
        "v_add_co_ci_u32_e64 %[m_reg], %[cm], %[s_reg], %[p7],    %[cm]\n\t"
        "v_cndmask_b32_e64   %[s_reg], 0, 1, %[cs]\n\t"
        "s_wait_alu          depctr_va_sdst(0)\n\t"
        /* Beat 9: T[11]->t11, M[8] */
        "v_add_co_ci_u32_e64 %[t11],   %[ct], %[t11],   %[m_reg], %[ct]\n\t"
        "v_add_co_ci_u32_e64 %[m_reg], null,  %[s_reg], %[inv_v], %[cm]\n\t"
        "s_wait_alu          depctr_va_sdst(0)\n\t"
        /* Beat 10: T[12]->t12; skip T[13..15] carry ripple 99.9999999% of the time! */
        "v_add_co_ci_u32_e64 %[t12], vcc, %[t12], %[m_reg], %[ct]\n\t"
        "s_cmp_lg_u64        vcc, 0\n\t"
        "s_cbranch_scc0      .Lkf_done_%=\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_add_co_ci_u32_e32 %[t13], vcc, 0, %[t13], vcc\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_add_co_ci_u32_e32 %[t14], vcc, 0, %[t14], vcc\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_add_co_ci_u32_e32 %[t15], vcc, 0, %[t15], vcc\n\t"
        ".Lkf_done_%=:"
        : [t8]  "+v"(t8),  [t9]  "+v"(t9),  [t10] "+v"(t10), [t11] "+v"(t11),
          [t12] "+v"(t12), [t13] "+v"(t13), [t14] "+v"(t14), [t15] "+v"(t15),
          [p0]  "+v"(p0),  [p1]  "+v"(p1),  [p2]  "+v"(p2),  [p3]  "+v"(p3),
          [p4]  "+v"(p4),  [p5]  "+v"(p5),  [p6]  "+v"(p6),  [p7]  "+v"(p7),
          [s_reg] "=&v"(s_reg), [m_reg] "=&v"(m_reg), [inv_v] "=&v"(inv_v),
          [cs] "=&s"(cs), [cm] "=&s"(cm), [ct] "=&s"(ct)
        : [t0] "v"(t0), [t1] "v"(t1), [t2] "v"(t2), [t3] "v"(t3),
          [t4] "v"(t4), [t5] "v"(t5), [t6] "v"(t6), [t7] "v"(t7),
          [inv] "s"(inv)
        : "vcc", "scc"
    );

    /* T[0..3]=t0..t3, T[4..7]=p0..p3, T[8..15]=t8..t15 */
    return fe_reduce_512_w64_asm(t0, t1, t2, t3, p0, p1, p2, p3,
                                 t8, t9, t10, t11, t12, t13, t14, t15);
}

/* 3-Way Limb-Pipelined Karatsuba Squaring Finish (M = L + H - P) fused with Solinas Reduce!
 * Uses ONLY 2 temp VGPRs (s_reg, m_reg) and reuses dead p0..p3 for T[4..7]! */
KNG_RDNA4_W64_INLINE Fe256 kng_karatsuba_finish_sub_w64_asm(
    uint32_t t0, uint32_t t1, uint32_t t2,  uint32_t t3,
    uint32_t t4, uint32_t t5, uint32_t t6,  uint32_t t7,
    uint32_t t8, uint32_t t9, uint32_t t10, uint32_t t11,
    uint32_t t12, uint32_t t13, uint32_t t14, uint32_t t15,
    uint32_t p0, uint32_t p1, uint32_t p2,  uint32_t p3,
    uint32_t p4, uint32_t p5, uint32_t p6,  uint32_t p7
) {
    uint32_t s_reg, m_reg;
    uint64_t cs, cm, ct;

    __asm__ (
        /* Beat 0: S[0] */
        "v_add_co_u32        %[s_reg], %[cs], %[t0], %[t8]\n\t"
        "s_wait_alu          depctr_va_sdst(0)\n\t"
        /* Beat 1: M[0] = S[0] - P[0], S[1] */
        "v_sub_co_u32        %[m_reg], %[cm], %[s_reg], %[p0]\n\t"
        "v_add_co_ci_u32_e64 %[s_reg], %[cs], %[t1],    %[t9], %[cs]\n\t"
        "s_wait_alu          depctr_va_sdst(0)\n\t"
        /* Beat 2: T[4]->p0 (dead!), M[1], S[2] */
        "v_add_co_u32        %[p0],    %[ct], %[t4],    %[m_reg]\n\t"
        "v_sub_co_ci_u32_e64 %[m_reg], %[cm], %[s_reg], %[p1],  %[cm]\n\t"
        "v_add_co_ci_u32_e64 %[s_reg], %[cs], %[t2],    %[t10], %[cs]\n\t"
        "s_wait_alu          depctr_va_sdst(0)\n\t"
        /* Beat 3: T[5]->p1, M[2], S[3] */
        "v_add_co_ci_u32_e64 %[p1],    %[ct], %[t5],    %[m_reg], %[ct]\n\t"
        "v_sub_co_ci_u32_e64 %[m_reg], %[cm], %[s_reg], %[p2],    %[cm]\n\t"
        "v_add_co_ci_u32_e64 %[s_reg], %[cs], %[t3],    %[t11],   %[cs]\n\t"
        "s_wait_alu          depctr_va_sdst(0)\n\t"
        /* Beat 4: T[6]->p2, M[3], S[4] */
        "v_add_co_ci_u32_e64 %[p2],    %[ct], %[t6],    %[m_reg], %[ct]\n\t"
        "v_sub_co_ci_u32_e64 %[m_reg], %[cm], %[s_reg], %[p3],    %[cm]\n\t"
        "v_add_co_ci_u32_e64 %[s_reg], %[cs], %[t4],    %[t12],   %[cs]\n\t"
        "s_wait_alu          depctr_va_sdst(0)\n\t"
        /* Beat 5: T[7]->p3, M[4], S[5] */
        "v_add_co_ci_u32_e64 %[p3],    %[ct], %[t7],    %[m_reg], %[ct]\n\t"
        "v_sub_co_ci_u32_e64 %[m_reg], %[cm], %[s_reg], %[p4],    %[cm]\n\t"
        "v_add_co_ci_u32_e64 %[s_reg], %[cs], %[t5],    %[t13],   %[cs]\n\t"
        "s_wait_alu          depctr_va_sdst(0)\n\t"
        /* Beat 6: T[8]->t8, M[5], S[6] */
        "v_add_co_ci_u32_e64 %[t8],    %[ct], %[t8],    %[m_reg], %[ct]\n\t"
        "v_sub_co_ci_u32_e64 %[m_reg], %[cm], %[s_reg], %[p5],    %[cm]\n\t"
        "v_add_co_ci_u32_e64 %[s_reg], %[cs], %[t6],    %[t14],   %[cs]\n\t"
        "s_wait_alu          depctr_va_sdst(0)\n\t"
        /* Beat 7: T[9]->t9, M[6], S[7] */
        "v_add_co_ci_u32_e64 %[t9],    %[ct], %[t9],    %[m_reg], %[ct]\n\t"
        "v_sub_co_ci_u32_e64 %[m_reg], %[cm], %[s_reg], %[p6],    %[cm]\n\t"
        "v_add_co_ci_u32_e64 %[s_reg], %[cs], %[t7],    %[t15],   %[cs]\n\t"
        "s_wait_alu          depctr_va_sdst(0)\n\t"
        /* Beat 8: T[10]->t10, M[7], S[8] */
        "v_add_co_ci_u32_e64 %[t10],   %[ct], %[t10],   %[m_reg], %[ct]\n\t"
        "v_sub_co_ci_u32_e64 %[m_reg], %[cm], %[s_reg], %[p7],    %[cm]\n\t"
        "v_cndmask_b32_e64   %[s_reg], 0, 1, %[cs]\n\t"
        "s_wait_alu          depctr_va_sdst(0)\n\t"
        /* Beat 9: T[11]->t11, M[8] */
        "v_add_co_ci_u32_e64 %[t11],   %[ct], %[t11],   %[m_reg], %[ct]\n\t"
        "v_sub_co_ci_u32_e64 %[m_reg], null,  %[s_reg], 0,        %[cm]\n\t"
        "s_wait_alu          depctr_va_sdst(0)\n\t"
        /* Beat 10: T[12]->t12; skip T[13..15] carry ripple 99.9999999% of the time! */
        "v_add_co_ci_u32_e64 %[t12], vcc, %[t12], %[m_reg], %[ct]\n\t"
        "s_cmp_lg_u64        vcc, 0\n\t"
        "s_cbranch_scc0      .Lkfs_done_%=\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_add_co_ci_u32_e32 %[t13], vcc, 0, %[t13], vcc\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_add_co_ci_u32_e32 %[t14], vcc, 0, %[t14], vcc\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_add_co_ci_u32_e32 %[t15], vcc, 0, %[t15], vcc\n\t"
        ".Lkfs_done_%=:"
        : [t8]  "+v"(t8),  [t9]  "+v"(t9),  [t10] "+v"(t10), [t11] "+v"(t11),
          [t12] "+v"(t12), [t13] "+v"(t13), [t14] "+v"(t14), [t15] "+v"(t15),
          [p0]  "+v"(p0),  [p1]  "+v"(p1),  [p2]  "+v"(p2),  [p3]  "+v"(p3),
          [s_reg] "=&v"(s_reg), [m_reg] "=&v"(m_reg),
          [cs] "=&s"(cs), [cm] "=&s"(cm), [ct] "=&s"(ct)
        : [t0] "v"(t0), [t1] "v"(t1), [t2] "v"(t2), [t3] "v"(t3),
          [t4] "v"(t4), [t5] "v"(t5), [t6] "v"(t6), [t7] "v"(t7),
          [p4] "v"(p4), [p5] "v"(p5), [p6] "v"(p6), [p7] "v"(p7)
        : "vcc", "scc"
    );

    /* T[0..3]=t0..t3, T[4..7]=p0..p3, T[8..15]=t8..t15 */
    return fe_reduce_512_w64_asm(t0, t1, t2, t3, p0, p1, p2, p3,
                                 t8, t9, t10, t11, t12, t13, t14, t15);
}

/* Dual-interleaved fe_sub(a, b) + fe_add(c, d) ping-ponging vcc (sub) & s_add (add)
 * Eliminates 14 serial s_wait_alu stalls in Pass 3 (da = fe_sub, db = fe_add)! */
KNG_RDNA4_W64_INLINE void kng_fe_sub_add_pair_w64_asm(
    Fe256 a, Fe256 b, Fe256 c, Fe256 d,
    Fe256 *sub_out, Fe256 *add_out
) {
    uint32_t s0, s1, s2, s3, s4, s5, s6, s7;
    uint32_t p0, p1, p2, p3, p4, p5, p6, p7;
    uint32_t ms0, ms1, mp0, mp1;
    uint32_t k977 = 977u;
    uint64_t s_add;

    __asm__ (
        /* 8-limb interleaved sub (vcc) + add (s_add) */
        "v_sub_co_u32        %[s0], vcc,      %[a0], %[b0]\n\t"
        "v_add_co_u32        %[p0], %[s_add], %[c0], %[d0]\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_sub_co_ci_u32_e32 %[s1], vcc,      %[a1], %[b1], vcc\n\t"
        "s_wait_alu          depctr_va_sdst(0)\n\t"
        "v_add_co_ci_u32_e64 %[p1], %[s_add], %[c1], %[d1], %[s_add]\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_sub_co_ci_u32_e32 %[s2], vcc,      %[a2], %[b2], vcc\n\t"
        "s_wait_alu          depctr_va_sdst(0)\n\t"
        "v_add_co_ci_u32_e64 %[p2], %[s_add], %[c2], %[d2], %[s_add]\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_sub_co_ci_u32_e32 %[s3], vcc,      %[a3], %[b3], vcc\n\t"
        "s_wait_alu          depctr_va_sdst(0)\n\t"
        "v_add_co_ci_u32_e64 %[p3], %[s_add], %[c3], %[d3], %[s_add]\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_sub_co_ci_u32_e32 %[s4], vcc,      %[a4], %[b4], vcc\n\t"
        "s_wait_alu          depctr_va_sdst(0)\n\t"
        "v_add_co_ci_u32_e64 %[p4], %[s_add], %[c4], %[d4], %[s_add]\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_sub_co_ci_u32_e32 %[s5], vcc,      %[a5], %[b5], vcc\n\t"
        "s_wait_alu          depctr_va_sdst(0)\n\t"
        "v_add_co_ci_u32_e64 %[p5], %[s_add], %[c5], %[d5], %[s_add]\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_sub_co_ci_u32_e32 %[s6], vcc,      %[a6], %[b6], vcc\n\t"
        "s_wait_alu          depctr_va_sdst(0)\n\t"
        "v_add_co_ci_u32_e64 %[p6], %[s_add], %[c6], %[d6], %[s_add]\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_sub_co_ci_u32_e32 %[s7], vcc,      %[a7], %[b7], vcc\n\t"
        "s_wait_alu          depctr_va_sdst(0)\n\t"
        "v_add_co_ci_u32_e64 %[p7], %[s_add], %[c7], %[d7], %[s_add]\n\t"
        /* Branchless Solinas fold on limbs 0..1 for both sub (vcc) & add (s_add) */
        "s_wait_alu          depctr_sa_sdst(0) & depctr_va_sdst(0) & depctr_va_vcc(0)\n\t"
        "v_cndmask_b32_e64   %[ms0], 0, %[k977], vcc\n\t"
        "v_cndmask_b32_e64   %[ms1], 0, 1,       vcc\n\t"
        "v_cndmask_b32_e64   %[mp0], 0, %[k977], %[s_add]\n\t"
        "v_cndmask_b32_e64   %[mp1], 0, 1,       %[s_add]\n\t"
        "v_sub_co_u32        %[s0], vcc,      %[s0], %[ms0]\n\t"
        "v_add_co_u32        %[p0], %[s_add], %[p0], %[mp0]\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_sub_co_ci_u32_e32 %[s1], vcc,      %[s1], %[ms1], vcc\n\t"
        "s_wait_alu          depctr_va_sdst(0)\n\t"
        "v_add_co_ci_u32_e64 %[p1], %[s_add], %[p1], %[mp1], %[s_add]\n\t"
        /* Cold ripple (~2^-64 prob for either sub borrow or add carry out of limb 1) */
        "s_cmp_lg_u64        vcc, 0\n\t"
        "s_cbranch_scc1      .Lsap_cold_%=\n\t"
        "s_cmp_lg_u64        %[s_add], 0\n\t"
        "s_cbranch_scc0      .Lsap_done_%=\n\t"
        ".Lsap_cold_%=:\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_sub_co_ci_u32_e64 %[s2], vcc,      %[s2], 0, vcc\n\t"
        "s_wait_alu          depctr_va_sdst(0)\n\t"
        "v_add_co_ci_u32_e64 %[p2], %[s_add], 0, %[p2], %[s_add]\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_sub_co_ci_u32_e64 %[s3], vcc,      %[s3], 0, vcc\n\t"
        "s_wait_alu          depctr_va_sdst(0)\n\t"
        "v_add_co_ci_u32_e64 %[p3], %[s_add], 0, %[p3], %[s_add]\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_sub_co_ci_u32_e64 %[s4], vcc,      %[s4], 0, vcc\n\t"
        "s_wait_alu          depctr_va_sdst(0)\n\t"
        "v_add_co_ci_u32_e64 %[p4], %[s_add], 0, %[p4], %[s_add]\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_sub_co_ci_u32_e64 %[s5], vcc,      %[s5], 0, vcc\n\t"
        "s_wait_alu          depctr_va_sdst(0)\n\t"
        "v_add_co_ci_u32_e64 %[p5], %[s_add], 0, %[p5], %[s_add]\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_sub_co_ci_u32_e64 %[s6], vcc,      %[s6], 0, vcc\n\t"
        "s_wait_alu          depctr_va_sdst(0)\n\t"
        "v_add_co_ci_u32_e64 %[p6], %[s_add], 0, %[p6], %[s_add]\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_sub_co_ci_u32_e64 %[s7], vcc,      %[s7], 0, vcc\n\t"
        "s_wait_alu          depctr_va_sdst(0)\n\t"
        "v_add_co_ci_u32_e64 %[p7], %[s_add], 0, %[p7], %[s_add]\n\t"
        /* Ultra-cold 2nd fold (prob ~2^-256): if vcc/s_add still set after limb 7 */
        "s_wait_alu          depctr_va_sdst(0) & depctr_va_vcc(0)\n\t"
        "v_cndmask_b32_e64   %[ms0], 0, %[k977], vcc\n\t"
        "v_cndmask_b32_e64   %[ms1], 0, 1,       vcc\n\t"
        "v_cndmask_b32_e64   %[mp0], 0, %[k977], %[s_add]\n\t"
        "v_cndmask_b32_e64   %[mp1], 0, 1,       %[s_add]\n\t"
        "v_sub_co_u32        %[s0], vcc,      %[s0], %[ms0]\n\t"
        "v_add_co_u32        %[p0], %[s_add], %[p0], %[mp0]\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_sub_co_ci_u32_e32 %[s1], vcc,      %[s1], %[ms1], vcc\n\t"
        "s_wait_alu          depctr_va_sdst(0)\n\t"
        "v_add_co_ci_u32_e64 %[p1], null,     %[p1], %[mp1], %[s_add]\n\t"
        ".Lsap_done_%=:"
        : [s0] "=&v"(s0), [s1] "=&v"(s1), [s2] "=&v"(s2), [s3] "=&v"(s3),
          [s4] "=&v"(s4), [s5] "=&v"(s5), [s6] "=&v"(s6), [s7] "=&v"(s7),
          [p0] "=&v"(p0), [p1] "=&v"(p1), [p2] "=&v"(p2), [p3] "=&v"(p3),
          [p4] "=&v"(p4), [p5] "=&v"(p5), [p6] "=&v"(p6), [p7] "=&v"(p7),
          [ms0] "=&v"(ms0), [ms1] "=&v"(ms1), [mp0] "=&v"(mp0), [mp1] "=&v"(mp1),
          [s_add] "=&s"(s_add)
        : [a0] "v"(a.d[0]), [a1] "v"(a.d[1]), [a2] "v"(a.d[2]), [a3] "v"(a.d[3]),
          [a4] "v"(a.d[4]), [a5] "v"(a.d[5]), [a6] "v"(a.d[6]), [a7] "v"(a.d[7]),
          [b0] "v"(b.d[0]), [b1] "v"(b.d[1]), [b2] "v"(b.d[2]), [b3] "v"(b.d[3]),
          [b4] "v"(b.d[4]), [b5] "v"(b.d[5]), [b6] "v"(b.d[6]), [b7] "v"(b.d[7]),
          [c0] "v"(c.d[0]), [c1] "v"(c.d[1]), [c2] "v"(c.d[2]), [c3] "v"(c.d[3]),
          [c4] "v"(c.d[4]), [c5] "v"(c.d[5]), [c6] "v"(c.d[6]), [c7] "v"(c.d[7]),
          [d0] "v"(d.d[0]), [d1] "v"(d.d[1]), [d2] "v"(d.d[2]), [d3] "v"(d.d[3]),
          [d4] "v"(d.d[4]), [d5] "v"(d.d[5]), [d6] "v"(d.d[6]), [d7] "v"(d.d[7]),
          [k977] "s"(k977)
        : "vcc", "scc"
    );

    sub_out->d[0] = s0; sub_out->d[1] = s1; sub_out->d[2] = s2; sub_out->d[3] = s3;
    sub_out->d[4] = s4; sub_out->d[5] = s5; sub_out->d[6] = s6; sub_out->d[7] = s7;
    add_out->d[0] = p0; add_out->d[1] = p1; add_out->d[2] = p2; add_out->d[3] = p3;
    add_out->d[4] = p4; add_out->d[5] = p5; add_out->d[6] = p6; add_out->d[7] = p7;
}

/* Wave64 Solinas fe_sub(a, b) using s_cmp_lg_u64 (zero exec save/restore!) */
KNG_RDNA4_W64_INLINE Fe256 kng_fe_sub_w64_asm(Fe256 a, Fe256 b) {
    uint32_t r0, r1, r2, r3, r4, r5, r6, r7;
    uint32_t m0, m1;
    uint32_t k977 = 977u;

    __asm__ (
        "v_sub_co_u32        %[r0], vcc, %[a0], %[b0]\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_sub_co_ci_u32_e32 %[r1], vcc, %[a1], %[b1], vcc\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_sub_co_ci_u32_e32 %[r2], vcc, %[a2], %[b2], vcc\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_sub_co_ci_u32_e32 %[r3], vcc, %[a3], %[b3], vcc\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_sub_co_ci_u32_e32 %[r4], vcc, %[a4], %[b4], vcc\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_sub_co_ci_u32_e32 %[r5], vcc, %[a5], %[b5], vcc\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_sub_co_ci_u32_e32 %[r6], vcc, %[a6], %[b6], vcc\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_sub_co_ci_u32_e32 %[r7], vcc, %[a7], %[b7], vcc\n\t"
        "s_wait_alu          depctr_sa_sdst(0) & depctr_va_vcc(0)\n\t"
        "v_cndmask_b32_e64   %[m0], 0, %[k977], vcc\n\t"
        "v_cndmask_b32_e64   %[m1], 0, 1,       vcc\n\t"
        "v_sub_co_u32        %[r0], vcc, %[r0], %[m0]\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_sub_co_ci_u32_e32 %[r1], vcc, %[r1], %[m1], vcc\n\t"
        "s_cmp_lg_u64        vcc, 0\n\t"
        "s_cbranch_scc0      .Lsub1_done_%=\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_sub_co_ci_u32_e64 %[r2], vcc, %[r2], 0, vcc\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_sub_co_ci_u32_e64 %[r3], vcc, %[r3], 0, vcc\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_sub_co_ci_u32_e64 %[r4], vcc, %[r4], 0, vcc\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_sub_co_ci_u32_e64 %[r5], vcc, %[r5], 0, vcc\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_sub_co_ci_u32_e64 %[r6], vcc, %[r6], 0, vcc\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_sub_co_ci_u32_e64 %[r7], vcc, %[r7], 0, vcc\n\t"
        "s_cmp_lg_u64        vcc, 0\n\t"
        "s_cbranch_scc0      .Lsub1_done_%=\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_cndmask_b32_e64   %[m0], 0, %[k977], vcc\n\t"
        "v_cndmask_b32_e64   %[m1], 0, 1,       vcc\n\t"
        "v_sub_co_u32        %[r0], vcc, %[r0], %[m0]\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_sub_co_ci_u32_e32 %[r1], vcc, %[r1], %[m1], vcc\n\t"
        ".Lsub1_done_%=:"
        : [r0] "=&v"(r0), [r1] "=&v"(r1), [r2] "=&v"(r2), [r3] "=&v"(r3),
          [r4] "=&v"(r4), [r5] "=&v"(r5), [r6] "=&v"(r6), [r7] "=&v"(r7),
          [m0] "=&v"(m0), [m1] "=&v"(m1)
        : [a0] "v"(a.d[0]), [a1] "v"(a.d[1]), [a2] "v"(a.d[2]), [a3] "v"(a.d[3]),
          [a4] "v"(a.d[4]), [a5] "v"(a.d[5]), [a6] "v"(a.d[6]), [a7] "v"(a.d[7]),
          [b0] "v"(b.d[0]), [b1] "v"(b.d[1]), [b2] "v"(b.d[2]), [b3] "v"(b.d[3]),
          [b4] "v"(b.d[4]), [b5] "v"(b.d[5]), [b6] "v"(b.d[6]), [b7] "v"(b.d[7]),
          [k977] "s"(k977)
        : "vcc", "scc"
    );

    Fe256 r = { { r0, r1, r2, r3, r4, r5, r6, r7 } };
    return r;
}

/* Wave64 Solinas fe_add(a, b) using s_cmp_lg_u64 (zero exec save/restore!) */
KNG_RDNA4_W64_INLINE Fe256 kng_fe_add_w64_asm(Fe256 a, Fe256 b) {
    uint32_t r0, r1, r2, r3, r4, r5, r6, r7;
    uint32_t m0, m1;
    uint32_t k977 = 977u;

    __asm__ (
        "v_add_co_u32        %[r0], vcc, %[a0], %[b0]\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_add_co_ci_u32_e32 %[r1], vcc, %[a1], %[b1], vcc\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_add_co_ci_u32_e32 %[r2], vcc, %[a2], %[b2], vcc\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_add_co_ci_u32_e32 %[r3], vcc, %[a3], %[b3], vcc\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_add_co_ci_u32_e32 %[r4], vcc, %[a4], %[b4], vcc\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_add_co_ci_u32_e32 %[r5], vcc, %[a5], %[b5], vcc\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_add_co_ci_u32_e32 %[r6], vcc, %[a6], %[b6], vcc\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_add_co_ci_u32_e32 %[r7], vcc, %[a7], %[b7], vcc\n\t"
        "s_wait_alu          depctr_sa_sdst(0) & depctr_va_vcc(0)\n\t"
        "v_cndmask_b32_e64   %[m0], 0, %[k977], vcc\n\t"
        "v_cndmask_b32_e64   %[m1], 0, 1,       vcc\n\t"
        "v_add_co_u32        %[r0], vcc, %[r0], %[m0]\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_add_co_ci_u32_e32 %[r1], vcc, %[r1], %[m1], vcc\n\t"
        "s_cmp_lg_u64        vcc, 0\n\t"
        "s_cbranch_scc0      .Ladd1_done_%=\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_add_co_ci_u32_e32 %[r2], vcc, 0, %[r2], vcc\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_add_co_ci_u32_e32 %[r3], vcc, 0, %[r3], vcc\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_add_co_ci_u32_e32 %[r4], vcc, 0, %[r4], vcc\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_add_co_ci_u32_e32 %[r5], vcc, 0, %[r5], vcc\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_add_co_ci_u32_e32 %[r6], vcc, 0, %[r6], vcc\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_add_co_ci_u32_e32 %[r7], vcc, 0, %[r7], vcc\n\t"
        "s_cmp_lg_u64        vcc, 0\n\t"
        "s_cbranch_scc0      .Ladd1_done_%=\n\t"
        "s_wait_alu          depctr_sa_sdst(0) & depctr_va_vcc(0)\n\t"
        "v_cndmask_b32_e64   %[m0], 0, %[k977], vcc\n\t"
        "v_cndmask_b32_e64   %[m1], 0, 1,       vcc\n\t"
        "v_add_co_u32        %[r0], vcc, %[r0], %[m0]\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_add_co_ci_u32_e32 %[r1], vcc, %[r1], %[m1], vcc\n\t"
        ".Ladd1_done_%=:"
        : [r0] "=&v"(r0), [r1] "=&v"(r1), [r2] "=&v"(r2), [r3] "=&v"(r3),
          [r4] "=&v"(r4), [r5] "=&v"(r5), [r6] "=&v"(r6), [r7] "=&v"(r7),
          [m0] "=&v"(m0), [m1] "=&v"(m1)
        : [a0] "v"(a.d[0]), [a1] "v"(a.d[1]), [a2] "v"(a.d[2]), [a3] "v"(a.d[3]),
          [a4] "v"(a.d[4]), [a5] "v"(a.d[5]), [a6] "v"(a.d[6]), [a7] "v"(a.d[7]),
          [b0] "v"(b.d[0]), [b1] "v"(b.d[1]), [b2] "v"(b.d[2]), [b3] "v"(b.d[3]),
          [b4] "v"(b.d[4]), [b5] "v"(b.d[5]), [b6] "v"(b.d[6]), [b7] "v"(b.d[7]),
          [k977] "s"(k977)
        : "vcc", "scc"
    );

    Fe256 r = { { r0, r1, r2, r3, r4, r5, r6, r7 } };
    return r;
}

/* Fused Wave64 double-subtract + normalize: fe_norm(fe_sub(fe_sub(a, b), c))
 * Interleaves (a - b) on vcc with (- c) on s_sub: cuts 17 -> 10 wait_alu, 0 exec splits! */
KNG_RDNA4_W64_INLINE Fe256 kng_fe_sub_sub_w64_asm(Fe256 a, Fe256 b, Fe256 c) {
    uint32_t t0, t1, t2, t3, t4, t5, t6, t7;
    uint32_t m0, m1, f0;
    uint64_t s_sub, s_save;
    uint32_t k977 = 977u;

    __asm__ (
        "v_sub_co_u32        %[t0], vcc,      %[a0], %[b0]\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_sub_co_ci_u32_e32 %[t1], vcc,      %[a1], %[b1], vcc\n\t"
        "v_sub_co_u32        %[t0], %[s_sub], %[t0], %[c0]\n\t"
        "s_wait_alu          depctr_va_vcc(0) & depctr_va_sdst(0)\n\t"
        "v_sub_co_ci_u32_e32 %[t2], vcc,      %[a2], %[b2], vcc\n\t"
        "v_sub_co_ci_u32_e64 %[t1], %[s_sub], %[t1], %[c1], %[s_sub]\n\t"
        "s_wait_alu          depctr_va_vcc(0) & depctr_va_sdst(0)\n\t"
        "v_sub_co_ci_u32_e32 %[t3], vcc,      %[a3], %[b3], vcc\n\t"
        "v_sub_co_ci_u32_e64 %[t2], %[s_sub], %[t2], %[c2], %[s_sub]\n\t"
        "s_wait_alu          depctr_va_vcc(0) & depctr_va_sdst(0)\n\t"
        "v_sub_co_ci_u32_e32 %[t4], vcc,      %[a4], %[b4], vcc\n\t"
        "v_sub_co_ci_u32_e64 %[t3], %[s_sub], %[t3], %[c3], %[s_sub]\n\t"
        "s_wait_alu          depctr_va_vcc(0) & depctr_va_sdst(0)\n\t"
        "v_sub_co_ci_u32_e32 %[t5], vcc,      %[a5], %[b5], vcc\n\t"
        "v_sub_co_ci_u32_e64 %[t4], %[s_sub], %[t4], %[c4], %[s_sub]\n\t"
        "s_wait_alu          depctr_va_vcc(0) & depctr_va_sdst(0)\n\t"
        "v_sub_co_ci_u32_e32 %[t6], vcc,      %[a6], %[b6], vcc\n\t"
        "v_sub_co_ci_u32_e64 %[t5], %[s_sub], %[t5], %[c5], %[s_sub]\n\t"
        "s_wait_alu          depctr_va_vcc(0) & depctr_va_sdst(0)\n\t"
        "v_sub_co_ci_u32_e32 %[t7], vcc,      %[a7], %[b7], vcc\n\t"
        "v_sub_co_ci_u32_e64 %[t6], %[s_sub], %[t6], %[c6], %[s_sub]\n\t"
        "s_wait_alu          depctr_va_vcc(0) & depctr_va_sdst(0)\n\t"
        "v_sub_co_ci_u32_e64 %[t7], %[s_sub], %[t7], %[c7], %[s_sub]\n\t"
        "s_wait_alu          depctr_sa_sdst(0) & depctr_va_sdst(0)\n\t"
        "v_cndmask_b32_e64   %[m0], 0, %[k977], vcc\n\t"
        "v_cndmask_b32_e64   %[m1], 0, 1,       vcc\n\t"
        "v_cndmask_b32_e64   %[f0], 0, %[k977], %[s_sub]\n\t"
        "v_add_nc_u32_e32    %[m0], %[m0], %[f0]\n\t"
        "v_add_co_ci_u32_e64 %[m1], null,  0, %[m1], %[s_sub]\n\t"
        "v_sub_co_u32        %[t0], vcc, %[t0], %[m0]\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_sub_co_ci_u32_e32 %[t1], vcc, %[t1], %[m1], vcc\n\t"
        "s_cmp_lg_u64        vcc, 0\n\t"
        "s_cbranch_scc1      .Lss_fold_%=\n\t"
        ".Lss_after_fold_%=:\n\t"
        "v_cmp_eq_u32_e32    vcc, -1, %[t7]\n\t"
        "s_cbranch_vccnz     .Lss_norm_%=\n\t"
        "s_branch            .Lss_done_%=\n\t"
        ".Lss_fold_%=:\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_sub_co_ci_u32_e64 %[t2], vcc, %[t2], 0, vcc\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_sub_co_ci_u32_e64 %[t3], vcc, %[t3], 0, vcc\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_sub_co_ci_u32_e64 %[t4], vcc, %[t4], 0, vcc\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_sub_co_ci_u32_e64 %[t5], vcc, %[t5], 0, vcc\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_sub_co_ci_u32_e64 %[t6], vcc, %[t6], 0, vcc\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_sub_co_ci_u32_e64 %[t7], vcc, %[t7], 0, vcc\n\t"
        "s_cmp_lg_u64        vcc, 0\n\t"
        "s_cbranch_scc0      .Lss_after_fold_%=\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_cndmask_b32_e64   %[m0], 0, %[k977], vcc\n\t"
        "v_cndmask_b32_e64   %[m1], 0, 1,       vcc\n\t"
        "v_sub_co_u32        %[t0], vcc, %[t0], %[m0]\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_sub_co_ci_u32_e32 %[t1], vcc, %[t1], %[m1], vcc\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_sub_co_ci_u32_e64 %[t2], vcc, %[t2], 0, vcc\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_sub_co_ci_u32_e64 %[t3], vcc, %[t3], 0, vcc\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_sub_co_ci_u32_e64 %[t4], vcc, %[t4], 0, vcc\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_sub_co_ci_u32_e64 %[t5], vcc, %[t5], 0, vcc\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_sub_co_ci_u32_e64 %[t6], vcc, %[t6], 0, vcc\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_sub_co_ci_u32_e64 %[t7], vcc, %[t7], 0, vcc\n\t"
        "s_branch            .Lss_after_fold_%=\n\t"
        ".Lss_norm_%=:\n\t"
        "s_and_saveexec_b64  %[s_save], vcc\n\t"
        "v_and_b32_e32       %[m0], %[t2], %[t3]\n\t"
        "v_and_b32_e32       %[m1], %[t4], %[t5]\n\t"
        "v_and_b32_e32       %[m0], %[m0], %[t6]\n\t"
        "v_and_b32_e32       %[m0], %[m0], %[m1]\n\t"
        "v_cmp_eq_u32_e32    vcc, -1, %[m0]\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_cndmask_b32_e64   %[m0], 0, %[k977], vcc\n\t"
        "v_cndmask_b32_e64   %[m1], 0, 1,       vcc\n\t"
        "v_add_co_u32        %[m0], vcc, %[t0], %[m0]\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_add_co_ci_u32_e32 %[m1], vcc, %[t1], %[m1], vcc\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_cndmask_b32_e32   %[t0], %[t0], %[m0], vcc\n\t"
        "v_cndmask_b32_e32   %[t1], %[t1], %[m1], vcc\n\t"
        "v_cndmask_b32_e64   %[t2], %[t2], 0,     vcc\n\t"
        "v_cndmask_b32_e64   %[t3], %[t3], 0,     vcc\n\t"
        "v_cndmask_b32_e64   %[t4], %[t4], 0,     vcc\n\t"
        "v_cndmask_b32_e64   %[t5], %[t5], 0,     vcc\n\t"
        "v_cndmask_b32_e64   %[t6], %[t6], 0,     vcc\n\t"
        "v_cndmask_b32_e64   %[t7], %[t7], 0,     vcc\n\t"
        "s_wait_alu          depctr_sa_sdst(0)\n\t"
        "s_or_b64            exec, exec, %[s_save]\n\t"
        ".Lss_done_%=:"
        : [t0] "=&v"(t0), [t1] "=&v"(t1), [t2] "=&v"(t2), [t3] "=&v"(t3),
          [t4] "=&v"(t4), [t5] "=&v"(t5), [t6] "=&v"(t6), [t7] "=&v"(t7),
          [m0] "=&v"(m0), [m1] "=&v"(m1), [f0] "=&v"(f0),
          [s_sub] "=&s"(s_sub), [s_save] "=&s"(s_save)
        : [a0] "v"(a.d[0]), [a1] "v"(a.d[1]), [a2] "v"(a.d[2]), [a3] "v"(a.d[3]),
          [a4] "v"(a.d[4]), [a5] "v"(a.d[5]), [a6] "v"(a.d[6]), [a7] "v"(a.d[7]),
          [b0] "v"(b.d[0]), [b1] "v"(b.d[1]), [b2] "v"(b.d[2]), [b3] "v"(b.d[3]),
          [b4] "v"(b.d[4]), [b5] "v"(b.d[5]), [b6] "v"(b.d[6]), [b7] "v"(b.d[7]),
          [c0] "v"(c.d[0]), [c1] "v"(c.d[1]), [c2] "v"(c.d[2]), [c3] "v"(c.d[3]),
          [c4] "v"(c.d[4]), [c5] "v"(c.d[5]), [c6] "v"(c.d[6]), [c7] "v"(c.d[7]),
          [k977] "s"(k977)
        : "vcc", "scc"
    );

    Fe256 r = { { t0, t1, t2, t3, t4, t5, t6, t7 } };
    return r;
}

/* Fused Wave64 add + normalize + conditional negate:
 *   fe_cneg(fe_norm(fe_add(a, b)), do_neg != 0u)
 * Eliminates fe_is_zero, redundant exec save/restores, and uses 4-byte v_cndmask_b32_e32! */
KNG_RDNA4_W64_INLINE Fe256 kng_fe_add_cneg_w64_asm(Fe256 a, Fe256 b, uint32_t do_neg) {
    uint32_t s0, s1, s2, s3, s4, s5, s6, s7;
    uint32_t m0, m1;
    uint64_t s_save;
    uint32_t k977 = 977u;
    uint32_t p0   = 0xFFFFFC2Fu;

    __asm__ (
        "v_add_co_u32        %[s0], vcc, %[a0], %[b0]\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_add_co_ci_u32_e32 %[s1], vcc, %[a1], %[b1], vcc\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_add_co_ci_u32_e32 %[s2], vcc, %[a2], %[b2], vcc\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_add_co_ci_u32_e32 %[s3], vcc, %[a3], %[b3], vcc\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_add_co_ci_u32_e32 %[s4], vcc, %[a4], %[b4], vcc\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_add_co_ci_u32_e32 %[s5], vcc, %[a5], %[b5], vcc\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_add_co_ci_u32_e32 %[s6], vcc, %[a6], %[b6], vcc\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_add_co_ci_u32_e32 %[s7], vcc, %[a7], %[b7], vcc\n\t"
        "s_wait_alu          depctr_sa_sdst(0) & depctr_va_vcc(0)\n\t"
        "v_cndmask_b32_e64   %[m0], 0, %[k977], vcc\n\t"
        "v_cndmask_b32_e64   %[m1], 0, 1,       vcc\n\t"
        "v_add_co_u32        %[s0], vcc, %[s0], %[m0]\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_add_co_ci_u32_e32 %[s1], vcc, %[s1], %[m1], vcc\n\t"
        "s_cmp_lg_u64        vcc, 0\n\t"
        "s_cbranch_scc1      .Lac_fold_%=\n\t"
        ".Lac_after_fold_%=:\n\t"
        "v_cmp_eq_u32_e32    vcc, -1, %[s7]\n\t"
        "s_cbranch_vccnz     .Lac_norm_s_%=\n\t"
        ".Lac_after_norm_%=:\n\t"
        /* p - s == ~(s + (1<<32 - 977)) = (p - s_low64) concatenated with ~s[2..7] whenever p0 >= s0 (or p1 - s1 - br >= 0 => no borrow into limb 2)!
         * Only the rare case s[0..1] > (0xFFFFFC2F, 0xFFFFFFFE) borrows into limbs 2..7 (~2^-32). */
        "v_sub_co_u32        %[m0], vcc, %[p0], %[s0]\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_sub_co_ci_u32_e32 %[m1], vcc, -2,    %[s1], vcc\n\t"
        "s_cbranch_vccnz     .Lac_rare_b_%=\n\t"
        "v_cmp_ne_u32_e32    vcc, 0, %[do_neg]\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_cndmask_b32_e32   %[s0], %[s0], %[m0], vcc\n\t"
        "v_cndmask_b32_e32   %[s1], %[s1], %[m1], vcc\n\t"
        "v_cndmask_b32_e64   %[m0], 0, -1, vcc\n\t"
        "v_xor_b32_e32       %[s2], %[m0], %[s2]\n\t"
        "v_xor_b32_e32       %[s3], %[m0], %[s3]\n\t"
        "v_xor_b32_e32       %[s4], %[m0], %[s4]\n\t"
        "v_xor_b32_e32       %[s5], %[m0], %[s5]\n\t"
        "v_xor_b32_e32       %[s6], %[m0], %[s6]\n\t"
        "v_xor_b32_e32       %[s7], %[m0], %[s7]\n\t"
        ".Lac_rare_b_done_%=:\n\t"
        ".Lac_zero_chk_%=:\n\t"
        "v_cmp_eq_u32_e32    vcc, %[p0], %[s0]\n\t"
        "s_cbranch_vccnz     .Lac_zero_fix_%=\n\t"
        "s_branch            .Lac_done_%=\n\t"
        ".Lac_rare_b_%=:\n\t"
        "v_cmp_ne_u32_e32    vcc, 0, %[do_neg]\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "s_and_saveexec_b64  %[s_save], vcc\n\t"
        "s_cbranch_execz     .Lac_rare_b_exit_%=\n\t"
        "v_sub_co_u32        %[s0], vcc, %[p0], %[s0]\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_sub_co_ci_u32_e32 %[s1], vcc, -2,    %[s1], vcc\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_sub_co_ci_u32_e32 %[s2], vcc, -1,    %[s2], vcc\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_sub_co_ci_u32_e32 %[s3], vcc, -1,    %[s3], vcc\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_sub_co_ci_u32_e32 %[s4], vcc, -1,    %[s4], vcc\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_sub_co_ci_u32_e32 %[s5], vcc, -1,    %[s5], vcc\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_sub_co_ci_u32_e32 %[s6], vcc, -1,    %[s6], vcc\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_sub_co_ci_u32_e32 %[s7], vcc, -1,    %[s7], vcc\n\t"
        ".Lac_rare_b_exit_%=:\n\t"
        "s_wait_alu          depctr_sa_sdst(0)\n\t"
        "s_or_b64            exec, exec, %[s_save]\n\t"
        "s_branch            .Lac_rare_b_done_%=\n\t"
        ".Lac_fold_%=:\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_add_co_ci_u32_e32 %[s2], vcc, 0, %[s2], vcc\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_add_co_ci_u32_e32 %[s3], vcc, 0, %[s3], vcc\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_add_co_ci_u32_e32 %[s4], vcc, 0, %[s4], vcc\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_add_co_ci_u32_e32 %[s5], vcc, 0, %[s5], vcc\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_add_co_ci_u32_e32 %[s6], vcc, 0, %[s6], vcc\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_add_co_ci_u32_e32 %[s7], vcc, 0, %[s7], vcc\n\t"
        "s_cmp_lg_u64        vcc, 0\n\t"
        "s_cbranch_scc0      .Lac_after_fold_%=\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_cndmask_b32_e64   %[m0], 0, %[k977], vcc\n\t"
        "v_cndmask_b32_e64   %[m1], 0, 1,       vcc\n\t"
        "v_add_co_u32        %[s0], vcc, %[s0], %[m0]\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_add_co_ci_u32_e32 %[s1], vcc, %[s1], %[m1], vcc\n\t"
        "s_branch            .Lac_after_fold_%=\n\t"
        ".Lac_norm_s_%=:\n\t"
        "s_and_saveexec_b64  %[s_save], vcc\n\t"
        "v_and_b32_e32       %[m0], %[s2], %[s3]\n\t"
        "v_and_b32_e32       %[m1], %[s4], %[s5]\n\t"
        "v_and_b32_e32       %[m0], %[m0], %[s6]\n\t"
        "v_and_b32_e32       %[m0], %[m0], %[m1]\n\t"
        "v_cmp_eq_u32_e32    vcc, -1, %[m0]\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_cndmask_b32_e64   %[m0], 0, %[k977], vcc\n\t"
        "v_cndmask_b32_e64   %[m1], 0, 1,       vcc\n\t"
        "v_add_co_u32        %[m0], vcc, %[s0], %[m0]\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_add_co_ci_u32_e32 %[m1], vcc, %[s1], %[m1], vcc\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_cndmask_b32_e32   %[s0], %[s0], %[m0], vcc\n\t"
        "v_cndmask_b32_e32   %[s1], %[s1], %[m1], vcc\n\t"
        "v_cndmask_b32_e64   %[s2], %[s2], 0,     vcc\n\t"
        "v_cndmask_b32_e64   %[s3], %[s3], 0,     vcc\n\t"
        "v_cndmask_b32_e64   %[s4], %[s4], 0,     vcc\n\t"
        "v_cndmask_b32_e64   %[s5], %[s5], 0,     vcc\n\t"
        "v_cndmask_b32_e64   %[s6], %[s6], 0,     vcc\n\t"
        "v_cndmask_b32_e64   %[s7], %[s7], 0,     vcc\n\t"
        "s_wait_alu          depctr_sa_sdst(0)\n\t"
        "s_or_b64            exec, exec, %[s_save]\n\t"
        "s_branch            .Lac_after_norm_%=\n\t"
        ".Lac_zero_fix_%=:\n\t"
        "v_and_b32_e32       %[m0], %[s2], %[s3]\n\t"
        "v_and_b32_e32       %[m1], %[s4], %[s5]\n\t"
        "v_and_b32_e32       %[m0], %[m0], %[s6]\n\t"
        "v_and_b32_e32       %[m1], %[m1], %[s7]\n\t"
        "v_and_b32_e32       %[m0], %[m0], %[m1]\n\t"
        "v_xor_b32_e32       %[m1], -2, %[s1]\n\t"
        "v_not_b32_e32       %[m0], %[m0]\n\t"
        "v_or_b32_e32        %[m0], %[m0], %[m1]\n\t"
        "v_xor_b32_e32       %[m1], %[p0], %[s0]\n\t"
        "v_or_b32_e32        %[m0], %[m0], %[m1]\n\t"
        "v_cmp_eq_u32_e32    vcc, 0, %[m0]\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_cndmask_b32_e64   %[s0], %[s0], 0, vcc\n\t"
        "v_cndmask_b32_e64   %[s1], %[s1], 0, vcc\n\t"
        "v_cndmask_b32_e64   %[s2], %[s2], 0, vcc\n\t"
        "v_cndmask_b32_e64   %[s3], %[s3], 0, vcc\n\t"
        "v_cndmask_b32_e64   %[s4], %[s4], 0, vcc\n\t"
        "v_cndmask_b32_e64   %[s5], %[s5], 0, vcc\n\t"
        "v_cndmask_b32_e64   %[s6], %[s6], 0, vcc\n\t"
        "v_cndmask_b32_e64   %[s7], %[s7], 0, vcc\n\t"
        ".Lac_done_%=:"
        : [s0] "=&v"(s0), [s1] "=&v"(s1), [s2] "=&v"(s2), [s3] "=&v"(s3),
          [s4] "=&v"(s4), [s5] "=&v"(s5), [s6] "=&v"(s6), [s7] "=&v"(s7),
          [m0] "=&v"(m0), [m1] "=&v"(m1), [s_save] "=&s"(s_save)
        : [a0] "v"(a.d[0]), [a1] "v"(a.d[1]), [a2] "v"(a.d[2]), [a3] "v"(a.d[3]),
          [a4] "v"(a.d[4]), [a5] "v"(a.d[5]), [a6] "v"(a.d[6]), [a7] "v"(a.d[7]),
          [b0] "v"(b.d[0]), [b1] "v"(b.d[1]), [b2] "v"(b.d[2]), [b3] "v"(b.d[3]),
          [b4] "v"(b.d[4]), [b5] "v"(b.d[5]), [b6] "v"(b.d[6]), [b7] "v"(b.d[7]),
          [do_neg] "v"(do_neg), [k977] "s"(k977), [p0] "s"(p0)
        : "vcc", "scc"
    );

    Fe256 r = { { s0, s1, s2, s3, s4, s5, s6, s7 } };
    return r;
}

/* Tree-reduced Wave64 20-mul Limb-7 MSB oracle using v_mul_lo_u32 + v_mul_hi_u32 + v_add3_u32
 * Zero carry chains, zero s_wait_alu, balanced 3-to-1 reduction tree! */
#define KNG_LIMB7_ORACLE_W64_ASM_STR(K977_OP)       \
    "v_mul_lo_u32 %[t0], %[a0], %[b7]\n\t"          \
    "v_mul_lo_u32 %[t1], %[a1], %[b6]\n\t"          \
    "v_mul_lo_u32 %[t2], %[a2], %[b5]\n\t"          \
    "v_mul_lo_u32 %[t3], %[a3], %[b4]\n\t"          \
    "v_add3_u32   %[s0], %[t0], %[t1], %[t2]\n\t"   \
    "v_mul_lo_u32 %[t0], %[a4], %[b3]\n\t"          \
    "v_mul_lo_u32 %[t1], %[a5], %[b2]\n\t"          \
    "v_mul_lo_u32 %[t2], %[a6], %[b1]\n\t"          \
    "v_add3_u32   %[s1], %[t3], %[t0], %[t1]\n\t"   \
    "v_mul_lo_u32 %[t0], %[a7], %[b0]\n\t"          \
    "v_mul_hi_u32 %[t1], %[a0], %[b6]\n\t"          \
    "v_mul_hi_u32 %[t3], %[a1], %[b5]\n\t"          \
    "v_add3_u32   %[s2], %[t2], %[t0], %[t1]\n\t"   \
    "v_mul_hi_u32 %[t0], %[a2], %[b4]\n\t"          \
    "v_mul_hi_u32 %[t1], %[a3], %[b3]\n\t"          \
    "v_mul_hi_u32 %[t2], %[a4], %[b2]\n\t"          \
    "v_add3_u32   %[s3], %[t3], %[t0], %[t1]\n\t"   \
    "v_mul_hi_u32 %[t0], %[a5], %[b1]\n\t"          \
    "v_mul_hi_u32 %[t1], %[a6], %[b0]\n\t"          \
    "v_mul_hi_u32 %[t3], %[a6], %[b7]\n\t"          \
    "v_add3_u32   %[t2], %[t2], %[t0], %[t1]\n\t"   \
    "v_mul_hi_u32 %[t0], %[a7], %[b6]\n\t"          \
    "v_mul_lo_u32 %[t1], " K977_OP ", %[p77_hi]\n\t" \
    "v_add3_u32   %[s0], %[s0], %[t3], %[t0]\n\t"   \
    "v_mul_hi_u32 %[t0], " K977_OP ", %[p77_lo]\n\t" \
    "v_add3_u32   %[s1], %[s1], %[t2], %[jy7]\n\t"  \
    "v_add3_u32   %[s2], %[s2], %[p77_lo], %[t1]\n\t" \
    "v_add3_u32   %[s3], %[s3], %[s0], %[t0]\n\t"   \
    "v_add3_u32   %[w7], %[s1], %[s2], %[s3]"

KNG_RDNA4_W64_INLINE uint32_t kng_limb7_oracle_w64_asm_sk(Fe256 a, Fe256 b, uint32_t jy7, uint32_t s_k977) {
    uint64_t p77 = (uint64_t)a.d[7] * (uint64_t)b.d[7];
    uint32_t p77_lo = (uint32_t)p77;
    uint32_t p77_hi = (uint32_t)(p77 >> 32u);
    uint32_t t0, t1, t2, t3, s0, s1, s2, s3, w7;

    __asm__ (
        KNG_LIMB7_ORACLE_W64_ASM_STR("%[k977]")
        : [t0] "=&v"(t0), [t1] "=&v"(t1), [t2] "=&v"(t2), [t3] "=&v"(t3),
          [s0] "=&v"(s0), [s1] "=&v"(s1), [s2] "=&v"(s2), [s3] "=&v"(s3),
          [w7] "=&v"(w7)
        : [a0] "v"(a.d[0]), [a1] "v"(a.d[1]), [a2] "v"(a.d[2]), [a3] "v"(a.d[3]),
          [a4] "v"(a.d[4]), [a5] "v"(a.d[5]), [a6] "v"(a.d[6]), [a7] "v"(a.d[7]),
          [b0] "v"(b.d[0]), [b1] "v"(b.d[1]), [b2] "v"(b.d[2]), [b3] "v"(b.d[3]),
          [b4] "v"(b.d[4]), [b5] "v"(b.d[5]), [b6] "v"(b.d[6]), [b7] "v"(b.d[7]),
          [jy7] "v"(jy7), [p77_lo] "v"(p77_lo), [p77_hi] "v"(p77_hi),
          [k977] "s"(s_k977)
    );

    return w7;
}

KNG_RDNA4_W64_INLINE uint32_t kng_limb7_oracle_w64_asm(Fe256 a, Fe256 b, uint32_t jy7) {
    uint64_t p77 = (uint64_t)a.d[7] * (uint64_t)b.d[7];
    uint32_t p77_lo = (uint32_t)p77;
    uint32_t p77_hi = (uint32_t)(p77 >> 32u);
    uint32_t t0, t1, t2, t3, s0, s1, s2, s3, w7;

    __asm__ (
        KNG_LIMB7_ORACLE_W64_ASM_STR("0x3d1")
        : [t0] "=&v"(t0), [t1] "=&v"(t1), [t2] "=&v"(t2), [t3] "=&v"(t3),
          [s0] "=&v"(s0), [s1] "=&v"(s1), [s2] "=&v"(s2), [s3] "=&v"(s3),
          [w7] "=&v"(w7)
        : [a0] "v"(a.d[0]), [a1] "v"(a.d[1]), [a2] "v"(a.d[2]), [a3] "v"(a.d[3]),
          [a4] "v"(a.d[4]), [a5] "v"(a.d[5]), [a6] "v"(a.d[6]), [a7] "v"(a.d[7]),
          [b0] "v"(b.d[0]), [b1] "v"(b.d[1]), [b2] "v"(b.d[2]), [b3] "v"(b.d[3]),
          [b4] "v"(b.d[4]), [b5] "v"(b.d[5]), [b6] "v"(b.d[6]), [b7] "v"(b.d[7]),
          [jy7] "v"(jy7), [p77_lo] "v"(p77_lo), [p77_hi] "v"(p77_hi)
    );

    return w7;
}

/* Wave64 ASM 128-bit signed delta step update with 99.999998% cold negate ripple */
typedef uint32_t kng_w64_u32x4_t __attribute__((ext_vector_type(4), aligned(16)));

KNG_RDNA4_W64_INLINE kng_w64_u32x4_t kng_dl_step_update_w64_asm(
    kng_w64_u32x4_t old_dl, kng_w64_u32x4_t jm_jt, uint32_t raw_neg
) {
    uint32_t d0 = old_dl[0], d1 = old_dl[1], d2 = old_dl[2], d3 = old_dl[3];
    uint32_t nm;
    __asm__ (
        "v_sub_nc_u32_e32    %[nm], 0, %[rn]\n\t"
        "v_add_co_u32        %[d0], vcc, %[d0], %[j0]\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_add_co_ci_u32_e32 %[d1], vcc, %[d1], %[j1], vcc\n\t"
        "v_xor_b32_e32       %[d0], %[nm], %[d0]\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_add_co_ci_u32_e32 %[d2], vcc, %[d2], %[j2], vcc\n\t"
        "v_xor_b32_e32       %[d1], %[nm], %[d1]\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_add_co_ci_u32_e64 %[d3], null, %[d3], %[j3], vcc\n\t"
        "v_xor_b32_e32       %[d2], %[nm], %[d2]\n\t"
        "v_add_co_u32        %[d0], vcc, %[d0], %[rn]\n\t"
        "v_xor_b32_e32       %[d3], %[nm], %[d3]\n\t"
        "s_cmp_lg_u64        vcc, 0\n\t"
        "s_cbranch_scc0      .Ldl_done_%=\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_add_co_ci_u32_e32 %[d1], vcc, 0, %[d1], vcc\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_add_co_ci_u32_e32 %[d2], vcc, 0, %[d2], vcc\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_add_co_ci_u32_e64 %[d3], null, 0, %[d3], vcc\n\t"
        ".Ldl_done_%=:"
        : [d0] "+v"(d0), [d1] "+v"(d1), [d2] "+v"(d2), [d3] "+v"(d3), [nm] "=&v"(nm)
        : [j0] "v"(jm_jt[0]), [j1] "v"(jm_jt[1]), [j2] "v"(jm_jt[2]), [j3] "v"(jm_jt[3]),
          [rn] "v"(raw_neg)
        : "vcc", "scc"
    );
    kng_w64_u32x4_t out = { d0, d1, d2, d3 };
    return out;
}

/* ==================== Single-Block Inline Wave64 Pure-ASM Comba ==================== */

KNG_RDNA4_W64_INLINE void kng_comba_col1_1c(
    uint32_t x0, uint32_t y0, uint64_t *acc_p, uint32_t *z_out
) {
    uint64_t acc = *acc_p;
    uint32_t c2;
    uint64_t s0;
    __asm__ (
        "v_mad_co_u64_u32  %[acc], %[s0], %[x0], %[y0], %[acc]\n\t"
        "s_wait_alu        depctr_va_sdst(0)\n\t"
        "v_cndmask_b32_e64 %[c2], 0, 1, %[s0]"
        : [acc] "+v"(acc), [c2] "=&v"(c2), [s0] "=&s"(s0)
        : [x0] "v"(x0), [y0] "v"(y0)
    );
    *z_out = (uint32_t)acc;
    *acc_p = ((uint64_t)c2 << 32u) | (acc >> 32u);
}

KNG_RDNA4_W64_INLINE void kng_comba_col2_1c(
    uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1,
    uint64_t *acc_p, uint32_t *z_out
) {
    uint64_t acc = *acc_p;
    uint32_t c2;
    uint64_t s0;
    __asm__ (
        "v_mad_co_u64_u32  %[acc], null,  %[x0], %[y0], %[acc]\n\t"
        "v_mad_co_u64_u32  %[acc], %[s0], %[x1], %[y1], %[acc]\n\t"
        "s_wait_alu        depctr_va_sdst(0)\n\t"
        "v_cndmask_b32_e64 %[c2], 0, 1, %[s0]"
        : [acc] "+v"(acc), [c2] "=v"(c2), [s0] "=&s"(s0)
        : [x0] "v"(x0), [y0] "v"(y0), [x1] "v"(x1), [y1] "v"(y1)
    );
    *z_out = (uint32_t)acc;
    *acc_p = ((uint64_t)c2 << 32u) | (acc >> 32u);
}

KNG_RDNA4_W64_INLINE void kng_comba_col2(
    uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1,
    uint64_t *acc_p, uint32_t *z_out
) {
    uint64_t acc = *acc_p;
    uint32_t c2;
    uint64_t s0, s1;
    __asm__ (
        "v_mad_co_u64_u32    %[acc], %[s0], %[x0], %[y0], %[acc]\n\t"
        "v_mad_co_u64_u32    %[acc], %[s1], %[x1], %[y1], %[acc]\n\t"
        "s_wait_alu          depctr_va_sdst(0)\n\t"
        "v_cndmask_b32_e64   %[c2], 0, 1, %[s0]\n\t"
        "v_add_co_ci_u32_e64 %[c2], null, 0, %[c2], %[s1]"
        : [acc] "+v"(acc), [c2] "=v"(c2), [s0] "=&s"(s0), [s1] "=&s"(s1)
        : [x0] "v"(x0), [y0] "v"(y0), [x1] "v"(x1), [y1] "v"(y1)
    );
    *z_out = (uint32_t)acc;
    *acc_p = ((uint64_t)c2 << 32u) | (acc >> 32u);
}

/* 2 carries (s0,s1) with proven c_out <= 1 (s0+s1 == s0|s1) -> 1 VALU op! */
KNG_RDNA4_W64_INLINE void kng_comba_col2_or(
    uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1,
    uint64_t *acc_p, uint32_t *z_out
) {
    uint64_t acc = *acc_p;
    uint32_t c2;
    uint64_t s0, s1;
    __asm__ (
        "v_mad_co_u64_u32    %[acc], %[s0], %[x0], %[y0], %[acc]\n\t"
        "v_mad_co_u64_u32    %[acc], %[s1], %[x1], %[y1], %[acc]\n\t"
        "s_wait_alu          depctr_va_sdst(0)\n\t"
        "s_or_b64            %[s0], %[s0], %[s1]\n\t"
        "s_wait_alu          depctr_sa_sdst(0)\n\t"
        "v_cndmask_b32_e64   %[c2], 0, 1, %[s0]"
        : [acc] "+v"(acc), [c2] "=v"(c2), [s0] "=&s"(s0), [s1] "=&s"(s1)
        : [x0] "v"(x0), [y0] "v"(y0), [x1] "v"(x1), [y1] "v"(y1)
        : "scc"
    );
    *z_out = (uint32_t)acc;
    *acc_p = ((uint64_t)c2 << 32u) | (acc >> 32u);
}

/* 3 terms with proven first-MAD carry s0 == 0 (c_in <= 2^33 - 2): 0 SALU, 1 wait, 2 VALU ops! */
KNG_RDNA4_W64_INLINE void kng_comba_col3_2c(
    uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1, uint32_t x2, uint32_t y2,
    uint64_t *acc_p, uint32_t *z_out
) {
    uint64_t acc = *acc_p;
    uint32_t c2;
    uint64_t s0, s1;
    __asm__ (
        "v_mad_co_u64_u32    %[acc], null,  %[x0], %[y0], %[acc]\n\t"
        "v_mad_co_u64_u32    %[acc], %[s0], %[x1], %[y1], %[acc]\n\t"
        "v_mad_co_u64_u32    %[acc], %[s1], %[x2], %[y2], %[acc]\n\t"
        "s_wait_alu          depctr_va_sdst(0)\n\t"
        "v_cndmask_b32_e64   %[c2], 0, 1, %[s0]\n\t"
        "v_add_co_ci_u32_e64 %[c2], null, 0, %[c2], %[s1]"
        : [acc] "+v"(acc), [c2] "=v"(c2), [s0] "=&s"(s0), [s1] "=&s"(s1)
        : [x0] "v"(x0), [y0] "v"(y0), [x1] "v"(x1), [y1] "v"(y1), [x2] "v"(x2), [y2] "v"(y2)
    );
    *z_out = (uint32_t)acc;
    *acc_p = ((uint64_t)c2 << 32u) | (acc >> 32u);
}

/* 3 carries (s0..s2) -> 1 FA in SALU (b1,b0) -> 2 VALU ops instead of 3! */
KNG_RDNA4_W64_INLINE void kng_comba_col3(
    uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1, uint32_t x2, uint32_t y2,
    uint64_t *acc_p, uint32_t *z_out
) {
    uint64_t acc = *acc_p;
    uint32_t c2;
    uint64_t s0, s1, s2, st;
    __asm__ (
        "v_mad_co_u64_u32    %[acc], %[s0], %[x0], %[y0], %[acc]\n\t"
        "v_mad_co_u64_u32    %[acc], %[s1], %[x1], %[y1], %[acc]\n\t"
        "v_mad_co_u64_u32    %[acc], %[s2], %[x2], %[y2], %[acc]\n\t"
        "s_wait_alu          depctr_va_sdst(0)\n\t"
        "s_xor_b64           %[st], %[s0], %[s1]\n\t"
        "s_and_b64           %[s0], %[s0], %[s1]\n\t"
        "s_xor_b64           %[s1], %[st], %[s2]\n\t" /* s1=b0 (wt 1) */
        "s_and_b64           %[s2], %[st], %[s2]\n\t"
        "s_or_b64            %[s0], %[s0], %[s2]\n\t" /* s0=b1 (wt 2) */
        "s_wait_alu          depctr_sa_sdst(0)\n\t"
        "v_cndmask_b32_e64   %[c2], 0, 2, %[s0]\n\t"
        "v_add_co_ci_u32_e64 %[c2], null, 0, %[c2], %[s1]"
        : [acc] "+v"(acc), [c2] "=v"(c2),
          [s0] "=&s"(s0), [s1] "=&s"(s1), [s2] "=&s"(s2), [st] "=&s"(st)
        : [x0] "v"(x0), [y0] "v"(y0), [x1] "v"(x1), [y1] "v"(y1), [x2] "v"(x2), [y2] "v"(y2)
        : "scc"
    );
    *z_out = (uint32_t)acc;
    *acc_p = ((uint64_t)c2 << 32u) | (acc >> 32u);
}

/* 4 carries (s0..s3) -> 1 FA(s0,s1,s2)->(g0,p0) + s3 -> 3 VALU ops instead of 4 (0 extra VGPR)! */
KNG_RDNA4_W64_INLINE void kng_comba_col4(
    uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1,
    uint32_t x2, uint32_t y2, uint32_t x3, uint32_t y3,
    uint64_t *acc_p, uint32_t *z_out
) {
    uint64_t acc = *acc_p;
    uint32_t c2;
    uint64_t s0, s1, s2, s3, st;
    __asm__ (
        "v_mad_co_u64_u32    %[acc], %[s0], %[x0], %[y0], %[acc]\n\t"
        "v_mad_co_u64_u32    %[acc], %[s1], %[x1], %[y1], %[acc]\n\t"
        "v_mad_co_u64_u32    %[acc], %[s2], %[x2], %[y2], %[acc]\n\t"
        "v_mad_co_u64_u32    %[acc], %[s3], %[x3], %[y3], %[acc]\n\t"
        "s_wait_alu          depctr_va_sdst(0)\n\t"
        "s_xor_b64           %[st], %[s0], %[s1]\n\t"
        "s_and_b64           %[s0], %[s0], %[s1]\n\t"
        "s_xor_b64           %[s1], %[s2], %[s3]\n\t"
        "s_and_b64           %[s2], %[s2], %[s3]\n\t"
        "s_or_b64            %[s0], %[s0], %[s2]\n\t"
        "s_xor_b64           %[s3], %[st], %[s1]\n\t" /* s3=b0 (c_out<=3 -> b2==0) */
        "s_and_b64           %[st], %[st], %[s1]\n\t"
        "s_or_b64            %[s0], %[s0], %[st]\n\t" /* s0=b1 */
        "s_wait_alu          depctr_sa_sdst(0)\n\t"
        "v_cndmask_b32_e64   %[c2], 0, 2, %[s0]\n\t"
        "v_add_co_ci_u32_e64 %[c2], null, 0, %[c2], %[s3]"
        : [acc] "+v"(acc), [c2] "=v"(c2),
          [s0] "=&s"(s0), [s1] "=&s"(s1), [s2] "=&s"(s2), [s3] "=&s"(s3), [st] "=&s"(st)
        : [x0] "v"(x0), [y0] "v"(y0), [x1] "v"(x1), [y1] "v"(y1),
          [x2] "v"(x2), [y2] "v"(y2), [x3] "v"(x3), [y3] "v"(y3)
        : "scc"
    );
    *z_out = (uint32_t)acc;
    *acc_p = ((uint64_t)c2 << 32u) | (acc >> 32u);
}

/* 5 carries (s0..s4) -> 2 FA + 1 HA in SALU -> (b2,b1,b0) -> 3 VALU ops instead of 5! */
KNG_RDNA4_W64_INLINE void kng_comba_col5(
    uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1, uint32_t x2, uint32_t y2,
    uint32_t x3, uint32_t y3, uint32_t x4, uint32_t y4,
    uint64_t *acc_p, uint32_t *z_out
) {
    uint64_t acc = *acc_p;
    uint32_t c2, ct;
    uint64_t s0, s1, s2, s3, s4, st;
    __asm__ (
        "v_mad_co_u64_u32    %[acc], %[s0], %[x0], %[y0], %[acc]\n\t"
        "v_mad_co_u64_u32    %[acc], %[s1], %[x1], %[y1], %[acc]\n\t"
        "v_mad_co_u64_u32    %[acc], %[s2], %[x2], %[y2], %[acc]\n\t"
        "v_mad_co_u64_u32    %[acc], %[s3], %[x3], %[y3], %[acc]\n\t"
        "v_mad_co_u64_u32    %[acc], %[s4], %[x4], %[y4], %[acc]\n\t"
        "s_wait_alu          depctr_va_sdst(0)\n\t"
        "s_xor_b64           %[st], %[s0], %[s1]\n\t"
        "s_and_b64           %[s0], %[s0], %[s1]\n\t"
        "s_xor_b64           %[s1], %[st], %[s2]\n\t"
        "s_and_b64           %[s2], %[st], %[s2]\n\t"
        "s_or_b64            %[s0], %[s0], %[s2]\n\t" /* s0=g0, s1=p0 */
        "s_xor_b64           %[st], %[s1], %[s3]\n\t"
        "s_and_b64           %[s2], %[s1], %[s3]\n\t"
        "s_xor_b64           %[s1], %[st], %[s4]\n\t" /* s1=b0 */
        "s_and_b64           %[s4], %[st], %[s4]\n\t"
        "s_or_b64            %[s2], %[s2], %[s4]\n\t" /* s2=g1 */
        "s_and_b64           %[s3], %[s0], %[s2]\n\t" /* s3=b2 */
        "s_xor_b64           %[s0], %[s0], %[s2]\n\t" /* s0=b1 */
        "s_wait_alu          depctr_sa_sdst(0)\n\t"
        "v_cndmask_b32_e64   %[c2], 0, 4, %[s3]\n\t"
        "v_cndmask_b32_e64   %[ct], 0, 2, %[s0]\n\t"
        "v_add_co_ci_u32_e64 %[c2], null, %[c2], %[ct], %[s1]"
        : [acc] "+v"(acc), [c2] "=v"(c2), [ct] "=v"(ct),
          [s0] "=&s"(s0), [s1] "=&s"(s1), [s2] "=&s"(s2), [s3] "=&s"(s3),
          [s4] "=&s"(s4), [st] "=&s"(st)
        : [x0] "v"(x0), [y0] "v"(y0), [x1] "v"(x1), [y1] "v"(y1), [x2] "v"(x2), [y2] "v"(y2),
          [x3] "v"(x3), [y3] "v"(y3), [x4] "v"(x4), [y4] "v"(y4)
        : "scc"
    );
    *z_out = (uint32_t)acc;
    *acc_p = ((uint64_t)c2 << 32u) | (acc >> 32u);
}

/* 6 carries (s0..s4, vcc) -> 3 FA + 1 HA in SALU -> (b2,b1,b0) -> 3 VALU ops instead of 6! */
KNG_RDNA4_W64_INLINE void kng_comba_col6(
    uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1, uint32_t x2, uint32_t y2,
    uint32_t x3, uint32_t y3, uint32_t x4, uint32_t y4, uint32_t x5, uint32_t y5,
    uint64_t *acc_p, uint32_t *z_out
) {
    uint64_t acc = *acc_p;
    uint32_t c2, ct;
    uint64_t s0, s1, s2, s3, s4, st;
    __asm__ (
        "v_mad_co_u64_u32    %[acc], %[s0], %[x0], %[y0], %[acc]\n\t"
        "v_mad_co_u64_u32    %[acc], %[s1], %[x1], %[y1], %[acc]\n\t"
        "v_mad_co_u64_u32    %[acc], %[s2], %[x2], %[y2], %[acc]\n\t"
        "v_mad_co_u64_u32    %[acc], %[s3], %[x3], %[y3], %[acc]\n\t"
        "v_mad_co_u64_u32    %[acc], %[s4], %[x4], %[y4], %[acc]\n\t"
        "v_mad_co_u64_u32    %[acc], vcc,   %[x5], %[y5], %[acc]\n\t"
        "s_wait_alu          depctr_va_sdst(0) & depctr_va_vcc(0)\n\t"
        "s_xor_b64           %[st], %[s0], %[s1]\n\t"
        "s_and_b64           %[s0], %[s0], %[s1]\n\t"
        "s_xor_b64           %[s1], %[st], %[s2]\n\t"
        "s_and_b64           %[s2], %[st], %[s2]\n\t"
        "s_or_b64            %[s0], %[s0], %[s2]\n\t" /* s0=g0, s1=p0 */
        "s_xor_b64           %[st], %[s3], %[s4]\n\t"
        "s_and_b64           %[s3], %[s3], %[s4]\n\t"
        "s_xor_b64           %[s2], %[st], vcc\n\t"   /* s2=p1 */
        "s_and_b64           %[s4], %[st], vcc\n\t"
        "s_or_b64            %[s3], %[s3], %[s4]\n\t" /* s3=g1 */
        "s_and_b64           %[s4], %[s1], %[s2]\n\t" /* s4=g2 */
        "s_xor_b64           %[s1], %[s1], %[s2]\n\t" /* s1=b0 */
        "s_xor_b64           %[st], %[s0], %[s3]\n\t"
        "s_and_b64           %[s0], %[s0], %[s3]\n\t"
        "s_xor_b64           %[s3], %[st], %[s4]\n\t" /* s3=b1 */
        "s_and_b64           %[s4], %[st], %[s4]\n\t"
        "s_or_b64            %[s0], %[s0], %[s4]\n\t" /* s0=b2 */
        "s_wait_alu          depctr_sa_sdst(0)\n\t"
        "v_cndmask_b32_e64   %[c2], 0, 4, %[s0]\n\t"
        "v_cndmask_b32_e64   %[ct], 0, 2, %[s3]\n\t"
        "v_add_co_ci_u32_e64 %[c2], null, %[c2], %[ct], %[s1]"
        : [acc] "+v"(acc), [c2] "=v"(c2), [ct] "=v"(ct),
          [s0] "=&s"(s0), [s1] "=&s"(s1), [s2] "=&s"(s2), [s3] "=&s"(s3),
          [s4] "=&s"(s4), [st] "=&s"(st)
        : [x0] "v"(x0), [y0] "v"(y0), [x1] "v"(x1), [y1] "v"(y1), [x2] "v"(x2), [y2] "v"(y2),
          [x3] "v"(x3), [y3] "v"(y3), [x4] "v"(x4), [y4] "v"(y4), [x5] "v"(x5), [y5] "v"(y5)
        : "vcc", "scc"
    );
    *z_out = (uint32_t)acc;
    *acc_p = ((uint64_t)c2 << 32u) | (acc >> 32u);
}

/* 1-batch 7-carry column with 7:3 SALU Carry-Save Compression (s0..s5, vcc -> b2, b1, b0 -> 3 VALU!) */
KNG_RDNA4_W64_INLINE void kng_comba_col7(
    uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1, uint32_t x2, uint32_t y2,
    uint32_t x3, uint32_t y3, uint32_t x4, uint32_t y4, uint32_t x5, uint32_t y5,
    uint32_t x6, uint32_t y6,
    uint64_t *acc_p, uint32_t *z_out
) {
    uint64_t acc = *acc_p;
    uint32_t c2, ct;
    uint64_t s0, s1, s2, s3, s4, s5, st;
    __asm__ (
        "v_mad_co_u64_u32    %[acc], %[s0], %[x0], %[y0], %[acc]\n\t"
        "v_mad_co_u64_u32    %[acc], %[s1], %[x1], %[y1], %[acc]\n\t"
        "v_mad_co_u64_u32    %[acc], %[s2], %[x2], %[y2], %[acc]\n\t"
        "v_mad_co_u64_u32    %[acc], %[s3], %[x3], %[y3], %[acc]\n\t"
        "v_mad_co_u64_u32    %[acc], %[s4], %[x4], %[y4], %[acc]\n\t"
        "v_mad_co_u64_u32    %[acc], %[s5], %[x5], %[y5], %[acc]\n\t"
        "v_mad_co_u64_u32    %[acc], vcc,   %[x6], %[y6], %[acc]\n\t"
        "s_wait_alu          depctr_va_sdst(0) & depctr_va_vcc(0)\n\t"
        "s_xor_b64           %[st], %[s0], %[s1]\n\t"
        "s_and_b64           %[s0], %[s0], %[s1]\n\t"
        "s_xor_b64           %[s1], %[st], %[s2]\n\t"
        "s_and_b64           %[s2], %[st], %[s2]\n\t"
        "s_or_b64            %[s0], %[s0], %[s2]\n\t" /* s0=g0, s1=p0 */
        "s_xor_b64           %[st], %[s3], %[s4]\n\t"
        "s_and_b64           %[s3], %[s3], %[s4]\n\t"
        "s_xor_b64           %[s2], %[st], %[s5]\n\t" /* s2=p1 */
        "s_and_b64           %[s5], %[st], %[s5]\n\t"
        "s_or_b64            %[s3], %[s3], %[s5]\n\t" /* s3=g1 */
        "s_xor_b64           %[st], %[s1], %[s2]\n\t"
        "s_and_b64           %[s4], %[s1], %[s2]\n\t"
        "s_xor_b64           %[s1], %[st], vcc\n\t"   /* s1=b0 */
        "s_and_b64           %[s5], %[st], vcc\n\t"
        "s_or_b64            %[s4], %[s4], %[s5]\n\t" /* s4=g2 */
        "s_xor_b64           %[st], %[s0], %[s3]\n\t"
        "s_and_b64           %[s0], %[s0], %[s3]\n\t"
        "s_xor_b64           %[s3], %[st], %[s4]\n\t" /* s3=b1 */
        "s_and_b64           %[s4], %[st], %[s4]\n\t"
        "s_or_b64            %[s0], %[s0], %[s4]\n\t" /* s0=b2 */
        "s_wait_alu          depctr_sa_sdst(0)\n\t"
        "v_cndmask_b32_e64   %[c2], 0, 4, %[s0]\n\t"
        "v_cndmask_b32_e64   %[ct], 0, 2, %[s3]\n\t"
        "v_add_co_ci_u32_e64 %[c2], null, %[c2], %[ct], %[s1]"
        : [acc] "+v"(acc), [c2] "=v"(c2), [ct] "=v"(ct),
          [s0] "=&s"(s0), [s1] "=&s"(s1), [s2] "=&s"(s2), [s3] "=&s"(s3),
          [s4] "=&s"(s4), [s5] "=&s"(s5), [st] "=&s"(st)
        : [x0] "v"(x0), [y0] "v"(y0), [x1] "v"(x1), [y1] "v"(y1), [x2] "v"(x2), [y2] "v"(y2),
          [x3] "v"(x3), [y3] "v"(y3), [x4] "v"(x4), [y4] "v"(y4), [x5] "v"(x5), [y5] "v"(y5),
          [x6] "v"(x6), [y6] "v"(y6)
        : "vcc", "scc"
    );
    *z_out = (uint32_t)acc;
    *acc_p = ((uint64_t)c2 << 32u) | (acc >> 32u);
}

/* 1-batch 8-carry column with 7:3 SALU Carry-Save Compression + vcc (8 carries -> 4 VALU!) */
KNG_RDNA4_W64_INLINE void kng_comba_col8(
    uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1, uint32_t x2, uint32_t y2,
    uint32_t x3, uint32_t y3, uint32_t x4, uint32_t y4, uint32_t x5, uint32_t y5,
    uint32_t x6, uint32_t y6, uint32_t x7, uint32_t y7,
    uint64_t *acc_p, uint32_t *z_out
) {
    uint64_t acc = *acc_p;
    uint32_t c2, ct;
    uint64_t s0, s1, s2, s3, s4, s5, s6, st;
    __asm__ (
        "v_mad_co_u64_u32    %[acc], %[s0], %[x0], %[y0], %[acc]\n\t"
        "v_mad_co_u64_u32    %[acc], %[s1], %[x1], %[y1], %[acc]\n\t"
        "v_mad_co_u64_u32    %[acc], %[s2], %[x2], %[y2], %[acc]\n\t"
        "v_mad_co_u64_u32    %[acc], %[s3], %[x3], %[y3], %[acc]\n\t"
        "v_mad_co_u64_u32    %[acc], %[s4], %[x4], %[y4], %[acc]\n\t"
        "v_mad_co_u64_u32    %[acc], %[s5], %[x5], %[y5], %[acc]\n\t"
        "v_mad_co_u64_u32    %[acc], %[s6], %[x6], %[y6], %[acc]\n\t"
        "v_mad_co_u64_u32    %[acc], vcc,   %[x7], %[y7], %[acc]\n\t"
        "s_wait_alu          depctr_va_sdst(0) & depctr_va_vcc(0)\n\t"
        "s_xor_b64           %[st], %[s0], %[s1]\n\t"
        "s_and_b64           %[s0], %[s0], %[s1]\n\t"
        "s_xor_b64           %[s1], %[st], %[s2]\n\t"
        "s_and_b64           %[s2], %[st], %[s2]\n\t"
        "s_or_b64            %[s0], %[s0], %[s2]\n\t" /* s0=g0, s1=p0 */
        "s_xor_b64           %[st], %[s3], %[s4]\n\t"
        "s_and_b64           %[s3], %[s3], %[s4]\n\t"
        "s_xor_b64           %[s2], %[st], %[s5]\n\t" /* s2=p1 */
        "s_and_b64           %[s5], %[st], %[s5]\n\t"
        "s_or_b64            %[s3], %[s3], %[s5]\n\t" /* s3=g1 */
        "s_xor_b64           %[s4], %[s6], vcc\n\t"    /* s4=p2 */
        "s_and_b64           %[s5], %[s6], vcc\n\t"    /* s5=g2 */
        "s_xor_b64           %[st], %[s1], %[s2]\n\t"
        "s_and_b64           %[s6], %[s1], %[s2]\n\t"
        "s_xor_b64           %[s1], %[st], %[s4]\n\t" /* s1=b0 (wt 1) */
        "s_and_b64           %[s4], %[st], %[s4]\n\t"
        "s_or_b64            %[s6], %[s6], %[s4]\n\t" /* s6=g3 (wt 2) */
        "s_xor_b64           %[st], %[s0], %[s3]\n\t"
        "s_and_b64           %[s0], %[s0], %[s3]\n\t"
        "s_xor_b64           %[s2], %[s5], %[s6]\n\t"
        "s_and_b64           %[s5], %[s5], %[s6]\n\t"
        "s_or_b64            %[s0], %[s0], %[s5]\n\t"
        "s_xor_b64           %[s3], %[st], %[s2]\n\t" /* s3=b1 (wt 2; c_out<=7 -> b3==0) */
        "s_and_b64           %[st], %[st], %[s2]\n\t"
        "s_or_b64            %[s0], %[s0], %[st]\n\t" /* s0=b2 (wt 4) */
        "s_wait_alu          depctr_sa_sdst(0)\n\t"
        "v_cndmask_b32_e64   %[c2], 0, 4, %[s0]\n\t"
        "v_cndmask_b32_e64   %[ct], 0, 2, %[s3]\n\t"
        "v_add_co_ci_u32_e64 %[c2], null, %[c2], %[ct], %[s1]"
        : [acc] "+v"(acc), [c2] "=v"(c2), [ct] "=v"(ct),
          [s0] "=&s"(s0), [s1] "=&s"(s1), [s2] "=&s"(s2), [s3] "=&s"(s3),
          [s4] "=&s"(s4), [s5] "=&s"(s5), [s6] "=&s"(s6), [st] "=&s"(st)
        : [x0] "v"(x0), [y0] "v"(y0), [x1] "v"(x1), [y1] "v"(y1), [x2] "v"(x2), [y2] "v"(y2),
          [x3] "v"(x3), [y3] "v"(y3), [x4] "v"(x4), [y4] "v"(y4), [x5] "v"(x5), [y5] "v"(y5),
          [x6] "v"(x6), [y6] "v"(y6), [x7] "v"(x7), [y7] "v"(y7)
        : "vcc", "scc"
    );
    *z_out = (uint32_t)acc;
    *acc_p = ((uint64_t)c2 << 32u) | (acc >> 32u);
}

/* Zero-s_swappc Inlined Wave64 256x256 Comba Multiply + 1-Pass Solinas Reduce */
KNG_RDNA4_W64_INLINE Fe256 fe_mul_comba_w64_inline_sk(Fe256 a, Fe256 b, uint32_t s_k977) {
    uint32_t t0, t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11, t12, t13, t14, t15;
    uint64_t acc = (uint64_t)a.d[0] * (uint64_t)b.d[0];
    t0 = (uint32_t)acc;
    acc >>= 32u;

    kng_comba_col2_1c(a.d[0], b.d[1], a.d[1], b.d[0], &acc, &t1);
    kng_comba_col3_2c(a.d[0], b.d[2], a.d[1], b.d[1], a.d[2], b.d[0], &acc, &t2);
    kng_comba_col4(a.d[0], b.d[3], a.d[1], b.d[2], a.d[2], b.d[1], a.d[3], b.d[0], &acc, &t3);
    kng_comba_col5(a.d[0], b.d[4], a.d[1], b.d[3], a.d[2], b.d[2], a.d[3], b.d[1], a.d[4], b.d[0], &acc, &t4);
    kng_comba_col6(a.d[0], b.d[5], a.d[1], b.d[4], a.d[2], b.d[3], a.d[3], b.d[2], a.d[4], b.d[1], a.d[5], b.d[0], &acc, &t5);
    kng_comba_col7(a.d[0], b.d[6], a.d[1], b.d[5], a.d[2], b.d[4], a.d[3], b.d[3], a.d[4], b.d[2], a.d[5], b.d[1], a.d[6], b.d[0], &acc, &t6);
    kng_comba_col8(a.d[0], b.d[7], a.d[1], b.d[6], a.d[2], b.d[5], a.d[3], b.d[4], a.d[4], b.d[3], a.d[5], b.d[2], a.d[6], b.d[1], a.d[7], b.d[0], &acc, &t7);
    kng_comba_col7(a.d[1], b.d[7], a.d[2], b.d[6], a.d[3], b.d[5], a.d[4], b.d[4], a.d[5], b.d[3], a.d[6], b.d[2], a.d[7], b.d[1], &acc, &t8);
    kng_comba_col6(a.d[2], b.d[7], a.d[3], b.d[6], a.d[4], b.d[5], a.d[5], b.d[4], a.d[6], b.d[3], a.d[7], b.d[2], &acc, &t9);
    kng_comba_col5(a.d[3], b.d[7], a.d[4], b.d[6], a.d[5], b.d[5], a.d[6], b.d[4], a.d[7], b.d[3], &acc, &t10);
    kng_comba_col4(a.d[4], b.d[7], a.d[5], b.d[6], a.d[6], b.d[5], a.d[7], b.d[4], &acc, &t11);
    kng_comba_col3(a.d[5], b.d[7], a.d[6], b.d[6], a.d[7], b.d[5], &acc, &t12);
    kng_comba_col2_or(a.d[6], b.d[7], a.d[7], b.d[6], &acc, &t13);

    acc += (uint64_t)a.d[7] * (uint64_t)b.d[7];
    t14 = (uint32_t)acc;
    t15 = (uint32_t)(acc >> 32u);

    return fe_reduce_512_w64_asm_sk(t0, t1, t2, t3, t4, t5, t6, t7,
                                    t8, t9, t10, t11, t12, t13, t14, t15, s_k977);
}

KNG_RDNA4_W64_INLINE Fe256 fe_mul_comba_w64_inline(Fe256 a, Fe256 b) {
    uint32_t s_k977 = 977u;
    __asm__ ("s_wait_alu depctr_sa_sdst(0)" : "+s"(s_k977));
    return fe_mul_comba_w64_inline_sk(a, b, s_k977);
}

/* Zero-s_swappc Inlined Wave64 256-bit Comba Squaring + 1-Pass Solinas Reduce */
KNG_RDNA4_W64_INLINE Fe256 fe_sqr_comba_w64_inline_sk(Fe256 a, uint32_t s_k977) {
    uint32_t t0, t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11, t12, t13, t14, t15;
    uint64_t acc = (uint64_t)a.d[0] * (uint64_t)a.d[1];
    t1 = (uint32_t)acc;
    acc >>= 32u;

    acc += (uint64_t)a.d[0] * (uint64_t)a.d[2];
    t2 = (uint32_t)acc;
    acc >>= 32u;

    kng_comba_col2_1c(a.d[0], a.d[3], a.d[1], a.d[2], &acc, &t3);
    kng_comba_col2_1c(a.d[0], a.d[4], a.d[1], a.d[3], &acc, &t4);
    kng_comba_col3_2c(a.d[0], a.d[5], a.d[1], a.d[4], a.d[2], a.d[3], &acc, &t5);
    kng_comba_col3(a.d[0], a.d[6], a.d[1], a.d[5], a.d[2], a.d[4], &acc, &t6);
    kng_comba_col4(a.d[0], a.d[7], a.d[1], a.d[6], a.d[2], a.d[5], a.d[3], a.d[4], &acc, &t7);
    kng_comba_col3(a.d[1], a.d[7], a.d[2], a.d[6], a.d[3], a.d[5], &acc, &t8);
    kng_comba_col3(a.d[2], a.d[7], a.d[3], a.d[6], a.d[4], a.d[5], &acc, &t9);
    kng_comba_col2_or(a.d[3], a.d[7], a.d[4], a.d[6], &acc, &t10);
    kng_comba_col2_1c(a.d[4], a.d[7], a.d[5], a.d[6], &acc, &t11);
    acc += (uint64_t)a.d[5] * (uint64_t)a.d[7]; /* <= 2^64 - 2 strictly (0 carry!) */
    t12 = (uint32_t)acc;
    acc >>= 32u;

    acc += (uint64_t)a.d[6] * (uint64_t)a.d[7];
    t13 = (uint32_t)acc;
    t14 = (uint32_t)(acc >> 32u);

    t15 = t14 >> 31u;
    t14 = (t14 << 1u) | (t13 >> 31u);
    t13 = (t13 << 1u) | (t12 >> 31u);
    t12 = (t12 << 1u) | (t11 >> 31u);
    t11 = (t11 << 1u) | (t10 >> 31u);
    t10 = (t10 << 1u) | (t9 >> 31u);
    t9  = (t9  << 1u) | (t8 >> 31u);
    t8  = (t8  << 1u) | (t7 >> 31u);
    t7  = (t7  << 1u) | (t6 >> 31u);
    t6  = (t6  << 1u) | (t5 >> 31u);
    t5  = (t5  << 1u) | (t4 >> 31u);
    t4  = (t4  << 1u) | (t3 >> 31u);
    t3  = (t3  << 1u) | (t2 >> 31u);
    t2  = (t2  << 1u) | (t1 >> 31u);
    t1  = (t1  << 1u);

    /* Add a0^2..a7^2 cleanly with zero branches, zero v_movs, zero SGPR carries! */
    uint64_t p0 = (uint64_t)a.d[0] * (uint64_t)a.d[0];
    uint64_t p1 = (uint64_t)a.d[1] * (uint64_t)a.d[1];
    uint64_t p2 = (uint64_t)a.d[2] * (uint64_t)a.d[2];
    uint64_t p3 = (uint64_t)a.d[3] * (uint64_t)a.d[3];
    uint64_t p4 = (uint64_t)a.d[4] * (uint64_t)a.d[4];
    uint64_t p5 = (uint64_t)a.d[5] * (uint64_t)a.d[5];
    uint64_t p6 = (uint64_t)a.d[6] * (uint64_t)a.d[6];
    uint64_t p7 = (uint64_t)a.d[7] * (uint64_t)a.d[7];
    t0 = (uint32_t)p0;

    __asm__ (
        "v_add_co_u32        %[t1],  vcc, %[t1],  %[p0h]\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_add_co_ci_u32_e32 %[t2],  vcc, %[t2],  %[p1l], vcc\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_add_co_ci_u32_e32 %[t3],  vcc, %[t3],  %[p1h], vcc\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_add_co_ci_u32_e32 %[t4],  vcc, %[t4],  %[p2l], vcc\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_add_co_ci_u32_e32 %[t5],  vcc, %[t5],  %[p2h], vcc\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_add_co_ci_u32_e32 %[t6],  vcc, %[t6],  %[p3l], vcc\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_add_co_ci_u32_e32 %[t7],  vcc, %[t7],  %[p3h], vcc\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_add_co_ci_u32_e32 %[t8],  vcc, %[t8],  %[p4l], vcc\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_add_co_ci_u32_e32 %[t9],  vcc, %[t9],  %[p4h], vcc\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_add_co_ci_u32_e32 %[t10], vcc, %[t10], %[p5l], vcc\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_add_co_ci_u32_e32 %[t11], vcc, %[t11], %[p5h], vcc\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_add_co_ci_u32_e32 %[t12], vcc, %[t12], %[p6l], vcc\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_add_co_ci_u32_e32 %[t13], vcc, %[t13], %[p6h], vcc\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_add_co_ci_u32_e32 %[t14], vcc, %[t14], %[p7l], vcc\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_add_co_ci_u32_e32 %[t15], vcc, %[t15], %[p7h], vcc"
        : [t1] "+v"(t1), [t2] "+v"(t2), [t3] "+v"(t3), [t4] "+v"(t4),
          [t5] "+v"(t5), [t6] "+v"(t6), [t7] "+v"(t7), [t8] "+v"(t8),
          [t9] "+v"(t9), [t10] "+v"(t10), [t11] "+v"(t11), [t12] "+v"(t12),
          [t13] "+v"(t13), [t14] "+v"(t14), [t15] "+v"(t15)
        : [p0h] "v"((uint32_t)(p0 >> 32u)),
          [p1l] "v"((uint32_t)p1), [p1h] "v"((uint32_t)(p1 >> 32u)),
          [p2l] "v"((uint32_t)p2), [p2h] "v"((uint32_t)(p2 >> 32u)),
          [p3l] "v"((uint32_t)p3), [p3h] "v"((uint32_t)(p3 >> 32u)),
          [p4l] "v"((uint32_t)p4), [p4h] "v"((uint32_t)(p4 >> 32u)),
          [p5l] "v"((uint32_t)p5), [p5h] "v"((uint32_t)(p5 >> 32u)),
          [p6l] "v"((uint32_t)p6), [p6h] "v"((uint32_t)(p6 >> 32u)),
          [p7l] "v"((uint32_t)p7), [p7h] "v"((uint32_t)(p7 >> 32u))
        : "vcc"
    );

    return fe_reduce_512_w64_asm_sk(t0, t1, t2, t3, t4, t5, t6, t7,
                                    t8, t9, t10, t11, t12, t13, t14, t15, s_k977);
}

KNG_RDNA4_W64_INLINE Fe256 fe_sqr_comba_w64_inline(Fe256 a) {
    uint32_t s_k977 = 977u;
    __asm__ ("s_wait_alu depctr_sa_sdst(0)" : "+s"(s_k977));
    return fe_sqr_comba_w64_inline_sk(a, s_k977);
}

/* ==================== Branchless Period-3 SafeGCD30 (15 Inner Divsteps) ==================== */
/* Marker-packed a0-only Period-3 divsteps (5 x 3 phases = 15 steps, 0 waits, 0 branches).
 * Computes (delta, A0, B) matching PTX KNG_P3A_S0..S2 100% bit-exact. */
#define KNG_W64_P3A_S0 \
    "v_ashrrev_i32_e32 %[b0],  1,  %[b]\n\t" \
    "v_bfe_i32         %[odd], %[b], 0, 1\n\t" \
    "v_ashrrev_i32_e32 %[sw],  31, %[c]\n\t" \
    "v_not_b32_e32     %[sw],  %[sw]\n\t" \
    "v_and_b32_e32     %[sw],  %[odd], %[sw]\n\t" \
    "v_and_b32_e32     %[t1],  %[a0], %[odd]\n\t" \
    "v_xor_b32_e32     %[t2],  %[b0], %[a0]\n\t" \
    "v_sub_nc_u32_e32  %[b],   %[b0], %[t1]\n\t" \
    "v_and_b32_e32     %[t2],  %[t2], %[sw]\n\t" \
    "v_xor_b32_e32     %[c],   %[c],  %[sw]\n\t" \
    "v_xor_b32_e32     %[a0],  %[a0], %[t2]\n\t" \
    "v_sub_nc_u32_e32  %[c],   %[c],  %[sw]\n\t"

#define KNG_W64_P3A_S1 \
    "v_ashrrev_i32_e32 %[b0],  1,  %[b]\n\t" \
    "v_bfe_i32         %[odd], %[b], 0, 1\n\t" \
    "v_ashrrev_i32_e32 %[sw],  31, %[c]\n\t" \
    "v_not_b32_e32     %[sw],  %[sw]\n\t" \
    "v_and_b32_e32     %[sw],  %[odd], %[sw]\n\t" \
    "v_and_b32_e32     %[t1],  %[a0], %[odd]\n\t" \
    "v_xor_b32_e32     %[t2],  %[b0], %[a0]\n\t" \
    "v_sub_nc_u32_e32  %[b],   %[b0], %[t1]\n\t" \
    "v_and_b32_e32     %[t2],  %[t2], %[sw]\n\t" \
    "v_xor_b32_e32     %[c],   %[c],  %[sw]\n\t" \
    "v_xor_b32_e32     %[a0],  %[a0], %[t2]\n\t" \
    "v_add_nc_u32_e32  %[c],   1,     %[c]\n\t"

#define KNG_W64_P3A_S2 \
    "v_ashrrev_i32_e32 %[b0],  1,  %[b]\n\t" \
    "v_bfe_i32         %[odd], %[b], 0, 1\n\t" \
    "v_ashrrev_i32_e32 %[sw],  31, %[c]\n\t" \
    "v_not_b32_e32     %[sw],  %[sw]\n\t" \
    "v_and_b32_e32     %[sw],  %[odd], %[sw]\n\t" \
    "v_and_b32_e32     %[t1],  %[a0], %[odd]\n\t" \
    "v_sub_nc_u32_e32  %[b],   %[b0], %[odd]\n\t" \
    "v_xor_b32_e32     %[t2],  %[b0], %[a0]\n\t" \
    "v_add_nc_u32_e32  %[b],   %[b],  %[t1]\n\t" \
    "v_and_b32_e32     %[t2],  %[t2], %[sw]\n\t" \
    "v_xor_b32_e32     %[c],   %[c],  %[sw]\n\t" \
    "v_xor_b32_e32     %[a0],  %[a0], %[t2]\n\t" \
    "v_add_nc_u32_e32  %[c],   1,     %[c]\n\t"

#define KNG_W64_P3A_T3  KNG_W64_P3A_S0 KNG_W64_P3A_S1 KNG_W64_P3A_S2
#define KNG_W64_P3A_T15 KNG_W64_P3A_T3 KNG_W64_P3A_T3 KNG_W64_P3A_T3 KNG_W64_P3A_T3 KNG_W64_P3A_T3

KNG_RDNA4_W64_INLINE void kng_p3a_divsteps15_w64_asm(
    uint32_t f_lo, uint32_t g_lo, int32_t *delta_io, int32_t *a0_out, int32_t *b_out
) {
    int32_t a0 = (int32_t)(f_lo >> 1u);
    int32_t b  = (int32_t)(g_lo | 0x80000000u);
    int32_t c  = *delta_io;
    int32_t b0, odd, sw, t1, t2;
    __asm__ (
        KNG_W64_P3A_T15
        : [a0] "+v"(a0), [b] "+v"(b), [c] "+v"(c),
          [b0] "=&v"(b0), [odd] "=&v"(odd), [sw] "=&v"(sw), [t1] "=&v"(t1), [t2] "=&v"(t2)
    );
    *delta_io = c;
    *a0_out = a0;
    *b_out = b;
}

#undef KNG_W64_P3A_T15
#undef KNG_W64_P3A_T3
#undef KNG_W64_P3A_S2
#undef KNG_W64_P3A_S1
#undef KNG_W64_P3A_S0

#endif /* KNG_RDNA4_FIELD_INLINE_W64_H */
