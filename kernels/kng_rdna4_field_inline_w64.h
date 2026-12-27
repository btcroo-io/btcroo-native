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

/* 1-Pass Combined Pipelined Solinas 512->256 Reduction (Wave64, <= 6 hot waits!)
 * 100% bit-exact match to fe_reduce_512 in kng_vk_walk_i64.comp. */
KNG_RDNA4_W64_INLINE Fe256 fe_reduce_512_w64_asm(
    uint32_t t0, uint32_t t1, uint32_t t2,  uint32_t t3,
    uint32_t t4, uint32_t t5, uint32_t t6,  uint32_t t7,
    uint32_t t8, uint32_t t9, uint32_t t10, uint32_t t11,
    uint32_t t12, uint32_t t13, uint32_t t14, uint32_t t15
) {
    uint32_t k1, k2, k3, k4, k5, k6, k7;
    uint64_t s0, s1, s2;

    /* Batch A: u[1..4] = t[1..4] + t[8..11] (1 hidden wait!) */
    __asm__ (
        "v_add_co_u32      %[t1], %[s0], %[t1], %[t8]\n\t"
        "v_add_co_u32      %[t2], %[s1], %[t2], %[t9]\n\t"
        "v_add_co_u32      %[t3], %[s2], %[t3], %[t10]\n\t"
        "v_add_co_u32      %[t4], vcc,   %[t4], %[t11]\n\t"
        "s_wait_alu        depctr_va_sdst(0) & depctr_va_vcc(0)\n\t"
        "v_cndmask_b32_e64 %[k1], 0, 1, %[s0]\n\t"
        "v_cndmask_b32_e64 %[k2], 0, 1, %[s1]\n\t"
        "v_cndmask_b32_e64 %[k3], 0, 1, %[s2]\n\t"
        "v_cndmask_b32_e64 %[k4], 0, 1, vcc"
        : [t1] "+v"(t1), [t2] "+v"(t2), [t3] "+v"(t3), [t4] "+v"(t4),
          [k1] "=&v"(k1), [k2] "=&v"(k2), [k3] "=&v"(k3), [k4] "=&v"(k4),
          [s0] "=&s"(s0), [s1] "=&s"(s1), [s2] "=&s"(s2)
        : [t8] "v"(t8), [t9] "v"(t9), [t10] "v"(t10), [t11] "v"(t11)
        : "vcc"
    );

    uint64_t q0 = (uint64_t)t0 + (uint64_t)t8 * 977ULL;
    uint64_t q1 = (((uint64_t)k1 << 32u) | (uint64_t)t1) + (uint64_t)t9  * 977ULL;
    uint64_t q2 = (((uint64_t)k2 << 32u) | (uint64_t)t2) + (uint64_t)t10 * 977ULL;
    uint64_t q3 = (((uint64_t)k3 << 32u) | (uint64_t)t3) + (uint64_t)t11 * 977ULL;
    uint64_t q4 = (((uint64_t)k4 << 32u) | (uint64_t)t4) + (uint64_t)t12 * 977ULL;

    /* Batch B: u[5..7] = t[5..7] + t[12..14] (1 hidden wait!) */
    __asm__ (
        "v_add_co_u32      %[t5], %[s0], %[t5], %[t12]\n\t"
        "v_add_co_u32      %[t6], %[s1], %[t6], %[t13]\n\t"
        "v_add_co_u32      %[t7], vcc,   %[t7], %[t14]\n\t"
        "s_wait_alu        depctr_va_sdst(0) & depctr_va_vcc(0)\n\t"
        "v_cndmask_b32_e64 %[k5], 0, 1, %[s0]\n\t"
        "v_cndmask_b32_e64 %[k6], 0, 1, %[s1]\n\t"
        "v_cndmask_b32_e64 %[k7], 0, 1, vcc"
        : [t5] "+v"(t5), [t6] "+v"(t6), [t7] "+v"(t7),
          [k5] "=&v"(k5), [k6] "=&v"(k6), [k7] "=&v"(k7),
          [s0] "=&s"(s0), [s1] "=&s"(s1)
        : [t12] "v"(t12), [t13] "v"(t13), [t14] "v"(t14)
        : "vcc"
    );

    uint64_t q5 = (((uint64_t)k5 << 32u) | (uint64_t)t5) + (uint64_t)t13 * 977ULL;
    uint64_t q6 = (((uint64_t)k6 << 32u) | (uint64_t)t6) + (uint64_t)t14 * 977ULL;
    uint64_t q7 = (((uint64_t)k7 << 32u) | (uint64_t)t7) + (uint64_t)t15 * 977ULL;

    uint32_t r0 = (uint32_t)q0, c0 = (uint32_t)(q0 >> 32u);
    uint32_t r1 = (uint32_t)q1, c1 = (uint32_t)(q1 >> 32u);
    uint32_t r2 = (uint32_t)q2, c2 = (uint32_t)(q2 >> 32u);
    uint32_t r3 = (uint32_t)q3, c3 = (uint32_t)(q3 >> 32u);
    uint32_t r4 = (uint32_t)q4, c4 = (uint32_t)(q4 >> 32u);
    uint32_t r5 = (uint32_t)q5, c5 = (uint32_t)(q5 >> 32u);
    uint32_t r6 = (uint32_t)q6, c6 = (uint32_t)(q6 >> 32u);
    uint32_t r7 = (uint32_t)q7, c7 = (uint32_t)(q7 >> 32u);

    /* Stage 3 + 4a: batched carry-add r[1..6] += c[0..5], fold + r7 += c6 + vcc,
     * compute hi = c7 + t15 + carry(r7) -> (hi_lo, hi_hi, hi_hi_977)! */
    uint32_t hi_lo = c7, hi_hi, hi_hi_977, tmp0, tmp1;
    uint32_t k977 = 977u;
    uint64_t s3, s4;

    __asm__ (
        "v_add_co_u32        %[r1], %[s0], %[r1], %[c0]\n\t"
        "v_add_co_u32        %[r2], %[s1], %[r2], %[c1]\n\t"
        "v_add_co_u32        %[r3], %[s2], %[r3], %[c2]\n\t"
        "v_add_co_u32        %[r4], %[s3], %[r4], %[c3]\n\t"
        "v_add_co_u32        %[r5], %[s4], %[r5], %[c4]\n\t"
        "v_add_co_u32        %[r6], vcc,   %[r6], %[c5]\n\t"
        "s_wait_alu          depctr_sa_sdst(0) & depctr_va_sdst(0) & depctr_va_vcc(0)\n\t"
        "v_add_co_ci_u32_e64 %[r2], %[s0], 0,     %[r2], %[s0]\n\t"
        "v_add_co_ci_u32_e64 %[r3], %[s1], 0,     %[r3], %[s1]\n\t"
        "v_add_co_ci_u32_e64 %[r4], %[s2], 0,     %[r4], %[s2]\n\t"
        "v_add_co_ci_u32_e64 %[r5], %[s3], 0,     %[r5], %[s3]\n\t"
        "v_add_co_ci_u32_e64 %[r6], %[s4], 0,     %[r6], %[s4]\n\t"
        "v_add_co_ci_u32_e64 %[r7], vcc,   %[c6], %[r7], vcc\n\t"
        "s_cmp_lg_u64        %[s0], 0\n\t"
        "s_cbranch_scc1      .Lred_rip_%=\n\t"
        "s_cmp_lg_u64        %[s1], 0\n\t"
        "s_cbranch_scc1      .Lred_rip_%=\n\t"
        "s_cmp_lg_u64        %[s2], 0\n\t"
        "s_cbranch_scc1      .Lred_rip_%=\n\t"
        "s_cmp_lg_u64        %[s3], 0\n\t"
        "s_cbranch_scc1      .Lred_rip_%=\n\t"
        "s_cmp_lg_u64        %[s4], 0\n\t"
        "s_cbranch_scc0      .Lred_s4_%=\n\t"
        ".Lred_rip_%=:\n\t"
        "s_wait_alu          depctr_va_sdst(0) & depctr_va_vcc(0)\n\t"
        "v_add_co_ci_u32_e64 %[hi_lo], null, 0, %[hi_lo], vcc\n\t"
        "v_add_co_ci_u32_e64 %[r3], vcc, 0, %[r3], %[s0]\n\t"
        "v_cndmask_b32_e64   %[tmp0], 0, 1, %[s1]\n\t"
        "v_cndmask_b32_e64   %[tmp1], 0, 1, %[s2]\n\t"
        "v_cndmask_b32_e64   %[hi_hi], 0, 1, %[s3]\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_add_co_ci_u32_e32 %[r4], vcc, %[tmp0],  %[r4], vcc\n\t"
        "v_cndmask_b32_e64   %[tmp0], 0, 1, %[s4]\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_add_co_ci_u32_e32 %[r5], vcc, %[tmp1],  %[r5], vcc\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_add_co_ci_u32_e32 %[r6], vcc, %[hi_hi], %[r6], vcc\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_add_co_ci_u32_e32 %[r7], vcc, %[tmp0],  %[r7], vcc\n\t"
        ".Lred_s4_%=:\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_add_co_ci_u32_e32 %[hi_lo], vcc, %[hi_lo], %[t15], vcc\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_cndmask_b32_e64   %[hi_hi],     0, 1,       vcc\n\t"
        "v_cndmask_b32_e64   %[hi_hi_977], 0, %[k977], vcc"
        : [r1] "+v"(r1), [r2] "+v"(r2), [r3] "+v"(r3), [r4] "+v"(r4),
          [r5] "+v"(r5), [r6] "+v"(r6), [r7] "+v"(r7), [hi_lo] "+v"(hi_lo),
          [hi_hi] "=&v"(hi_hi), [hi_hi_977] "=&v"(hi_hi_977),
          [tmp0] "=&v"(tmp0), [tmp1] "=&v"(tmp1),
          [s0] "=&s"(s0), [s1] "=&s"(s1), [s2] "=&s"(s2), [s3] "=&s"(s3), [s4] "=&s"(s4)
        : [c0] "v"(c0), [c1] "v"(c1), [c2] "v"(c2), [c3] "v"(c3),
          [c4] "v"(c4), [c5] "v"(c5), [c6] "v"(c6), [t15] "v"(t15),
          [k977] "s"(k977)
        : "vcc", "scc"
    );

    /* f = r0 + hi * 977 (1 native v_mad_co_u64_u32, 0 waits!) */
    uint64_t f = (((uint64_t)hi_hi_977 << 32u) | (uint64_t)r0) + (uint64_t)hi_lo * 977ULL;
    r0 = (uint32_t)f;
    uint32_t f_hi = (uint32_t)(f >> 32u);

    /* Stage 4b: f2 = f_hi + r1 + hi, r2 += c32, cold ripple + ultra-cold Solinas fold */
    __asm__ (
        "v_add_co_u32        %[r1], %[s0], %[r1], %[f_hi]\n\t"
        "v_add_co_u32        %[r1], %[s1], %[r1], %[hi_lo]\n\t"
        "s_wait_alu          depctr_sa_sdst(0) & depctr_va_sdst(0)\n\t"
        "v_add_co_ci_u32_e64 %[hi_hi], null, 0, %[hi_hi], %[s0]\n\t"
        "v_add_co_ci_u32_e64 %[hi_hi], null, 0, %[hi_hi], %[s1]\n\t"
        "v_add_co_u32        %[r2], vcc, %[r2], %[hi_hi]\n\t"
        "s_cmp_lg_u64        vcc, 0\n\t"
        "s_cbranch_scc0      .Lred_done_%=\n\t"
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
        "s_cbranch_scc0      .Lred_done_%=\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_cndmask_b32_e64   %[tmp0], 0, %[k977], vcc\n\t"
        "v_cndmask_b32_e64   %[tmp1], 0, 1,       vcc\n\t"
        "v_add_co_u32        %[r0], vcc, %[r0], %[tmp0]\n\t"
        "s_wait_alu          depctr_va_vcc(0)\n\t"
        "v_add_co_ci_u32_e32 %[r1], vcc, %[r1], %[tmp1], vcc\n\t"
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
        ".Lred_done_%=:"
        : [r0] "+v"(r0), [r1] "+v"(r1), [r2] "+v"(r2), [r3] "+v"(r3),
          [r4] "+v"(r4), [r5] "+v"(r5), [r6] "+v"(r6), [r7] "+v"(r7),
          [hi_hi] "+v"(hi_hi), [tmp0] "=&v"(tmp0), [tmp1] "=&v"(tmp1),
          [s0] "=&s"(s0), [s1] "=&s"(s1)
        : [f_hi] "v"(f_hi), [hi_lo] "v"(hi_lo), [k977] "s"(k977)
        : "vcc", "scc"
    );

    Fe256 r = { { r0, r1, r2, r3, r4, r5, r6, r7 } };
    return r;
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

#endif /* KNG_RDNA4_FIELD_INLINE_W64_H */
