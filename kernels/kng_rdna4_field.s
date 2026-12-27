// ============================================================================
// BTCroo Puzzle #140 (p140-v4 Wormhole V2) — Pipelined RDNA 4 Wave64 Field ASM
//
// Assembled directly by:
//   llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -mattr=+wavefrontsize64 \
//           --amdhsa-code-object-version=5 -filetype=obj
//
// Secp256k1 prime: p = 2^256 - 2^32 - 977 (Solinas constant K = 977 = 0x3d1)
//
// Calling Convention (verified with Homebrew LLVM 23.1.8 AMDGCN Wave64 ABI):
//   - Fe256 input a: v0..v7 (little-endian 8 x uint32_t limbs; caller-ready)
//   - Fe256 input b: v8..v15 (2-arg functions only; caller-ready)
//   - Fe256 return:  v0..v7 (in [0, 2^256-1], congruent to result mod p)
//   - Return:        s_setpc_b64 s[30:31]
//   - ZERO `s_wait_loadcnt_dscnt 0x0` at entry so caller async loads into v40+
//     (e.g. wlam/dl) stream from L3/GDDR6 in parallel with fe_mul / fe_sqr!
//
// Strict Caller-Saved Register Discipline (ZERO scratch spills, ZERO clobber):
//   - VGPRs touched: ONLY v0..v39 (NEVER v40+)
//       * kng_rdna4_fe_mul_comba : v0..v34 (35 VGPRs)
//       * kng_rdna4_fe_sqr_comba : v0..v26 (27 VGPRs)
//       * kng_rdna4_fe_mul_k1    : v0..v39 (40 VGPRs)
//       * kng_rdna4_fe_sqr_k1    : v0..v35 (36 VGPRs)
//   - SGPRs touched: ONLY even-aligned Wave64 pairs s[16:17]..s[26:27] and vcc
//     (NEVER s0..s15, s28..s29, s[30:31], or s32+)
//
// Wave64 Zero-Stall GFX12 Pipelining & Exact VALUReadSGPRHazard Compliance:
//   1. Batched Comba Columns: all v_mad_co_u64_u32 in a column issue back-to-back
//      into s[16:17]..s[26:27],vcc (up to 7 carries per wait!), followed by 2
//      latency-hiding column shifts, then ONE `s_wait_alu` per column.
//   2. Parallel In-Place Diagonal Squaring: all N diagonal squares `a_i^2` add
//      directly into consecutive pairs `v[t_{2i}:t_{2i+1}]` in 1 batch -> ONLY
//      1 `s_wait_alu` for all 8 (or 4) diagonals!
//   3. 1-Pass Combined Pipelined `M_FE_REDUCE_512`: pre-adds u[1..6] in 1 batch,
//      hides u7 behind q2..q6 MAD64s, folds all high carries in 1 batch ->
//      ONLY 6 hot-path `s_wait_alu` (all latency-hidden), ZERO `s_or_b32`!
//   4. 3-Way Limb-Pipelined Karatsuba Finish (`S`=s[16:17], `M`=s[18:19],
//      `T`=s[20:21] + interleaved `v_xor_b32`) + `vcc`/s[16:17] ping-pong
//      abs-diff + cold skip on upper limbs.
// ============================================================================

.amdgcn_target "amdgcn-amd-amdhsa-unknown-gfx1201"
.amdhsa_code_object_version 5
.text

// ----------------------------------------------------------------------------
// Helper Macros: Wave64 Batched Comba Columns (latency-hidden column shifts!)
// ----------------------------------------------------------------------------

// Store low word \dst_t, shift ahi->alo BEFORE waiting to hide 2 cycles,
// wait ONCE for 1..7 64-bit carries (s[16:17]..s[26:27], vcc), accumulate into \c2.
.macro M_FLUSH_AND_SHIFT dst_t, alo, ahi, c2, n
    v_mov_b32_e32 \dst_t, v\alo
    v_mov_b32_e32 v\alo,  v\ahi
    .if \n >= 7
        s_wait_alu depctr_va_sdst(0) & depctr_va_vcc(0)
    .else
        s_wait_alu depctr_va_sdst(0)
    .endif
    .if \n >= 1
        v_add_co_ci_u32_e64 \c2, null, 0, \c2, s[16:17]
    .endif
    .if \n >= 2
        v_add_co_ci_u32_e64 \c2, null, 0, \c2, s[18:19]
    .endif
    .if \n >= 3
        v_add_co_ci_u32_e64 \c2, null, 0, \c2, s[20:21]
    .endif
    .if \n >= 4
        v_add_co_ci_u32_e64 \c2, null, 0, \c2, s[22:23]
    .endif
    .if \n >= 5
        v_add_co_ci_u32_e64 \c2, null, 0, \c2, s[24:25]
    .endif
    .if \n >= 6
        v_add_co_ci_u32_e64 \c2, null, 0, \c2, s[26:27]
    .endif
    .if \n >= 7
        v_add_co_ci_u32_e64 \c2, null, 0, \c2, vcc
    .endif
    v_mov_b32_e32 v\ahi, \c2
    v_mov_b32_e32 \c2,   0
.endm

// 4x4 Column-Wise Batched Comba Multiply (16 x v_mad_co_u64_u32, ONLY 5 WAITS!)
// Touches ONLY s[16:23] (preserving s[26:27] sub_mask in mul_k1!).
.macro M_MUL4 x0,x1,x2,x3, y0,y1,y2,y3, z0,z1,z2,z3,z4,z5,z6,z7, a0,a1,a2
    // col 0: (0,0)
    v_mad_co_u64_u32 v[\a0:\a1], null, \x0, \y0, 0
    v_mov_b32_e32    \z0,  v\a0
    v_mov_b32_e32    v\a0, v\a1
    v_mov_b32_e32    v\a1, 0
    v_mov_b32_e32    \a2,  0

    // col 1: (0,1) [a1==0 -> no carry], (1,0) [1 carry]
    v_mad_co_u64_u32  v[\a0:\a1], null,     \x0, \y1, v[\a0:\a1]
    v_mad_co_u64_u32  v[\a0:\a1], s[16:17], \x1, \y0, v[\a0:\a1]
    M_FLUSH_AND_SHIFT \z1, \a0, \a1, \a2, 1

    // col 2: (0,2), (1,1), (2,0) [3 carries -> 1 wait]
    v_mad_co_u64_u32  v[\a0:\a1], s[16:17], \x0, \y2, v[\a0:\a1]
    v_mad_co_u64_u32  v[\a0:\a1], s[18:19], \x1, \y1, v[\a0:\a1]
    v_mad_co_u64_u32  v[\a0:\a1], s[20:21], \x2, \y0, v[\a0:\a1]
    M_FLUSH_AND_SHIFT \z2, \a0, \a1, \a2, 3

    // col 3: (0,3), (1,2), (2,1), (3,0) [4 carries -> 1 wait]
    v_mad_co_u64_u32  v[\a0:\a1], s[16:17], \x0, \y3, v[\a0:\a1]
    v_mad_co_u64_u32  v[\a0:\a1], s[18:19], \x1, \y2, v[\a0:\a1]
    v_mad_co_u64_u32  v[\a0:\a1], s[20:21], \x2, \y1, v[\a0:\a1]
    v_mad_co_u64_u32  v[\a0:\a1], s[22:23], \x3, \y0, v[\a0:\a1]
    M_FLUSH_AND_SHIFT \z3, \a0, \a1, \a2, 4

    // col 4: (1,3), (2,2), (3,1) [3 carries -> 1 wait]
    v_mad_co_u64_u32  v[\a0:\a1], s[16:17], \x1, \y3, v[\a0:\a1]
    v_mad_co_u64_u32  v[\a0:\a1], s[18:19], \x2, \y2, v[\a0:\a1]
    v_mad_co_u64_u32  v[\a0:\a1], s[20:21], \x3, \y1, v[\a0:\a1]
    M_FLUSH_AND_SHIFT \z4, \a0, \a1, \a2, 3

    // col 5: (2,3), (3,2) [2 carries -> 1 wait]
    v_mad_co_u64_u32  v[\a0:\a1], s[16:17], \x2, \y3, v[\a0:\a1]
    v_mad_co_u64_u32  v[\a0:\a1], s[18:19], \x3, \y2, v[\a0:\a1]
    M_FLUSH_AND_SHIFT \z5, \a0, \a1, \a2, 2

    // col 6: (3,3) — max product (2^128-1)^2 < 2^256 so cannot carry out of 64b
    v_mad_co_u64_u32 v[\a0:\a1], null, \x3, \y3, v[\a0:\a1]
    v_mov_b32_e32    \z6, v\a0
    v_mov_b32_e32    \z7, v\a1
.endm

// 4x4 Column-Wise Batched Comba Squaring (10 x v_mad_co_u64_u32, ONLY 3 HOT WAITS!)
// Outputs: CONTIGUOUS register indices z0..z7 (e.g. 28,29,30,31,32,33,34,35)
.macro M_SQR4 x0,x1,x2,x3, z0,z1,z2,z3,z4,z5,z6,z7, a0,a1,a2, done_lbl
    // Phase A: 6 off-diagonal products i < j into v\z1..v\z6
    v_mad_co_u64_u32  v[\a0:\a1], null, \x0, \x1, 0
    v_mov_b32_e32     v\z1, v\a0
    v_mov_b32_e32     v\a0, v\a1
    v_mov_b32_e32     v\a1, 0
    v_mov_b32_e32     \a2,  0

    v_mad_co_u64_u32  v[\a0:\a1], null, \x0, \x2, v[\a0:\a1]
    v_mov_b32_e32     v\z2, v\a0
    v_mov_b32_e32     v\a0, v\a1
    v_mov_b32_e32     v\a1, 0

    v_mad_co_u64_u32  v[\a0:\a1], null,     \x0, \x3, v[\a0:\a1]
    v_mad_co_u64_u32  v[\a0:\a1], s[16:17], \x1, \x2, v[\a0:\a1]
    M_FLUSH_AND_SHIFT v\z3, \a0, \a1, \a2, 1

    v_mad_co_u64_u32  v[\a0:\a1], s[16:17], \x1, \x3, v[\a0:\a1]
    M_FLUSH_AND_SHIFT v\z4, \a0, \a1, \a2, 1

    v_mad_co_u64_u32  v[\a0:\a1], null, \x2, \x3, v[\a0:\a1]
    v_mov_b32_e32     v\z5, v\a0
    v_mov_b32_e32     v\z6, v\a1

    // Phase B: Double z1..z6 by 1 bit into z1..z7 + zero z0 (0 carry flags, 0 waits)
    v_lshrrev_b32_e32 v\z7, 31, v\z6
    v_alignbit_b32    v\z6, v\z6, v\z5, 31
    v_alignbit_b32    v\z5, v\z5, v\z4, 31
    v_alignbit_b32    v\z4, v\z4, v\z3, 31
    v_alignbit_b32    v\z3, v\z3, v\z2, 31
    v_alignbit_b32    v\z2, v\z2, v\z1, 31
    v_lshlrev_b32_e32 v\z1, 1,    v\z1
    v_mov_b32_e32     v\z0, 0

    // Phase C: All 4 diagonal squares IN-PLACE in 1 parallel batch -> 1 WAIT!
    v_mad_co_u64_u32    v[\z0:\z1], s[16:17], \x0, \x0, v[\z0:\z1]
    v_mad_co_u64_u32    v[\z2:\z3], s[18:19], \x1, \x1, v[\z2:\z3]
    v_mad_co_u64_u32    v[\z4:\z5], s[20:21], \x2, \x2, v[\z4:\z5]
    v_mad_co_u64_u32    v[\z6:\z7], null,     \x3, \x3, v[\z6:\z7]
    s_wait_alu          depctr_va_sdst(0)
    // Fold 3 carry bits into z2, z4, z6 -> secondary carries in disjoint s[22:23], s[24:25], vcc
    v_add_co_ci_u32_e64 v\z2, s[22:23], 0, v\z2, s[16:17]
    v_add_co_ci_u32_e64 v\z4, s[24:25], 0, v\z4, s[18:19]
    v_add_co_ci_u32_e64 v\z6, vcc,      0, v\z6, s[20:21]
    // Combine into s[26:27] (disjoint from s[16:21] used by next M_SQR4!)
    s_or_b64            s[26:27], s[22:23], s[24:25]
    s_or_b64            s[26:27], s[26:27], vcc
    s_and_b64           s[26:27], s[26:27], exec
    s_cbranch_scc0      \done_lbl

    // Cold exact ripple (~4e-8 prob): ripple s[22:23]->z3..z7, s[24:25]->z5..z7, vcc->z7
    s_mov_b64           s[26:27], vcc
    s_wait_alu          depctr_sa_sdst(0) & depctr_va_sdst(0)
    v_add_co_ci_u32_e64 v\z3, vcc, 0, v\z3, s[22:23]
    v_cndmask_b32_e64   v\a0, 0, 1, s[24:25]
    v_cndmask_b32_e64   v\a1, 0, 1, s[26:27]
    s_wait_alu          depctr_va_vcc(0)
    v_add_co_ci_u32_e32 v\z4, vcc, 0,    v\z4, vcc
    s_wait_alu          depctr_va_vcc(0)
    v_add_co_ci_u32_e32 v\z5, vcc, v\a0, v\z5, vcc
    s_wait_alu          depctr_va_vcc(0)
    v_add_co_ci_u32_e32 v\z6, vcc, 0,    v\z6, vcc
    s_wait_alu          depctr_va_vcc(0)
    v_add_co_ci_u32_e32 v\z7, vcc, v\a1, v\z7, vcc
\done_lbl:
.endm

// ============================================================================
// Shared Macro: M_FE_REDUCE_512 (Wave64 1-Pass Combined Pipelined Solinas)
//
// Exact Solinas reduction mod secp256k1 p = 2^256 - 2^32 - 977.
// 100% bit-exact match to fe_reduce_512 in kng_vk_walk_i64.comp!
//
// Inputs:  t0..t15 in distinct VGPRs strictly >= v11 (t0 may be v11).
// Outputs: r0..r7 written directly into v0..v7, then returns via s_setpc_b64.
// ============================================================================
.macro M_FE_REDUCE_512 t0,t1,t2,t3,t4,t5,t6,t7, t8,t9,t10,t11,t12,t13,t14,t15, ripple_lbl, stage4_lbl, done_lbl
    // Stage 1: Pre-add u[1..6] = t[1..6] + t[8..13] into 6 Wave64 carry regs
    // (s[16:17]..s[24:25], vcc) + load s27 = 977 (pair s[26:27] stays constant!)
    s_mov_b32         s27, 977
    v_add_co_u32      \t1, s[16:17], \t1, \t8
    v_add_co_u32      \t2, s[18:19], \t2, \t9
    v_add_co_u32      \t3, s[20:21], \t3, \t10
    v_add_co_u32      \t4, s[22:23], \t4, \t11
    v_add_co_u32      \t5, s[24:25], \t5, \t12
    v_add_co_u32      \t6, vcc,      \t6, \t13
    v_mov_b32_e32     v0, \t0
    v_mov_b32_e32     v1, 0
    // WAIT #1 (hidden behind 6 adds + 2 movs -> 0 stall cycles!)
    s_wait_alu        depctr_sa_sdst(0) & depctr_va_sdst(0) & depctr_va_vcc(0)

    // Stage 2: All 8 MAD64s `q_k = 977 * t_{k+8} + u_k + (k_k << 32)`
    // Compute u7 = t7 + t14 into s[16:17] right after q1 consumes s[16:17],
    // hiding its latency completely behind q2..q6 (5 x 4-cycle MAD64s = 20+ cycles)!
    v_mad_co_u64_u32  v[0:1], null, s27, \t8,  v[0:1]
    v_mov_b32_e32     \t0, v1

    v_mov_b32_e32     v1, \t1
    v_cndmask_b32_e64 v2, 0, 1, s[16:17]
    v_add_co_u32      \t7, s[16:17], \t7, \t14      // u7, k7 in s[16:17] (hidden behind q1..q6!)
    v_mad_co_u64_u32  v[1:2], null, s27, \t9,  v[1:2]
    v_mov_b32_e32     \t1, v2

    v_mov_b32_e32     v2, \t2
    v_cndmask_b32_e64 v3, 0, 1, s[18:19]
    v_mad_co_u64_u32  v[2:3], null, s27, \t10, v[2:3]
    v_mov_b32_e32     \t2, v3

    v_mov_b32_e32     v3, \t3
    v_cndmask_b32_e64 v4, 0, 1, s[20:21]
    v_mad_co_u64_u32  v[3:4], null, s27, \t11, v[3:4]
    v_mov_b32_e32     \t3, v4

    v_mov_b32_e32     v4, \t4
    v_cndmask_b32_e64 v5, 0, 1, s[22:23]
    v_mad_co_u64_u32  v[4:5], null, s27, \t12, v[4:5]
    v_mov_b32_e32     \t4, v5

    v_mov_b32_e32     v5, \t5
    v_cndmask_b32_e64 v6, 0, 1, s[24:25]
    v_mad_co_u64_u32  v[5:6], null, s27, \t13, v[5:6]
    v_mov_b32_e32     \t5, v6

    v_mov_b32_e32     v6, \t6
    v_cndmask_b32_e64 v7, 0, 1, vcc
    v_mad_co_u64_u32  v[6:7], null, s27, \t14, v[6:7]
    v_mov_b32_e32     \t6, v7

    v_mov_b32_e32     v7, \t7
    // WAIT #2: s[16:17] was written 20+ cycles ago -> 0 stall cycles!
    s_wait_alu        depctr_va_sdst(0)
    v_cndmask_b32_e64 v8, 0, 1, s[16:17]
    v_mad_co_u64_u32  v[7:8], null, s27, \t15, v[7:8]

    // Stage 3: Add q[0..5]_hi (<= 978) into v1..v6 in 1 parallel batch -> 1 WAIT!
    v_add_co_u32      v1, s[16:17], v1, \t0
    v_add_co_u32      v2, s[18:19], v2, \t1
    v_add_co_u32      v3, s[20:21], v3, \t2
    v_add_co_u32      v4, s[22:23], v4, \t3
    v_add_co_u32      v5, s[24:25], v5, \t4
    v_add_co_u32      v6, vcc,      v6, \t5
    // WAIT #3 (hidden behind 6 independent adds -> 0 stall cycles!)
    s_wait_alu        depctr_va_sdst(0) & depctr_va_vcc(0)

    // Fold carry bits into v2..v6 in-place (each reads its own pair before writing!)
    // AND fuse v7 += q6_hi(\t6) + c(v6)[vcc] in ONE instruction -> carry(v7) in vcc!
    v_add_co_ci_u32_e64 v2, s[16:17], 0,   v2, s[16:17]
    v_add_co_ci_u32_e64 v3, s[18:19], 0,   v3, s[18:19]
    v_add_co_ci_u32_e64 v4, s[20:21], 0,   v4, s[20:21]
    v_add_co_ci_u32_e64 v5, s[22:23], 0,   v5, s[22:23]
    v_add_co_ci_u32_e64 v6, s[24:25], 0,   v6, s[24:25]
    v_add_co_ci_u32_e64 v7, vcc,      \t6, v7, vcc

    // 5 non-clobbering SALU zero-checks on s[16:17]..s[24:25] (0 in inactive lanes!)
    // Execute on SALU while vcc retires, hiding WAIT #4 completely; hot path falls through!
    s_cmp_lg_u64        s[16:17], 0
    s_cbranch_scc1      \ripple_lbl
    s_cmp_lg_u64        s[18:19], 0
    s_cbranch_scc1      \ripple_lbl
    s_cmp_lg_u64        s[20:21], 0
    s_cbranch_scc1      \ripple_lbl
    s_cmp_lg_u64        s[22:23], 0
    s_cbranch_scc1      \ripple_lbl
    s_cmp_lg_u64        s[24:25], 0
    s_cbranch_scc1      \ripple_lbl

\stage4_lbl:
    // Stage 4: hi = c_hi_combined(v8) + t15 + carry(v7)[vcc]
    // WAIT #4 (vcc already retired behind SALU checks -> 0 stall cycles!)
    s_wait_alu          depctr_va_vcc(0)
    v_add_co_ci_u32_e32 v8, vcc, v8, \t15, vcc      // hi_lo -> v8, hi_hi -> vcc
    v_mov_b32_e32       v10, v0                     // hide vcc latency
    // WAIT #5
    s_wait_alu          depctr_va_vcc(0)
    v_cndmask_b32_e64   v9,  0, 1,   vcc            // hi_hi (0 or 1)
    v_cndmask_b32_e64   v11, 0, s27, vcc            // hi_hi ? 977 : 0
    v_mad_co_u64_u32    v[10:11], null, s27, v8, v[10:11]
    v_mov_b32_e32       v0, v10                     // r0 = uint(f); v11 = f >> 32

    // f2 = (f >> 32)[v11] + r1[v1] + hi[v8 + (v9 << 32)]
    v_add_co_u32        v1, s[16:17], v1, v11
    v_add_co_u32        v1, s[18:19], v1, v8
    // WAIT #6
    s_wait_alu          depctr_va_sdst(0)
    v_add_co_ci_u32_e64 v9, null, 0, v9, s[16:17]
    v_add_co_ci_u32_e64 v9, null, 0, v9, s[18:19]   // c32 in v9 (0, 1, or 2)

    // Step 4: Branchless r2 += c32; skip cold ripple when ALL 64 active lanes == 0
    v_add_co_u32        v2, vcc, v2, v9
    s_and_b64           s[16:17], vcc, exec         // s[26:27] (s27=977) untouched!
    s_cbranch_scc0      \done_lbl

    // Cold path (~1.5e-8 prob): ripple per-lane carry in vcc through r3..r7
    s_wait_alu          depctr_va_vcc(0)
    v_add_co_ci_u32_e32 v3, vcc, 0, v3, vcc
    s_wait_alu          depctr_va_vcc(0)
    v_add_co_ci_u32_e32 v4, vcc, 0, v4, vcc
    s_wait_alu          depctr_va_vcc(0)
    v_add_co_ci_u32_e32 v5, vcc, 0, v5, vcc
    s_wait_alu          depctr_va_vcc(0)
    v_add_co_ci_u32_e32 v6, vcc, 0, v6, vcc
    s_wait_alu          depctr_va_vcc(0)
    v_add_co_ci_u32_e32 v7, vcc, 0, v7, vcc
    s_and_b64           s[16:17], vcc, exec
    s_cbranch_scc0      \done_lbl

    // Ultra-cold final Solinas fold: lanes with vcc=1 add (977 + 2^32)
    s_wait_alu          depctr_va_vcc(0)
    v_cndmask_b32_e64   v8, 0, s27, vcc             // 977 if carry else 0
    v_cndmask_b32_e64   v9, 0, 1,   vcc             // 1 if carry else 0
    v_add_co_u32        v0, vcc, v0, v8
    s_wait_alu          depctr_va_vcc(0)
    v_add_co_ci_u32_e32 v1, vcc, v1, v9, vcc
    s_wait_alu          depctr_va_vcc(0)
    v_add_co_ci_u32_e32 v2, vcc, 0,  v2, vcc
    s_wait_alu          depctr_va_vcc(0)
    v_add_co_ci_u32_e32 v3, vcc, 0,  v3, vcc
    s_wait_alu          depctr_va_vcc(0)
    v_add_co_ci_u32_e32 v4, vcc, 0,  v4, vcc
    s_wait_alu          depctr_va_vcc(0)
    v_add_co_ci_u32_e32 v5, vcc, 0,  v5, vcc
    s_wait_alu          depctr_va_vcc(0)
    v_add_co_ci_u32_e32 v6, vcc, 0,  v6, vcc
    s_wait_alu          depctr_va_vcc(0)
    v_add_co_ci_u32_e32 v7, vcc, 0,  v7, vcc

\done_lbl:
    // Drain any pending hazards before return (0 stalls; matches LLVM GFX12 callee ABI)
    s_wait_alu          depctr_sa_sdst(0) & depctr_va_sdst(0) & depctr_va_vcc(0)
    s_setpc_b64         s[30:31]

\ripple_lbl:
    // Out-of-line ultra-rare (~2e-14 prob) Stage 3 ripple:
    // First fold c(v7)[vcc] into v8, then ripple s[16:17]->v3 .. s[24:25]->v7
    // leaving final carry-out of v7 in vcc for \stage4_lbl!
    s_wait_alu          depctr_va_sdst(0) & depctr_va_vcc(0)
    v_add_co_ci_u32_e64 v8,  null, 0, v8, vcc
    v_add_co_ci_u32_e64 v3,  vcc,  0, v3, s[16:17]
    v_cndmask_b32_e64   v9,  0, 1, s[18:19]
    v_cndmask_b32_e64   v10, 0, 1, s[20:21]
    v_cndmask_b32_e64   v11, 0, 1, s[22:23]
    s_wait_alu          depctr_va_vcc(0)
    v_add_co_ci_u32_e32 v4,  vcc, v9,  v4, vcc
    v_cndmask_b32_e64   v9,  0, 1, s[24:25]
    s_wait_alu          depctr_va_vcc(0)
    v_add_co_ci_u32_e32 v5,  vcc, v10, v5, vcc
    s_wait_alu          depctr_va_vcc(0)
    v_add_co_ci_u32_e32 v6,  vcc, v11, v6, vcc
    s_wait_alu          depctr_va_vcc(0)
    v_add_co_ci_u32_e32 v7,  vcc, v9,  v7, vcc
    s_branch            \stage4_lbl
.endm

// ============================================================================
// 1. kng_rdna4_fe_mul_comba (v0..v7 x v8..v15 -> v0..v7, Wave64)
//    64-mul batched column-wise Comba + 1-Pass Pipelined M_FE_REDUCE_512
//    Register map: a=v0..v7, b=v8..v15, acc=v16..v18, t0..t15=v19..v34 (35 VGPRs)
// ============================================================================
.globl  kng_rdna4_fe_mul_comba
.hidden kng_rdna4_fe_mul_comba
.p2align 6
.type   kng_rdna4_fe_mul_comba,@function
kng_rdna4_fe_mul_comba:
    // col 0: (0,0)
    v_mad_co_u64_u32 v[16:17], null, v0, v8, 0
    v_mov_b32_e32    v19, v16
    v_mov_b32_e32    v16, v17
    v_mov_b32_e32    v17, 0
    v_mov_b32_e32    v18, 0

    // col 1: (0,1) [v17==0 -> no carry], (1,0) [1 carry]
    v_mad_co_u64_u32  v[16:17], null,     v0, v9, v[16:17]
    v_mad_co_u64_u32  v[16:17], s[16:17], v1, v8, v[16:17]
    M_FLUSH_AND_SHIFT v20, 16, 17, v18, 1

    // col 2: (0,2), (1,1), (2,0)
    v_mad_co_u64_u32  v[16:17], s[16:17], v0, v10, v[16:17]
    v_mad_co_u64_u32  v[16:17], s[18:19], v1, v9,  v[16:17]
    v_mad_co_u64_u32  v[16:17], s[20:21], v2, v8,  v[16:17]
    M_FLUSH_AND_SHIFT v21, 16, 17, v18, 3

    // col 3: (0,3), (1,2), (2,1), (3,0)
    v_mad_co_u64_u32  v[16:17], s[16:17], v0, v11, v[16:17]
    v_mad_co_u64_u32  v[16:17], s[18:19], v1, v10, v[16:17]
    v_mad_co_u64_u32  v[16:17], s[20:21], v2, v9,  v[16:17]
    v_mad_co_u64_u32  v[16:17], s[22:23], v3, v8,  v[16:17]
    M_FLUSH_AND_SHIFT v22, 16, 17, v18, 4

    // col 4: (0,4), (1,3), (2,2), (3,1), (4,0)
    v_mad_co_u64_u32  v[16:17], s[16:17], v0, v12, v[16:17]
    v_mad_co_u64_u32  v[16:17], s[18:19], v1, v11, v[16:17]
    v_mad_co_u64_u32  v[16:17], s[20:21], v2, v10, v[16:17]
    v_mad_co_u64_u32  v[16:17], s[22:23], v3, v9,  v[16:17]
    v_mad_co_u64_u32  v[16:17], s[24:25], v4, v8,  v[16:17]
    M_FLUSH_AND_SHIFT v23, 16, 17, v18, 5

    // col 5: (0,5), (1,4), (2,3), (3,2), (4,1), (5,0)
    v_mad_co_u64_u32  v[16:17], s[16:17], v0, v13, v[16:17]
    v_mad_co_u64_u32  v[16:17], s[18:19], v1, v12, v[16:17]
    v_mad_co_u64_u32  v[16:17], s[20:21], v2, v11, v[16:17]
    v_mad_co_u64_u32  v[16:17], s[22:23], v3, v10, v[16:17]
    v_mad_co_u64_u32  v[16:17], s[24:25], v4, v9,  v[16:17]
    v_mad_co_u64_u32  v[16:17], s[26:27], v5, v8,  v[16:17]
    M_FLUSH_AND_SHIFT v24, 16, 17, v18, 6

    // col 6: (0,6), (1,5), (2,4), (3,3), (4,2), (5,1), (6,0) [7 carries -> 1 wait!]
    v_mad_co_u64_u32  v[16:17], s[16:17], v0, v14, v[16:17]
    v_mad_co_u64_u32  v[16:17], s[18:19], v1, v13, v[16:17]
    v_mad_co_u64_u32  v[16:17], s[20:21], v2, v12, v[16:17]
    v_mad_co_u64_u32  v[16:17], s[22:23], v3, v11, v[16:17]
    v_mad_co_u64_u32  v[16:17], s[24:25], v4, v10, v[16:17]
    v_mad_co_u64_u32  v[16:17], s[26:27], v5, v9,  v[16:17]
    v_mad_co_u64_u32  v[16:17], vcc,      v6, v8,  v[16:17]
    M_FLUSH_AND_SHIFT v25, 16, 17, v18, 7

    // col 7: (0,7)..(7,0) [8 carries = 4 + 4 sub-batches]
    v_mad_co_u64_u32    v[16:17], s[16:17], v0, v15, v[16:17]
    v_mad_co_u64_u32    v[16:17], s[18:19], v1, v14, v[16:17]
    v_mad_co_u64_u32    v[16:17], s[20:21], v2, v13, v[16:17]
    v_mad_co_u64_u32    v[16:17], s[22:23], v3, v12, v[16:17]
    s_wait_alu          depctr_va_sdst(0)
    v_add_co_ci_u32_e64 v18, null, 0, v18, s[16:17]
    v_add_co_ci_u32_e64 v18, null, 0, v18, s[18:19]
    v_add_co_ci_u32_e64 v18, null, 0, v18, s[20:21]
    v_add_co_ci_u32_e64 v18, null, 0, v18, s[22:23]
    v_mad_co_u64_u32    v[16:17], s[16:17], v4, v11, v[16:17]
    v_mad_co_u64_u32    v[16:17], s[18:19], v5, v10, v[16:17]
    v_mad_co_u64_u32    v[16:17], s[20:21], v6, v9,  v[16:17]
    v_mad_co_u64_u32    v[16:17], s[22:23], v7, v8,  v[16:17]
    M_FLUSH_AND_SHIFT   v26, 16, 17, v18, 4

    // col 8: (1,7), (2,6), (3,5), (4,4), (5,3), (6,2), (7,1) [7 carries -> 1 wait!]
    v_mad_co_u64_u32  v[16:17], s[16:17], v1, v15, v[16:17]
    v_mad_co_u64_u32  v[16:17], s[18:19], v2, v14, v[16:17]
    v_mad_co_u64_u32  v[16:17], s[20:21], v3, v13, v[16:17]
    v_mad_co_u64_u32  v[16:17], s[22:23], v4, v12, v[16:17]
    v_mad_co_u64_u32  v[16:17], s[24:25], v5, v11, v[16:17]
    v_mad_co_u64_u32  v[16:17], s[26:27], v6, v10, v[16:17]
    v_mad_co_u64_u32  v[16:17], vcc,      v7, v9,  v[16:17]
    M_FLUSH_AND_SHIFT v27, 16, 17, v18, 7

    // col 9: (2,7), (3,6), (4,5), (5,4), (6,3), (7,2)
    v_mad_co_u64_u32  v[16:17], s[16:17], v2, v15, v[16:17]
    v_mad_co_u64_u32  v[16:17], s[18:19], v3, v14, v[16:17]
    v_mad_co_u64_u32  v[16:17], s[20:21], v4, v13, v[16:17]
    v_mad_co_u64_u32  v[16:17], s[22:23], v5, v12, v[16:17]
    v_mad_co_u64_u32  v[16:17], s[24:25], v6, v11, v[16:17]
    v_mad_co_u64_u32  v[16:17], s[26:27], v7, v10, v[16:17]
    M_FLUSH_AND_SHIFT v28, 16, 17, v18, 6

    // col 10: (3,7), (4,6), (5,5), (6,4), (7,3)
    v_mad_co_u64_u32  v[16:17], s[16:17], v3, v15, v[16:17]
    v_mad_co_u64_u32  v[16:17], s[18:19], v4, v14, v[16:17]
    v_mad_co_u64_u32  v[16:17], s[20:21], v5, v13, v[16:17]
    v_mad_co_u64_u32  v[16:17], s[22:23], v6, v12, v[16:17]
    v_mad_co_u64_u32  v[16:17], s[24:25], v7, v11, v[16:17]
    M_FLUSH_AND_SHIFT v29, 16, 17, v18, 5

    // col 11: (4,7), (5,6), (6,5), (7,4)
    v_mad_co_u64_u32  v[16:17], s[16:17], v4, v15, v[16:17]
    v_mad_co_u64_u32  v[16:17], s[18:19], v5, v14, v[16:17]
    v_mad_co_u64_u32  v[16:17], s[20:21], v6, v13, v[16:17]
    v_mad_co_u64_u32  v[16:17], s[22:23], v7, v12, v[16:17]
    M_FLUSH_AND_SHIFT v30, 16, 17, v18, 4

    // col 12: (5,7), (6,6), (7,5)
    v_mad_co_u64_u32  v[16:17], s[16:17], v5, v15, v[16:17]
    v_mad_co_u64_u32  v[16:17], s[18:19], v6, v14, v[16:17]
    v_mad_co_u64_u32  v[16:17], s[20:21], v7, v13, v[16:17]
    M_FLUSH_AND_SHIFT v31, 16, 17, v18, 3

    // col 13: (6,7), (7,6)
    v_mad_co_u64_u32  v[16:17], s[16:17], v6, v15, v[16:17]
    v_mad_co_u64_u32  v[16:17], s[18:19], v7, v14, v[16:17]
    M_FLUSH_AND_SHIFT v32, 16, 17, v18, 2

    // col 14: (7,7) — product < 2^512 so cannot carry out of 64 bits
    v_mad_co_u64_u32 v[16:17], null, v7, v15, v[16:17]
    v_mov_b32_e32    v33, v16
    v_mov_b32_e32    v34, v17

    M_FE_REDUCE_512 v19,v20,v21,v22,v23,v24,v25,v26, v27,v28,v29,v30,v31,v32,v33,v34, .Lmul_comba_rip, .Lmul_comba_s4, .Lmul_comba_done
.Lmul_comba_end:
.size kng_rdna4_fe_mul_comba, .Lmul_comba_end - kng_rdna4_fe_mul_comba

// ============================================================================
// 2. kng_rdna4_fe_sqr_comba (v0..v7 -> v0..v7, Wave64)
//    36-mul batched Comba squaring + Parallel In-Place Diagonals + 1-Pass Reduce
//    Register map: a=v0..v7, acc=v8..v10, t0..t15=v11..v26 (27 VGPRs)
// ============================================================================
.globl  kng_rdna4_fe_sqr_comba
.hidden kng_rdna4_fe_sqr_comba
.p2align 6
.type   kng_rdna4_fe_sqr_comba,@function
kng_rdna4_fe_sqr_comba:
    // Phase A: 28 off-diagonal products (0 <= i < j <= 7) into t1..t14 (v12..v25)
    v_mad_co_u64_u32  v[8:9], null, v0, v1, 0
    v_mov_b32_e32     v12, v8
    v_mov_b32_e32     v8,  v9
    v_mov_b32_e32     v9,  0
    v_mov_b32_e32     v10, 0

    v_mad_co_u64_u32  v[8:9], null, v0, v2, v[8:9]
    v_mov_b32_e32     v13, v8
    v_mov_b32_e32     v8,  v9
    v_mov_b32_e32     v9,  0

    v_mad_co_u64_u32  v[8:9], null,     v0, v3, v[8:9]
    v_mad_co_u64_u32  v[8:9], s[16:17], v1, v2, v[8:9]
    M_FLUSH_AND_SHIFT v14, 8, 9, v10, 1

    v_mad_co_u64_u32  v[8:9], s[16:17], v0, v4, v[8:9]
    v_mad_co_u64_u32  v[8:9], s[18:19], v1, v3, v[8:9]
    M_FLUSH_AND_SHIFT v15, 8, 9, v10, 2

    v_mad_co_u64_u32  v[8:9], s[16:17], v0, v5, v[8:9]
    v_mad_co_u64_u32  v[8:9], s[18:19], v1, v4, v[8:9]
    v_mad_co_u64_u32  v[8:9], s[20:21], v2, v3, v[8:9]
    M_FLUSH_AND_SHIFT v16, 8, 9, v10, 3

    v_mad_co_u64_u32  v[8:9], s[16:17], v0, v6, v[8:9]
    v_mad_co_u64_u32  v[8:9], s[18:19], v1, v5, v[8:9]
    v_mad_co_u64_u32  v[8:9], s[20:21], v2, v4, v[8:9]
    M_FLUSH_AND_SHIFT v17, 8, 9, v10, 3

    v_mad_co_u64_u32  v[8:9], s[16:17], v0, v7, v[8:9]
    v_mad_co_u64_u32  v[8:9], s[18:19], v1, v6, v[8:9]
    v_mad_co_u64_u32  v[8:9], s[20:21], v2, v5, v[8:9]
    v_mad_co_u64_u32  v[8:9], s[22:23], v3, v4, v[8:9]
    M_FLUSH_AND_SHIFT v18, 8, 9, v10, 4

    v_mad_co_u64_u32  v[8:9], s[16:17], v1, v7, v[8:9]
    v_mad_co_u64_u32  v[8:9], s[18:19], v2, v6, v[8:9]
    v_mad_co_u64_u32  v[8:9], s[20:21], v3, v5, v[8:9]
    M_FLUSH_AND_SHIFT v19, 8, 9, v10, 3

    v_mad_co_u64_u32  v[8:9], s[16:17], v2, v7, v[8:9]
    v_mad_co_u64_u32  v[8:9], s[18:19], v3, v6, v[8:9]
    v_mad_co_u64_u32  v[8:9], s[20:21], v4, v5, v[8:9]
    M_FLUSH_AND_SHIFT v20, 8, 9, v10, 3

    v_mad_co_u64_u32  v[8:9], s[16:17], v3, v7, v[8:9]
    v_mad_co_u64_u32  v[8:9], s[18:19], v4, v6, v[8:9]
    M_FLUSH_AND_SHIFT v21, 8, 9, v10, 2

    v_mad_co_u64_u32  v[8:9], s[16:17], v4, v7, v[8:9]
    v_mad_co_u64_u32  v[8:9], s[18:19], v5, v6, v[8:9]
    M_FLUSH_AND_SHIFT v22, 8, 9, v10, 2

    v_mad_co_u64_u32  v[8:9], s[16:17], v5, v7, v[8:9]
    M_FLUSH_AND_SHIFT v23, 8, 9, v10, 1

    v_mad_co_u64_u32  v[8:9], null, v6, v7, v[8:9]
    v_mov_b32_e32     v24, v8
    v_mov_b32_e32     v25, v9

    // Phase B: Double t1..t14 (v12..v25) by 1 bit into t1..t15 (v12..v26) + zero t0
    v_lshrrev_b32_e32 v26, 31, v25
    v_alignbit_b32    v25, v25, v24, 31
    v_alignbit_b32    v24, v24, v23, 31
    v_alignbit_b32    v23, v23, v22, 31
    v_alignbit_b32    v22, v22, v21, 31
    v_alignbit_b32    v21, v21, v20, 31
    v_alignbit_b32    v20, v20, v19, 31
    v_alignbit_b32    v19, v19, v18, 31
    v_alignbit_b32    v18, v18, v17, 31
    v_alignbit_b32    v17, v17, v16, 31
    v_alignbit_b32    v16, v16, v15, 31
    v_alignbit_b32    v15, v15, v14, 31
    v_alignbit_b32    v14, v14, v13, 31
    v_alignbit_b32    v13, v13, v12, 31
    v_lshlrev_b32_e32 v12, 1,   v12
    v_mov_b32_e32     v11, 0

    // Phase C: All 8 diagonal squares IN-PLACE into v[11..26] in 1 batch -> 1 WAIT!
    v_mad_co_u64_u32    v[11:12], s[16:17], v0, v0, v[11:12]
    v_mad_co_u64_u32    v[13:14], s[18:19], v1, v1, v[13:14]
    v_mad_co_u64_u32    v[15:16], s[20:21], v2, v2, v[15:16]
    v_mad_co_u64_u32    v[17:18], s[22:23], v3, v3, v[17:18]
    v_mad_co_u64_u32    v[19:20], s[24:25], v4, v4, v[19:20]
    v_mad_co_u64_u32    v[21:22], vcc,      v5, v5, v[21:22]
    v_mad_co_u64_u32    v[23:24], s[26:27], v6, v6, v[23:24]
    v_mad_co_u64_u32    v[25:26], null,     v7, v7, v[25:26]
    s_wait_alu          depctr_va_sdst(0) & depctr_va_vcc(0)

    // Fold 7 carries in-place into even limbs t2,t4,t6,t8,t10,t12,t14 (0 pair hazards!)
    v_add_co_ci_u32_e64 v13, s[16:17], 0, v13, s[16:17]
    v_add_co_ci_u32_e64 v15, s[18:19], 0, v15, s[18:19]
    v_add_co_ci_u32_e64 v17, s[20:21], 0, v17, s[20:21]
    v_add_co_ci_u32_e64 v19, s[22:23], 0, v19, s[22:23]
    v_add_co_ci_u32_e64 v21, s[24:25], 0, v21, s[24:25]
    v_add_co_ci_u32_e64 v23, vcc,      0, v23, vcc
    v_add_co_ci_u32_e64 v25, s[26:27], 0, v25, s[26:27]

    // Non-clobbering SALU zero checks (hot path falls straight through!)
    s_cmp_lg_u64        s[26:27], 0
    s_cbranch_scc1      .Lsqr_comba_diag_cold
    s_or_b64            s[26:27], s[16:17], s[18:19]
    s_or_b64            s[26:27], s[26:27], s[20:21]
    s_or_b64            s[26:27], s[26:27], s[22:23]
    s_or_b64            s[26:27], s[26:27], s[24:25]
    s_or_b64            s[26:27], s[26:27], vcc
    s_and_b64           s[26:27], s[26:27], exec
    s_cbranch_scc0      .Lsqr_comba_diag_done
    s_mov_b64           s[26:27], 0                 // restore original c(t14) == 0!

.Lsqr_comba_diag_cold:
    // Cold exact ripple (~1e-7 prob): s[16:17]->t3, s[18:19]->t5, s[20:21]->t7,
    //   s[22:23]->t9, s[24:25]->t11, vcc->t13, s[26:27]->t15
    s_wait_alu          depctr_sa_sdst(0) & depctr_va_sdst(0) & depctr_va_vcc(0)
    v_cndmask_b32_e64   v8,  0, 1, s[18:19]
    v_cndmask_b32_e64   v9,  0, 1, s[20:21]
    v_cndmask_b32_e64   v10, 0, 1, vcc              // save c(t12)[vcc] before overwriting vcc!
    v_add_co_ci_u32_e64 v14, vcc, 0, v14, s[16:17]  // t3 += c(t2)
    s_wait_alu          depctr_va_vcc(0)
    v_add_co_ci_u32_e32 v15, vcc, 0,   v15, vcc     // t4
    s_wait_alu          depctr_va_vcc(0)
    v_add_co_ci_u32_e32 v16, vcc, v8,  v16, vcc     // t5 += c(t4)
    v_cndmask_b32_e64   v8,  0, 1, s[22:23]
    s_wait_alu          depctr_va_vcc(0)
    v_add_co_ci_u32_e32 v17, vcc, 0,   v17, vcc     // t6
    s_wait_alu          depctr_va_vcc(0)
    v_add_co_ci_u32_e32 v18, vcc, v9,  v18, vcc     // t7 += c(t6)
    v_cndmask_b32_e64   v9,  0, 1, s[24:25]
    s_wait_alu          depctr_va_vcc(0)
    v_add_co_ci_u32_e32 v19, vcc, 0,   v19, vcc     // t8
    s_wait_alu          depctr_va_vcc(0)
    v_add_co_ci_u32_e32 v20, vcc, v8,  v20, vcc     // t9 += c(t8)
    v_cndmask_b32_e64   v8,  0, 1, s[26:27]
    s_wait_alu          depctr_va_vcc(0)
    v_add_co_ci_u32_e32 v21, vcc, 0,   v21, vcc     // t10
    s_wait_alu          depctr_va_vcc(0)
    v_add_co_ci_u32_e32 v22, vcc, v9,  v22, vcc     // t11 += c(t10)
    s_wait_alu          depctr_va_vcc(0)
    v_add_co_ci_u32_e32 v23, vcc, 0,   v23, vcc     // t12
    s_wait_alu          depctr_va_vcc(0)
    v_add_co_ci_u32_e32 v24, vcc, v10, v24, vcc     // t13 += c(t12)
    s_wait_alu          depctr_va_vcc(0)
    v_add_co_ci_u32_e32 v25, vcc, 0,   v25, vcc     // t14
    s_wait_alu          depctr_va_vcc(0)
    v_add_co_ci_u32_e32 v26, vcc, v8,  v26, vcc     // t15 += c(t14)

.Lsqr_comba_diag_done:
    M_FE_REDUCE_512 v11,v12,v13,v14,v15,v16,v17,v18, v19,v20,v21,v22,v23,v24,v25,v26, .Lsqr_comba_rip, .Lsqr_comba_s4, .Lsqr_comba_done
.Lsqr_comba_end:
.size kng_rdna4_fe_sqr_comba, .Lsqr_comba_end - kng_rdna4_fe_sqr_comba

// ============================================================================
// 3. kng_rdna4_fe_mul_k1 (v0..v7 x v8..v15 -> v0..v7, Wave64)
//    Pipelined 1-Level Unsigned Subtractive Karatsuba (48 x v_mad_co_u64_u32)
//    Peak VGPRs: v0..v39 (exact 40 VGPRs, ZERO scratch spills!)
// ============================================================================
.globl  kng_rdna4_fe_mul_k1
.hidden kng_rdna4_fe_mul_k1
.p2align 6
.type   kng_rdna4_fe_mul_k1,@function
kng_rdna4_fe_mul_k1:
    // Stage 1: vcc / s[16:17] ping-pong da=|a_hi-a_lo| (v16..v19) & db=|b_hi-b_lo| (v20..v23)
    v_sub_co_u32        v16, vcc,      v4,  v0
    v_sub_co_u32        v20, s[16:17], v12, v8
    s_wait_alu          depctr_va_vcc(0)
    v_sub_co_ci_u32_e32 v17, vcc,      v5,  v1,  vcc
    s_wait_alu          depctr_va_sdst(0)
    v_sub_co_ci_u32_e64 v21, s[16:17], v13, v9,  s[16:17]
    s_wait_alu          depctr_va_vcc(0)
    v_sub_co_ci_u32_e32 v18, vcc,      v6,  v2,  vcc
    s_wait_alu          depctr_va_sdst(0)
    v_sub_co_ci_u32_e64 v22, s[16:17], v14, v10, s[16:17]
    s_wait_alu          depctr_va_vcc(0)
    v_sub_co_ci_u32_e32 v19, vcc,      v7,  v3,  vcc      // br_a in vcc
    s_wait_alu          depctr_va_sdst(0)
    v_sub_co_ci_u32_e64 v23, s[16:17], v15, v11, s[16:17] // br_b in s[16:17]

    // sub_mask = ~(br_a ^ br_b) in s[26:27] on SALU while waiting for vcc & s[16:17]
    s_xor_b64           s[26:27], vcc, s[16:17]
    s_not_b64           s[26:27], s[26:27]
    s_wait_alu          depctr_va_sdst(0) & depctr_va_vcc(0)
    v_cndmask_b32_e64   v24, 0, -1, vcc
    v_cndmask_b32_e64   v25, 0, -1, s[16:17]
    v_xor_b32_e32       v16, v24, v16
    v_xor_b32_e32       v20, v25, v20
    v_xor_b32_e32       v17, v24, v17
    v_xor_b32_e32       v21, v25, v21
    v_xor_b32_e32       v18, v24, v18
    v_xor_b32_e32       v22, v25, v22
    v_xor_b32_e32       v19, v24, v19
    v_xor_b32_e32       v23, v25, v23

    // Add +br_a to v16 and +br_b to v20; skip upper-limb ripple 99.999997% of the time!
    // Use s[24:25] for s_or_b64 so s[16:23] used by M_MUL4 stay 100% SA_SDST-free!
    v_add_co_ci_u32_e32 v16, vcc,      0, v16, vcc
    v_add_co_ci_u32_e64 v20, s[16:17], 0, v20, s[16:17]
    s_or_b64            s[24:25], vcc, s[16:17]
    s_and_b64           s[24:25], s[24:25], exec
    s_cbranch_scc0      .Lmul_k1_abs_done

    // Cold ~3e-8 ripple for da1..da3 and db1..db3
    s_wait_alu          depctr_va_vcc(0)
    v_add_co_ci_u32_e32 v17, vcc,      0, v17, vcc
    s_wait_alu          depctr_va_sdst(0)
    v_add_co_ci_u32_e64 v21, s[16:17], 0, v21, s[16:17]
    s_wait_alu          depctr_va_vcc(0)
    v_add_co_ci_u32_e32 v18, vcc,      0, v18, vcc
    s_wait_alu          depctr_va_sdst(0)
    v_add_co_ci_u32_e64 v22, s[16:17], 0, v22, s[16:17]
    s_wait_alu          depctr_va_vcc(0)
    v_add_co_ci_u32_e32 v19, vcc,      0, v19, vcc
    s_wait_alu          depctr_va_sdst(0)
    v_add_co_ci_u32_e64 v23, null,     0, v23, s[16:17]

.Lmul_k1_abs_done:
    // Stage 2: P = da(v16..v19) * db(v20..v23) -> v32..v39 (acc v24..v26)
    M_MUL4 v16,v17,v18,v19, v20,v21,v22,v23, v32,v33,v34,v35,v36,v37,v38,v39, 24,25,v26

    // Stage 3: L = a_lo(v0..v3) * b_lo(v8..v11) -> v16..v23 (acc v24..v26)
    M_MUL4 v0,v1,v2,v3, v8,v9,v10,v11, v16,v17,v18,v19,v20,v21,v22,v23, 24,25,v26

    // Stage 4: H = a_hi(v4..v7) * b_hi(v12..v15) -> v24..v31 (acc v0..v2)
    M_MUL4 v4,v5,v6,v7, v12,v13,v14,v15, v24,v25,v26,v27,v28,v29,v30,v31, 0,1,v2

    // Stage 5: 3-Way Limb-Pipelined Karatsuba Finish (3 disjoint Wave64 SGPR pairs!)
    //   S = L(v16..v23) + H(v24..v31)     -> v0..v8,  carry in s[16:17]
    //   M = S + (sub_mask ? -P : +P)      -> v0..v8,  carry in s[18:19]
    //   T += M << 128                     -> T[4..7] in v12..v15 (preserving L[4..7]!),
    //                                        T[8..15] in v24..v31, carry in s[20:21]
    // Beat 0: guard Stage 1 s[26:27] SALU write, inv_mask(v9), XOR P0, S[0]
    s_wait_alu          depctr_sa_sdst(0)
    v_cndmask_b32_e64   v9, 0, -1, s[26:27]
    v_xor_b32_e32       v32, v9, v32
    v_add_co_u32        v0, s[16:17], v16, v24
    s_wait_alu          depctr_va_sdst(0)

    // Beat 1: XOR P1, S[1], M[0] (uses s[26:27] as carry-in!)
    v_xor_b32_e32       v33, v9, v33
    v_add_co_ci_u32_e64 v1, s[16:17], v17, v25, s[16:17]
    v_add_co_ci_u32_e64 v0, s[18:19], v0,  v32, s[26:27]
    s_wait_alu          depctr_va_sdst(0)

    // Beat 2: XOR P2, S[2], M[1], T[4] -> v12
    v_xor_b32_e32       v34, v9, v34
    v_add_co_ci_u32_e64 v2,  s[16:17], v18, v26, s[16:17]
    v_add_co_ci_u32_e64 v1,  s[18:19], v1,  v33, s[18:19]
    v_add_co_u32        v12, s[20:21], v20, v0
    s_wait_alu          depctr_va_sdst(0)

    // Beat 3: XOR P3, S[3], M[2], T[5] -> v13
    v_xor_b32_e32       v35, v9, v35
    v_add_co_ci_u32_e64 v3,  s[16:17], v19, v27, s[16:17]
    v_add_co_ci_u32_e64 v2,  s[18:19], v2,  v34, s[18:19]
    v_add_co_ci_u32_e64 v13, s[20:21], v21, v1,  s[20:21]
    s_wait_alu          depctr_va_sdst(0)

    // Beat 4: XOR P4, S[4], M[3], T[6] -> v14
    v_xor_b32_e32       v36, v9, v36
    v_add_co_ci_u32_e64 v4,  s[16:17], v20, v28, s[16:17]
    v_add_co_ci_u32_e64 v3,  s[18:19], v3,  v35, s[18:19]
    v_add_co_ci_u32_e64 v14, s[20:21], v22, v2,  s[20:21]
    s_wait_alu          depctr_va_sdst(0)

    // Beat 5: XOR P5, S[5], M[4], T[7] -> v15
    v_xor_b32_e32       v37, v9, v37
    v_add_co_ci_u32_e64 v5,  s[16:17], v21, v29, s[16:17]
    v_add_co_ci_u32_e64 v4,  s[18:19], v4,  v36, s[18:19]
    v_add_co_ci_u32_e64 v15, s[20:21], v23, v3,  s[20:21]
    s_wait_alu          depctr_va_sdst(0)

    // Beat 6: XOR P6, S[6], M[5], T[8] -> v24
    v_xor_b32_e32       v38, v9, v38
    v_add_co_ci_u32_e64 v6,  s[16:17], v22, v30, s[16:17]
    v_add_co_ci_u32_e64 v5,  s[18:19], v5,  v37, s[18:19]
    v_add_co_ci_u32_e64 v24, s[20:21], v24, v4,  s[20:21]
    s_wait_alu          depctr_va_sdst(0)

    // Beat 7: XOR P7, S[7], M[6], T[9] -> v25
    v_xor_b32_e32       v39, v9, v39
    v_add_co_ci_u32_e64 v7,  s[16:17], v23, v31, s[16:17]
    v_add_co_ci_u32_e64 v6,  s[18:19], v6,  v38, s[18:19]
    v_add_co_ci_u32_e64 v25, s[20:21], v25, v5,  s[20:21]
    s_wait_alu          depctr_va_sdst(0)

    // Beat 8: S[8], M[7], T[10] -> v26
    v_cndmask_b32_e64   v8,  0,        1,   s[16:17]
    v_add_co_ci_u32_e64 v7,  s[18:19], v7,  v39, s[18:19]
    v_add_co_ci_u32_e64 v26, s[20:21], v26, v6,  s[20:21]
    s_wait_alu          depctr_va_sdst(0)

    // Beat 9: M[8], T[11] -> v27
    v_add_co_ci_u32_e64 v8,  null,     v8,  v9, s[18:19]
    v_add_co_ci_u32_e64 v27, s[20:21], v27, v7, s[20:21]
    s_wait_alu          depctr_va_sdst(0)

    // Beat 10: T[12] -> v28; skip T[13..15] carry ripple 99.9999999% of the time!
    v_add_co_ci_u32_e64 v28, vcc, v28, v8, s[20:21]
    s_and_b64           s[24:25], vcc, exec
    s_cbranch_scc0      .Lmul_k1_t_done

    // Cold ~7e-10 ripple into T[13..15] (v29..v31)
    s_wait_alu          depctr_va_vcc(0)
    v_add_co_ci_u32_e32 v29, vcc, 0, v29, vcc
    s_wait_alu          depctr_va_vcc(0)
    v_add_co_ci_u32_e32 v30, vcc, 0, v30, vcc
    s_wait_alu          depctr_va_vcc(0)
    v_add_co_ci_u32_e32 v31, vcc, 0, v31, vcc

.Lmul_k1_t_done:
    // Stage 6: Solinas 512 -> 256 reduction directly into v0..v7
    M_FE_REDUCE_512 v16,v17,v18,v19,v12,v13,v14,v15, v24,v25,v26,v27,v28,v29,v30,v31, .Lmul_k1_rip, .Lmul_k1_s4, .Lmul_k1_done
.Lmul_k1_end:
.size kng_rdna4_fe_mul_k1, .Lmul_k1_end - kng_rdna4_fe_mul_k1

// ============================================================================
// 4. kng_rdna4_fe_sqr_k1 (v0..v7 -> v0..v7, Wave64)
//    Pipelined 1-Level Unsigned Subtractive Karatsuba Squaring (30 x mad64)
//    Peak VGPRs: v0..v35 (36 VGPRs, ZERO scratch spills!)
// ============================================================================
.globl  kng_rdna4_fe_sqr_k1
.hidden kng_rdna4_fe_sqr_k1
.p2align 6
.type   kng_rdna4_fe_sqr_k1,@function
kng_rdna4_fe_sqr_k1:
    // Stage 1: da = |a_hi(v4..v7) - a_lo(v0..v3)| -> v8..v11 (cold skip upper add!)
    v_sub_co_u32        v8,  vcc, v4, v0
    s_wait_alu          depctr_va_vcc(0)
    v_sub_co_ci_u32_e32 v9,  vcc, v5, v1, vcc
    s_wait_alu          depctr_va_vcc(0)
    v_sub_co_ci_u32_e32 v10, vcc, v6, v2, vcc
    s_wait_alu          depctr_va_vcc(0)
    v_sub_co_ci_u32_e32 v11, vcc, v7, v3, vcc
    s_wait_alu          depctr_va_vcc(0)
    v_cndmask_b32_e64   v12, 0, -1, vcc
    v_xor_b32_e32       v8,  v12, v8
    v_xor_b32_e32       v9,  v12, v9
    v_xor_b32_e32       v10, v12, v10
    v_xor_b32_e32       v11, v12, v11
    v_add_co_ci_u32_e32 v8,  vcc, 0, v8, vcc
    s_and_b64           s[26:27], vcc, exec         // disjoint from s[16:25]!
    s_cbranch_scc0      .Lsqr_k1_abs_done
    s_wait_alu          depctr_va_vcc(0)
    v_add_co_ci_u32_e32 v9,  vcc, 0, v9,  vcc
    s_wait_alu          depctr_va_vcc(0)
    v_add_co_ci_u32_e32 v10, vcc, 0, v10, vcc
    s_wait_alu          depctr_va_vcc(0)
    v_add_co_ci_u32_e32 v11, vcc, 0, v11, vcc

.Lsqr_k1_abs_done:
    // Stage 2: P = da(v8..v11)^2 -> v28..v35 (acc v12..v14; da dead after)
    M_SQR4 v8,v9,v10,v11, 28,29,30,31,32,33,34,35, 12,13,v14, .Lsqr_k1_p_done

    // Stage 3: L = a_lo(v0..v3)^2 -> v12..v19 (acc v8..v10; a_lo dead after)
    M_SQR4 v0,v1,v2,v3,   12,13,14,15,16,17,18,19,  8,9,v10,  .Lsqr_k1_l_done

    // Stage 4: H = a_hi(v4..v7)^2 -> v20..v27 (acc v8..v10; a_hi dead after)
    M_SQR4 v4,v5,v6,v7,   20,21,22,23,24,25,26,27,  8,9,v10,  .Lsqr_k1_h_done

    // Stage 5: 3-Way Limb-Pipelined Karatsuba Finish (3 disjoint Wave64 SGPR pairs!)
    //   S = L(v12..v19) + H(v20..v27) -> v0..v8,  carry in s[16:17]
    //   M = S - P(v28..v35)           -> v0..v8,  borrow in s[18:19]
    //   T += M << 128                 -> T[4..7] reuses dead P[0..3] (v28..v31!),
    //                                    T[8..15] in v20..v27, carry in s[20:21]
    // Beat 0: S[0]
    v_add_co_u32        v0, s[16:17], v12, v20
    s_wait_alu          depctr_va_sdst(0)

    // Beat 1: S[1], M[0] (consumes P[0] = v28!)
    v_add_co_ci_u32_e64 v1, s[16:17], v13, v21, s[16:17]
    v_sub_co_u32        v0, s[18:19], v0,  v28
    s_wait_alu          depctr_va_sdst(0)

    // Beat 2: S[2], M[1] (consumes v29), T[4] -> v28 (dead P[0]!)
    v_add_co_ci_u32_e64 v2,  s[16:17], v14, v22, s[16:17]
    v_sub_co_ci_u32_e64 v1,  s[18:19], v1,  v29, s[18:19]
    v_add_co_u32        v28, s[20:21], v16, v0
    s_wait_alu          depctr_va_sdst(0)

    // Beat 3: S[3], M[2] (consumes v30), T[5] -> v29 (dead P[1]!)
    v_add_co_ci_u32_e64 v3,  s[16:17], v15, v23, s[16:17]
    v_sub_co_ci_u32_e64 v2,  s[18:19], v2,  v30, s[18:19]
    v_add_co_ci_u32_e64 v29, s[20:21], v17, v1,  s[20:21]
    s_wait_alu          depctr_va_sdst(0)

    // Beat 4: S[4], M[3] (consumes v31), T[6] -> v30 (dead P[2]!)
    v_add_co_ci_u32_e64 v4,  s[16:17], v16, v24, s[16:17]
    v_sub_co_ci_u32_e64 v3,  s[18:19], v3,  v31, s[18:19]
    v_add_co_ci_u32_e64 v30, s[20:21], v18, v2,  s[20:21]
    s_wait_alu          depctr_va_sdst(0)

    // Beat 5: S[5], M[4], T[7] -> v31 (dead P[3]!)
    v_add_co_ci_u32_e64 v5,  s[16:17], v17, v25, s[16:17]
    v_sub_co_ci_u32_e64 v4,  s[18:19], v4,  v32, s[18:19]
    v_add_co_ci_u32_e64 v31, s[20:21], v19, v3,  s[20:21]
    s_wait_alu          depctr_va_sdst(0)

    // Beat 6: S[6], M[5], T[8] -> v20
    v_add_co_ci_u32_e64 v6,  s[16:17], v18, v26, s[16:17]
    v_sub_co_ci_u32_e64 v5,  s[18:19], v5,  v33, s[18:19]
    v_add_co_ci_u32_e64 v20, s[20:21], v20, v4,  s[20:21]
    s_wait_alu          depctr_va_sdst(0)

    // Beat 7: S[7], M[6], T[9] -> v21
    v_add_co_ci_u32_e64 v7,  s[16:17], v19, v27, s[16:17]
    v_sub_co_ci_u32_e64 v6,  s[18:19], v6,  v34, s[18:19]
    v_add_co_ci_u32_e64 v21, s[20:21], v21, v5,  s[20:21]
    s_wait_alu          depctr_va_sdst(0)

    // Beat 8: S[8], M[7], T[10] -> v22
    v_cndmask_b32_e64   v8,  0,        1,   s[16:17]
    v_sub_co_ci_u32_e64 v7,  s[18:19], v7,  v35, s[18:19]
    v_add_co_ci_u32_e64 v22, s[20:21], v22, v6,  s[20:21]
    s_wait_alu          depctr_va_sdst(0)

    // Beat 9: M[8], T[11] -> v23
    v_sub_co_ci_u32_e64 v8,  null,     v8,  0,  s[18:19]
    v_add_co_ci_u32_e64 v23, s[20:21], v23, v7, s[20:21]
    s_wait_alu          depctr_va_sdst(0)

    // Beat 10: T[12] -> v24; skip T[13..15] carry ripple 99.9999999% of the time!
    v_add_co_ci_u32_e64 v24, vcc, v24, v8, s[20:21]
    s_and_b64           s[24:25], vcc, exec
    s_cbranch_scc0      .Lsqr_k1_t_done

    // Cold ~7e-10 ripple into T[13..15] (v25..v27)
    s_wait_alu          depctr_va_vcc(0)
    v_add_co_ci_u32_e32 v25, vcc, 0, v25, vcc
    s_wait_alu          depctr_va_vcc(0)
    v_add_co_ci_u32_e32 v26, vcc, 0, v26, vcc
    s_wait_alu          depctr_va_vcc(0)
    v_add_co_ci_u32_e32 v27, vcc, 0, v27, vcc

.Lsqr_k1_t_done:
    // Stage 6: Solinas 512 -> 256 reduction directly into v0..v7
    M_FE_REDUCE_512 v12,v13,v14,v15,v28,v29,v30,v31, v20,v21,v22,v23,v24,v25,v26,v27, .Lsqr_k1_rip, .Lsqr_k1_s4, .Lsqr_k1_done
.Lsqr_k1_end:
.size kng_rdna4_fe_sqr_k1, .Lsqr_k1_end - kng_rdna4_fe_sqr_k1

.section ".note.GNU-stack","",@progbits
