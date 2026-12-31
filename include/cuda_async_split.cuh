#ifndef KNG_CUDA_ASYNC_SPLIT_CUH
#define KNG_CUDA_ASYNC_SPLIT_CUH

#if defined(_MSC_VER) && !defined(__CUDA_ARCH__) && !defined(__builtin_expect)
#define __builtin_expect(expr, val) (expr)
#endif

/*
 * Breakthrough #3B: Persistent Single-Wave Producer/Consumer SM Split +
 * 1-Lane Consumer SafeGCD30 (`sm_80+`, targeted at `sm_86`/`sm_89`/`sm_120`).
 *
 * Included by `native-solver/src/cuda_backend.cu` immediately after
 * `k_walk_batch_sm61` so all internal Fe256 / PTX / LUT / SoA / DP symbols
 * are already in scope.
 *
 * Design XIII invariants preserved 100% bit-for-bit:
 *  - `num_producer_blocks == ctx->grid_blocks` -> `n_prod_threads` and
 *    `w_pts`/`w_hot128`/`w_shi32`/`w_rare`/`w_meta` layouts are 100% unchanged.
 *  - Every walker executes exact `S = params.steps_per_dispatch` steps with
 *    identical `do_rare`, `emit_dp_cold`, and `step_canon_or_rare_cold` cadence.
 *  - Producer warps double-buffer disjoint halves (`Half 0`: `0..b_half-1`,
 *    `Half 1`: `b_half..2*b_half-1`) with ZERO `__syncthreads()` inside the
 *    `S`-batch loop and ZERO extra live GPRs during the walk (butterfly
 *    `p1` + even-lane `work` stored conflict-free in dynamic SMEM).
 *  - Consumer warps execute exact `2*S - 1` deterministic rounds of 32-way
 *    parallel 1-lane SafeGCD30 (`0` shuffles, `0 B` spills) via lock-free
 *    64-byte L2 mailbox slots (`ld.global.acquire.gpu` / `st.global.release.gpu`)
 *    with bounded `clock64()` + `__nanosleep(32)` WDDM TDR safety guards.
 *  - Host must zero `inv_slots` (and `abort_flag`) via `cudaMemsetAsync` before
 *    launch, call `cuda_async_split_prepare_kernel<BT, MB>()` once at init,
 *    launch with `dyn_smem = kng_async_split_dyn_smem_bytes<BT>()`, and set
 *    `ctx->pref_valid = false` after an async slice so transitions to/from
 *    `k_walk_batch_sm61` are completely clean.
 */

#ifndef KNG_ASYNC_DEFAULT_MAX_WAIT_CYCLES
#define KNG_ASYNC_DEFAULT_MAX_WAIT_CYCLES 120000000ULL
#endif

/* 64-byte (1 L2 cache sector) lock-free Producer<->Consumer mailbox slot. */
struct __align__(64) KngAsyncInvSlot {
    Fe256    val;
    uint32_t seq;
    uint32_t pad[7];
};
static_assert(sizeof(KngAsyncInvSlot) == 64u,
              "KngAsyncInvSlot must be exactly 64 bytes (1 L2 cache sector)");

/* Dynamic SMEM required per Producer/Consumer block:
 *   s_p1_lo[BLOCK_THREADS]      (16 B * BT)
 *   s_p1_hi[BLOCK_THREADS]      (16 B * BT)
 *   s_wk_lo[BLOCK_THREADS / 2]  (16 B * BT / 2)
 *   s_wk_hi[BLOCK_THREADS / 2]  (16 B * BT / 2)
 * Total = 48 B * BLOCK_THREADS (12 KiB @ 256 thr, 24 KiB @ 512 thr), 0 bank conflicts. */
template <uint32_t BLOCK_THREADS>
__host__ __device__ constexpr size_t kng_async_split_dyn_smem_bytes() {
    return (size_t)(3u * BLOCK_THREADS) * sizeof(uint4);
}

#ifndef KNG_CUDA_EXPERIMENTAL_KERNELS
#define KNG_CUDA_EXPERIMENTAL_KERNELS 0
#endif

#if KNG_CUDA_EXPERIMENTAL_KERNELS && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)

/* ==================== GPU-Scope L2 Mailbox Primitives ==================== */

__device__ __forceinline__ uint32_t ld_acq_gpu_u32(const uint32_t *p) {
    uint32_t v;
    asm volatile("ld.global.acquire.gpu.u32 %0, [%1];"
        : "=r"(v)
        : "l"(p)
        : "memory");
    return v;
}

__device__ __forceinline__ void st_rel_gpu_u32(uint32_t *p, uint32_t v) {
    asm volatile("st.global.release.gpu.u32 [%0], %1;"
        :: "l"(p), "r"(v)
        : "memory");
}

__device__ __forceinline__ Fe256 ld_slot_fe256_cg(const Fe256 *p) {
    const uint4 *q = reinterpret_cast<const uint4 *>(p);
    uint4 lo, hi;
    asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];"
        : "=r"(lo.x), "=r"(lo.y), "=r"(lo.z), "=r"(lo.w)
        : "l"(q)
        : "memory");
    asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];"
        : "=r"(hi.x), "=r"(hi.y), "=r"(hi.z), "=r"(hi.w)
        : "l"(q + 1)
        : "memory");
    Fe256 r = {{ lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w }};
    return r;
}

__device__ __forceinline__ void st_slot_fe256_cg(Fe256 *p, const Fe256 &v) {
    uint4 *q = reinterpret_cast<uint4 *>(p);
    asm volatile("st.global.cg.v4.u32 [%0], {%1,%2,%3,%4};"
        :: "l"(q), "r"(v.d[0]), "r"(v.d[1]), "r"(v.d[2]), "r"(v.d[3])
        : "memory");
    asm volatile("st.global.cg.v4.u32 [%0], {%1,%2,%3,%4};"
        :: "l"(q + 1), "r"(v.d[4]), "r"(v.d[5]), "r"(v.d[6]), "r"(v.d[7])
        : "memory");
}

/* ==================== 1-Lane Consumer SafeGCD30 (32-Way/Warp, 0 Shuffles) ==================== */

/* Mathematical parity with `fe_inv_sg30_4L_8way_smem`:
 *  - Returns canonical x^{-1} mod p in [1, p-1], or 0 when x == 0 (mod p).
 *  - All 32 warp lanes invert 32 independent values simultaneously with 0 `__shfl_sync`
 *    and 0 local spills (36 limb regs + 9 tmp regs + ~25 working regs).
 *  - Uses 3-wave ILP branchless PTX divsteps30 tracking full 2x2 matrix [[u,v],[q,r]]
 *    and hi8-signed single-chain /2^30 (d,e) modular updates (0 per-batch sub_p fixup). */
__device__ __forceinline__ Fe256 fe_inv_sg30_1lane(Fe256 a) {
    const int32_t P30[9] = {
        0x3FFFFC2F, 0x3FFFFFFB, 0x3FFFFFFF, 0x3FFFFFFF,
        0x3FFFFFFF, 0x3FFFFFFF, 0x3FFFFFFF, 0x3FFFFFFF, 0xFFFF
    };
    fe_norm_inplace(a);
    const int is_z = fe_is_zero_dev(a) ? 1 : 0;
    if (is_z) {
        a = fe_one_dev();
    }

    int32_t f[9], g[9], d[9], e[9];
    #pragma unroll
    for (int i = 0; i < 9; ++i) f[i] = P30[i];

    g[0] = (int32_t)(a.d[0] & 0x3FFFFFFFu);
    g[1] = (int32_t)(((a.d[0] >> 30) | (a.d[1] << 2)) & 0x3FFFFFFFu);
    g[2] = (int32_t)(((a.d[1] >> 28) | (a.d[2] << 4)) & 0x3FFFFFFFu);
    g[3] = (int32_t)(((a.d[2] >> 26) | (a.d[3] << 6)) & 0x3FFFFFFFu);
    g[4] = (int32_t)(((a.d[3] >> 24) | (a.d[4] << 8)) & 0x3FFFFFFFu);
    g[5] = (int32_t)(((a.d[4] >> 22) | (a.d[5] << 10)) & 0x3FFFFFFFu);
    g[6] = (int32_t)(((a.d[5] >> 20) | (a.d[6] << 12)) & 0x3FFFFFFFu);
    g[7] = (int32_t)(((a.d[6] >> 18) | (a.d[7] << 14)) & 0x3FFFFFFFu);
    g[8] = (int32_t)(a.d[7] >> 16);

    #pragma unroll
    for (int i = 0; i < 9; ++i) d[i] = 0;
    e[0] = 1;
    #pragma unroll
    for (int i = 1; i < 9; ++i) e[i] = 0;

    int32_t delta = 1;

    #pragma unroll 1
    for (int batch = 0; batch < 25; ++batch) {
        if (batch >= 18) {
            const int g_zero = ((g[0] | g[1] | g[2] | g[3] | g[4] | g[5] | g[6] | g[7] | g[8]) == 0);
            if (__all_sync(0xFFFFFFFFu, g_zero)) break;
        }

        /* 3-wave ILP 1-lane PTX divsteps30: full 2x2 transition [[_u, _v], [_q, _r]] in 1 thread! */
#define KNG_DIVSTEP_1L \
    "and.b32 _t, _g, 1;\n\t" \
    "shr.u32 _g0, _g, 1;\n\t" \
    "@_pdgt  sub.u32 _g1, _g, _f;\n\t" \
    "@!_pdgt add.u32 _g1, _g, _f;\n\t" \
    "@_pdgt  sub.u32 _q1, _q, _u;\n\t" \
    "@!_pdgt add.u32 _q1, _q, _u;\n\t" \
    "@_pdgt  sub.u32 _r1, _r, _v;\n\t" \
    "@!_pdgt add.u32 _r1, _r, _v;\n\t" \
    "add.u32 _u2, _u, _u;\n\t" \
    "add.u32 _v2, _v, _v;\n\t" \
    "add.u32 _q2, _q, _q;\n\t" \
    "add.u32 _r2, _r, _r;\n\t" \
    "sub.s32 _ds, 1, _d;\n\t" \
    "add.s32 _dk, _d, 1;\n\t" \
    "setp.ne.u32 _podd, _t, 0;\n\t" \
    "setp.ne.and.u32 _pswap, _t, 0, _pdgt;\n\t" \
    "shr.u32 _g1, _g1, 1;\n\t" \
    "setp.ge.and.s32 _pdgt, _d, 0, !_pswap;\n\t" \
    "selp.s32 _d, _ds, _dk, _pswap;\n\t" \
    "selp.u32 _f, _g, _f, _pswap;\n\t" \
    "selp.u32 _g, _g1, _g0, _podd;\n\t" \
    "selp.u32 _u, _q2, _u2, _pswap;\n\t" \
    "selp.u32 _v, _r2, _v2, _pswap;\n\t" \
    "selp.u32 _q, _q1, _q, _podd;\n\t" \
    "selp.u32 _r, _r1, _r, _podd;\n\t"
#define KNG_DIVSTEP5_1L \
    KNG_DIVSTEP_1L KNG_DIVSTEP_1L KNG_DIVSTEP_1L KNG_DIVSTEP_1L KNG_DIVSTEP_1L

        int32_t d_val = delta;
        uint32_t uu, vv, qq, rr;
        asm(
            "{\n\t"
            ".reg .s32 _d, _ds, _dk;\n\t"
            ".reg .u32 _f, _g, _u, _v, _q, _r, _t, _g0, _g1, _q1, _r1, _u2, _v2, _q2, _r2;\n\t"
            ".reg .pred _pdgt, _podd, _pswap;\n\t"
            "mov.s32 _d, %0;\n\t"
            "mov.u32 _f, %5;\n\t"
            "mov.u32 _g, %6;\n\t"
            "mov.u32 _u, 1; mov.u32 _v, 0; mov.u32 _q, 0; mov.u32 _r, 1;\n\t"
            "setp.gt.s32 _pdgt, _d, 0;\n\t"
            KNG_DIVSTEP5_1L KNG_DIVSTEP5_1L KNG_DIVSTEP5_1L
            KNG_DIVSTEP5_1L KNG_DIVSTEP5_1L KNG_DIVSTEP5_1L
            "mov.s32 %0, _d;\n\t"
            "mov.u32 %1, _u; mov.u32 %2, _v; mov.u32 %3, _q; mov.u32 %4, _r;\n\t"
            "}\n\t"
            : "+r"(d_val), "=r"(uu), "=r"(vv), "=r"(qq), "=r"(rr)
            : "r"((uint32_t)f[0]), "r"((uint32_t)g[0])
        );
#undef KNG_DIVSTEP5_1L
#undef KNG_DIVSTEP_1L

        delta = d_val;
        const int32_t u = (int32_t)uu;
        const int32_t v = (int32_t)vv;
        const int32_t q = (int32_t)qq;
        const int32_t r = (int32_t)rr;

        /* Single tmp[9] streaming /2^30 update for (f, g): g is updated in-place! */
        int32_t tmp[9];
        {
            int64_t acc = ((int64_t)u * f[0] + (int64_t)v * g[0]) >> 30;
            #pragma unroll
            for (int i = 1; i < 9; ++i) {
                acc += (int64_t)u * f[i] + (int64_t)v * g[i];
                tmp[i - 1] = (int32_t)acc & 0x3FFFFFFF;
                acc >>= 30;
            }
            tmp[8] = (int32_t)acc;
        }
        {
            int64_t acc = ((int64_t)q * f[0] + (int64_t)r * g[0]) >> 30;
            #pragma unroll
            for (int i = 1; i < 9; ++i) {
                acc += (int64_t)q * f[i] + (int64_t)r * g[i];
                g[i - 1] = (int32_t)acc & 0x3FFFFFFF;
                acc >>= 30;
            }
            g[8] = (int32_t)acc;
        }
        #pragma unroll
        for (int i = 0; i < 9; ++i) f[i] = tmp[i];

        /* Zero-sub_p hi8-signed fused single-chain /2^30 update for (d, e): e is updated in-place! */
        {
            const int64_t p0 = (int64_t)u * d[0] + (int64_t)v * e[0];
            const int64_t p8 = (int64_t)u * d[8] + (int64_t)v * e[8];
            const int32_t m_raw = (int32_t)(((uint32_t)p0 * KNG_P_INV30) & 0x3FFFFFFFu);
            const int32_t hi8   = (int32_t)(p8 >> 30);
            const int32_t m     = (hi8 >= 0 && m_raw != 0) ? (m_raw - (1 << 30)) : m_raw;
            int64_t acc = (p0 - (int64_t)m * 977) >> 30;
            acc += (int64_t)u * d[1] + (int64_t)v * e[1] - (int64_t)m * 4;
            tmp[0] = (int32_t)acc & 0x3FFFFFFF;
            acc >>= 30;
            #pragma unroll
            for (int i = 2; i < 8; ++i) {
                acc += (int64_t)u * d[i] + (int64_t)v * e[i];
                tmp[i - 1] = (int32_t)acc & 0x3FFFFFFF;
                acc >>= 30;
            }
            acc += p8 + ((int64_t)m << 16);
            tmp[7] = (int32_t)acc & 0x3FFFFFFF;
            tmp[8] = (int32_t)(acc >> 30);
        }
        {
            const int64_t p0 = (int64_t)q * d[0] + (int64_t)r * e[0];
            const int64_t p8 = (int64_t)q * d[8] + (int64_t)r * e[8];
            const int32_t m_raw = (int32_t)(((uint32_t)p0 * KNG_P_INV30) & 0x3FFFFFFFu);
            const int32_t hi8   = (int32_t)(p8 >> 30);
            const int32_t m     = (hi8 >= 0 && m_raw != 0) ? (m_raw - (1 << 30)) : m_raw;
            int64_t acc = (p0 - (int64_t)m * 977) >> 30;
            acc += (int64_t)q * d[1] + (int64_t)r * e[1] - (int64_t)m * 4;
            e[0] = (int32_t)acc & 0x3FFFFFFF;
            acc >>= 30;
            #pragma unroll
            for (int i = 2; i < 8; ++i) {
                acc += (int64_t)q * d[i] + (int64_t)r * e[i];
                e[i - 1] = (int32_t)acc & 0x3FFFFFFF;
                acc >>= 30;
            }
            acc += p8 + ((int64_t)m << 16);
            e[7] = (int32_t)acc & 0x3FFFFFFF;
            e[8] = (int32_t)(acc >> 30);
        }
        #pragma unroll
        for (int i = 0; i < 9; ++i) d[i] = tmp[i];
    }

    Fe256 out = fe_zero_dev();
    if (!is_z) {
        if (f[8] < 0) {
            int64_t acc = 0;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                acc -= d[i];
                d[i] = (int32_t)(acc & 0x3FFFFFFF);
                acc >>= 30;
            }
            d[8] = (int32_t)(acc - d[8]);
        }
        while (d[8] < 0) {
            int64_t acc = 0;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                acc += (int64_t)d[i] + P30[i];
                d[i] = (int32_t)(acc & 0x3FFFFFFF);
                acc >>= 30;
            }
            d[8] = (int32_t)(acc + d[8] + P30[8]);
        }
        while (d[8] >= 0x10000) {
            int64_t acc = 0;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                acc += (int64_t)d[i] - P30[i];
                d[i] = (int32_t)(acc & 0x3FFFFFFF);
                acc >>= 30;
            }
            d[8] = (int32_t)(acc + d[8] - P30[8]);
        }
        out.d[0] = (uint32_t)d[0] | ((uint32_t)d[1] << 30);
        out.d[1] = ((uint32_t)d[1] >> 2)  | ((uint32_t)d[2] << 28);
        out.d[2] = ((uint32_t)d[2] >> 4)  | ((uint32_t)d[3] << 26);
        out.d[3] = ((uint32_t)d[3] >> 6)  | ((uint32_t)d[4] << 24);
        out.d[4] = ((uint32_t)d[4] >> 8)  | ((uint32_t)d[5] << 22);
        out.d[5] = ((uint32_t)d[5] >> 10) | ((uint32_t)d[6] << 20);
        out.d[6] = ((uint32_t)d[6] >> 12) | ((uint32_t)d[7] << 18);
        out.d[7] = ((uint32_t)d[7] >> 14) | ((uint32_t)d[8] << 16);
        fe_norm_inplace(out);
    }
    return out;
}

/* `__noinline__` in-place L2-slot wrapper: 0 B ABI stack frame and isolates
 * Consumer register allocation completely from the Producer walk path! */
__device__ __noinline__ void fe_inv_sg30_1lane_inplace(
    KngAsyncInvSlot *__restrict__ inv_slots,
    uint32_t pw,
    bool active
) {
    Fe256 in = active ? ld_slot_fe256_cg(&inv_slots[pw].val) : fe_one_dev();
    Fe256 out = fe_inv_sg30_1lane(in);
    if (active) {
        st_slot_fe256_cg(&inv_slots[pw].val, out);
    }
}

/* ==================== Active-Lane Warp Butterfly + Mailbox Handoff ==================== */

/* Active-lane-gated 32->1 full-warp forward butterfly (79 thread-muls/warp).
 * Saves `p1` (all 32 lanes) and `work` (16 even lanes) into conflict-free
 * dynamic SMEM (0 extra live GPRs across the half-walk!), then publishes
 * `lane == 31`'s warp root to `inv_slots[pw]` with release.gpu ordering. */
template <uint32_t BLOCK_THREADS>
__device__ __forceinline__ void kng_async_butterfly_forward_post(
    const Fe256 &val,
    uint4 *s_async_dyn,
    KngAsyncInvSlot *__restrict__ inv_slots,
    uint32_t pw,
    uint32_t req_seq,
    uint32_t tid,
    uint32_t lane
) {
    const bool odd = ((lane & 1u) != 0u);

    Fe256 p1 = fe_shfl_xor(val, 1);
    s_async_dyn[tid]                 = make_uint4(p1.d[0], p1.d[1], p1.d[2], p1.d[3]);
    s_async_dyn[BLOCK_THREADS + tid] = make_uint4(p1.d[4], p1.d[5], p1.d[6], p1.d[7]);

    Fe256 pair_val = p1;
    if (!odd) {
        pair_val = fe_mul_walk(val, p1);
    }

    Fe256 p2   = fe_shfl_idx(pair_val, (int)((lane ^ 2u) & ~1u));
    Fe256 work = p2;
    pair_val   = fe_shfl_idx(pair_val, (int)(lane & ~1u));
    if ((lane & 3u) == 3u) {
        work = fe_mul_walk(pair_val, p2);
    }

    Fe256 peer4 = fe_shfl_idx(work, (int)((lane ^ 4u) | 3u));
    if (!odd || ((lane & 7u) == 7u)) {
        work = fe_mul_walk(work, peer4);
    }

    Fe256 peer8 = fe_shfl_idx(work, (int)((lane ^ 8u) | 7u));
    if (!odd || ((lane & 15u) == 15u)) {
        work = fe_mul_walk(work, peer8);
    }

    Fe256 peer16 = fe_shfl_idx(work, (int)((lane ^ 16u) | 15u));
    if (!odd || (lane == 31u)) {
        work = fe_mul_walk(work, peer16);
    }

    if (!odd) {
        const uint32_t eslot = tid >> 1u;
        s_async_dyn[(2u * BLOCK_THREADS) + eslot]                         = make_uint4(work.d[0], work.d[1], work.d[2], work.d[3]);
        s_async_dyn[(2u * BLOCK_THREADS) + (BLOCK_THREADS >> 1u) + eslot] = make_uint4(work.d[4], work.d[5], work.d[6], work.d[7]);
    } else if (lane == 31u) {
        st_slot_fe256_cg(&inv_slots[pw].val, work);
        st_rel_gpu_u32(&inv_slots[pw].seq, req_seq);
    }
}

/* Waits for Consumer `ack_seq` on `lane == 31` (fast path: 0 clock64 / 0 nanosleep),
 * broadcasts `inv_root` across the warp, and finishes the 2-mul warp unpack from
 * dynamic SMEM (`s_async_dyn`). Returns false on WDDM TDR abort timeout. */
template <uint32_t BLOCK_THREADS>
__device__ __forceinline__ bool kng_async_wait_and_unpack(
    Fe256 &out_inv,
    const uint4 *s_async_dyn,
    const KngAsyncInvSlot *__restrict__ inv_slots,
    uint32_t *__restrict__ abort_flag,
    uint64_t wait_limit,
    uint32_t pw,
    uint32_t ack_seq,
    uint32_t tid,
    uint32_t lane
) {
    int aborted = 0;
    Fe256 inv_root = fe_zero_dev();
    if (lane == 31u) {
        if (__builtin_expect(ld_acq_gpu_u32(&inv_slots[pw].seq) == ack_seq, 1)) {
            inv_root = ld_slot_fe256_cg(&inv_slots[pw].val);
        } else {
            const uint64_t t0 = clock64();
            uint32_t iters = 0u;
            for (;;) {
                __nanosleep(32u);
                if (ld_acq_gpu_u32(&inv_slots[pw].seq) == ack_seq) {
                    inv_root = ld_slot_fe256_cg(&inv_slots[pw].val);
                    break;
                }
                if ((iters & 63u) == 63u) {
                    if ((abort_flag != nullptr && ld_acq_gpu_u32(abort_flag) != 0u) ||
                        ((uint64_t)(clock64() - t0) > wait_limit)) {
                        if (abort_flag != nullptr) {
                            st_rel_gpu_u32(abort_flag, 1u);
                        }
                        aborted = 1;
                        break;
                    }
                }
                ++iters;
            }
        }
    }
    aborted = __shfl_sync(0xFFFFFFFFu, aborted, 31);
    if (__builtin_expect(aborted != 0, 0)) {
        return false;
    }

    inv_root = fe_shfl_idx(inv_root, 31);

    const bool odd = ((lane & 1u) != 0u);
    Fe256 work = fe_zero_dev();
    if (!odd) {
        const uint32_t eslot = tid >> 1u;
        const uint4 wlo = s_async_dyn[(2u * BLOCK_THREADS) + eslot];
        const uint4 whi = s_async_dyn[(2u * BLOCK_THREADS) + (BLOCK_THREADS >> 1u) + eslot];
        const Fe256 w = {{ wlo.x, wlo.y, wlo.z, wlo.w, whi.x, whi.y, whi.z, whi.w }};
        work = fe_mul_walk(inv_root, w);
    }
    const Fe256 inv_pair = fe_shfl_idx(work, (int)(lane & ~1u));
    const uint4 plo = s_async_dyn[tid];
    const uint4 phi = s_async_dyn[BLOCK_THREADS + tid];
    const Fe256 p1 = {{ plo.x, plo.y, plo.z, plo.w, phi.x, phi.y, phi.z, phi.w }};
    out_inv = fe_mul_walk(inv_pair, p1);
    return true;
}

#endif /* defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750) */

/* ==================== Persistent Single-Wave Producer/Consumer Kernel ==================== */

template <uint32_t BLOCK_THREADS, uint32_t MIN_BLOCKS = 1u>
__global__ __launch_bounds__(BLOCK_THREADS, MIN_BLOCKS)
void k_walk_m1_async_split(
    CudaWalkParams params,
    const uint32_t *__restrict__ lut,
    uint4 *__restrict__ w_pts,
    uint32_t *__restrict__ w_meta,
    uint4 *__restrict__ w_hot128,
    int32_t *__restrict__ w_shi32,
    uint4 *__restrict__ w_rare,
    kng_output_ring_t *__restrict__ dp_out,
    uint32_t num_producer_blocks,
    KngAsyncInvSlot *__restrict__ inv_slots,
    uint32_t *__restrict__ abort_flag,
    uint64_t max_wait_cycles = KNG_ASYNC_DEFAULT_MAX_WAIT_CYCLES
) {
    static_assert(BLOCK_THREADS >= 64u && (BLOCK_THREADS % 32u) == 0u && BLOCK_THREADS <= 1024u,
                  "BLOCK_THREADS must be a warp multiple in [64..1024]");
#if KNG_CUDA_EXPERIMENTAL_KERNELS && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    constexpr bool k_async_arch_enabled =
        ((__CUDA_ARCH__ >= 800) || (BLOCK_THREADS <= 256u)) &&
        ((__CUDA_ARCH__ < 1200) || (BLOCK_THREADS <= 256u));
    if constexpr (!k_async_arch_enabled) {
        (void)params; (void)lut; (void)w_pts; (void)w_meta;
        (void)w_hot128; (void)w_shi32; (void)w_rare; (void)dp_out;
        (void)num_producer_blocks; (void)inv_slots; (void)max_wait_cycles;
        if (abort_flag != nullptr && blockIdx.x == 0u && threadIdx.x == 0u) {
            atomicOr(abort_flag, 1u);
        }
        return;
    } else {
    constexpr uint32_t NUM_WARPS = BLOCK_THREADS / 32u;

    __shared__ uint4 s_jx_lo[KNG_LUT_TOT];
    __shared__ uint4 s_jx_hi[KNG_LUT_TOT];
    __shared__ uint4 s_jy_lo[KNG_LUT_TOT];
    __shared__ uint4 s_jy_hi[KNG_LUT_TOT];
    __shared__ uint4 s_jm[KNG_LUT_TOT];
    __shared__ Fe256 s_warp_roots[2u * NUM_WARPS];
    extern __shared__ uint4 s_async_dyn[];

    /* Uniform precondition guard across ALL Producer and Consumer blocks:
     * guarantees either all blocks proceed or all blocks return cleanly. */
    const uint32_t stride         = params.num_walkers;
    const uint32_t b_th           = params.b_th;
    const uint32_t S              = params.steps_per_dispatch;
    const uint32_t n_prod_threads = num_producer_blocks * BLOCK_THREADS;
    if (S < 2u ||
        num_producer_blocks == 0u ||
        gridDim.x <= num_producer_blocks ||
        b_th < 4u || (b_th & 1u) != 0u ||
        inv_slots == nullptr ||
        (size_t)b_th * (size_t)n_prod_threads > (size_t)stride) {
        if (abort_flag != nullptr && blockIdx.x == 0u && threadIdx.x == 0u) {
            st_rel_gpu_u32(abort_flag, 1u);
        }
        return;
    }

    const uint64_t wait_limit = (max_wait_cycles != 0ULL) ? max_wait_cycles : KNG_ASYNC_DEFAULT_MAX_WAIT_CYCLES;
    const uint32_t tid        = threadIdx.x;
    const uint32_t lane       = tid & 31u;
    const uint32_t warp_id    = tid >> 5u;

    /* -------------------- Consumer Inverter Blocks (`blockIdx.x >= num_producer_blocks`) -------------------- */
    if (blockIdx.x >= num_producer_blocks) {
        const uint32_t num_consumer_blocks = gridDim.x - num_producer_blocks;
        const uint32_t cons_blk            = blockIdx.x - num_producer_blocks;
        const uint32_t cons_warp           = cons_blk * NUM_WARPS + warp_id;
        const uint32_t total_cons_warps    = num_consumer_blocks * NUM_WARPS;
        const uint32_t total_prod_warps    = num_producer_blocks * NUM_WARPS;
        const uint32_t total_rounds        = 2u * S - 1u;

        /* Round r outer, static-strided 32-slot chunks inner -> zero atomics, zero termination races! */
        #pragma unroll 1
        for (uint32_t r = 0u; r < total_rounds; ++r) {
            const uint32_t req_seq = 2u * r + 1u;
            const uint32_t ack_seq = 2u * r + 2u;

            #pragma unroll 1
            for (uint32_t base_pw = cons_warp * 32u; base_pw < total_prod_warps; base_pw += total_cons_warps * 32u) {
                const uint32_t pw     = base_pw + lane;
                const bool     active = (pw < total_prod_warps);

                bool ready = !active;
                if (!ready && ld_acq_gpu_u32(&inv_slots[pw].seq) == req_seq) {
                    ready = true;
                }
                if (!__all_sync(0xFFFFFFFFu, ready ? 1 : 0)) {
                    const uint64_t t0 = clock64();
                    uint32_t iters = 0u;
                    for (;;) {
                        __nanosleep(32u);
                        if (!ready && ld_acq_gpu_u32(&inv_slots[pw].seq) == req_seq) {
                            ready = true;
                        }
                        if (__all_sync(0xFFFFFFFFu, ready ? 1 : 0)) {
                            break;
                        }
                        if ((iters & 63u) == 63u) {
                            int timed_out = 0;
                            if (lane == 0u) {
                                if ((abort_flag != nullptr && ld_acq_gpu_u32(abort_flag) != 0u) ||
                                    ((uint64_t)(clock64() - t0) > wait_limit)) {
                                    if (abort_flag != nullptr) {
                                        st_rel_gpu_u32(abort_flag, 1u);
                                    }
                                    timed_out = 1;
                                }
                            }
                            if (__shfl_sync(0xFFFFFFFFu, timed_out, 0) != 0) {
                                return;
                            }
                        }
                        ++iters;
                    }
                }

                fe_inv_sg30_1lane_inplace(inv_slots, pw, active);

                if (active) {
                    st_rel_gpu_u32(&inv_slots[pw].seq, ack_seq);
                }
            }
        }
        return;
    }

    /* -------------------- Producer Walker Blocks (`blockIdx.x < num_producer_blocks`) -------------------- */
    const uint32_t b_half   = b_th >> 1u;
    const uint32_t idx_base = blockIdx.x * BLOCK_THREADS + tid;
    const uint32_t pw       = blockIdx.x * NUM_WARPS + warp_id;

    for (uint32_t k = tid; k < KNG_LUT_TOT; k += BLOCK_THREADS) {
        Fe256 lx, ly;
        U128  lm;
        if (k < KNG_JUMP_COUNT) {
            lx = load_lut_fe(lut, (size_t)k * 8u);
            ly = load_lut_fe(lut, 4096u + (size_t)k * 8u);
            lm = load_lut_u128(lut, 8192u + (size_t)k * 4u);
        } else if (k < KNG_HOT_JUMP_TOT) {
            uint32_t e = k - KNG_JUMP_COUNT;
            lx = load_lut_fe(lut, 10240u + (size_t)e * 8u);
            ly = load_lut_fe(lut, 10752u + (size_t)e * 8u);
            lm = load_lut_u128(lut, 11264u + (size_t)e * 4u);
        } else {
            uint32_t br = k - KNG_HOT_JUMP_TOT;
            lx = load_lut_fe(lut, 11520u + (size_t)br * 8u);
            ly = load_lut_fe(lut, 11776u + (size_t)br * 8u);
            lm = load_lut_u128(lut, 12032u + (size_t)br * 4u);
        }
        s_jx_lo[k] = make_uint4(lx.d[0], lx.d[1], lx.d[2], lx.d[3]);
        s_jx_hi[k] = make_uint4(lx.d[4], lx.d[5], lx.d[6], lx.d[7]);
        s_jy_lo[k] = make_uint4(ly.d[0], ly.d[1], ly.d[2], ly.d[3]);
        s_jy_hi[k] = make_uint4(ly.d[4], ly.d[5], ly.d[6], ly.d[7]);
        s_jm[k]    = make_uint4(lm.w[0], lm.w[1], lm.w[2], lm.w[3]);
    }
    __syncthreads();

    auto ld_smem_jx = [&](uint32_t j) -> Fe256 {
        uint4 lo = s_jx_lo[j];
        uint4 hi = s_jx_hi[j];
        Fe256 o = {{ lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w }};
        return o;
    };
    auto ld_smem_jy = [&](uint32_t j) -> Fe256 {
        uint4 lo = s_jy_lo[j];
        uint4 hi = s_jy_hi[j];
        Fe256 o = {{ lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w }};
        return o;
    };

    /* Bootstrap Half 1 FIRST and post Round r=0 (req_seq=1) immediately so Consumer SMs
     * begin inverting Half 1 while Producers build & locally invert Half 0! */
    {
        Fe256 acc1 = fe_one_dev();
        uint32_t idx = b_half * n_prod_threads + idx_base;
        #pragma unroll 1
        for (uint32_t local_b = 0u; local_b < b_half; ++local_b, idx += n_prod_threads) {
#if KNG_M1_WARP_TILED_PTS
            uint32_t hw = __ldcs(hot128_slot_m1(w_pts, idx)).w;
#else
            uint32_t hw = __ldcs(&w_hot128[idx]).w;
#endif
            Fe256    wx   = load_pts<KNG_LAYOUT_M1_LINEAR>(w_pts, KNG_PTS_WX, stride, idx);
            uint32_t mode = kng_hot_mode(hw);
            Fe256    dx   = fe_one_dev();
            if (__builtin_expect(mode != KNG_MODE_DEAD, 1)) {
                uint32_t jt = kng_hot_j_next(hw);
                dx = fe_sub_walk_dev(wx, ld_smem_jx(jt));
                dx.d[0] |= (fe_is_zero_dev(dx) ? 1u : 0u);
            }
            if (local_b == 0u) {
                acc1 = dx;
            } else {
                store_pts<KNG_LAYOUT_M1_LINEAR>(w_pts, KNG_PTS_PREF, stride, idx, acc1);
                acc1 = fe_mul_walk(acc1, dx);
            }
        }
        kng_async_butterfly_forward_post<BLOCK_THREADS>(
            acc1, s_async_dyn, inv_slots, pw, 1u, tid, lane);
    }

    /* Bootstrap Half 0 and invert locally via block_batch_inv_walk (last __syncthreads in kernel!). */
    Fe256 inv_cur;
    {
        Fe256 acc0 = fe_one_dev();
        uint32_t idx = idx_base;
        #pragma unroll 1
        for (uint32_t local_b = 0u; local_b < b_half; ++local_b, idx += n_prod_threads) {
#if KNG_M1_WARP_TILED_PTS
            uint32_t hw = __ldcs(hot128_slot_m1(w_pts, idx)).w;
#else
            uint32_t hw = __ldcs(&w_hot128[idx]).w;
#endif
            Fe256    wx   = load_pts<KNG_LAYOUT_M1_LINEAR>(w_pts, KNG_PTS_WX, stride, idx);
            uint32_t mode = kng_hot_mode(hw);
            Fe256    dx   = fe_one_dev();
            if (__builtin_expect(mode != KNG_MODE_DEAD, 1)) {
                uint32_t jt = kng_hot_j_next(hw);
                dx = fe_sub_walk_dev(wx, ld_smem_jx(jt));
                dx.d[0] |= (fe_is_zero_dev(dx) ? 1u : 0u);
            }
            if (local_b == 0u) {
                acc0 = dx;
            } else {
                store_pts<KNG_LAYOUT_M1_LINEAR>(w_pts, KNG_PTS_PREF, stride, idx, acc0);
                acc0 = fe_mul_walk(acc0, dx);
            }
        }
        inv_cur = block_batch_inv_walk<BLOCK_THREADS>(acc0, s_warp_roots);
    }

    const uint32_t any_dp_hi = (params.enable_micro_dp != 0u && params.micro_dp_hi > params.dp_thresh_hi)
        ? params.micro_dp_hi : params.dp_thresh_hi;
#if !KNG_M1_WARP_TILED_PTS
    const size_t wy_base_off   = (size_t)KNG_PTS_WY   * stride;
    const size_t pref_base_off = (size_t)KNG_PTS_PREF * stride;
#else
    (void)w_hot128;
#endif
#if (__CUDA_ARCH__ == 1000 || __CUDA_ARCH__ == 900 || __CUDA_ARCH__ <= 800)
    auto ld_u4_stream = [](const uint4 *ptr) -> uint4 {
        uint4 v;
#if (__CUDA_ARCH__ <= 800)
        asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];"
            : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
            : "l"(ptr)
            : "memory");
#elif (__CUDA_ARCH__ == 900)
        asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];"
            : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
            : "l"(ptr)
            : "memory");
#else
        asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
            : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
            : "l"(ptr)
            : "memory");
#endif
        return v;
    };
    auto st_u4_stream = [](uint4 *ptr, uint4 v) {
#if (__CUDA_ARCH__ <= 800)
        asm volatile("st.global.cg.v4.u32 [%0], {%1,%2,%3,%4};"
            :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
            : "memory");
#elif (__CUDA_ARCH__ == 900)
        asm volatile("st.global.wb.v4.u32 [%0], {%1,%2,%3,%4};"
            :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
            : "memory");
#else
        asm volatile("st.global.wt.v4.u32 [%0], {%1,%2,%3,%4};"
            :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
            : "memory");
#endif
    };
#else
    uint64_t pol_last = 0ULL, pol_norm = 0ULL;
    asm("createpolicy.fractional.L2::evict_last.b64   %0, 1.0;" : "=l"(pol_last));
    asm("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(pol_norm));
    uint64_t pol_hot  = pol_norm;
    uint64_t pol_pref = pol_norm;
    {
        const uint64_t wx_wy_bytes = (uint64_t)stride * 64ULL;
        if ((uint64_t)params.persist_l2_bytes > wx_wy_bytes) {
            const uint64_t spare_bytes = (uint64_t)params.persist_l2_bytes - wx_wy_bytes;
            const uint64_t hot_per_blk = (uint64_t)b_th * (uint64_t)BLOCK_THREADS * 16ULL;
            const uint64_t hot_total   = (uint64_t)stride * 16ULL;
            if (spare_bytes >= hot_total) {
                pol_hot = pol_last;
                const uint64_t pref_per_blk = (uint64_t)b_th * (uint64_t)BLOCK_THREADS * 32ULL;
                if (((uint64_t)blockIdx.x + 1ULL) * pref_per_blk <= (spare_bytes - hot_total)) {
                    pol_pref = pol_last;
                }
            } else if (((uint64_t)blockIdx.x + 1ULL) * hot_per_blk <= spare_bytes) {
                pol_hot = pol_last;
            }
        }
    }
    auto ld_u4_pol = [](const uint4 *ptr, uint64_t pol) -> uint4 {
        uint4 v;
        asm volatile("ld.global.cs.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
            : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
            : "l"(ptr), "l"(pol));
        return v;
    };
    auto st_u4_pol = [](uint4 *ptr, uint4 v, uint64_t pol) {
        asm volatile("st.global.cs.L2::cache_hint.v4.u32 [%0], {%1,%2,%3,%4}, %5;"
            :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "l"(pol)
            : "memory");
    };
#endif

    auto load_pts_off_ptr = [&](const uint4 *ptr) -> Fe256 {
#if KNG_M1_WARP_TILED_PTS
        uint4 lo = ld_u4_stream(ptr);
        uint4 hi = ld_u4_stream(ptr + 32u);
#elif (__CUDA_ARCH__ == 1000 || __CUDA_ARCH__ <= 800)
        uint4 lo = ld_u4_stream(ptr);
        uint4 hi = ld_u4_stream(ptr + (size_t)stride);
#else
        uint4 lo = ld_u4_pol(ptr,                  pol_pref);
        uint4 hi = ld_u4_pol(ptr + (size_t)stride, pol_pref);
#endif
        Fe256 r = {{ lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w }};
        return r;
    };
    auto store_pts_off_ptr = [&](uint4 *ptr, const Fe256 &v) {
#if KNG_M1_WARP_TILED_PTS
        st_u4_stream(ptr,       make_uint4(v.d[0], v.d[1], v.d[2], v.d[3]));
        st_u4_stream(ptr + 32u, make_uint4(v.d[4], v.d[5], v.d[6], v.d[7]));
#elif (__CUDA_ARCH__ == 1000 || __CUDA_ARCH__ <= 800)
        st_u4_stream(ptr,                  make_uint4(v.d[0], v.d[1], v.d[2], v.d[3]));
        st_u4_stream(ptr + (size_t)stride, make_uint4(v.d[4], v.d[5], v.d[6], v.d[7]));
#else
        st_u4_pol(ptr,                  make_uint4(v.d[0], v.d[1], v.d[2], v.d[3]), pol_pref);
        st_u4_pol(ptr + (size_t)stride, make_uint4(v.d[4], v.d[5], v.d[6], v.d[7]), pol_pref);
#endif
    };
    auto load_pts_cs_ptr = [&](const uint4 *ptr) -> Fe256 {
#if KNG_M1_WARP_TILED_PTS
        uint4 lo = ld_u4_stream(ptr);
        uint4 hi = ld_u4_stream(ptr + 32u);
#elif (__CUDA_ARCH__ == 1000 || __CUDA_ARCH__ <= 800)
        uint4 lo = ld_u4_stream(ptr);
        uint4 hi = ld_u4_stream(ptr + (size_t)stride);
#else
        uint4 lo = ld_u4_pol(ptr,                  pol_last);
        uint4 hi = ld_u4_pol(ptr + (size_t)stride, pol_last);
#endif
        Fe256 r = {{ lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w }};
        return r;
    };
    auto store_pts_wt_ptr = [&](uint4 *ptr, const Fe256 &v) {
#if KNG_M1_WARP_TILED_PTS
        st_u4_stream(ptr,       make_uint4(v.d[0], v.d[1], v.d[2], v.d[3]));
        st_u4_stream(ptr + 32u, make_uint4(v.d[4], v.d[5], v.d[6], v.d[7]));
#elif (__CUDA_ARCH__ == 1000 || __CUDA_ARCH__ <= 800)
        st_u4_stream(ptr,                  make_uint4(v.d[0], v.d[1], v.d[2], v.d[3]));
        st_u4_stream(ptr + (size_t)stride, make_uint4(v.d[4], v.d[5], v.d[6], v.d[7]));
#else
        st_u4_pol(ptr,                  make_uint4(v.d[0], v.d[1], v.d[2], v.d[3]), pol_last);
        st_u4_pol(ptr + (size_t)stride, make_uint4(v.d[4], v.d[5], v.d[6], v.d[7]), pol_last);
#endif
    };
    auto load_hot128_ptr = [&](const uint4 *ptr) -> uint4 {
#if (__CUDA_ARCH__ == 1000 || __CUDA_ARCH__ == 900 || __CUDA_ARCH__ <= 800)
        return ld_u4_stream(ptr);
#else
        return ld_u4_pol(ptr, pol_hot);
#endif
    };
    auto store_hot128_ptr = [&](uint4 *ptr, uint4 v) {
#if (__CUDA_ARCH__ == 1000 || __CUDA_ARCH__ == 900 || __CUDA_ARCH__ <= 800)
        st_u4_stream(ptr, v);
#else
        st_u4_pol(ptr, v, pol_hot);
#endif
    };

#if !KNG_M1_WARP_TILED_PTS
    const uint64_t wy_bytes = (uint64_t)wy_base_off * 16ULL;
#endif

    uint32_t loc_tot = 0u;
    uint32_t loc_eb  = 0u;
    uint32_t loc_ovf = 0u;

    /* Unified 2*S half-batch ping-pong loop:
     *   h = 2*batch + half  (half=0: Half 0 [0..b_half-1], half=1: Half 1 [b_half..2*b_half-1])
     *   - Walks `half` with `inv_cur` (producing `acc_next` and storing `half`'s disjoint PREF).
     *   - If `h + 1 < 2*S`: receives ack_seq = 2*h + 2 for the OTHER half (consumes `s_async_dyn`).
     *   - If `h + 2 < 2*S`: posts req_seq = 2*h + 3 for THIS half's `acc_next` (writes `s_async_dyn`).
     *   ZERO `__syncthreads()` in the entire loop! Only ONE walk body -> identical GPR pressure to sm61! */
    const uint32_t total_halves = 2u * S;

    #pragma unroll 1
    for (uint32_t h = 0u; h < total_halves; ++h) {
        const uint32_t batch       = h >> 1u;
        const uint32_t half        = h & 1u;
        const uint32_t do_rare     = (((params.batch_base + (uint64_t)batch) & (uint64_t)params.k_br_mask) == 0ULL) ? 1u : 0u;
        const bool     dir_down    = ((batch & 1u) == 0u);
        const uint32_t half_offset = (half != 0u) ? b_half : 0u;
        const uint32_t b_start     = dir_down ? (half_offset + b_half - 1u) : half_offset;
        uint32_t       idx_step    = dir_down ? (0u - n_prod_threads) : n_prod_threads;

#if KNG_M1_WARP_TILED_PTS
        int64_t bstep_pts = dir_down
            ? -((int64_t)(n_prod_threads >> 5u) * 4096LL)
            :  ((int64_t)(n_prod_threads >> 5u) * 4096LL);
        asm("" : "+r"(idx_step), "+l"(bstep_pts));

        uint32_t idx_cur = b_start * n_prod_threads + idx_base;
        uint4 *ptr_pts   = w_pts + ((size_t)(idx_cur >> 5u) << 8u) + (size_t)(idx_cur & 31u);

        uint4 hot = load_hot128_ptr(ptr_pts + 192u);
        Fe256 wx  = load_pts_cs_ptr(ptr_pts);
        Fe256 p   = load_pts_off_ptr(ptr_pts + 128u);
#else
        int64_t bstep_u4 = dir_down
            ? -((int64_t)n_prod_threads * 16LL)
            :  ((int64_t)n_prod_threads * 16LL);
        asm("" : "+r"(idx_step), "+l"(bstep_u4));

        uint32_t idx_cur = b_start * n_prod_threads + idx_base;
        uint4 *ptr_wx   = w_pts + (size_t)idx_cur;
        uint4 *ptr_pref = w_pts + pref_base_off + (size_t)idx_cur;
        uint4 *ptr_hot  = w_hot128 + (size_t)idx_cur;

        uint4 hot = load_hot128_ptr(ptr_hot);
        Fe256 wx  = load_pts_cs_ptr(ptr_wx);
        Fe256 p   = load_pts_off_ptr(ptr_pref);
#endif
        Fe256 acc_next = fe_one_dev();

        #pragma unroll 1
        for (uint32_t s = 0u; s < b_half; ++s) {
            const uint32_t idx = idx_cur;
#if KNG_M1_WARP_TILED_PTS
            uint4 *const cur_wx   = ptr_pts;
            uint4 *const cur_wy   = ptr_pts + 64u;
            uint4 *const cur_pref = ptr_pts + 128u;
            uint4 *const cur_hot  = ptr_pts + 192u;
#else
            uint4 *const cur_wx   = ptr_wx;
            uint4 *cur_wy;
            asm("add.u64 %0, %1, %2;" : "=l"(cur_wy) : "l"(cur_wx), "l"(wy_bytes));
            uint4 *const cur_pref = ptr_pref;
            uint4 *const cur_hot  = ptr_hot;
#endif
            Fe256 wlam = load_pts_cs_ptr(cur_wy);

            uint32_t mode  = kng_hot_mode(hot.w);
            uint32_t alive = (mode != KNG_MODE_DEAD) ? 1u : 0u;
            uint32_t jt    = kng_hot_j_next(hot.w);
            Fe256    dx;
            uint32_t was_z = 0u;
            if (__builtin_expect(alive != 0u, 1)) {
                dx    = fe_sub_walk_dev(wx, ld_smem_jx(jt));
                was_z = fe_is_zero_dev(dx) ? 1u : 0u;
                dx.d[0] |= was_z;
            } else {
                dx = fe_one_dev();
            }

#if (__CUDA_ARCH__ == 1000 || __CUDA_ARCH__ == 900 || __CUDA_ARCH__ == 800)
            Fe256 inv_next = fe_mul_walk(inv_cur, dx);
            Fe256 inv_b    = fe_mul_walk(inv_cur, p);
            inv_cur        = inv_next;
#else
            Fe256 inv_b;
            if (__builtin_expect(s + 1u < b_half, 1)) {
                Fe256 inv_next = fe_mul_walk(inv_cur, dx);
                inv_b          = fe_mul_walk(inv_cur, p);
                inv_cur        = inv_next;
            } else {
                inv_b          = inv_cur;
            }
#endif

            Fe256    rx         = fe_zero_dev();
            uint32_t j_next_out = 0u;
            uint32_t keep_next  = 0u;
            if (__builtin_expect((alive & (was_z ^ 1u)) != 0u, 1)) {
                const uint32_t it       = kng_hot_i_cur(hot.w);
                const uint32_t step_neg = kng_hot_step_neg(hot.w);
                const uint32_t eps_in   = kng_hot_eps_neg(hot.w);
                const uint32_t esc_att  = kng_hot_esc_att(hot.w);
                const uint32_t l3_in    = kng_hot_lo7(hot.w);

                Fe256 da = fe_sub_walk_dev(ld_smem_jx(jt), ld_smem_jx(it));
                Fe256 db = ld_smem_jy(jt);
                fe_neg_cond_walk_nz(db, step_neg);
                db = fe_add_wh_norm(ld_smem_jy(it), db);
                Fe256 num     = fe_add_lazy_wh(fe_mul_walk(wlam, da), db);
                Fe256 q       = fe_mul_walk(num, inv_b);
                Fe256 lam_cur = fe_add_wh_norm(wlam, q);
                if (__builtin_expect(!fe_is_zero_dev(lam_cur), 1)) {
                    fe_neg_cond_walk_nz(lam_cur, step_neg ^ 1u);
                }

                Fe256 lam2 = fe_sqr_walk(lam_cur);
                store_pts_wt_ptr(cur_wy, lam_cur);
#if KNG_M1_WARP_TILED_PTS
                if (__builtin_expect(s + 1u < b_half, 1)) {
                    const uint4 *nxt;
                    asm("add.s64 %0, %1, %2;" : "=l"(nxt) : "l"(ptr_pts), "l"(bstep_pts));
                    asm volatile(
                        "prefetch.global.L2 [%0];\n\t"
                        "prefetch.global.L2 [%0+512];\n\t"
                        "prefetch.global.L2 [%0+1024];\n\t"
                        "prefetch.global.L2 [%0+1536];\n\t"
                        "prefetch.global.L2 [%0+2048];\n\t"
                        "prefetch.global.L2 [%0+2560];\n\t"
                        "prefetch.global.L2 [%0+3072];\n\t"
                        :: "l"(nxt));
                }
#endif
                rx = fe_sub2_norm(lam2, wx, ld_smem_jx(jt));
                Fe256 dx_prev = fe_sub_walk_dev(rx, ld_smem_jx(jt));
                int sgn = fe_limb7_msb_sign_walk_dev(
                    ld_smem_jy(jt), lam_cur, dx_prev, params.wh_fb_scratch, idx_base);

                if (__builtin_expect(sgn == 0, 0)) {
                    loc_ovf++;
                    store_hot128_ptr(cur_hot, kng_hot_dead_u4());
                } else {
                    uint4 jm = s_jm[jt];
                    loc_tot++;
                    if (__builtin_expect(jt >= KNG_JUMP_COUNT, 0)) {
                        loc_eb += (jt < KNG_HOT_JUMP_TOT) ? 1u : 0x10000u;
                    }

                    uint32_t raw_neg  = (sgn < 0) ? 1u : 0u;
                    uint32_t eps_step = eps_in ^ raw_neg;
                    uint32_t smask    = 0u - eps_in;
                    uint32_t x0 = jm.x ^ smask, x1 = jm.y ^ smask, x2 = jm.z ^ smask, x3 = jm.w ^ smask;
                    uint32_t n0, n1, n2, n3;
                    asm(
                        "{\n\t"
                        ".reg .u32 _cf;\n\t"
                        "add.cc.u32  _cf, %12, 1;\n\t"
                        "addc.cc.u32 %0,  %4,  %8;\n\t"
                        "addc.cc.u32 %1,  %5,  %9;\n\t"
                        "addc.cc.u32 %2,  %6,  %10;\n\t"
                        "addc.u32    %3,  %7,  %11;\n\t"
                        "}\n\t"
                        : "=r"(n0), "=r"(n1), "=r"(n2), "=r"(n3)
                        : "r"(hot.x), "r"(hot.y), "r"(hot.z), "r"(l3_in),
                          "r"(x0), "r"(x1), "r"(x2), "r"(x3), "r"(smask)
                    );
                    uint32_t nl3 = n3 & KNG_HOT_LO7_MASK;
                    int32_t  cy  = ((int32_t)n3) >> 7;

                    uint32_t jc = kng_wh_main_j(rx.d[2], rx.d[3]);
                    bool bounced = (mode != KNG_MODE_CANON_ESC) &&
                                   (raw_neg == 1u) && (jc == jt) &&
                                   (jt < KNG_JUMP_COUNT) &&
                                   fe_lt_prenorm_dev(wx, rx);

                    uint32_t died = 0u;
                    if (__builtin_expect(!bounced && cy != 0, 0)) {
                        int32_t nhi = w_shi32[idx] + cy;
                        w_shi32[idx] = nhi;
                        if (__builtin_expect(nhi >= (1 << 23) || nhi <= -(1 << 23), 0)) {
                            loc_ovf++;
                            died = 1u;
                        }
                    }

                    if (__builtin_expect(rx.d[5] <= any_dp_hi && died == 0u, 0)) {
                        int32_t dp_cy = bounced ? cy : 0;
                        if (dev_thresh_hit(rx, params.dp_thresh_hi, params.dp_thresh_lo)) {
                            if (emit_dp_cold(params.sched_L, params.k_br_mask, w_meta, w_shi32, w_rare, dp_out,
                                             stride, idx, rx, eps_step, n0, n1, n2, nl3, dp_cy, 0u)) {
                                died = 1u;
                            }
                        } else if (params.enable_micro_dp != 0u && dev_thresh_hit(rx, params.micro_dp_hi, params.micro_dp_lo)) {
                            (void)emit_dp_cold(params.sched_L, params.k_br_mask, w_meta, w_shi32, w_rare, dp_out,
                                               stride, idx, rx, eps_step, n0, n1, n2, nl3, dp_cy, 1u);
                        }
                    }

                    if (__builtin_expect(bounced, 0)) {
                        rx  = wx;
                        n0  = hot.x;
                        n1  = hot.y;
                        n2  = hot.z;
                        nl3 = l3_in;
                    }
                    store_pts_wt_ptr(cur_wx, rx);

                    if (__builtin_expect(died == 0u, 1)) {
                        uint32_t step_neg_out, eps_out, esc_att_out;
                        if (__builtin_expect(mode != KNG_MODE_CANON_ESC && raw_neg == 1u && jc == jt, 0)) {
                            if (bounced) {
                                eps_out      = eps_in;
                                step_neg_out = 1u;
                                esc_att_out  = 1u;
                                j_next_out   = kng_wh_esc_j(rx.d[0], rx.d[1], 0u);
                            } else {
                                eps_out      = eps_step;
                                step_neg_out = 1u;
                                j_next_out   = kng_wh_esc_j(rx.d[0], rx.d[1], esc_att);
                                esc_att_out  = (esc_att + 1u) & 3u;
                            }
                        } else {
                            eps_out      = eps_step;
                            step_neg_out = raw_neg;
                            esc_att_out  = 0u;
                            j_next_out   = jc;
                        }

                        uint32_t next_mode = mode;
                        if (__builtin_expect(mode != KNG_MODE_NORM || do_rare != 0u, 0)) {
                            uint32_t mj = step_canon_or_rare_cold(
                                params.max_trail_ticks, w_meta, w_rare, dp_out, stride, idx,
                                mode, j_next_out, esc_att_out, rx.d[0], rx.d[1], do_rare != 0u);
                            next_mode  = mj & 0xFFu;
                            j_next_out = mj >> 8u;
                        }

                        if (__builtin_expect(next_mode == KNG_MODE_DEAD, 0)) {
                            died = 1u;
                        } else {
                            store_hot128_ptr(cur_hot, make_uint4(n0, n1, n2,
                                kng_hot_pack_w(nl3, next_mode, step_neg_out, eps_out, esc_att_out, jt, j_next_out)));
                        }
                    }

                    if (__builtin_expect(died != 0u, 0)) {
                        store_hot128_ptr(cur_hot, kng_hot_dead_u4());
                    } else {
                        keep_next = 1u;
                    }
                }
            } else if (alive != 0u) {
                loc_ovf++;
                store_hot128_ptr(cur_hot, kng_hot_dead_u4());
            }

#if KNG_M1_WARP_TILED_PTS
            if (__builtin_expect(s != 0u, 1)) {
                store_pts_off_ptr(cur_pref, acc_next);
            }
#endif
            if (__builtin_expect(s + 1u < b_half, 1)) {
                idx_cur += idx_step;
#if KNG_M1_WARP_TILED_PTS
                asm("add.s64 %0, %0, %1;\n\t"
                    : "+l"(ptr_pts)
                    : "l"(bstep_pts));
                hot = load_hot128_ptr(ptr_pts + 192u);
                wx  = load_pts_cs_ptr(ptr_pts);
                if (__builtin_expect(s + 2u < b_half, 1)) {
                    p = load_pts_off_ptr(ptr_pts + 128u);
                } else {
                    p = fe_one_dev();
                }
#else
                asm("add.s64 %0, %0, %3;\n\t"
                    "add.s64 %1, %1, %3;\n\t"
                    "add.s64 %2, %2, %3;\n\t"
                    : "+l"(ptr_wx), "+l"(ptr_pref), "+l"(ptr_hot)
                    : "l"(bstep_u4));
                hot = load_hot128_ptr(ptr_hot);
                wx  = load_pts_cs_ptr(ptr_wx);
                if (__builtin_expect(s + 2u < b_half, 1)) {
                    p = load_pts_off_ptr(ptr_pref);
                }
#if (__CUDA_ARCH__ == 1000 || __CUDA_ARCH__ == 900 || __CUDA_ARCH__ == 800)
                else {
                    p = fe_one_dev();
                }
#endif
#endif
            }

            Fe256 ndx;
            if (__builtin_expect(keep_next != 0u, 1)) {
                ndx = fe_sub_walk_dev(rx, ld_smem_jx(j_next_out));
                ndx.d[0] |= (fe_is_zero_dev(ndx) ? 1u : 0u);
            } else {
                ndx = fe_one_dev();
            }

#if KNG_M1_WARP_TILED_PTS
            acc_next = fe_mul_walk_inl(acc_next, ndx);
#elif (__CUDA_ARCH__ == 1000 || __CUDA_ARCH__ == 800)
            if (__builtin_expect(s != 0u, 1)) {
                store_pts_off_ptr(cur_pref, acc_next);
            }
            acc_next = fe_mul_walk_inl(acc_next, ndx);
#else
            if (__builtin_expect(s == 0u, 0)) {
                acc_next = ndx;
            } else {
                store_pts_off_ptr(cur_pref, acc_next);
                acc_next = fe_mul_walk_inl(acc_next, ndx);
            }
#endif
        }

        /* Receive next half's Consumer inverse (consumes `s_async_dyn`), then post
         * this half's `acc_next` (overwrites `s_async_dyn`) if another batch remains. */
        if (h + 1u < total_halves) {
            if (!kng_async_wait_and_unpack<BLOCK_THREADS>(
                    inv_cur, s_async_dyn, inv_slots, abort_flag, wait_limit,
                    pw, 2u * h + 2u, tid, lane)) {
                return;
            }
            if (h + 2u < total_halves) {
                kng_async_butterfly_forward_post<BLOCK_THREADS>(
                    acc_next, s_async_dyn, inv_slots, pw, 2u * h + 3u, tid, lane);
            }
        }
    }

    uint32_t loc_esc   = loc_eb & 0xFFFFu;
    uint32_t loc_brent = loc_eb >> 16u;
    uint32_t loc_ord   = loc_tot - loc_esc - loc_brent;
    #pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) {
        loc_ord   += __shfl_down_sync(0xFFFFFFFFu, loc_ord, mask);
        loc_esc   += __shfl_down_sync(0xFFFFFFFFu, loc_esc, mask);
        loc_brent += __shfl_down_sync(0xFFFFFFFFu, loc_brent, mask);
        loc_ovf   += __shfl_down_sync(0xFFFFFFFFu, loc_ovf, mask);
    }
    if (lane == 0u) {
        if (loc_ord   != 0u) atomicAdd(&dp_out->ord_steps,    loc_ord);
        if (loc_esc   != 0u) atomicAdd(&dp_out->esc_steps,    loc_esc);
        if (loc_brent != 0u) atomicAdd(&dp_out->brent_steps,  loc_brent);
        if (loc_ovf   != 0u) atomicAdd(&dp_out->ovf_respawns, loc_ovf);
    }
    } /* if constexpr (k_async_arch_enabled) */
#else
    /* Guarded no-op on < sm_75 (multi-arch fatbin safe; never dispatched on < sm_75). */
    (void)params; (void)lut; (void)w_pts; (void)w_meta;
    (void)w_hot128; (void)w_shi32; (void)w_rare; (void)dp_out;
    (void)num_producer_blocks; (void)inv_slots; (void)max_wait_cycles;
    if (abort_flag != nullptr && blockIdx.x == 0u && threadIdx.x == 0u) {
        atomicOr(abort_flag, 1u);
    }
#endif
}

/* Host helper: opt in to required dynamic SMEM (12 KiB @ 256 thr, 24 KiB @ 512 thr)
 * and max SMEM carveout before launching `k_walk_m1_async_split<BLOCK_THREADS, MIN_BLOCKS>`. */
template <uint32_t BLOCK_THREADS, uint32_t MIN_BLOCKS = 1u>
static inline cudaError_t cuda_async_split_prepare_kernel() {
    const void *fn = (const void *)k_walk_m1_async_split<BLOCK_THREADS, MIN_BLOCKS>;
    const int dyn_bytes = (int)kng_async_split_dyn_smem_bytes<BLOCK_THREADS>();
    (void)cudaFuncSetAttribute(
        fn, cudaFuncAttributePreferredSharedMemoryCarveout,
        cudaSharedmemCarveoutMaxShared);
    return cudaFuncSetAttribute(
        fn, cudaFuncAttributeMaxDynamicSharedMemorySize, dyn_bytes);
}

#endif /* KNG_CUDA_ASYNC_SPLIT_CUH */
