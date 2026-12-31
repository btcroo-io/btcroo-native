/*
 * BTCroo Native Solver — Clean-Room MIT On-Chip Register-Pinned + Dynamic-SMEM PREF Walk Kernel
 *
 * Breakthrough #3A: `k_walk_m1_onchip<BLOCK_THREADS, MIN_BLOCKS, K_PIN, SMEM_PREF_SLOTS>`
 *   - Pins walkers b = 0 .. K_PIN - 1 (`WX`, `WY`, `hot128` = 20 scalar u32 GPRs/walker) in
 *     explicit compile-time scalar structs across the entire `steps_per_dispatch` loop
 *     (loaded once before batch 0, stepped 100% in registers, flushed once after the last batch).
 *   - Caches `PREF[b]` for b = 0 .. SMEM_PREF_SLOTS - 1 in bank-conflict-free dynamic shared memory
 *     (`SMEM_PREF_SLOTS * 2 * BLOCK_THREADS * sizeof(uint4)` bytes; 128-bit `LDS.128`/`STS.128`
 *     across 32-thread warps), falling back seamlessly to global/L2 `w_pts + pref_base_off` for
 *     b >= SMEM_PREF_SLOTS.
 *   - 100% bit-exact Wormhole V2 (`p140-v4`) + 20-IMAD Limb-7 trajectory, bidirectional ping-pong `PREF`
 *     parity, cold DP/rare state transitions, and checkpoint round-trip parity with `k_walk_batch_sm61`.
 *
 * Inclusion contract:
 *   Included into `native-solver/src/cuda_backend.cu` immediately after `k_walk_batch_sm61`.
 *   Host dispatch must guard `compute_major >= 6 (sm_61+) && !ctx->m1_warp_tiled_pts`
 *   and configure `cudaFuncAttributeMaxDynamicSharedMemorySize` with
 *   `cuda_onchip_dyn_smem_bytes(BLOCK_THREADS, SMEM_PREF_SLOTS)` when `SMEM_PREF_SLOTS > 0`.
 */

#ifndef KNG_CUDA_ONCHIP_WALK_CUH
#define KNG_CUDA_ONCHIP_WALK_CUH

#if defined(_MSC_VER) && !defined(__CUDA_ARCH__) && !defined(__builtin_expect)
#define __builtin_expect(expr, val) (expr)
#endif

static inline size_t cuda_onchip_dyn_smem_bytes(uint32_t block_threads, uint32_t smem_pref_slots) {
    return (size_t)smem_pref_slots * 2u * (size_t)block_threads * sizeof(uint4);
}

/* Explicit scalar register-pinned walker storage (NEVER a runtime-indexed local array -> 0 B spills). */
template <uint32_t K_PIN>
struct KngOnchipPinnedWalkers;

template <>
struct KngOnchipPinnedWalkers<0u> {};

template <>
struct KngOnchipPinnedWalkers<1u> {
    Fe256 wx0, wy0;
    uint4 hot0;
};

template <>
struct KngOnchipPinnedWalkers<2u> {
    Fe256 wx0, wy0, wx1, wy1;
    uint4 hot0, hot1;
};

template <>
struct KngOnchipPinnedWalkers<3u> {
    Fe256 wx0, wy0, wx1, wy1, wx2, wy2;
    uint4 hot0, hot1, hot2;
};

template <>
struct KngOnchipPinnedWalkers<4u> {
    Fe256 wx0, wy0, wx1, wy1, wx2, wy2, wx3, wy3;
    uint4 hot0, hot1, hot2, hot3;
};

template <uint32_t BLOCK_THREADS>
__device__ __forceinline__ Fe256 kng_onchip_load_smem_pref(
    const uint4 *__restrict__ s_dyn_pref,
    uint32_t b,
    uint32_t tid
) {
    const uint32_t off = b * (2u * BLOCK_THREADS) + tid;
    uint4 lo = s_dyn_pref[off];
    uint4 hi = s_dyn_pref[off + BLOCK_THREADS];
    Fe256 r = {{ lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w }};
    return r;
}

template <uint32_t BLOCK_THREADS>
__device__ __forceinline__ void kng_onchip_store_smem_pref(
    uint4 *__restrict__ s_dyn_pref,
    uint32_t b,
    uint32_t tid,
    const Fe256 &v
) {
    const uint32_t off = b * (2u * BLOCK_THREADS) + tid;
    s_dyn_pref[off]                 = make_uint4(v.d[0], v.d[1], v.d[2], v.d[3]);
    s_dyn_pref[off + BLOCK_THREADS] = make_uint4(v.d[4], v.d[5], v.d[6], v.d[7]);
}

#define KNG_ONCHIP_STEP_PINNED(B_IDX, DIR_DOWN, P_WX, P_WY, P_HOT)                                 \
    do {                                                                                           \
        const uint32_t _idx = (uint32_t)(B_IDX) * n_threads_grid + idx_base;                       \
        Fe256 _p;                                                                                  \
        if constexpr (DIR_DOWN) {                                                                  \
            if constexpr ((B_IDX) > 0u) {                                                          \
                if constexpr (REG_PREF_SLOTS > 0u) {                                               \
                    if ((uint32_t)(B_IDX) + 1u == b_th) {                                          \
                        _p = pref_edge;                                                            \
                    } else if constexpr (SMEM_PREF_SLOTS > 0u && (B_IDX) >= 1u &&                  \
                                         ((B_IDX) - 1u) < SMEM_PREF_SLOTS) {                       \
                        _p = kng_onchip_load_smem_pref<BLOCK_THREADS>(                             \
                            s_dyn_pref, (B_IDX) - 1u, tid);                                        \
                    } else {                                                                       \
                        _p = load_pts_off_ptr(w_pts + pref_base_off + (size_t)_idx);               \
                    }                                                                              \
                } else if constexpr (SMEM_PREF_SLOTS > 0u && (B_IDX) < SMEM_PREF_SLOTS) {          \
                    _p = kng_onchip_load_smem_pref<BLOCK_THREADS>(s_dyn_pref, (B_IDX), tid);       \
                } else {                                                                           \
                    _p = load_pts_off_ptr(w_pts + pref_base_off + (size_t)_idx);                   \
                }                                                                                  \
            }                                                                                      \
        } else {                                                                                   \
            if (__builtin_expect((uint32_t)(B_IDX) + 1u < b_th, 1)) {                              \
                if constexpr (REG_PREF_SLOTS > 0u) {                                               \
                    if constexpr ((B_IDX) == 0u) {                                                 \
                        _p = pref_edge;                                                            \
                    } else if constexpr (SMEM_PREF_SLOTS > 0u && (B_IDX) >= 1u &&                  \
                                         ((B_IDX) - 1u) < SMEM_PREF_SLOTS) {                       \
                        _p = kng_onchip_load_smem_pref<BLOCK_THREADS>(                             \
                            s_dyn_pref, (B_IDX) - 1u, tid);                                        \
                    } else {                                                                       \
                        _p = load_pts_off_ptr(w_pts + pref_base_off + (size_t)_idx);               \
                    }                                                                              \
                } else if constexpr (SMEM_PREF_SLOTS > 0u && (B_IDX) < SMEM_PREF_SLOTS) {          \
                    _p = kng_onchip_load_smem_pref<BLOCK_THREADS>(s_dyn_pref, (B_IDX), tid);       \
                } else {                                                                           \
                    _p = load_pts_off_ptr(w_pts + pref_base_off + (size_t)_idx);                   \
                }                                                                                  \
            }                                                                                      \
        }                                                                                          \
                                                                                                   \
        uint32_t _mode  = kng_hot_mode((P_HOT).w);                                                 \
        uint32_t _alive = (_mode != KNG_MODE_DEAD) ? 1u : 0u;                                      \
        uint32_t _jt    = kng_hot_j_next((P_HOT).w);                                               \
        Fe256    _dx;                                                                              \
        uint32_t _was_z = 0u;                                                                      \
        if (__builtin_expect(_alive != 0u, 1)) {                                                   \
            _dx    = fe_sub_walk_dev((P_WX), ld_jump_jx(_jt));                                     \
            _was_z = fe_is_zero_dev(_dx) ? 1u : 0u;                                                \
            _dx.d[0] |= _was_z;                                                                    \
        } else {                                                                                   \
            _dx = fe_one_dev();                                                                    \
        }                                                                                          \
                                                                                                   \
        Fe256 _inv_b;                                                                              \
        if constexpr (DIR_DOWN) {                                                                  \
            if constexpr ((B_IDX) > 0u) {                                                          \
                Fe256 _inv_next = fe_mul_walk(inv_all, _dx);                                       \
                _inv_b          = fe_mul_walk(inv_all, _p);                                        \
                inv_all         = _inv_next;                                                       \
            } else {                                                                               \
                _inv_b          = inv_all;                                                         \
            }                                                                                      \
        } else {                                                                                   \
            if (__builtin_expect((uint32_t)(B_IDX) + 1u < b_th, 1)) {                              \
                Fe256 _inv_next = fe_mul_walk(inv_all, _dx);                                       \
                _inv_b          = fe_mul_walk(inv_all, _p);                                        \
                inv_all         = _inv_next;                                                       \
            } else {                                                                               \
                _inv_b          = inv_all;                                                         \
            }                                                                                      \
        }                                                                                          \
                                                                                                   \
        uint32_t _j_next_out = 0u;                                                                 \
        uint32_t _keep_next  = 0u;                                                                 \
        if (__builtin_expect((_alive & (_was_z ^ 1u)) != 0u, 1)) {                                 \
            const uint32_t _it       = kng_hot_i_cur((P_HOT).w);                                   \
            const uint32_t _step_neg = kng_hot_step_neg((P_HOT).w);                                \
            const uint32_t _eps_in   = kng_hot_eps_neg((P_HOT).w);                                 \
            const uint32_t _esc_att  = kng_hot_esc_att((P_HOT).w);                                 \
            const uint32_t _l3_in    = kng_hot_lo7((P_HOT).w);                                     \
                                                                                                   \
            Fe256 _num = fe_mul_walk((P_WY), fe_sub_walk_dev(ld_jump_jx(_jt), ld_jump_jx(_it)));   \
            asm volatile("" ::: "memory");                                                         \
            {                                                                                      \
                Fe256 _db = ld_jump_jy(_jt);                                                       \
                fe_neg_cond_walk_nz(_db, _step_neg);                                               \
                _db = fe_add_wh_norm(ld_jump_jy(_it), _db);                                        \
                _num = fe_add_lazy_wh(_num, _db);                                                  \
            }                                                                                      \
            Fe256 _q       = fe_mul_walk(_num, _inv_b);                                            \
            asm volatile("" ::: "memory");                                                         \
            Fe256 _lam_cur = fe_add_wh_norm((P_WY), _q);                                           \
            if (__builtin_expect(!fe_is_zero_dev(_lam_cur), 1)) {                                  \
                fe_neg_cond_walk_nz(_lam_cur, _step_neg ^ 1u);                                     \
            }                                                                                      \
                                                                                                   \
            Fe256 _lam2   = fe_sqr_walk(_lam_cur);                                                 \
            (P_WY)        = _lam_cur;                                                              \
            Fe256 _jx_jt  = ld_jump_jx(_jt);                                                       \
            Fe256 _rx     = fe_sub2_norm(_lam2, (P_WX), _jx_jt);                                   \
            Fe256 _dx_prv = fe_sub_walk_dev(_rx, _jx_jt);                                          \
            int _sgn      = fe_limb7_msb_sign_walk_dev(                                            \
                ld_jump_jy(_jt), _lam_cur, _dx_prv, params.wh_fb_scratch, idx_base);               \
                                                                                                   \
            if (__builtin_expect(_sgn == 0, 0)) {                                                  \
                loc_ovf++;                                                                         \
                (P_HOT) = kng_hot_dead_u4();                                                       \
            } else {                                                                               \
                uint4 _jm = ld_jump_jm(_jt);                                                       \
                loc_tot++;                                                                         \
                if (__builtin_expect(_jt >= KNG_JUMP_COUNT, 0)) {                                  \
                    loc_eb += (_jt < KNG_HOT_JUMP_TOT) ? 1u : 0x10000u;                            \
                }                                                                                  \
                                                                                                   \
                uint32_t _raw_neg  = (_sgn < 0) ? 1u : 0u;                                         \
                uint32_t _eps_step = _eps_in ^ _raw_neg;                                           \
                uint32_t _smask    = 0u - _eps_in;                                                 \
                uint32_t _x0 = _jm.x ^ _smask, _x1 = _jm.y ^ _smask;                               \
                uint32_t _x2 = _jm.z ^ _smask, _x3 = _jm.w ^ _smask;                               \
                uint32_t _n0, _n1, _n2, _n3;                                                       \
                asm(                                                                               \
                    "{\n\t"                                                                        \
                    ".reg .u32 _cf;\n\t"                                                           \
                    "add.cc.u32  _cf, %12, 1;\n\t"                                                 \
                    "addc.cc.u32 %0,  %4,  %8;\n\t"                                                \
                    "addc.cc.u32 %1,  %5,  %9;\n\t"                                                \
                    "addc.cc.u32 %2,  %6,  %10;\n\t"                                               \
                    "addc.u32    %3,  %7,  %11;\n\t"                                               \
                    "}\n\t"                                                                        \
                    : "=r"(_n0), "=r"(_n1), "=r"(_n2), "=r"(_n3)                                   \
                    : "r"((P_HOT).x), "r"((P_HOT).y), "r"((P_HOT).z), "r"(_l3_in),                 \
                      "r"(_x0), "r"(_x1), "r"(_x2), "r"(_x3), "r"(_smask)                          \
                );                                                                                 \
                uint32_t _nl3 = _n3 & KNG_HOT_LO7_MASK;                                            \
                int32_t  _cy  = ((int32_t)_n3) >> 7;                                               \
                                                                                                   \
                uint32_t _jc = kng_wh_main_j(_rx.d[2], _rx.d[3]);                                  \
                bool _bounced = (_mode != KNG_MODE_CANON_ESC) &&                                   \
                                (_raw_neg == 1u) && (_jc == _jt) &&                                \
                                (_jt < KNG_JUMP_COUNT) &&                                          \
                                fe_lt_prenorm_dev((P_WX), _rx);                                    \
                                                                                                   \
                uint32_t _died = 0u;                                                               \
                if (__builtin_expect(!_bounced && _cy != 0, 0)) {                                  \
                    int32_t _nhi = w_shi32[_idx] + _cy;                                            \
                    w_shi32[_idx] = _nhi;                                                          \
                    if (__builtin_expect(_nhi >= (1 << 23) || _nhi <= -(1 << 23), 0)) {            \
                        loc_ovf++;                                                                 \
                        _died = 1u;                                                                \
                    }                                                                              \
                }                                                                                  \
                                                                                                   \
                if (__builtin_expect(_rx.d[5] <= any_dp_hi && _died == 0u, 0)) {                   \
                    int32_t _dp_cy = _bounced ? _cy : 0;                                           \
                    if (dev_thresh_hit(_rx, params.dp_thresh_hi, params.dp_thresh_lo)) {           \
                        if (emit_dp_cold(params.sched_L, params.k_br_mask, w_meta, w_shi32, w_rare,\
                                         dp_out, stride, _idx, _rx, _eps_step,                     \
                                         _n0, _n1, _n2, _nl3, _dp_cy, 0u)) {                       \
                            _died = 1u;                                                            \
                        }                                                                          \
                    } else if (params.enable_micro_dp != 0u &&                                     \
                               dev_thresh_hit(_rx, params.micro_dp_hi, params.micro_dp_lo)) {      \
                        (void)emit_dp_cold(params.sched_L, params.k_br_mask, w_meta, w_shi32,      \
                                           w_rare, dp_out, stride, _idx, _rx, _eps_step,           \
                                           _n0, _n1, _n2, _nl3, _dp_cy, 1u);                       \
                    }                                                                              \
                }                                                                                  \
                                                                                                   \
                if (__builtin_expect(_bounced, 0)) {                                               \
                    _rx  = (P_WX);                                                                 \
                    _n0  = (P_HOT).x;                                                              \
                    _n1  = (P_HOT).y;                                                              \
                    _n2  = (P_HOT).z;                                                              \
                    _nl3 = _l3_in;                                                                 \
                }                                                                                  \
                (P_WX) = _rx;                                                                      \
                                                                                                   \
                if (__builtin_expect(_died == 0u, 1)) {                                            \
                    uint32_t _step_neg_out, _eps_out, _esc_att_out;                                \
                    if (__builtin_expect(_mode != KNG_MODE_CANON_ESC &&                            \
                                         _raw_neg == 1u && _jc == _jt, 0)) {                       \
                        if (_bounced) {                                                            \
                            _eps_out      = _eps_in;                                               \
                            _step_neg_out = 1u;                                                    \
                            _esc_att_out  = 1u;                                                    \
                            _j_next_out   = kng_wh_esc_j(_rx.d[0], _rx.d[1], 0u);                  \
                        } else {                                                                   \
                            _eps_out      = _eps_step;                                             \
                            _step_neg_out = 1u;                                                    \
                            _j_next_out   = kng_wh_esc_j(_rx.d[0], _rx.d[1], _esc_att);            \
                            _esc_att_out  = (_esc_att + 1u) & 3u;                                  \
                        }                                                                          \
                    } else {                                                                       \
                        _eps_out      = _eps_step;                                                 \
                        _step_neg_out = _raw_neg;                                                  \
                        _esc_att_out  = 0u;                                                        \
                        _j_next_out   = _jc;                                                       \
                    }                                                                              \
                                                                                                   \
                    uint32_t _next_mode = _mode;                                                   \
                    if (__builtin_expect(_mode != KNG_MODE_NORM || do_rare != 0u, 0)) {            \
                        uint32_t _mj = step_canon_or_rare_cold(                                    \
                            params.max_trail_ticks, w_meta, w_rare, dp_out, stride, _idx,          \
                            _mode, _j_next_out, _esc_att_out, _rx.d[0], _rx.d[1], do_rare != 0u);  \
                        _next_mode  = _mj & 0xFFu;                                                 \
                        _j_next_out = _mj >> 8u;                                                   \
                    }                                                                              \
                                                                                                   \
                    if (__builtin_expect(_next_mode == KNG_MODE_DEAD, 0)) {                        \
                        _died = 1u;                                                                \
                    } else {                                                                       \
                        (P_HOT) = make_uint4(_n0, _n1, _n2,                                        \
                            kng_hot_pack_w(_nl3, _next_mode, _step_neg_out, _eps_out,              \
                                           _esc_att_out, _jt, _j_next_out));                       \
                    }                                                                              \
                }                                                                                  \
                                                                                                   \
                if (__builtin_expect(_died != 0u, 0)) {                                            \
                    (P_HOT) = kng_hot_dead_u4();                                                   \
                } else {                                                                           \
                    _keep_next = 1u;                                                               \
                }                                                                                  \
            }                                                                                      \
        } else if (_alive != 0u) {                                                                 \
            loc_ovf++;                                                                             \
            (P_HOT) = kng_hot_dead_u4();                                                           \
        }                                                                                          \
                                                                                                   \
        Fe256 _ndx;                                                                                \
        if (__builtin_expect(_keep_next != 0u, 1)) {                                               \
            _ndx = fe_sub_walk_dev((P_WX), ld_jump_jx(_j_next_out));                               \
            _ndx.d[0] |= (fe_is_zero_dev(_ndx) ? 1u : 0u);                                         \
        } else {                                                                                   \
            _ndx = fe_one_dev();                                                                   \
        }                                                                                          \
                                                                                                   \
        if constexpr (DIR_DOWN) {                                                                  \
            if (__builtin_expect((uint32_t)(B_IDX) + 1u < b_th, 1)) {                              \
                if constexpr (REG_PREF_SLOTS > 0u) {                                               \
                    if constexpr ((B_IDX) == 0u) {                                                 \
                        pref_edge = acc_next;                                                      \
                    } else if constexpr (SMEM_PREF_SLOTS > 0u && (B_IDX) >= 1u &&                  \
                                         ((B_IDX) - 1u) < SMEM_PREF_SLOTS) {                       \
                        kng_onchip_store_smem_pref<BLOCK_THREADS>(                                 \
                            s_dyn_pref, (B_IDX) - 1u, tid, acc_next);                              \
                    } else {                                                                       \
                        store_pts_off_ptr(w_pts + pref_base_off + (size_t)_idx, acc_next);         \
                    }                                                                              \
                } else if constexpr (SMEM_PREF_SLOTS > 0u && (B_IDX) < SMEM_PREF_SLOTS) {          \
                    kng_onchip_store_smem_pref<BLOCK_THREADS>(s_dyn_pref, (B_IDX), tid, acc_next); \
                } else {                                                                           \
                    store_pts_off_ptr(w_pts + pref_base_off + (size_t)_idx, acc_next);             \
                }                                                                                  \
                acc_next = fe_mul_walk_inl(acc_next, _ndx);                                        \
            } else {                                                                               \
                acc_next = _ndx;                                                                   \
            }                                                                                      \
        } else {                                                                                   \
            if constexpr ((B_IDX) == 0u) {                                                         \
                acc_next = _ndx;                                                                   \
            } else {                                                                               \
                if constexpr (REG_PREF_SLOTS > 0u) {                                               \
                    if ((uint32_t)(B_IDX) + 1u == b_th) {                                          \
                        pref_edge = acc_next;                                                      \
                    } else if constexpr (SMEM_PREF_SLOTS > 0u && (B_IDX) >= 1u &&                  \
                                         ((B_IDX) - 1u) < SMEM_PREF_SLOTS) {                       \
                        kng_onchip_store_smem_pref<BLOCK_THREADS>(                                 \
                            s_dyn_pref, (B_IDX) - 1u, tid, acc_next);                              \
                    } else {                                                                       \
                        store_pts_off_ptr(w_pts + pref_base_off + (size_t)_idx, acc_next);         \
                    }                                                                              \
                } else if constexpr (SMEM_PREF_SLOTS > 0u && (B_IDX) < SMEM_PREF_SLOTS) {          \
                    kng_onchip_store_smem_pref<BLOCK_THREADS>(s_dyn_pref, (B_IDX), tid, acc_next); \
                } else {                                                                           \
                    store_pts_off_ptr(w_pts + pref_base_off + (size_t)_idx, acc_next);             \
                }                                                                                  \
                acc_next = fe_mul_walk_inl(acc_next, _ndx);                                        \
            }                                                                                      \
        }                                                                                          \
    } while (0)

#define KNG_ONCHIP_RUN_MEM_LOOP()                                                                  \
    do {                                                                                           \
        const uint32_t _n_mem       = b_th - K_PIN;                                                \
        const uint32_t _b_start_mem = dir_down ? (b_th - 1u) : K_PIN;                              \
        const uint32_t _s_start_mem = dir_down ? 0u : K_PIN;                                       \
        uint32_t _idx_step = dir_down ? (0u - n_threads_grid) : n_threads_grid;                    \
        int64_t  _bstep_u4 = dir_down ? -((int64_t)n_threads_grid * 16LL)                          \
                                      :  ((int64_t)n_threads_grid * 16LL);                         \
        asm("" : "+r"(_idx_step), "+l"(_bstep_u4));                                                \
                                                                                                   \
        uint32_t _idx_cur = _b_start_mem * n_threads_grid + idx_base;                              \
        uint4 *_ptr_wx    = w_pts + (size_t)_idx_cur;                                              \
        uint4 *_ptr_hot   = w_hot128 + (size_t)_idx_cur;                                           \
                                                                                                   \
        uint4 _hot = load_hot128_ptr(_ptr_hot);                                                    \
        Fe256 _wx  = load_pts_cs_ptr(_ptr_wx);                                                     \
        Fe256 _p;                                                                                  \
        if (__builtin_expect(_s_start_mem + 1u < b_th, 1)) {                                       \
            if constexpr (REG_PREF_SLOTS > 0u) {                                                   \
                if (dir_down || (_b_start_mem == 0u)) {                                            \
                    _p = pref_edge;                                                                \
                } else if constexpr (SMEM_PREF_SLOTS > 0u) {                                       \
                    if (_b_start_mem >= 1u && (_b_start_mem - 1u) < SMEM_PREF_SLOTS) {             \
                        _p = kng_onchip_load_smem_pref<BLOCK_THREADS>(                             \
                            s_dyn_pref, _b_start_mem - 1u, tid);                                   \
                    } else {                                                                       \
                        uint4 *_p_pref = (uint4 *)((uintptr_t)_ptr_wx + wy_bytes +                 \
                                                   (wy_bytes << 1u));                              \
                        _p = load_pts_off_ptr(_p_pref);                                            \
                    }                                                                              \
                } else {                                                                           \
                    uint4 *_p_pref = (uint4 *)((uintptr_t)_ptr_wx + wy_bytes + (wy_bytes << 1u));  \
                    _p = load_pts_off_ptr(_p_pref);                                                \
                }                                                                                  \
            } else if constexpr (SMEM_PREF_SLOTS > K_PIN) {                                        \
                if (_b_start_mem < SMEM_PREF_SLOTS) {                                              \
                    _p = kng_onchip_load_smem_pref<BLOCK_THREADS>(s_dyn_pref, _b_start_mem, tid);  \
                } else {                                                                           \
                    uint4 *_p_pref = (uint4 *)((uintptr_t)_ptr_wx + wy_bytes + (wy_bytes << 1u));  \
                    _p = load_pts_off_ptr(_p_pref);                                                \
                }                                                                                  \
            } else {                                                                               \
                uint4 *_p_pref = (uint4 *)((uintptr_t)_ptr_wx + wy_bytes + (wy_bytes << 1u));      \
                _p = load_pts_off_ptr(_p_pref);                                                    \
            }                                                                                      \
        }                                                                                          \
                                                                                                   \
        _Pragma("unroll 1")                                                                        \
        for (uint32_t _m = 0u; _m < _n_mem; ++_m) {                                                \
            const uint32_t _s      = _s_start_mem + _m;                                            \
            const uint32_t _idx    = _idx_cur;                                                     \
            uint4 *const _cur_wx   = _ptr_wx;                                                      \
            uint4 *_cur_wy;                                                                        \
            asm("add.u64 %0, %1, %2;" : "=l"(_cur_wy) : "l"(_cur_wx), "l"(wy_bytes));              \
            uint4 *const _cur_hot  = _ptr_hot;                                                     \
            Fe256 _wlam = load_pts_cs_ptr(_cur_wy);                                                \
                                                                                                   \
            uint32_t _mode  = kng_hot_mode(_hot.w);                                                \
            uint32_t _alive = (_mode != KNG_MODE_DEAD) ? 1u : 0u;                                  \
            uint32_t _jt    = kng_hot_j_next(_hot.w);                                              \
            Fe256    _dx;                                                                          \
            uint32_t _was_z = 0u;                                                                  \
            if (__builtin_expect(_alive != 0u, 1)) {                                               \
                _dx    = fe_sub_walk_dev(_wx, ld_jump_jx(_jt));                                    \
                _was_z = fe_is_zero_dev(_dx) ? 1u : 0u;                                            \
                _dx.d[0] |= _was_z;                                                                \
            } else {                                                                               \
                _dx = fe_one_dev();                                                                \
            }                                                                                      \
                                                                                                   \
            Fe256 _inv_b;                                                                          \
            if (__builtin_expect(_s + 1u < b_th, 1)) {                                             \
                Fe256 _inv_next = fe_mul_walk(inv_all, _dx);                                       \
                asm volatile("" ::: "memory");                                                     \
                _inv_b          = fe_mul_walk(inv_all, _p);                                        \
                asm volatile("" ::: "memory");                                                     \
                inv_all         = _inv_next;                                                       \
            } else {                                                                               \
                _inv_b          = inv_all;                                                         \
            }                                                                                      \
                                                                                                   \
            Fe256    _rx         = fe_zero_dev();                                                  \
            uint32_t _j_next_out = 0u;                                                             \
            uint32_t _keep_next  = 0u;                                                             \
            if (__builtin_expect((_alive & (_was_z ^ 1u)) != 0u, 1)) {                             \
                const uint32_t _it       = kng_hot_i_cur(_hot.w);                                  \
                const uint32_t _step_neg = kng_hot_step_neg(_hot.w);                               \
                const uint32_t _eps_in   = kng_hot_eps_neg(_hot.w);                                \
                const uint32_t _esc_att  = kng_hot_esc_att(_hot.w);                                \
                const uint32_t _l3_in    = kng_hot_lo7(_hot.w);                                    \
                                                                                                   \
                Fe256 _num = fe_mul_walk(_wlam, fe_sub_walk_dev(ld_jump_jx(_jt), ld_jump_jx(_it)));\
                asm volatile("" ::: "memory");                                                     \
                {                                                                                  \
                    Fe256 _db = ld_jump_jy(_jt);                                                   \
                    fe_neg_cond_walk_nz(_db, _step_neg);                                           \
                    _db = fe_add_wh_norm(ld_jump_jy(_it), _db);                                    \
                    _num = fe_add_lazy_wh(_num, _db);                                              \
                }                                                                                  \
                Fe256 _q       = fe_mul_walk(_num, _inv_b);                                        \
                asm volatile("" ::: "memory");                                                     \
                Fe256 _lam_cur = fe_add_wh_norm(_wlam, _q);                                        \
                if (__builtin_expect(!fe_is_zero_dev(_lam_cur), 1)) {                              \
                    fe_neg_cond_walk_nz(_lam_cur, _step_neg ^ 1u);                                 \
                }                                                                                  \
                                                                                                   \
                Fe256 _lam2   = fe_sqr_walk(_lam_cur);                                             \
                store_pts_wt_ptr(_cur_wy, _lam_cur);                                               \
                Fe256 _jx_jt  = ld_jump_jx(_jt);                                                   \
                _rx           = fe_sub2_norm(_lam2, _wx, _jx_jt);                                  \
                Fe256 _dx_prv = fe_sub_walk_dev(_rx, _jx_jt);                                      \
                int _sgn      = fe_limb7_msb_sign_walk_dev(                                        \
                    ld_jump_jy(_jt), _lam_cur, _dx_prv, params.wh_fb_scratch, idx_base);           \
                                                                                                   \
                if (__builtin_expect(_sgn == 0, 0)) {                                              \
                    loc_ovf++;                                                                     \
                    store_hot128_ptr(_cur_hot, kng_hot_dead_u4());                                 \
                } else {                                                                           \
                    uint4 _jm = ld_jump_jm(_jt);                                                   \
                    loc_tot++;                                                                     \
                    if (__builtin_expect(_jt >= KNG_JUMP_COUNT, 0)) {                              \
                        loc_eb += (_jt < KNG_HOT_JUMP_TOT) ? 1u : 0x10000u;                        \
                    }                                                                              \
                                                                                                   \
                    uint32_t _raw_neg  = (_sgn < 0) ? 1u : 0u;                                     \
                    uint32_t _eps_step = _eps_in ^ _raw_neg;                                       \
                    uint32_t _smask    = 0u - _eps_in;                                             \
                    uint32_t _x0 = _jm.x ^ _smask, _x1 = _jm.y ^ _smask;                           \
                    uint32_t _x2 = _jm.z ^ _smask, _x3 = _jm.w ^ _smask;                           \
                    uint32_t _n0, _n1, _n2, _n3;                                                   \
                    asm(                                                                           \
                        "{\n\t"                                                                    \
                        ".reg .u32 _cf;\n\t"                                                       \
                        "add.cc.u32  _cf, %12, 1;\n\t"                                             \
                        "addc.cc.u32 %0,  %4,  %8;\n\t"                                            \
                        "addc.cc.u32 %1,  %5,  %9;\n\t"                                            \
                        "addc.cc.u32 %2,  %6,  %10;\n\t"                                           \
                        "addc.u32    %3,  %7,  %11;\n\t"                                           \
                        "}\n\t"                                                                    \
                        : "=r"(_n0), "=r"(_n1), "=r"(_n2), "=r"(_n3)                               \
                        : "r"(_hot.x), "r"(_hot.y), "r"(_hot.z), "r"(_l3_in),                      \
                          "r"(_x0), "r"(_x1), "r"(_x2), "r"(_x3), "r"(_smask)                      \
                    );                                                                             \
                    uint32_t _nl3 = _n3 & KNG_HOT_LO7_MASK;                                        \
                    int32_t  _cy  = ((int32_t)_n3) >> 7;                                           \
                                                                                                   \
                    uint32_t _jc = kng_wh_main_j(_rx.d[2], _rx.d[3]);                              \
                    bool _bounced = (_mode != KNG_MODE_CANON_ESC) &&                               \
                                    (_raw_neg == 1u) && (_jc == _jt) &&                            \
                                    (_jt < KNG_JUMP_COUNT) &&                                      \
                                    fe_lt_prenorm_dev(_wx, _rx);                                   \
                                                                                                   \
                    uint32_t _died = 0u;                                                           \
                    if (__builtin_expect(!_bounced && _cy != 0, 0)) {                              \
                        int32_t _nhi = w_shi32[_idx] + _cy;                                        \
                        w_shi32[_idx] = _nhi;                                                      \
                        if (__builtin_expect(_nhi >= (1 << 23) || _nhi <= -(1 << 23), 0)) {        \
                            loc_ovf++;                                                             \
                            _died = 1u;                                                            \
                        }                                                                          \
                    }                                                                              \
                                                                                                   \
                    if (__builtin_expect(_rx.d[5] <= any_dp_hi && _died == 0u, 0)) {               \
                        int32_t _dp_cy = _bounced ? _cy : 0;                                       \
                        if (dev_thresh_hit(_rx, params.dp_thresh_hi, params.dp_thresh_lo)) {       \
                            if (emit_dp_cold(params.sched_L, params.k_br_mask, w_meta, w_shi32,    \
                                             w_rare, dp_out, stride, _idx, _rx, _eps_step,         \
                                             _n0, _n1, _n2, _nl3, _dp_cy, 0u)) {                   \
                                _died = 1u;                                                        \
                            }                                                                      \
                        } else if (params.enable_micro_dp != 0u &&                                 \
                                   dev_thresh_hit(_rx, params.micro_dp_hi, params.micro_dp_lo)) {  \
                            (void)emit_dp_cold(params.sched_L, params.k_br_mask, w_meta, w_shi32,  \
                                               w_rare, dp_out, stride, _idx, _rx, _eps_step,       \
                                               _n0, _n1, _n2, _nl3, _dp_cy, 1u);                   \
                        }                                                                          \
                    }                                                                              \
                                                                                                   \
                    if (__builtin_expect(_bounced, 0)) {                                           \
                        _rx  = _wx;                                                                \
                        _n0  = _hot.x;                                                             \
                        _n1  = _hot.y;                                                             \
                        _n2  = _hot.z;                                                             \
                        _nl3 = _l3_in;                                                             \
                    }                                                                              \
                    store_pts_wt_ptr(_cur_wx, _rx);                                                \
                                                                                                   \
                    if (__builtin_expect(_died == 0u, 1)) {                                        \
                        uint32_t _step_neg_out, _eps_out, _esc_att_out;                            \
                        if (__builtin_expect(_mode != KNG_MODE_CANON_ESC &&                        \
                                             _raw_neg == 1u && _jc == _jt, 0)) {                   \
                            if (_bounced) {                                                        \
                                _eps_out      = _eps_in;                                           \
                                _step_neg_out = 1u;                                                \
                                _esc_att_out  = 1u;                                                \
                                _j_next_out   = kng_wh_esc_j(_rx.d[0], _rx.d[1], 0u);              \
                            } else {                                                               \
                                _eps_out      = _eps_step;                                         \
                                _step_neg_out = 1u;                                                \
                                _j_next_out   = kng_wh_esc_j(_rx.d[0], _rx.d[1], _esc_att);        \
                                _esc_att_out  = (_esc_att + 1u) & 3u;                              \
                            }                                                                      \
                        } else {                                                                   \
                            _eps_out      = _eps_step;                                             \
                            _step_neg_out = _raw_neg;                                              \
                            _esc_att_out  = 0u;                                                    \
                            _j_next_out   = _jc;                                                   \
                        }                                                                          \
                                                                                                   \
                        uint32_t _next_mode = _mode;                                               \
                        if (__builtin_expect(_mode != KNG_MODE_NORM || do_rare != 0u, 0)) {        \
                            uint32_t _mj = step_canon_or_rare_cold(                                \
                                params.max_trail_ticks, w_meta, w_rare, dp_out, stride, _idx,      \
                                _mode, _j_next_out, _esc_att_out, _rx.d[0], _rx.d[1],              \
                                do_rare != 0u);                                                    \
                            _next_mode  = _mj & 0xFFu;                                             \
                            _j_next_out = _mj >> 8u;                                               \
                        }                                                                          \
                                                                                                   \
                        if (__builtin_expect(_next_mode == KNG_MODE_DEAD, 0)) {                    \
                            _died = 1u;                                                            \
                        } else {                                                                   \
                            store_hot128_ptr(_cur_hot, make_uint4(_n0, _n1, _n2,                   \
                                kng_hot_pack_w(_nl3, _next_mode, _step_neg_out, _eps_out,          \
                                               _esc_att_out, _jt, _j_next_out)));                  \
                        }                                                                          \
                    }                                                                              \
                                                                                                   \
                    if (__builtin_expect(_died != 0u, 0)) {                                        \
                        store_hot128_ptr(_cur_hot, kng_hot_dead_u4());                             \
                    } else {                                                                       \
                        _keep_next = 1u;                                                           \
                    }                                                                              \
                }                                                                                  \
            } else if (_alive != 0u) {                                                             \
                loc_ovf++;                                                                         \
                store_hot128_ptr(_cur_hot, kng_hot_dead_u4());                                     \
            }                                                                                      \
                                                                                                   \
            if (__builtin_expect(_m + 1u < _n_mem, 1)) {                                           \
                _idx_cur += _idx_step;                                                             \
                asm("add.s64 %0, %0, %2;\n\t"                                                      \
                    "add.s64 %1, %1, %2;\n\t"                                                      \
                    : "+l"(_ptr_wx), "+l"(_ptr_hot)                                                \
                    : "l"(_bstep_u4));                                                             \
                _hot = load_hot128_ptr(_ptr_hot);                                                  \
                _wx  = load_pts_cs_ptr(_ptr_wx);                                                   \
                if (__builtin_expect(_s + 2u < b_th, 1)) {                                         \
                    if constexpr (REG_PREF_SLOTS > 0u && SMEM_PREF_SLOTS > 0u) {                   \
                        const uint32_t _b_nxt = dir_down ? (b_th - 2u - _m) : (K_PIN + _m + 1u);   \
                        if (_b_nxt >= 1u && (_b_nxt - 1u) < SMEM_PREF_SLOTS) {                     \
                            _p = kng_onchip_load_smem_pref<BLOCK_THREADS>(                         \
                                s_dyn_pref, _b_nxt - 1u, tid);                                     \
                        } else {                                                                   \
                            uint4 *_nxt_pref = (uint4 *)((uintptr_t)_ptr_wx + wy_bytes +           \
                                                         (wy_bytes << 1u));                        \
                            _p = load_pts_off_ptr(_nxt_pref);                                      \
                        }                                                                          \
                    } else if constexpr (REG_PREF_SLOTS == 0u && SMEM_PREF_SLOTS > K_PIN) {        \
                        const uint32_t _b_nxt = dir_down ? (b_th - 2u - _m) : (K_PIN + _m + 1u);   \
                        if (_b_nxt < SMEM_PREF_SLOTS) {                                            \
                            _p = kng_onchip_load_smem_pref<BLOCK_THREADS>(s_dyn_pref, _b_nxt, tid);\
                        } else {                                                                   \
                            uint4 *_nxt_pref = (uint4 *)((uintptr_t)_ptr_wx + wy_bytes +           \
                                                         (wy_bytes << 1u));                        \
                            _p = load_pts_off_ptr(_nxt_pref);                                      \
                        }                                                                          \
                    } else {                                                                       \
                        uint4 *_nxt_pref = (uint4 *)((uintptr_t)_ptr_wx + wy_bytes +               \
                                                     (wy_bytes << 1u));                            \
                        _p = load_pts_off_ptr(_nxt_pref);                                          \
                    }                                                                              \
                }                                                                                  \
            }                                                                                      \
                                                                                                   \
            Fe256 _ndx;                                                                            \
            if (__builtin_expect(_keep_next != 0u, 1)) {                                           \
                _ndx = fe_sub_walk_dev(_rx, ld_jump_jx(_j_next_out));                              \
                _ndx.d[0] |= (fe_is_zero_dev(_ndx) ? 1u : 0u);                                     \
            } else {                                                                               \
                _ndx = fe_one_dev();                                                               \
            }                                                                                      \
                                                                                                   \
            if (__builtin_expect(_s == 0u, 0)) {                                                   \
                acc_next = _ndx;                                                                   \
            } else {                                                                               \
                if constexpr (REG_PREF_SLOTS > 0u) {                                               \
                    const uint32_t _b_cur = dir_down ? (b_th - 1u - _m) : (K_PIN + _m);            \
                    if (dir_down ? (_b_cur == 0u) : (_b_cur + 1u == b_th)) {                       \
                        pref_edge = acc_next;                                                      \
                    } else if constexpr (SMEM_PREF_SLOTS > 0u) {                                   \
                        if (_b_cur >= 1u && (_b_cur - 1u) < SMEM_PREF_SLOTS) {                     \
                            kng_onchip_store_smem_pref<BLOCK_THREADS>(                             \
                                s_dyn_pref, _b_cur - 1u, tid, acc_next);                           \
                        } else {                                                                   \
                            uint4 *_cur_pref = (uint4 *)((uintptr_t)_cur_wy + (wy_bytes << 1u));   \
                            store_pts_off_ptr(_cur_pref, acc_next);                                \
                        }                                                                          \
                    } else {                                                                       \
                        uint4 *_cur_pref = (uint4 *)((uintptr_t)_cur_wy + (wy_bytes << 1u));       \
                        store_pts_off_ptr(_cur_pref, acc_next);                                    \
                    }                                                                              \
                } else if constexpr (SMEM_PREF_SLOTS > K_PIN) {                                    \
                    const uint32_t _b_cur = dir_down ? (b_th - 1u - _m) : (K_PIN + _m);            \
                    if (_b_cur < SMEM_PREF_SLOTS) {                                                \
                        kng_onchip_store_smem_pref<BLOCK_THREADS>(s_dyn_pref, _b_cur, tid, acc_next);\
                    } else {                                                                       \
                        uint4 *_cur_pref = (uint4 *)((uintptr_t)_cur_wy + (wy_bytes << 1u));       \
                        store_pts_off_ptr(_cur_pref, acc_next);                                    \
                    }                                                                              \
                } else {                                                                           \
                    uint4 *_cur_pref = (uint4 *)((uintptr_t)_cur_wy + (wy_bytes << 1u));           \
                    store_pts_off_ptr(_cur_pref, acc_next);                                        \
                }                                                                                  \
                acc_next = fe_mul_walk_inl(acc_next, _ndx);                                        \
            }                                                                                      \
        }                                                                                          \
    } while (0)

template <
    uint32_t BLOCK_THREADS,
    uint32_t MIN_BLOCKS = 1u,
    uint32_t K_PIN = 0u,
    uint32_t SMEM_PREF_SLOTS = 0u,
    uint32_t REG_PREF_SLOTS = 0u
>
__global__ __launch_bounds__(BLOCK_THREADS, MIN_BLOCKS)
void k_walk_m1_onchip(
    CudaWalkParams params,
    const uint32_t *__restrict__ lut,
    uint4 *__restrict__ w_pts,
    uint32_t *__restrict__ w_meta,
    uint4 *__restrict__ w_hot128,
    int32_t *__restrict__ w_shi32,
    uint4 *__restrict__ w_rare,
    kng_output_ring_t *__restrict__ dp_out
) {
    static_assert(BLOCK_THREADS >= 64u && (BLOCK_THREADS % 32u) == 0u && BLOCK_THREADS <= 1024u,
                  "BLOCK_THREADS must be a warp multiple in [64..1024]");
    static_assert(K_PIN <= 4u, "K_PIN must be in [0..4]");
    static_assert(REG_PREF_SLOTS <= 1u, "REG_PREF_SLOTS must be 0 or 1");
    static_assert(KNG_PTS_WX == 0u && KNG_PTS_WY == 2u && KNG_PTS_PREF == 6u,
                  "k_walk_m1_onchip assumes WX=0, WY=2, PREF=6 plane offsets");

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 610) && !KNG_M1_WARP_TILED_PTS
    constexpr bool k_onchip_arch_enabled =
#if (__CUDA_ARCH__ < 700)
        (SMEM_PREF_SLOTS == 0u) && ((BLOCK_THREADS * MIN_BLOCKS <= 256u) || (K_PIN == 0u)) &&
        ((REG_PREF_SLOTS == 0u) || (K_PIN <= 3u && BLOCK_THREADS * MIN_BLOCKS <= 256u));
#elif (__CUDA_ARCH__ < 800)
        (MIN_BLOCKS == 1u) &&
        ((SMEM_PREF_SLOTS == 0u) ||
         (BLOCK_THREADS == 256u && SMEM_PREF_SLOTS <= 2u) ||
         (BLOCK_THREADS == 128u && SMEM_PREF_SLOTS <= 4u) ||
         (BLOCK_THREADS == 512u && SMEM_PREF_SLOTS <= 1u)) &&
        ((BLOCK_THREADS * MIN_BLOCKS <= 256u) || (K_PIN == 0u && REG_PREF_SLOTS == 0u));
#else
        (REG_PREF_SLOTS == 0u) &&
        ((__CUDA_ARCH__ < 1000) || (K_PIN <= 2u) || (K_PIN == 3u && SMEM_PREF_SLOTS >= 3u));
#endif
    if constexpr (!k_onchip_arch_enabled) {
        (void)params;
        (void)lut;
        (void)w_pts;
        (void)w_meta;
        (void)w_hot128;
        (void)w_shi32;
        (void)w_rare;
        (void)dp_out;
        return;
    } else {
    constexpr uint32_t NUM_WARPS = BLOCK_THREADS / 32u;
    /* Cache the 20 hot jumps (16 main + 4 esc = 1,600 B) in SMEM so static + 96 KiB dynamic SMEM
     * (= 98,304 + 2,624 = 100,928 B <= 101,376 B) fits within Ada/Blackwell 99 KiB opt-in budget! */
    __shared__ uint4 s_jx_lo[KNG_HOT_JUMP_TOT];
    __shared__ uint4 s_jx_hi[KNG_HOT_JUMP_TOT];
    __shared__ uint4 s_jy_lo[KNG_HOT_JUMP_TOT];
    __shared__ uint4 s_jy_hi[KNG_HOT_JUMP_TOT];
    __shared__ uint4 s_jm[KNG_HOT_JUMP_TOT];
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    __shared__ Fe256 s_warp_roots[2u * NUM_WARPS];
#else
    __shared__ Fe256 s_warp_roots[NUM_WARPS];
#endif
    extern __shared__ uint4 s_dyn_pref[];
    (void)s_dyn_pref;

    const uint32_t tid            = threadIdx.x;
    const uint32_t stride         = params.num_walkers;
    const uint32_t b_th           = params.b_th;
    const uint32_t n_threads_grid = gridDim.x * BLOCK_THREADS;
    const uint32_t idx_base       = blockIdx.x * BLOCK_THREADS + tid;

    for (uint32_t k = tid; k < KNG_HOT_JUMP_TOT; k += BLOCK_THREADS) {
        Fe256 lx, ly;
        U128  lm;
        if (k < KNG_JUMP_COUNT) {
            lx = load_lut_fe(lut, (size_t)k * 8u);
            ly = load_lut_fe(lut, 4096u + (size_t)k * 8u);
            lm = load_lut_u128(lut, 8192u + (size_t)k * 4u);
        } else {
            uint32_t e = k - KNG_JUMP_COUNT;
            lx = load_lut_fe(lut, 10240u + (size_t)e * 8u);
            ly = load_lut_fe(lut, 10752u + (size_t)e * 8u);
            lm = load_lut_u128(lut, 11264u + (size_t)e * 4u);
        }
        s_jx_lo[k] = make_uint4(lx.d[0], lx.d[1], lx.d[2], lx.d[3]);
        s_jx_hi[k] = make_uint4(lx.d[4], lx.d[5], lx.d[6], lx.d[7]);
        s_jy_lo[k] = make_uint4(ly.d[0], ly.d[1], ly.d[2], ly.d[3]);
        s_jy_hi[k] = make_uint4(ly.d[4], ly.d[5], ly.d[6], ly.d[7]);
        s_jm[k]    = make_uint4(lm.w[0], lm.w[1], lm.w[2], lm.w[3]);
    }
    __syncthreads();

    auto ld_jump_jx = [&](uint32_t j) -> Fe256 {
        if (__builtin_expect(j < KNG_HOT_JUMP_TOT, 1)) {
            uint4 lo = s_jx_lo[j];
            uint4 hi = s_jx_hi[j];
            Fe256 o = {{ lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w }};
            return o;
        }
        return load_lut_fe(lut, 11520u + (size_t)(j - KNG_HOT_JUMP_TOT) * 8u);
    };
    auto ld_jump_jy = [&](uint32_t j) -> Fe256 {
        if (__builtin_expect(j < KNG_HOT_JUMP_TOT, 1)) {
            uint4 lo = s_jy_lo[j];
            uint4 hi = s_jy_hi[j];
            Fe256 o = {{ lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w }};
            return o;
        }
        return load_lut_fe(lut, 11776u + (size_t)(j - KNG_HOT_JUMP_TOT) * 8u);
    };
    auto ld_jump_jm = [&](uint32_t j) -> uint4 {
        if (__builtin_expect(j < KNG_HOT_JUMP_TOT, 1)) {
            return s_jm[j];
        }
        U128 lm = load_lut_u128(lut, 12032u + (size_t)(j - KNG_HOT_JUMP_TOT) * 4u);
        return make_uint4(lm.w[0], lm.w[1], lm.w[2], lm.w[3]);
    };

    uint32_t loc_tot = 0u;
    uint32_t loc_eb  = 0u;
    uint32_t loc_ovf = 0u;

    if (params.steps_per_dispatch == 0u || n_threads_grid == 0u ||
        b_th == 0u || (size_t)b_th * n_threads_grid > (size_t)stride) {
        return;
    }

    const size_t inv_tail_base = (size_t)8u * stride;
    const size_t wy_base_off   = (size_t)KNG_PTS_WY   * stride;
    const size_t pref_base_off = (size_t)KNG_PTS_PREF * stride;
    (void)pref_base_off;
    const uint64_t wy_bytes    = (uint64_t)wy_base_off * 16ULL;

    /* Load register-pinned walkers b = 0 .. min(K_PIN, b_th) - 1 ONCE before batch 0. */
    KngOnchipPinnedWalkers<K_PIN> pin;
    (void)pin;
    if constexpr (K_PIN >= 1u) {
        const uint32_t idx0 = idx_base;
        pin.wx0  = load_pts<KNG_LAYOUT_M1_LINEAR>(w_pts, KNG_PTS_WX, stride, idx0);
        pin.wy0  = load_pts<KNG_LAYOUT_M1_LINEAR>(w_pts, KNG_PTS_WY, stride, idx0);
        pin.hot0 = __ldcg(&w_hot128[idx0]);
    }
    if constexpr (K_PIN >= 2u) {
        if (1u < b_th) {
            const uint32_t idx1 = n_threads_grid + idx_base;
            pin.wx1  = load_pts<KNG_LAYOUT_M1_LINEAR>(w_pts, KNG_PTS_WX, stride, idx1);
            pin.wy1  = load_pts<KNG_LAYOUT_M1_LINEAR>(w_pts, KNG_PTS_WY, stride, idx1);
            pin.hot1 = __ldcg(&w_hot128[idx1]);
        }
    }
    if constexpr (K_PIN >= 3u) {
        if (2u < b_th) {
            const uint32_t idx2 = 2u * n_threads_grid + idx_base;
            pin.wx2  = load_pts<KNG_LAYOUT_M1_LINEAR>(w_pts, KNG_PTS_WX, stride, idx2);
            pin.wy2  = load_pts<KNG_LAYOUT_M1_LINEAR>(w_pts, KNG_PTS_WY, stride, idx2);
            pin.hot2 = __ldcg(&w_hot128[idx2]);
        }
    }
    if constexpr (K_PIN >= 4u) {
        if (3u < b_th) {
            const uint32_t idx3 = 3u * n_threads_grid + idx_base;
            pin.wx3  = load_pts<KNG_LAYOUT_M1_LINEAR>(w_pts, KNG_PTS_WX, stride, idx3);
            pin.wy3  = load_pts<KNG_LAYOUT_M1_LINEAR>(w_pts, KNG_PTS_WY, stride, idx3);
            pin.hot3 = __ldcg(&w_hot128[idx3]);
        }
    }

    Fe256 inv_all;
    Fe256 pref_edge = fe_one_dev();
    if (__builtin_expect(params.pref_valid != 0u, 1)) {
        uint4 lo = w_pts[inv_tail_base + (size_t)idx_base];
        uint4 hi = w_pts[inv_tail_base + (size_t)n_threads_grid + (size_t)idx_base];
        inv_all.d[0] = lo.x; inv_all.d[1] = lo.y; inv_all.d[2] = lo.z; inv_all.d[3] = lo.w;
        inv_all.d[4] = hi.x; inv_all.d[5] = hi.y; inv_all.d[6] = hi.z; inv_all.d[7] = hi.w;

        /* Preload active SMEM/reg PREF slots for batch 0's direction so cross-slice & checkpoint round-trips match 100%. */
        const bool first_dir_down = ((params.pref_parity & 1u) == 0u);
        if constexpr (REG_PREF_SLOTS > 0u) {
            if (b_th >= 2u) {
                const uint32_t edge_b = first_dir_down ? (b_th - 1u) : 0u;
                pref_edge = load_pts<KNG_LAYOUT_M1_LINEAR>(
                    w_pts, KNG_PTS_PREF, stride, edge_b * n_threads_grid + idx_base);
            }
            if constexpr (SMEM_PREF_SLOTS > 0u) {
                if (b_th >= 3u) {
                    const uint32_t smem_b_cap = b_th - 1u;
                    const uint32_t smem_b_hi  = ((SMEM_PREF_SLOTS + 1u) < smem_b_cap)
                                                ? (SMEM_PREF_SLOTS + 1u) : smem_b_cap;
                    #pragma unroll 1
                    for (uint32_t b = 1u; b < smem_b_hi; ++b) {
                        const uint32_t idx = b * n_threads_grid + idx_base;
                        kng_onchip_store_smem_pref<BLOCK_THREADS>(
                            s_dyn_pref, b - 1u, tid,
                            load_pts<KNG_LAYOUT_M1_LINEAR>(w_pts, KNG_PTS_PREF, stride, idx));
                    }
                }
            }
        } else if constexpr (SMEM_PREF_SLOTS > 0u) {
            const uint32_t smem_b_lo   = first_dir_down ? 1u : 0u;
            const uint32_t smem_b_cap  = first_dir_down ? b_th : (b_th - 1u);
            const uint32_t smem_b_hi   = (smem_b_cap < SMEM_PREF_SLOTS) ? smem_b_cap : SMEM_PREF_SLOTS;
            #pragma unroll 1
            for (uint32_t b = smem_b_lo; b < smem_b_hi; ++b) {
                const uint32_t idx = b * n_threads_grid + idx_base;
                kng_onchip_store_smem_pref<BLOCK_THREADS>(
                    s_dyn_pref, b, tid,
                    load_pts<KNG_LAYOUT_M1_LINEAR>(w_pts, KNG_PTS_PREF, stride, idx));
            }
        }
    } else {
        auto init_pref_one = [&](uint32_t b, uint32_t idx, const Fe256 &wx, uint32_t hw, Fe256 &acc) {
            uint32_t mode = kng_hot_mode(hw);
            Fe256 dx = fe_one_dev();
            if (__builtin_expect(mode != KNG_MODE_DEAD, 1)) {
                uint32_t jt = kng_hot_j_next(hw);
                dx = fe_sub_walk_dev(wx, ld_jump_jx(jt));
                if (fe_is_zero_dev(dx)) dx = fe_one_dev();
            }
            if (b == 0u) {
                acc = dx;
            } else {
                if constexpr (REG_PREF_SLOTS > 0u) {
                    if (b + 1u == b_th) {
                        pref_edge = acc;
                    } else if constexpr (SMEM_PREF_SLOTS > 0u) {
                        if ((b - 1u) < SMEM_PREF_SLOTS) {
                            kng_onchip_store_smem_pref<BLOCK_THREADS>(s_dyn_pref, b - 1u, tid, acc);
                        } else {
                            store_pts<KNG_LAYOUT_M1_LINEAR>(w_pts, KNG_PTS_PREF, stride, idx, acc);
                        }
                    } else {
                        store_pts<KNG_LAYOUT_M1_LINEAR>(w_pts, KNG_PTS_PREF, stride, idx, acc);
                    }
                } else if constexpr (SMEM_PREF_SLOTS > 0u) {
                    if (b < SMEM_PREF_SLOTS) {
                        kng_onchip_store_smem_pref<BLOCK_THREADS>(s_dyn_pref, b, tid, acc);
                    } else {
                        store_pts<KNG_LAYOUT_M1_LINEAR>(w_pts, KNG_PTS_PREF, stride, idx, acc);
                    }
                } else {
                    store_pts<KNG_LAYOUT_M1_LINEAR>(w_pts, KNG_PTS_PREF, stride, idx, acc);
                }
                acc = fe_mul_walk(acc, dx);
            }
        };

        Fe256 acc = fe_one_dev();
        if constexpr (K_PIN >= 1u) {
            init_pref_one(0u, idx_base, pin.wx0, pin.hot0.w, acc);
        }
        if constexpr (K_PIN >= 2u) {
            if (1u < b_th) {
                init_pref_one(1u, n_threads_grid + idx_base, pin.wx1, pin.hot1.w, acc);
            }
        }
        if constexpr (K_PIN >= 3u) {
            if (2u < b_th) {
                init_pref_one(2u, 2u * n_threads_grid + idx_base, pin.wx2, pin.hot2.w, acc);
            }
        }
        if constexpr (K_PIN >= 4u) {
            if (3u < b_th) {
                init_pref_one(3u, 3u * n_threads_grid + idx_base, pin.wx3, pin.hot3.w, acc);
            }
        }
        uint32_t idx = K_PIN * n_threads_grid + idx_base;
        #pragma unroll 1
        for (uint32_t b = K_PIN; b < b_th; ++b, idx += n_threads_grid) {
            uint32_t hw = __ldcs(&w_hot128[idx]).w;
            Fe256    wx = load_pts<KNG_LAYOUT_M1_LINEAR>(w_pts, KNG_PTS_WX, stride, idx);
            init_pref_one(b, idx, wx, hw, acc);
        }
        inv_all = block_batch_inv_walk<BLOCK_THREADS>(acc, s_warp_roots);
    }

    const uint32_t any_dp_hi = (params.enable_micro_dp != 0u && params.micro_dp_hi > params.dp_thresh_hi)
        ? params.micro_dp_hi : params.dp_thresh_hi;

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 1000 || __CUDA_ARCH__ <= 800)
    auto ld_u4_stream = [](const uint4 *ptr) -> uint4 {
        uint4 v;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ <= 800)
        asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];"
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
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ <= 800)
        asm volatile("st.global.cg.v4.u32 [%0], {%1,%2,%3,%4};"
            :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
            : "memory");
#else
        asm volatile("st.global.wt.v4.u32 [%0], {%1,%2,%3,%4};"
            :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
            : "memory");
#endif
    };
#else
    /* Persisting L2 bin-packing accounting for on-chip K_PIN (GPR) and SMEM_PREF_SLOTS (SMEM) savings. */
    uint64_t pol_last = 0ULL, pol_norm = 0ULL;
    asm("createpolicy.fractional.L2::evict_last.b64   %0, 1.0;" : "=l"(pol_last));
    asm("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(pol_norm));
    uint64_t pol_hot  = pol_norm;
    uint64_t pol_pref = pol_norm;
    {
        const uint32_t mem_w_th    = (b_th > K_PIN) ? (b_th - K_PIN) : 0u;
        const uint32_t mem_pref_th = (b_th > SMEM_PREF_SLOTS) ? (b_th - SMEM_PREF_SLOTS) : 0u;
        const uint64_t mem_walkers = (uint64_t)mem_w_th * (uint64_t)n_threads_grid;
        const uint64_t wx_wy_bytes = mem_walkers * 64ULL;
        if ((uint64_t)params.persist_l2_bytes > wx_wy_bytes) {
            const uint64_t spare_bytes = (uint64_t)params.persist_l2_bytes - wx_wy_bytes;
            const uint64_t hot_per_blk = (uint64_t)mem_w_th * (uint64_t)BLOCK_THREADS * 16ULL;
            const uint64_t hot_total   = mem_walkers * 16ULL;
            if (spare_bytes >= hot_total) {
                pol_hot = pol_last;
                const uint64_t pref_per_blk = (uint64_t)mem_pref_th * (uint64_t)BLOCK_THREADS * 32ULL;
                if (pref_per_blk == 0ULL ||
                    ((uint64_t)blockIdx.x + 1ULL) * pref_per_blk <= (spare_bytes - hot_total)) {
                    pol_pref = pol_last;
                }
            } else if (hot_per_blk == 0ULL ||
                       ((uint64_t)blockIdx.x + 1ULL) * hot_per_blk <= spare_bytes) {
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
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 1000 || __CUDA_ARCH__ <= 800)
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
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 1000 || __CUDA_ARCH__ <= 800)
        st_u4_stream(ptr,                  make_uint4(v.d[0], v.d[1], v.d[2], v.d[3]));
        st_u4_stream(ptr + (size_t)stride, make_uint4(v.d[4], v.d[5], v.d[6], v.d[7]));
#else
        st_u4_pol(ptr,                  make_uint4(v.d[0], v.d[1], v.d[2], v.d[3]), pol_pref);
        st_u4_pol(ptr + (size_t)stride, make_uint4(v.d[4], v.d[5], v.d[6], v.d[7]), pol_pref);
#endif
    };
    auto load_pts_cs_ptr = [&](const uint4 *ptr) -> Fe256 {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 1000 || __CUDA_ARCH__ <= 800)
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
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 1000 || __CUDA_ARCH__ <= 800)
        st_u4_stream(ptr,                  make_uint4(v.d[0], v.d[1], v.d[2], v.d[3]));
        st_u4_stream(ptr + (size_t)stride, make_uint4(v.d[4], v.d[5], v.d[6], v.d[7]));
#else
        st_u4_pol(ptr,                  make_uint4(v.d[0], v.d[1], v.d[2], v.d[3]), pol_last);
        st_u4_pol(ptr + (size_t)stride, make_uint4(v.d[4], v.d[5], v.d[6], v.d[7]), pol_last);
#endif
    };
    auto load_hot128_ptr = [&](const uint4 *ptr) -> uint4 {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 1000 || __CUDA_ARCH__ <= 800)
        return ld_u4_stream(ptr);
#else
        return ld_u4_pol(ptr, pol_hot);
#endif
    };
    auto store_hot128_ptr = [&](uint4 *ptr, uint4 v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 1000 || __CUDA_ARCH__ <= 800)
        st_u4_stream(ptr, v);
#else
        st_u4_pol(ptr, v, pol_hot);
#endif
    };

    #pragma unroll 1
    for (uint32_t batch = 0u; batch < params.steps_per_dispatch; ++batch) {
        const uint32_t do_rare = (((params.batch_base + (uint64_t)batch) & (uint64_t)params.k_br_mask) == 0ULL) ? 1u : 0u;
        const bool dir_down    = (((params.pref_parity + batch) & 1u) == 0u);
        Fe256 acc_next         = fe_one_dev();

        if constexpr (K_PIN == 0u) {
            KNG_ONCHIP_RUN_MEM_LOOP();
        } else {
            #pragma unroll 1
            for (uint32_t phase = 0u; phase < 2u; ++phase) {
                const bool do_pinned = dir_down ? (phase == 1u) : (phase == 0u);
                if (do_pinned) {
                    if (dir_down) {
                        if constexpr (K_PIN >= 4u) {
                            if (3u < b_th) { KNG_ONCHIP_STEP_PINNED(3u, true,  pin.wx3, pin.wy3, pin.hot3); }
                        }
                        if constexpr (K_PIN >= 3u) {
                            if (2u < b_th) { KNG_ONCHIP_STEP_PINNED(2u, true,  pin.wx2, pin.wy2, pin.hot2); }
                        }
                        if constexpr (K_PIN >= 2u) {
                            if (1u < b_th) { KNG_ONCHIP_STEP_PINNED(1u, true,  pin.wx1, pin.wy1, pin.hot1); }
                        }
                        if constexpr (K_PIN >= 1u) {
                            KNG_ONCHIP_STEP_PINNED(0u, true,  pin.wx0, pin.wy0, pin.hot0);
                        }
                    } else {
                        if constexpr (K_PIN >= 1u) {
                            KNG_ONCHIP_STEP_PINNED(0u, false, pin.wx0, pin.wy0, pin.hot0);
                        }
                        if constexpr (K_PIN >= 2u) {
                            if (1u < b_th) { KNG_ONCHIP_STEP_PINNED(1u, false, pin.wx1, pin.wy1, pin.hot1); }
                        }
                        if constexpr (K_PIN >= 3u) {
                            if (2u < b_th) { KNG_ONCHIP_STEP_PINNED(2u, false, pin.wx2, pin.wy2, pin.hot2); }
                        }
                        if constexpr (K_PIN >= 4u) {
                            if (3u < b_th) { KNG_ONCHIP_STEP_PINNED(3u, false, pin.wx3, pin.wy3, pin.hot3); }
                        }
                    }
                } else if (b_th > K_PIN) {
                    KNG_ONCHIP_RUN_MEM_LOOP();
                }
            }
        }

        inv_all = block_batch_inv_walk<BLOCK_THREADS>(acc_next, s_warp_roots);
    }

    /* Flush register-pinned walkers b = 0 .. min(K_PIN, b_th) - 1 ONCE after the final batch. */
    if constexpr (K_PIN >= 1u) {
        const uint32_t idx0 = idx_base;
        store_pts<KNG_LAYOUT_M1_LINEAR>(w_pts, KNG_PTS_WX, stride, idx0, pin.wx0);
        store_pts<KNG_LAYOUT_M1_LINEAR>(w_pts, KNG_PTS_WY, stride, idx0, pin.wy0);
        __stcg(&w_hot128[idx0], pin.hot0);
    }
    if constexpr (K_PIN >= 2u) {
        if (1u < b_th) {
            const uint32_t idx1 = n_threads_grid + idx_base;
            store_pts<KNG_LAYOUT_M1_LINEAR>(w_pts, KNG_PTS_WX, stride, idx1, pin.wx1);
            store_pts<KNG_LAYOUT_M1_LINEAR>(w_pts, KNG_PTS_WY, stride, idx1, pin.wy1);
            __stcg(&w_hot128[idx1], pin.hot1);
        }
    }
    if constexpr (K_PIN >= 3u) {
        if (2u < b_th) {
            const uint32_t idx2 = 2u * n_threads_grid + idx_base;
            store_pts<KNG_LAYOUT_M1_LINEAR>(w_pts, KNG_PTS_WX, stride, idx2, pin.wx2);
            store_pts<KNG_LAYOUT_M1_LINEAR>(w_pts, KNG_PTS_WY, stride, idx2, pin.wy2);
            __stcg(&w_hot128[idx2], pin.hot2);
        }
    }
    if constexpr (K_PIN >= 4u) {
        if (3u < b_th) {
            const uint32_t idx3 = 3u * n_threads_grid + idx_base;
            store_pts<KNG_LAYOUT_M1_LINEAR>(w_pts, KNG_PTS_WX, stride, idx3, pin.wx3);
            store_pts<KNG_LAYOUT_M1_LINEAR>(w_pts, KNG_PTS_WY, stride, idx3, pin.wy3);
            __stcg(&w_hot128[idx3], pin.hot3);
        }
    }

    /* Flush valid dynamic-SMEM and register PREF slots back to global w_pts so next slice / checkpoint is 100% bit-exact. */
    if constexpr (REG_PREF_SLOTS > 0u) {
        const bool last_dir_down = (((params.pref_parity + params.steps_per_dispatch - 1u) & 1u) == 0u);
        if (b_th >= 2u) {
            const uint32_t edge_b = last_dir_down ? 0u : (b_th - 1u);
            store_pts<KNG_LAYOUT_M1_LINEAR>(
                w_pts, KNG_PTS_PREF, stride, edge_b * n_threads_grid + idx_base, pref_edge);
        }
        if constexpr (SMEM_PREF_SLOTS > 0u) {
            if (b_th >= 3u) {
                const uint32_t smem_b_cap = b_th - 1u;
                const uint32_t smem_b_hi  = ((SMEM_PREF_SLOTS + 1u) < smem_b_cap)
                                            ? (SMEM_PREF_SLOTS + 1u) : smem_b_cap;
                #pragma unroll 1
                for (uint32_t b = 1u; b < smem_b_hi; ++b) {
                    const uint32_t idx = b * n_threads_grid + idx_base;
                    store_pts<KNG_LAYOUT_M1_LINEAR>(
                        w_pts, KNG_PTS_PREF, stride, idx,
                        kng_onchip_load_smem_pref<BLOCK_THREADS>(s_dyn_pref, b - 1u, tid));
                }
            }
        }
    } else if constexpr (SMEM_PREF_SLOTS > 0u) {
        const bool last_dir_down  = (((params.pref_parity + params.steps_per_dispatch - 1u) & 1u) == 0u);
        const uint32_t smem_b_lo  = last_dir_down ? 0u : 1u;
        const uint32_t smem_b_cap = last_dir_down ? (b_th - 1u) : b_th;
        const uint32_t smem_b_hi  = (smem_b_cap < SMEM_PREF_SLOTS) ? smem_b_cap : SMEM_PREF_SLOTS;
        #pragma unroll 1
        for (uint32_t b = smem_b_lo; b < smem_b_hi; ++b) {
            const uint32_t idx = b * n_threads_grid + idx_base;
            store_pts<KNG_LAYOUT_M1_LINEAR>(
                w_pts, KNG_PTS_PREF, stride, idx,
                kng_onchip_load_smem_pref<BLOCK_THREADS>(s_dyn_pref, b, tid));
        }
    }

    w_pts[inv_tail_base + (size_t)idx_base]                          = make_uint4(inv_all.d[0], inv_all.d[1], inv_all.d[2], inv_all.d[3]);
    w_pts[inv_tail_base + (size_t)n_threads_grid + (size_t)idx_base] = make_uint4(inv_all.d[4], inv_all.d[5], inv_all.d[6], inv_all.d[7]);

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
    if ((tid & 31u) == 0u) {
        if (loc_ord   != 0u) atomicAdd(&dp_out->ord_steps,    loc_ord);
        if (loc_esc   != 0u) atomicAdd(&dp_out->esc_steps,    loc_esc);
        if (loc_brent != 0u) atomicAdd(&dp_out->brent_steps,  loc_brent);
        if (loc_ovf   != 0u) atomicAdd(&dp_out->ovf_respawns, loc_ovf);
    }
    } /* if constexpr (k_onchip_arch_enabled) */
#else
    /* Compile-safe zero-spill stub for < sm_61 and warp-tiled targets (host guards dispatch). */
    (void)params;
    (void)lut;
    (void)w_pts;
    (void)w_meta;
    (void)w_hot128;
    (void)w_shi32;
    (void)w_rare;
    (void)dp_out;
#endif
}

#undef KNG_ONCHIP_STEP_PINNED
#undef KNG_ONCHIP_RUN_MEM_LOOP

#endif /* KNG_CUDA_ONCHIP_WALK_CUH */
