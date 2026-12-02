# BTCroo Native Solver — GPU Optimization Matrix

Canonical tracker of every GPU model and architecture (`sm_XX` / RDNA) we have **specifically optimized**, **benchmarked**, or **queued** for `native-solver`.

## Status Legend

- **Optimized (Kernel + Shape):** Dedicated architecture-level kernel/PTX optimization AND launch-shape tuning verified with `--gpu-verify`, `0 B` register spills, and WDDM-safe slice times (`<= 35 ms`).
- **Benchmarked (Shape-Tuned):** Verified with `--gpu-verify` and swept across `(BLOCK_THREADS, BLOCKS_PER_SM, b_th)` with tuned preset locked in `src/cuda_backend.cu`; no dedicated PTX/ISA rewrite yet.
- **Autoresearch Target:** Active / next Runpod autoresearch loop target.
- **Planned (Phase 1 Sweep):** Queued for Phase 1 cloud shape sweep & fatbin validation.
- **Parked (Phase 2):** Deferred until after Phase 1 CUDA optimization completes.

## GPU Optimization & Benchmark Table

| GPU Model | Arch (`sm`) | Hardware (SMs / L2 / VRAM) | Optimization Status | Profile & Tuned Shape (`layout`, `blk/SM × thr`, `b_th`, walkers) | Active `Gops/s` | Sustained / Power / Temp | CUDA & Commit | Key Architecture-Specific Optimizations |
| :--- | :---: | :--- | :--- | :--- | :---: | :--- | :--- | :--- |
| **NVIDIA GeForce RTX 2070** | `sm_75` (Turing) | 36 SMs / 4 MB L2 / 8 GB GDDR6 | **Optimized (Kernel + Shape)** | `sm_75-turing` · `m=2`, `1 × 512`, `b_th=928`, `17,104,896` walkers, `0 B` spills | **`2.0712`** | `~1.98 Gops/s` pool @ `148 W`, `53 °C` | CUDA 12.x · `c783dce` | Row-Pair `IMAD.WIDE.U32.X` field math, 1-pass `m=2` cooperative batch inv, 4-subcore `block_batch_inv_m2`, branchless SafeGCD30, 15-phase `w_hot64` (`180.27 B/step`), `LDS.128` SMEM LUT, `__ldcs`/`__stcs` |
| **NVIDIA GeForce GTX 1070 Ti** | `sm_61` (Pascal) | 19 SMs / 2 MB L2 / 8 GB GDDR5 | **Optimized (Kernel + Shape)** | `sm_61-pascal` · `m=1`, `1 × 512`, `b_th=1024`, `9,961,472` walkers, `0 B` spills | **`0.8475`** | `~0.794 Gops/s` pool | CUDA 12.x · `6b36691` | Dedicated `k_walk_batch_sm61`, 16-bit XMAD Karatsuba, 35-inst `mul128_row_sm61`, `__noinline__` tight live ranges (`41` regs), `__stwt` streaming |
| **NVIDIA GeForce RTX 5080** | `sm_120` (Blackwell GB203) | 84 SMs / 64 MiB L2 / 16 GB GDDR7 | **Optimized (Kernel + Shape)** | `sm_120-blackwell` · `m=1`, `1 × 512`, `b_th=14`, `602,112` walkers, `0 B` spills (`128` regs) | **`9.2803`** *(+110.5% vs `4.4079` base)* | `8.92 Gops/s` balanced @ `350 W`, `54–58 °C`, slice `26.33 / 26.59 ms` | CUDA `12.8.93` · `b75d7ee` | 30-run autoresearch: `m=1` (`5M+1S`, 0 SHFL/SEL/jlog), 6-mul coop half-warp butterfly + 4-warp 8-way dual-predicate PTX SafeGCD30, block-granular `40+24 MiB` persisting/normal L2 bin-packing (`LDG/STG.E.EF`), cold-borrow `fe_sub_opt`/`fe_sub2_norm`/`fe_neg` + cold-`c3` `fe_reduce_512`, 1-ahead `PREF`, `LDS.64 s_jm_lo`, 4 running `uint4*` ptrs |
| **NVIDIA GeForce RTX 4090** | `sm_89` (Ada AD102) | 128 SMs / 72 MiB L2 / 24 GB GDDR6X | **Optimized (Kernel + Shape)** | `sm_89-ada` · `m=2`, `1 × 512`, `b_th=12`, `786,432` walkers, `0 B` spills (`126` regs) | **`10.4417`** *(+114.7% vs `4.8627` base)* | `10.46 Gops/s` kern @ `451 W`, `59 °C`, slice `26.55 / 27.39 ms` | CUDA `12.8.93` · `b75d7ee` | Dynamic L2-resident `b_th=12` (`69.2 MB <= 72 MiB` L2, fixing `39.32 ms` baseline TDR violation), 2-lane coop half-warp butterfly + 8-way dual-predicate PTX SafeGCD30; `b75d7ee` also enables `sm_80+` persisting/normal L2 bin-packing (`pol_wx`/`pol_norm`/`pol_first`) + cold-borrow/cold-`c3` field math |
| **NVIDIA A40** *(GA102 ref for RTX 3090 / A6000)* | `sm_86` (Ampere GA102) | 84 SMs / 6 MiB L2 / 48 GB GDDR6 | **Optimized (Kernel + Shape)** | `sm_86-ampere` · `m=2`, `1 × 512`, `b_th=6`, `258,048` walkers, `0 B` spills (`126` regs) | **`3.4259`** *(+13.4% vs `3.0209` base)* | `3.43 Gops/s` kern @ `298 W`, `52 °C`, slice `25.65 / 25.81 ms` | CUDA `12.8.93` · `b75d7ee` | Small-L2 auto-sizing (`PREF + hot64 = 6.1 MB` hits 6 MiB L2, fixing `41.98 ms` baseline TDR violation), 8-way dual-predicate PTX SafeGCD30, small-L2-aware `pol_wx=pol_norm` guard (protects `PREF+hot64` without thrashing 6 MiB L2) |
| **NVIDIA RTX PRO 4500 Blackwell** | `sm_120` (Blackwell GB203) | 82 SMs / 64 MiB L2 / 32 GB GDDR7 (200 W) | **Optimized (Kernel + Shape)** | `sm_120-blackwell` · `m=1`, `1 × 512`, `b_th=14`, `587,776` walkers, `0 B` spills (`128` regs) | **`6.3641`** *(m=2 sweep, +60.3% vs `3.9708` base)* | `31.8 Mops/s/W` @ `200 W`, `54 °C`, slice `25.47 / 25.86 ms` | CUDA `12.8.93` · `b75d7ee` | Secure Cloud workstation validation + 9-arch CUDA 12.8 fatbin verification; `6.3641 Gops/s` measured on `m=2` `b_th=14` prior to final `m=1` breakthrough — automatically inherits `b75d7ee` `m=1` L2-packed `sm_120` kernel (`b_th=14`, `62.8 MiB <= 64 MiB` L2) |
| **NVIDIA GeForce RTX 5090 / RTX PRO 6000** | `sm_120` (Blackwell GB202) | 170–188 SMs / 96–128 MiB L2 / 32–96 GB | **Planned (When Available)** | `sm_120-blackwell` · dynamic `cuda_l2_b_th_m1` (`b_th=10`, `870,400` walkers on 5090) | *Pending HW* | *Pending HW* | CUDA `12.8.93` · `b75d7ee` | Inherits `sm_120` `m=1` kernel + dynamic L2 auto-sizing (`93.0 MiB <= 96 MiB` L2 on RTX 5090) & block-granular persisting L2 packing; awaiting direct hardware measurement |
| **AMD Radeon RX 9070 XT** | `RDNA 4` (Vulkan) | 64 CUs / 16 GB GDDR6 | **Parked (Phase 2)** | `vulkan_amd_stub.c` (SPIR-V 1.6 Wave32 planned) | *Parked* | *Parked* | *Parked* | Deferred behind Phase 1 CUDA optimization |

---

## Graduation & Recording Protocol

Before moving any GPU row to **Benchmarked (Shape-Tuned)** or **Optimized (Kernel + Shape)**, verify and record all of the following:

1. **Host Parity Gate:** `make verify` passes all 10 suites under ASan+UBSan (`0` failures).
2. **GPU Exactness Gate:** `./kangaroo-native --gpu-verify --ignore-fan-zero --schedule ../web/public/sched_xiii_bal_7200_nb128.k13` passes 100% (`256/256` curve invariants, `32/32` 64-step bit-parity incl. `w_rare` + step-7 checkpoint round-trip, and exact Full + Micro DPs).
3. **Register & Spill Check:** `nvcc -Xptxas=-v` reports `0 bytes spill stores, 0 bytes spill loads` for `k_walk_batch` on the target `sm_XX`.
4. **WDDM TDR Safety:** Steady-state `max_slice_ms <= 35.0 ms` under `--offline-bench`.
5. **Reproducible Measurement:** Record the median `active_gops_s`, `avg_slice_ms`, `avg_power_w`, `max_temp_c`, exact CUDA version (`nvcc --version`), and git commit SHA after running `scripts/bench_matrix.sh` (or finalizing an autoresearch loop).
6. **Zero Cross-Arch Regressions:** Any `sm_XX`-specific kernel path must either stay faster across all architectures or be cleanly gated on `__CUDA_ARCH__` / `cuda_select_arch_profile()` so already-optimized GPUs (`sm_61`, `sm_75`, etc.) never regress.
