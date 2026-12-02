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
| **NVIDIA GeForce RTX 5080** | `sm_120` (Blackwell GB203) | 84 SMs / 64 MB L2 / 16 GB GDDR7 | **Autoresearch Target** | `sm_120-blackwell-provisional` *(pending Runpod autoresearch)* | *TBD* | *TBD* | CUDA 12.8+ · *pending* | Target: 64 MB L2-resident walker footprint sweep (`b_th=6..64`), 1/2 blk/SM × 128/256/512 threads, Blackwell `sm_120` PTX/SASS scheduling & L2 persistence hints |
| **NVIDIA GeForce RTX 4090** | `sm_89` (Ada AD102) | 128 SMs / 72 MB L2 / 24 GB GDDR6X | **Planned (Phase 1 Sweep)** | `sm_89-ada-provisional` *(pending Runpod sweep)* | *TBD* | *TBD* | CUDA 12.8+ · *pending* | Target: 72 MB L2-resident vs GDDR6X streaming crossover (`b_th`, `BLOCK_THREADS`, 2 blk/SM carveout) |
| **NVIDIA A40** *(GA102 ref for RTX 3090 / A6000)* | `sm_86` (Ampere GA102) | 84 SMs / 6 MB L2 / 48 GB GDDR6 | **Planned (Phase 1 Sweep)** | `sm_86-ampere-provisional` *(pending Runpod sweep)* | *TBD* | *TBD* | CUDA 12.8+ · *pending* | Target: Ampere dual-issue INT32/FP32 occupancy & 100 KiB SMEM 2-block residency test |
| **NVIDIA RTX PRO 4500 Blackwell** | `sm_120` (Blackwell GB203) | Workstation GB203 / 32 GB GDDR7 | **Planned (Phase 1 Validation)** | `sm_120-blackwell-provisional` *(Secure Cloud cross-check)* | *TBD* | *TBD* | CUDA 12.8+ · *pending* | Cross-validates RTX 5080 `sm_120` tuning on Secure Cloud workstation silicon + ECC GDDR7 |
| **NVIDIA GeForce RTX 5090 / RTX PRO 6000** | `sm_120` (Blackwell GB202) | 170–188 SMs / 96–128 MB L2 / 32–96 GB | **Planned (When Available)** | `sm_120-blackwell-provisional` | *TBD* | *TBD* | CUDA 12.8+ · *pending* | Inherits `sm_120` kernel; verify high-SM VRAM/L2 scaling (`<= 256M` walker cap) |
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
