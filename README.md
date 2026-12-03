# Kangaroo Native GPU Client (`native-client/`)

Safe, modular, high-efficiency native GPU client for **Bitcoin Puzzle #140** (public-key-known interval DLP, epoch `p140-v3`), targeting **NVIDIA CUDA (`sm_61..sm_120`)** first with a clean `gpu_backend_t` vtable ready for **Windows AMD RX 9070 XT (Vulkan Compute / RDNA 4)** *(Phase 2, parked)*.

See [GPU_OPTIMIZATION_MATRIX.md](GPU_OPTIMIZATION_MATRIX.md) for the live tracker of specifically optimized and benchmarked GPU models, launch shapes, and verification gates.

## Key Guarantees

1. **100% Bit-Exact Cross-Engine Parity (`CUDA == WebGPU`):**
   - Exact SplitMix64 jump LUT (`512` `J`, `64` `J_esc`, `32` `J_brent`) using locked `UNIVERSAL_JUMP_MAX_MULT_HEX = 56cb485f6f831c85a824a127` and `UNIVERSAL_JUMP_SEED_HEX = 9988776655442f02`.
   - Production **`k_shift = 0`** with exact signed 128-bit `delta_L` (strictly `0.000%` coset saturation).
   - Bit-exact **Canonical Min-X Stateless Cycle Exit** (`mode 0/1/2/3/4`, orthogonal `esc2`, 20-bit `p1`, `prev_cmin`, `reentry`).
   - Disjoint `d[5]/d[4]` predicate emitting both **Full DPs** (`2^40.5`, respawns walker) and **Native Micro-DPs** (`2^36`, trail continues uninterrupted).
   - Zero `"=&r"` PTX constraints (CUDA 12.0+ scoped virtual registers) + SMEM-cached `512`-entry LUT (`32.5 KiB`) + `__shfl_xor_sync` warp butterfly + 1-root block batch inversion (`__launch_bounds__(512, 1)`).
2. **Ironclad Anti-Brick / Anti-Crash Safety Watchdog (`src/safety_nvml.c`):**
   - Dynamically loads NVML (`libnvidia-ml.so.1` / `nvml.dll`) at runtime — zero hard link dependency.
   - **Strictly READ-ONLY telemetry** (temperature, fan %, power, utilization) — **never** mutates clocks, voltages, fan curves, power limits, or VBIOS.
   - Maps CUDA GPU PCI Bus ID directly to NVML so multi-GPU hosts monitor the exact active card.
   - **Hard WDDM TDR Kernel Slice Cap (`<= 28 ms` target, `<= 35 ms` max):** Dynamically tunes `steps_per_dispatch` after every slice (`> 66×` below Windows 2,000 ms WDDM TDR), with walker spawn separated into its own kernel call.
   - **4 Safety Profiles:**
     | Profile | Max Duty | Target Temp | Hard 30s Pause | Notes |
     | :--- | :---: | :---: | :---: | :--- |
     | `eco` | `40%` | `<= 66°C` | `>= 74°C` | Quiet laptops / living-room PCs |
     | `balanced` *(default)* | `65%` | `<= 72°C` | `>= 80°C` | Recommended 24/7 desktop default |
     | `high` | `80%` | `<= 76°C` | `>= 82°C` | Well-cooled desktops |
     | `rig` | `95%` | `<= 80°C` | `>= 84°C` | Requires explicit `--i-accept-rig-mode` |
   - **Fail-Safe & Guards:** Emergency 30s pause on `temp >= hard_pause_c` OR `fan == 0% && temp >= 65°C`; fails safe to `<= 45%` duty if NVML is unavailable; auto-pauses on battery power unless `--allow-battery` is set.
3. **Local Durability & Zero Cloud Trail Bandwidth:**
   - Atomic `checkpoint.bin` (`mkstemp/O_EXCL -> fsync -> atomic rename`) every `600s` protected by Castagnoli CRC32C and epoch lock (`0` cloud trail bandwidth!).
   - Validates payout address with full BIP-173 Bech32 / BIP-350 Bech32m / Base58Check before starting.
   - Verifies Ed25519 Signed DP Receipts against the pinned pool verification key before persisting compact JSONL to `receipts.jsonl` or releasing staged Full DPs, retains unconfirmed DPs on non-2xx/partial responses, and auto-halts on HTTP `409`/`410` or when `/api/status` reports `puzzle140SolvedOnChain: true`.

## Build & Run

### 1. Host Parity & Safety Self-Test (macOS / Linux, no CUDA needed)
```bash
make verify
```

### 2. NVIDIA CUDA Build (Linux — GTX 1070 Ti `sm_61` through RTX 5090 `sm_120` / B200 `sm_100`)
```bash
# Single multi-arch fatbin (CUDA 12.8+: sm_61 70 75 80 86 89 90 100 120 + compute_120 PTX):
make cuda-fatbin

# Portable Linux x86_64 release tarball + SHA256SUMS.txt (Docker, glibc 2.35, dlopen libcurl):
./scripts/build_release_linux.sh

# Single-architecture build (e.g., RTX 2070 sm_75, RTX 4090 sm_89, RTX 5090 sm_120):
make cuda ARCH=sm_120
```

### 3. Windows Build (MSVC + CUDA + WinHTTP)
```powershell
cmake -B build -DKNG_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="75;86;89"
cmake --build build --config Release
```

### 4. Example Usage
The canonical Design XIII schedule (`sched_xiii_bal_7200_nb128.k13`) is embedded inside the Linux/macOS binary — no separate schedule download is required (`--schedule <path>` remains available as an optional override).

```bash
# List detected GPUs (verify PCI bus ID & index):
./kangaroo-native --list-devices

# Single-GPU 15s offline benchmark (default balanced profile):
./kangaroo-native --device 0 --profile balanced --offline-bench 15

# Production pool run (single GPU, defaults to --pool https://api.btcroo.io):
./kangaroo-native --address bc1q... --profile balanced

# Multi-GPU rig (runs all NVIDIA GPUs under one supervisor with per-PCI checkpoints):
./kangaroo-native --devices all --address bc1q... --profile rig --i-accept-rig-mode
```

## Pluggable AMD RX 9070 XT (Vulkan Compute) Architecture

`include/gpu_backend.h` defines the backend vtable (`kng_gpu_vtable_t`) shared by `src/cuda_backend.cu` and `src/vulkan_amd_stub.c`. The upcoming Windows AMD RX 9070 XT (RDNA 4) backend plugs directly into `kng_vulkan_amd_backend_vtable()` using SPIR-V 1.6 (`uint64` / `uaddCarry` / Wave32 `subgroupShuffleXor`) and read-only `ADLX` thermal telemetry feeding the exact same `kng_watchdog_step()` PI governor.
