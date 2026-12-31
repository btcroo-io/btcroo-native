# BTCroo Native Client (CUDA Pure-ASM, AMD HIP/Vulkan, Apple Silicon Metal & WebUI Bridge)

Open-source native GPU/CPU solver for **BTCroo** — a collaborative Pollard Kangaroo pool targeting **Bitcoin Puzzle #140** (`14 BTC`, address `1QKBaU6WAeycb3DbKbLBkX7vJiaS8r42Xo`). Runs standalone from the terminal or pairs locally (`127.0.0.1`) with **[btcroo.io](https://btcroo.io)** via `--webui-bridge` so the browser UI drives full bare-metal CUDA or Apple Silicon Metal throughput.

> **Want to start immediately without installing anything, or hit an issue on your system?**
> Use the browser WebGPU solver at **[btcroo.io](https://btcroo.io)**, or report bugs on **[GitHub Issues](https://github.com/btcroo-io/btcroo-native/issues)**.

---

## Requirements

- **Windows `x86_64`:** Windows 10/11 with an NVIDIA CUDA GPU from Pascal (`sm_61`, GTX 10-series) through Blackwell (`sm_120`, RTX 50-series), or multi-core `x86_64` CPU (`--cpu`). Standalone binary with static CRT + static CUDA runtime + native WinHTTP — zero VC++ redistributable or CUDA Toolkit install required. Supports both standalone CLI and `--webui-bridge`.
- **Linux `x86_64`:** `GLIBC 2.35+` (Ubuntu 22.04+, Debian 12+, HiveOS, etc.) with an NVIDIA CUDA GPU from Pascal (`sm_61`, GTX 10-series) through Blackwell (`sm_120`, RTX 50-series) and datacenter GPUs (`A100`, `H100`, `B200`), or multi-core `x86_64` CPU (`--cpu`). Uses standard `libcurl.so.4` at runtime for standalone pool mode (zero `libcurl` needed in `--webui-bridge` mode).
- **macOS `arm64` (Apple Silicon):** macOS 13+ on M1 / M2 / M3 / M4 / Pro / Max / Ultra GPUs via native Metal (`--backend metal`, selected automatically) or multi-core ARM64 CPU (`--cpu`).
- **AMD RDNA 4 (Windows / Linux source build):** Bare-metal Wave64 HIP assembly (`--backend hip`, `2.84 Gops/s` active / `2.71 Gops/s` rig on RX 9070 XT `gfx1201`) or Vulkan Compute (`--backend vulkan`, `2.35 Gops/s` active / `2.22 Gops/s` rig). For zero-install browser use, visit **[btcroo.io](https://btcroo.io)**.

---

## WebUI Local Native Accelerator Bridge (`--webui-bridge`)

Keep **100% of the [btcroo.io](https://btcroo.io) WebUI** (live speed, power limit controls, IndexedDB trail backup, and in-browser Ed25519 signed receipts) while running bare-metal NVIDIA CUDA or Apple Silicon Metal locally over authenticated `127.0.0.1`:

### Windows `x86_64` (NVIDIA CUDA / CPU · PowerShell)

```powershell
$base = "https://github.com/btcroo-io/btcroo-native/releases/download/v0.6.1"
curl.exe -fLO "$base/btcroo-native-v0.6.1-windows-x86_64.zip"
curl.exe -fLO "$base/SHA256SUMS.txt"
$exp = ((Select-String -SimpleMatch "btcroo-native-v0.6.1-windows-x86_64.zip" SHA256SUMS.txt).Line -split '\s+')[0]
if ((Get-FileHash "btcroo-native-v0.6.1-windows-x86_64.zip" -Algorithm SHA256).Hash -ne $exp) { throw "SHA-256 mismatch" }
Expand-Archive -Force "btcroo-native-v0.6.1-windows-x86_64.zip" .
cd btcroo-native-v0.6.1-windows-x86_64; .\btcroo-native.exe --webui-bridge --open
```

### macOS Apple Silicon (`arm64` Metal GPU)

```bash
BASE="https://github.com/btcroo-io/btcroo-native/releases/download/v0.6.1"
curl -fLO "$BASE/btcroo-native-v0.6.1-macos-arm64.tar.gz"
curl -fLO "$BASE/SHA256SUMS.txt"
grep macos-arm64 SHA256SUMS.txt | shasum -a 256 -c - && tar -xzf btcroo-native-v0.6.1-macos-arm64.tar.gz
cd btcroo-native-v0.6.1-macos-arm64 && ./btcroo-native --webui-bridge --open
```

### Linux `x86_64` (NVIDIA CUDA / CPU)

```bash
BASE="https://github.com/btcroo-io/btcroo-native/releases/download/v0.6.1"
curl -fLO "$BASE/btcroo-native-v0.6.1-linux-x86_64.tar.gz"
curl -fLO "$BASE/SHA256SUMS.txt"
grep linux-x86_64 SHA256SUMS.txt | sha256sum -c - && tar -xzf btcroo-native-v0.6.1-linux-x86_64.tar.gz
cd btcroo-native-v0.6.1-linux-x86_64 && ./btcroo-native --webui-bridge --open
```

- **How pairing works:** `--webui-bridge` binds strictly to `127.0.0.1:44240` (override with `--bridge-port <1024..65535>`), stores a 256-bit CSPRNG secret in `~/.btcroo/bridge_token` (`%USERPROFILE%\.btcroo\bridge_token` on Windows), and prints a 1-click pairing URL (`https://btcroo.io/#bridge=44240:<token>`). Passing `--open` launches your default browser directly; `btcroo.io` saves the pairing locally and strips `#bridge=...` from the address bar immediately. You can also paste `44240:<token>` into **Pair local solver** on `btcroo.io`.
- **Browser Local Network Access prompt (Brave / Chromium):** The first time `btcroo.io` connects to `127.0.0.1`, Brave/Chrome asks for permission to access local network/loopback devices — click **Allow**.
- **Optional payout pinning & auto-stop:** Pass `--address YOUR_BTC_ADDRESS` with `--webui-bridge` to pin the allowed payout address on the daemon. Closing the `btcroo.io` tab automatically saves a local checkpoint in `~/.btcroo/` (`%USERPROFILE%\.btcroo\` on Windows) and stops GPU work within 8 seconds.

---

## Standalone CLI Quick Start

The Puzzle #140 search schedule is embedded directly inside `btcroo-native` — no extra data files are needed.

### 1. Download and verify the latest release

**Windows (PowerShell):**

```powershell
$base = "https://github.com/btcroo-io/btcroo-native/releases/download/v0.6.1"
curl.exe -fLO "$base/btcroo-native-v0.6.1-windows-x86_64.zip"
curl.exe -fLO "$base/SHA256SUMS.txt"
$exp = ((Select-String -SimpleMatch "btcroo-native-v0.6.1-windows-x86_64.zip" SHA256SUMS.txt).Line -split '\s+')[0]
if ((Get-FileHash "btcroo-native-v0.6.1-windows-x86_64.zip" -Algorithm SHA256).Hash -ne $exp) { throw "SHA-256 mismatch" }
Expand-Archive -Force "btcroo-native-v0.6.1-windows-x86_64.zip" .
cd btcroo-native-v0.6.1-windows-x86_64
```

**Linux (`x86_64`):**

```bash
BASE="https://github.com/btcroo-io/btcroo-native/releases/download/v0.6.1"
curl -fLO "$BASE/btcroo-native-v0.6.1-linux-x86_64.tar.gz"
curl -fLO "$BASE/SHA256SUMS.txt"
grep linux-x86_64 SHA256SUMS.txt | sha256sum -c -
tar -xzf btcroo-native-v0.6.1-linux-x86_64.tar.gz
cd btcroo-native-v0.6.1-linux-x86_64
```

*(You can also browse all releases on the [Releases](https://github.com/btcroo-io/btcroo-native/releases) page.)*

### 2. Check detected GPUs

```bash
./btcroo-native --list-devices
```

### 3. Start searching

Replace `YOUR_BTC_ADDRESS` with a Bitcoin mainnet address you control (`bc1...`, `1...`, or `3...`):

```bash
# Single GPU (balanced 65% duty default — recommended for 24/7 desktop use):
./btcroo-native --address YOUR_BTC_ADDRESS --profile balanced

# Optional 15-second offline speed test before connecting to the pool:
./btcroo-native --device 0 --profile balanced --offline-bench 15

# Multi-GPU dedicated rig (runs all NVIDIA GPUs under one supervisor):
./btcroo-native --devices all --address YOUR_BTC_ADDRESS --profile rig --i-accept-rig-mode

# Puzzle #71 P2PKH expanding middle-out key scanner (single or multi-GPU):
./btcroo-native --puzzle 71 --devices all --bits 71 --middle-out --profile rig --i-accept-rig-mode

# Override CUDA kernel engine (default: auto):
#   auto : zero-spill Pure-PTX ASM on silicon-verified winners
#          (P140: sm_61, sm_75, sm_89, sm_90, sm_120;
#           P71 : sm_61, sm_75, sm_86, sm_89, sm_90, sm_120)
#   asm  : force Pure-PTX ASM on any embedded SM (sm_61..sm_120)
#   cuda : force CUDA C++ engine
KNG_CUDA_ENGINE=cuda ./btcroo-native --device 0 --profile balanced
./btcroo-native p71 --cuda --cuda-engine asm --devices all --bits 71 --middle-out

# AMD RDNA 4 (gfx1201) HIP Wave64 ASM or Vulkan Compute (source build):
./btcroo-native --backend hip --address YOUR_BTC_ADDRESS --profile balanced
./btcroo-native --backend vulkan --address YOUR_BTC_ADDRESS --profile balanced

# Full-Curve 256-Bit secp256k1 Covariant GLV-6 (mu_6) + Tree-Batched Implicit-y ECDLP engine:
./btcroo-native glv6 --self-test
./btcroo-native glv6 --pubkey <66-or-130-hex-pubkey> --devices all
```

Press **`Ctrl+C`** at any time to stop cleanly — the client finishes the current slice, flushes points, and saves a CRC32C-verified local checkpoint so progress resumes automatically on the next run.

---

## Docker & Cloud GPUs (Vast.ai / Runpod)

Requires an NVIDIA GPU host with the **NVIDIA Container Toolkit** (`--gpus all`).

```bash
docker run --rm --gpus all \
  -e BTCROO_ADDRESS=YOUR_BTC_ADDRESS \
  -v btcroo-data:/data \
  ghcr.io/btcroo-io/btcroo-native:latest
```

For dedicated cloud rentals (such as Vast.ai or Runpod) with passive or liquid-cooled datacenter GPUs (`H100`, `B200`, `A100`, `A40`) that report `0%` fan speed:

```bash
docker run --rm --gpus all \
  -e BTCROO_ADDRESS=YOUR_BTC_ADDRESS \
  -e BTCROO_PROFILE=rig \
  -e BTCROO_ACCEPT_RIG_MODE=1 \
  -e BTCROO_IGNORE_FAN_ZERO=1 \
  -v btcroo-data:/data \
  ghcr.io/btcroo-io/btcroo-native:latest
```

| Environment Variable | Default | Description |
| :--- | :--- | :--- |
| `BTCROO_ADDRESS` | *(required)* | Mainnet Bitcoin payout address (`bc1...`, `1...`, or `3...`). |
| `BTCROO_DEVICES` | `all` | Multi-GPU selector (`all` or comma-separated indices/names, e.g. `0,1`). |
| `BTCROO_PROFILE` | `balanced` | Safety profile: `eco`, `balanced`, `high`, or `rig`. |
| `BTCROO_ACCEPT_RIG_MODE` | `0` | Set to `1` or `true` when `BTCROO_PROFILE=rig` (`--i-accept-rig-mode`). |
| `BTCROO_IGNORE_FAN_ZERO` | `0` | Set to `1` or `true` for passive/liquid-cooled GPUs (`--ignore-fan-zero`). |
| `BTCROO_ALLOW_BATTERY` | `0` | Set to `1` or `true` to allow running on battery power (`--allow-battery`). |
| `BTCROO_POOL` | *(built-in)* | Optional pool HTTPS API URL override (`--pool`). |
| `BTCROO_DATA_DIR` | `/data` | Directory passed via `--checkpoint-dir` for checkpoints, `.pending-dps`, and `receipts.jsonl`. |

- **Ephemeral cloud containers:** Cloud GPU containers are ephemeral and lose their local filesystem when stopped or destroyed. Mount `/data` with a named volume (`-v btcroo-data:/data`, which inherits `10001:10001` ownership automatically) or a host bind mount (`mkdir -p "$PWD/btcroo-data"` with `--user "$(id -u):$(id -g)" -v "$PWD/btcroo-data:/data"`, or `chown 10001:10001`) if you want to keep local copies of your signed Ed25519 receipts (`receipts*.jsonl`) and checkpoints across restarts — the pool still credits accepted Distinguished Points to your submitted `BTCROO_ADDRESS` even if the container is destroyed.
- **Direct CLI flags, subcommands & graceful stop:** Passing arguments starting with `-` (e.g. `--list-devices`, `--offline-bench 15`, `--cpu --offline-bench 15`, `--selftest`, `--version`, `--help`) or subcommands (`p140`, `p71`, `glv6`) invokes `btcroo-native` directly without requiring `BTCROO_ADDRESS`. `docker stop` sends `SIGTERM` to PID 1, which finishes the current `<= 28 ms` slice, saves checkpoints, and flushes staged points before exiting.

---

## Hardware Safety & Thermal Profiles

`btcroo-native` loads NVML (`libnvidia-ml.so.1`) strictly **read-only** to monitor GPU temperature, fan speed, and power draw. It never modifies clocks, voltages, fan curves, or power limits, keeps kernel slices short (`<= 28 ms` target), and auto-pauses on battery power unless `--allow-battery` is passed.

| Profile | Max Duty | Target Temp | Hard 30s Pause | Recommended Use |
| :--- | :---: | :---: | :---: | :--- |
| `eco` | `40%` | `<= 66 °C` | `>= 74 °C` | Quiet laptops & shared desktops |
| `balanced` *(default)* | `65%` | `<= 72 °C` | `>= 80 °C` | 24/7 desktop use |
| `high` | `80%` | `<= 76 °C` | `>= 82 °C` | Well-cooled desktops |
| `rig` | `95%` | `<= 80 °C` | `>= 84 °C` | Dedicated rigs (requires `--i-accept-rig-mode`) |

- **Passive / liquid-cooled datacenter GPUs:** Pass `--ignore-fan-zero` if your card reports `0%` fan speed (thermal limits remain enforced).
- **Emergency stop:** If a GPU hits its hard pause temperature or reports `0%` fan at `>= 65 °C`, the watchdog automatically pauses compute to protect the card.

---

## Verified GPU Throughput

Measured on the portable 9-architecture CUDA 12.8 fatbin (`sm_61..sm_120`, `0 B` spills) with 100% host-parity verification (`--gpu-verify` / `p71 --self-test`). In `v0.6.0`, `--cuda-engine auto` automatically selects zero-spill Pure-PTX CUDA ASM on silicon-verified winning `(SM, puzzle)` pairs (`P140: sm_61, 75, 89, 90, 120`; `P71: sm_61, 75, 86, 89, 90, 120`). See [GPU_OPTIMIZATION_MATRIX.md](GPU_OPTIMIZATION_MATRIX.md) for full details.

| GPU | Architecture | P140 Active Speed | P140 Rig Sustained | P71 Pure-ASM (`auto`) |
| :--- | :---: | :---: | :---: | :---: |
| **RTX 5090** | `sm_120` *(CUDA C++ / ASM)* | `17.42 Gops/s` | `16.71 Gops/s` | `8.90 Gkeys/s` *(C++ ref)* |
| **NVIDIA B200** | `sm_100` *(CUDA C++)* | `15.70 Gops/s` | `15.02 Gops/s` | — |
| **RTX 4090** | `sm_89` *(Pure-ASM)* | `11.58–12.77 Gops/s` | `12.26 Gops/s` | **`7.41 Gkeys/s`** *(+53.2%)* |
| **H100 80GB HBM3** | `sm_90` *(Pure-ASM)* | `11.86–12.33 Gops/s` | `11.81 Gops/s` | **`5.46 Gkeys/s`** *(+48.5%)* |
| **RTX 5080** | `sm_120` *(CUDA C++ / ASM)* | `9.28 Gops/s` | `8.92 Gops/s` | — |
| **RTX PRO 4500 Blackwell** | `sm_120` *(Pure-ASM)* | **`7.15 Gops/s`** *(+2.7%)* | — | **`4.45 Gkeys/s`** *(+9.2%)* |
| **A100-SXM4-80GB** | `sm_80` *(CUDA C++)* | `7.06 Gops/s` | `6.76 Gops/s` | — |
| **RTX PRO 4000 Blackwell** | `sm_120` *(CUDA C++ / ASM)* | `4.96 Gops/s` | `4.72 Gops/s` | — |
| **RTX 3090** | `sm_86` *(C++ P140 / ASM P71)* | `4.11 Gops/s` | — | **`2.70 Gkeys/s`** *(+17.4%)* |
| **NVIDIA A40** | `sm_86` *(CUDA C++)* | `3.62 Gops/s` | — | — |
| **NVIDIA L4** | `sm_89` *(CUDA C++ / ASM)* | `3.10 Gops/s` | `2.98 Gops/s` | — |
| **AMD RX 9070 XT** | `gfx1201` *(HIP ASM / Vulkan)* | **`2.84 Gops/s`** / `2.35` | **`2.71 Gops/s`** / `2.22` | — |
| **RTX 2070** | `sm_75` *(Pure-ASM)* | **`1.85 Gops/s`** *(+3.9% vs paired C++)* | — | **`945 Mkeys/s`** *(+9.1%)* |
| **GTX 1070 Ti** | `sm_61` *(Pure-ASM)* | **`0.77 Gops/s`** *(+3.2% vs paired C++)* | — | **`657 Mkeys/s`** *(+17.9%)* |

---

## Receipts, Rules & Trust Model

- **Cryptographic receipts:** Every accepted Full Distinguished Point returns an Ed25519 signed receipt (`v3|<epoch>|<dpHash>|<ownerHash>|<issuedAt>`) verified by the client against the pinned pool key `ed25519-bb29dcf63868a542` (`Ze/RBrEcyRpXn39ORpAcP1vKR3BuoJSzPO9OhC4CtCw=`) and logged to `receipts.jsonl`.
- **Pool trust model:** BTCroo is an operator-run collaborative pool (not trustless). Signed receipts prove which payout address submitted each accepted Distinguished Point, and contributors trust the pool operator to distribute the on-chain Puzzle #140 bounty according to the payout rules published at **[btcroo.io](https://btcroo.io/#award-rules)** if BTCroo solves #140 before an outside solver.
- **Automatic halt:** The client automatically stops if Puzzle #140 is solved on-chain or the pool rotates epochs.

---

## Troubleshooting & Support

- **Driver, library, or GPU error?** Try the zero-install browser solver at **[btcroo.io](https://btcroo.io)** while you troubleshoot.
- **Found a bug or crash?** Open a ticket at **[github.com/btcroo-io/btcroo-native/issues](https://github.com/btcroo-io/btcroo-native/issues)** with your Linux distro, `nvidia-smi` output, and the exact command/error.
- **Questions or hardware tuning:** Join **[GitHub Discussions](https://github.com/btcroo-io/btcroo-native/discussions)**.
- **Security disclosures:** See [SECURITY.md](SECURITY.md) (`puzzle@btcroo.io`).

---

## Building from Source

```bash
# 1. Host parity & safety tests (Linux/macOS, no GPU required):
make verify

# 2. macOS Apple Silicon Metal + CPU binary (`btcroo-native`):
make host
./btcroo-native --backend metal --gpu-verify

# 3. Multi-architecture CUDA fatbin (CUDA 12.8+: sm_61..sm_120 + compute_120 PTX):
make cuda-fatbin

# 4. Single-architecture CUDA build (example: RTX 4090 sm_89 or RTX 5090 sm_120):
make cuda ARCH=sm_89

# 5. Portable Linux x86_64 release tarball + SHA256SUMS.txt (via Docker):
./scripts/build_release_linux.sh
```

Licensed under the [MIT License](LICENSE).
