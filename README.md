# BTCroo Native CUDA Client

Open-source Linux `x86_64` NVIDIA CUDA solver for **BTCroo** — a collaborative Pollard Kangaroo pool targeting **Bitcoin Puzzle #140** (`14 BTC`, address `1QKBaU6WAeycb3DbKbLBkX7vJiaS8r42Xo`).

> **Want to start immediately without installing anything, or hit an issue on your system?**
> Use the browser WebGPU solver at **[btcroo.io](https://btcroo.io)**, or report bugs on **[GitHub Issues](https://github.com/btcroo-io/btcroo-native/issues)**.

---

## Requirements

- **OS:** Linux `x86_64` with `GLIBC 2.34+` (Ubuntu 22.04+, Debian 12+, HiveOS, etc.)
- **GPU:** NVIDIA CUDA GPU from Pascal (`sm_61`, GTX 10-series) through Blackwell (`sm_120`, RTX 50-series) and datacenter GPUs (`A100`, `H100`, `B200`) with a current NVIDIA driver
- **Dependencies:** Standard `libcurl.so.4` (loaded dynamically at runtime; preinstalled on most Linux systems)
- **Windows / macOS / AMD:** Not packaged here yet — use the browser solver at **[btcroo.io](https://btcroo.io)**

---

## Quick Start

The Puzzle #140 search schedule is embedded directly inside `btcroo-native` — no extra data files are needed.

### 1. Download and verify the latest release

```bash
curl -fLO https://github.com/btcroo-io/btcroo-native/releases/download/v0.3.11/btcroo-native-v0.3.11-linux-x86_64.tar.gz
curl -fLO https://github.com/btcroo-io/btcroo-native/releases/download/v0.3.11/SHA256SUMS.txt
sha256sum -c SHA256SUMS.txt
tar -xzf btcroo-native-v0.3.11-linux-x86_64.tar.gz
cd btcroo-native-v0.3.11-linux-x86_64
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

Measured on the portable 9-architecture CUDA 12.8 fatbin (`sm_61..sm_120`) with 100% host-parity verification (`--gpu-verify`). See [GPU_OPTIMIZATION_MATRIX.md](GPU_OPTIMIZATION_MATRIX.md) for full details.

| GPU | Architecture | Active Speed | Rig Sustained |
| :--- | :---: | :---: | :---: |
| **RTX 5090** | `sm_120` | `17.42 Gops/s` | `16.71 Gops/s` |
| **NVIDIA B200** | `sm_100` | `15.70 Gops/s` | `15.02 Gops/s` |
| **RTX 4090** | `sm_89` | `12.60 Gops/s` | `12.11 Gops/s` |
| **H100 80GB HBM3** | `sm_90` | `12.33 Gops/s` | `11.81 Gops/s` |
| **RTX 5080** | `sm_120` | `9.28 Gops/s` | `8.92 Gops/s` |
| **A100-SXM4-80GB** | `sm_80` | `7.06 Gops/s` | `6.76 Gops/s` |
| **RTX PRO 4000 Blackwell** | `sm_120` | `4.96 Gops/s` | `4.72 Gops/s` |
| **NVIDIA A40** | `sm_86` | `3.62 Gops/s` | — |
| **NVIDIA L4** | `sm_89` | `3.10 Gops/s` | `2.98 Gops/s` |
| **RTX 2070** | `sm_75` | `2.05 Gops/s` | `1.98 Gops/s` |
| **GTX 1070 Ti** | `sm_61` | `0.85 Gops/s` | `0.79 Gops/s` |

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

# 2. Multi-architecture CUDA fatbin (CUDA 12.8+: sm_61..sm_120 + compute_120 PTX):
make cuda-fatbin

# 3. Single-architecture build (example: RTX 4090 sm_89 or RTX 5090 sm_120):
make cuda ARCH=sm_89

# 4. Portable Linux x86_64 release tarball + SHA256SUMS.txt (via Docker):
./scripts/build_release_linux.sh
```

Licensed under the [MIT License](LICENSE).
