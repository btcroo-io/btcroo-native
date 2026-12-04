# Security Policy

## Reporting a Vulnerability

Please report security issues privately to **puzzle@btcroo.io**. Do not open public GitHub issues for undisclosed vulnerabilities.

## Scope & Guarantees

- **Read-only GPU telemetry:** `btcroo-native` dynamically loads NVML (`libnvidia-ml.so.1` / `nvml.dll`) strictly in read-only mode (temperature, fan %, power, utilization). It never modifies GPU clocks, voltages, fan curves, power limits, or VBIOS.
- **Cryptographic receipts:** Every accepted Full Distinguished Point returns an Ed25519 receipt verified client-side against the pinned BTCroo pool key:
  - Key ID: `ed25519-bb29dcf63868a542`
  - Public Key (Base64): `Ze/RBrEcyRpXn39ORpAcP1vKR3BuoJSzPO9OhC4CtCw=`
- **Signed commits & releases:** Official commits and release tags in `btcroo-io/btcroo-native` are signed with the BTCroo release SSH signing key:
  - Fingerprint: `SHA256:fMM91yJUbJWKLasx/xG3anDCla2EtaUygbxWQ4msgOc`
  - Public key: `ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIJ4mXpxAz82/69LHdH5pQLoIHBCarAV7pZSaT1PAWX5W puzzle@btcroo.io`
- **Reproducible builds:** Linux `x86_64` release archives are built inside Docker (`nvidia/cuda:12.8.1-devel-ubuntu22.04`) via `scripts/build_release_linux.sh` and GitHub Actions (`.github/workflows/release-linux.yml`), published with `SHA256SUMS.txt`.
