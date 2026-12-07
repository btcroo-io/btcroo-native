#!/usr/bin/env bash
set -euo pipefail

# Build a portable Linux x86_64 9-arch CUDA 12.8 fatbin release archive inside Docker.
# Targets Ubuntu 22.04 (glibc 2.35) by default; zero link-time libcurl (uses runtime dlopen).
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VERSION="$(awk -F'"' '/#define KNG_NATIVE_CLIENT_VERSION/ {print $2; exit}' "$ROOT_DIR/include/protocol.h")"
BASE_IMAGE="${BASE_IMAGE:-nvidia/cuda:12.8.1-devel-ubuntu22.04}"
OUT_DIR="${OUT_DIR:-$ROOT_DIR/dist}"
PKG_NAME="btcroo-native-v${VERSION}-linux-x86_64"

mkdir -p "$OUT_DIR"

echo "[release] Building ${PKG_NAME} inside ${BASE_IMAGE}..."
docker run --rm \
  -e "RELEASE_VERSION=${VERSION}" \
  -v "$ROOT_DIR:/src:ro" \
  -v "$OUT_DIR:/out" \
  "$BASE_IMAGE" \
  bash -euo pipefail -c '
    cp -a /src /tmp/build-src
    cd /tmp/build-src
    rm -rf dist .git .auto build_*.o btcroo-native btcroo-native-host kangaroo-native kangaroo-native-host verify_parity
    export PATH="/usr/local/cuda/bin:$PATH"
    nvcc --version | tail -n 2
    ldd --version | awk 'NR==1'

    # 1. Host parity suite (0 failures, checks embedded K13B == disk K13B)
    if setarch "$(uname -m)" -R true 2>/dev/null; then
      setarch "$(uname -m)" -R make PORTABLE=1 verify
    else
      make PORTABLE=1 verify
    fi

    # 2. Portable 9-arch CUDA 12.8 fatbin (0 link-time libcurl, static libstdc++/libgcc)
    make clean >/dev/null
    make PORTABLE=1 cuda-fatbin 2>&1 | tee /tmp/ptxas_fatbin.log

    # 3. Hard gate: 0 B / 0 B spills across all 9 active 512-thread kernels (pure awk)
    awk '\''
      BEGIN {
        act["sm_61"]  = "k_walk_batch_sm61<512>"
        act["sm_70"]  = "k_walk_batch<512>"
        act["sm_75"]  = "k_walk_batch<512>"
        act["sm_80"]  = "k_walk_batch_sm61<512>"
        act["sm_86"]  = "k_walk_batch<512>"
        act["sm_89"]  = "k_walk_batch_sm61<512>"
        act["sm_90"]  = "k_walk_batch_sm61<512>"
        act["sm_100"] = "k_walk_batch_sm61<512>"
        act["sm_120"] = "k_walk_batch_sm61<512>"
        cur_sm = ""; cur_k = ""; want_entry = 0
      }
      /Compiling entry function/ {
        cur_sm = ""; cur_k = ""; want_entry = 0
        if (match($0, /for \x27sm_[0-9]+\x27/)) {
          cur_sm = substr($0, RSTART + 5, RLENGTH - 6)
        }
        if ($0 ~ /_Z17k_walk_batch_sm61ILj512E(Lj1)?E/) {
          cur_k = "k_walk_batch_sm61<512>"
        } else if ($0 ~ /_Z12k_walk_batchILj512E(Lj1)?E/) {
          cur_k = "k_walk_batch<512>"
        }
        if (cur_sm != "" && cur_k != "" && act[cur_sm] == cur_k) {
          want_entry = 1
          seen[cur_sm] = 1
        }
        next
      }
      want_entry && /Function properties for _Z(17k_walk_batch_sm61|12k_walk_batch)ILj512E(Lj1)?E/ {
        want_entry = 2
        next
      }
      want_entry == 2 && /spill stores/ {
        st = -1; ld = -1
        if (match($0, /[0-9]+ bytes spill stores/)) {
          st = substr($0, RSTART, RLENGTH) + 0
        }
        if (match($0, /[0-9]+ bytes spill loads/)) {
          ld = substr($0, RSTART, RLENGTH) + 0
        }
        sp_st[cur_sm] = st
        sp_ld[cur_sm] = ld
        want_entry = 3
        next
      }
      want_entry == 3 && /Used [0-9]+ registers/ {
        if (match($0, /Used [0-9]+ registers/)) {
          rg[cur_sm] = substr($0, RSTART + 5, RLENGTH - 15) + 0
        }
        want_entry = 0
        next
      }
      END {
        bad = 0; count = 0
        split("sm_61 sm_70 sm_75 sm_80 sm_86 sm_89 sm_90 sm_100 sm_120", sms, " ")
        for (i = 1; i <= 9; i++) {
          sm = sms[i]
          if (!seen[sm]) {
            printf "[ptxas] FAIL: missing active kernel for %s\n", sm
            bad++
            continue
          }
          count++
          printf "[ptxas] %-6s ACTIVE %-24s regs=%3d spills=%d B / %d B\n", sm, act[sm], rg[sm], sp_st[sm], sp_ld[sm]
          if (sp_st[sm] != 0 || sp_ld[sm] != 0) bad++
        }
        if (count != 9 || bad != 0) {
          printf "[ptxas] FAIL: count=%d bad=%d\n", count, bad
          exit 1
        }
        print "[ptxas] PASS: 9/9 active kernels have 0 B / 0 B register spills."
      }
    '\'' /tmp/ptxas_fatbin.log

    strip --strip-unneeded ./btcroo-native
    echo "=== ldd ./btcroo-native ==="
    ldd ./btcroo-native
    echo "=== Max GLIBC symbol version ==="
    readelf -V ./btcroo-native | grep -oE "GLIBC_[0-9]+\.[0-9]+(\.[0-9]+)?" | sort -Vu | tail -n 5
    ./btcroo-native --version
    ./btcroo-native --selftest

    # 4. Package release archive + SHA256SUMS.txt
    PKG_NAME="btcroo-native-v${RELEASE_VERSION}-linux-x86_64"
    mkdir -p "/tmp/${PKG_NAME}"
    cp -a ./btcroo-native ./README.md ./GPU_OPTIMIZATION_MATRIX.md ./LICENSE ./SECURITY.md "/tmp/${PKG_NAME}/"
    chmod 0755 "/tmp/${PKG_NAME}" "/tmp/${PKG_NAME}/btcroo-native"
    chmod 0644 "/tmp/${PKG_NAME}/README.md" "/tmp/${PKG_NAME}/GPU_OPTIMIZATION_MATRIX.md" \
               "/tmp/${PKG_NAME}/LICENSE" "/tmp/${PKG_NAME}/SECURITY.md"
    tar --owner=0 --group=0 --numeric-owner -C /tmp -czf "/out/${PKG_NAME}.tar.gz" "${PKG_NAME}"
    cp -a ./btcroo-native "/out/${PKG_NAME}"
    (cd /out && sha256sum "${PKG_NAME}.tar.gz" > SHA256SUMS.txt)
    ls -lh "/out/${PKG_NAME}" "/out/${PKG_NAME}.tar.gz" "/out/SHA256SUMS.txt"
    cat /out/SHA256SUMS.txt
  '
