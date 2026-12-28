#!/usr/bin/env bash
set -euo pipefail

# Build a portable Linux x86_64 9-arch CUDA 12.8 fatbin release archive inside Docker.
# Targets Ubuntu 22.04 (glibc 2.35) by default; zero link-time libcurl (uses runtime dlopen).
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VERSION="$(awk -F'"' '/#define KNG_NATIVE_CLIENT_VERSION/ {print $2; exit}' "$ROOT_DIR/include/protocol.h")"
BASE_IMAGE="${BASE_IMAGE:-nvcr.io/nvidia/cuda:12.8.1-devel-ubuntu22.04}"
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
    rm -rf dist .git .auto build_*.o btcroo btcroo-native btcroo-native-host btcroo-bsgs btcroo-p71 btcroo-p71-cuda btcroo-glv6 kangaroo-native kangaroo-native-host verify_parity
    export PATH="/usr/local/cuda/bin:$PATH"
    if ! command -v python3 >/dev/null 2>&1; then
      export DEBIAN_FRONTEND=noninteractive
      apt-get update -qq
      apt-get install -y --no-install-recommends python3 >/dev/null
      rm -rf /var/lib/apt/lists/*
    fi
    python3 --version
    nvcc --version | tail -n 2
    ldd --version | awk 'NR==1'

    # 1. Host parity suite (0 failures, checks embedded K13B == disk K13B)
    # Note: Ubuntu 22.04 GCC 11 ASan loops with DEADLYSIGNAL on Linux 6.8+ high-entropy ASLR
    # whenever Docker seccomp blocks `setarch -R`; drop SANFLAGS only in that fallback.
    if setarch "$(uname -m)" -R true 2>/dev/null; then
      setarch "$(uname -m)" -R make PORTABLE=1 verify
    else
      make PORTABLE=1 SANFLAGS="" verify
    fi

    # 2. Pure-ASM PTX build + spill gate, then portable 9-arch CUDA 12.8 fatbin
    make clean >/dev/null
    make PORTABLE=1 cuda-asm 2>&1 | tee /tmp/ptxas_cuda_asm.log
    grep -qF "[cuda-asm] PASS: embedded 26 entries (18 cubins)" /tmp/ptxas_cuda_asm.log || {
      echo "[release] FAIL: expected 26 embedded pure-ASM entries (18 cubins)" >&2
      exit 1
    }
    make -j"$(nproc)" PORTABLE=1 CUDA_ASM_PREBUILT=1 cuda-fatbin 2>&1 | tee /tmp/ptxas_fatbin.log

    # 3. Hard gate: 0 B / 0 B spills across all 9 active 512-thread kernels + promoted onchip kernels (pure awk)
    awk '\''
      BEGIN {
        act["sm_61"]  = "k_walk_batch_sm61<512>"
        act["sm_70"]  = "k_walk_batch<512>"
        act["sm_75"]  = "k_walk_batch_m4<512>"
        act["sm_80"]  = "k_walk_batch_sm61<512>"
        act["sm_86"]  = "k_walk_batch<512>"
        act["sm_89"]  = "k_walk_batch_sm61<512>"
        act["sm_90"]  = "k_walk_batch_sm61<512>"
        act["sm_100"] = "k_walk_batch_sm61<512>"
        act["sm_120"] = "k_walk_batch_sm61<512>"
        extra["sm_89:onchip_512_0_3"] = "k_walk_m1_onchip<512,1,0,3,0>"
        extra["sm_61:p71_fanout"]     = "k_p71_scan_fanout(sm_61)"
        extra["sm_75:p71_fanout"]     = "k_p71_scan_fanout(sm_75)"
        extra["sm_89:p71_fanout"]     = "k_p71_scan_fanout(sm_89)"
        cur_key = ""; want_entry = 0
      }
      /Compiling entry function/ {
        cur_sm = ""; cur_k = ""; cur_key = ""; want_entry = 0
        if (match($0, /for \x27sm_[0-9]+\x27/)) {
          cur_sm = substr($0, RSTART + 5, RLENGTH - 6)
        }
        if ($0 ~ /_Z17k_walk_batch_sm61ILj512E(Lj1)?E/) {
          cur_k = "k_walk_batch_sm61<512>"
          if (cur_sm != "" && act[cur_sm] == cur_k) cur_key = cur_sm
        } else if ($0 ~ /_Z15k_walk_batch_m4ILj512E(Lj1)?E/) {
          cur_k = "k_walk_batch_m4<512>"
          if (cur_sm != "" && act[cur_sm] == cur_k) cur_key = cur_sm
        } else if ($0 ~ /_Z12k_walk_batchILj512E(Lj1)?E/) {
          cur_k = "k_walk_batch<512>"
          if (cur_sm != "" && act[cur_sm] == cur_k) cur_key = cur_sm
        } else if ($0 ~ /_Z16k_walk_m1_onchipILj512ELj1ELj0ELj3E(Lj0)?E/ && cur_sm == "sm_89") {
          cur_key = "sm_89:onchip_512_0_3"
        } else if ($0 ~ /_Z17k_p71_scan_fanout/ && (cur_sm == "sm_61" || cur_sm == "sm_75" || cur_sm == "sm_89")) {
          cur_key = cur_sm ":p71_fanout"
        }
        if (cur_key != "") {
          want_entry = 1
          seen[cur_key] = 1
        }
        next
      }
      want_entry == 1 && /Function properties for _Z(17k_walk_batch_sm61|15k_walk_batch_m4|12k_walk_batch|16k_walk_m1_onchip|17k_p71_scan_fanout)/ {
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
        sp_st[cur_key] = st
        sp_ld[cur_key] = ld
        want_entry = 3
        next
      }
      want_entry == 3 && /Used [0-9]+ registers/ {
        if (match($0, /Used [0-9]+ registers/)) {
          rg[cur_key] = substr($0, RSTART + 5, RLENGTH - 15) + 0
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
          printf "[ptxas] %-6s ACTIVE %-28s regs=%3d spills=%d B / %d B\n", sm, act[sm], rg[sm], sp_st[sm], sp_ld[sm]
          if (sp_st[sm] != 0 || sp_ld[sm] != 0) bad++
        }
        n_ex = split("sm_89:onchip_512_0_3 sm_61:p71_fanout sm_75:p71_fanout sm_89:p71_fanout", exs, " ")
        for (i = 1; i <= n_ex; i++) {
          ek = exs[i]
          if (!seen[ek]) {
            printf "[ptxas] FAIL: missing extra kernel for %s\n", ek
            bad++
            continue
          }
          count++
          printf "[ptxas] %-6s EXTRA  %-28s regs=%3d spills=%d B / %d B\n", substr(ek, 1, 5), extra[ek], rg[ek], sp_st[ek], sp_ld[ek]
          if (sp_st[ek] != 0 || sp_ld[ek] != 0) bad++
        }
        if (count != 13 || bad != 0) {
          printf "[ptxas] FAIL: count=%d bad=%d\n", count, bad
          exit 1
        }
        print "[ptxas] PASS: 13/13 P140 + P71 CUDA kernels have 0 B / 0 B register spills."
      }
    '\'' /tmp/ptxas_fatbin.log

    strip --strip-unneeded ./btcroo-native
    echo "=== ldd ./btcroo-native ==="
    ldd ./btcroo-native
    echo "=== Max GLIBC symbol version ==="
    readelf -V ./btcroo-native | grep -oE "GLIBC_[0-9]+\.[0-9]+(\.[0-9]+)?" | sort -Vu | tail -n 5
    ./btcroo-native --version
    ./btcroo-native --selftest
    ./btcroo-native p71 --self-test --cpu
    ./btcroo-native glv6 --self-test --cpu

    # 3b. Build & verify standalone sub-70-bit BSGS engine (btcroo-bsgs)
    make PORTABLE=1 bsgs
    strip --strip-unneeded ./btcroo-bsgs
    ./btcroo-bsgs --self-test

    # 4. Package release archive + SHA256SUMS.txt
    PKG_NAME="btcroo-native-v${RELEASE_VERSION}-linux-x86_64"
    mkdir -p "/tmp/${PKG_NAME}"
    cp -a ./btcroo-native ./btcroo-bsgs ./README.md ./GPU_OPTIMIZATION_MATRIX.md ./LICENSE ./SECURITY.md "/tmp/${PKG_NAME}/"
    chmod 0755 "/tmp/${PKG_NAME}" "/tmp/${PKG_NAME}/btcroo-native" "/tmp/${PKG_NAME}/btcroo-bsgs"
    chmod 0644 "/tmp/${PKG_NAME}/README.md" "/tmp/${PKG_NAME}/GPU_OPTIMIZATION_MATRIX.md" \
               "/tmp/${PKG_NAME}/LICENSE" "/tmp/${PKG_NAME}/SECURITY.md"
    tar --owner=0 --group=0 --numeric-owner -C /tmp -czf "/out/${PKG_NAME}.tar.gz" "${PKG_NAME}"
    cp -a ./btcroo-native "/out/${PKG_NAME}"
    (cd /out && sha256sum "${PKG_NAME}.tar.gz" > SHA256SUMS.txt)
    ls -lh "/out/${PKG_NAME}" "/out/${PKG_NAME}.tar.gz" "/out/SHA256SUMS.txt"
    cat /out/SHA256SUMS.txt
  '
