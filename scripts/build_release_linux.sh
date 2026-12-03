#!/usr/bin/env bash
set -euo pipefail

# Build a portable Linux x86_64 9-arch CUDA 12.8 fatbin release archive inside Docker.
# Targets Ubuntu 22.04 (glibc 2.35) by default; override BASE_IMAGE to ubuntu20.04 if available.
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VERSION="$(awk -F'"' '/#define KNG_NATIVE_CLIENT_VERSION/ {print $2; exit}' "$ROOT_DIR/include/protocol.h")"
BASE_IMAGE="${BASE_IMAGE:-nvidia/cuda:12.8.1-devel-ubuntu22.04}"
OUT_DIR="${OUT_DIR:-$ROOT_DIR/dist}"
PKG_NAME="kangaroo-native-v${VERSION}-linux-x86_64"

mkdir -p "$OUT_DIR"

echo "[release] Building ${PKG_NAME} inside ${BASE_IMAGE}..."
docker run --rm \
  -v "$ROOT_DIR:/src:ro" \
  -v "$OUT_DIR:/out" \
  "$BASE_IMAGE" \
  bash -euo pipefail -c '
    cp -a /src /tmp/build-src
    cd /tmp/build-src
    rm -rf dist .git .auto build_*.o kangaroo-native kangaroo-native-host verify_parity
    export PATH="/usr/local/cuda/bin:$PATH"
    nvcc --version | tail -n 2
    ldd --version | head -n 1

    # 1. Host parity suite (0 failures, checks embedded K13B == disk K13B)
    make PORTABLE=1 verify

    # 2. Portable 9-arch CUDA 12.8 fatbin (0 link-time libcurl, static libstdc++/libgcc)
    make clean >/dev/null
    make PORTABLE=1 cuda-fatbin 2>&1 | tee /tmp/ptxas_fatbin.log

    # 3. Hard gate: 0 B / 0 B spills across all 9 active 512-thread kernels
    python3 - << "PY"
import re
from collections import defaultdict

txt = open("/tmp/ptxas_fatbin.log").read()
cur_k, cur_sm = None, None
by_sm_k = defaultdict(lambda: {"regs": 0, "st": 0, "ld": 0})
for line in txt.splitlines():
    m = re.search(r"Compiling entry function .([^\s]+). for .(sm_\d+).", line)
    if m:
        cur_k, cur_sm = m.group(1), m.group(2)
        continue
    if cur_k and ("k_walk_batch" in cur_k) and ("ILj512EE" in cur_k):
        m_sp = re.search(r"(\d+) bytes spill stores, (\d+) bytes spill loads", line)
        m_rg = re.search(r"Used (\d+) registers", line)
        if m_sp:
            by_sm_k[(cur_sm, cur_k)]["st"] = int(m_sp.group(1))
            by_sm_k[(cur_sm, cur_k)]["ld"] = int(m_sp.group(2))
        elif m_rg:
            by_sm_k[(cur_sm, cur_k)]["regs"] = int(m_rg.group(1))

active_map = {
    "sm_61": "k_walk_batch_sm61<512>",
    "sm_70": "k_walk_batch<512>",
    "sm_75": "k_walk_batch<512>",
    "sm_80": "k_walk_batch_sm61<512>",
    "sm_86": "k_walk_batch<512>",
    "sm_89": "k_walk_batch_sm61<512>",
    "sm_90": "k_walk_batch_sm61<512>",
    "sm_100": "k_walk_batch_sm61<512>",
    "sm_120": "k_walk_batch_sm61<512>",
}
seen = set()
bad = 0
for (sm, k), v in sorted(by_sm_k.items(), key=lambda x: (int(x[0][0][3:]), x[0][1])):
    short_k = "k_walk_batch_sm61<512>" if "sm61" in k else "k_walk_batch<512>"
    if active_map.get(sm) == short_k:
        seen.add(sm)
        regs, st, ld = v["regs"], v["st"], v["ld"]
        print(f"[ptxas] {sm:6s} ACTIVE {short_k:24s} regs={regs:3d} spills={st} B / {ld} B")
        if st != 0 or ld != 0:
            bad += 1
assert seen == set(active_map.keys()), f"Missing archs: {set(active_map.keys()) - seen}"
assert bad == 0, f"Active spill failures: {bad}"
print("[ptxas] PASS: 9/9 active kernels have 0 B / 0 B register spills.")
PY

    strip --strip-unneeded ./kangaroo-native
    echo "=== ldd ./kangaroo-native ==="
    ldd ./kangaroo-native
    echo "=== Max GLIBC symbol version ==="
    readelf -V ./kangaroo-native | grep -oE "GLIBC_[0-9]+\.[0-9]+(\.[0-9]+)?" | sort -Vu | tail -n 5
    ./kangaroo-native --version
    ./kangaroo-native --selftest

    # 4. Package release archive + SHA256SUMS.txt
    PKG_NAME="kangaroo-native-v'"${VERSION}"'-linux-x86_64"
    mkdir -p "/tmp/${PKG_NAME}"
    cp -a ./kangaroo-native ./README.md ./GPU_OPTIMIZATION_MATRIX.md "/tmp/${PKG_NAME}/"
    tar -C /tmp -czf "/out/${PKG_NAME}.tar.gz" "${PKG_NAME}"
    cp -a ./kangaroo-native "/out/kangaroo-native-v'"${VERSION}"'-linux-x86_64"
    (cd /out && sha256sum "${PKG_NAME}.tar.gz" > SHA256SUMS.txt)
    ls -lh "/out/${PKG_NAME}.tar.gz" "/out/SHA256SUMS.txt"
    cat /out/SHA256SUMS.txt
  '
