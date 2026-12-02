#!/usr/bin/env bash
# Phase 1 GPU verification & launch-shape sweep for BTCroo native-solver.
# Runs --gpu-verify first, then sweeps (BLOCK_THREADS, BLOCKS_PER_SM, B_TH)
# covering both L2-resident and DRAM-streaming working sets via --offline-bench.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SOLVER_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
BIN="${BIN:-${SOLVER_DIR}/kangaroo-native}"
SCHEDULE="${SCHEDULE:-${SOLVER_DIR}/../web/public/sched_xiii_bal_7200_nb128.k13}"
BENCH_SECS="${BENCH_SECS:-12}"
DEVICE_ARGS="${DEVICE_ARGS:-}"
EXTRA_ARGS="${EXTRA_ARGS:---ignore-fan-zero}"

# Default sweep grid: L2-resident small b_th -> medium -> DRAM-streaming large b_th.
# Override with e.g.: SWEEP_CONFIGS="512:1:16 512:1:928" ./scripts/bench_matrix.sh
DEFAULT_CONFIGS=(
  "512:1:8"
  "512:1:12"
  "512:1:16"
  "512:1:24"
  "512:1:32"
  "512:1:64"
  "512:1:128"
  "512:1:256"
  "512:1:512"
  "512:1:928"
  "256:1:16"
  "256:1:32"
  "256:1:64"
  "256:1:256"
  "256:1:928"
  "256:2:12"
  "256:2:16"
  "256:2:32"
  "256:2:64"
  "256:2:256"
  "128:2:32"
  "128:2:64"
)

if [[ -n "${SWEEP_CONFIGS:-}" ]]; then
  read -r -a CONFIGS <<< "${SWEEP_CONFIGS}"
else
  CONFIGS=("${DEFAULT_CONFIGS[@]}")
fi

if [[ ! -x "${BIN}" ]]; then
  echo "ERROR: solver binary not found or not executable: ${BIN}" >&2
  echo "Build first with: make cuda ARCH=sm_120  (or: make cuda-fatbin)" >&2
  exit 1
fi

if [[ ! -f "${SCHEDULE}" ]]; then
  echo "ERROR: schedule file not found: ${SCHEDULE}" >&2
  exit 1
fi

GPU_INFO="$(nvidia-smi --query-gpu=name,compute_cap,memory.total,driver_version --format=csv,noheader 2>/dev/null | head -n 1 || echo "unknown")"
NVCC_VER="$(nvcc --version 2>/dev/null | awk '/release/ {for(i=1;i<=NF;i++) if($i=="release") {gsub(/,/,"",$(i+1)); print $(i+1); exit}}' || echo "unknown")"
GIT_SHA="$(git -C "${SOLVER_DIR}" rev-parse --short HEAD 2>/dev/null || echo "unknown")"

echo "=== BTCroo Phase 1 GPU Benchmark Sweep ==="
echo "GPU      : ${GPU_INFO}"
echo "CUDA     : ${NVCC_VER} | Commit: ${GIT_SHA} | Bench: ${BENCH_SECS}s/point"
echo "Binary   : ${BIN}"
echo "Schedule : ${SCHEDULE}"
echo ""

echo "[1/2] Running --gpu-verify exactness gate..."
# shellcheck disable=SC2086
"${BIN}" --gpu-verify ${DEVICE_ARGS} ${EXTRA_ARGS} --schedule "${SCHEDULE}"
echo ""

echo "[2/2] Sweeping ${#CONFIGS[@]} launch shapes..."
TMP_RESULTS="$(mktemp)"
trap 'rm -f "${TMP_RESULTS}"' EXIT

printf "%-14s %11s %11s %10s %10s %8s %8s %11s\n" \
  "SHAPE(T:B:b)" "ACTIVE_G/s" "KERN_G/s" "AVG_MS" "MAX_MS" "TEMP_C" "PWR_W" "WALKERS"
printf "%-14s %11s %11s %10s %10s %8s %8s %11s\n" \
  "--------------" "-----------" "-----------" "----------" "----------" "--------" "--------" "-----------"

for cfg in "${CONFIGS[@]}"; do
  IFS=':' read -r bt bps bth <<< "${cfg}"
  OUT=""
  # shellcheck disable=SC2086
  if ! OUT="$(KNG_CUDA_BLOCK_THREADS="${bt}" KNG_CUDA_BLOCKS_PER_SM="${bps}" KNG_CUDA_B_TH="${bth}" \
      "${BIN}" ${DEVICE_ARGS} ${EXTRA_ARGS} \
      --profile rig --i-accept-rig-mode \
      --schedule "${SCHEDULE}" \
      --offline-bench "${BENCH_SECS}" 2>&1)"; then
    printf "%-14s %s\n" "${cfg}" "FAILED"
    continue
  fi

  BENCH_LINE="$(printf '%s\n' "${OUT}" | grep -E '^\[bench\] ' | tail -n 1 || true)"
  if [[ -z "${BENCH_LINE}" ]]; then
    printf "%-14s %s\n" "${cfg}" "NO_BENCH_LINE"
    continue
  fi

  active="$(printf '%s\n' "${BENCH_LINE}" | sed -n 's/.*active_gops_s=\([0-9.]*\).*/\1/p')"
  kern="$(printf '%s\n' "${BENCH_LINE}" | sed -n 's/.*kern_gops_s=\([0-9.]*\).*/\1/p')"
  avg_ms="$(printf '%s\n' "${BENCH_LINE}" | sed -n 's/.*avg_slice_ms=\([0-9.]*\).*/\1/p')"
  max_ms="$(printf '%s\n' "${BENCH_LINE}" | sed -n 's/.*max_slice_ms=\([0-9.]*\).*/\1/p')"
  temp_c="$(printf '%s\n' "${BENCH_LINE}" | sed -n 's/.*max_temp_c=\([-0-9]*\).*/\1/p')"
  pwr_w="$(printf '%s\n' "${BENCH_LINE}" | sed -n 's/.*avg_power_w=\([0-9.]*\).*/\1/p')"
  walkers="$(printf '%s\n' "${BENCH_LINE}" | sed -n 's/.*walkers=\([0-9]*\).*/\1/p')"

  printf "%-14s %11s %11s %10s %10s %8s %8s %11s\n" \
    "${cfg}" "${active}" "${kern}" "${avg_ms}" "${max_ms}" "${temp_c}" "${pwr_w}" "${walkers}"
  printf "%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n" \
    "${active}" "${cfg}" "${kern}" "${avg_ms}" "${max_ms}" "${temp_c}" "${pwr_w}" "${walkers}" >> "${TMP_RESULTS}"
done

echo ""
if [[ -s "${TMP_RESULTS}" ]]; then
  echo "=== Top 5 Shapes (by active_gops_s) ==="
  sort -t $'\t' -k1,1gr "${TMP_RESULTS}" | head -n 5 | awk -F'\t' '{
    printf "  %s -> active=%.4f Gops/s | kern=%.4f | slice=%.2f/%.2f ms | %s W | %s C | walkers=%s\n",
      $2, $1, $3, $4, $5, $7, $6, $8
  }'
  BEST="$(sort -t $'\t' -k1,1gr "${TMP_RESULTS}" | head -n 1)"
  IFS=$'\t' read -r b_act b_cfg b_kern b_avg b_max b_temp b_pwr b_walk <<< "${BEST}"
  IFS=':' read -r b_bt b_bps b_bth <<< "${b_cfg}"
  echo ""
  echo "=== Suggested GPU_OPTIMIZATION_MATRIX.md Row ==="
  echo "| **${GPU_INFO%%,*}** | \`sm_XX\` | *SMs / L2 / VRAM* | **Benchmarked (Shape-Tuned)** | \`m=2\`, \`${b_bps} × ${b_bt}\`, \`b_th=${b_bth}\`, \`${b_walk}\` walkers | **\`${b_act}\`** | \`${b_pwr} W\`, \`${b_temp} °C\`, slice \`${b_avg}/${b_max} ms\` | CUDA ${NVCC_VER} · \`${GIT_SHA}\` | Phase 1 shape sweep |"
fi
