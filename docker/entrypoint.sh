#!/bin/sh
set -eu

# Pass direct CLI flags straight through (e.g. --help, --version, --list-devices,
# --selftest, --offline-bench 15, or custom full flag invocations).
if [ "$#" -gt 0 ]; then
  case "$1" in
    -*|p140|puzzle140|p71|puzzle71|glv6|puzzle256)
      exec /usr/local/bin/btcroo-native "$@"
      ;;
  esac
fi

is_true() {
  case "${1:-}" in
    1|true|TRUE|True|yes|YES|Yes) return 0 ;;
    *) return 1 ;;
  esac
}

if [ -z "${BTCROO_ADDRESS:-}" ]; then
  cat >&2 <<'EOF'
Error: BTCROO_ADDRESS is required unless passing CLI flags directly (e.g. --help, --version, --selftest).

Example:
  docker run --rm --gpus all \
    -e BTCROO_ADDRESS=bc1q... \
    -v btcroo-data:/data \
    ghcr.io/btcroo-io/btcroo-native:latest
EOF
  exit 2
fi

devices="${BTCROO_DEVICES:-all}"
profile="${BTCROO_PROFILE:-balanced}"
data_dir="${BTCROO_DATA_DIR:-/data}"

# Preserve any extra trailing args passed to the container while prepending env-built flags.
extra_count="$#"

set -- "$@" \
  --address "$BTCROO_ADDRESS" \
  --devices "$devices" \
  --profile "$profile" \
  --checkpoint-dir "$data_dir"

if [ "$profile" = "rig" ]; then
  if is_true "${BTCROO_ACCEPT_RIG_MODE:-}"; then
    set -- "$@" --i-accept-rig-mode
  else
    echo "Error: BTCROO_PROFILE=rig requires BTCROO_ACCEPT_RIG_MODE=1 (or true) to acknowledge 95% duty / 84C ceiling." >&2
    exit 2
  fi
fi

if is_true "${BTCROO_IGNORE_FAN_ZERO:-}"; then
  set -- "$@" --ignore-fan-zero
fi

if is_true "${BTCROO_ALLOW_BATTERY:-}"; then
  set -- "$@" --allow-battery
fi

if [ -n "${BTCROO_POOL:-}" ]; then
  set -- "$@" --pool "$BTCROO_POOL"
fi

while [ "$extra_count" -gt 0 ]; do
  set -- "$@" "$1"
  shift
  extra_count=$((extra_count - 1))
done

exec /usr/local/bin/btcroo-native "$@"
