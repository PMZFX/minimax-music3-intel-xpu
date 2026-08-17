#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GPU_INDEX="${MINIMAX_XPU:-0}"

if [[ ! "$GPU_INDEX" =~ ^[0-9]+$ ]]; then
  echo "MINIMAX_XPU must be a non-negative device index" >&2
  exit 2
fi

"$ROOT/.venv/bin/python" "$ROOT/scripts/doctor.py" --quiet

export SYCL_UR_USE_LEVEL_ZERO_V2=0
export ZE_AFFINITY_MASK="$GPU_INDEX"

cd "$ROOT/ComfyUI"
exec "$ROOT/.venv/bin/python" main.py \
  --listen 127.0.0.1 \
  --port 8188 \
  --use-pytorch-cross-attention \
  --disable-triton-backend \
  --disable-cuda-graphs \
  --reserve-vram 1 \
  "$@"
