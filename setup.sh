#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -n "${XPU_PYTHON:-}" ]]; then
  XPU_PYTHON="$XPU_PYTHON"
elif [[ -x /home/kato/miniforge3/envs/imggen/bin/python ]]; then
  XPU_PYTHON=/home/kato/miniforge3/envs/imggen/bin/python
else
  XPU_PYTHON="$(command -v python3)"
fi

if [[ ! -x "$XPU_PYTHON" ]]; then
  echo "XPU Python not found: $XPU_PYTHON" >&2
  exit 1
fi

if [[ ! -d "$ROOT/ComfyUI" ]] && git -C "$ROOT" rev-parse --git-dir >/dev/null 2>&1; then
  git -C "$ROOT" submodule update --init --recursive
fi

if [[ ! -f "$ROOT/ComfyUI/requirements.txt" ]]; then
  echo "ComfyUI submodule not found; clone this repository with --recurse-submodules" >&2
  exit 1
fi

if [[ ! -x "$ROOT/.venv/bin/python" ]]; then
  "$XPU_PYTHON" -m venv --system-site-packages "$ROOT/.venv"
fi

"$ROOT/.venv/bin/python" - <<'PY'
import torch

if "+xpu" not in torch.__version__:
    raise SystemExit(f"Expected PyTorch XPU, found torch {torch.__version__}")
print(f"Using torch {torch.__version__}")
PY

"$ROOT/.venv/bin/python" -m pip install -r "$ROOT/ComfyUI/requirements.txt"
"$ROOT/.venv/bin/python" -m pip install -r "$ROOT/requirements.txt"
