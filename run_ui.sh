#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BACKEND_LOG="$ROOT/logs/comfyui.log"
mkdir -p "$ROOT/logs"

if curl -fsS http://127.0.0.1:8188/system_stats >/dev/null 2>&1; then
  BACKEND_PID=""
  echo "Using existing ComfyUI backend on port 8188"
else
  "$ROOT/launch.sh" --disable-auto-launch >"$BACKEND_LOG" 2>&1 &
  BACKEND_PID=$!
fi

cleanup() {
  if [[ -n "${BACKEND_PID:-}" ]] && kill -0 "$BACKEND_PID" 2>/dev/null; then
    kill "$BACKEND_PID"
    wait "$BACKEND_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

for _ in $(seq 1 120); do
  if curl -fsS http://127.0.0.1:8188/system_stats >/dev/null 2>&1; then
    break
  fi
  if [[ -n "${BACKEND_PID:-}" ]] && ! kill -0 "$BACKEND_PID" 2>/dev/null; then
    echo "ComfyUI failed to start; see $BACKEND_LOG" >&2
    exit 1
  fi
  sleep 1
done

if ! curl -fsS http://127.0.0.1:8188/system_stats >/dev/null 2>&1; then
  echo "Timed out waiting for ComfyUI; see $BACKEND_LOG" >&2
  exit 1
fi

cd "$ROOT"
exec "$ROOT/.venv/bin/python" -m uvicorn web.app:app --host 127.0.0.1 --port "${UI_PORT:-7860}"

