#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
LOCAL_DIR="$ROOT_DIR/third_party/llama-cpp-bin"

if [[ -x "$LOCAL_DIR/llama-server" ]]; then
  LLAMA_SERVER="$LOCAL_DIR/llama-server"
  export LD_LIBRARY_PATH="$LOCAL_DIR:${LD_LIBRARY_PATH:-}"
elif command -v llama-server >/dev/null 2>&1; then
  LLAMA_SERVER="$(command -v llama-server)"
else
  echo "ERROR: llama-server not found. Run ./scripts/install-arch-deps.sh first." >&2
  exit 1
fi

VERSION_LINE="$("$LLAMA_SERVER" --version 2>&1 | head -n 1 || true)"
echo "[llama-server] $LLAMA_SERVER ($VERSION_LINE)"
if [[ "$VERSION_LINE" =~ build:\ ([0-9]+) ]]; then
  BUILD_NUM="${BASH_REMATCH[1]}"
  if (( BUILD_NUM < 11960 )); then
    echo "WARNING: llama-server build $BUILD_NUM < 11960; LFM3 native support requires >= b11960." >&2
  fi
fi

PID_FILE="${LLAMA_PID_FILE:-/tmp/iroha-llama.pid}"
LLAMA_PORT="${LLAMA_PORT:-8081}"
LLAMA_CTX="${LLAMA_CTX:-131072}"
LLAMA_PARALLEL="${LLAMA_PARALLEL:-2}"
LLAMA_SLEEP_IDLE_SEC="${LLAMA_SLEEP_IDLE_SEC:-180}"
LLAMA_DRY_MULTIPLIER="${LLAMA_DRY_MULTIPLIER:-0.8}"
LLAMA_HF_REPO="${LLAMA_HF_REPO:-LiquidAI/LFM3-VL-2B-GGUF:Q4_0}"
echo "$$" > "$PID_FILE"

exec "$LLAMA_SERVER" \
  -hf "$LLAMA_HF_REPO" \
  --host 127.0.0.1 \
  --port "$LLAMA_PORT" \
  -c "$LLAMA_CTX" \
  --parallel "$LLAMA_PARALLEL" \
  --kv-unified \
  --sleep-idle-seconds "$LLAMA_SLEEP_IDLE_SEC" \
  -ctk q8_0 \
  -ctv q8_0 \
  --jinja \
  --temp 0.1 \
  --top-p 1.0 \
  --top-k 50 \
  --min-p 0.0 \
  --repeat-penalty 1.1 \
  --dry-multiplier "$LLAMA_DRY_MULTIPLIER" \
  --no-reasoning-preserve
