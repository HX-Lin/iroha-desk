#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-4}"
export IROHA_TTS_IDLE_UNLOAD_SEC="${IROHA_TTS_IDLE_UNLOAD_SEC:-180}"

exec nice -n 10 uv --directory "$ROOT_DIR/tts" run uvicorn iroha_tts.server:app --host 127.0.0.1 --port 9091
