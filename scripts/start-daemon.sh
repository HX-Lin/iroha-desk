#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

exec uv --directory "$ROOT_DIR/daemon" run uvicorn iroha_daemon.main:app --host 127.0.0.1 --port 9090
