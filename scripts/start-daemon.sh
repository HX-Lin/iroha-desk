#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

if [[ -f "$ROOT_DIR/daemon/data/remote.env" ]]; then
  set -a
  # shellcheck disable=SC1091
  source "$ROOT_DIR/daemon/data/remote.env"
  set +a
fi

exec uv --directory "$ROOT_DIR/daemon" run uvicorn iroha_daemon.main:app --host 127.0.0.1 --port 9090
