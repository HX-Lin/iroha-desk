#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
JEPA_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
ROOT_DIR="$(cd "$JEPA_DIR/.." && pwd)"
DEMO_JSON="/tmp/jepa_live_demo.json"

uv --directory "$JEPA_DIR" run python "$SCRIPT_DIR/gen_live_demo.py" --out "$DEMO_JSON" "$@"

GODOT_BIN="$(command -v godot4 || command -v godot || true)"
if [[ -z "$GODOT_BIN" ]]; then
  echo "ERROR: neither godot4 nor godot found in PATH." >&2
  exit 1
fi

export JEPA_DEMO_JSON="$DEMO_JSON"
exec "$GODOT_BIN" --display-driver wayland --path "$ROOT_DIR/avatar-godot" --script "$SCRIPT_DIR/live_preview.gd"
