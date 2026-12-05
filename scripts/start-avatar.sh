#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

GODOT_BIN="$(command -v godot4 || command -v godot || true)"
if [[ -z "$GODOT_BIN" ]]; then
  echo "ERROR: neither godot4 nor godot found in PATH." >&2
  exit 1
fi

USE_LAYER_PROXY=true
PASS_ARGS=()
for arg in "$@"; do
  if [[ "$arg" == "--no-layer-proxy" ]]; then
    USE_LAYER_PROXY=false
  else
    PASS_ARGS+=("$arg")
  fi
done

AVATAR_WIDTH="${IROHA_AVATAR_WIDTH:-440}"
AVATAR_HEIGHT="${IROHA_AVATAR_HEIGHT:-580}"

if $USE_LAYER_PROXY; then
  exec python3 "$SCRIPT_DIR/wayland_pet_proxy.py" --width "$AVATAR_WIDTH" --height "$AVATAR_HEIGHT" -- \
    "$GODOT_BIN" --display-driver wayland --path "$ROOT_DIR/avatar-godot" "${PASS_ARGS[@]}"
else
  exec "$GODOT_BIN" --display-driver wayland --path "$ROOT_DIR/avatar-godot" "${PASS_ARGS[@]}"
fi
