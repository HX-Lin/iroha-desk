#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

BACKEND="${IROHA_AVATAR_BACKEND:-rust}"
AVATAR_WIDTH="${IROHA_AVATAR_WIDTH:-440}"
AVATAR_HEIGHT="${IROHA_AVATAR_HEIGHT:-580}"

if [[ "$BACKEND" == "rust" ]]; then
  RUST_DIR="$ROOT_DIR/avatar-rust"
  BIN="$RUST_DIR/target/release/iroha-avatar"
  if [[ ! -x "$BIN" ]]; then
    echo "[start-avatar] Building iroha-avatar (release)..." >&2
    cargo build --release --manifest-path "$RUST_DIR/Cargo.toml"
  fi
  MODELS_DIR="$ROOT_DIR/avatar-godot/assets/models"
  MODEL_PATH="${IROHA_MODEL_PATH:-${IROHA_VRM_PATH:-$MODELS_DIR/iroha_pbr.glb}}"
  KEYTAR_PATH="${IROHA_KEYTAR_PATH:-$MODELS_DIR/iroha_keytar_forma.glb}"
  ACC_PATH="${IROHA_ACCESSORIES_PATH:-$MODELS_DIR/iroha_accessories_forma.glb}"

  exec "$BIN" \
    --mode desktop \
    --width "$AVATAR_WIDTH" \
    --height "$AVATAR_HEIGHT" \
    --model "$MODEL_PATH" \
    --keytar "$KEYTAR_PATH" \
    --accessories "$ACC_PATH" \
    "$@"
fi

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

if $USE_LAYER_PROXY; then
  exec python3 "$SCRIPT_DIR/wayland_pet_proxy.py" --width "$AVATAR_WIDTH" --height "$AVATAR_HEIGHT" -- \
    "$GODOT_BIN" --display-driver wayland --path "$ROOT_DIR/avatar-godot" "${PASS_ARGS[@]}"
else
  exec "$GODOT_BIN" --display-driver wayland --path "$ROOT_DIR/avatar-godot" "${PASS_ARGS[@]}"
fi
