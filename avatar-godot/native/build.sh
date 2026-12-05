#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CRATE_DIR="$SCRIPT_DIR/iroha_cloth_xpbd"
BIN_DIR="$SCRIPT_DIR/../bin"

mkdir -p "$BIN_DIR"
cargo build --release --manifest-path "$CRATE_DIR/Cargo.toml"
cp "$CRATE_DIR/target/release/libiroha_cloth_xpbd.so" "$BIN_DIR/libiroha_cloth_xpbd.so"
echo "Built -> $BIN_DIR/libiroha_cloth_xpbd.so"
