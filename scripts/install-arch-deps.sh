#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
TARGET_DIR="$ROOT_DIR/third_party/llama-cpp-bin"

LLAMA_TAG="${LLAMA_TAG:-b12977}"
LLAMA_URL="https://github.com/ggml-org/llama.cpp/releases/download/${LLAMA_TAG}/llama-${LLAMA_TAG}-bin-ubuntu-cuda-12.8-x64.tar.gz"
CUDART_URL="https://github.com/ggml-org/llama.cpp/releases/download/${LLAMA_TAG}/cudart-llama-${LLAMA_TAG}-bin-ubuntu-cuda-12.8-x64.tar.gz"

DRY_RUN=false
if [[ "${1:-}" == "--dry-run" ]]; then
  DRY_RUN=true
fi

echo "=== User-Space llama.cpp (${LLAMA_TAG} CUDA 12.8) Installer (No sudo) ==="
echo "Target directory: $TARGET_DIR"
echo "1) $LLAMA_URL"
echo "2) $CUDART_URL"
echo ""

if $DRY_RUN; then
  echo "[dry-run] Would download and extract both tarballs into $TARGET_DIR"
else
  TMP_DIR="$(mktemp -d)"
  trap 'rm -rf "$TMP_DIR"' EXIT

  echo "Downloading llama-${LLAMA_TAG} CUDA 12.8 binaries..."
  curl -fL "$LLAMA_URL" -o "$TMP_DIR/llama.tar.gz"
  echo "Downloading cudart-${LLAMA_TAG} CUDA 12.8 runtime..."
  curl -fL "$CUDART_URL" -o "$TMP_DIR/cudart.tar.gz"

  mkdir -p "$TMP_DIR/extract"
  tar -xzf "$TMP_DIR/llama.tar.gz" -C "$TMP_DIR/extract"
  tar -xzf "$TMP_DIR/cudart.tar.gz" -C "$TMP_DIR/extract"

  rm -rf "$TARGET_DIR"
  mkdir -p "$TARGET_DIR"

  # Flatten extracted files/symlinks into TARGET_DIR regardless of top-level folder name
  while IFS= read -r -d '' item; do
    cp -a "$item" "$TARGET_DIR/"
  done < <(find "$TMP_DIR/extract" -mindepth 1 -maxdepth 2 \( -type f -o -type l \) -print0)

  chmod +x "$TARGET_DIR"/llama-* 2>/dev/null || true
  echo "Installed llama-server to $TARGET_DIR/llama-server"
fi

echo ""
echo "=== Optional System Tools (install manually when convenient; NOT auto-upgrading system) ==="
echo "  - tmux (Stage 3 multi-agent runner)"
echo "  - lswt (Stage 2 Wayland window watcher, AUR)"
echo "  - dotool or ydotool (Stage 4 Computer Use input)"
