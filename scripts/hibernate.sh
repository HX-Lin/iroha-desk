#!/usr/bin/env bash
set -euo pipefail

STOP_LLAMA=true
if [[ "${1:-}" == "--keep-llama" ]]; then
  STOP_LLAMA=false
fi

curl -sS -X POST "http://127.0.0.1:9090/hibernate" \
  -H "Content-Type: application/json" \
  -d "{\"stop_llama\": $STOP_LLAMA}" \
  || true
echo ""
