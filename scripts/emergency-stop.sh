#!/usr/bin/env bash
set -euo pipefail

STOP_FILE="${IROHA_EMERGENCY_STOP_FILE:-/tmp/iroha-computer-use.stop}"

if [[ "${1:-}" == "--resume" ]]; then
  rm -f "$STOP_FILE"
  echo "Resumed Computer Use (removed $STOP_FILE)."
  command -v notify-send >/dev/null 2>&1 && notify-send "Iroha Guardrail" "Computer Use 已恢复" || true
  exit 0
fi

date -Iseconds > "$STOP_FILE"
pkill -f "dotool" 2>/dev/null || true
pkill -f "ydotool" 2>/dev/null || true

command -v notify-send >/dev/null 2>&1 && notify-send -u critical "Iroha 急停触发" "已阻断所有 Computer Use 键鼠操作 ($STOP_FILE)" || true

curl -sS -X POST "http://127.0.0.1:9090/notify" \
  -H "Content-Type: application/json" \
  -d '{"title":"安全急停","message":"已触发硬件急停，桌面自动化已挂起。","emotion":"alert","rewrite":false,"desktop_notify":false}' \
  >/dev/null 2>&1 || true

echo "Emergency stop active: $STOP_FILE"
