#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
RUN_DIR="/tmp/iroha-desk"
mkdir -p "$RUN_DIR"

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-4}"
export IROHA_LANG="${IROHA_LANG:-ja}"
export IROHA_TTS_IDLE_UNLOAD_SEC="${IROHA_TTS_IDLE_UNLOAD_SEC:-180}"
export LLAMA_SLEEP_IDLE_SEC="${LLAMA_SLEEP_IDLE_SEC:-180}"
export LLAMA_PID_FILE="$RUN_DIR/llama.pid"

port_open() {
  local port="$1"
  python3 -c "import socket,sys; s=socket.socket(); s.settimeout(0.3); sys.exit(0 if s.connect_ex(('127.0.0.1',$port))==0 else 1)"
}

wait_http() {
  local url="$1"
  local tries="${2:-40}"
  for _ in $(seq 1 "$tries"); do
    if curl -sf "$url" >/dev/null 2>&1; then
      return 0
    fi
    sleep 0.3
  done
  return 1
}

is_pid_alive() {
  local pid_file="$1"
  [[ -f "$pid_file" ]] && kill -0 "$(cat "$pid_file")" 2>/dev/null
}

start_cmd() {
  local start_llama=true
  local start_avatar=true
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --no-llama) start_llama=false ;;
      --no-avatar) start_avatar=false ;;
      --lang)
        shift
        export IROHA_LANG="${1:-ja}"
        ;;
      *) echo "Unknown flag: $1" >&2; exit 1 ;;
    esac
    shift || true
  done

  if $start_llama; then
    if port_open 8081; then
      echo "[8081] llama-server already listening."
    else
      echo "[8081] Starting llama-server (LFM3-VL-2B-GGUF:Q4_0)..."
      nohup "$SCRIPT_DIR/start-llama.sh" >"$RUN_DIR/llama.log" 2>&1 &
      echo "$!" > "$RUN_DIR/llama.pid"
      wait_http "http://127.0.0.1:8081/v1/models" 60 || {
        echo "ERROR: llama-server failed to come up. Check $RUN_DIR/llama.log" >&2
        exit 1
      }
    fi
  fi

  if port_open 9090; then
    echo "[9090] daemon+TTS already listening."
  else
    echo "[9090] Starting steward daemon + Piper-Plus ONNX TTS (lang=$IROHA_LANG)..."
    nohup nice -n 10 uv --directory "$ROOT_DIR/daemon" run uvicorn iroha_daemon.main:app \
      --host 127.0.0.1 --port 9090 >"$RUN_DIR/daemon.log" 2>&1 &
    echo "$!" > "$RUN_DIR/daemon.pid"
    wait_http "http://127.0.0.1:9090/health" 40 || {
      echo "ERROR: daemon failed to start. Check $RUN_DIR/daemon.log" >&2
      exit 1
    }
  fi

  if $start_avatar; then
    if pgrep -f "iroha-avatar|godot4.*avatar-godot" >/dev/null 2>&1; then
      echo "[UI]   Avatar already running."
    else
      local backend="${IROHA_AVATAR_BACKEND:-rust}"
      echo "[UI]   Starting $backend Wayland avatar..."
      nohup "$SCRIPT_DIR/start-avatar.sh" >"$RUN_DIR/avatar.log" 2>&1 &
      echo "$!" > "$RUN_DIR/avatar.pid"
    fi
  fi

  echo ""
  status_cmd
}

stop_one() {
  local label="$1"
  local pid_file="$2"
  local pattern="$3"
  if is_pid_alive "$pid_file"; then
    local pid
    pid="$(cat "$pid_file")"
    kill "$pid" 2>/dev/null || true
    for _ in $(seq 1 25); do
      kill -0 "$pid" 2>/dev/null || break
      sleep 0.2
    done
    echo "Stopped $label (PID $pid)"
  elif pgrep -f "$pattern" >/dev/null 2>&1; then
    pkill -f "$pattern" 2>/dev/null || true
    for _ in $(seq 1 25); do
      pgrep -f "$pattern" >/dev/null 2>&1 || break
      sleep 0.2
    done
    echo "Stopped $label (by pattern)"
  fi
  rm -f "$pid_file"
}

stop_cmd() {
  stop_one "avatar-rust" "$RUN_DIR/avatar.pid" "iroha-avatar"
  stop_one "avatar-godot" "$RUN_DIR/avatar.pid" "godot4.*avatar-godot"
  stop_one "pet-proxy" "$RUN_DIR/pet-proxy.pid" "wayland_pet_proxy\.py"
  stop_one "daemon" "$RUN_DIR/daemon.pid" "iroha_daemon\.main:app"
  stop_one "legacy-9091-tts" "$RUN_DIR/tts.pid" "iroha_tts\.server:app"
  stop_one "llama-server" "$RUN_DIR/llama.pid" "llama-server.*8081"
}

status_cmd() {
  echo "=== Iroha Desk Status (Ports: 8081, 9090) ==="
  ps -eo pid,rss,comm,args --sort=-rss | grep -E "llama-server|iroha_daemon|iroha_tts|iroha-avatar|godot4" | grep -v grep | \
    awk '{printf "  PID=%-7s RSS=%6.1f MB  %s\n", $1, $2/1024, $3}' || true
  if port_open 9090; then
    echo "  9090 /health: $(curl -sf http://127.0.0.1:9090/health)"
    echo "  9090 /resources: $(curl -sf http://127.0.0.1:9090/resources)"
  else
    echo "  9090 /health: DOWN"
  fi
  if port_open 8081; then
    echo "  8081 /v1/models: UP"
  else
    echo "  8081 /v1/models: DOWN"
  fi
}

test_cmd() {
  local lang="${1:-ja}"
  local msg="构建与全部测试已通过，彩叶语音和字幕联动正常！"
  curl -sS -X POST http://127.0.0.1:9090/notify \
    -H "Content-Type: application/json" \
    -d "{\"title\":\"测试通过\",\"message\":\"$msg\",\"language\":\"$lang\",\"source\":\"iroha.sh\"}"
  echo ""
}

chat_cmd() {
  local msg="${1:-你好彩叶，简单介绍一下你自己吧！}"
  python3 -c 'import json,sys,urllib.request; req=urllib.request.Request("http://127.0.0.1:9090/chat", data=json.dumps({"message":sys.argv[1]}).encode(), headers={"Content-Type":"application/json"}); print(urllib.request.urlopen(req, timeout=95).read().decode())' "$msg"
}

case "${1:-}" in
  start)
    shift
    start_cmd "$@"
    ;;
  stop)
    stop_cmd
    ;;
  restart)
    shift
    stop_cmd
    sleep 1
    start_cmd "$@"
    ;;
  reload-daemon)
    stop_one "daemon" "$RUN_DIR/daemon.pid" "iroha_daemon\.main:app"
    for _ in $(seq 1 25); do
      port_open 9090 || break
      sleep 0.2
    done
    start_cmd --no-llama --no-avatar
    ;;
  status)
    status_cmd
    ;;
  test)
    shift
    test_cmd "${1:-ja}"
    ;;
  chat)
    shift
    chat_cmd "${1:-}"
    ;;
  hibernate)
    "$SCRIPT_DIR/hibernate.sh"
    ;;
  logs)
    tail -n 40 -f "$RUN_DIR"/*.log
    ;;
  *)
    echo "Usage: $0 {start [--lang ja|zh] [--no-llama] [--no-avatar] | stop | restart | reload-daemon | status | test [ja|zh] | chat \"<msg>\" | hibernate | logs}"
    exit 1
    ;;
esac
