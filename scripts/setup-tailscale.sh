#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
REMOTE_ENV="$ROOT_DIR/daemon/data/remote.env"

cmd="${1:-up}"

ensure_remote_token() {
  mkdir -p "$(dirname "$REMOTE_ENV")"
  if [[ ! -f "$REMOTE_ENV" ]] || ! grep -q '^IROHA_REMOTE_TOKEN=' "$REMOTE_ENV"; then
    local tok
    tok="$(python3 -c 'import secrets; print(secrets.token_urlsafe(24))')"
    umask 077
    printf 'IROHA_REMOTE_TOKEN=%s\n' "$tok" > "$REMOTE_ENV"
    chmod 600 "$REMOTE_ENV"
  fi
}

case "$cmd" in
  up)
    if ! command -v tailscale >/dev/null 2>&1; then
      echo "[tailscale] Installing tailscale via pacman..."
      sudo pacman -S --needed tailscale
    fi

    echo "[tailscale] Enabling tailscaled service..."
    sudo systemctl enable --now tailscaled

    echo "[tailscale] Granting operator permission to $USER..."
    sudo tailscale set --operator="$USER"

    if ! tailscale status >/dev/null 2>&1; then
      echo "[tailscale] Please complete Tailscale login in your browser..."
      sudo tailscale up
    fi

    ensure_remote_token
    set -a
    # shellcheck disable=SC1090
    source "$REMOTE_ENV"
    set +a

    echo "[tailscale] Configuring private Tailnet HTTPS serve -> http://127.0.0.1:9090"
    tailscale serve --bg http://127.0.0.1:9090

    echo ""
    python3 - <<'PY'
import json, subprocess

raw = subprocess.check_output(["tailscale", "status", "--json"], text=True)
data = json.loads(raw)
self_node = data.get("Self") or {}
dns = str(self_node.get("DNSName") or "").rstrip(".")
ips = self_node.get("TailscaleIPs") or []
ip4 = next((ip for ip in ips if "." in ip), "")
if dns:
    print(f"手机控制台 HTTPS 地址 (仅你的 Tailnet 可见): https://{dns}/mobile")
if ip4:
    print(f"Tailscale 内网 IP: {ip4} (建议优先使用上面的 https://.../mobile)")
PY
    echo "远程访问口令 (已保存到 daemon/data/remote.env): ${IROHA_REMOTE_TOKEN}"
    echo ""
    echo "请运行 ./scripts/iroha.sh restart 使 daemon 加载远程访问口令。"
    ;;
  status)
    tailscale status || true
    echo "--- tailscale serve status ---"
    tailscale serve status || true
    if [[ -f "$REMOTE_ENV" ]]; then
      echo "remote.env: configured ($REMOTE_ENV)"
    else
      echo "remote.env: not found"
    fi
    ;;
  off)
    tailscale serve reset
    echo "[tailscale] 已关闭 tailscale serve 反向代理。"
    ;;
  *)
    echo "Usage: $0 {up|status|off}" >&2
    exit 1
    ;;
esac
