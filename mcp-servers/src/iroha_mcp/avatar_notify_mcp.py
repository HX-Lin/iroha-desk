from __future__ import annotations

import json
import os
from typing import Literal

import httpx
from mcp.server.mcpserver import MCPServer

mcp = MCPServer("iroha-avatar-notify")


def _daemon_url() -> str:
    return os.getenv("IROHA_DAEMON_URL", "http://127.0.0.1:9090").rstrip("/")


def build_notify_payload(
    message: str,
    title: str = "Agent 通知",
    emotion: str = "neutral",
    source: str = "agent",
    rewrite: bool = True,
) -> dict:
    return {
        "title": title,
        "message": message,
        "emotion": emotion,
        "source": source,
        "rewrite": rewrite,
        "speak": True,
        "desktop_notify": True,
    }


@mcp.tool()
def notify_user_via_avatar(
    message: str,
    title: str = "Agent 通知",
    emotion: Literal["neutral", "happy", "alert", "thinking"] = "neutral",
    source: str = "agent",
    rewrite: bool = True,
) -> str:
    """Dispatch a notification to the 9090 daemon so Iroha speaks and notifies the desktop."""
    payload = build_notify_payload(message, title=title, emotion=emotion, source=source, rewrite=rewrite)
    with httpx.Client(timeout=12.0) as client:
        resp = client.post(f"{_daemon_url()}/notify", json=payload)
        resp.raise_for_status()
        return json.dumps(resp.json(), ensure_ascii=False)


@mcp.tool()
def set_avatar_state(state: Literal["FULL", "DOCKED", "SLEEP"]) -> str:
    """Explicitly switch Iroha avatar state (FULL, DOCKED, or SLEEP)."""
    with httpx.Client(timeout=5.0) as client:
        resp = client.post(f"{_daemon_url()}/state", json={"state": state})
        resp.raise_for_status()
        return json.dumps(resp.json(), ensure_ascii=False)


def main() -> None:
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
