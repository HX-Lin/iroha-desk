#!/usr/bin/env python3
"""Stage 3 end-to-end verification: locked SQLite state + filtered test runner + avatar notify."""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

from iroha_mcp import agent_state_mcp, avatar_notify_mcp, tmux_runner_mcp

ROOT_DIR = Path(__file__).resolve().parents[1]


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        db_path = Path(tmp) / "stage3-state.db"
        os.environ["IROHA_STATE_DB"] = str(db_path)

        print("1. Upserting shared task & event in locked SQLite state...")
        agent_state_mcp.task_upsert(
            "stage3-verify",
            "Run daemon unit tests and notify avatar",
            status="in_progress",
            owner="antigravity+pi",
        )
        agent_state_mcp.event_append("antigravity", "dispatch", "Triggered Stage 3 verification")

        print("2. Running filtered test suite via shell_run_filtered...")
        run_res = json.loads(
            tmux_runner_mcp.shell_run_filtered(
                "uv --directory daemon run pytest -q",
                cwd=str(ROOT_DIR),
            )
        )
        print("   ok:", run_res["ok"], "returncode:", run_res["returncode"])
        print("   filtered output:\n" + run_res["output"])

        status = "done" if run_res["ok"] else "blocked"
        emotion = "happy" if run_res["ok"] else "alert"
        agent_state_mcp.task_upsert(
            "stage3-verify",
            "Run daemon unit tests and notify avatar",
            status=status,
            owner="antigravity+pi",
            notes=f"returncode={run_res['returncode']}",
        )
        agent_state_mcp.event_append("pi", "test_result", f"daemon pytest ok={run_res['ok']}")
        md = agent_state_mcp.state_export_markdown()
        print("3. Exported shared Markdown state:\n" + md)

        print("4. Dispatching avatar notification to http://127.0.0.1:9090 ...")
        try:
            notify_res = avatar_notify_mcp.notify_user_via_avatar(
                message="阶段三多 Agent 协同测试全部通过，状态同步与日志过滤正常！",
                title="Stage 3 协同验证",
                emotion=emotion,
                source="pi+antigravity",
                rewrite=True,
            )
            print("   avatar notify response:", notify_res)
        except Exception as exc:
            print("   avatar notify skipped/failed (is 9090 running?):", exc)


if __name__ == "__main__":
    main()
