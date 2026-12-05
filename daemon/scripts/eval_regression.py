#!/usr/bin/env python3
"""Phase 3 Regression Gate & DPO Trajectory Exporter for LFM3-VL-2B."""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

import httpx

ROOT_DAEMON = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DAEMON / "src"))

from iroha_daemon.memory import MemoryStore  # noqa: E402


def run_regression(daemon_url: str) -> int:
    today = dt.datetime.now().astimezone()
    cases = [
        {
            "name": "exact_math_tool",
            "message": "请精确计算 123456 * 789123 等于多少？",
            "expect_any": ["97421969088", "97,421,969,088"],
            "expect_tools": ["python_eval"],
        },
        {
            "name": "realtime_date",
            "message": "今天是几月几号？只回答日期即可。",
            "expect_any": [f"{today.month}月{today.day}日", f"{today.month}月{today.day}号", today.strftime("%Y-%m-%d")],
            "expect_tools": [],
        },
        {
            "name": "system_status_tool",
            "message": "帮我看看当前电脑的 GPU 显存和内存状态。",
            "expect_any": ["MB", "MiB", "GB", "GPU", "显存", "内存"],
            "expect_tools": ["get_system_status"],
        },
    ]

    passed = 0
    with httpx.Client(timeout=95.0) as client:
        for c in cases:
            resp = client.post(
                f"{daemon_url.rstrip('/')}/chat",
                json={"message": c["message"], "speak": False, "clear_history": True},
            )
            resp.raise_for_status()
            data = resp.json()
            reply = str(data.get("reply") or "")
            tools = list(data.get("tools_used") or [])
            ok_text = any(exp in reply for exp in c["expect_any"])
            ok_tool = all(t in tools for t in c["expect_tools"])
            ok = ok_text and ok_tool and ("<think>" not in reply)
            passed += int(ok)
            status = "PASS" if ok else "FAIL"
            print(f"[{status}] {c['name']}: tools={tools} reply={reply[:120]!r}")

    print(f"Regression summary: {passed}/{len(cases)} passed")
    return 0 if passed == len(cases) else 1


def main() -> int:
    ap = argparse.ArgumentParser(description="Iroha LFM3-VL-2B Regression Gate & DPO Exporter")
    ap.add_argument("--daemon-url", default="http://127.0.0.1:9090")
    ap.add_argument("--db", default=str(ROOT_DAEMON / "data" / "iroha_memory.db"))
    ap.add_argument("--export-dpo", default="")
    args = ap.parse_args()

    if args.export_dpo:
        store = MemoryStore(Path(args.db))
        n = store.export_dpo_jsonl(Path(args.export_dpo))
        print(f"Exported {n} DPO pairs -> {args.export_dpo}")
        return 0

    return run_regression(args.daemon_url)


if __name__ == "__main__":
    raise SystemExit(main())
