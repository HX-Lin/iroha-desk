from __future__ import annotations

import json
import struct
import threading
from pathlib import Path

from iroha_mcp import (
    agent_state_mcp,
    avatar_notify_mcp,
    desktop_click_mcp,
    tmux_runner_mcp,
    wayland_virtual_input,
)


def test_agent_state_concurrent_writes(tmp_path: Path, monkeypatch) -> None:
    db_file = tmp_path / "state.db"
    monkeypatch.setenv("IROHA_STATE_DB", str(db_file))

    errors: list[Exception] = []

    def worker(idx: int) -> None:
        try:
            agent_state_mcp.state_set(f"k{idx}", f"v{idx}", agent=f"worker-{idx}")
            agent_state_mcp.task_upsert(f"t{idx}", f"Task {idx}", status="done", owner=f"worker-{idx}")
            agent_state_mcp.event_append(f"worker-{idx}", "test", f"event {idx}")
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(12)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors
    tasks = json.loads(agent_state_mcp.task_list())["tasks"]
    assert len(tasks) == 12
    events = json.loads(agent_state_mcp.event_tail(limit=20))["events"]
    assert len(events) == 12


def test_tmux_filter_terminal_output() -> None:
    raw = "\x1b[32mcompiling...\x1b[0m\nline 1\n\x1b[31merror: build failed\x1b[0m\nwarning: unused var\n2 passed, 1 failed\n"
    out = tmux_runner_mcp.filter_terminal_output(raw, max_tail_lines=3)
    assert "\x1b[" not in out
    assert "[KEY LINES]" in out
    assert "error: build failed" in out
    assert "warning: unused var" in out
    assert "[TAIL 3 LINES]" in out


def test_desktop_coords_and_safety_guardrails(tmp_path: Path, monkeypatch) -> None:
    assert desktop_click_mcp.parse_normalized_coords('{"x": 500, "y": 250}') == (0.5, 0.25)
    assert desktop_click_mcp.parse_normalized_coords("1200, -5") == (1.0, 0.0)
    assert desktop_click_mcp.parse_normalized_coords("no numbers") is None

    stop_file = tmp_path / "stop.flag"
    monkeypatch.setenv("IROHA_EMERGENCY_STOP_FILE", str(stop_file))

    ok, msg = desktop_click_mcp.check_safety("rm -rf /tmp/foo", confirmed=False)
    assert not ok
    assert "Blocked high-risk" in msg

    ok_confirmed, _ = desktop_click_mcp.check_safety("rm -rf /tmp/foo", confirmed=True)
    assert ok_confirmed

    stop_file.write_text("STOP", encoding="utf-8")
    ok_stopped, msg_stopped = desktop_click_mcp.check_safety("echo hello", confirmed=True)
    assert not ok_stopped
    assert "Emergency stop active" in msg_stopped


def test_avatar_notify_payload_builder() -> None:
    payload = avatar_notify_mcp.build_notify_payload("测试完成", title="CI", emotion="happy")
    assert payload == {
        "title": "CI",
        "message": "测试完成",
        "emotion": "happy",
        "source": "agent",
        "rewrite": True,
        "speak": True,
        "desktop_notify": True,
    }


def test_shell_run_filtered_and_virtual_pointer_packets() -> None:
    res = json.loads(tmux_runner_mcp.shell_run_filtered("echo hello_iroha"))
    assert res["ok"] is True
    assert "hello_iroha" in res["output"]

    motion = wayland_virtual_input.build_motion_absolute_msg(5, 123, 0.5, 0.25, extent=10000)
    oid, sop, t, x, y, ex, ey = struct.unpack("<IIIIIII", motion)
    assert oid == 5
    assert (sop & 0xFFFF) == 1
    assert (x, y, ex, ey) == (5000, 2500, 10000, 10000)

    btn = wayland_virtual_input.build_button_msg(5, 124, "left", True)
    oid_b, sop_b, tb, code, state = struct.unpack("<IIIII", btn)
    assert (oid_b, sop_b & 0xFFFF, code, state) == (5, 2, 0x110, 1)

    frame = wayland_virtual_input.build_frame_msg(5)
    assert struct.unpack("<II", frame) == (5, (8 << 16) | 4)
