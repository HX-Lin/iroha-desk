from __future__ import annotations

import json
import re
import shutil
import subprocess
import time

from mcp.server.mcpserver import MCPServer

mcp = MCPServer("iroha-tmux-runner")

ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
SIGNAL_RE = re.compile(
    r"(error|warn(?:ing)?|fail(?:ed|ure)?|panic|traceback|exception|assert|passed|failed)",
    re.IGNORECASE,
)


def filter_terminal_output(raw_text: str, max_tail_lines: int = 40) -> str:
    """Strip ANSI codes, extract error/warning/test summary lines, and cap tail lines."""
    cleaned = ANSI_RE.sub("", raw_text)
    lines = [line.rstrip() for line in cleaned.splitlines() if line.strip()]
    if not lines:
        return ""

    highlights: list[str] = []
    seen: set[str] = set()
    for line in lines:
        if SIGNAL_RE.search(line) and line not in seen:
            seen.add(line)
            highlights.append(line)

    tail = lines[-max(1, max_tail_lines) :]
    parts: list[str] = []
    if highlights:
        parts.append("[KEY LINES]")
        parts.extend(highlights[-25:])
    parts.append(f"[TAIL {len(tail)} LINES]")
    parts.extend(tail)
    return "\n".join(parts)


def _ensure_tmux() -> str | None:
    if not shutil.which("tmux"):
        return json.dumps(
            {
                "ok": False,
                "error": "tmux is not installed. Run ./scripts/install-arch-deps.sh or sudo pacman -S tmux.",
            },
            ensure_ascii=False,
        )
    return None


@mcp.tool()
def tmux_list_panes() -> str:
    """List active tmux sessions, windows, and panes."""
    err = _ensure_tmux()
    if err:
        return err
    proc = subprocess.run(
        ["tmux", "list-panes", "-a", "-F", "#{session_name}:#{window_index}.#{pane_index} #{pane_current_command} #{pane_current_path}"],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        return json.dumps({"ok": False, "error": proc.stderr.strip()}, ensure_ascii=False)
    panes = [line for line in proc.stdout.splitlines() if line.strip()]
    return json.dumps({"ok": True, "panes": panes}, ensure_ascii=False)


@mcp.tool()
def tmux_run_command(
    target: str,
    command: str,
    wait_seconds: float = 2.0,
    max_tail_lines: int = 40,
) -> str:
    """Send a command to a tmux pane and return filtered output."""
    err = _ensure_tmux()
    if err:
        return err
    send_proc = subprocess.run(
        ["tmux", "send-keys", "-t", target, command, "C-m"],
        capture_output=True,
        text=True,
    )
    if send_proc.returncode != 0:
        return json.dumps({"ok": False, "error": send_proc.stderr.strip()}, ensure_ascii=False)
    time.sleep(max(0.1, min(wait_seconds, 30.0)))
    return tmux_capture_filtered(target=target, lines=300, max_tail_lines=max_tail_lines)


@mcp.tool()
def tmux_capture_filtered(target: str, lines: int = 300, max_tail_lines: int = 40) -> str:
    """Capture recent lines from a tmux pane and filter errors/warnings/tail."""
    err = _ensure_tmux()
    if err:
        return err
    cap = subprocess.run(
        ["tmux", "capture-pane", "-p", "-t", target, "-S", f"-{max(20, lines)}"],
        capture_output=True,
        text=True,
    )
    if cap.returncode != 0:
        return json.dumps({"ok": False, "error": cap.stderr.strip()}, ensure_ascii=False)
    filtered = filter_terminal_output(cap.stdout, max_tail_lines=max_tail_lines)
    return json.dumps({"ok": True, "target": target, "output": filtered}, ensure_ascii=False)


@mcp.tool()
def shell_run_filtered(
    command: str,
    cwd: str = ".",
    timeout_seconds: float = 30.0,
    max_tail_lines: int = 40,
) -> str:
    """Run a shell command directly and return ANSI-stripped, error/tail-filtered output."""
    try:
        proc = subprocess.run(
            command,
            shell=True,
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=max(1.0, min(timeout_seconds, 300.0)),
        )
    except subprocess.TimeoutExpired as exc:
        raw = f"{exc.stdout or ''}\n{exc.stderr or ''}\nERROR: Command timed out after {timeout_seconds}s"
        return json.dumps(
            {
                "ok": False,
                "returncode": -1,
                "output": filter_terminal_output(raw, max_tail_lines=max_tail_lines),
            },
            ensure_ascii=False,
        )

    combined = "\n".join(part for part in (proc.stdout, proc.stderr) if part)
    return json.dumps(
        {
            "ok": proc.returncode == 0,
            "returncode": proc.returncode,
            "output": filter_terminal_output(combined, max_tail_lines=max_tail_lines),
        },
        ensure_ascii=False,
    )


def main() -> None:
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
