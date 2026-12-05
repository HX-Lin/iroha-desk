from __future__ import annotations

import fcntl
import json
import os
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from mcp.server.mcpserver import MCPServer

DEFAULT_DB = Path(__file__).resolve().parents[3] / ".iroha-agent-state.db"

mcp = MCPServer("iroha-agent-state")


def _db_path() -> Path:
    return Path(os.getenv("IROHA_STATE_DB", str(DEFAULT_DB)))


@contextmanager
def _locked_conn(db_path: Path | None = None) -> Iterator[sqlite3.Connection]:
    path = db_path or _db_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = path.with_suffix(path.suffix + ".lock")
    with open(lock_path, "a+", encoding="utf-8") as lock_file:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        conn = sqlite3.connect(str(path), timeout=5.0)
        try:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA busy_timeout=5000;")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS kv_state (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL,
                    agent TEXT NOT NULL,
                    updated_at REAL NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS tasks (
                    task_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    status TEXT NOT NULL,
                    owner TEXT NOT NULL,
                    notes TEXT NOT NULL,
                    updated_at REAL NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    agent TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    summary TEXT NOT NULL,
                    created_at REAL NOT NULL
                )
                """
            )
            conn.commit()
            yield conn
            conn.commit()
        finally:
            conn.close()
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


@mcp.tool()
def state_get(key: str) -> str:
    """Get a shared state value by key."""
    with _locked_conn() as conn:
        row = conn.execute(
            "SELECT value, agent, updated_at FROM kv_state WHERE key = ?", (key,)
        ).fetchone()
    if row is None:
        return json.dumps({"found": False, "key": key}, ensure_ascii=False)
    return json.dumps(
        {"found": True, "key": key, "value": row[0], "agent": row[1], "updated_at": row[2]},
        ensure_ascii=False,
    )


@mcp.tool()
def state_set(key: str, value: str, agent: str = "unknown") -> str:
    """Set a shared state key/value atomically under exclusive file lock."""
    now = time.time()
    with _locked_conn() as conn:
        conn.execute(
            """
            INSERT INTO kv_state (key, value, agent, updated_at)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(key) DO UPDATE SET
                value = excluded.value,
                agent = excluded.agent,
                updated_at = excluded.updated_at
            """,
            (key, value, agent, now),
        )
    return json.dumps({"ok": True, "key": key, "agent": agent, "updated_at": now}, ensure_ascii=False)


@mcp.tool()
def task_upsert(
    task_id: str,
    title: str,
    status: str = "pending",
    owner: str = "unassigned",
    notes: str = "",
) -> str:
    """Create or update a shared task record."""
    now = time.time()
    with _locked_conn() as conn:
        conn.execute(
            """
            INSERT INTO tasks (task_id, title, status, owner, notes, updated_at)
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(task_id) DO UPDATE SET
                title = excluded.title,
                status = excluded.status,
                owner = excluded.owner,
                notes = excluded.notes,
                updated_at = excluded.updated_at
            """,
            (task_id, title, status, owner, notes, now),
        )
    return json.dumps({"ok": True, "task_id": task_id, "status": status}, ensure_ascii=False)


@mcp.tool()
def task_list(status: str = "") -> str:
    """List shared tasks, optionally filtered by status."""
    with _locked_conn() as conn:
        if status.strip():
            rows = conn.execute(
                "SELECT task_id, title, status, owner, notes, updated_at FROM tasks WHERE status = ? ORDER BY updated_at DESC",
                (status.strip(),),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT task_id, title, status, owner, notes, updated_at FROM tasks ORDER BY updated_at DESC"
            ).fetchall()
    items = [
        {
            "task_id": r[0],
            "title": r[1],
            "status": r[2],
            "owner": r[3],
            "notes": r[4],
            "updated_at": r[5],
        }
        for r in rows
    ]
    return json.dumps({"tasks": items}, ensure_ascii=False)


@mcp.tool()
def event_append(agent: str, kind: str, summary: str) -> str:
    """Append an entry to the shared agent event log."""
    now = time.time()
    with _locked_conn() as conn:
        cur = conn.execute(
            "INSERT INTO events (agent, kind, summary, created_at) VALUES (?, ?, ?, ?)",
            (agent, kind, summary, now),
        )
        event_id = cur.lastrowid
    return json.dumps({"ok": True, "id": event_id, "created_at": now}, ensure_ascii=False)


@mcp.tool()
def event_tail(limit: int = 20) -> str:
    """Read the most recent shared agent events."""
    capped = max(1, min(limit, 100))
    with _locked_conn() as conn:
        rows = conn.execute(
            "SELECT id, agent, kind, summary, created_at FROM events ORDER BY id DESC LIMIT ?",
            (capped,),
        ).fetchall()
    items = [
        {"id": r[0], "agent": r[1], "kind": r[2], "summary": r[3], "created_at": r[4]}
        for r in reversed(rows)
    ]
    return json.dumps({"events": items}, ensure_ascii=False)


@mcp.tool()
def state_export_markdown(output_path: str = "") -> str:
    """Export current tasks, state keys, and recent events to Markdown."""
    with _locked_conn() as conn:
        kv_rows = conn.execute("SELECT key, value, agent FROM kv_state ORDER BY key").fetchall()
        task_rows = conn.execute(
            "SELECT task_id, title, status, owner, notes FROM tasks ORDER BY updated_at DESC"
        ).fetchall()
        evt_rows = conn.execute(
            "SELECT id, agent, kind, summary FROM events ORDER BY id DESC LIMIT 15"
        ).fetchall()

    lines = ["# Agent Shared State", "", "## Tasks"]
    for t in task_rows:
        lines.append(f"- [{t[2]}] `{t[0]}` ({t[3]}): {t[1]} — {t[4]}")
    lines.extend(["", "## Key-Value State"])
    for k in kv_rows:
        lines.append(f"- `{k[0]}` = `{k[1]}` (by {k[2]})")
    lines.extend(["", "## Recent Events"])
    for e in reversed(evt_rows):
        lines.append(f"- #{e[0]} [{e[1]}/{e[2]}] {e[3]}")
    md = "\n".join(lines) + "\n"
    if output_path.strip():
        target = Path(output_path.strip())
        target.write_text(md, encoding="utf-8")
    return md


def main() -> None:
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
