from __future__ import annotations

import asyncio
import json
import shutil
from collections.abc import Awaitable, Callable

from .wayland_toplevel import count_other_windows, list_toplevel_windows


def parse_lswt_output(raw: str, avatar_app_ids: tuple[str, ...]) -> int:
    """Return count of active toplevel windows excluding the avatar itself."""
    stripped = raw.strip()
    if not stripped:
        return 0

    if stripped.startswith("[") or stripped.startswith("{"):
        try:
            data = json.loads(stripped)
            items = data if isinstance(data, list) else data.get("toplevels", [])
            count = 0
            for item in items:
                app_id = str(item.get("app_id", "")).lower()
                title = str(item.get("title", "")).lower()
                if any(aid in app_id or aid in title for aid in avatar_app_ids):
                    continue
                count += 1
            return count
        except json.JSONDecodeError:
            pass

    count = 0
    for line in stripped.splitlines():
        low = line.lower().strip()
        if not low:
            continue
        if any(aid in low for aid in avatar_app_ids):
            continue
        count += 1
    return count


class WorkspaceWatcher:
    def __init__(
        self,
        avatar_app_ids: tuple[str, ...],
        poll_sec: float,
        on_change: Callable[[bool], Awaitable[None]],
    ) -> None:
        self.avatar_app_ids = avatar_app_ids
        self.poll_sec = poll_sec
        self.on_change = on_change
        self.manual_override: bool | None = None
        self.last_busy: bool = False
        self.backend: str = "none"
        self.last_windows: list[dict[str, str]] = []
        self.other_window_count: int = 0
        self._task: asyncio.Task[None] | None = None
        self._stop = asyncio.Event()

    async def probe_once(self) -> bool:
        if self.manual_override is not None:
            self.backend = "manual"
            self.other_window_count = 1 if self.manual_override else 0
            return self.manual_override

        windows = await asyncio.to_thread(list_toplevel_windows)
        if windows is not None:
            self.backend = "wayland-ext-toplevel"
            self.last_windows = windows
            self.other_window_count = count_other_windows(windows, self.avatar_app_ids)
            return self.other_window_count > 0

        if shutil.which("lswt"):
            proc = await asyncio.create_subprocess_exec(
                "lswt",
                "-j",
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.DEVNULL,
            )
            stdout, _ = await proc.communicate()
            if proc.returncode == 0:
                self.backend = "lswt"
                self.other_window_count = parse_lswt_output(
                    stdout.decode("utf-8", errors="replace"), self.avatar_app_ids
                )
                return self.other_window_count > 0

        self.backend = "none"
        self.other_window_count = 0
        return False

    async def set_manual_override(self, busy: bool | None) -> bool:
        self.manual_override = busy
        new_busy = await self.probe_once()
        if new_busy != self.last_busy:
            self.last_busy = new_busy
            await self.on_change(new_busy)
        return new_busy

    async def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                busy = await self.probe_once()
                if busy != self.last_busy:
                    self.last_busy = busy
                    await self.on_change(busy)
            except Exception:
                pass
            try:
                await asyncio.wait_for(self._stop.wait(), timeout=self.poll_sec)
            except asyncio.TimeoutError:
                pass

    def start(self) -> None:
        if self._task is None:
            self._stop.clear()
            self._task = asyncio.create_task(self._loop())

    async def stop(self) -> None:
        self._stop.set()
        if self._task is not None:
            await self._task
            self._task = None
