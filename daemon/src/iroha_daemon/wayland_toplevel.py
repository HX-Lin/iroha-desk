from __future__ import annotations

import os
import socket
import struct
from collections.abc import Iterator
from pathlib import Path


def wl_msg(obj_id: int, op: int, payload: bytes = b"") -> bytes:
    size = 8 + len(payload)
    return struct.pack("<II", obj_id, (size << 16) | op) + payload


def wl_str(text: str) -> bytes:
    raw = text.encode("utf-8") + b"\x00"
    pad = (-len(raw)) & 3
    return struct.pack("<I", len(raw)) + raw + (b"\x00" * pad)


def parse_wayland_messages(buf: bytes) -> Iterator[tuple[int, int, bytes]]:
    offset = 0
    total = len(buf)
    while offset + 8 <= total:
        obj_id, size_op = struct.unpack_from("<II", buf, offset)
        size = size_op >> 16
        op = size_op & 0xFFFF
        if size < 8 or offset + size > total:
            break
        yield obj_id, op, buf[offset + 8 : offset + size]
        offset += size


def _wayland_socket_path() -> Path | None:
    runtime_dir = os.getenv("XDG_RUNTIME_DIR", "")
    display = os.getenv("WAYLAND_DISPLAY", "")
    if not runtime_dir or not display:
        return None
    p = Path(runtime_dir) / display
    return p if p.exists() else None


def _recv_until_sync(sock: socket.socket, sync_id: int) -> bytes:
    chunks: list[bytes] = []
    while True:
        try:
            data = sock.recv(65536)
        except socket.timeout:
            break
        if not data:
            break
        chunks.append(data)
        buf = b"".join(chunks)
        for oid, op, _ in parse_wayland_messages(buf):
            if oid == sync_id and op == 0:
                return buf
    return b"".join(chunks)


def list_toplevel_windows(timeout_sec: float = 0.25) -> list[dict[str, str]] | None:
    """Query active toplevel windows via ext_foreign_toplevel_list_v1.

    Returns None if Wayland socket or ext_foreign_toplevel_list_v1 is unavailable.
    """
    sock_path = _wayland_socket_path()
    if sock_path is None:
        return None

    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
            sock.settimeout(timeout_sec)
            sock.connect(str(sock_path))

            # wl_display(1).get_registry(op=1, new_id=2) + sync(op=0, new_id=3)
            sock.sendall(wl_msg(1, 1, struct.pack("<I", 2)) + wl_msg(1, 0, struct.pack("<I", 3)))
            reg_buf = _recv_until_sync(sock, 3)

            tl_global_name: int | None = None
            for oid, op, payload in parse_wayland_messages(reg_buf):
                if oid == 2 and op == 0 and len(payload) >= 8:
                    name, slen = struct.unpack_from("<II", payload, 0)
                    iface = payload[8 : 8 + max(0, slen - 1)].decode("utf-8", errors="replace")
                    if iface == "ext_foreign_toplevel_list_v1":
                        tl_global_name = name
                        break

            if tl_global_name is None:
                return None

            # wl_registry(2).bind(op=0, name, iface, version=1, new_id=4) + sync(op=0, new_id=5)
            bind_payload = (
                struct.pack("<I", tl_global_name)
                + wl_str("ext_foreign_toplevel_list_v1")
                + struct.pack("<II", 1, 4)
            )
            sock.sendall(wl_msg(2, 0, bind_payload) + wl_msg(1, 0, struct.pack("<I", 5)))
            tl_buf = _recv_until_sync(sock, 5)

            handles: dict[int, dict[str, str]] = {}
            for oid, op, payload in parse_wayland_messages(tl_buf):
                if oid == 4 and op == 0 and len(payload) >= 4:
                    hid = struct.unpack_from("<I", payload, 0)[0]
                    handles[hid] = {"app_id": "", "title": ""}
                elif oid in handles:
                    if op == 2 and len(payload) >= 4:
                        slen = struct.unpack_from("<I", payload, 0)[0]
                        handles[oid]["title"] = payload[4 : 4 + max(0, slen - 1)].decode(
                            "utf-8", errors="replace"
                        )
                    elif op == 3 and len(payload) >= 4:
                        slen = struct.unpack_from("<I", payload, 0)[0]
                        handles[oid]["app_id"] = payload[4 : 4 + max(0, slen - 1)].decode(
                            "utf-8", errors="replace"
                        )
                    elif op == 0:
                        handles.pop(oid, None)
            return list(handles.values())
    except OSError:
        return None


def count_other_windows(windows: list[dict[str, str]], avatar_app_ids: tuple[str, ...]) -> int:
    count = 0
    for win in windows:
        app_id = win.get("app_id", "").lower()
        title = win.get("title", "").lower()
        if any(aid in app_id or aid in title for aid in avatar_app_ids):
            continue
        count += 1
    return count
