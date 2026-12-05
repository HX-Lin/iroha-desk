from __future__ import annotations

import os
import socket
import struct
import time
from collections.abc import Iterator
from pathlib import Path

BTN_CODES = {
    "left": 0x110,
    "right": 0x111,
    "middle": 0x112,
}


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


def _find_virtual_pointer_global(sock: socket.socket) -> int | None:
    sock.sendall(wl_msg(1, 1, struct.pack("<I", 2)) + wl_msg(1, 0, struct.pack("<I", 3)))
    reg_buf = _recv_until_sync(sock, 3)
    for oid, op, payload in parse_wayland_messages(reg_buf):
        if oid == 2 and op == 0 and len(payload) >= 8:
            name, slen = struct.unpack_from("<II", payload, 0)
            iface = payload[8 : 8 + max(0, slen - 1)].decode("utf-8", errors="replace")
            if iface == "zwlr_virtual_pointer_manager_v1":
                return name
    return None


def is_virtual_pointer_available(timeout_sec: float = 0.25) -> bool:
    sock_path = _wayland_socket_path()
    if sock_path is None:
        return False
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
            sock.settimeout(timeout_sec)
            sock.connect(str(sock_path))
            return _find_virtual_pointer_global(sock) is not None
    except OSError:
        return False


def build_motion_absolute_msg(
    pointer_id: int,
    time_ms: int,
    x_norm: float,
    y_norm: float,
    extent: int = 10000,
) -> bytes:
    """zwlr_virtual_pointer_v1.motion_absolute(op=1): time, x, y, x_extent, y_extent."""
    x_int = max(0, min(extent, int(round(x_norm * extent))))
    y_int = max(0, min(extent, int(round(y_norm * extent))))
    return wl_msg(pointer_id, 1, struct.pack("<IIIII", time_ms & 0xFFFFFFFF, x_int, y_int, extent, extent))


def build_button_msg(pointer_id: int, time_ms: int, button: str, pressed: bool) -> bytes:
    """zwlr_virtual_pointer_v1.button(op=2): time, button, state (0=released, 1=pressed)."""
    code = BTN_CODES.get(button, BTN_CODES["left"])
    state = 1 if pressed else 0
    return wl_msg(pointer_id, 2, struct.pack("<III", time_ms & 0xFFFFFFFF, code, state))


def build_frame_msg(pointer_id: int) -> bytes:
    """zwlr_virtual_pointer_v1.frame(op=4)."""
    return wl_msg(pointer_id, 4)


def virtual_pointer_click(
    x_norm: float,
    y_norm: float,
    button: str = "left",
    double: bool = False,
    timeout_sec: float = 0.5,
) -> dict:
    sock_path = _wayland_socket_path()
    if sock_path is None:
        return {"ok": False, "error": "Wayland socket unavailable"}

    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
        sock.settimeout(timeout_sec)
        sock.connect(str(sock_path))

        vp_global = _find_virtual_pointer_global(sock)
        if vp_global is None:
            return {"ok": False, "error": "zwlr_virtual_pointer_manager_v1 not advertised"}

        mgr_id = 4
        ptr_id = 5
        bind_payload = (
            struct.pack("<I", vp_global)
            + wl_str("zwlr_virtual_pointer_manager_v1")
            + struct.pack("<II", 1, mgr_id)
        )
        # create_virtual_pointer(seat=0, id=ptr_id) -> op=0
        create_payload = struct.pack("<II", 0, ptr_id)
        sock.sendall(wl_msg(2, 0, bind_payload) + wl_msg(mgr_id, 0, create_payload))

        t0 = int(time.monotonic() * 1000)
        sock.sendall(build_motion_absolute_msg(ptr_id, t0, x_norm, y_norm) + build_frame_msg(ptr_id))

        clicks = 2 if double else 1
        for i in range(clicks):
            t_down = int(time.monotonic() * 1000)
            sock.sendall(build_button_msg(ptr_id, t_down, button, True) + build_frame_msg(ptr_id))
            time.sleep(0.03)
            t_up = int(time.monotonic() * 1000)
            sock.sendall(build_button_msg(ptr_id, t_up, button, False) + build_frame_msg(ptr_id))
            if i + 1 < clicks:
                time.sleep(0.05)

        # destroy pointer (op=5) + destroy manager (op=1) + sync (id=6)
        sock.sendall(wl_msg(ptr_id, 5) + wl_msg(mgr_id, 1) + wl_msg(1, 0, struct.pack("<I", 6)))
        _recv_until_sync(sock, 6)

    return {
        "ok": True,
        "backend": "wayland-virtual-pointer",
        "x_norm": round(x_norm, 4),
        "y_norm": round(y_norm, 4),
        "button": button,
        "double": double,
    }
