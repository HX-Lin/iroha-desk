#!/usr/bin/env python3
"""Zero-copy Wayland socket proxy converting Godot's xdg_toplevel into Denial's
zwlr_layer_surface_v1 + denial_pet_v1 (pure cutout, non-tiled, draggable desktop pet).
"""
from __future__ import annotations

import array
import json
import os
import selectors
import signal
import socket
import struct
import subprocess
import sys
from pathlib import Path


def wl_msg(obj_id: int, op: int, payload: bytes = b"") -> bytes:
    size = 8 + len(payload)
    return struct.pack("<II", obj_id, (size << 16) | op) + payload


def wl_str(text: str) -> bytes:
    raw = text.encode("utf-8") + b"\x00"
    pad = (-len(raw)) & 3
    return struct.pack("<I", len(raw)) + raw + (b"\x00" * pad)


def read_wl_str(payload: bytes, offset: int = 0) -> tuple[str, int]:
    (slen,) = struct.unpack_from("<I", payload, offset)
    text = payload[offset + 4 : offset + 4 + max(0, slen - 1)].decode("utf-8", errors="replace")
    next_off = offset + 4 + ((slen + 3) & ~3)
    return text, next_off


def split_wl_packets(buf: bytes) -> tuple[list[tuple[int, int, bytes]], bytes]:
    packets: list[tuple[int, int, bytes]] = []
    offset = 0
    total = len(buf)
    while offset + 8 <= total:
        obj_id, size_op = struct.unpack_from("<II", buf, offset)
        size = size_op >> 16
        op = size_op & 0xFFFF
        if size < 8:
            break
        if offset + size > total:
            break
        packets.append((obj_id, op, buf[offset + 8 : offset + size]))
        offset += size
    return packets, buf[offset:]


SUPPRESSED_GLOBALS = {
    "zxdg_exporter_v1",
    "zxdg_exporter_v2",
    "zxdg_importer_v1",
    "zxdg_importer_v2",
    "xdg_toplevel_icon_manager_v1",
    "xdg_toplevel_drag_manager_v1",
}


class WaylandPetTranslator:
    """Translates xdg_wm_base/xdg_toplevel/zxdg_decoration into zwlr_layer_shell_v1 + denial_pet_v1."""

    def __init__(
        self,
        width: int = 440,
        height: int = 580,
        anchor: int = 10,  # BOTTOM (2) | RIGHT (8)
        margin: tuple[int, int, int, int] = (0, 12, 0, 0),
        namespace: str = "iroha-pet",
        debug: bool = False,
    ) -> None:
        self.width = width
        self.height = height
        self.anchor = anchor
        self.margin = margin
        self.namespace = namespace
        self.debug = debug

        self.registry_ids: set[int] = set()
        self.compositor_ids: set[int] = set()
        self.surface_ids: set[int] = set()
        self.main_surface_id: int | None = None
        self.input_region_id: int | None = None
        self.pending_input_rects: list[tuple[int, int, int, int]] | None = None

        # Global names & versions advertised by Denial
        self.globals: dict[str, tuple[int, int]] = {}

        # Client-bound IDs
        self.wm_ids: set[int] = set()  # client bound xdg_wm_base -> zwlr_layer_shell_v1
        self.pet_mgr_ids: set[int] = set()  # client bound zxdg_decoration_manager -> denial_pet_manager_v1
        self.dummy_deco_mgr_ids: set[int] = set()  # fallback when denial_pet_manager_v1 is absent

        # Object mappings
        self.xdg_surf_to_wl_surf: dict[int, int] = {}
        self.layer_to_toplevel: dict[int, int] = {}
        self.toplevel_to_layer: dict[int, int] = {}
        self.pet_ids: set[int] = set()
        self.deco_ids: set[int] = set()
        self.synthetic_sync_ids: set[int] = set()
        self.pending_configures: dict[int, list[tuple[int, int, int]]] = {}

    def _dbg(self, msg: str) -> None:
        if self.debug:
            print(f"[wayland_pet_proxy] {msg}", file=sys.stderr, flush=True)

    def process_client_packet(self, oid: int, op: int, payload: bytes) -> tuple[bytes, bytes]:
        """Return (bytes_to_server, immediate_bytes_back_to_client)."""
        # wl_display(1).get_registry(new_id) -> op 1
        if oid == 1 and op == 1 and len(payload) >= 4:
            rid = struct.unpack_from("<I", payload, 0)[0]
            self.registry_ids.add(rid)
            return wl_msg(oid, op, payload), b""

        # wl_registry.bind(name, iface, ver, new_id) -> op 0
        if oid in self.registry_ids and op == 0 and len(payload) >= 12:
            (name,) = struct.unpack_from("<I", payload, 0)
            iface, off = read_wl_str(payload, 4)
            ver, new_id = struct.unpack_from("<II", payload, off)

            if iface == "wl_compositor":
                self.compositor_ids.add(new_id)
                return wl_msg(oid, op, payload), b""

            if iface == "xdg_wm_base" and "zwlr_layer_shell_v1" in self.globals:
                ls_name, ls_ver = self.globals["zwlr_layer_shell_v1"]
                self.wm_ids.add(new_id)
                bind_ver = min(ls_ver, 4)
                self._dbg(f"bound xdg_wm_base({new_id}) -> zwlr_layer_shell_v1 via reg({oid})")
                out = struct.pack("<I", ls_name) + wl_str("zwlr_layer_shell_v1") + struct.pack("<II", bind_ver, new_id)
                return wl_msg(oid, 0, out), b""

            if iface == "zxdg_decoration_manager_v1":
                if "denial_pet_manager_v1" in self.globals:
                    pm_name, pm_ver = self.globals["denial_pet_manager_v1"]
                    self.pet_mgr_ids.add(new_id)
                    bind_ver = min(pm_ver, 3)
                    self._dbg(f"bound zxdg_decoration_manager_v1({new_id}) -> denial_pet_manager_v1 via reg({oid})")
                    out = struct.pack("<I", pm_name) + wl_str("denial_pet_manager_v1") + struct.pack("<II", bind_ver, new_id)
                    return wl_msg(oid, 0, out), b""
                self.dummy_deco_mgr_ids.add(new_id)
                self.synthetic_sync_ids.add(new_id)
                return wl_msg(1, 0, struct.pack("<I", new_id)), b""

            return wl_msg(oid, op, payload), b""

        # wl_compositor.create_surface(id) -> op 0
        if oid in self.compositor_ids and op == 0 and len(payload) >= 4:
            (surf_id,) = struct.unpack_from("<I", payload, 0)
            self.surface_ids.add(surf_id)
            return wl_msg(oid, op, payload), b""

        # wl_surface.set_opaque_region(region) -> op 4: force NULL(0) for pure cutout alpha
        if oid in self.surface_ids and op == 4:
            return wl_msg(oid, 4, struct.pack("<I", 0)), b""

        # xdg_wm_base -> zwlr_layer_shell_v1
        if oid in self.wm_ids:
            if op == 0:  # destroy -> layer_shell.destroy (op 1)
                self.wm_ids.discard(oid)
                return wl_msg(oid, 1), b""
            if op == 1 and len(payload) >= 4:  # create_positioner(id)
                (pos_id,) = struct.unpack_from("<I", payload, 0)
                self.synthetic_sync_ids.add(pos_id)
                return wl_msg(1, 0, struct.pack("<I", pos_id)), b""
            if op == 2 and len(payload) >= 8:  # get_xdg_surface(id, surface)
                xs_id, surf_id = struct.unpack_from("<II", payload, 0)
                self.xdg_surf_to_wl_surf[xs_id] = surf_id
                self.surface_ids.add(surf_id)
                self.main_surface_id = surf_id
                self._dbg(f"get_layer_surface({xs_id}) for wl_surface({surf_id})")
                ls_payload = (
                    struct.pack("<IIII", xs_id, surf_id, 0, 2)  # output=0, layer=TOP(2)
                    + wl_str(self.namespace)
                )
                mt, mr, mb, ml = self.margin
                init_msgs = (
                    wl_msg(oid, 0, ls_payload)
                    + wl_msg(xs_id, 0, struct.pack("<II", self.width, self.height))  # set_size
                    + wl_msg(xs_id, 1, struct.pack("<I", self.anchor))  # set_anchor
                    + wl_msg(xs_id, 2, struct.pack("<i", 0))  # set_exclusive_zone
                    + wl_msg(xs_id, 3, struct.pack("<iiii", mt, mr, mb, ml))  # set_margin
                    + wl_msg(xs_id, 4, struct.pack("<I", 2))  # set_keyboard_interactivity(ON_DEMAND)
                    + wl_msg(surf_id, 4, struct.pack("<I", 0))  # force NULL opaque_region
                )
                return init_msgs, b""
            # pong (op 3) -> swallow
            return b"", b""

        # xdg_surface -> zwlr_layer_surface_v1
        if oid in self.xdg_surf_to_wl_surf:
            if op == 0:  # destroy -> layer_surface.destroy (op 7)
                self.xdg_surf_to_wl_surf.pop(oid, None)
                tl_id = self.layer_to_toplevel.pop(oid, None)
                if tl_id is not None:
                    self.toplevel_to_layer.pop(tl_id, None)
                return wl_msg(oid, 7), b""
            if op == 1 and len(payload) >= 4:  # get_toplevel(id)
                (tl_id,) = struct.unpack_from("<I", payload, 0)
                self.layer_to_toplevel[oid] = tl_id
                self.toplevel_to_layer[tl_id] = oid
                surf_id = self.xdg_surf_to_wl_surf[oid]

                pet_mgr_id = next(iter(self.pet_mgr_ids), None)
                if pet_mgr_id is not None:
                    self.pet_ids.add(tl_id)
                    self._dbg(f"created denial_pet_v1({tl_id}) via mgr({pet_mgr_id}) for surface({surf_id})")
                    to_server = (
                        wl_msg(pet_mgr_id, 0, struct.pack("<II", tl_id, surf_id))  # get_pet
                        + wl_msg(tl_id, 2, struct.pack("<I", 255))  # set_holds(all edges/corners)
                        + wl_msg(tl_id, 3, struct.pack("<I", 0))  # set_stacking(above)
                    )
                else:
                    self.synthetic_sync_ids.add(tl_id)
                    to_server = wl_msg(1, 0, struct.pack("<I", tl_id))

                to_client = b""
                for serial, w, h in self.pending_configures.pop(oid, []):
                    to_client += self._emit_xdg_configure(oid, tl_id, serial, w, h)
                return to_server, to_client
            if op == 4 and len(payload) >= 4:  # ack_configure(serial) -> layer_surface.ack_configure (op 6)
                return wl_msg(oid, 6, payload[:4]), b""
            # set_window_geometry (op 3) -> swallow
            return b"", b""

        # xdg_toplevel -> denial_pet_v1 (or swallowed)
        if oid in self.toplevel_to_layer:
            if oid in self.pet_ids:
                if op == 0:  # destroy -> pet.destroy (op 0)
                    self.pet_ids.discard(oid)
                    return wl_msg(oid, 0), b""
                if op == 5 and len(payload) >= 8:  # move(seat, serial) -> pet.move (op 4)
                    return wl_msg(oid, 4, payload[:8]), b""
            return b"", b""

        # zxdg_decoration_manager_v1 -> denial_pet_manager_v1 / synthetic decoration configure
        if oid in self.pet_mgr_ids or oid in self.dummy_deco_mgr_ids:
            if op == 0:  # destroy
                if oid in self.pet_mgr_ids:
                    self.pet_mgr_ids.discard(oid)
                    return wl_msg(oid, 1), b""  # denial_pet_manager_v1.destroy is op 1
                self.dummy_deco_mgr_ids.discard(oid)
                return b"", wl_msg(1, 1, struct.pack("<I", oid))
            if op == 1 and len(payload) >= 8:  # get_toplevel_decoration(id, toplevel)
                dec_id, _ = struct.unpack_from("<II", payload, 0)
                comp_id = next(iter(self.compositor_ids), None)
                if comp_id is not None and self.input_region_id is None:
                    self.input_region_id = dec_id
                    self._dbg(f"allocated wl_region({dec_id}) via wl_compositor({comp_id})")
                    to_server = wl_msg(comp_id, 1, struct.pack("<I", dec_id))
                    if self.pending_input_rects is not None:
                        to_server += self.build_input_region_update(self.pending_input_rects)
                    return to_server, wl_msg(dec_id, 0, struct.pack("<I", 2))
                self.deco_ids.add(dec_id)
                self.synthetic_sync_ids.add(dec_id)
                # Keep server object-ID table contiguous via wl_display.sync, reply SERVER_SIDE(2)
                return wl_msg(1, 0, struct.pack("<I", dec_id)), wl_msg(dec_id, 0, struct.pack("<I", 2))
            return b"", b""

        if self.input_region_id is not None and oid == self.input_region_id:
            if op == 0:  # destroy -> wl_region.destroy (op 0)
                self.input_region_id = None
                return wl_msg(oid, 0), b""
            return b"", b""

        if oid in self.deco_ids:
            if op == 0:  # destroy
                self.deco_ids.discard(oid)
                return b"", wl_msg(1, 1, struct.pack("<I", oid))
            return b"", b""

        return wl_msg(oid, op, payload), b""

    def build_input_region_update(self, rects: list[tuple[int, int, int, int]]) -> bytes:
        """Build wl_region clear + add rects + wl_surface.set_input_region packets."""
        if self.input_region_id is None or self.main_surface_id is None:
            self.pending_input_rects = list(rects)
            return b""
        self.pending_input_rects = None
        out = bytearray()
        # wl_region.subtract(-10000, -10000, 30000, 30000) -> op 2
        out.extend(wl_msg(self.input_region_id, 2, struct.pack("<iiii", -10000, -10000, 30000, 30000)))
        applied = 0
        for x, y, w, h in rects:
            if w > 0 and h > 0:
                out.extend(wl_msg(self.input_region_id, 1, struct.pack("<iiii", int(x), int(y), int(w), int(h))))
                applied += 1
        # wl_surface.set_input_region(region) -> op 5
        out.extend(wl_msg(self.main_surface_id, 5, struct.pack("<I", self.input_region_id)))
        self._dbg(f"applied input_region ({applied} rects) to wl_surface({self.main_surface_id})")
        return bytes(out)

    def _emit_xdg_configure(self, xs_id: int, tl_id: int, serial: int, w: int, h: int) -> bytes:
        cw = w if w > 0 else self.width
        ch = h if h > 0 else self.height
        # xdg_toplevel.configure(width, height, states=[]) -> op 0
        tl_cfg = wl_msg(tl_id, 0, struct.pack("<iiI", cw, ch, 0))
        # xdg_surface.configure(serial) -> op 0
        xs_cfg = wl_msg(xs_id, 0, struct.pack("<I", serial))
        return tl_cfg + xs_cfg

    def process_server_packet(self, oid: int, op: int, payload: bytes) -> bytes:
        """Return bytes_to_client."""
        # wl_display(1).error(object_id, code, message) -> op 0
        if oid == 1 and op == 0 and len(payload) >= 12:
            err_oid, code = struct.unpack_from("<II", payload, 0)
            msg, _ = read_wl_str(payload, 8)
            print(f"[wayland_pet_proxy] Wayland server error oid={err_oid} code={code}: {msg}", file=sys.stderr)
            return wl_msg(oid, op, payload)

        # wl_display(1).delete_id(id) -> op 1
        if oid == 1 and op == 1 and len(payload) >= 4:
            (del_id,) = struct.unpack_from("<I", payload, 0)
            if del_id in self.synthetic_sync_ids:
                self.synthetic_sync_ids.discard(del_id)
                return b""
            return wl_msg(oid, op, payload)

        # wl_callback(sid).done -> op 0 for synthetic syncs
        if oid in self.synthetic_sync_ids and op == 0:
            return b""

        # wl_registry.global(name, interface, version) -> op 0
        if oid in self.registry_ids and op == 0 and len(payload) >= 12:
            (name,) = struct.unpack_from("<I", payload, 0)
            iface, off = read_wl_str(payload, 4)
            (ver,) = struct.unpack_from("<I", payload, off)
            self.globals[iface] = (name, ver)
            if iface in SUPPRESSED_GLOBALS:
                return b""
            return wl_msg(oid, op, payload)

        # zwlr_layer_surface_v1 events
        if oid in self.xdg_surf_to_wl_surf:
            if op == 0 and len(payload) >= 12:  # configure(serial, width, height)
                serial, w, h = struct.unpack_from("<III", payload, 0)
                self._dbg(f"layer_surface({oid}).configure(serial={serial}, w={w}, h={h})")
                tl_id = self.layer_to_toplevel.get(oid)
                if tl_id is None:
                    self.pending_configures.setdefault(oid, []).append((serial, w, h))
                    return b""
                return self._emit_xdg_configure(oid, tl_id, serial, w, h)
            if op == 1:  # closed() -> xdg_toplevel.close()
                tl_id = self.layer_to_toplevel.get(oid)
                return wl_msg(tl_id, 1) if tl_id is not None else b""
            return b""

        # denial_pet_v1 events -> swallow so Godot doesn't see unexpected xdg_toplevel opcodes
        if oid in self.pet_ids:
            return b""

        return wl_msg(oid, op, payload)


def _recv_with_fds(sock: socket.socket) -> tuple[bytes, list[int]]:
    data, ancdata, _, _ = sock.recvmsg(65536, socket.CMSG_SPACE(64 * 4))
    fds: list[int] = []
    for cmsg_level, cmsg_type, cmsg_data in ancdata:
        if cmsg_level == socket.SOL_SOCKET and cmsg_type == socket.SCM_RIGHTS:
            arr = array.array("i")
            arr.frombytes(cmsg_data[: len(cmsg_data) - (len(cmsg_data) % arr.itemsize)])
            fds.extend(arr)
    return data, fds


def _send_with_fds(sock: socket.socket, data: bytes, fds: list[int]) -> None:
    if not data and not fds:
        return
    if fds:
        arr = array.array("i", fds)
        sock.sendmsg([data], [(socket.SOL_SOCKET, socket.SCM_RIGHTS, arr)])
        for fd in fds:
            os.close(fd)
    else:
        sock.sendall(data)


def run_proxy(width: int, height: int, cmd: list[str]) -> int:
    runtime_dir = os.environ.get("XDG_RUNTIME_DIR", "")
    upstream_display = os.environ.get("WAYLAND_DISPLAY", "")
    if not runtime_dir or not upstream_display:
        print("ERROR: XDG_RUNTIME_DIR / WAYLAND_DISPLAY not set.", file=sys.stderr)
        return 1

    upstream_path = Path(runtime_dir) / upstream_display
    proxy_display = f"iroha-pet-{os.getpid()}"
    proxy_path = Path(runtime_dir) / proxy_display
    region_path = Path(runtime_dir) / f"{proxy_display}.region.json"
    proxy_path.unlink(missing_ok=True)
    region_path.unlink(missing_ok=True)

    srv_sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv_sock.bind(str(proxy_path))
    srv_sock.listen(4)

    child_env = os.environ.copy()
    child_env["WAYLAND_DISPLAY"] = proxy_display
    child_env["IROHA_LAYER_SHELL"] = "1"
    child_env["IROHA_INPUT_REGION_FILE"] = str(region_path)
    child = subprocess.Popen(cmd, env=child_env)

    debug_mode = os.environ.get("IROHA_PROXY_DEBUG", "").lower() in ("1", "true", "yes")
    stopping = False
    last_region_mtime = 0.0

    def _cleanup(*_args) -> None:
        nonlocal stopping
        stopping = True
        if child.poll() is None:
            child.terminate()
        proxy_path.unlink(missing_ok=True)
        region_path.unlink(missing_ok=True)

    signal.signal(signal.SIGTERM, _cleanup)
    signal.signal(signal.SIGINT, _cleanup)

    sel = selectors.DefaultSelector()
    sel.register(srv_sock, selectors.EVENT_READ, data="accept")

    sessions: dict[socket.socket, dict] = {}
    try:
        while not stopping:
            if child.poll() is not None and not sessions:
                break
            events = sel.select(timeout=0.1)
            if region_path.exists():
                try:
                    mtime = region_path.stat().st_mtime
                    if mtime > last_region_mtime:
                        raw_rects = json.loads(region_path.read_text(encoding="utf-8"))
                        rects = [(int(r[0]), int(r[1]), int(r[2]), int(r[3])) for r in raw_rects]
                        for s, st in list(sessions.items()):
                            if st["dir"] == "c2s" and st["tr"].main_surface_id is not None:
                                pkt = st["tr"].build_input_region_update(rects)
                                if pkt:
                                    st["peer"].sendall(pkt)
                                last_region_mtime = mtime
                                break
                except Exception:
                    pass
            for key, _ in events:
                if key.data == "accept":
                    c_sock, _ = srv_sock.accept()
                    u_sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                    u_sock.connect(str(upstream_path))
                    tr = WaylandPetTranslator(width=width, height=height, debug=debug_mode)
                    sessions[c_sock] = {"peer": u_sock, "dir": "c2s", "buf": b"", "tr": tr}
                    sessions[u_sock] = {"peer": c_sock, "dir": "s2c", "buf": b"", "tr": tr}
                    sel.register(c_sock, selectors.EVENT_READ, data="io")
                    sel.register(u_sock, selectors.EVENT_READ, data="io")
                else:
                    sock = key.fileobj
                    st = sessions.get(sock)
                    if st is None:
                        continue
                    try:
                        data, fds = _recv_with_fds(sock)
                    except OSError:
                        data, fds = b"", []
                    if not data and not fds:
                        peer = st["peer"]
                        for s in (sock, peer):
                            if s in sessions:
                                sel.unregister(s)
                                sessions.pop(s, None)
                                s.close()
                        continue

                    st["buf"] += data
                    pkts, st["buf"] = split_wl_packets(st["buf"])
                    tr: WaylandPetTranslator = st["tr"]
                    peer: socket.socket = st["peer"]

                    if st["dir"] == "c2s":
                        out_srv = bytearray()
                        out_cli = bytearray()
                        for oid, op, payload in pkts:
                            s_bytes, c_bytes = tr.process_client_packet(oid, op, payload)
                            out_srv.extend(s_bytes)
                            out_cli.extend(c_bytes)
                        _send_with_fds(peer, bytes(out_srv), fds)
                        if out_cli:
                            sock.sendall(bytes(out_cli))
                    else:
                        out_cli = bytearray()
                        for oid, op, payload in pkts:
                            out_cli.extend(tr.process_server_packet(oid, op, payload))
                        _send_with_fds(peer, bytes(out_cli), fds)
        return child.wait()
    finally:
        for s in list(sessions.keys()):
            try:
                sel.unregister(s)
                s.close()
            except Exception:
                pass
        sel.close()
        srv_sock.close()
        proxy_path.unlink(missing_ok=True)
        region_path.unlink(missing_ok=True)


def main() -> None:
    args = sys.argv[1:]
    width, height = 440, 580
    while args and args[0].startswith("--"):
        flag = args.pop(0)
        if flag == "--width" and args:
            width = int(args.pop(0))
        elif flag == "--height" and args:
            height = int(args.pop(0))
        elif flag == "--":
            break
    if not args:
        raise SystemExit("Usage: wayland_pet_proxy.py [--width 320] [--height 420] -- <command...>")
    raise SystemExit(run_proxy(width, height, args))


if __name__ == "__main__":
    main()
