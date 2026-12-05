from __future__ import annotations

import importlib.util
import struct
from pathlib import Path

PROXY_PATH = Path(__file__).resolve().parents[2] / "scripts" / "wayland_pet_proxy.py"
spec = importlib.util.spec_from_file_location("wayland_pet_proxy", PROXY_PATH)
assert spec and spec.loader
proxy = importlib.util.module_from_spec(spec)
spec.loader.exec_module(proxy)


def test_xdg_to_layer_shell_and_denial_pet_translation() -> None:
    tr = proxy.WaylandPetTranslator(width=320, height=420)

    # 1. Client requests registry(2)
    s_bytes, _ = tr.process_client_packet(1, 1, struct.pack("<I", 2))
    assert s_bytes

    # 2. Server advertises globals (including zwlr_layer_shell_v1 & denial_pet_manager_v1)
    for gname, iface, ver in [
        (10, "wl_compositor", 6),
        (11, "xdg_wm_base", 5),
        (12, "zwlr_layer_shell_v1", 5),
        (13, "zxdg_decoration_manager_v1", 1),
        (14, "denial_pet_manager_v1", 3),
    ]:
        payload = struct.pack("<I", gname) + proxy.wl_str(iface) + struct.pack("<I", ver)
        tr.process_server_packet(2, 0, payload)

    # 3. Client binds wl_compositor(15), xdg_wm_base(16), zxdg_decoration_manager_v1(17)
    for gname, iface, ver, nid in [
        (10, "wl_compositor", 6, 15),
        (11, "xdg_wm_base", 5, 16),
        (13, "zxdg_decoration_manager_v1", 1, 17),
    ]:
        bp = struct.pack("<I", gname) + proxy.wl_str(iface) + struct.pack("<II", ver, nid)
        out_s, _ = tr.process_client_packet(2, 0, bp)
        pkts, rem = proxy.split_wl_packets(out_s)
        assert not rem
        assert pkts[0][0] == 2 and pkts[0][1] == 0
        if iface == "xdg_wm_base":
            bound_name, off = proxy.read_wl_str(pkts[0][2], 4)
            assert bound_name == "zwlr_layer_shell_v1"
        elif iface == "zxdg_decoration_manager_v1":
            bound_name, off = proxy.read_wl_str(pkts[0][2], 4)
            assert bound_name == "denial_pet_manager_v1"

    # 4. Client creates wl_surface(18) and sets opaque region(99) -> forced to 0 (NULL)
    tr.process_client_packet(15, 0, struct.pack("<I", 18))
    opaque_s, _ = tr.process_client_packet(18, 4, struct.pack("<I", 99))
    assert struct.unpack("<I", opaque_s[8:])[0] == 0

    # 5. Client calls get_xdg_surface(19, 18) -> zwlr_layer_shell_v1.get_layer_surface + anchor/size
    ls_out, _ = tr.process_client_packet(16, 2, struct.pack("<II", 19, 18))
    ls_pkts, _ = proxy.split_wl_packets(ls_out)
    assert ls_pkts[0][0] == 16 and ls_pkts[0][1] == 0
    assert ls_pkts[1][0] == 19 and ls_pkts[1][1] == 0  # set_size
    assert ls_pkts[2] == (19, 1, struct.pack("<I", 5))  # set_anchor(TOP | LEFT)
    assert ls_pkts[4] == (19, 3, struct.pack("<iiii", 12, 0, 0, 12))  # set_margin

    # 6. Client calls get_toplevel(20) -> denial_pet_manager_v1.get_pet(20, 18)
    pet_out, _ = tr.process_client_packet(19, 1, struct.pack("<I", 20))
    pet_pkts, _ = proxy.split_wl_packets(pet_out)
    assert pet_pkts[0][0] == 17 and pet_pkts[0][1] == 0

    # 7. Server sends zwlr_layer_surface_v1.configure(serial=77, w=440, h=580)
    cfg_to_client = tr.process_server_packet(19, 0, struct.pack("<III", 77, 440, 580))
    cfg_pkts, _ = proxy.split_wl_packets(cfg_to_client)
    assert [(p[0], p[1]) for p in cfg_pkts] == [(20, 0), (19, 0)]

    # 8. Client calls xdg_toplevel.move(seat=30, serial=88) -> denial_pet_v1.move
    move_out, _ = tr.process_client_packet(20, 5, struct.pack("<II", 30, 88))
    move_pkts, _ = proxy.split_wl_packets(move_out)
    assert move_pkts == [(20, 4, struct.pack("<II", 30, 88))]


def test_multi_registry_godot_libdecor_sequence() -> None:
    tr = proxy.WaylandPetTranslator(width=320, height=420)

    # Godot opens reg(2) and reg(4), server advertises globals on reg(2)
    tr.process_client_packet(1, 1, struct.pack("<I", 2))
    tr.process_client_packet(1, 1, struct.pack("<I", 4))
    for gname, iface, ver in [
        (1, "wl_compositor", 5),
        (3, "xdg_wm_base", 7),
        (6, "zwlr_layer_shell_v1", 5),
        (13, "zxdg_decoration_manager_v1", 1),
        (19, "denial_pet_manager_v1", 3),
    ]:
        payload = struct.pack("<I", gname) + proxy.wl_str(iface) + struct.pack("<I", ver)
        tr.process_server_packet(2, 0, payload)

    # reg(2) binds xdg_wm_base -> 7 and zxdg_decoration_manager_v1 -> 8
    out_wm7, _ = tr.process_client_packet(2, 0, struct.pack("<I", 3) + proxy.wl_str("xdg_wm_base") + struct.pack("<II", 6, 7))
    out_deco8, _ = tr.process_client_packet(2, 0, struct.pack("<I", 13) + proxy.wl_str("zxdg_decoration_manager_v1") + struct.pack("<II", 1, 8))
    assert proxy.read_wl_str(proxy.split_wl_packets(out_wm7)[0][0][2], 4)[0] == "zwlr_layer_shell_v1"
    assert proxy.read_wl_str(proxy.split_wl_packets(out_deco8)[0][0][2], 4)[0] == "denial_pet_manager_v1"

    # Godot opens reg(6) and binds comp(15), wm(16), deco(23)
    tr.process_client_packet(1, 1, struct.pack("<I", 6))
    tr.process_client_packet(6, 0, struct.pack("<I", 1) + proxy.wl_str("wl_compositor") + struct.pack("<II", 5, 15))
    tr.process_client_packet(6, 0, struct.pack("<I", 3) + proxy.wl_str("xdg_wm_base") + struct.pack("<II", 6, 16))
    tr.process_client_packet(6, 0, struct.pack("<I", 13) + proxy.wl_str("zxdg_decoration_manager_v1") + struct.pack("<II", 1, 23))

    # Godot creates surface(42) on comp(15), then calls wm(7).get_xdg_surface(48, 42)
    tr.process_client_packet(15, 0, struct.pack("<I", 42))
    ls_out, _ = tr.process_client_packet(7, 2, struct.pack("<II", 48, 42))
    ls_pkts, _ = proxy.split_wl_packets(ls_out)
    assert ls_pkts[0][0] == 7 and ls_pkts[0][1] == 0  # get_layer_surface
    assert ls_pkts[-1] == (42, 4, struct.pack("<I", 0))  # NULL opaque_region

    # xdg_surf(48).get_toplevel(49) -> denial_pet_v1(49)
    pet_out, _ = tr.process_client_packet(48, 1, struct.pack("<I", 49))
    pet_pkts, _ = proxy.split_wl_packets(pet_out)
    assert pet_pkts[0][1] == 0 and pet_pkts[0][2] == struct.pack("<II", 49, 42)

    # deco(8).get_toplevel_decoration(50, 49) -> SERVER_SIDE(2)
    _, deco_cli = tr.process_client_packet(8, 1, struct.pack("<II", 50, 49))
    deco_pkts, _ = proxy.split_wl_packets(deco_cli)
    assert deco_pkts == [(50, 0, struct.pack("<I", 2))]

    # deco(23).destroy() -> denial_pet_manager_v1.destroy (opcode 1)
    destroy_srv, _ = tr.process_client_packet(23, 0, b"")
    assert proxy.split_wl_packets(destroy_srv)[0] == [(23, 1, b"")]

    # Toplevel-only globals such as zxdg_exporter_v2 must be suppressed from client
    exp_payload = struct.pack("<I", 4) + proxy.wl_str("zxdg_exporter_v2") + struct.pack("<I", 1)
    assert tr.process_server_packet(2, 0, exp_payload) == b""


def test_wl_region_allocation_and_input_region_update() -> None:
    tr = proxy.WaylandPetTranslator(width=440, height=580)
    tr.process_client_packet(1, 1, struct.pack("<I", 2))
    for gname, iface, ver in [
        (1, "wl_compositor", 5),
        (3, "xdg_wm_base", 7),
        (6, "zwlr_layer_shell_v1", 5),
        (13, "zxdg_decoration_manager_v1", 1),
        (19, "denial_pet_manager_v1", 3),
    ]:
        tr.process_server_packet(2, 0, struct.pack("<I", gname) + proxy.wl_str(iface) + struct.pack("<I", ver))

    tr.process_client_packet(2, 0, struct.pack("<I", 1) + proxy.wl_str("wl_compositor") + struct.pack("<II", 5, 15))
    tr.process_client_packet(2, 0, struct.pack("<I", 3) + proxy.wl_str("xdg_wm_base") + struct.pack("<II", 6, 16))
    tr.process_client_packet(2, 0, struct.pack("<I", 13) + proxy.wl_str("zxdg_decoration_manager_v1") + struct.pack("<II", 1, 23))
    tr.process_client_packet(15, 0, struct.pack("<I", 42))
    tr.process_client_packet(16, 2, struct.pack("<II", 48, 42))

    # get_toplevel_decoration(50, 49) allocates wl_region(50) on wl_compositor(15)
    srv, cli = tr.process_client_packet(23, 1, struct.pack("<II", 50, 49))
    assert proxy.split_wl_packets(srv)[0] == [(15, 1, struct.pack("<I", 50))]
    assert proxy.split_wl_packets(cli)[0] == [(50, 0, struct.pack("<I", 2))]

    upd = tr.build_input_region_update([(150, 80, 140, 420), (10, 530, 420, 42)])
    pkts, rem = proxy.split_wl_packets(upd)
    assert not rem
    assert pkts == [
        (50, 2, struct.pack("<iiii", -10000, -10000, 30000, 30000)),
        (50, 1, struct.pack("<iiii", 150, 80, 140, 420)),
        (50, 1, struct.pack("<iiii", 10, 530, 420, 42)),
        (42, 5, struct.pack("<I", 50)),
    ]
