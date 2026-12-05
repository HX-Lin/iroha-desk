#!/usr/bin/env python3
"""Automated VRM soft-cloth optimizer for iroha.vrm.

Generates iroha_softcloth.vrm without modifying the original iroha.vrm:
1. Culls occluded interior torso/upper-arm skin triangles under clothing.
2. Adds 8 waist-hung skirt SpringBone chains (J_Sec_Skirt_{0..7}_{1,2,end})
   and smoothly transfers lower skirt/coat hem weights to them.
3. Detaches the wide bell sleeves (outer + inner lining) into a dedicated
   mesh node `IrohaWideSleeves` so Godot's real-time ClothXPBD solver can
   simulate gravity-draped fabric with collisions.
4. Snugs the keytar (`tripo_node_6bbabe85`) closer to the chest (+0.032 m Z)
   and converts it to rigid Spine-relative geometry for instant front/back/hidden
   mounting in Godot.
"""

from __future__ import annotations

import json
import math
import struct
from pathlib import Path
import numpy as np


COMP_DTYPE = {
    5120: np.int8,
    5121: np.uint8,
    5122: np.int16,
    5123: np.uint16,
    5125: np.uint32,
    5126: np.float32,
}
COMP_CODE = {
    np.dtype(np.int8): 5120,
    np.dtype(np.uint8): 5121,
    np.dtype(np.int16): 5122,
    np.dtype(np.uint16): 5123,
    np.dtype(np.uint32): 5125,
    np.dtype(np.float32): 5126,
}
TYPE_NCOMP = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


def read_glb(path: Path) -> tuple[dict, bytearray]:
    with path.open("rb") as f:
        magic, version, _ = struct.unpack("<III", f.read(12))
        if magic != 0x46546C67 or version != 2:
            raise ValueError(f"Unsupported GLB/VRM header in {path}")
        c0_len, c0_type = struct.unpack("<II", f.read(8))
        assert c0_type == 0x4E4F534A
        gltf = json.loads(f.read(c0_len).decode("utf-8"))
        c1_len, c1_type = struct.unpack("<II", f.read(8))
        assert c1_type == 0x004E4942
        bin_data = bytearray(f.read(c1_len))
    return gltf, bin_data


def write_glb(path: Path, gltf: dict, bin_data: bytearray) -> None:
    while len(bin_data) % 4 != 0:
        bin_data.append(0)
    gltf["buffers"][0]["byteLength"] = len(bin_data)
    json_bytes = bytearray(json.dumps(gltf, separators=(",", ":"), ensure_ascii=False).encode("utf-8"))
    while len(json_bytes) % 4 != 0:
        json_bytes.extend(b" ")
    total_len = 12 + 8 + len(json_bytes) + 8 + len(bin_data)
    with path.open("wb") as f:
        f.write(struct.pack("<III", 0x46546C67, 2, total_len))
        f.write(struct.pack("<II", len(json_bytes), 0x4E4F534A))
        f.write(json_bytes)
        f.write(struct.pack("<II", len(bin_data), 0x004E4942))
        f.write(bin_data)


def read_accessor(gltf: dict, bin_data: bytearray, acc_idx: int) -> np.ndarray:
    acc = gltf["accessors"][acc_idx]
    bv = gltf["bufferViews"][acc["bufferView"]]
    offset = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
    dtype = np.dtype(COMP_DTYPE[acc["componentType"]])
    ncomp = TYPE_NCOMP[acc["type"]]
    arr = np.frombuffer(bin_data, dtype=dtype, count=acc["count"] * ncomp, offset=offset).copy()
    return arr.reshape(acc["count"], ncomp) if ncomp > 1 else arr


def append_accessor(
    gltf: dict,
    bin_data: bytearray,
    arr: np.ndarray,
    acc_type: str,
    target: int | None = None,
    with_minmax: bool = False,
) -> int:
    while len(bin_data) % 4 != 0:
        bin_data.append(0)
    offset = len(bin_data)
    raw = np.ascontiguousarray(arr).tobytes()
    bin_data.extend(raw)

    bv = {"buffer": 0, "byteOffset": offset, "byteLength": len(raw)}
    if target is not None:
        bv["target"] = target
    bv_idx = len(gltf["bufferViews"])
    gltf["bufferViews"].append(bv)

    acc = {
        "bufferView": bv_idx,
        "componentType": COMP_CODE[arr.dtype],
        "count": int(arr.shape[0]),
        "type": acc_type,
    }
    if with_minmax and arr.shape[0] > 0:
        acc["min"] = np.min(arr, axis=0).astype(float).tolist()
        acc["max"] = np.max(arr, axis=0).astype(float).tolist()
    acc_idx = len(gltf["accessors"])
    gltf["accessors"].append(acc)
    return acc_idx


def overwrite_accessor(gltf: dict, bin_data: bytearray, acc_idx: int, arr: np.ndarray) -> None:
    acc = gltf["accessors"][acc_idx]
    bv = gltf["bufferViews"][acc["bufferView"]]
    offset = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
    raw = np.ascontiguousarray(arr).tobytes()
    if len(raw) != acc["count"] * TYPE_NCOMP[acc["type"]] * arr.dtype.itemsize:
        raise ValueError(f"Size mismatch overwriting accessor {acc_idx}")
    bin_data[offset : offset + len(raw)] = raw
    if "min" in acc and "max" in acc and arr.shape[0] > 0:
        acc["min"] = np.min(arr, axis=0).astype(float).tolist()
        acc["max"] = np.max(arr, axis=0).astype(float).tolist()


def compute_node_world_pos(nodes: list[dict], idx: int, parent: dict[int, int]) -> np.ndarray:
    t = np.array(nodes[idx].get("translation", [0.0, 0.0, 0.0]), dtype=np.float64)
    if idx in parent:
        return compute_node_world_pos(nodes, parent[idx], parent) + t
    return t


def _blend_skin_midpoint(
    ja: np.ndarray, wa: np.ndarray, jb: np.ndarray, wb: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    acc: dict[int, float] = {}
    for j_arr, w_arr in ((ja, wa), (jb, wb)):
        for k in range(4):
            w = float(w_arr[k])
            if w > 1e-5:
                ji = int(j_arr[k])
                acc[ji] = acc.get(ji, 0.0) + 0.5 * w
    items = sorted(acc.items(), key=lambda x: -x[1])[:4]
    j_out = np.zeros(4, dtype=np.uint16)
    w_out = np.zeros(4, dtype=np.float32)
    tot = sum(v for _, v in items) + 1e-9
    for idx, (ji, w) in enumerate(items):
        j_out[idx] = ji
        w_out[idx] = w / tot
    return j_out, w_out


def subdivide_surface_1to4(
    pos: np.ndarray,
    norm: np.ndarray,
    uv: np.ndarray,
    joints: np.ndarray,
    weights: np.ndarray,
    tris_list: list[np.ndarray],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[np.ndarray]]:
    p_l = pos.tolist()
    n_l = norm.tolist()
    u_l = uv.tolist()
    j_l = joints.tolist()
    w_l = weights.tolist()
    edge_mid: dict[tuple[int, int], int] = {}

    def get_mid(a: int, b: int) -> int:
        key = (a, b) if a < b else (b, a)
        if key in edge_mid:
            return edge_mid[key]
        idx = len(p_l)
        pa, pb = np.array(p_l[a], dtype=np.float32), np.array(p_l[b], dtype=np.float32)
        na, nb = np.array(n_l[a], dtype=np.float32), np.array(n_l[b], dtype=np.float32)
        ua, ub = np.array(u_l[a], dtype=np.float32), np.array(u_l[b], dtype=np.float32)
        nm = na + nb
        nlen = float(np.linalg.norm(nm))
        nm = (nm / nlen) if nlen > 1e-6 else na
        jm, wm = _blend_skin_midpoint(
            np.array(j_l[a], dtype=np.uint16),
            np.array(w_l[a], dtype=np.float32),
            np.array(j_l[b], dtype=np.uint16),
            np.array(w_l[b], dtype=np.float32),
        )
        p_l.append((0.5 * (pa + pb)).tolist())
        n_l.append(nm.tolist())
        u_l.append((0.5 * (ua + ub)).tolist())
        j_l.append(jm.tolist())
        w_l.append(wm.tolist())
        edge_mid[key] = idx
        return idx

    new_tris_list: list[np.ndarray] = []
    for tris in tris_list:
        out = np.empty((len(tris) * 4, 3), dtype=np.uint32)
        for ti, (a, b, c) in enumerate(tris.tolist()):
            mab = get_mid(a, b)
            mbc = get_mid(b, c)
            mca = get_mid(c, a)
            o = ti * 4
            out[o] = (a, mab, mca)
            out[o + 1] = (b, mbc, mab)
            out[o + 2] = (c, mca, mbc)
            out[o + 3] = (mab, mbc, mca)
        new_tris_list.append(out)

    return (
        np.array(p_l, dtype=np.float32),
        np.array(n_l, dtype=np.float32),
        np.array(u_l, dtype=np.float32),
        np.array(j_l, dtype=np.uint16),
        np.array(w_l, dtype=np.float32),
        new_tris_list,
    )


def _smoothstep(edge0: float, edge1: float, x: float) -> float:
    if edge1 <= edge0:
        return 1.0 if x >= edge1 else 0.0
    t = max(0.0, min(1.0, (x - edge0) / (edge1 - edge0)))
    return t * t * (3.0 - 2.0 * t)


def compute_smooth_normals(pos: np.ndarray, tris: np.ndarray, base_norm: np.ndarray | None = None) -> np.ndarray:
    """Area-weighted smooth vertex normals for a triangle list."""
    acc = np.zeros_like(pos, dtype=np.float64)
    p0 = pos[tris[:, 0]].astype(np.float64)
    p1 = pos[tris[:, 1]].astype(np.float64)
    p2 = pos[tris[:, 2]].astype(np.float64)
    fn = np.cross(p1 - p0, p2 - p0)
    np.add.at(acc, tris[:, 0], fn)
    np.add.at(acc, tris[:, 1], fn)
    np.add.at(acc, tris[:, 2], fn)
    lens = np.linalg.norm(acc, axis=1)
    out = base_norm.copy() if base_norm is not None else np.zeros_like(pos, dtype=np.float32)
    valid = lens > 1e-8
    out[valid] = (acc[valid] / lens[valid, None]).astype(np.float32)
    return out


def apply_anime_face_normals(gltf: dict, bin_data: bytearray) -> int:
    """Blend Face_00_SKIN normals toward an anime egg-sphere to eliminate harsh 3D nose/eye shadows."""
    materials = gltf.get("materials", [])
    face_center = np.array([0.0, 1.468, 0.008], dtype=np.float32)
    ellipsoid_scale = np.array([1.12, 0.92, 1.0], dtype=np.float32)
    smoothed = 0
    for mesh in gltf.get("meshes", []):
        if "Face" not in mesh.get("name", ""):
            continue
        for prim in mesh.get("primitives", []):
            mat_idx = prim.get("material")
            if mat_idx is None:
                continue
            mat_name = materials[mat_idx].get("name", "")
            if "Face_00_SKIN" not in mat_name:
                continue
            attrs = prim["attributes"]
            pos = read_accessor(gltf, bin_data, attrs["POSITION"])
            norm = read_accessor(gltf, bin_data, attrs["NORMAL"]).copy()
            used_v = np.unique(read_accessor(gltf, bin_data, prim["indices"]))
            for vi in used_v.tolist():
                p = pos[vi]
                px, py, pz = float(p[0]), float(p[1]), float(p[2])
                if pz >= 0.015 or py <= 1.385:
                    continue
                d = (p - face_center) * ellipsoid_scale
                d_len = float(np.linalg.norm(d))
                if d_len < 1e-6:
                    continue
                sn = d / d_len
                # Fade out near neck and side-back of head
                t_z = _smoothstep(0.015, -0.015, pz)
                t_y = _smoothstep(1.385, 1.410, py)
                # Strongest smoothing in central nose/cheek/under-eye zone
                t_center = _smoothstep(0.058, 0.032, abs(px)) * _smoothstep(1.405, 1.430, py) * _smoothstep(1.525, 1.495, py) * _smoothstep(-0.015, -0.035, pz)
                alpha = (0.78 + 0.16 * t_center) * t_z * t_y
                blended = (1.0 - alpha) * norm[vi] + alpha * sn
                blen = float(np.linalg.norm(blended))
                if blen > 1e-6:
                    norm[vi] = blended / blen
                    smoothed += 1
            overwrite_accessor(gltf, bin_data, attrs["NORMAL"], norm)
    return smoothed


def taubin_smooth(
    pts: np.ndarray,
    tris_list: list[np.ndarray],
    free_mask: np.ndarray,
    iters: int = 2,
    lam: float = 0.35,
    mu: float = -0.36,
) -> np.ndarray:
    adj: list[set[int]] = [set() for _ in range(len(pts))]
    for tris in tris_list:
        for a, b, c in tris.tolist():
            adj[a].add(b); adj[a].add(c)
            adj[b].add(a); adj[b].add(c)
            adj[c].add(a); adj[c].add(b)
    cur = pts.copy()
    for _ in range(iters):
        for factor in (lam, mu):
            nxt = cur.copy()
            for vi in range(len(cur)):
                if free_mask[vi] and adj[vi]:
                    nb = list(adj[vi])
                    avg = cur[nb].mean(axis=0)
                    nxt[vi] = cur[vi] + factor * (avg - cur[vi])
            cur = nxt
    return cur


def optimize_vrm(src_path: Path, dst_path: Path) -> None:
    gltf, bin_data = read_glb(src_path)
    nodes = gltf["nodes"]
    meshes = gltf["meshes"]
    parent: dict[int, int] = {}
    for i, n in enumerate(nodes):
        for c in n.get("children", []):
            parent[c] = i

    name_to_node = {n.get("name", ""): i for i, n in enumerate(nodes) if n.get("name")}
    body_node_idx = next(i for i, n in enumerate(nodes) if "mesh" in n and "Body" in meshes[n["mesh"]].get("name", ""))
    body_mesh_idx = nodes[body_node_idx]["mesh"]
    body_skin_idx = nodes[body_node_idx]["skin"]
    body_mesh = meshes[body_mesh_idx]
    body_skin = gltf["skins"][body_skin_idx]

    # Shared body vertex attributes
    p0_attrs = body_mesh["primitives"][0]["attributes"]
    pos = read_accessor(gltf, bin_data, p0_attrs["POSITION"])
    norm = read_accessor(gltf, bin_data, p0_attrs["NORMAL"])
    uv = read_accessor(gltf, bin_data, p0_attrs["TEXCOORD_0"])
    joints = read_accessor(gltf, bin_data, p0_attrs["JOINTS_0"]).astype(np.uint16)
    weights = read_accessor(gltf, bin_data, p0_attrs["WEIGHTS_0"]).astype(np.float32)

    # -------------------------------------------------------------------------
    # 1. Cull occluded interior skin triangles (Prim[0])
    # -------------------------------------------------------------------------
    skin_prim = body_mesh["primitives"][0]
    skin_tris = read_accessor(gltf, bin_data, skin_prim["indices"]).reshape(-1, 3)
    ax = np.abs(pos[:, 0])
    y = pos[:, 1]
    in_torso = (y >= 0.97) & (y <= 1.31) & (ax < 0.145)
    in_sleeve_arm = (ax >= 0.145) & (ax <= 0.435) & (y >= 1.21) & (y <= 1.375)
    cull_v = in_torso | in_sleeve_arm
    keep_skin_mask = ~cull_v[skin_tris].all(axis=1)
    kept_skin_tris = skin_tris[keep_skin_mask].astype(np.uint32)
    culled_count = int(len(skin_tris) - len(kept_skin_tris))
    skin_prim["indices"] = append_accessor(gltf, bin_data, kept_skin_tris.reshape(-1), "SCALAR", target=34963)

    # -------------------------------------------------------------------------
    # 2. Add 8 waist-hung SoftSkirt SpringBone chains + smooth weight transfer
    # -------------------------------------------------------------------------
    hips_node_idx = name_to_node["J_Bip_C_Hips"]
    hips_world = compute_node_world_pos(nodes, hips_node_idx, parent)
    hips_joint_idx = body_skin["joints"].index(hips_node_idx)

    old_ibm = read_accessor(gltf, bin_data, body_skin["inverseBindMatrices"]).reshape(-1, 4, 4)
    new_ibms = []
    skirt_root_nodes = []
    skirt_j1_idx: list[int] = []
    skirt_j2_idx: list[int] = []
    skirt_angles = [k * (math.pi / 4.0) for k in range(8)]

    for k, ang in enumerate(skirt_angles):
        ca, sa = math.cos(ang), math.sin(ang)
        t1 = [0.115 * ca, -0.025, 0.115 * sa]
        t2 = [0.015 * ca, -0.130, 0.015 * sa]
        t3 = [0.015 * ca, -0.130, 0.015 * sa]

        n1_idx = len(nodes)
        nodes.append({"name": f"J_Sec_Skirt_{k}_1", "translation": t1, "children": [n1_idx + 1]})
        n2_idx = len(nodes)
        nodes.append({"name": f"J_Sec_Skirt_{k}_2", "translation": t2, "children": [n1_idx + 2]})
        n3_idx = len(nodes)
        nodes.append({"name": f"J_Sec_Skirt_{k}_end", "translation": t3})

        nodes[hips_node_idx].setdefault("children", []).append(n1_idx)
        skirt_root_nodes.append(n1_idx)

        w1 = hips_world + np.array(t1)
        w2 = w1 + np.array(t2)
        w3 = w2 + np.array(t3)

        for n_idx, w_pos, is_j1, is_j2 in [(n1_idx, w1, True, False), (n2_idx, w2, False, True), (n3_idx, w3, False, False)]:
            j_idx = len(body_skin["joints"])
            body_skin["joints"].append(n_idx)
            ibm = np.eye(4, dtype=np.float32)
            ibm[3, :3] = -w_pos.astype(np.float32)  # column-major glTF translation in last row of C-order transpose
            new_ibms.append(ibm)
            if is_j1:
                skirt_j1_idx.append(j_idx)
            elif is_j2:
                skirt_j2_idx.append(j_idx)

    all_ibm = np.concatenate([old_ibm, np.stack(new_ibms, axis=0)], axis=0).astype(np.float32)

    vrm_ext = gltf["extensions"]["VRM"]
    vrm_ext["secondaryAnimation"]["boneGroups"].append(
        {
            "comment": "SoftSkirt",
            "stiffiness": 0.55,
            "gravityPower": 0.35,
            "gravityDir": {"x": 0.0, "y": -1.0, "z": 0.0},
            "dragForce": 0.42,
            "center": -1,
            "hitRadius": 0.032,
            "bones": skirt_root_nodes,
            "colliderGroups": [],
        }
    )

    # -------------------------------------------------------------------------
    # 2b. Add 6 multi-segment Kimono Sleeve SpringBone chains (3 per arm)
    # -------------------------------------------------------------------------
    # Note: in iroha.vrm, Left arm is at x < 0 (-0.0871..-0.5148), Right arm is at x > 0 (+0.0871..+0.5148)
    sleeve_chain_specs = [
        # (chain_idx, parent_suffix, x_abs, [(y, z), ...] for seg0, seg1, seg2, end)
        (0, "UpperArm", 0.210, [(1.276, 0.072), (1.242, 0.162), (1.206, 0.252), (1.182, 0.312)]),
        (1, "LowerArm", 0.340, [(1.276, 0.072), (1.242, 0.162), (1.204, 0.252), (1.180, 0.312)]),
        (2, "LowerArm", 0.460, [(1.276, 0.072), (1.242, 0.162), (1.204, 0.252), (1.180, 0.312)]),
    ]
    sleeve_root_nodes: list[int] = []
    # sleeve_chain_joints[side][k] = [j_seg0, j_seg1, j_seg2] (skin joint indices)
    sleeve_chain_joints: dict[str, list[list[int]]] = {"L": [], "R": []}
    sleeve_ibms: list[np.ndarray] = []

    for side, sx in [("L", -1.0), ("R", 1.0)]:
        for k, parent_suffix, x_abs, yz_pts in sleeve_chain_specs:
            p_name = f"J_Bip_{side}_{parent_suffix}"
            p_node_idx = name_to_node[p_name]
            p_world = compute_node_world_pos(nodes, p_node_idx, parent)
            w_pts = [np.array([sx * x_abs, py, pz], dtype=np.float64) for py, pz in yz_pts]

            base_idx = len(nodes)
            n0, n1, n2, n_end = base_idx, base_idx + 1, base_idx + 2, base_idx + 3
            nodes.append({"name": f"J_Sec_Sleeve_{side}_{k}_0", "translation": (w_pts[0] - p_world).tolist(), "children": [n1]})
            nodes.append({"name": f"J_Sec_Sleeve_{side}_{k}_1", "translation": (w_pts[1] - w_pts[0]).tolist(), "children": [n2]})
            nodes.append({"name": f"J_Sec_Sleeve_{side}_{k}_2", "translation": (w_pts[2] - w_pts[1]).tolist(), "children": [n_end]})
            nodes.append({"name": f"J_Sec_Sleeve_{side}_{k}_end", "translation": (w_pts[3] - w_pts[2]).tolist()})
            nodes[p_node_idx].setdefault("children", []).append(n0)
            sleeve_root_nodes.append(n0)

            chain_js: list[int] = []
            for n_idx, wp in [(n0, w_pts[0]), (n1, w_pts[1]), (n2, w_pts[2])]:
                j_idx = len(body_skin["joints"])
                body_skin["joints"].append(n_idx)
                ibm = np.eye(4, dtype=np.float32)
                ibm[3, :3] = -wp.astype(np.float32)
                sleeve_ibms.append(ibm)
                chain_js.append(j_idx)
            sleeve_chain_joints[side].append(chain_js)

    all_ibm = np.concatenate([all_ibm, np.stack(sleeve_ibms, axis=0)], axis=0).astype(np.float32)
    body_skin["inverseBindMatrices"] = append_accessor(gltf, bin_data, all_ibm, "MAT4")

    vrm_ext["secondaryAnimation"]["boneGroups"].append(
        {
            "comment": "WideSleeves",
            "stiffiness": 0.26,
            "gravityPower": 1.45,
            "gravityDir": {"x": 0.0, "y": -1.0, "z": 0.0},
            "dragForce": 0.48,
            "center": -1,
            "hitRadius": 0.024,
            "bones": sleeve_root_nodes,
            "colliderGroups": [],
        }
    )

    arm_skin_joints = {
        side: (
            body_skin["joints"].index(name_to_node[f"J_Bip_{side}_UpperArm"]),
            body_skin["joints"].index(name_to_node[f"J_Bip_{side}_LowerArm"]),
        )
        for side in ("L", "R")
    }

    # -------------------------------------------------------------------------
    # 3. Detach wide bell sleeves into IrohaWideSleeves mesh (Mesh[4])
    # -------------------------------------------------------------------------
    prim1 = body_mesh["primitives"][1]
    prim8 = body_mesh["primitives"][8]
    t1 = read_accessor(gltf, bin_data, prim1["indices"]).reshape(-1, 3)
    t8 = read_accessor(gltf, bin_data, prim8["indices"]).reshape(-1, 3)
    p8_pts = pos[np.unique(t8)]

    v1_uniq = np.unique(t1)
    dmat = np.linalg.norm(pos[v1_uniq][:, None, :] - p8_pts[None, :, :], axis=2)
    near_v1 = np.zeros(len(pos), dtype=bool)
    near_v1[v1_uniq[dmat.min(axis=1) < 0.0065]] = True

    centroids_t1 = pos[t1].mean(axis=1)
    near_cnt = near_v1[t1].sum(axis=1)
    t1_sleeve_mask = (near_cnt == 3) | ((np.abs(centroids_t1[:, 0]) > 0.145) & (near_cnt >= 2))

    t1_sleeve = t1[t1_sleeve_mask]
    t1_torso = t1[~t1_sleeve_mask].astype(np.uint32)
    prim1["indices"] = append_accessor(gltf, bin_data, t1_torso.reshape(-1), "SCALAR", target=34963)

    # Smooth skirt weight transfer on Prim[1] torso/coat, Prim[6], Prim[7], Prim[11]
    sleeve_v_set = set(np.unique(t1_sleeve).tolist()) | set(np.unique(t8).tolist())
    skirt_prim_indices = [1, 6, 7, 11]
    skirt_verts: set[int] = set()
    for pi in skirt_prim_indices:
        tris_pi = read_accessor(gltf, bin_data, body_mesh["primitives"][pi]["indices"]).reshape(-1, 3)
        for vi in np.unique(tris_pi).tolist():
            if vi not in sleeve_v_set:
                p = pos[vi]
                if p[1] < 0.92 and abs(p[0]) < 0.24:
                    skirt_verts.add(vi)

    reweighted_skirt_verts = 0
    for vi in skirt_verts:
        p = pos[vi]
        t_hem = max(0.0, min(1.0, (0.92 - float(p[1])) / 0.28))
        if t_hem <= 0.02:
            continue
        ang = math.atan2(float(p[2]), float(p[0]))
        if ang < 0.0:
            ang += 2.0 * math.pi
        f_k = ang / (math.pi / 4.0)
        k0 = int(math.floor(f_k)) % 8
        k1 = (k0 + 1) % 8
        frac = f_k - math.floor(f_k)

        w_hips = 1.0 - 0.85 * t_hem
        w_skirt = 0.85 * t_hem
        # Blend between _1 (upper skirt) and _2 (lower hem)
        use_j2 = t_hem > 0.45
        j_list = skirt_j2_idx if use_j2 else skirt_j1_idx

        joints[vi] = np.array([hips_joint_idx, j_list[k0], j_list[k1], 0], dtype=np.uint16)
        w_arr = np.array([w_hips, w_skirt * (1.0 - frac), w_skirt * frac, 0.0], dtype=np.float32)
        w_arr /= float(w_arr.sum())
        weights[vi] = w_arr
        reweighted_skirt_verts += 1

    overwrite_accessor(gltf, bin_data, p0_attrs["JOINTS_0"], joints)
    overwrite_accessor(gltf, bin_data, p0_attrs["WEIGHTS_0"], weights)

    # 3b. Slim puffy inner fitted sleeve (Prim[10]) so it stays strictly inside wide sleeves
    prim10 = body_mesh["primitives"][10]
    t10 = read_accessor(gltf, bin_data, prim10["indices"]).reshape(-1, 3)
    v10 = np.unique(t10)
    other_v = set()
    for pi, p in enumerate(body_mesh["primitives"]):
        if pi != 10:
            other_v.update(np.unique(read_accessor(gltf, bin_data, p["indices"])).tolist())
    v10_excl = [int(vi) for vi in v10.tolist() if vi not in other_v]
    slimmed_inner = 0
    for vi in v10_excl:
        px, py, pz = float(pos[vi, 0]), float(pos[vi, 1]), float(pos[vi, 2])
        ax_v = abs(px)
        if 0.13 <= ax_v <= 0.49 and py > 1.15:
            dy = py - 1.2984
            dz = pz - 0.0183
            r = math.sqrt(dy * dy + dz * dz)
            if r > 0.047:
                t_sh = max(0.0, min(1.0, (ax_v - 0.13) / 0.04))
                t_wr = max(0.0, min(1.0, (0.49 - ax_v) / 0.03))
                blend = min(t_sh, t_wr)
                target_r = r * (1.0 - blend) + 0.047 * blend
                scale = target_r / r
                pos[vi, 1] = 1.2984 + dy * scale
                pos[vi, 2] = 0.0183 + dz * scale
                slimmed_inner += 1
    overwrite_accessor(gltf, bin_data, p0_attrs["POSITION"], pos)

    # Compact extracted sleeve mesh (Mesh[4]: IrohaWideSleeves)
    sl_used = np.unique(np.concatenate([t1_sleeve.reshape(-1), t8.reshape(-1)]))
    remap = np.full(len(pos), -1, dtype=np.int32)
    remap[sl_used] = np.arange(len(sl_used), dtype=np.int32)

    sl_pos = pos[sl_used].copy()
    sl_norm = norm[sl_used].copy()
    sl_uv = uv[sl_used].copy()
    sl_j = joints[sl_used].copy()
    sl_w = weights[sl_used].copy()
    t_outer_local = remap[t1_sleeve].astype(np.uint32)
    t_inner_local = remap[t8].astype(np.uint32)

    pushed_outer = 0
    for si in range(len(sl_pos)):
        px, py, pz = float(sl_pos[si, 0]), float(sl_pos[si, 1]), float(sl_pos[si, 2])
        ax_v = abs(px)
        if ax_v >= 0.14:
            dy = py - 1.2984
            dz = pz - 0.0183
            r = math.sqrt(dy * dy + dz * dz)
            t_r = max(0.0, min(1.0, (ax_v - 0.14) / 0.08))
            min_r = 0.056 + (0.068 - 0.056) * t_r
            if 1e-5 < r < min_r:
                sc = min_r / r
                dy *= sc
                dz *= sc
                pushed_outer += 1
            if dz > 0.14:
                dz = 0.14 + (dz - 0.14) * 0.72
            sl_pos[si, 1] = 1.2984 + dy
            sl_pos[si, 2] = 0.0183 + dz

    # 2-pass Taubin smoothing + strict arm radial clearance on wide sleeves
    sl_free = np.abs(sl_pos[:, 0]) > 0.20
    sl_pos = taubin_smooth(sl_pos, [t_outer_local, t_inner_local], sl_free, iters=2, lam=0.35, mu=-0.36)
    for si in range(len(sl_pos)):
        ax_v = abs(float(sl_pos[si, 0]))
        if ax_v >= 0.20:
            dy = float(sl_pos[si, 1]) - 1.2984
            dz = float(sl_pos[si, 2]) - 0.0183
            r = math.sqrt(dy * dy + dz * dz)
            if 1e-5 < r < 0.068:
                sc = 0.068 / r
                sl_pos[si, 1] = 1.2984 + dy * sc
                sl_pos[si, 2] = 0.0183 + dz * sc

    # Recompute clean smooth normals for IrohaWideSleeves (outer shell + inner lining)
    sl_norm = compute_smooth_normals(sl_pos, t_inner_local, sl_norm)
    sl_norm = compute_smooth_normals(sl_pos, t_outer_local, sl_norm)

    # Smooth spatial skinning across (UpperArm, LowerArm) and the 3 SpringBone chains per side.
    # Purely spatial weighting ensures outer fabric and inner dark lining move identically!
    chain_centers = [0.210, 0.340, 0.460]
    reweighted_sleeve_verts = 0
    for si in range(len(sl_pos)):
        px, py, pz = float(sl_pos[si, 0]), float(sl_pos[si, 1]), float(sl_pos[si, 2])
        ax_v = abs(px)
        if ax_v < 0.135:
            continue
        side = "L" if px < 0.0 else "R"
        j_upper, j_lower = arm_skin_joints[side]
        c_joints = sleeve_chain_joints[side]

        dy = py - 1.2984
        dz = pz - 0.0183
        t_arm = _smoothstep(0.255, 0.355, ax_v)

        # Pouch blend: 0 on arm tube, 1 along hanging kimono pouch (+Z / -Y)
        pouch_dist = max(dz - 0.045, (-dy - 0.055) * 0.85)
        w_pouch = _smoothstep(0.0, 0.105, pouch_dist) * _smoothstep(0.145, 0.215, ax_v)

        if w_pouch < 0.005:
            sl_j[si] = np.array([j_upper, j_lower, 0, 0], dtype=np.uint16)
            sl_w[si] = np.array([1.0 - t_arm, t_arm, 0.0, 0.0], dtype=np.float32)
            reweighted_sleeve_verts += 1
            continue

        # Longitudinal chain pair (k_a, k_b)
        if ax_v <= chain_centers[1]:
            k_a, k_b = 0, 1
            wb = _smoothstep(chain_centers[0], chain_centers[1], ax_v)
        else:
            k_a, k_b = 1, 2
            wb = _smoothstep(chain_centers[1], chain_centers[2], ax_v)
        wa = 1.0 - wb

        # Depth segment along pouch (u in [0, 1] -> seg0..seg1..seg2)
        u_depth = max(0.0, min(1.0, (dz - 0.060) / 0.220))
        if u_depth <= 0.5:
            s_lo, s_hi = 0, 1
            ts = u_depth * 2.0
        else:
            s_lo, s_hi = 1, 2
            ts = (u_depth - 0.5) * 2.0

        cand: dict[int, float] = {}
        for ji, w in [
            (j_upper, (1.0 - w_pouch) * (1.0 - t_arm)),
            (j_lower, (1.0 - w_pouch) * t_arm),
            (c_joints[k_a][s_lo], w_pouch * wa * (1.0 - ts)),
            (c_joints[k_a][s_hi], w_pouch * wa * ts),
            (c_joints[k_b][s_lo], w_pouch * wb * (1.0 - ts)),
            (c_joints[k_b][s_hi], w_pouch * wb * ts),
        ]:
            if w > 1e-5:
                cand[ji] = cand.get(ji, 0.0) + w

        top4 = sorted(cand.items(), key=lambda x: -x[1])[:4]
        tot_w = sum(w for _, w in top4) + 1e-9
        j_out = np.zeros(4, dtype=np.uint16)
        w_out = np.zeros(4, dtype=np.float32)
        for idx, (ji, w) in enumerate(top4):
            j_out[idx] = ji
            w_out[idx] = w / tot_w
        sl_j[si] = j_out
        sl_w[si] = w_out
        reweighted_sleeve_verts += 1

    sl_pos_acc = append_accessor(gltf, bin_data, sl_pos, "VEC3", target=34962, with_minmax=True)
    sl_norm_acc = append_accessor(gltf, bin_data, sl_norm, "VEC3", target=34962)
    sl_uv_acc = append_accessor(gltf, bin_data, sl_uv, "VEC2", target=34962)
    sl_j_acc = append_accessor(gltf, bin_data, sl_j, "VEC4", target=34962)
    sl_w_acc = append_accessor(gltf, bin_data, sl_w, "VEC4", target=34962)

    sl_attrs = {
        "POSITION": sl_pos_acc,
        "NORMAL": sl_norm_acc,
        "TEXCOORD_0": sl_uv_acc,
        "JOINTS_0": sl_j_acc,
        "WEIGHTS_0": sl_w_acc,
    }
    t_outer_idx = append_accessor(gltf, bin_data, t_outer_local.reshape(-1), "SCALAR", target=34963)
    t_inner_idx = append_accessor(gltf, bin_data, t_inner_local.reshape(-1), "SCALAR", target=34963)

    sleeve_mesh = {
        "name": "IrohaWideSleeves",
        "primitives": [
            {"attributes": sl_attrs, "indices": t_outer_idx, "material": prim1["material"], "mode": 4},
            {"attributes": dict(sl_attrs), "indices": t_inner_idx, "material": prim8["material"], "mode": 4},
        ],
    }

    # 3c. Detach skirt/coat-hem from Body primitives [1, 6, 7, 11] into IrohaSoftSkirt (Mesh[5])
    sk_tris_by_mat: list[tuple[int, np.ndarray]] = []
    for pi in [1, 6, 7, 11]:
        p_obj = body_mesh["primitives"][pi]
        tris_pi = read_accessor(gltf, bin_data, p_obj["indices"]).reshape(-1, 3)
        c_pi = pos[tris_pi].mean(axis=1)
        hem_mask = (c_pi[:, 1] < 0.94) & (np.abs(c_pi[:, 0]) < 0.25)
        if hem_mask.any():
            sk_tris_by_mat.append((p_obj["material"], tris_pi[hem_mask]))
            kept_pi = tris_pi[~hem_mask].astype(np.uint32)
            p_obj["indices"] = append_accessor(gltf, bin_data, kept_pi.reshape(-1), "SCALAR", target=34963)

    sk_used = np.unique(np.concatenate([t.reshape(-1) for _, t in sk_tris_by_mat]))
    sk_remap = np.full(len(pos), -1, dtype=np.int32)
    sk_remap[sk_used] = np.arange(len(sk_used), dtype=np.int32)
    sk_pos = pos[sk_used].copy()
    sk_tris_local = [sk_remap[t].astype(np.uint32) for _, t in sk_tris_by_mat]
    sk_free = sk_pos[:, 1] < 0.90
    sk_pos = taubin_smooth(sk_pos, sk_tris_local, sk_free, iters=1, lam=0.30, mu=-0.31)

    sk_pos_acc = append_accessor(gltf, bin_data, sk_pos, "VEC3", target=34962, with_minmax=True)
    sk_norm_acc = append_accessor(gltf, bin_data, norm[sk_used], "VEC3", target=34962)
    sk_uv_acc = append_accessor(gltf, bin_data, uv[sk_used], "VEC2", target=34962)
    sk_j_acc = append_accessor(gltf, bin_data, joints[sk_used], "VEC4", target=34962)
    sk_w_acc = append_accessor(gltf, bin_data, weights[sk_used], "VEC4", target=34962)
    sk_attrs = {
        "POSITION": sk_pos_acc,
        "NORMAL": sk_norm_acc,
        "TEXCOORD_0": sk_uv_acc,
        "JOINTS_0": sk_j_acc,
        "WEIGHTS_0": sk_w_acc,
    }
    sk_prims = []
    for (mat_idx, _), t_loc in zip(sk_tris_by_mat, sk_tris_local):
        t_acc = append_accessor(gltf, bin_data, t_loc.reshape(-1), "SCALAR", target=34963)
        sk_prims.append({"attributes": dict(sk_attrs), "indices": t_acc, "material": mat_idx, "mode": 4})

    skirt_mesh = {"name": "IrohaSoftSkirt", "primitives": sk_prims}

    # Remove Prim[8] from Body mesh
    body_mesh["primitives"].pop(8)

    sleeve_mesh_idx = len(meshes)
    meshes.append(sleeve_mesh)
    sleeve_node_idx = len(nodes)
    nodes.append({"mesh": sleeve_mesh_idx, "name": "IrohaWideSleeves", "skin": body_skin_idx})
    gltf["scenes"][gltf.get("scene", 0)]["nodes"].append(sleeve_node_idx)

    skirt_mesh_idx = len(meshes)
    meshes.append(skirt_mesh)
    skirt_node_idx = len(nodes)
    nodes.append({"mesh": skirt_mesh_idx, "name": "IrohaSoftSkirt", "skin": body_skin_idx})
    gltf["scenes"][gltf.get("scene", 0)]["nodes"].append(skirt_node_idx)

    # -------------------------------------------------------------------------
    # 4. Snug rigid-Spine keytar (tripo_node_6bbabe85)
    # -------------------------------------------------------------------------
    spine_node_idx = name_to_node["J_Bip_C_Spine"]
    spine_world = compute_node_world_pos(nodes, spine_node_idx, parent)
    keytar_node_idx = next(i for i, n in enumerate(nodes) if "tripo" in n.get("name", ""))
    keytar_mesh = meshes[nodes[keytar_node_idx]["mesh"]]
    k_pos_acc = keytar_mesh["primitives"][0]["attributes"]["POSITION"]
    k_pos = read_accessor(gltf, bin_data, k_pos_acc)
    k_pos_new = k_pos.copy()
    k_pos_new -= spine_world.astype(np.float32)
    k_pos_new[:, 2] += 0.032  # snugger against chest
    overwrite_accessor(gltf, bin_data, k_pos_acc, k_pos_new)

    for kp in keytar_mesh["primitives"]:
        kp["attributes"].pop("JOINTS_0", None)
        kp["attributes"].pop("WEIGHTS_0", None)
    nodes[keytar_node_idx].pop("skin", None)
    nodes[keytar_node_idx]["translation"] = spine_world.astype(float).tolist()

    smoothed_face_normals = apply_anime_face_normals(gltf, bin_data)

    write_glb(dst_path, gltf, bin_data)
    # Measure forearm radial clearance (0.22 <= |x| <= 0.46)
    v10_pts = pos[v10]
    m10 = (np.abs(v10_pts[:, 0]) >= 0.22) & (np.abs(v10_pts[:, 0]) <= 0.46) & (v10_pts[:, 1] > 1.15)
    r10_max = float(np.sqrt((v10_pts[m10, 1] - 1.2984) ** 2 + (v10_pts[m10, 2] - 0.0183) ** 2).max()) if m10.any() else 0.0
    msl = (np.abs(sl_pos[:, 0]) >= 0.22) & (np.abs(sl_pos[:, 0]) <= 0.46)
    rsl_min = float(np.sqrt((sl_pos[msl, 1] - 1.2984) ** 2 + (sl_pos[msl, 2] - 0.0183) ** 2).min()) if msl.any() else 0.0
    print(f"Optimized VRM saved -> {dst_path} ({dst_path.stat().st_size / 1e6:.2f} MB)")
    print(f"  Culled interior skin tris : {culled_count}")
    print(f"  Added SoftSkirt chains    : 8 chains (24 bones), reweighted {reweighted_skirt_verts} hem verts")
    print(f"  Added WideSleeves chains  : 6 chains (18 bones), reweighted {reweighted_sleeve_verts} sleeve verts")
    print(f"  Anime face normals        : {smoothed_face_normals} verts smoothed")
    print(f"  Slimmed InnerSleeve verts : {slimmed_inner} (forearm max_r={r10_max:.4f}m)")
    print(f"  Detached IrohaWideSleeves : {len(sl_pos)} verts ({pushed_outer} pushed out, forearm min_r={rsl_min:.4f}m), {len(t_outer_local)} outer + {len(t_inner_local)} inner tris")
    print(f"  Detached IrohaSoftSkirt   : {len(sk_pos)} verts, {sum(len(t) for t in sk_tris_local)} tris across {len(sk_prims)} materials")
    print(f"  Keytar snugged +0.032m Z  : rigid Spine-local ({spine_world.round(4).tolist()})")


if __name__ == "__main__":
    models_dir = Path(__file__).resolve().parent.parent / "assets" / "models"
    optimize_vrm(models_dir / "iroha.vrm", models_dir / "iroha_softcloth.vrm")
