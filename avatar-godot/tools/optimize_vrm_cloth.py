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
    body_skin["inverseBindMatrices"] = append_accessor(gltf, bin_data, all_ibm, "MAT4")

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

    sl_pos_acc = append_accessor(gltf, bin_data, sl_pos, "VEC3", target=34962, with_minmax=True)
    sl_norm_acc = append_accessor(gltf, bin_data, norm[sl_used], "VEC3", target=34962)
    sl_uv_acc = append_accessor(gltf, bin_data, uv[sl_used], "VEC2", target=34962)
    sl_j_acc = append_accessor(gltf, bin_data, joints[sl_used], "VEC4", target=34962)
    sl_w_acc = append_accessor(gltf, bin_data, weights[sl_used], "VEC4", target=34962)

    sl_attrs = {
        "POSITION": sl_pos_acc,
        "NORMAL": sl_norm_acc,
        "TEXCOORD_0": sl_uv_acc,
        "JOINTS_0": sl_j_acc,
        "WEIGHTS_0": sl_w_acc,
    }
    t_outer_idx = append_accessor(gltf, bin_data, remap[t1_sleeve].astype(np.uint32).reshape(-1), "SCALAR", target=34963)
    t_inner_idx = append_accessor(gltf, bin_data, remap[t8].astype(np.uint32).reshape(-1), "SCALAR", target=34963)

    sleeve_mesh = {
        "name": "IrohaWideSleeves",
        "primitives": [
            {"attributes": sl_attrs, "indices": t_outer_idx, "material": prim1["material"], "mode": 4},
            {"attributes": dict(sl_attrs), "indices": t_inner_idx, "material": prim8["material"], "mode": 4},
        ],
    }
    # Remove Prim[8] from Body mesh
    body_mesh["primitives"].pop(8)

    sleeve_mesh_idx = len(meshes)
    meshes.append(sleeve_mesh)
    sleeve_node_idx = len(nodes)
    nodes.append({"mesh": sleeve_mesh_idx, "name": "IrohaWideSleeves", "skin": body_skin_idx})
    gltf["scenes"][gltf.get("scene", 0)]["nodes"].append(sleeve_node_idx)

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
    print(f"  Slimmed InnerSleeve verts : {slimmed_inner} (forearm max_r={r10_max:.4f}m)")
    print(f"  Detached IrohaWideSleeves : {len(sl_used)} verts ({pushed_outer} pushed out, forearm min_r={rsl_min:.4f}m), {len(t1_sleeve)} outer + {len(t8)} inner tris")
    print(f"  Keytar snugged +0.032m Z  : rigid Spine-local ({spine_world.round(4).tolist()})")


if __name__ == "__main__":
    models_dir = Path(__file__).resolve().parent.parent / "assets" / "models"
    optimize_vrm(models_dir / "iroha.vrm", models_dir / "iroha_softcloth.vrm")
