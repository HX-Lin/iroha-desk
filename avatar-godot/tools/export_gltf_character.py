#!/usr/bin/env python3
"""Convert iroha_softcloth.vrm to a pure standard glTF 2.0 (.glb) + .physics.json asset.

Strips all proprietary `VRM` extensions so any standard glTF 2.0 viewer, Blender,
or our native Rust wgpu + MicroDyn + ClothSim engine can load the character cleanly.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import optimize_vrm_cloth as ovc


def _normalize_bone_name(vrm_name: str) -> str:
    if not vrm_name:
        return ""
    return vrm_name[0].upper() + vrm_name[1:]


def _classify_material(name: str, alpha_mode: str, is_pbr: bool) -> dict:
    if is_pbr:
        return {
            "kind": 4,
            "kind_name": "pbr_prop",
            "outline_width": 0.0014,
            "rim_boost": 0.50,
            "hair_spec": 0.0,
            "roughness": 0.35,
            "metallic": 0.15,
        }
    n = name.lower()
    if any(k in n for k in ("eye", "brow", "lash", "eyeline", "mouth")):
        return {"kind": 3, "kind_name": "eye", "outline_width": 0.0, "rim_boost": 0.0, "hair_spec": 0.0, "roughness": 0.25, "metallic": 0.0}
    if "face" in n and "skin" in n:
        return {"kind": 1, "kind_name": "face_skin", "outline_width": 0.0012, "rim_boost": 0.55, "hair_spec": 0.0, "roughness": 0.58, "metallic": 0.0}
    if "hair" in n:
        return {"kind": 2, "kind_name": "hair", "outline_width": 0.0018, "rim_boost": 1.15, "hair_spec": 0.85, "roughness": 0.38, "metallic": 0.0}
    if "body" in n and "skin" in n:
        return {"kind": 0, "kind_name": "body_skin", "outline_width": 0.0011, "rim_boost": 0.60, "hair_spec": 0.0, "roughness": 0.55, "metallic": 0.0}
    if "foxtail" in n or "catear" in n:
        return {"kind": 7, "kind_name": "soft_fur", "outline_width": 0.0012, "rim_boost": 0.75, "hair_spec": 0.0, "roughness": 0.82, "metallic": 0.0}
    if "shoes" in n or "cloth_02" in n:
        return {"kind": 6, "kind_name": "leather", "outline_width": 0.0011, "rim_boost": 0.70, "hair_spec": 0.0, "roughness": 0.34, "metallic": 0.05}
    if alpha_mode == "BLEND":
        return {"kind": 5, "kind_name": "woven_fabric_sheer", "outline_width": 0.0, "rim_boost": 0.55, "hair_spec": 0.0, "roughness": 0.68, "metallic": 0.0}
    if "tops_01_cloth_04" in n or (
        "tops_01_cloth" in n and not any(s in n for s in ("cloth_01", "cloth_02", "cloth_03", "cloth_05"))
    ):
        return {"kind": 5, "kind_name": "woven_fabric_inner", "outline_width": 0.0, "rim_boost": 0.35, "hair_spec": 0.0, "roughness": 0.78, "metallic": 0.0}
    if any(k in n for k in ("cloth", "onepiece", "tops")):
        return {"kind": 5, "kind_name": "woven_fabric", "outline_width": 0.0008, "rim_boost": 0.75, "hair_spec": 0.0, "roughness": 0.72, "metallic": 0.0}
    return {"kind": 0, "kind_name": "default", "outline_width": 0.0016, "rim_boost": 0.75, "hair_spec": 0.0, "roughness": 0.60, "metallic": 0.0}


def build_tailored_kimono_sleeves(
    gltf: dict, bin_data: bytearray, humanoid_map: dict[str, int]
) -> tuple[int, int]:
    """Replace IrohaWideSleeves with a clean 16x28 regular-grid parametric kimono sleeve mesh."""
    body_skin = gltf["skins"][0]
    skin_joints: list[int] = body_skin["joints"]

    def _joint_idx(hname: str, fallback: int = 0) -> int:
        nidx = humanoid_map.get(hname)
        if nidx is not None and nidx in skin_joints:
            return skin_joints.index(nidx)
        return fallback

    j_chest = _joint_idx("UpperChest", _joint_idx("Chest", 0))
    j_lu, j_ll = _joint_idx("LeftUpperArm"), _joint_idx("LeftLowerArm")
    j_ru, j_rl = _joint_idx("RightUpperArm"), _joint_idx("RightLowerArm")

    y0, z0 = 1.2984, 0.0183
    n_u, n_v = 20, 32
    x_start, x_end = 0.112, 0.490

    out_pos, out_uv, out_j, out_w = [], [], [], []
    in_pos, in_uv, in_j, in_w = [], [], [], []
    out_tris, in_tris = [], []

    for side, sx, ju, jl in [("L", -1.0, j_lu, j_ll), ("R", 1.0, j_ru, j_rl)]:
        base_out = len(out_pos)
        base_in = len(in_pos)

        ring_pts = np.zeros((n_u, n_v, 3), dtype=np.float32)
        ring_uv = np.zeros((n_u, n_v, 2), dtype=np.float32)
        ring_j = np.zeros((n_u, n_v, 4), dtype=np.uint16)
        ring_w = np.zeros((n_u, n_v, 4), dtype=np.float32)

        for iu in range(n_u):
            u = iu / (n_u - 1)
            px = sx * (x_start + (x_end - x_start) * u)
            s_sh = ovc._smoothstep(0.0, 0.24, u)
            hem_tuck = 1.0 - 0.045 * ovc._smoothstep(0.92, 1.0, u)
            r_top = (0.036 + 0.024 * s_sh + 0.005 * u) * hem_tuck
            r_bot = (0.050 + 0.132 * ovc._smoothstep(0.08, 0.78, u) * (1.0 - 0.14 * ovc._smoothstep(0.76, 1.0, u))) * hem_tuck
            r_z = (0.048 + 0.022 * s_sh + 0.012 * ovc._smoothstep(0.20, 0.90, u)) * hem_tuck

            w_chest = 1.0 - ovc._smoothstep(0.0, 0.22, u)
            w_lower = ovc._smoothstep(0.40, 0.70, u)
            w_upper = max(0.0, 1.0 - w_chest - w_lower)
            tot_w = w_chest + w_upper + w_lower + 1e-8
            jv = np.array([j_chest, ju, jl, 0], dtype=np.uint16)
            wv = np.array([w_chest / tot_w, w_upper / tot_w, w_lower / tot_w, 0.0], dtype=np.float32)

            u_tex = (0.650 + 0.250 * u) if sx < 0.0 else (0.350 - 0.250 * u)

            for iv in range(n_v):
                theta = (2.0 * math.pi * iv) / n_v
                ct, st = math.cos(theta), math.sin(theta)
                ry = r_top if st >= 0.0 else r_bot
                py = y0 + ry * st
                pz = z0 + r_z * ct
                ring_pts[iu, iv] = [px, py, pz]
                v_tex = 0.012 + 0.186 * (0.5 - 0.5 * st)
                ring_uv[iu, iv] = [u_tex, v_tex]
                ring_j[iu, iv] = jv
                ring_w[iu, iv] = wv

        # Outer & inner vertex grids (inner offset -2.2mm along inward normal)
        for iu in range(n_u):
            for iv in range(n_v):
                p = ring_pts[iu, iv]
                d_in = np.array([0.0, y0 - p[1], z0 - p[2]], dtype=np.float32)
                dl = float(np.linalg.norm(d_in))
                n_in = (d_in / dl) if dl > 1e-6 else np.array([0.0, -1.0, 0.0], dtype=np.float32)
                out_pos.append(p)
                out_uv.append(ring_uv[iu, iv])
                out_j.append(ring_j[iu, iv])
                out_w.append(ring_w[iu, iv])

                in_pos.append(p + n_in * 0.0022)
                in_uv.append(ring_uv[iu, iv])
                in_j.append(ring_j[iu, iv])
                in_w.append(ring_w[iu, iv])

        for iu in range(n_u - 1):
            for iv in range(n_v):
                iv_next = (iv + 1) % n_v
                a = base_out + iu * n_v + iv
                b = base_out + (iu + 1) * n_v + iv
                c = base_out + (iu + 1) * n_v + iv_next
                d = base_out + iu * n_v + iv_next
                if sx < 0.0:
                    out_tris.extend([(a, c, b), (a, d, c)])
                else:
                    out_tris.extend([(a, b, c), (a, c, d)])

                # Recess inner lining by 1 ring so it never pokes past outer cuff rim
                if iu < n_u - 2:
                    ai = base_in + iu * n_v + iv
                    bi = base_in + (iu + 1) * n_v + iv
                    ci = base_in + (iu + 1) * n_v + iv_next
                    di = base_in + iu * n_v + iv_next
                    if sx < 0.0:
                        in_tris.extend([(ai, bi, ci), (ai, ci, di)])
                    else:
                        in_tris.extend([(ai, ci, bi), (ai, di, ci)])

    n_out = len(out_pos)
    all_pos = np.array(out_pos + in_pos, dtype=np.float32)
    all_uv = np.array(out_uv + in_uv, dtype=np.float32)
    all_j = np.array(out_j + in_j, dtype=np.uint16)
    all_w = np.array(out_w + in_w, dtype=np.float32)
    t_out_arr = np.array(out_tris, dtype=np.uint32)
    t_in_arr = (np.array(in_tris, dtype=np.uint32) + n_out).astype(np.uint32)

    all_norm = np.zeros_like(all_pos, dtype=np.float32)
    all_norm = ovc.compute_smooth_normals(all_pos, t_out_arr, all_norm)
    all_norm = ovc.compute_smooth_normals(all_pos, t_in_arr, all_norm)

    attrs = {
        "POSITION": ovc.append_accessor(gltf, bin_data, all_pos, "VEC3", target=34962, with_minmax=True),
        "NORMAL": ovc.append_accessor(gltf, bin_data, all_norm, "VEC3", target=34962),
        "TEXCOORD_0": ovc.append_accessor(gltf, bin_data, all_uv, "VEC2", target=34962),
        "JOINTS_0": ovc.append_accessor(gltf, bin_data, all_j, "VEC4", target=34962),
        "WEIGHTS_0": ovc.append_accessor(gltf, bin_data, all_w, "VEC4", target=34962),
    }
    t_out_acc = ovc.append_accessor(gltf, bin_data, t_out_arr.reshape(-1), "SCALAR", target=34963)
    t_in_acc = ovc.append_accessor(gltf, bin_data, t_in_arr.reshape(-1), "SCALAR", target=34963)

    sleeve_mesh = next(m for m in gltf["meshes"] if m.get("name") == "IrohaWideSleeves")
    mat_outer = sleeve_mesh["primitives"][0]["material"]
    mat_inner = sleeve_mesh["primitives"][1]["material"]
    sleeve_mesh["primitives"] = [
        {"attributes": attrs, "indices": t_out_acc, "material": mat_outer, "mode": 4},
        {"attributes": dict(attrs), "indices": t_in_acc, "material": mat_inner, "mode": 4},
    ]
    return len(t_out_arr), len(t_in_arr)


def export_gltf_character(src_vrm: Path, dst_glb: Path, dst_physics: Path) -> None:
    gltf, bin_data = ovc.read_glb(src_vrm)
    vrm_ext = gltf.get("extensions", {}).pop("VRM", {})

    # Strip VRM from extensionsUsed / extensionsRequired
    if "extensionsUsed" in gltf:
        gltf["extensionsUsed"] = [e for e in gltf["extensionsUsed"] if e != "VRM"]
        if not gltf["extensionsUsed"]:
            gltf.pop("extensionsUsed", None)
    if "extensionsRequired" in gltf:
        gltf["extensionsRequired"] = [e for e in gltf["extensionsRequired"] if e != "VRM"]
        if not gltf["extensionsRequired"]:
            gltf.pop("extensionsRequired", None)
    if not gltf.get("extensions"):
        gltf.pop("extensions", None)

    # 1. Humanoid bone map
    humanoid_map: dict[str, int] = {}
    for hb in vrm_ext.get("humanoid", {}).get("humanBones", []):
        bname = _normalize_bone_name(hb.get("bone", ""))
        nidx = hb.get("node")
        if bname and isinstance(nidx, int):
            humanoid_map[bname] = nidx

    # 2. BlendShape group bindings
    blend_groups: list[dict] = []
    for bg in vrm_ext.get("blendShapeMaster", {}).get("blendShapeGroups", []):
        gname = bg.get("name", "")
        binds = bg.get("binds", [])
        if gname and binds:
            blend_groups.append({"name": gname, "binds": binds})

    # 3. Materials -> standard glTF 2.0 PBR + extras.iroha_material
    mtoon_props = vrm_ext.get("materialProperties", [])
    for mi, mat in enumerate(gltf.get("materials", [])):
        pbr = mat.setdefault("pbrMetallicRoughness", {})
        base_col = list(pbr.get("baseColorFactor", [1.0, 1.0, 1.0, 1.0]))
        alpha_mode = mat.get("alphaMode", "OPAQUE")
        mp = mtoon_props[mi] if mi < len(mtoon_props) else {}
        vp = mp.get("vectorProperties", {})
        fp = mp.get("floatProperties", {})
        tp = mp.get("textureProperties", {})

        if "_Color" in vp and len(vp["_Color"]) >= 4:
            base_col = [float(x) for x in vp["_Color"][:4]]
            pbr["baseColorFactor"] = base_col
        shade_col = [float(x) for x in vp.get("_ShadeColor", [c * 0.78 for c in base_col[:3]] + [1.0])[:4]]
        rim_col = [float(x) for x in vp.get("_RimColor", [0.0, 0.0, 0.0, 1.0])[:4]]
        emissive_col = [float(x) for x in vp.get("_EmissionColor", [0.0, 0.0, 0.0, 1.0])[:4]]
        # In VRoid MToon, _EmissionColor is often [1,1,1,1] multiplied by an all-black _EmissionMap
        if "_EmissionMap" in tp and isinstance(tp["_EmissionMap"], int):
            em_tex = gltf.get("textures", [])[tp["_EmissionMap"]]
            em_img = gltf.get("images", [])[em_tex["source"]]
            if "bufferView" in em_img:
                bv = gltf["bufferViews"][em_img["bufferView"]]
                raw_img = bytes(bin_data[bv.get("byteOffset", 0) : bv.get("byteOffset", 0) + bv["byteLength"]])
                # Decode PNG via PIL if available to check all-black emission map
                try:
                    import io
                    from PIL import Image
                    arr = __import__("numpy").array(Image.open(io.BytesIO(raw_img)).convert("RGB"))
                    if arr.max() == 0:
                        emissive_col = [0.0, 0.0, 0.0, 1.0]
                except Exception:
                    pass
        elif "emissiveTexture" not in mat:
            # Standard glTF emissiveFactor is authoritative when no _EmissionMap
            ef = mat.get("emissiveFactor", [0.0, 0.0, 0.0])
            if max(ef) <= 1e-4:
                emissive_col = [0.0, 0.0, 0.0, 1.0]

        if "_MainTex" in tp and isinstance(tp["_MainTex"], int):
            pbr["baseColorTexture"] = {"index": tp["_MainTex"]}

        is_pbr = "tripo_mat" in mat.get("name", "").lower()
        info = _classify_material(mat.get("name", ""), alpha_mode, is_pbr)
        pbr["metallicFactor"] = float(pbr.get("metallicFactor", info["metallic"]))
        pbr["roughnessFactor"] = float(info["roughness"])
        if any(c > 1e-4 for c in emissive_col[:3]):
            mat["emissiveFactor"] = emissive_col[:3]

        mat_extras = mat.setdefault("extras", {})
        mat_extras["iroha_material"] = {
            "kind": info["kind"],
            "kind_name": info["kind_name"],
            "shade_color": shade_col,
            "rim_color": rim_col,
            "emissive_color": emissive_col,
            "shade_shift": float(fp.get("_ShadeShift", -0.05)),
            "shade_toony": float(fp.get("_ShadeToony", 0.90)),
            "rim_power": float(fp.get("_RimLightingMix", 4.0)) if fp.get("_RimFresnelPower") is None else float(fp.get("_RimFresnelPower", 4.0)),
            "outline_width": info["outline_width"],
            "rim_boost": info["rim_boost"],
            "hair_spec": info["hair_spec"],
            "shade_tex": tp.get("_ShadeTexture"),
        }

    # 4. Secondary spring bones + colliders (excluding WideSleeves which uses XPBD ClothSim)
    sec_src = vrm_ext.get("secondaryAnimation", {})
    sec_out = {
        "boneGroups": [
            bg for bg in sec_src.get("boneGroups", [])
            if "widesleeve" not in bg.get("comment", "").lower()
        ],
        "colliderGroups": sec_src.get("colliderGroups", []),
    }

    gltf.setdefault("asset", {})["generator"] = "AetherLab glTF 2.0 Character Exporter (Pure PBR + MicroDyn)"
    root_extras = gltf.setdefault("extras", {})
    root_extras["iroha_humanoid"] = humanoid_map
    root_extras["iroha_blendshapes"] = blend_groups
    root_extras["iroha_secondary"] = sec_out

    # 5. Rebuild IrohaWideSleeves as clean 16x28 parametric tailored kimono sleeves
    sl_out_tris, sl_in_tris = build_tailored_kimono_sleeves(gltf, bin_data, humanoid_map)

    ovc.write_glb(dst_glb, gltf, bin_data)

    physics_doc = {
        "schema": "iroha.character.physics.v1",
        "model_file": dst_glb.name,
        "coordinate_system": "glTF_Y_up_mounted_Z_up_in_MicroDyn",
        "body_mass_kg": 52.0,
        "humanoid": humanoid_map,
        "blendshapes": blend_groups,
        "cloth_zones": {
            "sleeves": {
                "mesh": "IrohaWideSleeves",
                "topology": "20x32_parametric_kimono_marumi",
                "outer_tris": sl_out_tris,
                "inner_tris": sl_in_tris,
                "solver": "xpbd_silky_single_shell",
                "substeps_active": 6,
            },
            "skirt": {"mesh": "IrohaSoftSkirt", "solver": "xpbd_woven", "substeps_active": 6},
        },
        "secondaryAnimation": sec_out,
    }
    dst_physics.write_text(json.dumps(physics_doc, indent=2, ensure_ascii=False), encoding="utf-8")

    # Verify zero VRM extension remains
    chk_gltf, _ = ovc.read_glb(dst_glb)
    assert "VRM" not in chk_gltf.get("extensions", {}), "VRM extension still present!"
    assert "VRM" not in chk_gltf.get("extensionsUsed", []), "VRM still in extensionsUsed!"
    print(f"Exported pure glTF 2.0 GLB -> {dst_glb} ({dst_glb.stat().st_size / 1e6:.2f} MB)")
    print(f"Rebuilt Tailored Sleeves   -> {sl_out_tris} outer + {sl_in_tris} inner tris (20x32 regular grid)")
    print(f"Exported physics metadata  -> {dst_physics} ({len(humanoid_map)} humanoid bones, {len(sec_out['boneGroups'])} spring groups)")


if __name__ == "__main__":
    models_dir = Path(__file__).resolve().parent.parent / "assets" / "models"
    export_gltf_character(
        models_dir / "iroha_softcloth.vrm",
        models_dir / "iroha_pbr.glb",
        models_dir / "iroha_pbr.physics.json",
    )
