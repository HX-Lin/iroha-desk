#!/usr/bin/env python3
"""Generate synthetic Motion-JEPA 272-dim dataset from Tencent-Hunyuan/HY-Motion-1.0 (1.0B Standard)."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import struct
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

from motion_jepa.face_head import SMPL22_PARENTS, beat2_smplx_to_272
from motion_jepa.retarget import SMPL22_TO_VRM_BONES, enforce_anatomical_leg_dof, rot6d_to_matrix


def check_motion_272_quality(
    arr: np.ndarray,
    *,
    min_frames: int = 24,
    min_hips_y: float = 0.55,
    max_hips_y: float = 1.35,
    max_step_deg: float = 45.0,
    min_active_deg: float = 1.5,
) -> tuple[bool, str]:
    """Biomechanical quality gate for [T, 272] motion sequences."""
    if arr.ndim != 2 or arr.shape[1] != 272:
        return False, f"bad_shape:{arr.shape}"
    if arr.shape[0] < min_frames:
        return False, f"too_short:{arr.shape[0]}"
    if not np.isfinite(arr).all():
        return False, "non_finite"

    hips_y = arr[:, 8 + 1]
    if float(hips_y.min()) < min_hips_y or float(hips_y.max()) > max_hips_y:
        return False, f"hips_y_out_of_range:[{hips_y.min():.3f},{hips_y.max():.3f}]"

    mats = rot6d_to_matrix(torch.from_numpy(arr[:, 140:272].reshape(-1, 22, 6)))  # [T, 22, 3, 3]
    if mats.shape[0] >= 2:
        rel = torch.matmul(mats[:-1].transpose(-1, -2), mats[1:])
        tr = rel[..., 0, 0] + rel[..., 1, 1] + rel[..., 2, 2]
        cos_ang = torch.clamp((tr - 1.0) * 0.5, -1.0 + 1e-6, 1.0 - 1e-6)
        ang_deg = torch.rad2deg(torch.acos(cos_ang))
        peak_step = float(ang_deg.max().item())
        if peak_step > max_step_deg:
            return False, f"angular_spike:{peak_step:.1f}deg"

        span_rel = torch.matmul(mats[0:1].transpose(-1, -2), mats[1:])
        span_tr = span_rel[..., 0, 0] + span_rel[..., 1, 1] + span_rel[..., 2, 2]
        span_deg = torch.rad2deg(torch.acos(torch.clamp((span_tr - 1.0) * 0.5, -1.0 + 1e-6, 1.0 - 1e-6)))
        if float(span_deg.max().item()) < min_active_deg:
            return False, f"frozen_clip:{span_deg.max().item():.2f}deg"

    return True, "ok"


_VRM_TO_GLB_NODE: dict[str, str] = {
    "Hips": "J_Bip_C_Hips",
    "LeftUpperLeg": "J_Bip_L_UpperLeg",
    "RightUpperLeg": "J_Bip_R_UpperLeg",
    "Spine": "J_Bip_C_Spine",
    "LeftLowerLeg": "J_Bip_L_LowerLeg",
    "RightLowerLeg": "J_Bip_R_LowerLeg",
    "Chest": "J_Bip_C_Chest",
    "LeftFoot": "J_Bip_L_Foot",
    "RightFoot": "J_Bip_R_Foot",
    "UpperChest": "J_Bip_C_UpperChest",
    "LeftToes": "J_Bip_L_ToeBase",
    "RightToes": "J_Bip_R_ToeBase",
    "Neck": "J_Bip_C_Neck",
    "LeftShoulder": "J_Bip_L_Shoulder",
    "RightShoulder": "J_Bip_R_Shoulder",
    "Head": "J_Bip_C_Head",
    "LeftUpperArm": "J_Bip_L_UpperArm",
    "RightUpperArm": "J_Bip_R_UpperArm",
    "LeftLowerArm": "J_Bip_L_LowerArm",
    "RightLowerArm": "J_Bip_R_LowerArm",
    "LeftHand": "J_Bip_L_Hand",
    "RightHand": "J_Bip_R_Hand",
}


def load_iroha_glb_smpl22_offsets(glb_path: Path, mean_272: np.ndarray) -> tuple[np.ndarray, float]:
    """Extract 22-joint rest bone offsets (in SMPL +Z-forward frame) and leg scale from iroha_pbr.glb."""
    data = glb_path.read_bytes()
    clen, _ = struct.unpack_from("<II", data, 12)
    gltf = json.loads(data[20 : 20 + clen])
    nodes = gltf["nodes"]
    by_name = {n.get("name"): i for i, n in enumerate(nodes) if n.get("name")}
    parent: dict[int, int] = {}
    for i, n in enumerate(nodes):
        for c in n.get("children", []):
            parent[c] = i

    def _q2m(q: list[float]) -> np.ndarray:
        x, y, z, w = q
        return np.array(
            [
                [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w), 0.0],
                [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w), 0.0],
                [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y), 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )

    glob: dict[int, np.ndarray] = {}

    def _get_g(i: int) -> np.ndarray:
        if i not in glob:
            n = nodes[i]
            if "matrix" in n:
                lm = np.array(n["matrix"], dtype=np.float64).reshape(4, 4).T
            else:
                t = n.get("translation", [0.0, 0.0, 0.0])
                r = n.get("rotation", [0.0, 0.0, 0.0, 1.0])
                s = n.get("scale", [1.0, 1.0, 1.0])
                lm = _q2m(r) @ np.diag([s[0], s[1], s[2], 1.0])
                lm[:3, 3] = t
            glob[i] = (_get_g(parent[i]) @ lm) if i in parent else lm
        return glob[i]

    pos_smpl = np.zeros((22, 3), dtype=np.float32)
    for j, vrm_name in enumerate(SMPL22_TO_VRM_BONES):
        glb_name = _VRM_TO_GLB_NODE[vrm_name]
        if glb_name not in by_name:
            raise KeyError(f"Missing bone {glb_name} in {glb_path}")
        v = _get_g(by_name[glb_name])[:3, 3]
        # Convert VRM (-Z forward, -X left, +Y up) -> SMPL/HumanML3D (+Z forward, +X left, +Y up)
        pos_smpl[j] = np.array([-v[0], v[1], -v[2]], dtype=np.float32)

    offsets = np.zeros((22, 3), dtype=np.float32)
    for j in range(1, 22):
        offsets[j] = pos_smpl[j] - pos_smpl[SMPL22_PARENTS[j]]

    pos_mean = np.asarray(mean_272[8:74], dtype=np.float32).reshape(22, 3)
    iroha_leg_h = float(pos_smpl[0, 1] - 0.5 * (pos_smpl[7, 1] + pos_smpl[8, 1]))
    mean_leg_h = float(pos_mean[0, 1] - 0.5 * (pos_mean[7, 1] + pos_mean[8, 1]))
    trans_scale = float(np.clip(iroha_leg_h / max(mean_leg_h, 0.30), 0.70, 1.30))
    return offsets, trans_scale


def npz_to_motion_272(
    npz_path: Path,
    mean_272: np.ndarray,
    skeleton_offsets: np.ndarray | None = None,
    trans_scale: float = 1.0,
) -> np.ndarray:
    """Convert a HY-Motion-1.0 SMPL-H .npz file into [T, 272] Motion-JEPA format."""
    with np.load(npz_path, allow_pickle=False) as z:
        poses = np.asarray(z["poses"], dtype=np.float32)
        trans = np.asarray(z["trans"], dtype=np.float32)
        if "Rh" in z and z["Rh"].shape == (poses.shape[0], 3):
            # Ensure root axis-angle is populated in poses[:, :3]
            if np.max(np.abs(poses[:, :3])) < 1e-6 and np.max(np.abs(z["Rh"])) > 1e-6:
                poses = poses.copy()
                poses[:, :3] = np.asarray(z["Rh"], dtype=np.float32)

    if poses.shape[1] < 66:
        raise ValueError(f"Expected poses dim >= 66, got {poses.shape}")
    m272 = beat2_smplx_to_272(
        poses[:, :66],
        trans,
        mean_272,
        skeleton_offsets=skeleton_offsets,
        trans_scale=trans_scale,
    )
    m272 = enforce_anatomical_leg_dof(m272)
    return m272.astype(np.float32)


def _encode_captions(captions: list[str], out_path: Path) -> dict[str, torch.Tensor]:
    tok = AutoTokenizer.from_pretrained("sentence-transformers/all-MiniLM-L6-v2")
    enc = AutoModel.from_pretrained("sentence-transformers/all-MiniLM-L6-v2").eval()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    enc = enc.to(device)
    mapping: dict[str, torch.Tensor] = {}
    with torch.no_grad():
        for i in range(0, len(captions), 128):
            chunk = captions[i : i + 128]
            inp = tok(chunk, padding=True, truncation=True, max_length=64, return_tensors="pt").to(device)
            out = enc(**inp).last_hidden_state
            mask = inp["attention_mask"].unsqueeze(-1).float()
            pooled = (out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
            pooled = F.normalize(pooled, p=2, dim=-1).cpu().to(torch.float16)
            for c, v in zip(chunk, pooled):
                mapping[c] = v
    torch.save(mapping, out_path)
    return mapping


def _merge_into_v4(root: Path, hy_dir: Path, hy_train: list[dict], hy_val: list[dict]) -> None:
    v4_dir = root / "data" / "multimodal_v4"
    g3_emb_path = root / "data" / "graceful_v3" / "captions_emb.pt"
    hy_emb_path = hy_dir / "captions_emb.pt"

    if g3_emb_path.exists() and hy_emb_path.exists():
        g3_emb = torch.load(g3_emb_path, map_location="cpu")
        hy_emb = torch.load(hy_emb_path, map_location="cpu")
        merged_emb = {**g3_emb, **hy_emb}
        torch.save(merged_emb, g3_emb_path)
        print(f"[hy-gen] Merged embeddings into {g3_emb_path} (total={len(merged_emb)})")

    for split, new_entries in (("train", hy_train), ("val", hy_val)):
        mpath = v4_dir / f"manifest_{split}.json"
        if not mpath.exists():
            continue
        bak = v4_dir / f"manifest_{split}.json.bak"
        if not bak.exists():
            shutil.copy2(mpath, bak)
        cur = json.loads(mpath.read_text(encoding="utf-8"))
        # Remove previous hymotion_1b entries to make merge idempotent
        cur = [e for e in cur if e.get("source") != "hymotion_1b"]
        for e in new_entries:
            cur.append(
                {
                    "id": e["id"],
                    "motion_path": f"../hymotion_1b/{e['path']}",
                    "audio_path": "",
                    "face_path": "",
                    "has_audio": False,
                    "has_face": False,
                    "emotion_id": int(e.get("emotion_id", 0)),
                    "captions": e["captions"],
                    "weight": 4.0,
                    "source": "hymotion_1b",
                }
            )
        mpath.write_text(json.dumps(cur, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[hy-gen] Merged {len(new_entries)} hymotion_1b entries into {mpath} (total={len(cur)})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate HY-Motion-1.0 (1.0B) synthetic dataset for Motion-JEPA")
    parser.add_argument("--prompts-json", default="scripts/hymotion_prompts.json")
    parser.add_argument("--max-prompts", type=int, default=0, help="0 = all prompts")
    parser.add_argument("--num-seeds", type=int, default=1)
    parser.add_argument("--cfg-scale", type=float, default=5.0)
    parser.add_argument("--only-ids", default="", help="Comma-separated prompt IDs to generate")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--skip-gen", action="store_true", help="Only convert existing raw .npz files")
    parser.add_argument("--merge-into-v4", action="store_true", help="Merge output into data/multimodal_v4")
    parser.add_argument(
        "--avatar-glb",
        default="",
        help="Optional .glb path for custom 22-joint skeleton (defaults to avatar-godot/assets/models/iroha_pbr.glb)",
    )
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    prompts_path = (root / args.prompts_json) if not Path(args.prompts_json).is_absolute() else Path(args.prompts_json)
    hy_repo = root / "third_party" / "HY-Motion-1.0"
    hy_py = hy_repo / ".venv" / "bin" / "python"
    out_dir = root / "data" / "hymotion_1b"
    raw_dir = out_dir / "raw_npz"
    mot_dir = out_dir / "motions"
    raw_dir.mkdir(parents=True, exist_ok=True)
    mot_dir.mkdir(parents=True, exist_ok=True)

    if not args.skip_gen:
        env = dict(os.environ)
        env["USE_HF_MODELS"] = "0"
        env["CUDA_VISIBLE_DEVICES"] = "0"
        env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
        env["PYTHONPATH"] = str(hy_repo)
        cmd = [
            str(hy_py),
            str(root / "scripts" / "_hymotion_worker.py"),
            "--prompts-json",
            str(prompts_path),
            "--out-dir",
            str(raw_dir),
            "--max-prompts",
            str(args.max_prompts),
            "--num-seeds",
            str(args.num_seeds),
            "--cfg-scale",
            str(args.cfg_scale),
        ]
        if args.only_ids.strip():
            cmd.extend(["--only-ids", args.only_ids.strip()])
        if args.resume:
            cmd.append("--resume")
        subprocess.run(cmd, cwd=str(hy_repo), env=env, check=True)

    mean_path = root / "data" / "graceful_v3" / "mean_std" / "Mean.npy"
    if not mean_path.exists():
        mean_path = root / "data" / "humanml3d_272" / "mean_std" / "Mean.npy"
    mean_272 = np.load(mean_path).astype(np.float32)

    glb_path = (
        Path(args.avatar_glb)
        if args.avatar_glb.strip()
        else (root.parent / "avatar-godot" / "assets" / "models" / "iroha_pbr.glb")
    )
    skeleton_offsets: np.ndarray | None = None
    trans_scale = 1.0
    if glb_path.is_file():
        skeleton_offsets, trans_scale = load_iroha_glb_smpl22_offsets(glb_path, mean_272)
        hip_y = float(-np.sum(skeleton_offsets[[1, 4, 7], 1]))
        print(
            f"[hy-gen] Using Iroha 3D model skeleton ({glb_path.name}: 22 joints, "
            f"leg_h={hip_y:.3f}m, trans_scale={trans_scale:.3f})"
        )

    prompts = json.loads(prompts_path.read_text(encoding="utf-8"))
    prompt_meta: dict[str, dict[str, Any]] = {}
    default_prompts_path = root / "scripts" / "hymotion_prompts.json"
    if default_prompts_path.exists():
        for p in json.loads(default_prompts_path.read_text(encoding="utf-8")):
            prompt_meta[p["id"]] = p
    for p in prompts:
        prompt_meta[p["id"]] = p

    kept_entries: list[dict[str, Any]] = []
    rejected: list[tuple[str, str]] = []
    all_captions: set[str] = set()

    for npz_p in sorted(raw_dir.glob("*.npz")):
        stem = npz_p.stem  # e.g. wave_warm_01_000
        base_id = stem.rsplit("_", 1)[0]
        meta = prompt_meta.get(base_id)
        if meta is None:
            continue
        arr = npz_to_motion_272(
            npz_p,
            mean_272,
            skeleton_offsets=skeleton_offsets,
            trans_scale=trans_scale,
        )
        ok, reason = check_motion_272_quality(arr)
        if not ok:
            rejected.append((stem, reason))
            continue

        cid = f"hy1b_{stem}"
        np.save(mot_dir / f"{cid}.npy", arr)
        cap = meta["prompt"].strip()
        all_captions.add(cap)
        kept_entries.append(
            {
                "id": cid,
                "path": f"motions/{cid}.npy",
                "captions": [cap],
                "intent": meta.get("intent", "idle"),
                "emotion_id": int(meta.get("emotion_id", 0)),
                "weight": 4.0,
                "source": "hymotion_1b",
                "frames": int(arr.shape[0]),
            }
        )

    n_val = max(1, len(kept_entries) // 10) if len(kept_entries) >= 6 else 0
    val_entries = kept_entries[-n_val:] if n_val > 0 else []
    train_entries = kept_entries[: len(kept_entries) - n_val]

    (out_dir / "manifest_train.json").write_text(json.dumps(train_entries, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "manifest_val.json").write_text(json.dumps(val_entries, ensure_ascii=False, indent=2), encoding="utf-8")
    if all_captions:
        _encode_captions(sorted(all_captions), out_dir / "captions_emb.pt")

    print(
        f"[hy-gen] Converted {len(kept_entries)} valid clips (train={len(train_entries)}, val={len(val_entries)}), "
        f"rejected={len(rejected)}: {rejected[:5]}"
    )

    if args.merge_into_v4 and kept_entries:
        _merge_into_v4(root, out_dir, train_entries, val_entries)


if __name__ == "__main__":
    main()
