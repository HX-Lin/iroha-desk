#!/usr/bin/env python3
"""Render real Dual-View RGB (128x128x3 x 2, NO Depth!) + Tactile observations via Rust wgpu."""
from __future__ import annotations

import json
import struct
import subprocess
import zlib
from pathlib import Path

import numpy as np


def _save_rgb_png(path: Path, rgb: np.ndarray) -> None:
    h, w, _ = rgb.shape
    raw_rows = b"".join(b"\x00" + rgb[y].tobytes() for y in range(h))

    def _chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", zlib.compress(raw_rows, 6)) + _chunk(b"IEND", b"")
    path.write_bytes(png)

VRM_BONES_22: list[str] = [
    "Hips",
    "LeftUpperLeg",
    "RightUpperLeg",
    "Spine",
    "LeftLowerLeg",
    "RightLowerLeg",
    "Chest",
    "LeftFoot",
    "RightFoot",
    "UpperChest",
    "LeftToes",
    "RightToes",
    "Neck",
    "LeftShoulder",
    "RightShoulder",
    "Head",
    "LeftUpperArm",
    "RightUpperArm",
    "LeftLowerArm",
    "RightLowerArm",
    "LeftHand",
    "RightHand",
]


def _rot6d_to_matrix(rot6d: np.ndarray) -> np.ndarray:
    a1 = rot6d[..., 0:3]
    a2 = rot6d[..., 3:6]
    b1 = a1 / (np.linalg.norm(a1, axis=-1, keepdims=True) + 1e-8)
    proj = np.sum(b1 * a2, axis=-1, keepdims=True) * b1
    b2 = a2 - proj
    b2 = b2 / (np.linalg.norm(b2, axis=-1, keepdims=True) + 1e-8)
    b3 = np.cross(b1, b2, axis=-1)
    return np.stack((b1, b2, b3), axis=-2)


def _matrix_to_quat_xyzw(mat: np.ndarray) -> np.ndarray:
    m = np.asarray(mat, dtype=np.float64)
    shape = m.shape[:-2]
    m = m.reshape(-1, 3, 3)
    quats = np.empty((m.shape[0], 4), dtype=np.float32)
    for i in range(m.shape[0]):
        r = m[i]
        tr = r[0, 0] + r[1, 1] + r[2, 2]
        if tr > 0.0:
            s = np.sqrt(tr + 1.0) * 2.0
            w = 0.25 * s
            x = (r[2, 1] - r[1, 2]) / s
            y = (r[0, 2] - r[2, 0]) / s
            z = (r[1, 0] - r[0, 1]) / s
        elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
            s = np.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2]) * 2.0
            w = (r[2, 1] - r[1, 2]) / s
            x = 0.25 * s
            y = (r[0, 1] + r[1, 0]) / s
            z = (r[0, 2] + r[2, 0]) / s
        elif r[1, 1] > r[2, 2]:
            s = np.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2]) * 2.0
            w = (r[0, 2] - r[2, 0]) / s
            x = (r[0, 1] + r[1, 0]) / s
            y = 0.25 * s
            z = (r[1, 2] + r[2, 1]) / s
        else:
            s = np.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1]) * 2.0
            w = (r[1, 0] - r[0, 1]) / s
            x = (r[0, 2] + r[2, 0]) / s
            y = (r[1, 2] + r[2, 1]) / s
            z = 0.25 * s
        q = np.array([x, y, z, w], dtype=np.float64)
        q /= np.linalg.norm(q) + 1e-12
        quats[i] = q.astype(np.float32)
    return quats.reshape(*shape, 4)


def _motion_to_clip(arr: np.ndarray, intent: str) -> dict:
    t_len = arr.shape[0]
    body_mats = _rot6d_to_matrix(arr[:, 140:272].reshape(t_len, 22, 6))
    body_quats = _matrix_to_quat_xyzw(body_mats)
    body_quats[:, :, 0] = -body_quats[:, :, 0]
    body_quats[:, :, 2] = -body_quats[:, :, 2]
    frames = []
    for f in range(t_len):
        frames.append(
            {
                "p": [0.0, 0.0, 0.0],
                "y": 0.0,
                "b": [round(float(v), 4) for v in body_quats[f].reshape(-1)],
            }
        )
    return {
        "intent": intent,
        "fps": 30.0,
        "bone_names": VRM_BONES_22,
        "face_names": [],
        "frames": frames,
    }


def _read_obs_bin(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    raw = path.read_bytes()
    n = struct.unpack_from("<I", raw, 0)[0]
    off = 4
    tac_bytes = n * 16 * 4
    tactile = np.frombuffer(raw, dtype="<f4", count=n * 16, offset=off).reshape(n, 16).copy()
    off += tac_bytes
    rgb_bytes = n * 128 * 128 * 3
    front = np.frombuffer(raw, dtype=np.uint8, count=rgb_bytes, offset=off).reshape(n, 128, 128, 3).copy()
    off += rgb_bytes
    side = np.frombuffer(raw, dtype=np.uint8, count=rgb_bytes, offset=off).reshape(n, 128, 128, 3).copy()
    return tactile, front, side


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    monorepo = root.parent
    mm_dir = root / "data" / "multimodal_v4"
    out_dir = root / "data" / "v5_obs"
    out_dir.mkdir(parents=True, exist_ok=True)

    train_manifest = json.loads((mm_dir / "manifest_train.json").read_text(encoding="utf-8"))
    val_manifest = json.loads((mm_dir / "manifest_val.json").read_text(encoding="utf-8"))

    kt_back_train = [e for e in train_manifest if e.get("id", "").startswith("keytar_sling_back")][:26]
    kt_front_train = [e for e in train_manifest if e.get("id", "").startswith("keytar_sling_front")][:26]
    kt_back_val = [e for e in val_manifest if e.get("id", "").startswith("keytar_sling_back")][:6]
    kt_front_val = [e for e in val_manifest if e.get("id", "").startswith("keytar_sling_front")][:6]

    other_train = [e for e in train_manifest if not str(e.get("id", "")).startswith("keytar_sling")][:32]
    other_val = [e for e in val_manifest if not str(e.get("id", "")).startswith("keytar_sling")][:8]

    selected: list[tuple[str, dict, float, str]] = []
    # Include s=0.0/0.25/0.50 recovery variants for Back and s=1.0/0.75/0.50 for Front
    for idx, e in enumerate(kt_back_train):
        s0 = [0.0, 0.0, 0.25, 0.50][idx % 4]
        selected.append((f"train_kt_back_{idx:03d}", e, s0, "train"))
    for idx, e in enumerate(kt_front_train):
        s0 = [1.0, 1.0, 0.75, 0.50][idx % 4]
        selected.append((f"train_kt_front_{idx:03d}", e, s0, "train"))
    for idx, e in enumerate(kt_back_val):
        s0 = [0.0, 0.25][idx % 2]
        selected.append((f"val_kt_back_{idx:03d}", e, s0, "val"))
    for idx, e in enumerate(kt_front_val):
        s0 = [1.0, 0.75][idx % 2]
        selected.append((f"val_kt_front_{idx:03d}", e, s0, "val"))
    for idx, e in enumerate(other_train):
        s0 = 1.0 if idx % 3 == 0 else 0.0
        selected.append((f"train_other_{idx:03d}", e, s0, "train"))
    for idx, e in enumerate(other_val):
        s0 = 1.0 if idx % 2 == 0 else 0.0
        selected.append((f"val_other_{idx:03d}", e, s0, "val"))

    capture_reqs = []
    episodes_index = []
    for ep_id, entry, init_s, split in selected:
        m_path = (mm_dir / entry["motion_path"]).resolve()
        arr = np.load(m_path).astype(np.float32)
        if arr.shape[0] < 48:
            continue
        arr = arr[:96]
        eid = str(entry.get("id", ""))
        intent = "sling_keytar_back" if "back" in eid else ("sling_keytar_front" if "front" in eid else "motion")
        clip = _motion_to_clip(arr, intent)
        capture_reqs.append(
            {
                "id": ep_id,
                "intent": intent,
                "init_s": float(init_s),
                "clip": clip,
            }
        )
        episodes_index.append(
            {
                "id": ep_id,
                "split": split,
                "intent": intent,
                "init_s": float(init_s),
                "n_frames": int(arr.shape[0]),
                "motion_path": str(m_path),
                "face_path": str((mm_dir / entry["face_path"]).resolve()) if entry.get("has_face") else "",
                "has_face": bool(entry.get("has_face", False)),
                "captions": entry.get("captions", [""]),
                "emotion": entry.get("emotion", "neutral"),
                "spatial_goal": entry.get("spatial_goal", [0.0, 0.0, 0.0]),
                "obs_file": f"{ep_id}.obs.bin",
            }
        )

    clips_json = Path("/tmp/v5_capture_clips.json")
    clips_json.write_text(json.dumps(capture_reqs), encoding="utf-8")

    avatar_bin = monorepo / "avatar-rust" / "target" / "release" / "iroha-avatar"
    cmd = [
        str(avatar_bin),
        "--mode",
        "capture-v5-obs",
        "--clips",
        str(clips_json),
        "--out-dir",
        str(out_dir),
    ]
    print(f"Capturing {len(capture_reqs)} real Dual-View RGB + Tactile episodes via Rust wgpu...", flush=True)
    subprocess.run(cmd, cwd=str(monorepo / "avatar-rust"), check=True)

    (out_dir / "episodes_index.json").write_text(json.dumps(episodes_index, indent=2), encoding="utf-8")
    print(f"Saved episodes_index.json ({len(episodes_index)} episodes) -> {out_dir}")

    # Build 2x4 contact sheet for visual verification
    sample_ids = [ep["id"] for ep in episodes_index if ep["intent"] == "sling_keytar_back"][:2] + [
        ep["id"] for ep in episodes_index if ep["intent"] == "sling_keytar_front"
    ][:2]
    sheet = np.full((2 * 128, 4 * 128, 3), 24, dtype=np.uint8)
    for col, eid in enumerate(sample_ids):
        tac, fr, sd = _read_obs_bin(out_dir / f"{eid}.obs.bin")
        mid = min(len(tac) - 1, 24)
        sheet[0:128, col * 128 : (col + 1) * 128] = fr[mid]
        sheet[128:256, col * 128 : (col + 1) * 128] = sd[mid]
    scratch = Path("/home/lin/.gemini/antigravity-cli/brain/32f82ad8-ff00-416d-8b7e-dda972c95c28/scratch/v5_dual_view_samples.png")
    scratch.parent.mkdir(parents=True, exist_ok=True)
    _save_rgb_png(scratch, sheet)
    print(f"Saved sample contact sheet -> {scratch}")


if __name__ == "__main__":
    main()
