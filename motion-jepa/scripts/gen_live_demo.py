#!/usr/bin/env python3
"""Generate 30 FPS VRM pose sequences using Constrained RAG-JEPA V2 for live Godot 3D preview."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from motion_jepa.constrained_sampler import ConstrainedMotionSampler
from motion_jepa.face_head import VROID_FACE_16_NAMES
from motion_jepa.retarget import motion272_to_vrm_pose

PRESETS = [
    ("walk", "a person walks forward gracefully in a straight line", [0.0, 0.25, 0.0]),
    ("wave", "a person raises their right arm and performs a quick waving", [0.0, 0.0, 0.0]),
    ("turn", "a person turns to the left slowly and takes a few gentle steps", [-0.12, 0.14, 0.28]),
    ("squat", "a person squats down upright with hands down and stands back up", [0.0, 0.0, 0.0]),
]


def encode_texts(texts: list[str], model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> np.ndarray:
    tok = AutoTokenizer.from_pretrained(model_name)
    enc = AutoModel.from_pretrained(model_name).eval()
    with torch.no_grad():
        inputs = tok(texts, padding=True, truncation=True, max_length=64, return_tensors="pt")
        out = enc(**inputs).last_hidden_state
        mask = inputs["attention_mask"].unsqueeze(-1).float()
        pooled = (out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
        pooled = torch.nn.functional.normalize(pooled, p=2, dim=-1)
        return pooled.numpy().astype(np.float32)


def find_standing_context(data_dir: Path) -> np.ndarray:
    val_ids = [l.strip() for l in (data_dir / "split/val.txt").read_text().splitlines() if l.strip()]
    motion_map = {p.stem: p for p in (data_dir / "motion_data").rglob("*.npy")}
    best_ctx, best_speed = None, 1e9
    for cid in val_ids[:120]:
        p = motion_map.get(cid)
        if p is None:
            continue
        arr = np.load(p).astype(np.float32)
        if arr.shape[0] < 24:
            continue
        ctx = arr[:16]
        rhand_x = abs(float(ctx[-1, 8 + 21 * 3]))
        rhand_y = float(ctx[-1, 8 + 21 * 3 + 1])
        lhand_x = abs(float(ctx[-1, 8 + 20 * 3]))
        if float(ctx[:, 9].mean()) > 0.85 and rhand_x < 0.35 and lhand_x < 0.35 and rhand_y < 1.05:
            spd = float(np.linalg.norm(ctx[:, 0:2], axis=-1).mean())
            if spd < best_speed:
                best_speed = spd
                best_ctx = ctx
    assert best_ctx is not None
    return best_ctx


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--intent", type=str, default="", help="Custom intent text; omit for all 4 presets.")
    parser.add_argument("--goal", type=float, nargs=3, default=[0.0, 0.25, 0.0], metavar=("DX", "DZ", "DYAW"))
    parser.add_argument("--frames", type=int, default=96)
    parser.add_argument("--out", type=Path, default=Path("/tmp/jepa_live_demo.json"))
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    data_dir = root / "data" / "humanml3d_272"
    v2_dir = root / "outputs" / "v3_graceful"
    sampler = ConstrainedMotionSampler(
        ckpt_path=v2_dir / "checkpoints" / "best.pt",
        ref_index_path=v2_dir / "ref_latent_index.pt",
        device="cpu",
    )

    mean = np.load(data_dir / "mean_std" / "Mean.npy").astype(np.float32)
    std = np.clip(np.load(data_dir / "mean_std" / "Std.npy").astype(np.float32), 1e-4, None)
    mean = np.where(np.isfinite(mean), mean, 0.0).astype(np.float32)

    raw_ctx = find_standing_context(data_dir)
    norm_ctx_init = ((raw_ctx - mean) / std).astype(np.float32)
    start_hips_y = float(raw_ctx[-1, 9])

    specs = [("custom", args.intent.strip(), list(args.goal))] if args.intent.strip() else PRESETS
    embs = encode_texts([s[1] for s in specs])

    payload = {"fps": 24.0, "model": "rag_jepa_v2_constrained", "sequences": []}
    for i, (name, caption, goal) in enumerate(specs):
        full_raw, _, full_bs, full_gz, ref_cap, lat_ms = sampler.rollout_with_face(
            norm_ctx_init=norm_ctx_init,
            text_emb=embs[i : i + 1],
            spatial_goal=np.array([goal], dtype=np.float32),
            mean=mean,
            std=std,
            n_frames=args.frames,
            seed=42,
        )
        cum_x, cum_z, cum_yaw = 0.0, 0.0, 0.0
        frames_out = []
        for f in range(full_raw.shape[0]):
            p = motion272_to_vrm_pose(full_raw[f])
            vx, vz = p["root_vel_xz"]
            c, s = np.cos(cum_yaw), np.sin(cum_yaw)
            cum_x += c * vx - s * vz
            cum_z += s * vx + c * vz
            cum_yaw += p["delta_yaw_rad"]
            p["cum_pos"] = [round(float(cum_x), 4), round(float(p["hips_y"] - start_hips_y), 4), round(float(cum_z), 4)]
            p["cum_yaw_rad"] = round(float(cum_yaw), 4)
            p["face_bs"] = {
                bs_name: round(float(full_bs[f, j]), 4)
                for j, bs_name in enumerate(VROID_FACE_16_NAMES)
            }
            p["gaze"] = [round(float(full_gz[f, 0]), 4), round(float(full_gz[f, 1]), 4)]
            frames_out.append(p)
        payload["sequences"].append({"name": name, "caption": caption, "frames": frames_out})
        print(f"[demo:constrained] '{name}' ({len(frames_out)}f, {lat_ms:.1f}ms/chunk) | ref='{ref_cap[:45]}'")

    args.out.write_text(json.dumps(payload), encoding="utf-8")
    print(f"[demo] Saved -> {args.out}")


if __name__ == "__main__":
    main()
