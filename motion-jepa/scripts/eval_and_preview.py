#!/usr/bin/env python3
"""Quantitative 4-intent rollout evaluation + VRM preview export (Constrained RAG-JEPA V2)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from motion_jepa.constrained_sampler import ConstrainedMotionSampler
from motion_jepa.face_head import VROID_FACE_16_NAMES
from motion_jepa.retarget import SMPL_FOOT_JOINTS, motion272_to_vrm_pose

INTENTS = [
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


def find_standing_context(data_dir: Path) -> tuple[str, np.ndarray]:
    val_ids = [l.strip() for l in (data_dir / "split/val.txt").read_text().splitlines() if l.strip()]
    motion_map = {p.stem: p for p in (data_dir / "motion_data").rglob("*.npy")}
    best_id, best_ctx, best_score = "", None, 1e9
    for cid in val_ids[:120]:
        p = motion_map.get(cid)
        if p is None:
            continue
        arr = np.load(p).astype(np.float32)
        if arr.shape[0] < 24:
            continue
        ctx = arr[:16]
        hips_y = float(ctx[:, 9].mean())
        rhand_x = abs(float(ctx[-1, 8 + 21 * 3]))
        rhand_y = float(ctx[-1, 8 + 21 * 3 + 1])
        lhand_x = abs(float(ctx[-1, 8 + 20 * 3]))
        speed = float(np.linalg.norm(ctx[:, 0:2], axis=-1).mean())
        if hips_y > 0.85 and rhand_x < 0.35 and lhand_x < 0.35 and rhand_y < 1.05 and speed < best_score:
            best_score = speed
            best_id, best_ctx = cid, ctx
    assert best_ctx is not None
    return best_id, best_ctx


def main() -> None:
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

    clip_id, raw_ctx = find_standing_context(data_dir)
    norm_ctx_init = ((raw_ctx - mean) / std).astype(np.float32)
    text_embs = encode_texts([t for _, t, _ in INTENTS])

    trajectories: dict[str, np.ndarray] = {}
    preview_payload: dict[str, list[dict]] = {}

    print(f"Constrained RAG-JEPA V2 | Start clip={clip_id}, hips_y={raw_ctx[-1, 9]:.3f}m, rhand_y={raw_ctx[-1, 8 + 21*3 + 1]:.3f}m")
    for idx, (name, _, goal) in enumerate(INTENTS):
        txt_vec = text_embs[idx : idx + 1]
        goal_vec = np.array([goal], dtype=np.float32)
        full_raw, full_fc, full_bs, full_gz, ref_cap, lat_ms = sampler.rollout_with_face(
            norm_ctx_init=norm_ctx_init,
            text_emb=txt_vec,
            spatial_goal=goal_vec,
            mean=mean,
            std=std,
            n_frames=64,
            seed=42,
        )
        trajectories[name] = full_raw

        dx, dz = float(full_raw[:, 0].sum()), float(full_raw[:, 1].sum())
        poses = [motion272_to_vrm_pose(full_raw[f]) for f in range(full_raw.shape[0])]
        total_yaw_deg = float(np.degrees(sum(p["delta_yaw_rad"] for p in poses)))

        pos = full_raw[:, 8:74].reshape(64, 22, 3)
        vel = full_raw[:, 74:140].reshape(64, 22, 3)
        rhand_lift = float(pos[:, 21, 1].max() - raw_ctx[-1, 8 + 21 * 3 + 1])
        hips_drop = float(pos[:, 0, 1].min() - raw_ctx[-1, 9])
        head_fwd = float((pos[:, 15, 2] - pos[:, 0, 2]).max())
        knee_w = float(np.abs(pos[:, 4, 0] - pos[:, 5, 0]).max())
        max_spd = float(np.linalg.norm(full_raw[:, 0:2], axis=-1).max())

        foot_spd = np.linalg.norm(vel[:, list(SMPL_FOOT_JOINTS), :], axis=-1)
        contact_mask = full_fc > 0.5
        skate = float(foot_spd[contact_mask].mean()) if np.any(contact_mask) else 0.0

        print(
            f"  [{name:5s}] disp=({dx:+.2f}m,{dz:+.2f}m) max_spd={max_spd:.4f}m/f yaw={total_yaw_deg:+5.1f}deg "
            f"rhand_lift={rhand_lift:+.3f}m hips_drop={hips_drop:+.3f}m head_fwd={head_fwd:+.2f}m knee_w={knee_w:.2f}m "
            f"skate={skate:.4f}m/f lat={lat_ms:.2f}ms | ref='{ref_cap[:42]}'"
        )

        cum_x, cum_z, cum_yaw = 0.0, 0.0, 0.0
        keyframes = []
        target_frames = {0, 15, 30, 45, 60}
        for f, p in enumerate(poses):
            vx, vz = p["root_vel_xz"]
            c, s = np.cos(cum_yaw), np.sin(cum_yaw)
            cum_x += c * vx - s * vz
            cum_z += s * vx + c * vz
            cum_yaw += p["delta_yaw_rad"]
            if f in target_frames:
                p_out = dict(p)
                p_out["frame"] = f
                p_out["cum_pos"] = [round(float(cum_x), 4), round(float(p["hips_y"] - raw_ctx[-1, 9]), 4), round(float(cum_z), 4)]
                p_out["cum_yaw_rad"] = round(float(cum_yaw), 4)
                p_out["face_bs"] = {
                    bs_name: round(float(full_bs[f, j]), 4)
                    for j, bs_name in enumerate(VROID_FACE_16_NAMES)
                }
                p_out["gaze"] = [round(float(full_gz[f, 0]), 4), round(float(full_gz[f, 1]), 4)]
                keyframes.append(p_out)
        preview_payload[name] = keyframes

    names = [n for n, _, _ in INTENTS]
    divs = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            d = float(np.sqrt(np.mean((trajectories[names[i]][:, 140:272] - trajectories[names[j]][:, 140:272]) ** 2)))
            divs.append(f"{names[i]}-{names[j]}={d:.3f}")
    print("Pairwise 6D-rot RMS divergence:", ", ".join(divs))

    out_json = Path("/tmp/jepa_vrm_preview.json")
    out_json.write_text(json.dumps(preview_payload), encoding="utf-8")
    print(f"Wrote {out_json}")


if __name__ == "__main__":
    main()
