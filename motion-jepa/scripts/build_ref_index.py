#!/usr/bin/env python3
"""Build a curated graceful multi-chunk reference latent index (5 consecutive windows) for RAG-JEPA V3."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from motion_jepa.model import NanoMotionJEPA, NanoMotionJEPAConfig
from motion_jepa.retarget import rot6d_to_matrix


def _compute_goal(raw_fut: np.ndarray) -> np.ndarray:
    disp_xz = raw_fut[:, 0:2].sum(axis=0)
    mats = rot6d_to_matrix(torch.from_numpy(raw_fut[:, 2:8])).numpy()
    dyaw = np.arctan2(mats[:, 0, 2], mats[:, 2, 2]).sum()
    return np.array(
        [
            np.clip(disp_xz[0] / 2.0, -1.0, 1.0),
            np.clip(disp_xz[1] / 2.0, -1.0, 1.0),
            np.clip(dyaw / np.pi, -1.0, 1.0),
        ],
        dtype=np.float32,
    )


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, default=root / "outputs" / "v3_graceful")
    parser.add_argument("--graceful-dir", type=Path, default=root / "data" / "graceful_v3")
    args = parser.parse_args()

    out_dir = args.model_dir
    data_dir = args.graceful_dir
    ckpt_path = out_dir / "checkpoints" / "best.pt"
    out_path = out_dir / "ref_latent_index.pt"

    state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    cfg = NanoMotionJEPAConfig(**state["cfg"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = NanoMotionJEPA(cfg).to(device).eval()
    model.load_state_dict(state["model"])

    mean = np.load(data_dir / "mean_std" / "Mean.npy").astype(np.float32)
    std = np.clip(np.load(data_dir / "mean_std" / "Std.npy").astype(np.float32), 1e-4, None)
    mean = np.where(np.isfinite(mean), mean, 0.0).astype(np.float32)

    text_embs_map: dict[str, torch.Tensor] = torch.load(
        data_dir / "text_embeddings.pt", map_location="cpu", weights_only=True
    )
    manifest = json.loads((data_dir / "manifest_train.json").read_text(encoding="utf-8"))
    lively_kws = ("dance", "dancing", "salsa", "waltz", "twirl", "guitar", "clap", "music", "bounce", "cheer")

    def _priority(e: dict) -> int:
        tag = str(e.get("tag", ""))
        cap_low = " ".join(e.get("captions", [])).lower()
        if tag.startswith("golden_") or any(k in cap_low for k in lively_kws):
            return 0
        if e.get("source") == "beat2_female":
            return 1
        return 2

    manifest.sort(key=_priority)

    max_refs = 2500
    n_chunks = 5
    stride = 16
    span = cfg.fut_frames + (n_chunks - 1) * stride  # 96 frames = 3.2s
    n_tok = cfg.fut_frames // cfg.patch_size

    seq_windows = []
    txt_vecs = []
    goals = []
    start_poses = []
    captions = []
    head_fwd_list = []
    knee_width_list = []
    hand_max_list = []

    for entry in manifest:
        if len(captions) >= max_refs:
            break
        caps = [c for c in entry.get("captions", []) if c in text_embs_map]
        if not caps:
            continue
        cap = caps[0]
        arr = np.load(data_dir / entry["path"]).astype(np.float32)
        if arr.shape[0] < span + 8:
            continue

        vel = np.linalg.norm(arr[:, 74:140].reshape(arr.shape[0], 22, 3), axis=-1).mean(axis=-1)
        best_s, best_v = 8, -1.0
        for s in range(8, arr.shape[0] - span + 1, 8):
            v = float(vel[s : s + span].mean())
            if v > best_v:
                best_v = v
                best_s = s
        if best_v < 0.003:
            continue

        raw_span = arr[best_s : best_s + span]
        pos = raw_span[:, 8:74].reshape(span, 22, 3)
        head_fwd_max = float((pos[:, 15, 2] - pos[:, 0, 2]).max())
        knee_width_max = float(np.abs(pos[:, 4, 0] - pos[:, 5, 0]).max())
        hand_max_y = float(max(pos[:, 20, 1].max(), pos[:, 21, 1].max()))

        norm_span = (raw_span - mean) / std
        chunks = [norm_span[k * stride : k * stride + cfg.fut_frames] for k in range(n_chunks)]
        seq_windows.append(np.stack(chunks, axis=0))
        txt_vecs.append(text_embs_map[cap].float())
        goals.append(_compute_goal(raw_span[: cfg.fut_frames]))
        start_poses.append(norm_span[0, 140:272])
        captions.append(cap)
        head_fwd_list.append(head_fwd_max)
        knee_width_list.append(knee_width_max)
        hand_max_list.append(hand_max_y)

    assert len(captions) >= 300, f"Too few curated references: {len(captions)}"
    x_seq_t = torch.from_numpy(np.stack(seq_windows, axis=0))
    n_items = x_seq_t.shape[0]
    flat = x_seq_t.view(n_items * n_chunks, cfg.fut_frames, 272)
    z_flat = []
    with torch.no_grad():
        for i in range(0, flat.shape[0], 256):
            xb = flat[i : i + 256].to(device)
            z_flat.append(model.context_encoder(xb).cpu().to(torch.float16))
    z_ref_seq = torch.cat(z_flat, dim=0).view(n_items, n_chunks, n_tok, cfg.d_model)

    payload = {
        "z_ref_seq": z_ref_seq,
        "text_embs": torch.stack(txt_vecs, dim=0).to(torch.float16),
        "goals": torch.from_numpy(np.stack(goals, axis=0)).float(),
        "start_poses": torch.from_numpy(np.stack(start_poses, axis=0)).to(torch.float16),
        "captions": captions,
        "head_fwd_max": torch.tensor(head_fwd_list, dtype=torch.float32),
        "knee_width_max": torch.tensor(knee_width_list, dtype=torch.float32),
        "hand_max_y": torch.tensor(hand_max_list, dtype=torch.float32),
    }
    torch.save(payload, out_path)
    print(f"[ref-index] Saved {n_items}x{n_chunks} (n_tok={n_tok}) references -> {out_path} ({out_path.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
