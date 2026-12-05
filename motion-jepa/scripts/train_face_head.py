#!/usr/bin/env python3
"""Train lightweight BEAT2 FacialExpressionHead jointly conditioned on body JEPA latent z_fut."""
from __future__ import annotations

import argparse
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoModel, AutoTokenizer

from motion_jepa.face_head import (
    FaceHeadConfig,
    FacialExpressionHead,
    arkit51_to_vroid18,
    beat2_smplx_to_272,
    compute_flame_pinv,
    flame103_to_arkit51,
)
from motion_jepa.model import NanoMotionJEPA, NanoMotionJEPAConfig

CAPTION_TEMPLATES = (
    "a person smiling warmly and happily while gesturing",
    "a person looking serious and alert",
    "a person looking thoughtful or sad",
    "a person looking surprised and expressive",
    "a person speaking calmly and naturally",
)


def encode_templates(model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> torch.Tensor:
    tok = AutoTokenizer.from_pretrained(model_name)
    enc = AutoModel.from_pretrained(model_name).eval()
    with torch.no_grad():
        inputs = tok(list(CAPTION_TEMPLATES), padding=True, truncation=True, max_length=64, return_tensors="pt")
        out = enc(**inputs).last_hidden_state
        mask = inputs["attention_mask"].unsqueeze(-1).float()
        pooled = (out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
        return F.normalize(pooled, p=2, dim=-1).float()  # [5, 384]


def _pick_caption_idx(arkit_win: np.ndarray) -> int:
    # ARKit indices: browDownL/R=0,1; browInnerUp=2; eyeWideL/R=20,21; jawOpen=24; mouthFrownL/R=29,30; mouthSmileL/R=43,44
    smile = float((arkit_win[:, 43] + arkit_win[:, 44]).mean())
    frown = float((arkit_win[:, 29] + arkit_win[:, 30]).mean())
    brow_down = float((arkit_win[:, 0] + arkit_win[:, 1]).mean())
    brow_up = float(arkit_win[:, 2].mean())
    eye_wide = float((arkit_win[:, 20] + arkit_win[:, 21]).mean())
    jaw_open = float(arkit_win[:, 24].mean())

    if smile > 0.35:
        return 0
    if brow_down > 0.30:
        return 1
    if brow_up > 0.25 or frown > 0.25:
        return 2
    if eye_wide > 0.25 or jaw_open > 0.35:
        return 3
    return 4


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, default=root / "outputs" / "v3_graceful")
    parser.add_argument("--beat2-dir", type=Path, default=root / "data" / "beat2_female")
    args = parser.parse_args()

    beat2_dir = args.beat2_dir
    npz_files = sorted((beat2_dir / "smplxflame_30").glob("*.npz"))
    assert len(npz_files) >= 30, f"Expected >= 30 BEAT2 clips, found {len(npz_files)}"

    mat_final = np.load(beat2_dir / "mat_final.npy")
    pinv_mat = compute_flame_pinv(mat_final)

    data_dir = root / "data" / "humanml3d_272"
    mean = np.load(data_dir / "mean_std" / "Mean.npy").astype(np.float32)
    std = np.clip(np.load(data_dir / "mean_std" / "Std.npy").astype(np.float32), 1e-4, None)
    mean = np.where(np.isfinite(mean), mean, 0.0).astype(np.float32)

    v2_dir = args.model_dir
    state = torch.load(v2_dir / "checkpoints" / "best.pt", map_location="cpu", weights_only=True)
    jepa_cfg = NanoMotionJEPAConfig(**state["cfg"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    jepa = NanoMotionJEPA(jepa_cfg).to(device).eval()
    jepa.load_state_dict(state["model"])
    for p in jepa.parameters():
        p.requires_grad = False

    template_embs = encode_templates()  # [5, 384]

    win_len = 32
    stride = 16
    max_windows = 8000

    train_items: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]] = []
    val_items: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]] = []

    n_val_clips = max(4, len(npz_files) // 10)
    val_set = set(p.stem for p in npz_files[:n_val_clips])

    total_wins = 0
    for npz_p in npz_files:
        if total_wins >= max_windows:
            break
        z = np.load(npz_p, allow_pickle=True)
        poses = z["poses"].astype(np.float32)
        trans = z["trans"].astype(np.float32)
        exp100 = z["expressions"].astype(np.float32)
        t_len = poses.shape[0]
        if t_len < win_len + 4:
            continue

        m272 = beat2_smplx_to_272(poses, trans, mean)
        norm_m = (m272 - mean[None, :]) / std[None, :]
        flame103 = np.concatenate([exp100, poses[:, 66:69]], axis=-1).astype(np.float32)
        arkit51 = flame103_to_arkit51(flame103, pinv_mat)
        vroid_bs, gaze_xy = arkit51_to_vroid18(arkit51)

        bucket = val_items if npz_p.stem in val_set else train_items
        for s in range(0, t_len - win_len + 1, stride):
            if total_wins >= max_windows:
                break
            cap_idx = _pick_caption_idx(arkit51[s : s + win_len])
            bucket.append(
                (
                    norm_m[s : s + win_len],
                    vroid_bs[s : s + win_len],
                    gaze_xy[s : s + win_len],
                    flame103[s : s + win_len],
                    cap_idx,
                )
            )
            total_wins += 1

    print(f"[face-train] Collected {len(train_items)} train / {len(val_items)} val windows from {len(npz_files)} BEAT2 clips")

    def _pack(items: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]]) -> TensorDataset:
        m_arr = torch.from_numpy(np.stack([x[0] for x in items], axis=0))
        bs_arr = torch.from_numpy(np.stack([x[1] for x in items], axis=0))
        gz_arr = torch.from_numpy(np.stack([x[2] for x in items], axis=0))
        fl_arr = torch.from_numpy(np.stack([x[3] for x in items], axis=0))
        cap_idx = torch.tensor([x[4] for x in items], dtype=torch.long)
        txt_arr = template_embs[cap_idx]

        z_list = []
        with torch.no_grad():
            for i in range(0, m_arr.shape[0], 256):
                xb = m_arr[i : i + 256].to(device)
                z_list.append(jepa.context_encoder(xb).cpu())
        z_arr = torch.cat(z_list, dim=0)
        return TensorDataset(z_arr, txt_arr, bs_arr, gz_arr, fl_arr)

    train_ds = _pack(train_items)
    val_ds = _pack(val_items)
    train_loader = DataLoader(train_ds, batch_size=128, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=256, shuffle=False)

    f_cfg = FaceHeadConfig(
        body_dim=jepa_cfg.d_model,
        text_dim=jepa_cfg.text_dim,
        d_face=96,
        fut_frames=jepa_cfg.fut_frames,
        patch_size=jepa_cfg.patch_size,
    )
    face_head = FacialExpressionHead(f_cfg).to(device)
    print(f"[face-train] FacialExpressionHead params: {face_head.parameter_count():,} | device={device}")

    opt = torch.optim.AdamW(face_head.parameters(), lr=1e-3, weight_decay=1e-4)
    epochs = 40
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    best_val = 1e9
    best_metrics = {"val_bs_mae": 0.0, "val_gaze_mae": 0.0, "val_flame_mae": 0.0}
    out_path = v2_dir / "face_head.pt"

    for ep in range(1, epochs + 1):
        face_head.train()
        for z_b, txt_b, bs_b, gz_b, fl_b in train_loader:
            z_b = z_b.to(device)
            txt_b = txt_b.to(device)
            bs_b = bs_b.to(device)
            gz_b = gz_b.to(device)
            fl_b = fl_b.to(device)

            # 30% text dropout so FacialExpressionHead relies strongly on body latent z_fut
            keep_mask = (torch.rand(txt_b.shape[0], 1, device=device) > 0.30).float()
            txt_in = txt_b * keep_mask

            pred_bs, pred_gz, pred_fl = face_head(z_b, txt_in)
            loss_bs = F.l1_loss(pred_bs, bs_b)
            loss_vel = F.l1_loss(pred_bs[:, 1:] - pred_bs[:, :-1], bs_b[:, 1:] - bs_b[:, :-1])
            loss_gz = F.l1_loss(pred_gz, gz_b)
            loss_fl = F.smooth_l1_loss(pred_fl, fl_b)
            loss = loss_bs + 2.0 * loss_vel + 1.5 * loss_gz + 0.15 * loss_fl

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(face_head.parameters(), 1.0)
            opt.step()
        sched.step()

        face_head.eval()
        bs_err, gz_err, fl_err, n_tot = 0.0, 0.0, 0.0, 0
        with torch.no_grad():
            for z_b, txt_b, bs_b, gz_b, fl_b in val_loader:
                pred_bs, pred_gz, pred_fl = face_head(z_b.to(device), txt_b.to(device))
                bs_n = z_b.shape[0]
                bs_err += float(F.l1_loss(pred_bs, bs_b.to(device), reduction="mean").item()) * bs_n
                gz_err += float(F.l1_loss(pred_gz, gz_b.to(device), reduction="mean").item()) * bs_n
                fl_err += float(F.l1_loss(pred_fl, fl_b.to(device), reduction="mean").item()) * bs_n
                n_tot += bs_n

        val_bs_mae = bs_err / max(1, n_tot)
        val_gz_mae = gz_err / max(1, n_tot)
        val_fl_mae = fl_err / max(1, n_tot)
        if val_bs_mae < best_val:
            best_val = val_bs_mae
            best_metrics = {
                "val_bs_mae": val_bs_mae,
                "val_gaze_mae": val_gz_mae,
                "val_flame_mae": val_fl_mae,
            }
            torch.save(
                {
                    "cfg": asdict(f_cfg),
                    "model": {k: v.cpu() for k, v in face_head.state_dict().items()},
                    **best_metrics,
                },
                out_path,
            )
        if ep in (1, 10, 20, 30, 40):
            print(
                f"  Epoch {ep:02d}/{epochs} | val_bs_mae={val_bs_mae:.4f} "
                f"val_gaze_mae={val_gz_mae:.4f} val_flame_mae={val_fl_mae:.4f}"
            )

    # Benchmark CPU latency
    cpu_head = FacialExpressionHead(f_cfg).eval()
    ckpt = torch.load(out_path, map_location="cpu", weights_only=True)
    cpu_head.load_state_dict(ckpt["model"])
    z_dummy = torch.randn(1, jepa_cfg.fut_frames // jepa_cfg.patch_size, jepa_cfg.d_model)
    t_dummy = torch.randn(1, jepa_cfg.text_dim)
    with torch.no_grad():
        for _ in range(5):
            cpu_head(z_dummy, t_dummy)
        t0 = time.perf_counter()
        for _ in range(50):
            cpu_head(z_dummy, t_dummy)
        lat_ms = (time.perf_counter() - t0) * 1000.0 / 50.0
    print(
        f"[face-train] Saved best -> {out_path} ({out_path.stat().st_size / 1e6:.2f} MB) | "
        f"best val_bs_mae={best_metrics['val_bs_mae']:.4f}, cpu_lat={lat_ms:.2f}ms"
    )


if __name__ == "__main__":
    main()
