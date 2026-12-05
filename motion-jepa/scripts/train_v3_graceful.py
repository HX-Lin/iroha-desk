#!/usr/bin/env python3
"""Train V3 Graceful Female Motion-JEPA (patch_size=2, 15 Hz latent, 1-DOF knee loss)."""
from __future__ import annotations

import argparse
import json
import random
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from motion_jepa.losses import (
    intent_latent_contrastive_loss,
    physical_decoder_loss,
    vicreg_loss,
)
from motion_jepa.model import NanoMotionJEPA, NanoMotionJEPAConfig
from motion_jepa.retarget import SMPL_FOOT_JOINTS, rot6d_to_matrix
from motion_jepa.train import evaluate_stage1, evaluate_stage2


class CuratedGracefulDataset(Dataset):
    """30 FPS curated BEAT2-female + clean HumanML3D dataset with manifest weighting."""

    def __init__(
        self,
        data_dir: Path,
        split: str = "train",
        ctx_frames: int = 16,
        fut_frames: int = 32,
        samples_per_epoch: int | None = None,
        static_start_prob: float = 0.30,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.split = split
        self.ctx_frames = ctx_frames
        self.fut_frames = fut_frames
        self.win_len = ctx_frames + fut_frames
        self.static_start_prob = static_start_prob if split == "train" else 0.0

        mean = np.load(self.data_dir / "mean_std" / "Mean.npy").astype(np.float32)
        std = np.load(self.data_dir / "mean_std" / "Std.npy").astype(np.float32)
        self.mean = np.where(np.isfinite(mean), mean, 0.0).astype(np.float32)
        self.std = np.clip(np.where(np.isfinite(std), std, 1.0), 1e-4, None).astype(np.float32)

        self.text_embs: dict[str, torch.Tensor] = torch.load(
            self.data_dir / "text_embeddings.pt", map_location="cpu", weights_only=True
        )
        manifest = json.loads((self.data_dir / f"manifest_{split}.json").read_text(encoding="utf-8"))
        self.items: list[tuple[Path, list[str], float]] = [
            (self.data_dir / e["path"], list(e["captions"]), float(e.get("weight", 1.0)))
            for e in manifest
        ]
        self.sample_weights = [w for _, _, w in self.items]
        self.samples_per_epoch = samples_per_epoch or len(self.items)

    def __len__(self) -> int:
        return self.samples_per_epoch

    def _compute_foot_contact(self, raw_fut: np.ndarray) -> np.ndarray:
        pos = raw_fut[:, 8:74].reshape(self.fut_frames, 22, 3)[:, list(SMPL_FOOT_JOINTS), :]
        vel = raw_fut[:, 74:140].reshape(self.fut_frames, 22, 3)[:, list(SMPL_FOOT_JOINTS), :]
        speed = np.linalg.norm(vel, axis=-1)
        height = pos[:, :, 1]
        return ((speed < 0.015) & (height < 0.14)).astype(np.float32)

    def _compute_spatial_goal(self, raw_fut: np.ndarray) -> np.ndarray:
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

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        mpath, caps, _ = self.items[idx % len(self.items)]
        arr = np.load(mpath).astype(np.float32)
        if arr.shape[0] < self.win_len:
            pad = np.repeat(arr[-1:], self.win_len - arr.shape[0], axis=0)
            arr = np.concatenate([arr, pad], axis=0)

        max_start = arr.shape[0] - self.win_len
        start = random.randint(0, max_start) if (self.split == "train" and max_start > 0) else max_start // 2
        win_raw = arr[start : start + self.win_len]
        win_norm = (win_raw - self.mean) / self.std

        x_ctx = win_norm[: self.ctx_frames].copy()
        if self.static_start_prob > 0.0 and random.random() < self.static_start_prob:
            x_ctx = np.repeat(x_ctx[-1:], self.ctx_frames, axis=0)

        raw_fut = win_raw[self.ctx_frames :]
        foot_contact = self._compute_foot_contact(raw_fut)
        spatial_goal = self._compute_spatial_goal(raw_fut)

        if caps:
            cap = random.choice(caps) if self.split == "train" else caps[0]
            text_emb = self.text_embs[cap].float()
        else:
            text_emb = torch.zeros(384, dtype=torch.float32)

        return {
            "x_ctx": torch.from_numpy(x_ctx),
            "x_fut": torch.from_numpy(win_norm[self.ctx_frames :]),
            "foot_contact": torch.from_numpy(foot_contact),
            "text_emb": text_emb,
            "spatial_goal": torch.from_numpy(spatial_goal),
        }


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=root / "data" / "graceful_v3")
    parser.add_argument("--out-dir", type=Path, default=root / "outputs" / "v3_graceful")
    parser.add_argument("--ae-epochs", type=int, default=18)
    parser.add_argument("--flow-epochs", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt_dir = args.out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = args.out_dir / "train_metrics.jsonl"
    metrics_path.unlink(missing_ok=True)

    cfg = NanoMotionJEPAConfig(patch_size=2, d_model=192, ctx_frames=16, fut_frames=32)
    train_ds = CuratedGracefulDataset(
        args.data_dir,
        split="train",
        ctx_frames=cfg.ctx_frames,
        fut_frames=cfg.fut_frames,
        samples_per_epoch=12000,
        static_start_prob=0.30,
    )
    val_ds = CuratedGracefulDataset(
        args.data_dir,
        split="val",
        ctx_frames=cfg.ctx_frames,
        fut_frames=cfg.fut_frames,
        samples_per_epoch=1024,
        static_start_prob=0.0,
    )

    sampler = WeightedRandomSampler(train_ds.sample_weights, num_samples=len(train_ds), replacement=True)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, sampler=sampler, num_workers=4, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True)

    mean_t = torch.from_numpy(train_ds.mean).to(device)
    std_t = torch.from_numpy(train_ds.std).to(device)

    model = NanoMotionJEPA(cfg).to(device)
    print(f"[train-v3] Device={device} | patch_size={cfg.patch_size} | Inference params={model.inference_parameter_count():,}", flush=True)

    # Stage 1: 15 Hz Kinematic JEPA Tokenizer
    s1_params = list(model.context_encoder.parameters()) + list(model.decoder.parameters())
    opt_s1 = torch.optim.AdamW(s1_params, lr=5e-4, weight_decay=1e-4)
    sched_s1 = torch.optim.lr_scheduler.CosineAnnealingLR(opt_s1, T_max=args.ae_epochs, eta_min=5e-5)

    for ep in range(1, args.ae_epochs + 1):
        model.train()
        dec_sum = vic_sum = 0.0
        n_b = 0
        for batch in train_loader:
            x_ctx = batch["x_ctx"].to(device, non_blocking=True)
            x_fut = batch["x_fut"].to(device, non_blocking=True)
            fc = batch["foot_contact"].to(device, non_blocking=True)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
                z_fut = model.context_encoder(x_fut)
                pred_motion, pred_fc = model.decoder(z_fut)
                dec_loss, _ = physical_decoder_loss(pred_motion, x_fut, pred_fc, fc, x_ctx[:, -1, :], mean_t, std_t)
                reg_loss, _, _ = vicreg_loss(z_fut)
                loss = dec_loss + 0.03 * reg_loss

            opt_s1.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(s1_params, 1.0)
            opt_s1.step()

            dec_sum += float(dec_loss.item())
            vic_sum += float(reg_loss.item())
            n_b += 1

        sched_s1.step()
        val_m = evaluate_stage1(model, val_loader, device, mean_t, std_t)
        rec = {"stage": "tokenizer_v3", "epoch": ep, "dec_loss": round(dec_sum / n_b, 4), "vicreg": round(vic_sum / n_b, 4), **val_m}
        print(json.dumps(rec), flush=True)
        with open(metrics_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")

    # Sync & freeze Encoder + Decoder
    model.sync_target_encoder()
    for p in s1_params:
        p.requires_grad = False

    # Stage 2: Intent-Conditioned 4-Step Latent Rectified Flow
    s2_params = list(model.flow_predictor.parameters()) + list(model.text_latent_proj.parameters())
    opt_s2 = torch.optim.AdamW(s2_params, lr=4e-4, weight_decay=1e-4)
    sched_s2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt_s2, T_max=args.flow_epochs, eta_min=2e-5)
    best_score = 1e9

    for ep in range(1, args.flow_epochs + 1):
        model.train()
        model.context_encoder.eval()
        model.decoder.eval()
        rf_sum = nce_sum = 0.0
        n_b = 0
        for batch in train_loader:
            x_ctx = batch["x_ctx"].to(device, non_blocking=True)
            x_fut = batch["x_fut"].to(device, non_blocking=True)
            txt = batch["text_emb"].to(device, non_blocking=True)
            goal = batch["spatial_goal"].to(device, non_blocking=True)

            with torch.no_grad():
                z_ctx = model.context_encoder(x_ctx)
                z_tgt = model.target_encoder(x_fut)

            drop_cond = torch.rand(x_ctx.shape[0], 1, device=device) < 0.15
            txt_in = torch.where(drop_cond, torch.zeros_like(txt), txt)
            goal_in = torch.where(drop_cond, torch.zeros_like(goal), goal)
            drop_ctx = (torch.rand(x_ctx.shape[0], 1, 1, device=device) < 0.20) & (~drop_cond.unsqueeze(-1))
            z_ctx_in = torch.where(drop_ctx, torch.zeros_like(z_ctx), z_ctx)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
                tau = torch.rand(x_ctx.shape[0], device=device)
                eps = torch.randn_like(z_tgt)
                z_tau = (1.0 - tau.view(-1, 1, 1)) * eps + tau.view(-1, 1, 1) * z_tgt
                v_pred = model.flow_predictor(z_tau, tau, z_ctx_in, txt_in, goal_in)
                rf_loss = F.mse_loss(v_pred, z_tgt - eps)

                z_1_hat = z_tau + (1.0 - tau.view(-1, 1, 1)) * v_pred
                z1_l1 = (tau.view(-1, 1, 1) * F.smooth_l1_loss(z_1_hat, z_tgt, reduction="none")).mean()

                active_mask = (~drop_cond.squeeze(-1)) & (txt.abs().sum(dim=-1) > 0.1)
                if active_mask.sum() >= 8:
                    nce_loss = intent_latent_contrastive_loss(z_1_hat[active_mask], txt[active_mask], model.text_latent_proj)
                else:
                    nce_loss = rf_loss.new_tensor(0.0)

                loss = rf_loss + 0.25 * z1_l1 + 0.15 * nce_loss

            opt_s2.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(s2_params, 1.0)
            opt_s2.step()

            rf_sum += float(rf_loss.item())
            nce_sum += float(nce_loss.item())
            n_b += 1

        sched_s2.step()
        val_m = evaluate_stage2(model, val_loader, device, mean_t, std_t)
        rec = {"stage": "flow_v3", "epoch": ep, "rf_loss": round(rf_sum / n_b, 4), "nce_loss": round(nce_sum / n_b, 4), **val_m}
        print(json.dumps(rec), flush=True)
        with open(metrics_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")

        score = val_m["val_rot_mae"] + 0.3 * abs(1.0 - val_m["val_flow_amp_ratio"])
        if score < best_score:
            best_score = score
            torch.save({"model": model.state_dict(), "cfg": asdict(cfg), "epoch": ep, "metrics": rec}, ckpt_dir / "best.pt")

    print(f"[train-v3] Finished! Best score={best_score:.4f} -> {ckpt_dir / 'best.pt'}", flush=True)


if __name__ == "__main__":
    main()
