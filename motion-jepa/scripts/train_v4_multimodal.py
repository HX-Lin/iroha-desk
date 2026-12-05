#!/usr/bin/env python3
"""Train Unified Multimodal Motion-JEPA V4 (Audio + Text + Emotion + Goal -> Joint Body + Face)."""
from __future__ import annotations

import argparse
import json
import random
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from motion_jepa.losses import physical_decoder_loss, vicreg_loss
from motion_jepa.multimodal_v4 import MultimodalMotionJEPA, MultimodalMotionJEPAConfig
from motion_jepa.retarget import SMPL_FOOT_JOINTS, rot6d_to_matrix


class MultimodalCorpusDataset(Dataset):
    """Mixed BEAT2-female (Audio+Body+Face) and HumanML3D (Text+Body) 30 FPS windows."""

    def __init__(
        self,
        data_dir: Path,
        split: str = "train",
        ctx_frames: int = 16,
        fut_frames: int = 32,
        samples_per_epoch: int | None = None,
        static_start_prob: float = 0.25,
        keytar_share: float = 0.0,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.split = split
        self.ctx_frames = ctx_frames
        self.fut_frames = fut_frames
        self.win_len = ctx_frames + fut_frames
        self.static_start_prob = static_start_prob if split == "train" else 0.0

        graceful_dir = self.data_dir.parent / "graceful_v3"
        mean = np.load(graceful_dir / "mean_std" / "Mean.npy").astype(np.float32)
        std = np.load(graceful_dir / "mean_std" / "Std.npy").astype(np.float32)
        self.mean = np.where(np.isfinite(mean), mean, 0.0).astype(np.float32)
        self.std = np.clip(np.where(np.isfinite(std), std, 1.0), 1e-4, None).astype(np.float32)

        self.text_embs: dict[str, torch.Tensor] = torch.load(
            graceful_dir / "text_embeddings.pt", map_location="cpu", weights_only=True
        )
        manifest = json.loads((self.data_dir / f"manifest_{split}.json").read_text(encoding="utf-8"))
        self.items = manifest
        raw_w = [float(e.get("weight", 1.0)) for e in manifest]
        if split == "train":
            # Boost BEAT2 audio-paired sampling so audio prosody gets ~42% epoch share
            aud_sum = sum(w for e, w in zip(manifest, raw_w) if e.get("has_audio"))
            non_sum = sum(w for e, w in zip(manifest, raw_w) if not e.get("has_audio"))
            if aud_sum > 0 and non_sum > 0:
                boost = (0.42 / 0.58) * (non_sum / aud_sum)
                raw_w = [w * boost if e.get("has_audio") else w for e, w in zip(manifest, raw_w)]
            if keytar_share > 0.0:
                kt_sum = sum(w for e, w in zip(manifest, raw_w) if e.get("source") == "synthetic_keytar")
                other_sum = sum(w for e, w in zip(manifest, raw_w) if e.get("source") != "synthetic_keytar")
                if kt_sum > 0 and other_sum > 0:
                    kt_boost = (keytar_share / max(1e-4, 1.0 - keytar_share)) * (other_sum / kt_sum)
                    raw_w = [w * kt_boost if e.get("source") == "synthetic_keytar" else w for e, w in zip(manifest, raw_w)]
        self.sample_weights = raw_w
        self.samples_per_epoch = samples_per_epoch or len(manifest)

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
        entry = self.items[idx % len(self.items)]
        mpath = (self.data_dir / entry["motion_path"]).resolve()
        arr = np.load(mpath).astype(np.float32)
        if arr.shape[0] < self.win_len:
            pad = np.repeat(arr[-1:], self.win_len - arr.shape[0], axis=0)
            arr = np.concatenate([arr, pad], axis=0)

        max_start = arr.shape[0] - self.win_len
        start = 0 if (max_start <= 0 or random.random() < self.static_start_prob) else random.randint(0, max_start)
        win_raw = arr[start : start + self.win_len]
        win_norm = (win_raw - self.mean[None, :]) / self.std[None, :]

        has_audio = bool(entry.get("has_audio") and entry.get("audio_path"))
        has_face = bool(entry.get("has_face") and entry.get("face_path"))

        if has_audio:
            aud_arr = np.load(self.data_dir / entry["audio_path"]).astype(np.float32)
            if aud_arr.shape[0] < start + self.win_len:
                pad_a = np.zeros((start + self.win_len - aud_arr.shape[0], 16), dtype=np.float32)
                aud_arr = np.concatenate([aud_arr, pad_a], axis=0)
            audio_fut = aud_arr[start + self.ctx_frames : start + self.win_len]
        else:
            audio_fut = np.zeros((self.fut_frames, 16), dtype=np.float32)

        if has_face:
            f_arr = np.load(self.data_dir / entry["face_path"]).astype(np.float32)
            if f_arr.shape[0] < start + self.win_len:
                pad_f = np.repeat(f_arr[-1:], start + self.win_len - f_arr.shape[0], axis=0)
                f_arr = np.concatenate([f_arr, pad_f], axis=0)
            face_win = f_arr[start : start + self.win_len]
        else:
            face_win = np.zeros((self.win_len, 18), dtype=np.float32)

        cap = random.choice(entry["captions"])
        t_emb = self.text_embs.get(cap)
        if t_emb is None:
            t_emb = torch.zeros(384, dtype=torch.float32)

        goal_arr = (
            np.asarray(entry["spatial_goal"], dtype=np.float32)
            if "spatial_goal" in entry
            else self._compute_spatial_goal(win_raw[self.ctx_frames :])
        )
        return {
            "body_ctx": torch.from_numpy(win_norm[: self.ctx_frames]),
            "body_fut": torch.from_numpy(win_norm[self.ctx_frames :]),
            "face_ctx": torch.from_numpy(face_win[: self.ctx_frames]),
            "face_fut": torch.from_numpy(face_win[self.ctx_frames :]),
            "face_mask": torch.tensor(1.0 if has_face else 0.0, dtype=torch.float32),
            "audio_fut": torch.from_numpy(audio_fut),
            "audio_mask": torch.tensor(1.0 if has_audio else 0.0, dtype=torch.float32),
            "fc_fut": torch.from_numpy(self._compute_foot_contact(win_raw[self.ctx_frames :])),
            "goal": torch.from_numpy(goal_arr),
            "text_emb": t_emb.float(),
            "emotion_id": torch.tensor(int(entry.get("emotion_id", 0)), dtype=torch.long),
        }


def _temporal_smoothness_loss(pred_body: torch.Tensor, gt_body: torch.Tensor) -> torch.Tensor:
    """Penalize 2nd-order acceleration & 3rd-order jerk mismatch plus excess high-freq twitching."""
    p = torch.cat([pred_body[..., 8:74], pred_body[..., 140:272]], dim=-1)
    g = torch.cat([gt_body[..., 8:74], gt_body[..., 140:272]], dim=-1)
    vel_p, vel_g = p[:, 1:] - p[:, :-1], g[:, 1:] - g[:, :-1]
    acc_p, acc_g = vel_p[:, 1:] - vel_p[:, :-1], vel_g[:, 1:] - vel_g[:, :-1]
    jerk_p, jerk_g = acc_p[:, 1:] - acc_p[:, :-1], acc_g[:, 1:] - acc_g[:, :-1]
    acc_loss = F.smooth_l1_loss(acc_p, acc_g)
    jerk_loss = F.smooth_l1_loss(jerk_p, jerk_g)
    excess_jerk = F.relu(jerk_p.abs() - jerk_g.abs()).mean()
    return acc_loss + 1.5 * jerk_loss + 0.5 * excess_jerk


def _boundary_continuity_loss(
    pred_body: torch.Tensor,
    b_ctx: torch.Tensor,
    pred_bs: torch.Tensor,
    f_ctx: torch.Tensor,
    face_mask: torch.Tensor,
) -> torch.Tensor:
    """Enforce C0 position and C1 velocity continuity across the ctx->fut seam."""
    c0_body = F.smooth_l1_loss(pred_body[:, 0], b_ctx[:, -1])
    ctx_vel = b_ctx[:, -1] - b_ctx[:, -2]
    seam_vel = pred_body[:, 0] - b_ctx[:, -1]
    fut_vel0 = pred_body[:, 1] - pred_body[:, 0]
    c1_body = F.smooth_l1_loss(seam_vel, ctx_vel) + F.smooth_l1_loss(fut_vel0, ctx_vel)
    loss = c0_body + 1.2 * c1_body

    valid = face_mask > 0.5
    if int(valid.sum().item()) > 0:
        fc = f_ctx[valid, :, :16]
        pb = pred_bs[valid]
        c0_f = F.smooth_l1_loss(pb[:, 0], fc[:, -1])
        c1_f = F.smooth_l1_loss(pb[:, 0] - fc[:, -1], fc[:, -1] - fc[:, -2])
        loss = loss + 0.5 * (c0_f + c1_f)
    return loss


def _audio_envelope_corr_loss(
    pred_body: torch.Tensor,
    audio_fut: torch.Tensor,
    audio_mask: torch.Tensor,
) -> torch.Tensor:
    """Align upper-body & arm gesture velocity envelope with speech energy/onset prosody."""
    valid = audio_mask > 0.5
    if int(valid.sum().item()) == 0:
        return pred_body.new_tensor(0.0)
    upper_rot = pred_body[valid, :, 140 + 12 * 6 : 272]  # joints 12..21 (neck/head/shoulders/arms)
    arm_rot = pred_body[valid, :, 140 + 16 * 6 : 272]    # joints 16..21 (arms/hands)
    vel_upper = torch.linalg.norm(upper_rot[:, 1:] - upper_rot[:, :-1], dim=-1)
    vel_arm = torch.linalg.norm(arm_rot[:, 1:] - arm_rot[:, :-1], dim=-1)
    vel_env = 0.55 * vel_upper + 0.45 * vel_arm

    aud_raw = (0.55 * audio_fut[valid, 1:, 12] + 0.45 * audio_fut[valid, 1:, 13]).float()
    aud_env = F.avg_pool1d(aud_raw.unsqueeze(1), kernel_size=3, stride=1, padding=1).squeeze(1)

    v_c = vel_env.float() - vel_env.float().mean(dim=-1, keepdim=True)
    a_c = aud_env - aud_env.mean(dim=-1, keepdim=True)
    denom = (v_c.norm(dim=-1) * a_c.norm(dim=-1)).clamp(min=1e-5)
    corr = (v_c * a_c).sum(dim=-1) / denom

    # Speech-active vs pause motion energy contrast
    vad = audio_fut[valid, 1:, 15].float()
    act_mask = (vad > 0.5).float()
    sil_mask = (vad <= 0.5).float()
    has_both = (act_mask.sum(dim=-1) >= 3) & (sil_mask.sum(dim=-1) >= 3)
    contrast_loss = pred_body.new_tensor(0.0)
    if bool(has_both.any().item()):
        v_act = (vel_env[has_both] * act_mask[has_both]).sum(dim=-1) / act_mask[has_both].sum(dim=-1).clamp(min=1.0)
        v_sil = (vel_env[has_both] * sil_mask[has_both]).sum(dim=-1) / sil_mask[has_both].sum(dim=-1).clamp(min=1.0)
        contrast_loss = F.relu(0.02 + v_sil - v_act).mean()

    return (1.0 - corr).mean() + 0.5 * contrast_loss


def _face_loss(
    pred_bs: torch.Tensor,
    pred_gaze: torch.Tensor,
    gt_face: torch.Tensor,
    face_mask: torch.Tensor,
) -> torch.Tensor:
    valid = face_mask > 0.5
    if int(valid.sum().item()) == 0:
        return pred_bs.new_tensor(0.0)
    gt_bs = gt_face[valid, :, :16]
    gt_gz = gt_face[valid, :, 16:18]
    p_bs = pred_bs[valid]
    p_gz = pred_gaze[valid]
    l1 = F.smooth_l1_loss(p_bs, gt_bs) + 0.5 * F.smooth_l1_loss(p_gz, gt_gz)
    vel_p, vel_g = p_bs[:, 1:] - p_bs[:, :-1], gt_bs[:, 1:] - gt_bs[:, :-1]
    acc_p, acc_g = vel_p[:, 1:] - vel_p[:, :-1], vel_g[:, 1:] - vel_g[:, :-1]
    jerk_p, jerk_g = acc_p[:, 1:] - acc_p[:, :-1], acc_g[:, 1:] - acc_g[:, :-1]
    return (
        l1
        + 0.5 * F.smooth_l1_loss(vel_p, vel_g)
        + 1.0 * F.smooth_l1_loss(acc_p, acc_g)
        + 1.5 * F.smooth_l1_loss(jerk_p, jerk_g)
    )


@torch.no_grad()
def evaluate_v4(
    model: MultimodalMotionJEPA,
    loader: DataLoader,
    mean_t: torch.Tensor,
    std_t: torch.Tensor,
    device: str,
) -> dict[str, float]:
    model.eval()
    body_l1_sum, face_l1_sum, flow_sum, audio_diff_sum = 0.0, 0.0, 0.0, 0.0
    n_batches, n_face_b, n_aud_b = 0, 0, 0
    for batch in loader:
        b_ctx = batch["body_ctx"].to(device)
        b_fut = batch["body_fut"].to(device)
        f_ctx = batch["face_ctx"].to(device)
        f_fut = batch["face_fut"].to(device)
        f_mask = batch["face_mask"].to(device)
        a_fut = batch["audio_fut"].to(device)
        a_mask = batch["audio_mask"].to(device)
        t_emb = batch["text_emb"].to(device)
        emo = batch["emotion_id"].to(device)
        goal = batch["goal"].to(device)

        b_full = torch.cat([b_ctx, b_fut], dim=1)
        f_full = torch.cat([f_ctx, f_fut], dim=1)
        _, _, p_body, _, p_bs, p_gz = model.forward_stage1(b_full, f_full, f_mask)
        body_l1_sum += float(F.l1_loss(p_body, b_fut).item())
        if int((f_mask > 0.5).sum().item()) > 0:
            v = f_mask > 0.5
            face_l1_sum += float(F.l1_loss(torch.cat([p_bs[v], p_gz[v]], dim=-1), f_fut[v]).item())
            n_face_b += 1

        st2 = model.forward_stage2(b_ctx, f_ctx, b_fut, f_fut, f_mask, a_fut, a_mask, t_emb, emo, goal, mod_drop=False)
        flow_sum += float(st2["flow_loss"].item())

        if int((a_mask > 0.5).sum().item()) > 0:
            v = a_mask > 0.5
            z_ctx_v = model.context_encoder(b_ctx[v], f_ctx[v], f_mask[v])
            noise = torch.zeros(int(v.sum().item()), model.cfg.fut_frames // model.cfg.patch_size, model.cfg.d_model, device=device)
            tau = torch.full((noise.shape[0],), 0.5, device=device)
            a_real = model.audio_encoder(a_fut[v], torch.ones_like(a_mask[v]))
            a_zero = model.audio_encoder(torch.zeros_like(a_fut[v]), torch.zeros_like(a_mask[v]))
            v_real = model.flow_predictor(noise, tau, z_ctx_v, a_real, t_emb[v], emo[v], goal[v])
            v_zero = model.flow_predictor(noise, tau, z_ctx_v, a_zero, t_emb[v], emo[v], goal[v])
            audio_diff_sum += float(F.l1_loss(v_real, v_zero).item())
            n_aud_b += 1

        n_batches += 1

    model.train()
    return {
        "val_body_l1": round(body_l1_sum / max(1, n_batches), 4),
        "val_face_l1": round(face_l1_sum / max(1, n_face_b), 4),
        "val_flow_loss": round(flow_sum / max(1, n_batches), 4),
        "val_audio_delta": round(audio_diff_sum / max(1, n_aud_b), 4),
    }


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=root / "data" / "multimodal_v4")
    parser.add_argument("--out-dir", type=Path, default=root / "outputs" / "v4_multimodal")
    parser.add_argument("--stage1-epochs", type=int, default=30)
    parser.add_argument("--stage2-epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=96)
    parser.add_argument("--samples-per-epoch", type=int, default=4800)
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--keytar-share", type=float, default=0.0)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_bf16 = device == "cuda"
    print(f"[train-v4] device={device} bf16={use_bf16} out_dir={args.out_dir}")

    train_ds = MultimodalCorpusDataset(
        args.data_dir,
        split="train",
        samples_per_epoch=args.samples_per_epoch,
        keytar_share=args.keytar_share,
    )
    val_ds = MultimodalCorpusDataset(args.data_dir, split="val", samples_per_epoch=512)
    sampler = WeightedRandomSampler(train_ds.sample_weights, num_samples=len(train_ds), replacement=True)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, sampler=sampler, num_workers=4, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True)

    mean_t = torch.from_numpy(train_ds.mean).to(device)
    std_t = torch.from_numpy(train_ds.std).to(device)

    cfg = MultimodalMotionJEPAConfig()
    model = MultimodalMotionJEPA(cfg).to(device)
    if args.resume is not None and args.resume.exists():
        resumed = torch.load(args.resume, map_location="cpu", weights_only=True)
        model.load_state_dict(resumed["model"])
        print(f"[train-v4] Resumed weights from {args.resume}", flush=True)

    ckpt_dir = args.out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = args.out_dir / "train_metrics.jsonl"
    metrics_path.write_text("", encoding="utf-8")

    # --- Stage 1: Joint Body+Face Encoder & Decoder ---
    t0 = time.time()
    if args.stage1_epochs > 0:
        st1_params = list(model.context_encoder.parameters()) + list(model.decoder.parameters())
        opt1 = torch.optim.AdamW(st1_params, lr=args.lr, weight_decay=1e-4)
        sched1 = torch.optim.lr_scheduler.CosineAnnealingLR(opt1, T_max=args.stage1_epochs)

        for epoch in range(1, args.stage1_epochs + 1):
            model.train()
            loss_acc = 0.0
            for batch in train_loader:
                b_ctx = batch["body_ctx"].to(device, non_blocking=True)
                b_fut = batch["body_fut"].to(device, non_blocking=True)
                f_ctx = batch["face_ctx"].to(device, non_blocking=True)
                f_fut = batch["face_fut"].to(device, non_blocking=True)
                f_mask = batch["face_mask"].to(device, non_blocking=True)
                fc_fut = batch["fc_fut"].to(device, non_blocking=True)

                b_full = torch.cat([b_ctx, b_fut], dim=1)
                f_full = torch.cat([f_ctx, f_fut], dim=1)
                opt1.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    z_ctx, z_fut_tgt, p_body, p_fc, p_bs, p_gz = model.forward_stage1(b_full, f_full, f_mask)
                    phys_loss, _ = physical_decoder_loss(p_body, b_fut, p_fc, fc_fut, b_ctx[:, -1], mean_t, std_t)
                    smooth_loss = _temporal_smoothness_loss(p_body, b_fut)
                    bnd_loss = _boundary_continuity_loss(p_body, b_ctx, p_bs, f_ctx, f_mask)
                    f_loss = _face_loss(p_bs, p_gz, f_fut, f_mask)
                    v_loss, _, _ = vicreg_loss(z_ctx)
                    loss = phys_loss + 1.5 * smooth_loss + 1.2 * bnd_loss + 2.0 * f_loss + 0.04 * v_loss
                loss.backward()
                torch.nn.utils.clip_grad_norm_(st1_params, 1.0)
                opt1.step()
                model.update_ema(0.996)
                loss_acc += float(loss.item())
            sched1.step()
            if epoch % 10 == 0 or epoch == args.stage1_epochs:
                val_m = evaluate_v4(model, val_loader, mean_t, std_t, device)
                rec = {"stage": 1, "epoch": epoch, "loss": round(loss_acc / len(train_loader), 4), "elapsed_s": round(time.time() - t0, 1), **val_m}
                print(f"[stage1 ep={epoch}] {rec}", flush=True)
                with open(metrics_path, "a", encoding="utf-8") as mf:
                    mf.write(json.dumps(rec) + "\n")

        torch.save({"cfg": asdict(cfg), "model": model.state_dict()}, ckpt_dir / "stage1.pt")

    # --- Stage 2: Multimodal Rectified Flow (Audio + Text + Emotion + Goal) ---
    st2_params = (
        list(model.audio_encoder.parameters())
        + list(model.flow_predictor.parameters())
        + list(model.audio_align_proj.parameters())
        + list(model.text_align_proj.parameters())
    )
    opt2 = torch.optim.AdamW(
        [
            {"params": st2_params, "lr": args.lr},
            {"params": model.decoder.parameters(), "lr": min(args.lr, 5e-5)},
        ],
        weight_decay=1e-4,
    )
    sched2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=args.stage2_epochs)
    best_val = 1e9

    for epoch in range(1, args.stage2_epochs + 1):
        model.train()
        fl_acc, al_acc = 0.0, 0.0
        for batch in train_loader:
            b_ctx = batch["body_ctx"].to(device, non_blocking=True)
            b_fut = batch["body_fut"].to(device, non_blocking=True)
            f_ctx = batch["face_ctx"].to(device, non_blocking=True)
            f_fut = batch["face_fut"].to(device, non_blocking=True)
            f_mask = batch["face_mask"].to(device, non_blocking=True)
            a_fut = batch["audio_fut"].to(device, non_blocking=True)
            a_mask = batch["audio_mask"].to(device, non_blocking=True)
            fc_fut = batch["fc_fut"].to(device, non_blocking=True)
            t_emb = batch["text_emb"].to(device, non_blocking=True)
            emo = batch["emotion_id"].to(device, non_blocking=True)
            goal = batch["goal"].to(device, non_blocking=True)

            opt2.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                out = model.forward_stage2(b_ctx, f_ctx, b_fut, f_fut, f_mask, a_fut, a_mask, t_emb, emo, goal, mod_drop=True)
                p_body, p_fc, p_bs, p_gz = model.decoder(out["z_pred_x1"], out["z_ctx"])
                phys_loss, _ = physical_decoder_loss(p_body, b_fut, p_fc, fc_fut, b_ctx[:, -1], mean_t, std_t)
                smooth_loss = _temporal_smoothness_loss(p_body, b_fut)
                bnd_loss = _boundary_continuity_loss(p_body, b_ctx, p_bs, f_ctx, f_mask)
                aud_corr_loss = _audio_envelope_corr_loss(p_body, a_fut, a_mask)
                f_loss = _face_loss(p_bs, p_gz, f_fut, f_mask)
                loss = (
                    out["flow_loss"]
                    + 0.06 * out["audio_align_loss"]
                    + 0.15 * phys_loss
                    + 0.40 * smooth_loss
                    + 0.60 * bnd_loss
                    + 0.45 * aud_corr_loss
                    + 0.5 * f_loss
                )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt2.step()
            fl_acc += float(out["flow_loss"].item())
            al_acc += float(out["audio_align_loss"].item())
        sched2.step()

        if epoch % 10 == 0 or epoch == args.stage2_epochs:
            val_m = evaluate_v4(model, val_loader, mean_t, std_t, device)
            rec = {
                "stage": 2,
                "epoch": epoch,
                "flow_loss": round(fl_acc / len(train_loader), 4),
                "audio_align": round(al_acc / len(train_loader), 4),
                "elapsed_s": round(time.time() - t0, 1),
                **val_m,
            }
            print(f"[stage2 ep={epoch}] {rec}", flush=True)
            with open(metrics_path, "a", encoding="utf-8") as mf:
                mf.write(json.dumps(rec) + "\n")
            if val_m["val_flow_loss"] <= best_val:
                best_val = val_m["val_flow_loss"]
                torch.save({"cfg": asdict(cfg), "model": model.state_dict()}, ckpt_dir / "best.pt")

    if not (ckpt_dir / "best.pt").exists():
        torch.save({"cfg": asdict(cfg), "model": model.state_dict()}, ckpt_dir / "best.pt")
    print(f"[train-v4] Finished in {time.time() - t0:.1f}s -> {ckpt_dir / 'best.pt'}")


if __name__ == "__main__":
    main()
