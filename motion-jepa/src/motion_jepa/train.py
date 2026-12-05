from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler

from .dataset import HumanML3D272Dataset
from .losses import (
    intent_latent_contrastive_loss,
    latent_collapse_metrics,
    physical_decoder_loss,
    vicreg_loss,
)
from .model import NanoMotionJEPA, NanoMotionJEPAConfig


def export_inference_onnx(model: NanoMotionJEPA, out_path: Path, steps: int = 4, cfg_scale: float = 3.5) -> None:
    """Export standalone 4-step Latent Rectified Flow inference graph to ONNX."""
    class _InferWrapper(torch.nn.Module):
        def __init__(self, jepa: NanoMotionJEPA) -> None:
            super().__init__()
            self.jepa = jepa

        def forward(
            self,
            x_ctx: torch.Tensor,
            text_emb: torch.Tensor,
            spatial_goal: torch.Tensor,
            noise: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            z_ctx = self.jepa.context_encoder(x_ctx)
            z_fut = self.jepa.flow_predictor.sample(
                z_ctx, text_emb, spatial_goal, steps=steps, cfg_scale=cfg_scale, noise=noise
            )
            pred_motion, pred_fc_logits = self.jepa.decoder(z_fut)
            return pred_motion, torch.sigmoid(pred_fc_logits)

    model_cpu = model.to("cpu").eval()
    wrapper = _InferWrapper(model_cpu).eval()
    cfg = model_cpu.cfg
    dummy_ctx = torch.randn(1, cfg.ctx_frames, cfg.in_dim)
    dummy_txt = torch.randn(1, cfg.text_dim)
    dummy_goal = torch.zeros(1, cfg.goal_dim)
    dummy_noise = torch.randn(1, cfg.fut_frames // cfg.patch_size, cfg.d_model)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    prev_fastpath = torch.backends.mha.get_fastpath_enabled()
    torch.backends.mha.set_fastpath_enabled(False)
    try:
        torch.onnx.export(
            wrapper,
            (dummy_ctx, dummy_txt, dummy_goal, dummy_noise),
            str(out_path),
            input_names=["x_ctx", "text_emb", "spatial_goal", "noise"],
            output_names=["pred_motion", "pred_fc_prob"],
            dynamic_axes={"x_ctx": {0: "batch"}, "text_emb": {0: "batch"}, "spatial_goal": {0: "batch"}, "noise": {0: "batch"}},
            opset_version=17,
            dynamo=False,
        )
    finally:
        torch.backends.mha.set_fastpath_enabled(prev_fastpath)


@torch.no_grad()
def evaluate_stage1(
    model: NanoMotionJEPA,
    val_loader: DataLoader,
    device: str,
    mean_t: torch.Tensor,
    std_t: torch.Tensor,
    max_batches: int = 16,
) -> dict[str, float]:
    model.eval()
    rot_maes, skates, fc_accs, amp_ratios = [], [], [], []
    all_z = []
    for i, batch in enumerate(val_loader):
        if i >= max_batches:
            break
        x_ctx = batch["x_ctx"].to(device)
        x_fut = batch["x_fut"].to(device)
        fc = batch["foot_contact"].to(device)
        z_fut = model.context_encoder(x_fut)
        all_z.append(z_fut.cpu())
        pred_motion, pred_fc_logits = model.decoder(z_fut)
        _, dec_m = physical_decoder_loss(pred_motion, x_fut, pred_fc_logits, fc, x_ctx[:, -1, :], mean_t, std_t)
        rot_maes.append(dec_m["rot_mae"])
        skates.append(dec_m["foot_skate"])
        fc_accs.append(dec_m["fc_acc"])
        amp_ratios.append(dec_m["amp_ratio"])

    cm = latent_collapse_metrics(torch.cat(all_z, dim=0)) if all_z else {"eRank": 0.0, "std_mean": 0.0, "std_min": 0.0}
    return {
        "val_rot_mae": round(sum(rot_maes) / max(1, len(rot_maes)), 4),
        "val_foot_skate": round(sum(skates) / max(1, len(skates)), 4),
        "val_fc_acc": round(sum(fc_accs) / max(1, len(fc_accs)), 4),
        "val_oracle_amp_ratio": round(sum(amp_ratios) / max(1, len(amp_ratios)), 4),
        "val_eRank": cm["eRank"],
        "val_std_mean": cm["std_mean"],
        "val_std_min": cm["std_min"],
    }


@torch.no_grad()
def evaluate_stage2(
    model: NanoMotionJEPA,
    val_loader: DataLoader,
    device: str,
    mean_t: torch.Tensor,
    std_t: torch.Tensor,
    max_batches: int = 16,
) -> dict[str, float]:
    model.eval()
    rot_maes, root_maes, skates, fc_accs, amp_ratios = [], [], [], [], []
    for i, batch in enumerate(val_loader):
        if i >= max_batches:
            break
        x_ctx = batch["x_ctx"].to(device)
        x_fut = batch["x_fut"].to(device)
        fc = batch["foot_contact"].to(device)
        txt = batch["text_emb"].to(device)
        goal = batch["spatial_goal"].to(device)

        z_ctx = model.context_encoder(x_ctx)
        z_fut = model.flow_predictor.sample(z_ctx, txt, goal, steps=4, cfg_scale=3.5)
        pred_motion, pred_fc_logits = model.decoder(z_fut)
        _, dec_m = physical_decoder_loss(pred_motion, x_fut, pred_fc_logits, fc, x_ctx[:, -1, :], mean_t, std_t)
        rot_maes.append(dec_m["rot_mae"])
        root_maes.append(dec_m["root_vel_mae"])
        skates.append(dec_m["foot_skate"])
        fc_accs.append(dec_m["fc_acc"])
        amp_ratios.append(dec_m["amp_ratio"])

    return {
        "val_rot_mae": round(sum(rot_maes) / max(1, len(rot_maes)), 4),
        "val_root_vel_mae": round(sum(root_maes) / max(1, len(root_maes)), 4),
        "val_foot_skate": round(sum(skates) / max(1, len(skates)), 4),
        "val_fc_acc": round(sum(fc_accs) / max(1, len(fc_accs)), 4),
        "val_flow_amp_ratio": round(sum(amp_ratios) / max(1, len(amp_ratios)), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--ae-epochs", type=int, default=20)
    parser.add_argument("--flow-epochs", type=int, default=35)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=4e-4)
    parser.add_argument("--num-workers", type=int, default=4)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = args.out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = args.out_dir / "train_metrics.jsonl"
    metrics_path.unlink(missing_ok=True)

    cfg = NanoMotionJEPAConfig()
    train_ds = HumanML3D272Dataset(
        args.data_dir,
        split="train",
        ctx_frames=cfg.ctx_frames,
        fut_frames=cfg.fut_frames,
        samples_per_epoch=24576,
        static_start_prob=0.30,
    )
    val_ds = HumanML3D272Dataset(
        args.data_dir,
        split="val",
        ctx_frames=cfg.ctx_frames,
        fut_frames=cfg.fut_frames,
        samples_per_epoch=2048,
        static_start_prob=0.0,
    )

    sampler = WeightedRandomSampler(train_ds.sample_weights, num_samples=len(train_ds), replacement=True)
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, sampler=sampler, num_workers=args.num_workers, pin_memory=True, drop_last=True
    )
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True)

    mean_t = torch.from_numpy(train_ds.mean).to(device)
    std_t = torch.from_numpy(train_ds.std).to(device)

    model = NanoMotionJEPA(cfg).to(device)
    print(f"[train-v2] Device={device} | Inference params={model.inference_parameter_count():,}", flush=True)

    # Stage 1: Kinematic JEPA Latent Tokenizer (Encoder + Decoder + VICReg)
    s1_params = list(model.context_encoder.parameters()) + list(model.decoder.parameters())
    opt_s1 = torch.optim.AdamW(s1_params, lr=args.lr, weight_decay=1e-4)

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

        val_m = evaluate_stage1(model, val_loader, device, mean_t, std_t)
        rec = {"stage": "tokenizer", "epoch": ep, "dec_loss": round(dec_sum / n_b, 4), "vicreg": round(vic_sum / n_b, 4), **val_m}
        print(json.dumps(rec), flush=True)
        with open(metrics_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")

    # Sync and freeze Encoder + Decoder before Stage 2
    model.sync_target_encoder()
    for p in s1_params:
        p.requires_grad = False

    # Stage 2: Intent-Conditioned 4-Step Latent Rectified Flow + InfoNCE
    s2_params = list(model.flow_predictor.parameters()) + list(model.text_latent_proj.parameters())
    opt_s2 = torch.optim.AdamW(s2_params, lr=args.lr, weight_decay=1e-4)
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

            # 15% CFG dropout on text+goal; 20% context dropout so intent drives motion strongly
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
        rec = {"stage": "flow_v2", "epoch": ep, "rf_loss": round(rf_sum / n_b, 4), "nce_loss": round(nce_sum / n_b, 4), **val_m}
        print(json.dumps(rec), flush=True)
        with open(metrics_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")

        score = val_m["val_rot_mae"] + 0.3 * abs(1.0 - val_m["val_flow_amp_ratio"])
        if score < best_score:
            best_score = score
            torch.save({"model": model.state_dict(), "cfg": asdict(cfg), "epoch": ep, "metrics": rec}, ckpt_dir / "best.pt")

    best_state = torch.load(ckpt_dir / "best.pt", map_location="cpu", weights_only=True)
    model.to("cpu").load_state_dict(best_state["model"])
    onnx_out = args.out_dir / "motion_jepa_v2.onnx"
    export_inference_onnx(model, onnx_out, steps=4, cfg_scale=3.5)
    print(f"[train-v2] Finished! Best score={best_score:.4f} | Exported ONNX -> {onnx_out}", flush=True)


if __name__ == "__main__":
    main()
