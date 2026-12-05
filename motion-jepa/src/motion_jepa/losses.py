from __future__ import annotations

import torch
import torch.nn.functional as F

from .retarget import SMPL_FOOT_JOINTS, rot6d_to_matrix

KEY_EXTREMITIES = (7, 8, 10, 11, 18, 19, 20, 21)  # feet, toes, elbows, wrists


def vicreg_loss(z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Variance-Covariance anti-collapse regularizer over latent tokens [B, T, D] or [N, D]."""
    x = z.reshape(-1, z.shape[-1]).float()
    n, d = x.shape
    if n < 2:
        zero = x.new_tensor(0.0)
        return zero, zero, zero

    x_centered = x - x.mean(dim=0, keepdim=True)
    std = torch.sqrt(x_centered.var(dim=0, unbiased=False) + 1e-4)
    var_loss = torch.mean(F.relu(1.0 - std))

    cov = (x_centered.T @ x_centered) / float(n - 1)
    off_diag = cov - torch.diag(torch.diag(cov))
    cov_loss = (off_diag.pow(2).sum()) / float(d)

    total = 25.0 * var_loss + 1.0 * cov_loss
    return total, var_loss, cov_loss


@torch.no_grad()
def latent_collapse_metrics(z: torch.Tensor) -> dict[str, float]:
    """Compute Effective Rank (eRank) and std diagnostics on [B, T, D] or [N, D] latents."""
    x = z.reshape(-1, z.shape[-1]).float()
    n, d = x.shape
    if n < 2:
        return {"eRank": 0.0, "std_mean": 0.0, "std_min": 0.0}

    xc = x - x.mean(dim=0, keepdim=True)
    std = torch.sqrt(xc.var(dim=0, unbiased=False) + 1e-6)
    s = torch.linalg.svdvals(xc / (float(n) ** 0.5))
    s2 = s.pow(2)
    p = torch.clamp(s2 / (s2.sum() + 1e-12), min=1e-12)
    erank = float(torch.exp(-(p * torch.log(p)).sum()).item())
    return {
        "eRank": round(erank, 2),
        "std_mean": round(float(std.mean().item()), 4),
        "std_min": round(float(std.min().item()), 4),
        "dim": float(d),
    }


def intent_latent_contrastive_loss(
    z_pred: torch.Tensor,
    text_emb: torch.Tensor,
    text_proj: torch.nn.Module,
    temperature: float = 0.1,
) -> torch.Tensor:
    """Symmetric InfoNCE aligning pooled predicted future latents with text intent embeddings."""
    z_pool = F.normalize(z_pred.mean(dim=1).float(), p=2, dim=-1)
    t_pool = F.normalize(text_proj(text_emb).float(), p=2, dim=-1)
    logits = (z_pool @ t_pool.T) / temperature
    labels = torch.arange(z_pool.shape[0], device=z_pool.device)
    return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))


def physical_decoder_loss(
    pred_motion: torch.Tensor,
    gt_motion: torch.Tensor,
    pred_fc_logits: torch.Tensor,
    gt_fc: torch.Tensor,
    ctx_last: torch.Tensor | None,
    mean: torch.Tensor,
    std: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Full-body physical reconstruction loss preserving full dynamic velocity amplitude."""
    root_vel_loss = F.smooth_l1_loss(pred_motion[..., 0:2], gt_motion[..., 0:2])
    heading_loss = F.smooth_l1_loss(pred_motion[..., 2:8], gt_motion[..., 2:8])
    pos_loss = F.smooth_l1_loss(pred_motion[..., 8:74], gt_motion[..., 8:74])
    vel_loss = F.smooth_l1_loss(pred_motion[..., 74:140], gt_motion[..., 74:140])
    rot_loss = F.smooth_l1_loss(pred_motion[..., 140:272], gt_motion[..., 140:272])

    # Extra 2x emphasis on key extremities (wrists, elbows, feet) and hips height (idx 9)
    pred_pos_3d = pred_motion[..., 8:74].reshape(pred_motion.shape[0], pred_motion.shape[1], 22, 3)
    gt_pos_3d = gt_motion[..., 8:74].reshape(gt_motion.shape[0], gt_motion.shape[1], 22, 3)
    ext_loss = F.smooth_l1_loss(pred_pos_3d[:, :, list(KEY_EXTREMITIES), :], gt_pos_3d[:, :, list(KEY_EXTREMITIES), :])
    hips_y_loss = F.smooth_l1_loss(pred_motion[..., 9], gt_motion[..., 9])

    # Unnormalized metric-space velocity magnitude loss (prevents amplitude damping!)
    raw_pred = pred_motion * std.view(1, 1, -1) + mean.view(1, 1, -1)
    raw_gt = gt_motion * std.view(1, 1, -1) + mean.view(1, 1, -1)
    pred_vel = raw_pred[..., 74:140].reshape(pred_motion.shape[0], pred_motion.shape[1], 22, 3)
    gt_vel = raw_gt[..., 74:140].reshape(gt_motion.shape[0], gt_motion.shape[1], 22, 3)
    pred_speed = torch.linalg.norm(pred_vel + 1e-8, dim=-1)
    gt_speed = torch.linalg.norm(gt_vel + 1e-8, dim=-1)
    vel_mag_loss = F.smooth_l1_loss(pred_speed, gt_speed)

    # Temporal continuity
    if ctx_last is not None:
        pred_seq = torch.cat([ctx_last.unsqueeze(1), pred_motion], dim=1)
        gt_seq = torch.cat([ctx_last.unsqueeze(1), gt_motion], dim=1)
    else:
        pred_seq = pred_motion
        gt_seq = gt_motion
    temporal_vel_loss = F.smooth_l1_loss(pred_seq[:, 1:] - pred_seq[:, :-1], gt_seq[:, 1:] - gt_seq[:, :-1])

    fc_loss = F.binary_cross_entropy_with_logits(pred_fc_logits, gt_fc)
    foot_speed = pred_speed[:, :, list(SMPL_FOOT_JOINTS)]
    skate_loss = (foot_speed * gt_fc).mean()

    # 1.5x arm/wrist rotation emphasis (joints 16..21) for crisp waving & conversational gestures
    arm_rot_loss = F.smooth_l1_loss(pred_motion[..., 140 + 16 * 6 : 272], gt_motion[..., 140 + 16 * 6 : 272])

    # Differentiable 1-DOF knee-hinge loss (joints 4 & 5 must be pure Rx flexion: off-axis R[0,1],R[0,2],R[1,0],R[2,0] -> 0)
    knee_r6 = raw_pred[..., 140 + 4 * 6 : 140 + 6 * 6].reshape(-1, 2, 6)
    knee_mats = rot6d_to_matrix(knee_r6)
    knee_dof_loss = (
        knee_mats[..., 0, 1].pow(2)
        + knee_mats[..., 0, 2].pow(2)
        + knee_mats[..., 1, 0].pow(2)
        + knee_mats[..., 2, 0].pow(2)
    ).mean()

    # 3rd-order Jerk loss on rotations for fluid non-robotic dynamics
    d1_p = pred_seq[:, 1:] - pred_seq[:, :-1]
    d1_g = gt_seq[:, 1:] - gt_seq[:, :-1]
    if d1_p.shape[1] >= 2:
        jerk_loss = F.smooth_l1_loss(
            d1_p[:, 1:, 140:272] - d1_p[:, :-1, 140:272],
            d1_g[:, 1:, 140:272] - d1_g[:, :-1, 140:272],
        )
    else:
        jerk_loss = pred_motion.new_tensor(0.0)

    total = (
        2.5 * root_vel_loss
        + 2.0 * heading_loss
        + 1.5 * pos_loss
        + 1.2 * vel_loss
        + 2.0 * rot_loss
        + 1.5 * ext_loss
        + 1.0 * hips_y_loss
        + 20.0 * vel_mag_loss
        + 0.8 * temporal_vel_loss
        + 0.4 * fc_loss
        + 1.5 * skate_loss
        + 1.5 * arm_rot_loss
        + 2.0 * knee_dof_loss
        + 0.4 * jerk_loss
    )
    gt_amp = float(gt_speed.mean().item())
    pred_amp = float(pred_speed.mean().item())
    metrics = {
        "rot_mae": float(F.l1_loss(pred_motion[..., 140:272], gt_motion[..., 140:272]).item()),
        "root_vel_mae": float(F.l1_loss(pred_motion[..., 0:2], gt_motion[..., 0:2]).item()),
        "foot_skate": float(skate_loss.item()),
        "fc_acc": float(((torch.sigmoid(pred_fc_logits) > 0.5) == (gt_fc > 0.5)).float().mean().item()),
        "amp_ratio": pred_amp / max(1e-6, gt_amp),
    }
    return total, metrics
