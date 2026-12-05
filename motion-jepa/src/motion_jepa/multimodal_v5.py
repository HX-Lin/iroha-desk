from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from .model import sinusoidal_time_emb
from .multimodal_v4 import (
    AudioProsodyEncoder,
    JointBodyFaceDecoder,
    JointMotionEncoder,
    MultimodalFlowPredictor,
    MultimodalMotionJEPAConfig,
)

# Aux 3D geometry targets extracted strictly from Dual-View RGB (NO Depth!):
# [s, l_grip, r_grip, l_kt_clear, r_kt_clear, l_strap_dist, r_strap_dist]
AUX_GEO_TACTILE_INDICES: tuple[int, ...] = (0, 2, 3, 8, 9, 6, 7)


@dataclass(slots=True)
class ClosedLoopMotionJEPAConfig(MultimodalMotionJEPAConfig):
    obs_img_size: int = 128
    tactile_dim: int = 16
    n_visual_tokens: int = 8  # 4 spatial grid tokens x 2 views (Front + Right-Side)
    n_tactile_tokens: int = 2
    aux_geo_dim: int = 7


class DualViewVisualEncoder(nn.Module):
    """Encodes Dual-View RGB (Front + Right-Side, NO Depth!) into [B, 8, D] visual tokens + 3D aux geo."""

    def __init__(self, cfg: ClosedLoopMotionJEPAConfig) -> None:
        super().__init__()
        self.d_model = cfg.d_model
        self.stem = nn.Sequential(
            nn.Conv2d(3, 24, kernel_size=5, stride=2, padding=2),
            nn.GroupNorm(4, 24),
            nn.SiLU(),
            nn.Conv2d(24, 48, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, 48),
            nn.SiLU(),
            nn.Conv2d(48, 96, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, 96),
            nn.SiLU(),
            nn.Conv2d(96, 128, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, 128),
            nn.SiLU(),
            nn.AdaptiveAvgPool2d((2, 2)),
        )
        self.proj = nn.Linear(128, cfg.d_model)
        self.norm = nn.LayerNorm(cfg.d_model)
        self.view_emb = nn.Parameter(torch.randn(1, 2, 1, cfg.d_model) * 0.02)
        self.grid_pos_emb = nn.Parameter(torch.randn(1, 1, 4, cfg.d_model) * 0.02)
        self.null_visual = nn.Parameter(torch.randn(1, cfg.n_visual_tokens, cfg.d_model) * 0.02)
        self.aux_geo_head = nn.Sequential(
            nn.Linear(cfg.d_model, 128),
            nn.GELU(),
            nn.Linear(128, cfg.aux_geo_dim),
        )

    def _encode_single_view(self, img: torch.Tensor) -> torch.Tensor:
        feat = self.stem(img)  # [B, 128, 2, 2]
        tokens = feat.flatten(2).transpose(1, 2)  # [B, 4, 128]
        return self.norm(self.proj(tokens))  # [B, 4, D]

    def forward(
        self,
        front_rgb: torch.Tensor,
        side_rgb: torch.Tensor,
        obs_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b = front_rgb.shape[0]
        f_tok = self._encode_single_view(front_rgb)
        s_tok = self._encode_single_view(side_rgb)
        stacked = torch.stack([f_tok, s_tok], dim=1)  # [B, 2, 4, D]
        stacked = stacked + self.view_emb + self.grid_pos_emb
        vis_raw = stacked.view(b, 8, self.d_model)

        aux_geo = self.aux_geo_head(vis_raw.mean(dim=1))
        m = obs_mask.view(b, 1, 1).to(vis_raw.dtype)
        vis_tokens = m * vis_raw + (1.0 - m) * self.null_visual.to(vis_raw.dtype)
        return vis_tokens, aux_geo


class TactileTensionEncoder(nn.Module):
    """Encodes 16-d live strap tension, grip, and keytar clearance into [B, 2, D] tokens."""

    def __init__(self, cfg: ClosedLoopMotionJEPAConfig) -> None:
        super().__init__()
        self.d_model = cfg.d_model
        self.n_tokens = cfg.n_tactile_tokens
        self.net = nn.Sequential(
            nn.LayerNorm(cfg.tactile_dim),
            nn.Linear(cfg.tactile_dim, cfg.d_model),
            nn.GELU(),
            nn.Linear(cfg.d_model, cfg.n_tactile_tokens * cfg.d_model),
        )
        self.norm = nn.LayerNorm(cfg.d_model)
        self.null_tactile = nn.Parameter(torch.randn(1, cfg.n_tactile_tokens, cfg.d_model) * 0.02)

    def forward(self, tactile_obs: torch.Tensor, obs_mask: torch.Tensor) -> torch.Tensor:
        b = tactile_obs.shape[0]
        h = self.norm(self.net(tactile_obs).view(b, self.n_tokens, self.d_model))
        m = obs_mask.view(b, 1, 1).to(h.dtype)
        return m * h + (1.0 - m) * self.null_tactile.to(h.dtype)


class ClosedLoopFlowPredictor(MultimodalFlowPredictor):
    """V5 Rectified Flow predictor conditioned on Dual-View RGB + Tactile + V4 modalities."""

    def __init__(self, cfg: ClosedLoopMotionJEPAConfig) -> None:
        super().__init__(cfg)
        self.obs_cond_proj = nn.Sequential(
            nn.Linear(cfg.d_model * 2, cfg.d_model),
            nn.GELU(),
            nn.Linear(cfg.d_model, cfg.d_model),
        )
        nn.init.zeros_(self.obs_cond_proj[-1].weight)
        nn.init.zeros_(self.obs_cond_proj[-1].bias)
        self.obs_gate = nn.Parameter(torch.full((1,), 0.25))

    def forward(  # type: ignore[override]
        self,
        z_tau: torch.Tensor,
        tau: torch.Tensor,
        z_ctx: torch.Tensor,
        audio_tokens: torch.Tensor,
        text_emb: torch.Tensor,
        emotion_id: torch.Tensor,
        spatial_goal: torch.Tensor,
        visual_tokens: torch.Tensor | None = None,
        tactile_tokens: torch.Tensor | None = None,
    ) -> torch.Tensor:
        b = z_tau.shape[0]
        t_emb = sinusoidal_time_emb(tau, self.d_model)
        emo = self.emotion_emb(emotion_id.long().clamp(0, self.emotion_emb.num_embeddings - 1))
        audio_pool = audio_tokens.mean(dim=1)
        cond = self.cond_mlp(torch.cat([t_emb, text_emb, emo, spatial_goal, audio_pool], dim=-1))

        intent_tokens = self.intent_proj(text_emb).view(b, 4, self.d_model)
        emo_token = emo.unsqueeze(1)
        goal_token = self.goal_proj(spatial_goal).view(b, 1, self.d_model)

        kv_parts = [intent_tokens, emo_token, goal_token, audio_tokens, z_ctx]
        if visual_tokens is not None and tactile_tokens is not None:
            obs_pool = torch.cat([visual_tokens.mean(dim=1), tactile_tokens.mean(dim=1)], dim=-1)
            cond = cond + self.obs_gate * self.obs_cond_proj(obs_pool)
            kv_parts.extend([visual_tokens, tactile_tokens])

        cross_kv = torch.cat(kv_parts, dim=1)
        h = (
            self.in_proj(z_tau)
            + self.pos_emb[:, : z_tau.shape[1]]
            + self.audio_gate * self.audio_local_proj(audio_tokens[:, : z_tau.shape[1]])
        )
        for blk in self.blocks:
            h = blk(h, cross_kv, cond)
        return self.out_proj(self.out_norm(h))


class ClosedLoopMotionJEPA_V5(nn.Module):
    """V5 Closed-Loop Multimodal Motion-JEPA (Dual-View RGB + Tactile/Tension, NO Depth)."""

    def __init__(self, cfg: ClosedLoopMotionJEPAConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.context_encoder = JointMotionEncoder(cfg)
        self.target_encoder = copy.deepcopy(self.context_encoder)
        for p in self.target_encoder.parameters():
            p.requires_grad_(False)

        self.audio_encoder = AudioProsodyEncoder(cfg)
        self.visual_encoder = DualViewVisualEncoder(cfg)
        self.tactile_encoder = TactileTensionEncoder(cfg)
        self.flow_predictor = ClosedLoopFlowPredictor(cfg)
        self.decoder = JointBodyFaceDecoder(cfg)
        self.text_align_proj = nn.Sequential(
            nn.Linear(cfg.text_dim, cfg.d_model),
            nn.GELU(),
            nn.Linear(cfg.d_model, cfg.d_model),
        )
        self.audio_align_proj = nn.Sequential(
            nn.Linear(cfg.d_model, cfg.d_model),
            nn.GELU(),
            nn.Linear(cfg.d_model, cfg.d_model),
        )

    def load_v4_pretrained(self, ckpt_path: str | Path) -> tuple[list[str], list[str]]:
        state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        sd = state["model"] if "model" in state else state
        missing, unexpected = self.load_state_dict(sd, strict=False)
        return missing, unexpected

    def forward_closed_loop(
        self,
        x_body_ctx: torch.Tensor,
        x_face_ctx: torch.Tensor,
        x_body_fut: torch.Tensor,
        x_face_fut: torch.Tensor,
        face_mask: torch.Tensor,
        audio_fut: torch.Tensor,
        audio_mask: torch.Tensor,
        front_rgb: torch.Tensor,
        side_rgb: torch.Tensor,
        tactile_obs: torch.Tensor,
        obs_mask: torch.Tensor,
        text_emb: torch.Tensor,
        emotion_id: torch.Tensor,
        spatial_goal: torch.Tensor,
        mod_drop: bool = True,
    ) -> dict[str, torch.Tensor]:
        b = x_body_ctx.shape[0]
        device = x_body_ctx.device
        n_ctx_tok = self.cfg.ctx_frames // self.cfg.patch_size
        x_body_full = torch.cat([x_body_ctx, x_body_fut], dim=1)
        x_face_full = torch.cat([x_face_ctx, x_face_fut], dim=1)
        with torch.no_grad():
            z_ctx = self.context_encoder(x_body_ctx, x_face_ctx, face_mask)
            z_fut_target = self.target_encoder(x_body_full, x_face_full, face_mask)[:, n_ctx_tok:].detach()

        eff_audio_mask = audio_mask.clone()
        eff_obs_mask = obs_mask.clone()
        eff_text = text_emb.clone()
        eff_goal = spatial_goal.clone()

        if mod_drop:
            r = torch.rand(b, device=device)
            drop_uncond = r < 0.12
            drop_obs = (r >= 0.12) & (r < 0.24)
            drop_text_only = (r >= 0.24) & (r < 0.36) & (audio_mask > 0.5)
            drop_audio_only = (r >= 0.36) & (r < 0.50)

            eff_text[drop_uncond | drop_text_only] = 0.0
            eff_goal[drop_uncond] = 0.0
            eff_audio_mask[drop_uncond | drop_audio_only] = 0.0
            eff_obs_mask[drop_uncond | drop_obs] = 0.0

        audio_tokens = self.audio_encoder(audio_fut, eff_audio_mask)
        # Visual encoder runs on un-dropped obs_mask for aux_geo supervision, then uses eff_obs_mask for flow
        _, aux_geo = self.visual_encoder(front_rgb, side_rgb, obs_mask)
        visual_tokens, _ = self.visual_encoder(front_rgb, side_rgb, eff_obs_mask)
        tactile_tokens = self.tactile_encoder(tactile_obs, eff_obs_mask)

        noise = torch.randn_like(z_fut_target)
        u = torch.rand(b, device=device)
        tau = 1.0 - torch.abs(1.0 - 2.0 * u) * 0.85
        tau = torch.where(torch.rand(b, device=device) < 0.15, torch.rand(b, device=device), tau)
        tau_b = tau.view(b, 1, 1)

        z_tau = (1.0 - tau_b) * noise + tau_b * z_fut_target
        v_target = z_fut_target - noise
        v_pred = self.flow_predictor(
            z_tau,
            tau,
            z_ctx,
            audio_tokens,
            eff_text,
            emotion_id,
            eff_goal,
            visual_tokens=visual_tokens,
            tactile_tokens=tactile_tokens,
        )
        z_pred_x1 = z_tau + (1.0 - tau_b) * v_pred

        flow_loss = F.mse_loss(v_pred.float(), v_target.float())

        obs_valid = obs_mask.view(-1) > 0.5
        if int(obs_valid.sum().item()) >= 1:
            aux_tgt = tactile_obs[obs_valid][:, AUX_GEO_TACTILE_INDICES]
            aux_geo_loss = F.smooth_l1_loss(aux_geo[obs_valid].float(), aux_tgt.float(), beta=0.05)
        else:
            aux_geo_loss = flow_loss.new_tensor(0.0)

        audio_valid = eff_audio_mask.view(-1) > 0.5
        if int(audio_valid.sum().item()) >= 2:
            z_a = F.normalize(z_pred_x1[audio_valid].mean(dim=1).float(), p=2, dim=-1)
            a_p = F.normalize(self.audio_align_proj(audio_tokens[audio_valid].mean(dim=1)).float(), p=2, dim=-1)
            logits = (z_a @ a_p.T) / 0.12
            labels = torch.arange(z_a.shape[0], device=device)
            audio_align_loss = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))
        else:
            audio_align_loss = flow_loss.new_tensor(0.0)

        return {
            "flow_loss": flow_loss,
            "aux_geo_loss": aux_geo_loss,
            "audio_align_loss": audio_align_loss,
            "aux_geo": aux_geo,
            "z_pred_x1": z_pred_x1,
            "z_fut_target": z_fut_target,
            "z_ctx": z_ctx,
        }
