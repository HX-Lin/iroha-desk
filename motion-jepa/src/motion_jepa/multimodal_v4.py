from __future__ import annotations

import copy
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .model import AdaLNFlowBlock, sinusoidal_time_emb

EMOTION_LABELS: tuple[str, ...] = ("neutral", "happy", "alert", "thinking")


@dataclass(slots=True)
class MultimodalMotionJEPAConfig:
    body_dim: int = 272
    face_dim: int = 18  # 16 VRoid blendshapes + 2 gaze
    audio_dim: int = 16
    text_dim: int = 384
    goal_dim: int = 3
    num_emotions: int = 4
    ctx_frames: int = 16
    fut_frames: int = 32
    patch_size: int = 2
    d_model: int = 256
    n_heads: int = 8
    enc_layers: int = 4
    flow_layers: int = 6
    dec_layers: int = 3
    dropout: float = 0.05


class JointMotionEncoder(nn.Module):
    """Encodes joint Body(272) + masked Face(18) sequence into 15 Hz latent tokens."""

    def __init__(self, cfg: MultimodalMotionJEPAConfig) -> None:
        super().__init__()
        in_dim = cfg.body_dim + cfg.face_dim
        self.patch_conv = nn.Conv1d(in_dim, cfg.d_model, kernel_size=cfg.patch_size, stride=cfg.patch_size)
        self.res_conv = nn.Conv1d(cfg.d_model, cfg.d_model, kernel_size=3, padding=1)
        max_tokens = max(32, (cfg.ctx_frames + cfg.fut_frames) // cfg.patch_size)
        self.pos_emb = nn.Parameter(torch.randn(1, max_tokens, cfg.d_model) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=cfg.d_model,
            nhead=cfg.n_heads,
            dim_feedforward=cfg.d_model * 3,
            dropout=cfg.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=cfg.enc_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(cfg.d_model)

    def forward(self, x_body: torch.Tensor, x_face: torch.Tensor, face_mask: torch.Tensor | None = None) -> torch.Tensor:
        if face_mask is not None:
            x_face = x_face * face_mask.view(-1, 1, 1)
        x = torch.cat([x_body, x_face], dim=-1)
        h = self.patch_conv(x.transpose(1, 2))
        h = h + F.gelu(self.res_conv(h))
        h = h.transpose(1, 2)
        t_len = h.shape[1]
        h = h + self.pos_emb[:, :t_len]
        causal_mask = torch.triu(torch.ones(t_len, t_len, device=h.device, dtype=torch.bool), diagonal=1)
        h = self.transformer(h, mask=causal_mask)
        return self.norm(h)


class AudioProsodyEncoder(nn.Module):
    """Encodes 30 FPS audio prosody [B, 32, 16] into 15 Hz latent conditioning tokens [B, 16, D]."""

    def __init__(self, cfg: MultimodalMotionJEPAConfig) -> None:
        super().__init__()
        n_tok = cfg.fut_frames // cfg.patch_size
        self.conv = nn.Conv1d(cfg.audio_dim, cfg.d_model, kernel_size=cfg.patch_size, stride=cfg.patch_size)
        self.res = nn.Conv1d(cfg.d_model, cfg.d_model, kernel_size=3, padding=1)
        self.pos_emb = nn.Parameter(torch.randn(1, n_tok, cfg.d_model) * 0.02)
        self.norm = nn.LayerNorm(cfg.d_model)
        self.null_audio = nn.Parameter(torch.randn(1, n_tok, cfg.d_model) * 0.02)

    def forward(self, audio_fut: torch.Tensor, audio_mask: torch.Tensor) -> torch.Tensor:
        h = self.conv(audio_fut.transpose(1, 2))
        h = h + F.gelu(self.res(h))
        h = self.norm(h.transpose(1, 2) + self.pos_emb[:, : h.shape[2]])
        m = audio_mask.view(-1, 1, 1).to(h.dtype)
        return m * h + (1.0 - m) * self.null_audio


class MultimodalFlowPredictor(nn.Module):
    """Rectified Flow predictor conditioned on Audio + Text + Emotion + Goal + Context."""

    def __init__(self, cfg: MultimodalMotionJEPAConfig) -> None:
        super().__init__()
        self.d_model = cfg.d_model
        num_tokens = cfg.fut_frames // cfg.patch_size
        self.pos_emb = nn.Parameter(torch.randn(1, num_tokens, cfg.d_model) * 0.02)
        self.in_proj = nn.Linear(cfg.d_model, cfg.d_model)

        self.intent_proj = nn.Sequential(
            nn.Linear(cfg.text_dim, cfg.d_model * 4),
            nn.GELU(),
            nn.Linear(cfg.d_model * 4, 4 * cfg.d_model),
        )
        self.emotion_emb = nn.Embedding(cfg.num_emotions, cfg.d_model)
        self.goal_proj = nn.Sequential(
            nn.Linear(cfg.goal_dim, cfg.d_model),
            nn.GELU(),
            nn.Linear(cfg.d_model, cfg.d_model),
        )
        self.cond_mlp = nn.Sequential(
            nn.Linear(cfg.d_model * 3 + cfg.text_dim + cfg.goal_dim, cfg.d_model * 2),
            nn.SiLU(),
            nn.Linear(cfg.d_model * 2, cfg.d_model),
        )
        self.audio_local_proj = nn.Sequential(
            nn.Linear(cfg.d_model, cfg.d_model),
            nn.GELU(),
            nn.Linear(cfg.d_model, cfg.d_model),
        )
        self.audio_gate = nn.Parameter(torch.tensor(0.35))
        self.blocks = nn.ModuleList(
            [AdaLNFlowBlock(cfg.d_model, cfg.n_heads, cfg.dropout) for _ in range(cfg.flow_layers)]
        )
        self.out_norm = nn.LayerNorm(cfg.d_model)
        self.out_proj = nn.Linear(cfg.d_model, cfg.d_model)

    def forward(
        self,
        z_tau: torch.Tensor,
        tau: torch.Tensor,
        z_ctx: torch.Tensor,
        audio_tokens: torch.Tensor,
        text_emb: torch.Tensor,
        emotion_id: torch.Tensor,
        spatial_goal: torch.Tensor,
    ) -> torch.Tensor:
        b = z_tau.shape[0]
        t_emb = sinusoidal_time_emb(tau, self.d_model)
        emo = self.emotion_emb(emotion_id.long().clamp(0, self.emotion_emb.num_embeddings - 1))
        audio_pool = audio_tokens.mean(dim=1)
        cond = self.cond_mlp(torch.cat([t_emb, text_emb, emo, spatial_goal, audio_pool], dim=-1))

        intent_tokens = self.intent_proj(text_emb).view(b, 4, self.d_model)
        emo_token = emo.unsqueeze(1)
        goal_token = self.goal_proj(spatial_goal).view(b, 1, self.d_model)
        cross_kv = torch.cat([intent_tokens, emo_token, goal_token, audio_tokens, z_ctx], dim=1)

        h = (
            self.in_proj(z_tau)
            + self.pos_emb[:, : z_tau.shape[1]]
            + self.audio_gate * self.audio_local_proj(audio_tokens[:, : z_tau.shape[1]])
        )
        for blk in self.blocks:
            h = blk(h, cross_kv, cond)
        return self.out_proj(self.out_norm(h))


class JointBodyFaceDecoder(nn.Module):
    """Decodes 15 Hz joint latent [B, 16, D] (anchored by ctx tail) -> 30 FPS Body(272), FC(4), Face(16), Gaze(2)."""

    def __init__(self, cfg: MultimodalMotionJEPAConfig) -> None:
        super().__init__()
        self.patch_size = cfg.patch_size
        self.fut_frames = cfg.fut_frames
        self.ctx_tail_tokens = 4
        self.smooth_conv = nn.Sequential(
            nn.Conv1d(cfg.d_model, cfg.d_model, kernel_size=3, padding=1, padding_mode="replicate"),
            nn.GELU(),
            nn.Conv1d(cfg.d_model, cfg.d_model, kernel_size=3, padding=1, padding_mode="replicate"),
        )
        max_dec_frames = cfg.fut_frames + self.ctx_tail_tokens * cfg.patch_size
        self.pos_emb = nn.Parameter(torch.randn(1, max_dec_frames, cfg.d_model) * 0.02)
        dec_layer = nn.TransformerEncoderLayer(
            d_model=cfg.d_model,
            nhead=cfg.n_heads,
            dim_feedforward=cfg.d_model * 3,
            dropout=cfg.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(dec_layer, num_layers=cfg.dec_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(cfg.d_model)
        self.body_head = nn.Linear(cfg.d_model, cfg.body_dim)
        self.fc_head = nn.Linear(cfg.d_model, 4)
        self.face_head = nn.Sequential(
            nn.Linear(cfg.d_model, cfg.d_model // 2),
            nn.GELU(),
            nn.Linear(cfg.d_model // 2, 18),
        )

    def forward(
        self, z_fut: torch.Tensor, z_ctx: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if z_ctx is not None:
            z_tail = z_ctx[:, -self.ctx_tail_tokens :]
            z_in = torch.cat([z_tail, z_fut], dim=1)
        else:
            z_in = z_fut
        up = F.interpolate(
            z_in.transpose(1, 2),
            scale_factor=float(self.patch_size),
            mode="linear",
            align_corners=False,
        )
        h = (up + self.smooth_conv(up)).transpose(1, 2)
        h = h + self.pos_emb[:, : h.shape[1]]
        h = self.norm(self.transformer(h))
        h = h[:, -self.fut_frames :]
        pred_body = self.body_head(h)
        pred_fc_logits = self.fc_head(h)
        face_raw = self.face_head(h)
        pred_bs = torch.sigmoid(face_raw[..., :16])
        pred_gaze = 0.35 * torch.tanh(face_raw[..., 16:18])
        return pred_body, pred_fc_logits, pred_bs, pred_gaze


class MultimodalMotionJEPA(nn.Module):
    """Unified V4 Multimodal Motion-JEPA (Audio + Text + Emotion + Goal -> Joint Body + Face)."""

    def __init__(self, cfg: MultimodalMotionJEPAConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.context_encoder = JointMotionEncoder(cfg)
        self.target_encoder = copy.deepcopy(self.context_encoder)
        for p in self.target_encoder.parameters():
            p.requires_grad_(False)

        self.audio_encoder = AudioProsodyEncoder(cfg)
        self.flow_predictor = MultimodalFlowPredictor(cfg)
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

    @torch.no_grad()
    def update_ema(self, momentum: float = 0.996) -> None:
        for p_q, p_k in zip(self.context_encoder.parameters(), self.target_encoder.parameters()):
            p_k.data.mul_(momentum).add_(p_q.data, alpha=1.0 - momentum)

    def forward_stage1(
        self,
        x_body_full: torch.Tensor,
        x_face_full: torch.Tensor,
        face_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        n_ctx_tok = self.cfg.ctx_frames // self.cfg.patch_size
        with torch.no_grad():
            z_all_tgt = self.target_encoder(x_body_full, x_face_full, face_mask)
            z_fut_tgt = z_all_tgt[:, n_ctx_tok:].detach()

        z_all_ctx = self.context_encoder(x_body_full, x_face_full, face_mask)
        z_ctx = z_all_ctx[:, :n_ctx_tok]
        z_fut_online = z_all_ctx[:, n_ctx_tok:]
        pred_body, pred_fc, pred_bs, pred_gaze = self.decoder(z_fut_online, z_ctx)
        return z_ctx, z_fut_tgt, pred_body, pred_fc, pred_bs, pred_gaze

    def forward_stage2(
        self,
        x_body_ctx: torch.Tensor,
        x_face_ctx: torch.Tensor,
        x_body_fut: torch.Tensor,
        x_face_fut: torch.Tensor,
        face_mask: torch.Tensor,
        audio_fut: torch.Tensor,
        audio_mask: torch.Tensor,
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
        eff_text = text_emb.clone()
        eff_goal = spatial_goal.clone()

        if mod_drop:
            r = torch.rand(b, device=device)
            # 12% unconditional (CFG), 18% audio-only (drop text), 15% text-only (drop audio)
            drop_uncond = r < 0.12
            drop_text_only = (r >= 0.12) & (r < 0.30) & (audio_mask > 0.5)
            drop_audio_only = (r >= 0.30) & (r < 0.45)

            eff_text[drop_uncond | drop_text_only] = 0.0
            eff_goal[drop_uncond] = 0.0
            eff_audio_mask[drop_uncond | drop_audio_only] = 0.0

        audio_tokens = self.audio_encoder(audio_fut, eff_audio_mask)

        noise = torch.randn_like(z_fut_target)
        u = torch.rand(b, device=device)
        tau = 1.0 - torch.abs(1.0 - 2.0 * u) * 0.85
        tau = torch.where(torch.rand(b, device=device) < 0.15, torch.rand(b, device=device), tau)
        tau_b = tau.view(b, 1, 1)

        z_tau = (1.0 - tau_b) * noise + tau_b * z_fut_target
        v_target = z_fut_target - noise
        v_pred = self.flow_predictor(z_tau, tau, z_ctx, audio_tokens, eff_text, emotion_id, eff_goal)
        z_pred_x1 = z_tau + (1.0 - tau_b) * v_pred

        flow_loss = F.mse_loss(v_pred.float(), v_target.float())

        # Audio-Motion InfoNCE alignment on un-dropped audio samples
        audio_valid = eff_audio_mask > 0.5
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
            "audio_align_loss": audio_align_loss,
            "z_pred_x1": z_pred_x1,
            "z_fut_target": z_fut_target,
            "z_ctx": z_ctx,
        }
