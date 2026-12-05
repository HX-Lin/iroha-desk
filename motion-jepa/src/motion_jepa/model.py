from __future__ import annotations

import copy
import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(slots=True)
class NanoMotionJEPAConfig:
    in_dim: int = 272
    ctx_frames: int = 16
    fut_frames: int = 32
    patch_size: int = 4
    d_model: int = 192
    n_heads: int = 6
    enc_layers: int = 4
    flow_layers: int = 4
    dec_layers: int = 3
    text_dim: int = 384
    goal_dim: int = 3
    dropout: float = 0.05


def sinusoidal_time_emb(tau: torch.Tensor, dim: int) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(
        -math.log(10000.0) * torch.arange(0, half, device=tau.device, dtype=torch.float32) / max(1, half)
    )
    args = tau.float().unsqueeze(-1) * freqs.unsqueeze(0)
    emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
    if dim % 2 == 1:
        emb = F.pad(emb, (0, 1))
    return emb.to(tau.dtype)


class MotionEncoder(nn.Module):
    """Compresses T frames of 272-d motion into (T//4) x d_model isotropic latent tokens."""

    def __init__(self, cfg: NanoMotionJEPAConfig) -> None:
        super().__init__()
        self.patch_conv = nn.Conv1d(cfg.in_dim, cfg.d_model, kernel_size=cfg.patch_size, stride=cfg.patch_size)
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
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=cfg.enc_layers)
        self.norm = nn.LayerNorm(cfg.d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.patch_conv(x.transpose(1, 2))
        h = h + F.gelu(self.res_conv(h))
        h = h.transpose(1, 2)
        t_len = h.shape[1]
        h = h + self.pos_emb[:, :t_len]
        causal_mask = torch.triu(torch.ones(t_len, t_len, device=h.device, dtype=torch.bool), diagonal=1)
        h = self.transformer(h, mask=causal_mask)
        return self.norm(h)


class AdaLNFlowBlock(nn.Module):
    """Self-attention + Cross-attention block with AdaLN-Zero conditioning."""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.05) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model, elementwise_affine=False)
        self.self_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model)
        self.cross_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm3 = nn.LayerNorm(d_model, elementwise_affine=False)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model * 3),
            nn.GELU(),
            nn.Linear(d_model * 3, d_model),
        )
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(d_model, 6 * d_model))
        nn.init.zeros_(self.ada[-1].weight)
        nn.init.zeros_(self.ada[-1].bias)

    def forward(self, x: torch.Tensor, cross_kv: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        shift1, scale1, gate1, shift2, scale2, gate2 = self.ada(cond).chunk(6, dim=-1)
        h1 = self.norm1(x) * (1.0 + scale1.unsqueeze(1)) + shift1.unsqueeze(1)
        attn_out, _ = self.self_attn(h1, h1, h1, need_weights=False)
        x = x + gate1.unsqueeze(1) * attn_out

        h2 = self.norm2(x)
        cross_out, _ = self.cross_attn(h2, cross_kv, cross_kv, need_weights=False)
        x = x + cross_out

        h3 = self.norm3(x) * (1.0 + scale2.unsqueeze(1)) + shift2.unsqueeze(1)
        x = x + gate2.unsqueeze(1) * self.mlp(h3)
        return x


class LatentFlowPredictor(nn.Module):
    """4-step Latent Rectified Flow predictor with multi-token intent + goal + context Cross-Attn."""

    def __init__(self, cfg: NanoMotionJEPAConfig) -> None:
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
        self.goal_proj = nn.Sequential(
            nn.Linear(cfg.goal_dim, cfg.d_model),
            nn.GELU(),
            nn.Linear(cfg.d_model, cfg.d_model),
        )
        self.cond_mlp = nn.Sequential(
            nn.Linear(cfg.d_model + cfg.text_dim + cfg.goal_dim, cfg.d_model * 2),
            nn.SiLU(),
            nn.Linear(cfg.d_model * 2, cfg.d_model),
        )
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
        text_emb: torch.Tensor,
        spatial_goal: torch.Tensor,
    ) -> torch.Tensor:
        b = z_tau.shape[0]
        t_emb = sinusoidal_time_emb(tau, self.d_model)
        cond = self.cond_mlp(torch.cat([t_emb, text_emb, spatial_goal], dim=-1))
        intent_tokens = self.intent_proj(text_emb).view(b, 4, self.d_model)
        goal_token = self.goal_proj(spatial_goal).view(b, 1, self.d_model)
        cross_kv = torch.cat([intent_tokens, goal_token, z_ctx], dim=1)

        h = self.in_proj(z_tau) + self.pos_emb[:, : z_tau.shape[1]]
        for blk in self.blocks:
            h = blk(h, cross_kv, cond)
        return self.out_proj(self.out_norm(h))

    def sample(
        self,
        z_ctx: torch.Tensor,
        text_emb: torch.Tensor,
        spatial_goal: torch.Tensor,
        steps: int = 4,
        cfg_scale: float = 3.5,
        noise: torch.Tensor | None = None,
    ) -> torch.Tensor:
        b, _, d = z_ctx.shape
        n_fut = self.pos_emb.shape[1]
        z = noise if noise is not None else torch.randn(b, n_fut, d, device=z_ctx.device, dtype=z_ctx.dtype)
        dt = 1.0 / float(steps)
        zeros_text = torch.zeros_like(text_emb)
        zeros_goal = torch.zeros_like(spatial_goal)

        for i in range(steps):
            tau = torch.full((b,), float(i) * dt, device=z_ctx.device, dtype=z_ctx.dtype)
            v_cond = self.forward(z, tau, z_ctx, text_emb, spatial_goal)
            if cfg_scale != 1.0:
                v_uncond = self.forward(z, tau, z_ctx, zeros_text, zeros_goal)
                v = v_uncond + cfg_scale * (v_cond - v_uncond)
            else:
                v = v_cond
            z = z + dt * v
        return z


class FullBodyDecoder(nn.Module):
    """Decodes purely from z_fut into fut_frames of 272-d motion + 4 foot contacts (zero ctx shortcut)."""

    def __init__(self, cfg: NanoMotionJEPAConfig) -> None:
        super().__init__()
        self.patch_size = cfg.patch_size
        self.d_model = cfg.d_model
        dec_layer = nn.TransformerEncoderLayer(
            d_model=cfg.d_model,
            nhead=cfg.n_heads,
            dim_feedforward=cfg.d_model * 3,
            dropout=cfg.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(dec_layer, num_layers=cfg.dec_layers)
        self.upsample = nn.Linear(cfg.d_model, cfg.patch_size * cfg.d_model)
        self.refine = nn.Sequential(
            nn.Conv1d(cfg.d_model, cfg.d_model, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(cfg.d_model, cfg.d_model, kernel_size=3, padding=1),
            nn.GELU(),
        )
        self.motion_head = nn.Linear(cfg.d_model, cfg.in_dim)
        self.fc_head = nn.Linear(cfg.d_model, 4)

    def forward(self, z_fut: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b, n_fut, _ = z_fut.shape
        h = self.transformer(z_fut)
        up = self.upsample(h).reshape(b, n_fut * self.patch_size, self.d_model)
        ref = up + self.refine(up.transpose(1, 2)).transpose(1, 2)
        return self.motion_head(ref), self.fc_head(ref)


class NanoMotionJEPA(nn.Module):
    """V2 Expressive Nano Motion-JEPA with 32-frame 4-step Latent Rectified Flow."""

    def __init__(self, cfg: NanoMotionJEPAConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or NanoMotionJEPAConfig()
        self.context_encoder = MotionEncoder(self.cfg)
        self.target_encoder = copy.deepcopy(self.context_encoder)
        for p in self.target_encoder.parameters():
            p.requires_grad = False

        self.flow_predictor = LatentFlowPredictor(self.cfg)
        self.text_latent_proj = nn.Sequential(
            nn.Linear(self.cfg.text_dim, self.cfg.d_model),
            nn.GELU(),
            nn.Linear(self.cfg.d_model, self.cfg.d_model),
        )
        self.decoder = FullBodyDecoder(self.cfg)

    @torch.no_grad()
    def sync_target_encoder(self) -> None:
        self.target_encoder.load_state_dict(self.context_encoder.state_dict())

    def inference_parameter_count(self) -> int:
        modules = (self.context_encoder, self.flow_predictor, self.decoder)
        return sum(p.numel() for m in modules for p in m.parameters())

    @torch.no_grad()
    def generate(
        self,
        x_ctx: torch.Tensor,
        text_emb: torch.Tensor,
        spatial_goal: torch.Tensor,
        steps: int = 4,
        cfg_scale: float = 3.5,
        noise: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z_ctx = self.context_encoder(x_ctx)
        z_fut = self.flow_predictor.sample(
            z_ctx, text_emb, spatial_goal, steps=steps, cfg_scale=cfg_scale, noise=noise
        )
        pred_motion, pred_fc_logits = self.decoder(z_fut)
        return pred_motion, torch.sigmoid(pred_fc_logits), z_fut
