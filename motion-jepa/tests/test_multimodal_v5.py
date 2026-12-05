from __future__ import annotations

import torch

from motion_jepa.multimodal_v5 import ClosedLoopMotionJEPAConfig, ClosedLoopMotionJEPA_V5


def test_v5_closed_loop_forward_shapes_and_no_depth() -> None:
    cfg = ClosedLoopMotionJEPAConfig(d_model=64, n_heads=4, enc_layers=2, flow_layers=2, dec_layers=2)
    model = ClosedLoopMotionJEPA_V5(cfg)
    b = 2
    out = model.forward_closed_loop(
        x_body_ctx=torch.randn(b, cfg.ctx_frames, cfg.body_dim),
        x_face_ctx=torch.randn(b, cfg.ctx_frames, cfg.face_dim),
        x_body_fut=torch.randn(b, cfg.fut_frames, cfg.body_dim),
        x_face_fut=torch.randn(b, cfg.fut_frames, cfg.face_dim),
        face_mask=torch.ones(b),
        audio_fut=torch.randn(b, cfg.fut_frames, cfg.audio_dim),
        audio_mask=torch.ones(b),
        front_rgb=torch.rand(b, 3, 128, 128),
        side_rgb=torch.rand(b, 3, 128, 128),
        tactile_obs=torch.randn(b, 16),
        obs_mask=torch.ones(b),
        text_emb=torch.randn(b, cfg.text_dim),
        emotion_id=torch.zeros(b, dtype=torch.long),
        spatial_goal=torch.zeros(b, cfg.goal_dim),
        mod_drop=False,
    )
    assert out["flow_loss"].ndim == 0
    assert out["aux_geo_loss"].ndim == 0
    assert out["aux_geo"].shape == (b, cfg.aux_geo_dim)
    assert out["z_pred_x1"].shape == (b, cfg.fut_frames // cfg.patch_size, cfg.d_model)


def test_v5_obs_dropout_uses_null_tokens() -> None:
    cfg = ClosedLoopMotionJEPAConfig(d_model=64, n_heads=4, enc_layers=1, flow_layers=1, dec_layers=1)
    model = ClosedLoopMotionJEPA_V5(cfg).eval()
    front = torch.rand(1, 3, 128, 128)
    side = torch.rand(1, 3, 128, 128)
    tac = torch.randn(1, 16)
    mask0 = torch.zeros(1)
    vis0, _ = model.visual_encoder(front, side, mask0)
    tac0 = model.tactile_encoder(tac, mask0)
    assert torch.allclose(vis0, model.visual_encoder.null_visual)
    assert torch.allclose(tac0, model.tactile_encoder.null_tactile)


def test_v5_obs_conditioning_receives_nonzero_gradient() -> None:
    cfg = ClosedLoopMotionJEPAConfig(d_model=64, n_heads=4, enc_layers=1, flow_layers=1, dec_layers=1)
    model = ClosedLoopMotionJEPA_V5(cfg)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    b = 2
    for _ in range(2):
        opt.zero_grad()
        out = model.forward_closed_loop(
            x_body_ctx=torch.randn(b, cfg.ctx_frames, cfg.body_dim),
            x_face_ctx=torch.randn(b, cfg.ctx_frames, cfg.face_dim),
            x_body_fut=torch.randn(b, cfg.fut_frames, cfg.body_dim),
            x_face_fut=torch.randn(b, cfg.fut_frames, cfg.face_dim),
            face_mask=torch.ones(b),
            audio_fut=torch.randn(b, cfg.fut_frames, cfg.audio_dim),
            audio_mask=torch.ones(b),
            front_rgb=torch.rand(b, 3, 128, 128),
            side_rgb=torch.rand(b, 3, 128, 128),
            tactile_obs=torch.randn(b, 16),
            obs_mask=torch.ones(b),
            text_emb=torch.randn(b, cfg.text_dim),
            emotion_id=torch.zeros(b, dtype=torch.long),
            spatial_goal=torch.zeros(b, cfg.goal_dim),
            mod_drop=False,
        )
        (out["flow_loss"] + out["aux_geo_loss"]).backward()
        opt.step()
    grad = model.flow_predictor.obs_cond_proj[-1].weight.grad
    assert grad is not None
    assert float(grad.abs().max().item()) > 0.0
