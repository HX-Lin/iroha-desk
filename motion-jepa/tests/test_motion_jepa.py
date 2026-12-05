from __future__ import annotations

from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

from motion_jepa.losses import (
    intent_latent_contrastive_loss,
    latent_collapse_metrics,
    physical_decoder_loss,
    vicreg_loss,
)
from motion_jepa.model import NanoMotionJEPA, NanoMotionJEPAConfig
from motion_jepa.retarget import SMPL22_TO_VRM_BONES, motion272_to_vrm_pose
from motion_jepa.train import export_inference_onnx


def test_model_param_budget_and_flow_sampling() -> None:
    cfg = NanoMotionJEPAConfig()
    model = NanoMotionJEPA(cfg)
    params = model.inference_parameter_count()
    assert 2_500_000 <= params <= 8_500_000, f"Unexpected param count: {params}"

    x_ctx = torch.randn(4, cfg.ctx_frames, cfg.in_dim)
    x_fut = torch.randn(4, cfg.fut_frames, cfg.in_dim)
    txt = torch.randn(4, cfg.text_dim)
    goal = torch.zeros(4, cfg.goal_dim)
    fc = torch.zeros(4, cfg.fut_frames, 4)

    pred_motion, pred_fc_prob, z_fut = model.generate(x_ctx, txt, goal, steps=4, cfg_scale=3.5)
    assert pred_motion.shape == (4, cfg.fut_frames, cfg.in_dim)
    assert pred_fc_prob.shape == (4, cfg.fut_frames, 4)
    assert z_fut.shape == (4, cfg.fut_frames // cfg.patch_size, cfg.d_model)

    mean = torch.zeros(cfg.in_dim)
    std = torch.ones(cfg.in_dim)
    _, logits = model.decoder(z_fut)
    loss, m = physical_decoder_loss(pred_motion, x_fut, logits, fc, x_ctx[:, -1, :], mean, std)
    assert torch.isfinite(loss)
    assert 0.0 <= m["fc_acc"] <= 1.0
    assert m["amp_ratio"] > 0.0

    nce = intent_latent_contrastive_loss(z_fut, txt, model.text_latent_proj)
    assert torch.isfinite(nce)


def test_anti_collapse_vicreg_and_erank() -> None:
    healthy = torch.randn(64, 8, 192)
    collapsed = torch.ones(64, 8, 192) * 0.5
    mh = latent_collapse_metrics(healthy)
    mc = latent_collapse_metrics(collapsed)
    assert mh["eRank"] > 90.0
    assert mc["eRank"] < 2.0

    reg_h, var_h, _ = vicreg_loss(healthy)
    reg_c, var_c, _ = vicreg_loss(collapsed)
    assert var_c > var_h
    assert reg_c > reg_h


def test_retarget_and_onnx_cpu_inference(tmp_path: Path) -> None:
    frame = np.zeros(272, dtype=np.float32)
    for j in range(22):
        # identity 6D rotation [1,0,0, 0,1,0]
        frame[140 + j * 6 + 0] = 1.0
        frame[140 + j * 6 + 4] = 1.0
    pose = motion272_to_vrm_pose(frame)
    assert len(pose["bones"]) == len(SMPL22_TO_VRM_BONES) == 22

    cfg = NanoMotionJEPAConfig()
    model = NanoMotionJEPA(cfg)
    onnx_path = tmp_path / "nano_jepa_v2.onnx"
    export_inference_onnx(model, onnx_path)
    assert onnx_path.exists()

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    out = sess.run(
        None,
        {
            "x_ctx": np.random.randn(1, cfg.ctx_frames, cfg.in_dim).astype(np.float32),
            "text_emb": np.random.randn(1, cfg.text_dim).astype(np.float32),
            "spatial_goal": np.zeros((1, cfg.goal_dim), dtype=np.float32),
            "noise": np.random.randn(1, cfg.fut_frames // cfg.patch_size, cfg.d_model).astype(np.float32),
        },
    )
    assert out[0].shape == (1, cfg.fut_frames, cfg.in_dim)
    assert out[1].shape == (1, cfg.fut_frames, 4)


def test_constrained_sampler_shapes_and_speed_limit(tmp_path: Path) -> None:
    from motion_jepa.constrained_sampler import ConstrainedMotionSampler

    cfg = NanoMotionJEPAConfig()
    model = NanoMotionJEPA(cfg)
    ckpt_p = tmp_path / "best.pt"
    from dataclasses import asdict
    torch.save({"model": model.state_dict(), "cfg": asdict(cfg)}, ckpt_p)

    ref_p = tmp_path / "ref.pt"
    torch.save(
        {
            "z_ref_seq": torch.randn(8, 5, cfg.fut_frames // cfg.patch_size, cfg.d_model),
            "text_embs": torch.randn(8, cfg.text_dim),
            "goals": torch.zeros(8, cfg.goal_dim),
            "start_poses": torch.randn(8, 132),
            "captions": [f"ref_{i}" for i in range(8)],
            "head_fwd_max": torch.full((8,), 0.22),
            "knee_width_max": torch.full((8,), 0.30),
        },
        ref_p,
    )

    sampler = ConstrainedMotionSampler(ckpt_p, ref_p, device="cpu")
    raw, fc, ref_cap, lat_ms = sampler.rollout(
        norm_ctx_init=np.zeros((cfg.ctx_frames, cfg.in_dim), dtype=np.float32),
        text_emb=np.random.randn(1, cfg.text_dim).astype(np.float32),
        spatial_goal=np.zeros((1, cfg.goal_dim), dtype=np.float32),
        mean=np.zeros(cfg.in_dim, dtype=np.float32),
        std=np.ones(cfg.in_dim, dtype=np.float32),
        n_frames=64,
    )
    assert raw.shape == (64, cfg.in_dim)
    assert fc.shape == (64, 4)
    assert ref_cap.startswith("ref_")
    assert lat_ms > 0.0
    assert np.all(np.isfinite(raw))
    assert float(np.linalg.norm(raw[:, 0:2], axis=-1).max()) <= 0.0145


def test_biomechanical_upright_torso_and_knee_splay_clamp() -> None:
    from motion_jepa.constrained_sampler import ConstrainedMotionSampler
    from motion_jepa.retarget import rot6d_to_matrix

    t_len = 16
    raw = np.zeros((t_len, 272), dtype=np.float32)
    raw[:, 9] = 0.65
    # Identity 6D for all 22 joints
    for j in range(22):
        raw[:, 140 + j * 6 + 0] = 1.0
        raw[:, 140 + j * 6 + 4] = 1.0

    # Severe 45-deg forward pitch on Hips (0), Spine (3), Chest (6)
    ang = np.deg2rad(45.0)
    ca, sa = float(np.cos(ang)), float(np.sin(ang))
    for j in (0, 3, 6):
        raw[:, 140 + j * 6 + 0] = 1.0
        raw[:, 140 + j * 6 + 1] = 0.0
        raw[:, 140 + j * 6 + 2] = 0.0
        raw[:, 140 + j * 6 + 3] = 0.0
        raw[:, 140 + j * 6 + 4] = ca
        raw[:, 140 + j * 6 + 5] = -sa

    # Severe 45-deg outward frog-splay on LeftUpperLeg (1, Rz(+45)) & RightUpperLeg (2, Rz(-45))
    raw[:, 140 + 1 * 6 + 0] = ca
    raw[:, 140 + 1 * 6 + 1] = -sa
    raw[:, 140 + 1 * 6 + 3] = sa
    raw[:, 140 + 1 * 6 + 4] = ca

    raw[:, 140 + 2 * 6 + 0] = ca
    raw[:, 140 + 2 * 6 + 1] = sa
    raw[:, 140 + 2 * 6 + 3] = -sa
    raw[:, 140 + 2 * 6 + 4] = ca

    fc = np.ones((t_len, 4), dtype=np.float32)
    constrained = ConstrainedMotionSampler._apply_biomechanical_constraints(raw, fc)
    mats = rot6d_to_matrix(torch.from_numpy(constrained[:, 140:272].reshape(t_len, 22, 6))).numpy()

    for j in (0, 3, 6):
        pitch_deg = np.degrees(np.arctan2(mats[:, j, 2, 1], mats[:, j, 1, 1]))
        assert float(pitch_deg.max()) <= 10.0

    # Thigh vector d = -R[:, :, 1]: outward X component must be <= sin(16 deg)
    sin_limit = float(np.sin(np.deg2rad(16.0)))
    assert float((-mats[:, 1, 0, 1]).max()) <= sin_limit
    assert float((mats[:, 2, 0, 1]).max()) <= sin_limit


def test_beat2_face_mapping_and_face_head(tmp_path: Path) -> None:
    from dataclasses import asdict
    from motion_jepa.constrained_sampler import ConstrainedMotionSampler
    from motion_jepa.face_head import (
        ARKIT_51_NAMES,
        VROID_FACE_16_NAMES,
        FaceHeadConfig,
        FacialExpressionHead,
        arkit51_to_vroid18,
        compute_flame_pinv,
        flame103_to_arkit51,
    )

    assert len(ARKIT_51_NAMES) == 51
    assert len(VROID_FACE_16_NAMES) == 16

    mat = np.eye(51, 103, dtype=np.float32)
    pinv_mat = compute_flame_pinv(mat)
    assert pinv_mat.shape == (103, 51)
    flame = np.zeros((10, 103), dtype=np.float32)
    flame[:, 8] = 0.8  # eyeBlinkLeft
    flame[:, 43] = 0.6  # mouthSmileLeft
    flame[:, 44] = 0.6  # mouthSmileRight
    arkit = flame103_to_arkit51(flame, pinv_mat)
    assert arkit.shape == (10, 51)
    bs, gz = arkit51_to_vroid18(arkit)
    assert bs.shape == (10, 16)
    assert gz.shape == (10, 2)
    assert float(bs[:, 0].mean()) > 0.7  # Fcl_EYE_Close_L
    assert float(bs[:, 12].mean()) > 0.5  # Fcl_MTH_Up

    f_cfg = FaceHeadConfig()
    fh = FacialExpressionHead(f_cfg)
    assert fh.parameter_count() < 800_000
    z_fut = torch.randn(2, 8, f_cfg.body_dim)
    txt = torch.randn(2, f_cfg.text_dim)
    vroid_bs, gaze_xy, flame_pred = fh(z_fut, txt)
    assert vroid_bs.shape == (2, 32, 16)
    assert gaze_xy.shape == (2, 32, 2)
    assert flame_pred.shape == (2, 32, 103)

    # Test rollout_with_face
    cfg = NanoMotionJEPAConfig()
    model = NanoMotionJEPA(cfg)
    ckpt_p = tmp_path / "best.pt"
    torch.save({"model": model.state_dict(), "cfg": asdict(cfg)}, ckpt_p)
    fh_p = tmp_path / "face_head.pt"
    torch.save({"model": fh.state_dict(), "cfg": asdict(f_cfg)}, fh_p)
    sampler = ConstrainedMotionSampler(ckpt_p, face_head_path=fh_p, device="cpu")
    raw, fc, out_bs, out_gz, _, _ = sampler.rollout_with_face(
        norm_ctx_init=np.zeros((cfg.ctx_frames, cfg.in_dim), dtype=np.float32),
        text_emb=np.random.randn(1, cfg.text_dim).astype(np.float32),
        spatial_goal=np.zeros((1, cfg.goal_dim), dtype=np.float32),
        mean=np.zeros(cfg.in_dim, dtype=np.float32),
        std=np.ones(cfg.in_dim, dtype=np.float32),
        n_frames=48,
    )
    assert raw.shape == (48, cfg.in_dim)
    assert fc.shape == (48, 4)
    assert out_bs.shape == (48, 16)
    assert out_gz.shape == (48, 2)


def test_arm_torso_and_cross_leg_clearance() -> None:
    from motion_jepa.retarget import enforce_anatomical_leg_dof, enforce_arm_torso_clearance, rot6d_to_matrix

    t_len = 8
    raw = np.zeros((t_len, 272), dtype=np.float32)
    raw[:, 9] = 0.88
    for j in range(22):
        raw[:, 140 + j * 6 + 0] = 1.0
        raw[:, 140 + j * 6 + 4] = 1.0

    # Force LeftUpperLeg (1) 20 deg inward across midline (Rz(-20 deg) -> thigh points -X)
    ang_l = np.deg2rad(-20.0)
    cl, sl = float(np.cos(ang_l)), float(np.sin(ang_l))
    raw[:, 140 + 1 * 6 + 0] = cl
    raw[:, 140 + 1 * 6 + 1] = -sl
    raw[:, 140 + 1 * 6 + 3] = sl
    raw[:, 140 + 1 * 6 + 4] = cl

    # Force LeftUpperArm (16) sharply inward into chest (Rz(-100 deg))
    ang_a = np.deg2rad(-100.0)
    ca, sa = float(np.cos(ang_a)), float(np.sin(ang_a))
    raw[:, 140 + 16 * 6 + 0] = ca
    raw[:, 140 + 16 * 6 + 1] = -sa
    raw[:, 140 + 16 * 6 + 3] = sa
    raw[:, 140 + 16 * 6 + 4] = ca

    out = enforce_arm_torso_clearance(enforce_anatomical_leg_dof(raw))
    mats = rot6d_to_matrix(torch.from_numpy(out[:, 140:272].reshape(t_len, 22, 6))).numpy()

    # Left thigh inward crossing clamped within <= 4 deg (d_x >= -sin(4 deg))
    assert float((-mats[:, 1, 0, 1]).min()) >= -float(np.sin(np.deg2rad(4.0)))
    # Left upper arm pushed cleanly outward from chest (u_x >= 0.15)
    assert float(mats[:, 16, 0, 0].min()) >= 0.15
