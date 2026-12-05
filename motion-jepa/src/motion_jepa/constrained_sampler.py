from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .face_head import FaceHeadConfig, FacialExpressionHead
from .model import NanoMotionJEPA, NanoMotionJEPAConfig
from .retarget import enforce_anatomical_leg_dof, enforce_arm_torso_clearance, rot6d_to_matrix


class ConstrainedMotionSampler:
    """Time-advancing Reference-guided 4-step Heun Rectified Flow sampler with CFG Rescaling."""

    def __init__(
        self,
        ckpt_path: Path,
        ref_index_path: Path | None = None,
        face_head_path: Path | None = None,
        device: str = "cpu",
    ) -> None:
        state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        self.cfg = NanoMotionJEPAConfig(**state["cfg"])
        self.device = device
        self.model = NanoMotionJEPA(self.cfg).to(device).eval()
        self.model.load_state_dict(state["model"])

        self.face_head: FacialExpressionHead | None = None
        fh_path = face_head_path if face_head_path is not None else (ckpt_path.parents[1] / "face_head.pt")
        if fh_path.exists():
            fh_state = torch.load(fh_path, map_location="cpu", weights_only=True)
            f_cfg = FaceHeadConfig(**fh_state["cfg"])
            self.face_head = FacialExpressionHead(f_cfg).to(device).eval()
            self.face_head.load_state_dict(fh_state["model"])

        self.z_ref_seq: torch.Tensor | None = None  # [N, M, 8, D]
        self.ref_texts: torch.Tensor | None = None
        self.ref_goals: torch.Tensor | None = None
        self.ref_poses: torch.Tensor | None = None
        self.ref_captions: list[str] = []
        self.ref_head_fwd: torch.Tensor | None = None
        self.ref_knee_width: torch.Tensor | None = None

        if ref_index_path is not None and ref_index_path.exists():
            idx = torch.load(ref_index_path, map_location="cpu", weights_only=True)
            if "z_ref_seq" in idx:
                self.z_ref_seq = idx["z_ref_seq"].float().to(device)
            elif "z_refs" in idx:
                self.z_ref_seq = idx["z_refs"].float().unsqueeze(1).to(device)
            self.ref_texts = F.normalize(idx["text_embs"].float().to(device), p=2, dim=-1)
            self.ref_goals = idx["goals"].float().to(device)
            self.ref_poses = F.normalize(idx["start_poses"].float().to(device), p=2, dim=-1)
            self.ref_captions = list(idx["captions"])
            n_refs = len(self.ref_captions)
            self.ref_head_fwd = (
                idx["head_fwd_max"].float().to(device)
                if "head_fwd_max" in idx
                else torch.zeros(n_refs, device=device)
            )
            self.ref_knee_width = (
                idx["knee_width_max"].float().to(device)
                if "knee_width_max" in idx
                else torch.zeros(n_refs, device=device)
            )

    @torch.no_grad()
    def retrieve_reference_seq(
        self,
        text_emb: torch.Tensor,
        spatial_goal: torch.Tensor,
        start_rot6d: torch.Tensor,
        top_k: int = 1,
    ) -> tuple[torch.Tensor | None, str]:
        if self.z_ref_seq is None or self.ref_texts is None:
            return None, ""
        t_q = F.normalize(text_emb.float(), p=2, dim=-1)
        p_q = F.normalize(start_rot6d.float(), p=2, dim=-1)
        text_sim = (t_q @ self.ref_texts.T).squeeze(0)
        goal_dist = torch.sum((self.ref_goals - spatial_goal.float()) ** 2, dim=-1)
        goal_sim = torch.exp(-goal_dist / 0.5)
        pose_sim = (p_q @ self.ref_poses.T).squeeze(0)

        posture_penalty = torch.zeros_like(text_sim)
        if self.ref_head_fwd is not None and self.ref_knee_width is not None:
            posture_penalty = 0.18 * torch.clamp(self.ref_head_fwd - 0.20, min=0.0) + 0.15 * torch.clamp(
                self.ref_knee_width - 0.34, min=0.0
            )

        score = 0.75 * text_sim + 0.20 * goal_sim + 0.05 * pose_sim - posture_penalty
        vals, idxs = torch.topk(score, k=min(top_k, score.shape[0]))
        w = torch.softmax(vals / 0.05, dim=0).view(-1, 1, 1, 1)
        z_seq = torch.sum(self.z_ref_seq[idxs] * w, dim=0)  # [M, 8, D]
        return z_seq, self.ref_captions[int(idxs[0].item())]

    @torch.no_grad()
    def sample_chunk(
        self,
        x_ctx: torch.Tensor,
        text_emb: torch.Tensor,
        spatial_goal: torch.Tensor,
        z_ref: torch.Tensor | None = None,
        steps: int = 4,
        cfg_scale: float = 2.0,
        rescale_phi: float = 0.7,
        ref_alpha: float = 0.55,
        noise: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b = x_ctx.shape[0]
        n_fut = self.cfg.fut_frames // self.cfg.patch_size
        z_ctx = self.model.context_encoder(x_ctx)
        z = (
            noise
            if noise is not None
            else torch.randn(b, n_fut, self.cfg.d_model, device=x_ctx.device, dtype=x_ctx.dtype)
        )
        zeros_txt = torch.zeros_like(text_emb)
        zeros_goal = torch.zeros_like(spatial_goal)
        dt = 1.0 / float(steps)

        def _guided_v(z_cur: torch.Tensor, tau_val: float) -> torch.Tensor:
            tau_t = torch.full((b,), tau_val, device=x_ctx.device, dtype=x_ctx.dtype)
            v_cond = self.model.flow_predictor(z_cur, tau_t, z_ctx, text_emb, spatial_goal)
            v_uncond = self.model.flow_predictor(z_cur, tau_t, z_ctx, zeros_txt, zeros_goal)
            v_cfg = v_uncond + cfg_scale * (v_cond - v_uncond)
            if rescale_phi > 0.0:
                std_cond = v_cond.std(dim=(1, 2), keepdim=True).clamp(min=1e-5)
                std_cfg = v_cfg.std(dim=(1, 2), keepdim=True).clamp(min=1e-5)
                v_rescaled = v_cfg * (std_cond / std_cfg)
                v_flow = rescale_phi * v_rescaled + (1.0 - rescale_phi) * v_cfg
            else:
                v_flow = v_cfg
            if z_ref is not None and ref_alpha > 0.0:
                v_ref = (z_ref - z_cur) / max(1.0 - tau_val, 0.15)
                return (1.0 - ref_alpha) * v_flow + ref_alpha * v_ref
            return v_flow

        for i in range(steps):
            tau_val = float(i) * dt
            v1 = _guided_v(z, tau_val)
            z_pred = z + dt * v1
            if i < steps - 1:
                v2 = _guided_v(z_pred, tau_val + dt)
                z = z + 0.5 * dt * (v1 + v2)
            else:
                z = z_pred

        z_fut = F.layer_norm(z, (self.cfg.d_model,))
        pred_motion, pred_fc_logits = self.model.decoder(z_fut)
        return pred_motion, torch.sigmoid(pred_fc_logits)

    @torch.no_grad()
    def sample_chunk_with_face(
        self,
        x_ctx: torch.Tensor,
        text_emb: torch.Tensor,
        spatial_goal: torch.Tensor,
        z_ref: torch.Tensor | None = None,
        steps: int = 4,
        cfg_scale: float = 2.0,
        rescale_phi: float = 0.7,
        ref_alpha: float = 0.55,
        noise: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        b = x_ctx.shape[0]
        n_fut = self.cfg.fut_frames // self.cfg.patch_size
        z_ctx = self.model.context_encoder(x_ctx)
        z = (
            noise
            if noise is not None
            else torch.randn(b, n_fut, self.cfg.d_model, device=x_ctx.device, dtype=x_ctx.dtype)
        )
        zeros_txt = torch.zeros_like(text_emb)
        zeros_goal = torch.zeros_like(spatial_goal)
        dt = 1.0 / float(steps)

        def _guided_v(z_cur: torch.Tensor, tau_val: float) -> torch.Tensor:
            tau_t = torch.full((b,), tau_val, device=x_ctx.device, dtype=x_ctx.dtype)
            v_cond = self.model.flow_predictor(z_cur, tau_t, z_ctx, text_emb, spatial_goal)
            v_uncond = self.model.flow_predictor(z_cur, tau_t, z_ctx, zeros_txt, zeros_goal)
            v_cfg = v_uncond + cfg_scale * (v_cond - v_uncond)
            if rescale_phi > 0.0:
                std_cond = v_cond.std(dim=(1, 2), keepdim=True).clamp(min=1e-5)
                std_cfg = v_cfg.std(dim=(1, 2), keepdim=True).clamp(min=1e-5)
                v_rescaled = v_cfg * (std_cond / std_cfg)
                v_flow = rescale_phi * v_rescaled + (1.0 - rescale_phi) * v_cfg
            else:
                v_flow = v_cfg
            if z_ref is not None and ref_alpha > 0.0:
                v_ref = (z_ref - z_cur) / max(1.0 - tau_val, 0.15)
                return (1.0 - ref_alpha) * v_flow + ref_alpha * v_ref
            return v_flow

        for i in range(steps):
            tau_val = float(i) * dt
            v1 = _guided_v(z, tau_val)
            z_pred = z + dt * v1
            if i < steps - 1:
                v2 = _guided_v(z_pred, tau_val + dt)
                z = z + 0.5 * dt * (v1 + v2)
            else:
                z = z_pred

        z_fut = F.layer_norm(z, (self.cfg.d_model,))
        pred_motion, pred_fc_logits = self.model.decoder(z_fut)
        if self.face_head is not None:
            pred_bs, pred_gaze, _ = self.face_head(z_fut, text_emb)
        else:
            pred_bs = torch.zeros(b, self.cfg.fut_frames, 16, device=x_ctx.device, dtype=x_ctx.dtype)
            pred_gaze = torch.zeros(b, self.cfg.fut_frames, 2, device=x_ctx.device, dtype=x_ctx.dtype)
        return pred_motion, torch.sigmoid(pred_fc_logits), pred_bs, pred_gaze

    @staticmethod
    def _apply_biomechanical_constraints(
        raw: np.ndarray,
        fc: np.ndarray,
        root_speed_scale: float = 0.42,
        max_root_speed: float = 0.014,
        yaw_scale: float = 0.70,
        max_yaw_deg: float = 2.2,
    ) -> np.ndarray:
        out = raw.copy()
        out[:, 0:2] *= root_speed_scale
        spd = np.linalg.norm(out[:, 0:2], axis=-1, keepdims=True)
        scale = np.minimum(1.0, max_root_speed / np.maximum(spd, 1e-6))
        out[:, 0:2] *= scale
        both_planted = (fc[:, 0] > 0.65) & (fc[:, 2] > 0.65)
        out[both_planted, 0:2] *= 0.20

        out[:, 9] = np.clip(out[:, 9], 0.55, 1.04)

        # Upright-torso forward-pitch cap & hip-abduction (knee-splay) cap on SMPL rotations
        t_len = out.shape[0]
        mats = rot6d_to_matrix(torch.from_numpy(out[:, 140:272].reshape(t_len, 22, 6))).numpy()

        for j_idx, max_deg in ((0, 8.0), (3, 8.0), (6, 6.0), (9, 4.0)):
            max_rad = np.deg2rad(max_deg)
            r_j = mats[:, j_idx]
            pitch = np.arctan2(r_j[:, 2, 1], r_j[:, 1, 1])
            over_p = pitch > max_rad
            if np.any(over_p):
                ang = -(pitch[over_p] - max_rad)
                c, s = np.cos(ang), np.sin(ang)
                rx = np.zeros((ang.shape[0], 3, 3), dtype=np.float32)
                rx[:, 0, 0] = 1.0
                rx[:, 1, 1] = c
                rx[:, 1, 2] = -s
                rx[:, 2, 1] = s
                rx[:, 2, 2] = c
                mats[over_p, j_idx] = rx @ r_j[over_p]

        out[:, 140:272] = mats[:, :, :2, :].reshape(t_len, 132)

        # Gentle 3-tap temporal smoothing (preserves 15 Hz crisp waving) + strict 1-DOF knee hinge
        if t_len >= 3:
            rot = out[:, 140:272].copy()
            out[1:-1, 140:272] = 0.08 * rot[:-2] + 0.84 * rot[1:-1] + 0.08 * rot[2:]
            hy = out[:, 9].copy()
            out[1:-1, 9] = 0.08 * hy[:-2] + 0.84 * hy[1:-1] + 0.08 * hy[2:]

        out = enforce_anatomical_leg_dof(out)
        out = enforce_arm_torso_clearance(out)

        h_mats = rot6d_to_matrix(torch.from_numpy(out[:, 2:8])).numpy()
        dyaw = np.arctan2(h_mats[:, 0, 2], h_mats[:, 2, 2])
        max_dyaw = np.deg2rad(max_yaw_deg)
        clamped = np.clip(dyaw * yaw_scale, -max_dyaw, max_dyaw)
        c, s = np.cos(clamped), np.sin(clamped)
        out[:, 2] = c
        out[:, 3] = 0.0
        out[:, 4] = s
        out[:, 5] = 0.0
        out[:, 6] = 1.0
        out[:, 7] = 0.0
        return out

    @torch.no_grad()
    def rollout(
        self,
        norm_ctx_init: np.ndarray,
        text_emb: np.ndarray,
        spatial_goal: np.ndarray,
        mean: np.ndarray,
        std: np.ndarray,
        n_frames: int = 64,
        seed: int = 42,
        cfg_scale: float = 2.0,
        ref_alpha: float = 0.55,
        root_speed_scale: float = 0.42,
        max_root_speed: float = 0.014,
    ) -> tuple[np.ndarray, np.ndarray, str, float]:
        fut_frames = self.cfg.fut_frames
        stride = fut_frames // 2
        n_fut_tok = fut_frames // self.cfg.patch_size
        rng = np.random.default_rng(seed)

        txt_t = torch.from_numpy(text_emb).float().to(self.device)
        goal_t = torch.from_numpy(spatial_goal).float().to(self.device)
        start_rot = torch.from_numpy(norm_ctx_init[-1:, 140:272]).float().to(self.device)
        z_seq, ref_cap = self.retrieve_reference_seq(txt_t, goal_t, start_rot)

        total_len = ((n_frames + stride - 1) // stride) * stride + fut_frames
        accum_motion = np.zeros((total_len, self.cfg.in_dim), dtype=np.float32)
        accum_fc = np.zeros((total_len, 4), dtype=np.float32)
        accum_w = np.zeros((total_len, 1), dtype=np.float32)

        fade_w = np.linspace(0.0, 1.0, stride, dtype=np.float32)
        cos_in = (0.5 * (1.0 - np.cos(np.pi * fade_w)))[:, None]
        cos_out = 1.0 - cos_in

        ctx = norm_ctx_init.copy()
        latencies: list[float] = []
        pos = 0
        chunk_idx = 0
        while pos < n_frames:
            z_ref_k = None
            if z_seq is not None:
                z_ref_k = z_seq[min(chunk_idx, z_seq.shape[0] - 1)].unsqueeze(0)

            x_ctx_t = torch.from_numpy(ctx[None, :, :]).float().to(self.device)
            noise_t = torch.from_numpy(
                rng.standard_normal((1, n_fut_tok, self.cfg.d_model)).astype(np.float32)
            ).to(self.device)
            t0 = time.perf_counter()
            pred_norm, fc_prob = self.sample_chunk(
                x_ctx_t,
                txt_t,
                goal_t,
                z_ref=z_ref_k,
                steps=4,
                cfg_scale=cfg_scale,
                rescale_phi=0.7,
                ref_alpha=ref_alpha,
                noise=noise_t,
            )
            latencies.append((time.perf_counter() - t0) * 1000.0)
            chunk_m = pred_norm[0].cpu().numpy()
            chunk_fc = fc_prob[0].cpu().numpy()

            w = np.ones((fut_frames, 1), dtype=np.float32)
            if pos > 0:
                w[:stride] = cos_in
            w[stride:] = cos_out

            accum_motion[pos : pos + fut_frames] += chunk_m * w
            accum_fc[pos : pos + fut_frames] += chunk_fc * w
            accum_w[pos : pos + fut_frames] += w

            blended_end = accum_motion[pos + stride - self.cfg.ctx_frames : pos + stride] / np.maximum(
                accum_w[pos + stride - self.cfg.ctx_frames : pos + stride], 1e-6
            )
            ctx = blended_end if blended_end.shape[0] == self.cfg.ctx_frames else chunk_m[-self.cfg.ctx_frames :]
            pos += stride
            chunk_idx += 1

        out_norm = accum_motion[:n_frames] / np.maximum(accum_w[:n_frames], 1e-6)
        out_fc = accum_fc[:n_frames] / np.maximum(accum_w[:n_frames], 1e-6)

        k_fade = min(6, n_frames)
        for i in range(k_fade):
            a = float(i + 1) / float(k_fade + 1)
            out_norm[i] = (1.0 - a) * norm_ctx_init[-1] + a * out_norm[i]

        out_raw = out_norm * std[None, :] + mean[None, :]
        out_raw = self._apply_biomechanical_constraints(
            out_raw,
            out_fc,
            root_speed_scale=root_speed_scale,
            max_root_speed=max_root_speed,
        )
        return out_raw, out_fc, ref_cap, float(np.mean(latencies))

    @torch.no_grad()
    def rollout_with_face(
        self,
        norm_ctx_init: np.ndarray,
        text_emb: np.ndarray,
        spatial_goal: np.ndarray,
        mean: np.ndarray,
        std: np.ndarray,
        n_frames: int = 64,
        seed: int = 42,
        cfg_scale: float = 2.0,
        ref_alpha: float = 0.55,
        root_speed_scale: float = 0.42,
        max_root_speed: float = 0.014,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, str, float]:
        fut_frames = self.cfg.fut_frames
        stride = fut_frames // 2
        n_fut_tok = fut_frames // self.cfg.patch_size
        rng = np.random.default_rng(seed)

        txt_t = torch.from_numpy(text_emb).float().to(self.device)
        goal_t = torch.from_numpy(spatial_goal).float().to(self.device)
        start_rot = torch.from_numpy(norm_ctx_init[-1:, 140:272]).float().to(self.device)
        z_seq, ref_cap = self.retrieve_reference_seq(txt_t, goal_t, start_rot)

        total_len = ((n_frames + stride - 1) // stride) * stride + fut_frames
        accum_motion = np.zeros((total_len, self.cfg.in_dim), dtype=np.float32)
        accum_fc = np.zeros((total_len, 4), dtype=np.float32)
        accum_bs = np.zeros((total_len, 16), dtype=np.float32)
        accum_gz = np.zeros((total_len, 2), dtype=np.float32)
        accum_w = np.zeros((total_len, 1), dtype=np.float32)

        fade_w = np.linspace(0.0, 1.0, stride, dtype=np.float32)
        cos_in = (0.5 * (1.0 - np.cos(np.pi * fade_w)))[:, None]
        cos_out = 1.0 - cos_in

        ctx = norm_ctx_init.copy()
        latencies: list[float] = []
        pos = 0
        chunk_idx = 0
        while pos < n_frames:
            z_ref_k = None
            if z_seq is not None:
                z_ref_k = z_seq[min(chunk_idx, z_seq.shape[0] - 1)].unsqueeze(0)

            x_ctx_t = torch.from_numpy(ctx[None, :, :]).float().to(self.device)
            noise_t = torch.from_numpy(
                rng.standard_normal((1, n_fut_tok, self.cfg.d_model)).astype(np.float32)
            ).to(self.device)
            t0 = time.perf_counter()
            pred_norm, fc_prob, bs_prob, gz_pred = self.sample_chunk_with_face(
                x_ctx_t,
                txt_t,
                goal_t,
                z_ref=z_ref_k,
                steps=4,
                cfg_scale=cfg_scale,
                rescale_phi=0.7,
                ref_alpha=ref_alpha,
                noise=noise_t,
            )
            latencies.append((time.perf_counter() - t0) * 1000.0)
            chunk_m = pred_norm[0].cpu().numpy()
            chunk_fc = fc_prob[0].cpu().numpy()
            chunk_bs = bs_prob[0].cpu().numpy()
            chunk_gz = gz_pred[0].cpu().numpy()

            w = np.ones((fut_frames, 1), dtype=np.float32)
            if pos > 0:
                w[:stride] = cos_in
            w[stride:] = cos_out

            accum_motion[pos : pos + fut_frames] += chunk_m * w
            accum_fc[pos : pos + fut_frames] += chunk_fc * w
            accum_bs[pos : pos + fut_frames] += chunk_bs * w
            accum_gz[pos : pos + fut_frames] += chunk_gz * w
            accum_w[pos : pos + fut_frames] += w

            blended_end = accum_motion[pos + stride - self.cfg.ctx_frames : pos + stride] / np.maximum(
                accum_w[pos + stride - self.cfg.ctx_frames : pos + stride], 1e-6
            )
            ctx = blended_end if blended_end.shape[0] == self.cfg.ctx_frames else chunk_m[-self.cfg.ctx_frames :]
            pos += stride
            chunk_idx += 1

        w_den = np.maximum(accum_w[:n_frames], 1e-6)
        out_norm = accum_motion[:n_frames] / w_den
        out_fc = accum_fc[:n_frames] / w_den
        out_bs = np.clip(accum_bs[:n_frames] / w_den, 0.0, 1.0)
        out_gz = np.clip(accum_gz[:n_frames] / w_den, -0.35, 0.35)

        k_fade = min(6, n_frames)
        for i in range(k_fade):
            a = float(i + 1) / float(k_fade + 1)
            out_norm[i] = (1.0 - a) * norm_ctx_init[-1] + a * out_norm[i]

        out_raw = out_norm * std[None, :] + mean[None, :]
        out_raw = self._apply_biomechanical_constraints(
            out_raw,
            out_fc,
            root_speed_scale=root_speed_scale,
            max_root_speed=max_root_speed,
        )
        return out_raw, out_fc, out_bs, out_gz, ref_cap, float(np.mean(latencies))
