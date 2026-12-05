#!/usr/bin/env python3
"""Export self-contained Closed-Loop Multimodal Motion-JEPA V5 ONNX + runtime bank (NO Depth)."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F

from export_v4_runtime import (
    RUNTIME_INTENTS,
    build_ref_seqs,
    encode_texts,
    find_standing_context,
)
from motion_jepa.multimodal_v4 import EMOTION_LABELS
from motion_jepa.multimodal_v5 import ClosedLoopMotionJEPAConfig, ClosedLoopMotionJEPA_V5


class MultimodalV5OnnxWrapper(nn.Module):
    """4-step Heun CFG-Rescaled + RAG-guided Closed-Loop Motion-JEPA V5 ONNX wrapper (NO Depth)."""

    def __init__(
        self,
        model: ClosedLoopMotionJEPA_V5,
        cfg_scale: float = 2.0,
        rescale_phi: float = 0.7,
        ref_alpha: float = 0.35,
    ) -> None:
        super().__init__()
        self.model = model
        self.cfg_scale = cfg_scale
        self.rescale_phi = rescale_phi
        self.ref_alpha = ref_alpha
        self.d_model = model.cfg.d_model

    def _guided_v(
        self,
        z_cur: torch.Tensor,
        tau_val: float,
        z_ctx: torch.Tensor,
        audio_tokens: torch.Tensor,
        null_audio_tokens: torch.Tensor,
        visual_tokens: torch.Tensor,
        null_visual_tokens: torch.Tensor,
        tactile_tokens: torch.Tensor,
        null_tactile_tokens: torch.Tensor,
        text_emb: torch.Tensor,
        emotion_id: torch.Tensor,
        spatial_goal: torch.Tensor,
        audio_mask_b: torch.Tensor,
        zeros_txt: torch.Tensor,
        zeros_goal: torch.Tensor,
        z_ref: torch.Tensor,
    ) -> torch.Tensor:
        b = z_cur.shape[0]
        tau_t = torch.full((b,), tau_val, device=z_cur.device, dtype=z_cur.dtype)
        v_cond = self.model.flow_predictor(
            z_cur,
            tau_t,
            z_ctx,
            audio_tokens,
            text_emb,
            emotion_id,
            spatial_goal,
            visual_tokens=visual_tokens,
            tactile_tokens=tactile_tokens,
        )
        v_uncond = self.model.flow_predictor(
            z_cur,
            tau_t,
            z_ctx,
            null_audio_tokens,
            zeros_txt,
            emotion_id,
            zeros_goal,
            visual_tokens=null_visual_tokens,
            tactile_tokens=null_tactile_tokens,
        )
        eff_cfg = self.cfg_scale + 0.6 * audio_mask_b
        v_cfg = v_uncond + eff_cfg * (v_cond - v_uncond)
        std_cond = v_cond.std(dim=(1, 2), keepdim=True).clamp(min=1e-5)
        std_cfg = v_cfg.std(dim=(1, 2), keepdim=True).clamp(min=1e-5)
        v_rescaled = v_cfg * (std_cond / std_cfg)
        v_flow = self.rescale_phi * v_rescaled + (1.0 - self.rescale_phi) * v_cfg
        denom = max(1.0 - tau_val, 0.15)
        v_ref = (z_ref - z_cur) / denom
        eff_ref = self.ref_alpha * (1.0 - 0.72 * audio_mask_b)
        return (1.0 - eff_ref) * v_flow + eff_ref * v_ref

    def forward(
        self,
        x_ctx: torch.Tensor,
        x_face_ctx: torch.Tensor,
        audio_feat: torch.Tensor,
        audio_mask: torch.Tensor,
        front_rgb: torch.Tensor,
        side_rgb: torch.Tensor,
        tactile_obs: torch.Tensor,
        obs_mask: torch.Tensor,
        text_emb: torch.Tensor,
        emotion_id: torch.Tensor,
        spatial_goal: torch.Tensor,
        z_ref: torch.Tensor,
        noise: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        face_mask = torch.ones((x_ctx.shape[0],), device=x_ctx.device, dtype=x_ctx.dtype)
        z_ctx = self.model.context_encoder(x_ctx, x_face_ctx, face_mask)
        audio_tokens = self.model.audio_encoder(audio_feat, audio_mask)
        null_audio_tokens = self.model.audio_encoder(torch.zeros_like(audio_feat), torch.zeros_like(audio_mask))

        visual_tokens, aux_geo = self.model.visual_encoder(front_rgb, side_rgb, obs_mask)
        null_visual_tokens, _ = self.model.visual_encoder(
            torch.zeros_like(front_rgb), torch.zeros_like(side_rgb), torch.zeros_like(obs_mask)
        )
        tactile_tokens = self.model.tactile_encoder(tactile_obs, obs_mask)
        null_tactile_tokens = self.model.tactile_encoder(torch.zeros_like(tactile_obs), torch.zeros_like(obs_mask))

        zeros_txt = torch.zeros_like(text_emb)
        zeros_goal = torch.zeros_like(spatial_goal)
        audio_mask_b = audio_mask.view(-1, 1, 1).to(z_ctx.dtype)

        z = noise
        dt = 0.25
        for i in range(4):
            tau_val = float(i) * dt
            v1 = self._guided_v(
                z,
                tau_val,
                z_ctx,
                audio_tokens,
                null_audio_tokens,
                visual_tokens,
                null_visual_tokens,
                tactile_tokens,
                null_tactile_tokens,
                text_emb,
                emotion_id,
                spatial_goal,
                audio_mask_b,
                zeros_txt,
                zeros_goal,
                z_ref,
            )
            z_pred = z + dt * v1
            if i < 3:
                v2 = self._guided_v(
                    z_pred,
                    tau_val + dt,
                    z_ctx,
                    audio_tokens,
                    null_audio_tokens,
                    visual_tokens,
                    null_visual_tokens,
                    tactile_tokens,
                    null_tactile_tokens,
                    text_emb,
                    emotion_id,
                    spatial_goal,
                    audio_mask_b,
                    zeros_txt,
                    zeros_goal,
                    z_ref,
                )
                z = z + 0.5 * dt * (v1 + v2)
            else:
                z = z_pred

        z_fut = F.layer_norm(z, (self.d_model,))
        pred_body, pred_fc_logits, pred_bs, pred_gaze = self.model.decoder(z_fut, z_ctx)
        return pred_body, torch.sigmoid(pred_fc_logits), pred_bs, pred_gaze, aux_geo


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    graceful_dir = root / "data" / "graceful_v3"
    mm_dir = root / "data" / "multimodal_v4"
    out_dir = root / "outputs" / "v5_closed_loop"
    runtime_dir = out_dir / "runtime"
    runtime_dir.mkdir(parents=True, exist_ok=True)

    state = torch.load(out_dir / "checkpoints" / "best.pt", map_location="cpu", weights_only=True)
    cfg = ClosedLoopMotionJEPAConfig(**state["cfg"])
    model = ClosedLoopMotionJEPA_V5(cfg).eval()
    model.load_state_dict(state["model"])

    mean = np.load(graceful_dir / "mean_std" / "Mean.npy").astype(np.float32)
    std = np.clip(np.load(graceful_dir / "mean_std" / "Std.npy").astype(np.float32), 1e-4, None)
    mean = np.where(np.isfinite(mean), mean, 0.0).astype(np.float32)

    standing_raw = find_standing_context(graceful_dir)
    standing_norm = ((standing_raw - mean[None, :]) / std[None, :]).astype(np.float32)
    standing_face = np.zeros((16, 18), dtype=np.float32)
    start_hips_y = np.array([float(standing_raw[-1, 9])], dtype=np.float32)

    names = [x[0] for x in RUNTIME_INTENTS]
    texts = [x[1] for x in RUNTIME_INTENTS]
    goals = np.array([x[2] for x in RUNTIME_INTENTS], dtype=np.float32)
    text_embs = encode_texts(texts)
    z_ref_seqs = build_ref_seqs(model, mm_dir, graceful_dir, mean, std, text_embs)

    wrapper = MultimodalV5OnnxWrapper(model).eval()
    onnx_path = runtime_dir / "motion_jepa_v5.onnx"

    dummy_inputs = (
        torch.from_numpy(standing_norm[None, :, :]),
        torch.from_numpy(standing_face[None, :, :]),
        torch.zeros(1, 32, cfg.audio_dim, dtype=torch.float32),
        torch.ones(1, 1, dtype=torch.float32),
        torch.rand(1, 3, 128, 128, dtype=torch.float32),
        torch.rand(1, 3, 128, 128, dtype=torch.float32),
        torch.zeros(1, 16, dtype=torch.float32),
        torch.ones(1, 1, dtype=torch.float32),
        torch.from_numpy(text_embs[0:1]),
        torch.zeros(1, dtype=torch.int64),
        torch.from_numpy(goals[0:1]),
        torch.from_numpy(z_ref_seqs[0, 0:1]),
        torch.zeros(1, cfg.fut_frames // cfg.patch_size, cfg.d_model, dtype=torch.float32),
    )

    input_names = [
        "x_ctx",
        "x_face_ctx",
        "audio_feat",
        "audio_mask",
        "front_rgb",
        "side_rgb",
        "tactile_obs",
        "obs_mask",
        "text_emb",
        "emotion_id",
        "spatial_goal",
        "z_ref",
        "noise",
    ]
    output_names = ["pred_body", "fc_prob", "bs_prob", "gaze_pred", "aux_geo"]

    torch.onnx.export(
        wrapper,
        dummy_inputs,
        str(onnx_path),
        input_names=input_names,
        output_names=output_names,
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )

    bank_path = runtime_dir / "motion_runtime_bank_v5.npz"
    np.savez(
        bank_path,
        mean=mean,
        std=std,
        standing_norm=standing_norm,
        standing_face=standing_face,
        start_hips_y=start_hips_y,
        intent_names=np.array(names),
        emotion_names=np.array(EMOTION_LABELS),
        text_embs=text_embs,
        goals=goals,
        z_ref_seqs=z_ref_seqs,
    )

    # Parity & CPU latency check
    with torch.no_grad():
        pt_out = [o.numpy() for o in wrapper(*dummy_inputs)]

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    feed = {k: v.numpy() for k, v in zip(input_names, dummy_inputs)}
    t0 = time.perf_counter()
    for _ in range(10):
        ort_out = sess.run(None, feed)
    ms = (time.perf_counter() - t0) * 100.0
    max_diff = max(float(np.max(np.abs(a - b))) for a, b in zip(pt_out, ort_out))
    size_mb = onnx_path.stat().st_size / (1024 * 1024)
    print(f"Exported {onnx_path} ({size_mb:.2f} MB) | CPU latency={ms:.1f} ms | max PyTorch/ONNX diff={max_diff:.2e}")


if __name__ == "__main__":
    main()
