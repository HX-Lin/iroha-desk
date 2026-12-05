#!/usr/bin/env python3
"""Export self-contained joint Body+Face ONNX + runtime bank for pure-ONNX daemon inference."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

from motion_jepa.constrained_sampler import ConstrainedMotionSampler
from motion_jepa.face_head import FaceHeadConfig, FacialExpressionHead
from motion_jepa.model import NanoMotionJEPA, NanoMotionJEPAConfig

RUNTIME_INTENTS: tuple[tuple[str, str, list[float]], ...] = (
    ("wave", "a person raises their right arm and performs a quick waving", [0.0, 0.0, 0.0]),
    ("stroll", "a person walks forward gracefully in a straight line", [0.0, 0.25, 0.0]),
    ("turn", "a person turns to the left slowly and takes a few gentle steps", [-0.12, 0.14, 0.28]),
    ("squat", "a person squats down upright with hands down and stands back up", [0.0, 0.0, 0.0]),
    ("happy", "a woman smiles happily and gestures expressively", [0.0, 0.0, 0.0]),
    ("thinking", "a woman nods calmly and thoughtfully while standing", [0.0, 0.0, 0.0]),
    ("alert", "a woman stands calmly looking around gracefully", [0.0, 0.0, 0.0]),
    ("nod", "a woman stands gracefully gesturing warmly while speaking", [0.0, 0.0, 0.0]),
    ("dance_groove", "a person doing hand gestures, also dancing.", [0.0, 0.0, 0.0]),
    ("dance_salsa", "someone is doing the salsa dance steps repetitively.", [0.0, 0.0, 0.0]),
    ("dance_swing", "a person dancing around while swinging both arms.", [0.0, 0.0, 0.0]),
    ("dance_music", "a person dancing to old school music", [0.0, 0.0, 0.0]),
    ("clap_sway", "a person claps their hands in front of them.", [0.0, 0.0, 0.0]),
    ("twirl", "a person dances in a waltz.", [0.0, 0.0, 0.0]),
    ("stretch_wave", "a person stretches their arms to the side and waves them back and forth", [0.0, 0.0, 0.0]),
)


class JointMotionFaceWrapper(nn.Module):
    """Wraps 4-step Heun CFG-Rescaled RAG-JEPA + Body Decoder + BEAT2 FacialExpressionHead."""

    def __init__(
        self,
        jepa: NanoMotionJEPA,
        face_head: FacialExpressionHead,
        cfg_scale: float = 2.0,
        rescale_phi: float = 0.7,
        ref_alpha: float = 0.55,
    ) -> None:
        super().__init__()
        self.jepa = jepa
        self.face_head = face_head
        self.cfg_scale = cfg_scale
        self.rescale_phi = rescale_phi
        self.ref_alpha = ref_alpha
        self.d_model = jepa.cfg.d_model

    def _guided_v(
        self,
        z_cur: torch.Tensor,
        tau_val: float,
        z_ctx: torch.Tensor,
        text_emb: torch.Tensor,
        spatial_goal: torch.Tensor,
        zeros_txt: torch.Tensor,
        zeros_goal: torch.Tensor,
        z_ref: torch.Tensor,
    ) -> torch.Tensor:
        b = z_cur.shape[0]
        tau_t = torch.full((b,), tau_val, device=z_cur.device, dtype=z_cur.dtype)
        v_cond = self.jepa.flow_predictor(z_cur, tau_t, z_ctx, text_emb, spatial_goal)
        v_uncond = self.jepa.flow_predictor(z_cur, tau_t, z_ctx, zeros_txt, zeros_goal)
        v_cfg = v_uncond + self.cfg_scale * (v_cond - v_uncond)
        std_cond = v_cond.std(dim=(1, 2), keepdim=True).clamp(min=1e-5)
        std_cfg = v_cfg.std(dim=(1, 2), keepdim=True).clamp(min=1e-5)
        v_rescaled = v_cfg * (std_cond / std_cfg)
        v_flow = self.rescale_phi * v_rescaled + (1.0 - self.rescale_phi) * v_cfg
        denom = max(1.0 - tau_val, 0.15)
        v_ref = (z_ref - z_cur) / denom
        return (1.0 - self.ref_alpha) * v_flow + self.ref_alpha * v_ref

    def forward(
        self,
        x_ctx: torch.Tensor,
        text_emb: torch.Tensor,
        spatial_goal: torch.Tensor,
        z_ref: torch.Tensor,
        noise: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        z_ctx = self.jepa.context_encoder(x_ctx)
        zeros_txt = torch.zeros_like(text_emb)
        zeros_goal = torch.zeros_like(spatial_goal)
        z = noise
        dt = 0.25
        for i in range(4):
            tau_val = float(i) * dt
            v1 = self._guided_v(z, tau_val, z_ctx, text_emb, spatial_goal, zeros_txt, zeros_goal, z_ref)
            z_pred = z + dt * v1
            if i < 3:
                v2 = self._guided_v(z_pred, tau_val + dt, z_ctx, text_emb, spatial_goal, zeros_txt, zeros_goal, z_ref)
                z = z + 0.5 * dt * (v1 + v2)
            else:
                z = z_pred

        z_fut = F.layer_norm(z, (self.d_model,))
        pred_motion, pred_fc_logits = self.jepa.decoder(z_fut)
        pred_bs, pred_gaze, _ = self.face_head(z_fut, text_emb)
        return pred_motion, torch.sigmoid(pred_fc_logits), pred_bs, pred_gaze


def encode_texts(texts: list[str], model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> np.ndarray:
    tok = AutoTokenizer.from_pretrained(model_name)
    enc = AutoModel.from_pretrained(model_name).eval()
    with torch.no_grad():
        inputs = tok(texts, padding=True, truncation=True, max_length=64, return_tensors="pt")
        out = enc(**inputs).last_hidden_state
        mask = inputs["attention_mask"].unsqueeze(-1).float()
        pooled = (out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
        return F.normalize(pooled, p=2, dim=-1).numpy().astype(np.float32)


def find_standing_context(data_dir: Path) -> np.ndarray:
    val_ids = [l.strip() for l in (data_dir / "split/val.txt").read_text().splitlines() if l.strip()]
    motion_map = {p.stem: p for p in (data_dir / "motion_data").rglob("*.npy")}
    best_ctx, best_speed = None, 1e9
    for cid in val_ids[:120]:
        p = motion_map.get(cid)
        if p is None:
            continue
        arr = np.load(p).astype(np.float32)
        if arr.shape[0] < 24:
            continue
        ctx = arr[:16]
        rhand_x = abs(float(ctx[-1, 8 + 21 * 3]))
        rhand_y = float(ctx[-1, 8 + 21 * 3 + 1])
        lhand_x = abs(float(ctx[-1, 8 + 20 * 3]))
        if float(ctx[:, 9].mean()) > 0.85 and rhand_x < 0.35 and lhand_x < 0.35 and rhand_y < 1.05:
            spd = float(np.linalg.norm(ctx[:, 0:2], axis=-1).mean())
            if spd < best_speed:
                best_speed = spd
                best_ctx = ctx
    assert best_ctx is not None
    return best_ctx


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    data_dir = root / "data" / "humanml3d_272"
    v2_dir = root / "outputs" / "v3_graceful"
    runtime_dir = v2_dir / "runtime"
    runtime_dir.mkdir(parents=True, exist_ok=True)

    ckpt_path = v2_dir / "checkpoints" / "best.pt"
    ref_path = v2_dir / "ref_latent_index.pt"
    fh_path = v2_dir / "face_head.pt"

    sampler = ConstrainedMotionSampler(ckpt_path=ckpt_path, ref_index_path=ref_path, face_head_path=fh_path, device="cpu")
    assert sampler.face_head is not None, f"Missing {fh_path}"

    wrapper = JointMotionFaceWrapper(sampler.model, sampler.face_head).eval()
    cfg = sampler.cfg
    onnx_path = runtime_dir / "motion_jepa_joint.onnx"

    x_ctx = torch.randn(1, cfg.ctx_frames, cfg.in_dim)
    txt = torch.randn(1, cfg.text_dim)
    goal = torch.zeros(1, cfg.goal_dim)
    z_ref = torch.randn(1, cfg.fut_frames // cfg.patch_size, cfg.d_model)
    noise = torch.randn(1, cfg.fut_frames // cfg.patch_size, cfg.d_model)

    prev_fastpath = torch.backends.mha.get_fastpath_enabled()
    torch.backends.mha.set_fastpath_enabled(False)
    try:
        torch.onnx.export(
            wrapper,
            (x_ctx, txt, goal, z_ref, noise),
            str(onnx_path),
            export_params=True,
            opset_version=17,
            do_constant_folding=True,
            input_names=["x_ctx", "text_emb", "spatial_goal", "z_ref", "noise"],
            output_names=["pred_motion", "pred_fc", "pred_vroid_bs", "pred_gaze"],
            dynamo=False,
        )
    finally:
        torch.backends.mha.set_fastpath_enabled(prev_fastpath)

    # Export runtime bank
    mean = np.load(data_dir / "mean_std" / "Mean.npy").astype(np.float32)
    std = np.clip(np.load(data_dir / "mean_std" / "Std.npy").astype(np.float32), 1e-4, None)
    mean = np.where(np.isfinite(mean), mean, 0.0).astype(np.float32)
    standing_raw = find_standing_context(data_dir)
    standing_norm = ((standing_raw - mean) / std).astype(np.float32)
    start_rot = torch.from_numpy(standing_norm[-1:, 140:272]).float()

    names = [n for n, _, _ in RUNTIME_INTENTS]
    captions = [c for _, c, _ in RUNTIME_INTENTS]
    goals = np.array([g for _, _, g in RUNTIME_INTENTS], dtype=np.float32)
    embs = encode_texts(captions)

    z_refs = []
    for i in range(len(names)):
        z_seq, ref_cap = sampler.retrieve_reference_seq(
            torch.from_numpy(embs[i : i + 1]),
            torch.from_numpy(goals[i : i + 1]),
            start_rot,
            top_k=1,
        )
        assert z_seq is not None
        z_refs.append(z_seq.numpy().astype(np.float16))
        print(f"[runtime-bank] {names[i]:8s} -> ref='{ref_cap[:48]}'")

    bank_path = runtime_dir / "motion_runtime_bank.npz"
    np.savez_compressed(
        bank_path,
        mean=mean,
        std=std,
        standing_norm=standing_norm,
        start_hips_y=np.array([float(standing_raw[-1, 9])], dtype=np.float32),
        intent_names=np.array(names),
        text_embs=embs,
        goals=goals,
        z_ref_seqs=np.stack(z_refs, axis=0),
    )

    # Verify CPU ONNXRuntime latency
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    feed = {
        "x_ctx": standing_norm[None, :, :],
        "text_emb": embs[0:1],
        "spatial_goal": goals[0:1],
        "z_ref": z_refs[0][0:1].astype(np.float32),
        "noise": np.zeros((1, cfg.fut_frames // cfg.patch_size, cfg.d_model), dtype=np.float32),
    }
    for _ in range(3):
        out = sess.run(None, feed)
    t0 = time.perf_counter()
    for _ in range(20):
        out = sess.run(None, feed)
    lat_ms = (time.perf_counter() - t0) * 1000.0 / 20.0
    print(
        f"[runtime] Exported {onnx_path.name} ({onnx_path.stat().st_size / 1e6:.2f} MB) + "
        f"{bank_path.name} ({bank_path.stat().st_size / 1e6:.2f} MB) | "
        f"shapes={[o.shape for o in out]} | cpu_lat={lat_ms:.2f}ms/chunk"
    )


if __name__ == "__main__":
    main()
