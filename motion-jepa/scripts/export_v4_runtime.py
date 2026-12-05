#!/usr/bin/env python3
"""Export self-contained Multimodal Motion-JEPA V4 ONNX + runtime bank."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

from motion_jepa.multimodal_v4 import EMOTION_LABELS, MultimodalMotionJEPA, MultimodalMotionJEPAConfig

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
    ("sling_keytar_back", "a woman grabs her keytar at her chest and slings it smoothly onto her back before dancing", [0.6, 0.0, 0.0]),
    ("sling_keytar_front", "a woman reaches behind her back and swings her keytar smoothly back to her chest", [-0.6, 0.0, 0.0]),
)


class MultimodalV4OnnxWrapper(nn.Module):
    """4-step Heun CFG-Rescaled + RAG-guided Multimodal Motion-JEPA V4 ONNX wrapper."""

    def __init__(
        self,
        model: MultimodalMotionJEPA,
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
        v_cond = self.model.flow_predictor(z_cur, tau_t, z_ctx, audio_tokens, text_emb, emotion_id, spatial_goal)
        v_uncond = self.model.flow_predictor(z_cur, tau_t, z_ctx, null_audio_tokens, zeros_txt, emotion_id, zeros_goal)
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
        text_emb: torch.Tensor,
        emotion_id: torch.Tensor,
        spatial_goal: torch.Tensor,
        z_ref: torch.Tensor,
        noise: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        face_mask = torch.ones((x_ctx.shape[0],), device=x_ctx.device, dtype=x_ctx.dtype)
        z_ctx = self.model.context_encoder(x_ctx, x_face_ctx, face_mask)
        audio_tokens = self.model.audio_encoder(audio_feat, audio_mask)
        null_audio_tokens = self.model.audio_encoder(torch.zeros_like(audio_feat), torch.zeros_like(audio_mask))
        zeros_txt = torch.zeros_like(text_emb)
        zeros_goal = torch.zeros_like(spatial_goal)
        audio_mask_b = audio_mask.view(-1, 1, 1).to(z_ctx.dtype)

        z = noise
        dt = 0.25
        for i in range(4):
            tau_val = float(i) * dt
            v1 = self._guided_v(
                z, tau_val, z_ctx, audio_tokens, null_audio_tokens, text_emb, emotion_id, spatial_goal, audio_mask_b, zeros_txt, zeros_goal, z_ref
            )
            z_pred = z + dt * v1
            if i < 3:
                v2 = self._guided_v(
                    z_pred, tau_val + dt, z_ctx, audio_tokens, null_audio_tokens, text_emb, emotion_id, spatial_goal, audio_mask_b, zeros_txt, zeros_goal, z_ref
                )
                z = z + 0.5 * dt * (v1 + v2)
            else:
                z = z_pred

        z_fut = F.layer_norm(z, (self.d_model,))
        pred_body, pred_fc_logits, pred_bs, pred_gaze = self.model.decoder(z_fut, z_ctx)
        return pred_body, torch.sigmoid(pred_fc_logits), pred_bs, pred_gaze


def encode_texts(texts: list[str], model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> np.ndarray:
    tok = AutoTokenizer.from_pretrained(model_name)
    enc = AutoModel.from_pretrained(model_name).eval()
    with torch.no_grad():
        inputs = tok(texts, padding=True, truncation=True, max_length=64, return_tensors="pt")
        out = enc(**inputs).last_hidden_state
        mask = inputs["attention_mask"].unsqueeze(-1).float()
        pooled = (out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
        return F.normalize(pooled, p=2, dim=-1).numpy().astype(np.float32)


def find_standing_context(graceful_dir: Path) -> np.ndarray:
    manifest = json.loads((graceful_dir / "manifest_val.json").read_text(encoding="utf-8"))
    best_ctx, best_speed = None, 1e9
    for entry in manifest[:200]:
        arr = np.load(graceful_dir / entry["path"]).astype(np.float32)
        if arr.shape[0] < 24:
            continue
        ctx = arr[:16]
        rhand_x = abs(float(ctx[-1, 8 + 21 * 3]))
        lhand_x = abs(float(ctx[-1, 8 + 20 * 3]))
        if float(ctx[:, 9].mean()) > 0.85 and rhand_x < 0.35 and lhand_x < 0.35:
            spd = float(np.linalg.norm(ctx[:, 0:2], axis=-1).mean())
            if spd < best_speed:
                best_speed = spd
                best_ctx = ctx
    assert best_ctx is not None
    return best_ctx


def build_ref_seqs(
    model: MultimodalMotionJEPA,
    mm_dir: Path,
    graceful_dir: Path,
    mean: np.ndarray,
    std: np.ndarray,
    intent_embs: np.ndarray,
) -> np.ndarray:
    text_map = torch.load(graceful_dir / "text_embeddings.pt", map_location="cpu", weights_only=True)
    manifest = json.loads((mm_dir / "manifest_train.json").read_text(encoding="utf-8"))
    beat2_entries = [e for e in manifest if e.get("has_face") and e.get("source") != "synthetic_keytar"]
    kt_back = [e for e in manifest if e.get("id", "").startswith("keytar_sling_back")][:20]
    kt_front = [e for e in manifest if e.get("id", "").startswith("keytar_sling_front")][:20]
    kt_entries = kt_back + kt_front
    other_entries = [e for e in manifest if not e.get("has_face")][:400]
    pool = beat2_entries + kt_entries + other_entries

    ref_t_list, ref_z_list = [], []
    with torch.no_grad():
        for entry in pool:
            arr = np.load((mm_dir / entry["motion_path"]).resolve()).astype(np.float32)
            if arr.shape[0] < 32:
                continue
            if arr.shape[0] < 96:
                arr = np.concatenate([arr, np.repeat(arr[-1:], 96 - arr.shape[0], axis=0)], axis=0)
            if entry.get("has_face"):
                f_full = np.load(mm_dir / entry["face_path"]).astype(np.float32)
                if f_full.shape[0] < 96:
                    f_full = np.concatenate([f_full, np.repeat(f_full[-1:], 96 - f_full.shape[0], axis=0)], axis=0)
                f_mask = torch.ones((1,))
            else:
                f_full = np.zeros((arr.shape[0], 18), dtype=np.float32)
                f_mask = torch.zeros((1,))

            chunk_zs = []
            n_ctx_tok = model.cfg.ctx_frames // model.cfg.patch_size
            for st in (0, 16, 32, 48):
                b_norm = ((arr[st : st + 48] - mean[None, :]) / std[None, :])[None, :, :]
                f_win = f_full[st : st + 48][None, :, :]
                z_c = model.target_encoder(torch.from_numpy(b_norm), torch.from_numpy(f_win), f_mask)[0, n_ctx_tok:]
                chunk_zs.append(z_c)
            t_emb = text_map.get(entry["captions"][0], torch.zeros(384)).float()
            ref_t_list.append(t_emb)
            ref_z_list.append(torch.stack(chunk_zs, dim=0))  # [4, 16, D]

    ref_t = F.normalize(torch.stack(ref_t_list), p=2, dim=-1)
    ref_z = torch.stack(ref_z_list)  # [N, 4, 16, D]
    sims = torch.from_numpy(intent_embs) @ ref_t.T  # [15, N]
    top_idx = sims.argmax(dim=-1)
    z_seqs = ref_z[top_idx].numpy().astype(np.float32)  # [15, 4, 16, D]
    return z_seqs


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    graceful_dir = root / "data" / "graceful_v3"
    mm_dir = root / "data" / "multimodal_v4"
    out_dir = root / "outputs" / "v4_multimodal"
    runtime_dir = out_dir / "runtime"
    runtime_dir.mkdir(parents=True, exist_ok=True)

    state = torch.load(out_dir / "checkpoints" / "best.pt", map_location="cpu", weights_only=True)
    cfg = MultimodalMotionJEPAConfig(**state["cfg"])
    model = MultimodalMotionJEPA(cfg).eval()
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

    wrapper = MultimodalV4OnnxWrapper(model).eval()
    onnx_path = runtime_dir / "motion_jepa_v4.onnx"

    dummy_inputs = (
        torch.from_numpy(standing_norm[None, :, :]),
        torch.from_numpy(standing_face[None, :, :]),
        torch.zeros(1, 32, cfg.audio_dim, dtype=torch.float32),
        torch.ones(1, 1, dtype=torch.float32),
        torch.from_numpy(text_embs[0:1]),
        torch.zeros(1, dtype=torch.int64),
        torch.from_numpy(goals[0:1]),
        torch.from_numpy(z_ref_seqs[0, 0:1]),
        torch.zeros(1, cfg.fut_frames // cfg.patch_size, cfg.d_model, dtype=torch.float32),
    )

    torch.onnx.export(
        wrapper,
        dummy_inputs,
        str(onnx_path),
        input_names=["x_ctx", "x_face_ctx", "audio_feat", "audio_mask", "text_emb", "emotion_id", "spatial_goal", "z_ref", "noise"],
        output_names=["pred_body", "fc_prob", "bs_prob", "gz_pred"],
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )

    bank_path = runtime_dir / "motion_runtime_bank.npz"
    np.savez_compressed(
        bank_path,
        model_version=np.array(["v4_multimodal"]),
        emotion_labels=np.array(list(EMOTION_LABELS)),
        intent_names=np.array(names),
        intent_texts=np.array(texts),
        text_embs=text_embs,
        goals=goals,
        z_ref_seqs=z_ref_seqs,
        mean=mean,
        std=std,
        standing_norm=standing_norm,
        standing_face=standing_face,
        start_hips_y=start_hips_y,
    )

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
    feed_silent = {
        "x_ctx": standing_norm[None, :, :],
        "x_face_ctx": standing_face[None, :, :],
        "audio_feat": np.zeros((1, 32, cfg.audio_dim), dtype=np.float32),
        "audio_mask": np.zeros((1, 1), dtype=np.float32),
        "text_emb": text_embs[7:8],
        "emotion_id": np.array([1], dtype=np.int64),
        "spatial_goal": goals[7:8],
        "z_ref": z_ref_seqs[7, 0:1],
        "noise": np.zeros((1, cfg.fut_frames // cfg.patch_size, cfg.d_model), dtype=np.float32),
    }
    feed_audio = dict(feed_silent)
    feed_audio["audio_feat"] = np.random.default_rng(42).normal(0.0, 1.0, size=(1, 32, cfg.audio_dim)).astype(np.float32)
    feed_audio["audio_mask"] = np.ones((1, 1), dtype=np.float32)

    t0 = time.perf_counter()
    out_s = sess.run(None, feed_silent)
    ms = (time.perf_counter() - t0) * 1000.0
    out_a = sess.run(None, feed_audio)
    delta = float(np.mean(np.abs(out_a[0] - out_s[0])))
    assert all(np.isfinite(x).all() for x in out_a)
    print(f"[export-v4] ONNX={onnx_path} ({onnx_path.stat().st_size / 1e6:.2f} MB), cpu={ms:.1f}ms, audio_body_delta={delta:.4f}")


if __name__ == "__main__":
    main()
