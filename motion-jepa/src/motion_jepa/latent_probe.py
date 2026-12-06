from __future__ import annotations

import json
import math
import struct
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from .multimodal_v4 import EMOTION_LABELS, MultimodalMotionJEPA, MultimodalMotionJEPAConfig
from .multimodal_v5 import AUX_GEO_TACTILE_INDICES, ClosedLoopMotionJEPAConfig, ClosedLoopMotionJEPA_V5

MODALITY_ORDER_V5 = [
    "motion_ctx",
    "motion_fut",
    "audio",
    "text_intent",
    "visual_rgb",
    "tactile",
    "fused_pred",
]

MODALITY_ORDER_V4 = [
    "motion_ctx",
    "motion_fut",
    "audio",
    "text_intent",
    "fused_pred",
]

KV_SOURCES_V5 = [
    ("intent", 0, 4),
    ("emotion", 4, 5),
    ("goal", 5, 6),
    ("audio", 6, 22),
    ("motion_ctx", 22, 30),
    ("visual_rgb", 30, 38),
    ("tactile", 38, 40),
]

KV_SOURCES_V4 = [
    ("intent", 0, 4),
    ("emotion", 4, 5),
    ("goal", 5, 6),
    ("audio", 6, 22),
    ("motion_ctx", 22, 30),
]


EMOTION_TO_ID = {e: i for i, e in enumerate(EMOTION_LABELS)}


def _read_obs_bin(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    raw = path.read_bytes()
    n = struct.unpack_from("<I", raw, 0)[0]
    off = 4
    tac_bytes = n * 16 * 4
    tactile = np.frombuffer(raw, dtype="<f4", count=n * 16, offset=off).reshape(n, 16).copy()
    off += tac_bytes
    rgb_bytes = n * 128 * 128 * 3
    front = np.frombuffer(raw, dtype=np.uint8, count=rgb_bytes, offset=off).reshape(n, 128, 128, 3).copy()
    off += rgb_bytes
    side = np.frombuffer(raw, dtype=np.uint8, count=rgb_bytes, offset=off).reshape(n, 128, 128, 3).copy()
    return tactile, front, side


def linear_cka(x: np.ndarray, y: np.ndarray) -> float:
    """Unbiased-style centered Linear CKA in [0, 1] between [N, D1] and [N, D2]."""
    if x.shape[0] < 3 or y.shape[0] < 3:
        return 0.0
    xc = x - x.mean(axis=0, keepdims=True)
    yc = y - y.mean(axis=0, keepdims=True)
    cross = xc.T @ yc
    xx = xc.T @ xc
    yy = yc.T @ yc
    num = float(np.sum(cross * cross))
    den = math.sqrt(max(1e-12, float(np.sum(xx * xx)) * float(np.sum(yy * yy))))
    return float(max(0.0, min(1.0, num / den)))


def paired_cosine_sim(x: np.ndarray, y: np.ndarray) -> float:
    """Mean paired cosine similarity between L2-normalized rows of [N, D]."""
    if x.shape[0] < 1:
        return 0.0
    xn = x / np.clip(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8, None)
    yn = y / np.clip(np.linalg.norm(y, axis=-1, keepdims=True), 1e-8, None)
    return float(np.mean(np.sum(xn * yn, axis=-1)))


def compute_spectrum_stats(x: np.ndarray, top_k: int = 32) -> dict[str, Any]:
    """Compute singular value spectrum and Roy-Vetterli Effective Rank (eRank)."""
    if x.shape[0] < 2:
        return {
            "erank": 1.0,
            "top1_ratio": 1.0,
            "top8_cum_var": 1.0,
            "mean_norm": float(np.linalg.norm(x, axis=-1).mean()) if x.shape[0] else 0.0,
            "singular_values": [1.0],
        }
    xc = x.astype(np.float64) - x.astype(np.float64).mean(axis=0, keepdims=True)
    _, s, _ = np.linalg.svd(xc, full_matrices=False)
    s = np.maximum(s, 1e-12)
    p = (s**2) / np.sum(s**2)
    erank = float(np.exp(-np.sum(p * np.log(np.maximum(p, 1e-12)))))
    s_norm = (s / s[0])[:top_k]
    return {
        "erank": round(erank, 3),
        "top1_ratio": round(float(p[0]), 4),
        "top8_cum_var": round(float(np.sum(p[:8])), 4),
        "mean_norm": round(float(np.linalg.norm(x, axis=-1).mean()), 4),
        "singular_values": [round(float(v), 5) for v in s_norm],
    }


def _ridge_regression_metrics(x: np.ndarray, y: np.ndarray, reg: float = 1.0) -> dict[str, float]:
    n = x.shape[0]
    if n < 8:
        return {"mae": 0.0, "r2": 0.0, "n": int(n)}
    perm = np.random.default_rng(42).permutation(n)
    x, y = x[perm], y[perm]
    split = max(4, int(n * 0.7))
    x_tr, x_va = x[:split], x[split:]
    y_tr, y_va = y[:split], y[split:]
    if x_va.shape[0] < 2:
        return {"mae": 0.0, "r2": 0.0, "n": int(n)}
    xm = x_tr.mean(axis=0, keepdims=True)
    xs = np.clip(x_tr.std(axis=0, keepdims=True), 1e-4, None)
    x_tr_n = np.concatenate([(x_tr - xm) / xs, np.ones((x_tr.shape[0], 1), dtype=np.float64)], axis=1)
    x_va_n = np.concatenate([(x_va - xm) / xs, np.ones((x_va.shape[0], 1), dtype=np.float64)], axis=1)
    eye = np.eye(x_tr_n.shape[1], dtype=np.float64)
    eye[-1, -1] = 0.0
    w = np.linalg.solve(x_tr_n.T @ x_tr_n + reg * eye, x_tr_n.T @ y_tr.astype(np.float64))
    pred = x_va_n @ w
    mae = float(np.mean(np.abs(pred - y_va)))
    ss_res = float(np.sum((y_va - pred) ** 2))
    ss_tot = float(np.sum((y_va - np.mean(y_va)) ** 2))
    r2 = 1.0 - ss_res / max(1e-8, ss_tot)
    return {"mae": round(mae, 4), "r2": round(float(max(-1.0, min(1.0, r2))), 4), "n": int(n)}


def _linear_clf_accuracy(x: np.ndarray, labels: np.ndarray, num_classes: int = 4, reg: float = 2.0) -> dict[str, float]:
    n = x.shape[0]
    if n < 10 or len(np.unique(labels)) < 2:
        return {"acc": 0.0, "n": int(n)}
    perm = np.random.default_rng(42).permutation(n)
    x, labels = x[perm], labels[perm]
    split = max(6, int(n * 0.7))
    x_tr, x_va = x[:split], x[split:]
    y_tr, y_va = labels[:split], labels[split:]
    if x_va.shape[0] < 3:
        return {"acc": 0.0, "n": int(n)}
    xm = x_tr.mean(axis=0, keepdims=True)
    xs = np.clip(x_tr.std(axis=0, keepdims=True), 1e-4, None)
    x_tr_n = np.concatenate([(x_tr - xm) / xs, np.ones((x_tr.shape[0], 1), dtype=np.float64)], axis=1)
    x_va_n = np.concatenate([(x_va - xm) / xs, np.ones((x_va.shape[0], 1), dtype=np.float64)], axis=1)
    y_oh = np.eye(num_classes, dtype=np.float64)[np.clip(y_tr, 0, num_classes - 1)]
    eye = np.eye(x_tr_n.shape[1], dtype=np.float64)
    eye[-1, -1] = 0.0
    w = np.linalg.solve(x_tr_n.T @ x_tr_n + reg * eye, x_tr_n.T @ y_oh)
    pred = np.argmax(x_va_n @ w, axis=-1)
    acc = float(np.mean(pred == y_va))
    return {"acc": round(acc, 4), "n": int(n)}


def _resolve_data_path(raw: str, base_dir: Path, data_root: Path) -> Path:
    p = Path(raw)
    if p.is_absolute() or p.exists():
        return p
    cand = (base_dir / p).resolve()
    if cand.exists():
        return cand
    return (data_root / p).resolve()


def _load_probe_batches(
    data_root: Path,
    version: str,
    max_obs_samples: int = 96,
    max_audio_samples: int = 96,
) -> dict[str, Any]:
    graceful_dir = data_root / "graceful_v3"
    mm_dir = data_root / "multimodal_v4"
    v5_dir = data_root / "v5_obs"

    mean = np.load(graceful_dir / "mean_std" / "Mean.npy").astype(np.float32)
    std = np.clip(np.load(graceful_dir / "mean_std" / "Std.npy").astype(np.float32), 1e-4, None)
    mean = np.where(np.isfinite(mean), mean, 0.0).astype(np.float32)
    text_map = torch.load(graceful_dir / "text_embeddings.pt", map_location="cpu", weights_only=True)

    ctx_frames, fut_frames = 16, 32
    win_len = ctx_frames + fut_frames
    samples: list[dict[str, Any]] = []

    # 1) Load V5 visual+tactile keytar episodes if requested & present
    obs_count = 0
    if version == "v5" and (v5_dir / "episodes_index.json").exists():
        ep_index = json.loads((v5_dir / "episodes_index.json").read_text(encoding="utf-8"))
        val_eps = [ep for ep in ep_index if ep.get("split") == "val"] or ep_index
        per_ep = max(4, math.ceil(max_obs_samples / max(1, len(val_eps))))
        for ep in val_eps:
            if obs_count >= max_obs_samples:
                break
            obs_path = v5_dir / ep["obs_file"]
            if not obs_path.exists():
                continue
            body = np.load(_resolve_data_path(ep["motion_path"], v5_dir, data_root)).astype(np.float32)
            if ep.get("has_face") and ep.get("face_path"):
                f_arr = np.load(_resolve_data_path(ep["face_path"], v5_dir, data_root)).astype(np.float32)
                f_mask = 1.0
            else:
                f_arr = np.zeros((body.shape[0], 18), dtype=np.float32)
                f_mask = 0.0
            tactile, front_rgb, side_rgb = _read_obs_bin(obs_path)
            t_len = min(body.shape[0], f_arr.shape[0], tactile.shape[0])
            if t_len < win_len:
                continue
            cap = (ep.get("captions") or [""])[0]
            t_emb = text_map.get(cap, torch.zeros(384)).numpy().astype(np.float32)
            emo_id = EMOTION_TO_ID.get(str(ep.get("emotion", "neutral")).lower(), 0)
            goal = np.asarray(ep.get("spatial_goal", [0.0, 0.0, 0.0]), dtype=np.float32)
            starts = np.linspace(0, t_len - win_len, num=min(per_ep, t_len - win_len + 1), dtype=int)
            for st in starts:
                if obs_count >= max_obs_samples:
                    break
                obs_idx = int(st + ctx_frames - 1)
                b_win = (body[st : st + win_len] - mean[None, :]) / std[None, :]
                b_win = np.nan_to_num(b_win, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
                f_win = f_arr[st : st + win_len]
                samples.append(
                    {
                        "x_body_ctx": b_win[:ctx_frames],
                        "x_face_ctx": f_win[:ctx_frames],
                        "x_body_fut": b_win[ctx_frames:],
                        "x_face_fut": f_win[ctx_frames:],
                        "face_mask": f_mask,
                        "audio_fut": np.zeros((fut_frames, 16), dtype=np.float32),
                        "audio_mask": 0.0,
                        "front_rgb": front_rgb[obs_idx].transpose(2, 0, 1).astype(np.float32) / 255.0,
                        "side_rgb": side_rgb[obs_idx].transpose(2, 0, 1).astype(np.float32) / 255.0,
                        "tactile_obs": tactile[obs_idx].astype(np.float32),
                        "obs_mask": 1.0,
                        "text_emb": t_emb,
                        "emotion_id": emo_id,
                        "goal": goal,
                        "regime": "obs_keytar",
                    }
                )
                obs_count += 1

    # 2) Load V4 multimodal speech/audio validation samples
    audio_count = 0
    val_manifest_path = mm_dir / "manifest_val.json"
    if val_manifest_path.exists():
        manifest = json.loads(val_manifest_path.read_text(encoding="utf-8"))
        # Prefer entries with audio so audio_speech regime is well represented
        audio_first = [e for e in manifest if e.get("has_audio") and e.get("audio_path")]
        other_entries = [e for e in manifest if not (e.get("has_audio") and e.get("audio_path"))]
        pool = audio_first + other_entries
        pick_n = min(len(pool), max_audio_samples)
        if len(audio_first) >= pick_n:
            indices = np.linspace(0, len(audio_first) - 1, num=pick_n, dtype=int)
            chosen = [audio_first[int(i)] for i in indices]
        else:
            rem = pick_n - len(audio_first)
            rem_idx = np.linspace(0, max(0, len(other_entries) - 1), num=min(rem, len(other_entries)), dtype=int)
            chosen = audio_first + [other_entries[int(i)] for i in rem_idx]
        for e in chosen:
            b_full = np.load(_resolve_data_path(e["motion_path"], mm_dir, data_root)).astype(np.float32)
            if b_full.shape[0] < win_len:
                b_full = np.concatenate([b_full, np.repeat(b_full[-1:], win_len - b_full.shape[0], axis=0)], axis=0)
            b_norm = np.nan_to_num((b_full - mean[None, :]) / std[None, :], nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
            st = max(0, (b_norm.shape[0] - win_len) // 2)
            b_win = b_norm[st : st + win_len]

            f_path = _resolve_data_path(e["face_path"], mm_dir, data_root) if e.get("face_path") else None
            if e.get("has_face") and f_path is not None and f_path.exists():
                f_full = np.load(f_path).astype(np.float32)
                if f_full.shape[0] < win_len:
                    f_full = np.concatenate([f_full, np.repeat(f_full[-1:], win_len - f_full.shape[0], axis=0)], axis=0)
                f_win = f_full[st : st + win_len]
                f_mask = 1.0
            else:
                f_win = np.zeros((win_len, 18), dtype=np.float32)
                f_mask = 0.0

            a_path = _resolve_data_path(e["audio_path"], mm_dir, data_root) if e.get("audio_path") else None
            if e.get("has_audio") and a_path is not None and a_path.exists():
                a_full = np.load(a_path).astype(np.float32)
                if a_full.shape[0] < win_len:
                    a_full = np.concatenate([a_full, np.repeat(a_full[-1:], win_len - a_full.shape[0], axis=0)], axis=0)
                a_win = a_full[st + ctx_frames : st + win_len]
                a_mask = 1.0
            else:
                a_win = np.zeros((fut_frames, 16), dtype=np.float32)
                a_mask = 0.0

            cap = (e.get("captions") or [""])[0]
            t_emb = text_map.get(cap, torch.zeros(384)).numpy().astype(np.float32)
            emo_id = EMOTION_TO_ID.get(str(e.get("emotion", "neutral")).lower(), 0)
            goal = np.asarray(e.get("spatial_goal", [0.0, 0.0, 0.0]), dtype=np.float32)
            samples.append(
                {
                    "x_body_ctx": b_win[:ctx_frames],
                    "x_face_ctx": f_win[:ctx_frames],
                    "x_body_fut": b_win[ctx_frames:],
                    "x_face_fut": f_win[ctx_frames:],
                    "face_mask": f_mask,
                    "audio_fut": a_win,
                    "audio_mask": a_mask,
                    "front_rgb": np.zeros((3, 128, 128), dtype=np.float32),
                    "side_rgb": np.zeros((3, 128, 128), dtype=np.float32),
                    "tactile_obs": np.zeros((16,), dtype=np.float32),
                    "obs_mask": 0.0,
                    "text_emb": t_emb,
                    "emotion_id": emo_id,
                    "goal": goal,
                    "regime": "audio_speech" if a_mask > 0.5 else "text_motion",
                }
            )
            audio_count += 1

    if not samples:
        raise FileNotFoundError(f"No validation samples found under {data_root}")

    return {
        "samples": samples,
        "obs_count": obs_count,
        "audio_count": audio_count,
    }


def _collate_samples(samples: list[dict[str, Any]], device: torch.device) -> dict[str, Any]:
    return {
        "x_body_ctx": torch.from_numpy(np.stack([s["x_body_ctx"] for s in samples])).to(device),
        "x_face_ctx": torch.from_numpy(np.stack([s["x_face_ctx"] for s in samples])).to(device),
        "x_body_fut": torch.from_numpy(np.stack([s["x_body_fut"] for s in samples])).to(device),
        "x_face_fut": torch.from_numpy(np.stack([s["x_face_fut"] for s in samples])).to(device),
        "face_mask": torch.tensor([s["face_mask"] for s in samples], dtype=torch.float32, device=device),
        "audio_fut": torch.from_numpy(np.stack([s["audio_fut"] for s in samples])).to(device),
        "audio_mask": torch.tensor([s["audio_mask"] for s in samples], dtype=torch.float32, device=device),
        "front_rgb": torch.from_numpy(np.stack([s["front_rgb"] for s in samples])).to(device),
        "side_rgb": torch.from_numpy(np.stack([s["side_rgb"] for s in samples])).to(device),
        "tactile_obs": torch.from_numpy(np.stack([s["tactile_obs"] for s in samples])).to(device),
        "obs_mask": torch.tensor([s["obs_mask"] for s in samples], dtype=torch.float32, device=device),
        "text_emb": torch.from_numpy(np.stack([s["text_emb"] for s in samples])).to(device),
        "emotion_id": torch.tensor([s["emotion_id"] for s in samples], dtype=torch.int64, device=device),
        "spatial_goal": torch.from_numpy(np.stack([s["goal"] for s in samples])).to(device),
        "regime": [s["regime"] for s in samples],
    }


def _sinusoidal_time_emb(tau: torch.Tensor, dim: int) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=tau.device, dtype=tau.dtype) / max(1, half))
    args = tau[:, None] * freqs[None, :]
    return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


@torch.no_grad()
def _run_flow_ode_with_attention(
    model: ClosedLoopMotionJEPA_V5 | MultimodalMotionJEPA,
    version: str,
    z_ctx: torch.Tensor,
    audio_tokens: torch.Tensor,
    text_emb: torch.Tensor,
    emotion_id: torch.Tensor,
    spatial_goal: torch.Tensor,
    visual_tokens: torch.Tensor | None = None,
    tactile_tokens: torch.Tensor | None = None,
    ode_steps: int = 4,
    seed: int = 42,
) -> tuple[torch.Tensor, np.ndarray]:
    """Run deterministic 4-step Rectified Flow ODE and capture [steps, layers, kv_groups] attention."""
    fp = model.flow_predictor
    b = z_ctx.shape[0]
    device = z_ctx.device
    fut_tok = z_ctx.shape[1] * 2

    gen = torch.Generator(device=device).manual_seed(seed)
    z = torch.randn((b, fut_tok, fp.d_model), generator=gen, device=device, dtype=z_ctx.dtype)

    emo = fp.emotion_emb(emotion_id.long().clamp(0, fp.emotion_emb.num_embeddings - 1))
    audio_pool = audio_tokens.mean(dim=1)
    intent_tokens = fp.intent_proj(text_emb).view(b, 4, fp.d_model)
    emo_token = emo.unsqueeze(1)
    goal_token = fp.goal_proj(spatial_goal).view(b, 1, fp.d_model)

    kv_parts = [intent_tokens, emo_token, goal_token, audio_tokens, z_ctx]
    kv_sources = KV_SOURCES_V4
    if version == "v5" and visual_tokens is not None and tactile_tokens is not None:
        kv_parts.extend([visual_tokens, tactile_tokens])
        kv_sources = KV_SOURCES_V5
    cross_kv = torch.cat(kv_parts, dim=1)

    dt = 1.0 / ode_steps
    n_layers = len(fp.blocks)
    attn_tensor = np.zeros((ode_steps, n_layers, len(kv_sources)), dtype=np.float64)

    for step_idx in range(ode_steps):
        tau = torch.full((b,), step_idx * dt, device=device, dtype=z_ctx.dtype)
        t_emb = _sinusoidal_time_emb(tau, fp.d_model)
        cond = fp.cond_mlp(torch.cat([t_emb, text_emb, emo, spatial_goal, audio_pool], dim=-1))
        if version == "v5" and visual_tokens is not None and tactile_tokens is not None:
            obs_pool = torch.cat([visual_tokens.mean(dim=1), tactile_tokens.mean(dim=1)], dim=-1)
            cond = cond + fp.obs_gate * fp.obs_cond_proj(obs_pool)

        h = fp.in_proj(z) + fp.pos_emb[:, : z.shape[1]] + fp.audio_gate * fp.audio_local_proj(audio_tokens[:, : z.shape[1]])
        for l_idx, blk in enumerate(fp.blocks):
            shift1, scale1, gate1, shift2, scale2, gate2 = blk.ada(cond).chunk(6, dim=-1)
            h1 = blk.norm1(h) * (1.0 + scale1.unsqueeze(1)) + shift1.unsqueeze(1)
            attn_out, _ = blk.self_attn(h1, h1, h1, need_weights=False)
            h = h + gate1.unsqueeze(1) * attn_out

            cross_out, cross_w = blk.cross_attn(
                blk.norm2(h), cross_kv, cross_kv, need_weights=True, average_attn_weights=True
            )
            h = h + cross_out

            h2 = blk.norm3(h) * (1.0 + scale2.unsqueeze(1)) + shift2.unsqueeze(1)
            h = h + gate2.unsqueeze(1) * blk.mlp(h2)

            # cross_w: [B, Q, KV] -> sum mass per KV group, mean over B and Q
            for g_idx, (_, s_col, e_col) in enumerate(kv_sources):
                attn_tensor[step_idx, l_idx, g_idx] = float(cross_w[:, :, s_col:e_col].sum(dim=-1).mean().item())

        v = fp.out_proj(fp.out_norm(h))
        z = z + dt * v

    return z, attn_tensor


@torch.no_grad()
def run_latent_probe(
    ckpt_path: str | Path,
    data_root: str | Path,
    version: str = "v5",
    max_obs_samples: int = 96,
    max_audio_samples: int = 96,
    device_str: str | None = None,
) -> dict[str, Any]:
    """Run real PyTorch latent-space probe on a V4 or V5 Motion-JEPA checkpoint."""
    ckpt_path = Path(ckpt_path)
    data_root = Path(data_root)
    device = torch.device(device_str or ("cuda" if torch.cuda.is_available() else "cpu"))

    state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    raw_cfg = state["cfg"]
    if version == "v5":
        cfg = ClosedLoopMotionJEPAConfig(**raw_cfg)
        model: ClosedLoopMotionJEPA_V5 | MultimodalMotionJEPA = ClosedLoopMotionJEPA_V5(cfg)
    else:
        cfg = MultimodalMotionJEPAConfig(**raw_cfg)
        model = MultimodalMotionJEPA(cfg)
    model.load_state_dict(state["model"])
    model = model.to(device).eval()

    loaded = _load_probe_batches(
        data_root=data_root,
        version=version,
        max_obs_samples=max_obs_samples,
        max_audio_samples=max_audio_samples,
    )
    samples = loaded["samples"]
    batch = _collate_samples(samples, device=device)
    n_total = len(samples)
    n_ctx_tok = cfg.ctx_frames // cfg.patch_size

    x_body_full = torch.cat([batch["x_body_ctx"], batch["x_body_fut"]], dim=1)
    x_face_full = torch.cat([batch["x_face_ctx"], batch["x_face_fut"]], dim=1)

    z_ctx = model.context_encoder(batch["x_body_ctx"], batch["x_face_ctx"], batch["face_mask"])
    z_fut = model.target_encoder(x_body_full, x_face_full, batch["face_mask"])[:, n_ctx_tok:]
    audio_tokens = model.audio_encoder(batch["audio_fut"], batch["audio_mask"])
    intent_tokens = model.flow_predictor.intent_proj(batch["text_emb"]).view(n_total, 4, cfg.d_model)

    if version == "v5":
        assert isinstance(model, ClosedLoopMotionJEPA_V5)
        visual_tokens, aux_geo = model.visual_encoder(batch["front_rgb"], batch["side_rgb"], batch["obs_mask"])
        tactile_tokens = model.tactile_encoder(batch["tactile_obs"], batch["obs_mask"])
    else:
        visual_tokens, aux_geo, tactile_tokens = None, None, None

    z_pred, _ = _run_flow_ode_with_attention(
        model=model,
        version=version,
        z_ctx=z_ctx,
        audio_tokens=audio_tokens,
        text_emb=batch["text_emb"],
        emotion_id=batch["emotion_id"],
        spatial_goal=batch["spatial_goal"],
        visual_tokens=visual_tokens,
        tactile_tokens=tactile_tokens,
        ode_steps=4,
    )

    obs_mask_np = batch["obs_mask"].cpu().numpy() > 0.5
    audio_mask_np = batch["audio_mask"].cpu().numpy() > 0.5
    all_mask_np = np.ones(n_total, dtype=bool)
    regimes = batch["regime"]
    emotion_ids = batch["emotion_id"].cpu().numpy()

    latents: dict[str, np.ndarray] = {
        "motion_ctx": z_ctx.mean(dim=1).cpu().numpy(),
        "motion_fut": z_fut.mean(dim=1).cpu().numpy(),
        "audio": audio_tokens.mean(dim=1).cpu().numpy(),
        "text_intent": intent_tokens.mean(dim=1).cpu().numpy(),
        "fused_pred": z_pred.mean(dim=1).cpu().numpy(),
    }
    active_masks: dict[str, np.ndarray] = {
        "motion_ctx": all_mask_np,
        "motion_fut": all_mask_np,
        "audio": audio_mask_np,
        "text_intent": all_mask_np,
        "fused_pred": all_mask_np,
    }
    if version == "v5" and visual_tokens is not None and tactile_tokens is not None:
        latents["visual_rgb"] = visual_tokens.mean(dim=1).cpu().numpy()
        latents["tactile"] = tactile_tokens.mean(dim=1).cpu().numpy()
        active_masks["visual_rgb"] = obs_mask_np
        active_masks["tactile"] = obs_mask_np

    modalities = MODALITY_ORDER_V5 if version == "v5" else MODALITY_ORDER_V4

    # 1) Shared 2D PCA & Cosine-Normalized 2D PCA across all active points
    all_vecs: list[np.ndarray] = []
    all_meta: list[tuple[str, int]] = []
    for mod in modalities:
        m = active_masks[mod]
        idxs = np.where(m)[0]
        # Subsample up to 44 points per modality so SVG remains fast and legible
        if len(idxs) > 44:
            idxs = idxs[np.linspace(0, len(idxs) - 1, num=44, dtype=int)]
        for i in idxs:
            all_vecs.append(latents[mod][i])
            all_meta.append((mod, int(i)))

    mat = np.stack(all_vecs, axis=0).astype(np.float64)
    mat_c = mat - mat.mean(axis=0, keepdims=True)
    _, s_pca, vt_pca = np.linalg.svd(mat_c, full_matrices=False)
    coords_pca = mat_c @ vt_pca[:2].T
    var_pca = (s_pca**2) / max(1e-12, float(np.sum(s_pca**2)))

    mat_norm = mat / np.clip(np.linalg.norm(mat, axis=-1, keepdims=True), 1e-8, None)
    mat_nc = mat_norm - mat_norm.mean(axis=0, keepdims=True)
    _, s_cos, vt_cos = np.linalg.svd(mat_nc, full_matrices=False)
    coords_cos = mat_nc @ vt_cos[:2].T
    var_cos = (s_cos**2) / max(1e-12, float(np.sum(s_cos**2)))

    def _build_points(coords: np.ndarray) -> list[dict[str, Any]]:
        pts = []
        for idx, (mod, s_idx) in enumerate(all_meta):
            pts.append(
                {
                    "modality": mod,
                    "x": round(float(coords[idx, 0]), 4),
                    "y": round(float(coords[idx, 1]), 4),
                    "regime": regimes[s_idx],
                    "emotion": EMOTION_LABELS[int(emotion_ids[s_idx])] if int(emotion_ids[s_idx]) < len(EMOTION_LABELS) else "neutral",
                    "sample_idx": s_idx,
                }
            )
        return pts

    # 2) 7x7 Cross-Modal Alignment Matrices (Linear CKA & Paired Cosine)
    k = len(modalities)
    cka_matrix: list[list[float | None]] = [[None for _ in range(k)] for _ in range(k)]
    cos_matrix: list[list[float | None]] = [[None for _ in range(k)] for _ in range(k)]
    overlap_matrix: list[list[int]] = [[0 for _ in range(k)] for _ in range(k)]
    for i, mi in enumerate(modalities):
        for j, mj in enumerate(modalities):
            both = active_masks[mi] & active_masks[mj]
            n_both = int(np.sum(both))
            overlap_matrix[i][j] = n_both
            if n_both >= 4:
                cka_matrix[i][j] = round(linear_cka(latents[mi][both], latents[mj][both]), 4)
                cos_matrix[i][j] = round(paired_cosine_sim(latents[mi][both], latents[mj][both]), 4)

    # 3) Per-regime 6-layer x KV-source & 4-ODE-step cross-attention maps
    kv_labels = [name for name, _, _ in (KV_SOURCES_V5 if version == "v5" else KV_SOURCES_V4)]
    attention_by_regime: dict[str, Any] = {}
    for regime_name, mask_arr in [("obs_keytar", obs_mask_np), ("audio_speech", audio_mask_np)]:
        idxs = np.where(mask_arr)[0][:32]
        if len(idxs) == 0:
            continue
        t_idx = torch.tensor(idxs, dtype=torch.long, device=device)
        _, attn_tensor = _run_flow_ode_with_attention(
            model=model,
            version=version,
            z_ctx=z_ctx[t_idx],
            audio_tokens=audio_tokens[t_idx],
            text_emb=batch["text_emb"][t_idx],
            emotion_id=batch["emotion_id"][t_idx],
            spatial_goal=batch["spatial_goal"][t_idx],
            visual_tokens=visual_tokens[t_idx] if visual_tokens is not None else None,
            tactile_tokens=tactile_tokens[t_idx] if tactile_tokens is not None else None,
            ode_steps=4,
        )
        attention_by_regime[regime_name] = {
            "n_samples": int(len(idxs)),
            "layer_x_kv": np.round(attn_tensor.mean(axis=0), 4).tolist(),
            "step_x_kv": np.round(attn_tensor.mean(axis=1), 4).tolist(),
            "layer_step_kv": np.round(attn_tensor, 4).tolist(),
        }

    # 4) Modality Ablation Sensitivity (ODE output delta & flow MSE vs z_fut)
    ablation: dict[str, list[dict[str, Any]]] = {}
    for regime_name, mask_arr, drop_list in [
        ("obs_keytar", obs_mask_np, ["baseline", "drop_visual_rgb", "drop_tactile", "drop_text_intent", "drop_motion_ctx"]),
        ("audio_speech", audio_mask_np, ["baseline", "drop_audio", "drop_text_intent", "drop_motion_ctx"]),
    ]:
        idxs = np.where(mask_arr)[0][:32]
        if len(idxs) == 0:
            continue
        t_idx = torch.tensor(idxs, dtype=torch.long, device=device)
        base_pred, _ = _run_flow_ode_with_attention(
            model=model,
            version=version,
            z_ctx=z_ctx[t_idx],
            audio_tokens=audio_tokens[t_idx],
            text_emb=batch["text_emb"][t_idx],
            emotion_id=batch["emotion_id"][t_idx],
            spatial_goal=batch["spatial_goal"][t_idx],
            visual_tokens=visual_tokens[t_idx] if visual_tokens is not None else None,
            tactile_tokens=tactile_tokens[t_idx] if tactile_tokens is not None else None,
            ode_steps=4,
        )
        base_mse = float(F.mse_loss(base_pred, z_fut[t_idx]).item())
        rows = []
        for mode in drop_list:
            if version != "v5" and mode in ("drop_visual_rgb", "drop_tactile"):
                continue
            zc = torch.zeros_like(z_ctx[t_idx]) if mode == "drop_motion_ctx" else z_ctx[t_idx]
            te = torch.zeros_like(batch["text_emb"][t_idx]) if mode == "drop_text_intent" else batch["text_emb"][t_idx]
            au = (
                model.audio_encoder(batch["audio_fut"][t_idx], torch.zeros_like(batch["audio_mask"][t_idx]))
                if mode == "drop_audio"
                else audio_tokens[t_idx]
            )
            vi = (
                model.visual_encoder(batch["front_rgb"][t_idx], batch["side_rgb"][t_idx], torch.zeros_like(batch["obs_mask"][t_idx]))[0]
                if (version == "v5" and mode == "drop_visual_rgb")
                else (visual_tokens[t_idx] if visual_tokens is not None else None)
            )
            ta = (
                model.tactile_encoder(batch["tactile_obs"][t_idx], torch.zeros_like(batch["obs_mask"][t_idx]))
                if (version == "v5" and mode == "drop_tactile")
                else (tactile_tokens[t_idx] if tactile_tokens is not None else None)
            )
            pred, _ = _run_flow_ode_with_attention(
                model=model,
                version=version,
                z_ctx=zc,
                audio_tokens=au,
                text_emb=te,
                emotion_id=batch["emotion_id"][t_idx],
                spatial_goal=batch["spatial_goal"][t_idx],
                visual_tokens=vi,
                tactile_tokens=ta,
                ode_steps=4,
            )
            mse = float(F.mse_loss(pred, z_fut[t_idx]).item())
            l2_shift = float((pred - base_pred).norm(dim=-1).mean().item())
            rows.append(
                {
                    "mode": mode,
                    "latent_mse": round(mse, 4),
                    "mse_delta": round(mse - base_mse, 4),
                    "pred_shift_l2": round(l2_shift, 4),
                }
            )
        ablation[regime_name] = rows

    # 5) Singular value spectra & eRank per modality
    spectra: dict[str, Any] = {}
    for mod in modalities:
        m = active_masks[mod]
        spectra[mod] = compute_spectrum_stats(latents[mod][m])

    # 6) Frozen-latent linear probes
    linear_probes: dict[str, Any] = {"emotion_acc": {}, "strap_s_param": {}, "clearance": {}}
    for mod in ("motion_ctx", "audio", "text_intent", "fused_pred"):
        m = active_masks[mod]
        linear_probes["emotion_acc"][mod] = _linear_clf_accuracy(latents[mod][m], emotion_ids[m], num_classes=cfg.num_emotions)

    if version == "v5" and int(np.sum(obs_mask_np)) >= 12:
        tactile_np = batch["tactile_obs"].cpu().numpy()[obs_mask_np]
        s_target = tactile_np[:, AUX_GEO_TACTILE_INDICES[0]]
        clear_target = tactile_np[:, AUX_GEO_TACTILE_INDICES[3]]
        for mod in ("visual_rgb", "tactile", "motion_ctx", "fused_pred"):
            x_sub = latents[mod][obs_mask_np]
            linear_probes["strap_s_param"][mod] = _ridge_regression_metrics(x_sub, s_target)
            linear_probes["clearance"][mod] = _ridge_regression_metrics(x_sub, clear_target)
        if aux_geo is not None:
            aux_np = aux_geo.cpu().numpy()[obs_mask_np]
            linear_probes["aux_geo_head"] = {
                "s_param_mae": round(float(np.mean(np.abs(aux_np[:, 0] - s_target))), 4),
                "clearance_mae": round(float(np.mean(np.abs(aux_np[:, 3] - clear_target))), 4),
            }

    gates = {
        "audio_gate": round(float(model.flow_predictor.audio_gate.item()), 4),
    }
    if version == "v5" and hasattr(model.flow_predictor, "obs_gate"):
        gates["obs_gate"] = round(float(model.flow_predictor.obs_gate.item()), 4)

    return {
        "version": version,
        "checkpoint": str(ckpt_path),
        "epoch": int(state.get("epoch", 0)),
        "val_flow_loss": round(float(state.get("val_flow_loss", 0.0)), 4),
        "num_samples": int(n_total),
        "obs_samples": int(np.sum(obs_mask_np)),
        "audio_samples": int(np.sum(audio_mask_np)),
        "d_model": int(cfg.d_model),
        "n_layers": int(cfg.flow_layers),
        "ode_steps": 4,
        "gates": gates,
        "modalities": modalities,
        "kv_sources": kv_labels,
        "projection_pca": {
            "explained_var": [round(float(var_pca[0]), 4), round(float(var_pca[1]), 4)],
            "points": _build_points(coords_pca),
        },
        "projection_cosine_pca": {
            "explained_var": [round(float(var_cos[0]), 4), round(float(var_cos[1]), 4)],
            "points": _build_points(coords_cos),
        },
        "alignment": {
            "cka_matrix": cka_matrix,
            "cosine_matrix": cos_matrix,
            "overlap_matrix": overlap_matrix,
        },
        "attention": attention_by_regime,
        "ablation": ablation,
        "spectra": spectra,
        "linear_probes": linear_probes,
    }
