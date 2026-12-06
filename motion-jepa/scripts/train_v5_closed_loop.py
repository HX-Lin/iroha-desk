#!/usr/bin/env python3
"""Train Closed-Loop Multimodal Motion-JEPA V5 (Dual-View RGB + Tactile, NO Depth) on RTX 4080 SUPER."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import random
import struct
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from motion_jepa.multimodal_v4 import EMOTION_LABELS
from motion_jepa.multimodal_v5 import (
    AUX_GEO_TACTILE_INDICES,
    ClosedLoopMotionJEPAConfig,
    ClosedLoopMotionJEPA_V5,
)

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


class V5ClosedLoopDataset(Dataset):
    """Mixes real Rust Dual-View RGB + Tactile windows (obs_mask=1) with V4 multimodal windows (obs_mask=0)."""

    def __init__(
        self,
        v5_dir: Path,
        mm_dir: Path,
        graceful_dir: Path,
        mean: np.ndarray,
        std: np.ndarray,
        text_map: dict[str, torch.Tensor],
        split: str = "train",
        ctx_frames: int = 16,
        fut_frames: int = 32,
    ) -> None:
        self.mean = mean
        self.std = std
        self.ctx_frames = ctx_frames
        self.fut_frames = fut_frames
        self.win_len = ctx_frames + fut_frames

        # 1. Load real Rust Dual-View RGB + Tactile episodes into RAM (~104 eps * ~1MB = ~100 MB)
        ep_index = json.loads((v5_dir / "episodes_index.json").read_text(encoding="utf-8"))
        self.obs_samples: list[dict] = []
        for ep in ep_index:
            if ep["split"] != split:
                continue
            obs_path = v5_dir / ep["obs_file"]
            if not obs_path.is_file():
                continue
            arr = np.load(ep["motion_path"]).astype(np.float32)
            if ep.get("has_face") and ep.get("face_path"):
                f_arr = np.load(ep["face_path"]).astype(np.float32)
                f_mask = 1.0
            else:
                f_arr = np.zeros((arr.shape[0], 18), dtype=np.float32)
                f_mask = 0.0
            tac, fr, sd = _read_obs_bin(obs_path)
            n_usable = min(arr.shape[0], f_arr.shape[0], tac.shape[0])
            if n_usable < self.win_len:
                continue
            cap = (ep.get("captions") or [""])[0]
            t_emb = text_map.get(cap, torch.zeros(384)).numpy().astype(np.float32)
            emo_id = EMOTION_TO_ID.get(str(ep.get("emotion", "neutral")).lower(), 0)
            goal = np.asarray(ep.get("spatial_goal", [0.0, 0.0, 0.0]), dtype=np.float32)

            stride = 4 if split == "train" else 8
            for st in range(0, n_usable - self.win_len + 1, stride):
                self.obs_samples.append(
                    {
                        "body": arr[st : st + self.win_len],
                        "face": f_arr[st : st + self.win_len],
                        "face_mask": f_mask,
                        "front_rgb": fr[st + ctx_frames - 1],
                        "side_rgb": sd[st + ctx_frames - 1],
                        "tactile": tac[st + ctx_frames - 1],
                        "text_emb": t_emb,
                        "emotion_id": emo_id,
                        "goal": goal,
                    }
                )

        # 2. Load V4 multimodal entries (obs_mask=0) to preserve full 17-intent + audio + face generalization
        man_path = mm_dir / ("manifest_train.json" if split == "train" else "manifest_val.json")
        v4_entries = json.loads(man_path.read_text(encoding="utf-8"))
        keytar_entries: list[dict] = []
        other_entries: list[dict] = []
        for e in v4_entries:
            cap_str = str((e.get("captions") or [""])[0])
            entry = {
                "motion_path": str((mm_dir / e["motion_path"]).resolve()),
                "face_path": str((mm_dir / e["face_path"]).resolve()) if e.get("has_face") else "",
                "audio_path": str((mm_dir / e["audio_path"]).resolve()) if e.get("has_audio") else "",
                "has_face": bool(e.get("has_face")),
                "has_audio": bool(e.get("has_audio")),
                "text_emb": text_map.get(cap_str, torch.zeros(384)).numpy().astype(np.float32),
                "emotion_id": EMOTION_TO_ID.get(str(e.get("emotion", "neutral")).lower(), 0),
                "goal": np.asarray(e.get("spatial_goal", [0.0, 0.0, 0.0]), dtype=np.float32),
            }
            if "keytar" in cap_str.lower() or "keytar" in entry["motion_path"].lower():
                keytar_entries.append(entry)
            else:
                other_entries.append(entry)
        random.Random(42).shuffle(other_entries)
        if split == "train":
            n_other = max(len(self.obs_samples), 600)
            self.v4_entries = (keytar_entries * 3) + other_entries[:n_other]
        else:
            n_other = max(len(self.obs_samples) // 2, 120)
            self.v4_entries = keytar_entries + other_entries[:n_other]

        # ~60% obs_samples (oversampled slightly for rich visual+tactile learning) + ~40% v4_entries
        self.total_len = len(self.obs_samples) + len(self.v4_entries)

    def __len__(self) -> int:
        return self.total_len

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        if idx < len(self.obs_samples):
            s = self.obs_samples[idx]
            b_norm = ((s["body"] - self.mean[None, :]) / self.std[None, :]).astype(np.float32)
            f_arr = s["face"].astype(np.float32)
            fr = np.transpose(s["front_rgb"].astype(np.float32) / 255.0, (2, 0, 1))
            sd = np.transpose(s["side_rgb"].astype(np.float32) / 255.0, (2, 0, 1))
            return {
                "x_body_ctx": torch.from_numpy(b_norm[: self.ctx_frames]),
                "x_face_ctx": torch.from_numpy(f_arr[: self.ctx_frames]),
                "x_body_fut": torch.from_numpy(b_norm[self.ctx_frames :]),
                "x_face_fut": torch.from_numpy(f_arr[self.ctx_frames :]),
                "face_mask": torch.tensor(s["face_mask"], dtype=torch.float32),
                "audio_fut": torch.zeros(self.fut_frames, 16, dtype=torch.float32),
                "audio_mask": torch.tensor(0.0, dtype=torch.float32),
                "front_rgb": torch.from_numpy(fr),
                "side_rgb": torch.from_numpy(sd),
                "tactile_obs": torch.from_numpy(s["tactile"].astype(np.float32)),
                "obs_mask": torch.tensor(1.0, dtype=torch.float32),
                "text_emb": torch.from_numpy(s["text_emb"]),
                "emotion_id": torch.tensor(s["emotion_id"], dtype=torch.int64),
                "spatial_goal": torch.from_numpy(s["goal"]),
            }

        e = self.v4_entries[idx - len(self.obs_samples)]
        arr = np.load(e["motion_path"]).astype(np.float32)
        if arr.shape[0] < self.win_len:
            arr = np.concatenate([arr, np.repeat(arr[-1:], self.win_len - arr.shape[0], axis=0)], axis=0)
        st = random.randint(0, arr.shape[0] - self.win_len)
        b_win = ((arr[st : st + self.win_len] - self.mean[None, :]) / self.std[None, :]).astype(np.float32)

        if e["has_face"] and e["face_path"]:
            f_full = np.load(e["face_path"]).astype(np.float32)
            if f_full.shape[0] < self.win_len:
                f_full = np.concatenate([f_full, np.repeat(f_full[-1:], self.win_len - f_full.shape[0], axis=0)], axis=0)
            f_win = f_full[st : st + self.win_len]
            f_mask = 1.0
        else:
            f_win = np.zeros((self.win_len, 18), dtype=np.float32)
            f_mask = 0.0

        if e["has_audio"] and e["audio_path"]:
            a_full = np.load(e["audio_path"]).astype(np.float32)
            if a_full.shape[0] < self.win_len:
                a_full = np.concatenate([a_full, np.repeat(a_full[-1:], self.win_len - a_full.shape[0], axis=0)], axis=0)
            a_win = a_full[st + self.ctx_frames : st + self.win_len]
            a_mask = 1.0
        else:
            a_win = np.zeros((self.fut_frames, 16), dtype=np.float32)
            a_mask = 0.0

        return {
            "x_body_ctx": torch.from_numpy(b_win[: self.ctx_frames]),
            "x_face_ctx": torch.from_numpy(f_win[: self.ctx_frames]),
            "x_body_fut": torch.from_numpy(b_win[self.ctx_frames :]),
            "x_face_fut": torch.from_numpy(f_win[self.ctx_frames :]),
            "face_mask": torch.tensor(f_mask, dtype=torch.float32),
            "audio_fut": torch.from_numpy(a_win),
            "audio_mask": torch.tensor(a_mask, dtype=torch.float32),
            "front_rgb": torch.zeros(3, 128, 128, dtype=torch.float32),
            "side_rgb": torch.zeros(3, 128, 128, dtype=torch.float32),
            "tactile_obs": torch.zeros(16, dtype=torch.float32),
            "obs_mask": torch.tensor(0.0, dtype=torch.float32),
            "text_emb": torch.from_numpy(e["text_emb"]),
            "emotion_id": torch.tensor(e["emotion_id"], dtype=torch.int64),
            "spatial_goal": torch.from_numpy(e["goal"]),
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train V5 Closed-Loop Motion-JEPA.")
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3.5e-4)
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    graceful_dir = root / "data" / "graceful_v3"
    mm_dir = root / "data" / "multimodal_v4"
    v5_dir = root / "data" / "v5_obs"
    out_dir = args.out_dir or (root / "outputs" / "v5_closed_loop")
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / "train_metrics.jsonl"

    mean = np.load(graceful_dir / "mean_std" / "Mean.npy").astype(np.float32)
    std = np.clip(np.load(graceful_dir / "mean_std" / "Std.npy").astype(np.float32), 1e-4, None)
    mean = np.where(np.isfinite(mean), mean, 0.0).astype(np.float32)
    text_map = torch.load(graceful_dir / "text_embeddings.pt", map_location="cpu", weights_only=True)

    v4_ckpt = root / "outputs" / "v4_multimodal" / "checkpoints" / "best.pt"
    v4_state = torch.load(v4_ckpt, map_location="cpu", weights_only=True)
    cfg = ClosedLoopMotionJEPAConfig(**v4_state["cfg"])
    model = ClosedLoopMotionJEPA_V5(cfg)
    missing, unexpected = model.load_v4_pretrained(v4_ckpt)
    print(f"Warm-started V5 from V4 {v4_ckpt.name}: new={len(missing)} unexpected={len(unexpected)}")

    train_ds = V5ClosedLoopDataset(v5_dir, mm_dir, graceful_dir, mean, std, text_map, split="train")
    val_ds = V5ClosedLoopDataset(v5_dir, mm_dir, graceful_dir, mean, std, text_map, split="val")
    print(f"Datasets: train={len(train_ds)} (obs={len(train_ds.obs_samples)}), val={len(val_ds)} (obs={len(val_ds.obs_samples)})")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    # Freeze context_encoder, target_encoder, decoder, audio_encoder, audio_align_proj
    # to preserve V4.4 manifold, audio prosody, and face quality
    for mod in (
        model.context_encoder,
        model.target_encoder,
        model.decoder,
        model.audio_encoder,
        model.audio_align_proj,
    ):
        for p in mod.parameters():
            p.requires_grad_(False)

    obs_flow_params = []
    base_flow_params = []
    for pname, p in model.flow_predictor.named_parameters():
        if ("obs_cond_proj" in pname) or ("obs_gate" in pname):
            obs_flow_params.append(p)
        else:
            base_flow_params.append(p)

    opt = torch.optim.AdamW(
        [
            {"params": model.visual_encoder.parameters(), "lr": args.lr},
            {"params": model.tactile_encoder.parameters(), "lr": args.lr},
            {"params": obs_flow_params, "lr": args.lr * 1.15},
            {"params": base_flow_params, "lr": 2.0e-5},
        ],
        weight_decay=1e-4,
    )
    epochs = args.epochs
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

    metrics_path.write_text("", encoding="utf-8")

    best_score = 1e9
    t0 = time.monotonic()
    for ep in range(1, epochs + 1):
        model.train()
        tr_flow, tr_aux, steps = 0.0, 0.0, 0
        for batch in train_loader:
            b = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                out = model.forward_closed_loop(
                    b["x_body_ctx"],
                    b["x_face_ctx"],
                    b["x_body_fut"],
                    b["x_face_fut"],
                    b["face_mask"],
                    b["audio_fut"],
                    b["audio_mask"],
                    b["front_rgb"],
                    b["side_rgb"],
                    b["tactile_obs"],
                    b["obs_mask"],
                    b["text_emb"],
                    b["emotion_id"],
                    b["spatial_goal"],
                    mod_drop=True,
                )
                loss = out["flow_loss"] + 0.10 * out["audio_align_loss"] + 0.45 * out["aux_geo_loss"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tr_flow += float(out["flow_loss"].item())
            tr_aux += float(out["aux_geo_loss"].item())
            steps += 1
        sched.step()

        model.eval()
        val_flow, val_steps = 0.0, 0
        s_errs, clear_errs = [], []
        with torch.no_grad():
            for batch in val_loader:
                b = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    out = model.forward_closed_loop(
                        b["x_body_ctx"],
                        b["x_face_ctx"],
                        b["x_body_fut"],
                        b["x_face_fut"],
                        b["face_mask"],
                        b["audio_fut"],
                        b["audio_mask"],
                        b["front_rgb"],
                        b["side_rgb"],
                        b["tactile_obs"],
                        b["obs_mask"],
                        b["text_emb"],
                        b["emotion_id"],
                        b["spatial_goal"],
                        mod_drop=False,
                    )
                val_flow += float(out["flow_loss"].item())
                val_steps += 1
                obs_v = b["obs_mask"] > 0.5
                if int(obs_v.sum().item()) > 0:
                    tgt = b["tactile_obs"][obs_v][:, AUX_GEO_TACTILE_INDICES]
                    pred = out["aux_geo"][obs_v].float()
                    s_errs.append((pred[:, 0] - tgt[:, 0]).abs().mean().item())
                    clear_errs.append((pred[:, 3:5] - tgt[:, 3:5]).abs().mean().item())

        vf = val_flow / max(1, val_steps)
        s_mae = float(np.mean(s_errs)) if s_errs else 0.0
        c_mae = float(np.mean(clear_errs)) if clear_errs else 0.0
        score = vf + 0.5 * s_mae
        print(
            f"[ep {ep:02d}/{epochs}] tr_flow={tr_flow/max(1,steps):.4f} tr_aux={tr_aux/max(1,steps):.4f} "
            f"| val_flow={vf:.4f} val_aux_s_mae={s_mae:.4f} val_clear_mae={c_mae:.4f} ({time.monotonic()-t0:.1f}s)",
            flush=True,
        )
        with open(metrics_path, "a", encoding="utf-8") as mf:
            mf.write(
                json.dumps(
                    {
                        "epoch": ep,
                        "train_flow": round(tr_flow / max(1, steps), 5),
                        "train_aux_geo": round(tr_aux / max(1, steps), 5),
                        "val_flow": round(vf, 5),
                        "val_aux_s_mae": round(s_mae, 5),
                        "val_clear_mae": round(c_mae, 5),
                        "elapsed_sec": round(time.monotonic() - t0, 2),
                    }
                )
                + "\n"
            )
        if score < best_score:
            best_score = score
            torch.save(
                {
                    "model": model.state_dict(),
                    "cfg": asdict(cfg),
                    "epoch": ep,
                    "val_flow_loss": vf,
                    "val_aux_geo_s_mae": s_mae,
                    "val_aux_geo_clear_mae": c_mae,
                },
                ckpt_dir / "best.pt",
            )

    print(
        f"Training finished: obs_gate={float(model.flow_predictor.obs_gate.item()):.4f}, "
        f"obs_cond_proj_absmax={float(model.flow_predictor.obs_cond_proj[-1].weight.abs().max().item()):.5f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
