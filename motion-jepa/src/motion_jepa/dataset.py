from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .retarget import SMPL_FOOT_JOINTS, rot6d_to_matrix


def precompute_text_embeddings(
    texts_dir: Path,
    cache_path: Path,
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    batch_size: int = 256,
) -> dict[str, torch.Tensor]:
    """Encode all unique HumanML3D captions once and cache L2-normalized 384-d embeddings."""
    if cache_path.exists():
        return torch.load(cache_path, map_location="cpu", weights_only=True)

    from transformers import AutoModel, AutoTokenizer

    unique_texts: set[str] = set()
    for p in sorted(texts_dir.rglob("*.txt")):
        for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
            cap = line.split("#")[0].strip()
            if cap:
                unique_texts.add(cap)

    captions = sorted(unique_texts)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(model_name)
    enc = AutoModel.from_pretrained(model_name).to(device).eval()

    mapping: dict[str, torch.Tensor] = {}
    with torch.no_grad():
        for i in range(0, len(captions), batch_size):
            chunk = captions[i : i + batch_size]
            inputs = tok(chunk, padding=True, truncation=True, max_length=64, return_tensors="pt").to(device)
            out = enc(**inputs).last_hidden_state
            mask = inputs["attention_mask"].unsqueeze(-1).float()
            pooled = (out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
            pooled = torch.nn.functional.normalize(pooled, p=2, dim=-1).cpu().to(torch.float16)
            for cap, vec in zip(chunk, pooled):
                mapping[cap] = vec

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(mapping, cache_path)
    return mapping


def precompute_clip_activity(items: list[tuple[Path, list[str]]], cache_path: Path) -> list[float]:
    """Compute mean joint speed per clip once to up-weight dynamic motions."""
    if cache_path.exists():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        if len(cached) == len(items):
            return [float(x) for x in cached]

    scores: list[float] = []
    for mpath, _ in items:
        arr = np.load(mpath)
        vel = arr[:, 74:140].reshape(arr.shape[0], 22, 3)
        spd = float(np.linalg.norm(vel, axis=-1).mean())
        scores.append(spd)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(scores), encoding="utf-8")
    return scores


class HumanML3D272Dataset(Dataset):
    """30 FPS full-body 272-dim HumanML3D dataset with dynamic up-weighting & static-start aug."""

    def __init__(
        self,
        data_dir: Path,
        split: str = "train",
        ctx_frames: int = 16,
        fut_frames: int = 32,
        samples_per_epoch: int | None = None,
        static_start_prob: float = 0.30,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.split = split
        self.ctx_frames = ctx_frames
        self.fut_frames = fut_frames
        self.win_len = ctx_frames + fut_frames
        self.static_start_prob = static_start_prob if split == "train" else 0.0

        mean = np.load(self.data_dir / "mean_std" / "Mean.npy").astype(np.float32)
        std = np.load(self.data_dir / "mean_std" / "Std.npy").astype(np.float32)
        self.mean = np.where(np.isfinite(mean), mean, 0.0).astype(np.float32)
        self.std = np.clip(np.where(np.isfinite(std), std, 1.0), 1e-4, None).astype(np.float32)

        texts_dir = self.data_dir / "texts"
        motion_dir = self.data_dir / "motion_data"
        self.text_embs = precompute_text_embeddings(texts_dir, self.data_dir / "text_embeddings.pt")

        split_ids = [
            line.strip()
            for line in (self.data_dir / "split" / f"{split}.txt").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

        motion_map = {p.stem: p for p in motion_dir.rglob("*.npy")}
        text_map = {p.stem: p for p in texts_dir.rglob("*.txt")}

        self.items: list[tuple[Path, list[str]]] = []
        for cid in split_ids:
            mpath = motion_map.get(cid)
            if mpath is None:
                continue
            caps: list[str] = []
            tpath = text_map.get(cid)
            if tpath is not None:
                for line in tpath.read_text(encoding="utf-8", errors="replace").splitlines():
                    c = line.split("#")[0].strip()
                    if c in self.text_embs:
                        caps.append(c)
            self.items.append((mpath, caps))

        if not self.items:
            raise RuntimeError(f"No motion items found for split={split} under {self.data_dir}")

        self.sample_weights: list[float] | None = None
        if split == "train":
            scores = precompute_clip_activity(self.items, self.data_dir / f"clip_activity_{split}.json")
            med = float(np.median(scores))
            self.sample_weights = [2.5 if s >= med else 1.0 for s in scores]

        self.samples_per_epoch = samples_per_epoch or len(self.items)

    def __len__(self) -> int:
        return self.samples_per_epoch

    def _compute_foot_contact(self, raw_fut: np.ndarray) -> np.ndarray:
        pos = raw_fut[:, 8:74].reshape(self.fut_frames, 22, 3)[:, list(SMPL_FOOT_JOINTS), :]
        vel = raw_fut[:, 74:140].reshape(self.fut_frames, 22, 3)[:, list(SMPL_FOOT_JOINTS), :]
        speed = np.linalg.norm(vel, axis=-1)
        height = pos[:, :, 1]
        return ((speed < 0.015) & (height < 0.14)).astype(np.float32)

    def _compute_spatial_goal(self, raw_fut: np.ndarray) -> np.ndarray:
        disp_xz = raw_fut[:, 0:2].sum(axis=0)
        heading_6d = torch.from_numpy(raw_fut[:, 2:8])
        mats = rot6d_to_matrix(heading_6d).numpy()
        dyaw = np.arctan2(mats[:, 0, 2], mats[:, 2, 2]).sum()
        return np.array(
            [
                np.clip(disp_xz[0] / 2.0, -1.0, 1.0),
                np.clip(disp_xz[1] / 2.0, -1.0, 1.0),
                np.clip(dyaw / np.pi, -1.0, 1.0),
            ],
            dtype=np.float32,
        )

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        if self.split == "train" and self.sample_weights is not None:
            # idx comes from WeightedRandomSampler directly when used; fallback modulo if not
            mpath, caps = self.items[idx % len(self.items)]
        else:
            mpath, caps = self.items[idx % len(self.items)]

        arr = np.load(mpath).astype(np.float32)
        if arr.shape[0] < self.win_len:
            pad = np.repeat(arr[-1:], self.win_len - arr.shape[0], axis=0)
            arr = np.concatenate([arr, pad], axis=0)

        max_start = arr.shape[0] - self.win_len
        start = random.randint(0, max_start) if (self.split == "train" and max_start > 0) else max_start // 2
        win_raw = arr[start : start + self.win_len]
        win_norm = (win_raw - self.mean) / self.std

        x_ctx = win_norm[: self.ctx_frames].copy()
        if self.static_start_prob > 0.0 and random.random() < self.static_start_prob:
            # Static standing pose context -> teaches Flow to launch full-amplitude action from rest
            x_ctx = np.repeat(x_ctx[-1:], self.ctx_frames, axis=0)

        raw_fut = win_raw[self.ctx_frames :]
        foot_contact = self._compute_foot_contact(raw_fut)
        spatial_goal = self._compute_spatial_goal(raw_fut)

        if caps:
            cap = random.choice(caps) if self.split == "train" else caps[0]
            text_emb = self.text_embs[cap].float()
        else:
            text_emb = torch.zeros(384, dtype=torch.float32)

        return {
            "x_ctx": torch.from_numpy(x_ctx),
            "x_fut": torch.from_numpy(win_norm[self.ctx_frames :]),
            "foot_contact": torch.from_numpy(foot_contact),
            "text_emb": text_emb,
            "spatial_goal": torch.from_numpy(spatial_goal),
        }
