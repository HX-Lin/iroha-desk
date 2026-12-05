#!/usr/bin/env python3
"""Download a curated 64-clip BEAT2 SMPL-X+FLAME subset and official mat_final.npy."""
from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
from huggingface_hub import HfApi, hf_hub_download


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    out_dir = root / "data" / "beat2_subset"
    npz_dir = out_dir / "smplxflame_30"
    npz_dir.mkdir(parents=True, exist_ok=True)

    # 1. Official ARKit-51 <-> FLAME-103 mapping matrix (51, 103)
    mat_dst = out_dir / "mat_final.npy"
    if not mat_dst.exists():
        cached = hf_hub_download(repo_id="H-Liu1997/BEAT2_Tools", filename="mat_final.npy", repo_type="dataset")
        shutil.copy2(cached, mat_dst)
    mat = np.load(mat_dst)
    print(f"[beat2] mat_final.npy: shape={mat.shape}, dtype={mat.dtype}")

    # 2. List English BEAT2 SMPL-X + FLAME clips
    api = HfApi()
    entries = list(
        api.list_repo_tree("haiyangliu0/BEAT2", path_in_repo="beat_english_v2.0.0/smplxflame_30", repo_type="dataset")
    )
    all_paths = sorted(e.path for e in entries if e.path.endswith(".npz"))

    # Select diverse speakers and both acted emotional clips (_0_65_.._0_118_) and conversational clips (_0_1_.._0_64_)
    acted: list[str] = []
    conv: list[str] = []
    for p in all_paths:
        stem = Path(p).stem
        parts = stem.split("_")
        if len(parts) >= 4 and parts[2] == "0":
            try:
                seg_id = int(parts[3])
            except ValueError:
                continue
            if 65 <= seg_id <= 118:
                acted.append(p)
            elif 1 <= seg_id <= 64:
                conv.append(p)

    # Evenly sample across speakers (40 acted emotional + 24 conversational = 64 clips)
    def _sample_even(items: list[str], k: int) -> list[str]:
        if len(items) <= k:
            return items
        idxs = np.linspace(0, len(items) - 1, num=k, dtype=int)
        return [items[int(i)] for i in idxs]

    chosen = _sample_even(acted, 40) + _sample_even(conv, 24)
    print(f"[beat2] Selected {len(chosen)} clips (acted={min(40, len(acted))}, conv={min(24, len(conv))})")

    downloaded = 0
    for idx, repo_path in enumerate(chosen, 1):
        dst = npz_dir / Path(repo_path).name
        if not dst.exists():
            cached = hf_hub_download(repo_id="haiyangliu0/BEAT2", filename=repo_path, repo_type="dataset")
            shutil.copy2(cached, dst)
        downloaded += 1
        if idx % 16 == 0 or idx == len(chosen):
            print(f"[beat2] Progress: {idx}/{len(chosen)} clips ready")

    total_mb = sum(p.stat().st_size for p in npz_dir.glob("*.npz")) / 1e6
    print(f"[beat2] Done: {downloaded} clips in {npz_dir} ({total_mb:.1f} MB)")


if __name__ == "__main__":
    main()
