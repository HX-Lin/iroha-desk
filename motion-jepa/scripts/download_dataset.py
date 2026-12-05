#!/usr/bin/env python3
"""Download and extract lxxiao/272-dim-HumanML3D (30 FPS full-body motions + text intents)."""
from __future__ import annotations

import argparse
import shutil
import zipfile
from pathlib import Path

from huggingface_hub import hf_hub_download

REPO_ID = "lxxiao/272-dim-HumanML3D"


def _extract_zip(zip_path: Path, dest_dir: Path, strip_top: str | None = None) -> None:
    dest_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.infolist():
            if member.is_dir():
                continue
            rel = Path(member.filename)
            if strip_top and rel.parts and rel.parts[0] == strip_top:
                rel = Path(*rel.parts[1:])
            if not rel.parts:
                continue
            target = dest_dir / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(member, "r") as src, open(target, "wb") as dst:
                shutil.copyfileobj(src, dst)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "data" / "humanml3d_272",
    )
    args = parser.parse_args()
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    for rel in ("mean_std/Mean.npy", "mean_std/Std.npy", "split/train.txt", "split/val.txt", "split/test.txt"):
        dst = out_dir / rel
        if not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            cached = Path(hf_hub_download(repo_id=REPO_ID, filename=rel, repo_type="dataset"))
            shutil.copy2(cached, dst)
            print(f"[download] {rel} -> {dst}", flush=True)

    texts_dir = out_dir / "texts"
    if not any(texts_dir.glob("*.txt")) if texts_dir.exists() else True:
        print("[download] Downloading texts.zip...", flush=True)
        tz = Path(hf_hub_download(repo_id=REPO_ID, filename="texts.zip", repo_type="dataset"))
        _extract_zip(tz, texts_dir, strip_top="texts")
        print(f"[download] Extracted {len(list(texts_dir.rglob('*.txt')))} text files", flush=True)

    motion_dir = out_dir / "motion_data"
    existing_npy = len(list(motion_dir.glob("*.npy"))) if motion_dir.exists() else 0
    if existing_npy < 1000:
        print("[download] Downloading motion_data.zip (8.36 GB)...", flush=True)
        mz = Path(hf_hub_download(repo_id=REPO_ID, filename="motion_data.zip", repo_type="dataset"))
        print(f"[download] Extracting {mz} -> {motion_dir} ...", flush=True)
        _extract_zip(mz, motion_dir, strip_top="motion_data")
    print(
        f"[download] Ready: {len(list(motion_dir.rglob('*.npy')))} motion clips, "
        f"{len(list(texts_dir.rglob('*.txt')))} text files.",
        flush=True,
    )


if __name__ == "__main__":
    main()
