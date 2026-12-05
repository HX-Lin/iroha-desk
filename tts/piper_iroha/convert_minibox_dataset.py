#!/usr/bin/env python3
"""Convert extracted MiniBox GPT-SoVITS (.list + 32kHz WAVs) into piper-plus dataset (22050Hz + metadata.csv)."""
from __future__ import annotations

import argparse
import csv
import shutil
import subprocess
from pathlib import Path

ROOT_PIPER = Path(__file__).resolve().parent
RAW_DIR = ROOT_PIPER / "work" / "minibox_raw"
OUT_DIR = ROOT_PIPER / "dataset"
WAVS_DIR = OUT_DIR / "wavs"


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert MiniBox GPT-SoVITS dataset for piper-plus.")
    parser.add_argument(
        "--no-normalize",
        action="store_true",
        help="Disable highpass=80Hz + loudnorm (-18 LUFS) audio preprocessing.",
    )
    args = parser.parse_args()

    if not shutil.which("ffmpeg"):
        raise SystemExit("ERROR: ffmpeg is required.")

    list_files = sorted(RAW_DIR.rglob("*.list"))
    if not list_files:
        raise SystemExit(f"No .list file found under {RAW_DIR}")

    list_file = list_files[0]
    wav_by_name = {p.name: p for p in RAW_DIR.rglob("*.wav")}

    WAVS_DIR.mkdir(parents=True, exist_ok=True)
    rows: list[tuple[str, str]] = []
    idx = 1

    for raw_line in list_file.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split("|")
        if len(parts) < 4:
            continue
        win_path, _, lang, text = parts[0], parts[1], parts[2].strip().upper(), "|".join(parts[3:]).strip()
        if lang != "JA" or not text:
            continue
        fname = win_path.replace("\\", "/").split("/")[-1]
        src_wav = wav_by_name.get(fname)
        if src_wav is None or not src_wav.exists():
            continue

        out_name = f"iroha_{idx:04d}.wav"
        out_wav = WAVS_DIR / out_name
        ffmpeg_cmd = ["ffmpeg", "-y", "-i", str(src_wav)]
        if not args.no_normalize:
            ffmpeg_cmd.extend(["-af", "highpass=f=80,loudnorm=I=-18:TP=-1.5:LRA=11"])
        ffmpeg_cmd.extend(["-ac", "1", "-ar", "22050", "-c:a", "pcm_s16le", str(out_wav)])
        subprocess.run(
            ffmpeg_cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=True,
        )
        rows.append((out_name, text))
        idx += 1

    meta_path = OUT_DIR / "metadata.csv"
    with open(meta_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, delimiter="|")
        for out_name, text in rows:
            writer.writerow([out_name, text])

    print(f"Converted {len(rows)} clips -> {WAVS_DIR}")
    print(f"Wrote {meta_path}")


if __name__ == "__main__":
    main()
