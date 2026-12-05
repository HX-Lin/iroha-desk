#!/usr/bin/env python3
"""Extract 22,050 Hz mono Japanese speech segments from anime video/audio for piper-plus fine-tuning."""
from __future__ import annotations

import argparse
import csv
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

ROOT_REPO = Path(__file__).resolve().parents[2]
DEFAULT_OUT = ROOT_REPO / "tts" / "piper_iroha" / "dataset"

SILENCE_START_RE = re.compile(r"silence_start:\s*([0-9.]+)")
SILENCE_END_RE = re.compile(r"silence_end:\s*([0-9.]+)")


def detect_speech_segments(
    wav_path: Path,
    silence_db: float = -35.0,
    silence_dur: float = 0.35,
    min_sec: float = 1.8,
    max_sec: float = 10.0,
) -> list[tuple[float, float]]:
    """Use ffmpeg silencedetect to find non-silent [start, end] speech intervals."""
    probe = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(wav_path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    total_dur = float(probe.stdout.strip() or "0")

    proc = subprocess.run(
        [
            "ffmpeg",
            "-i",
            str(wav_path),
            "-af",
            f"silencedetect=noise={silence_db}dB:d={silence_dur}",
            "-f",
            "null",
            "-",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    silences: list[tuple[float, float]] = []
    cur_start: float | None = None
    for line in proc.stderr.splitlines():
        m_start = SILENCE_START_RE.search(line)
        if m_start:
            cur_start = float(m_start.group(1))
            continue
        m_end = SILENCE_END_RE.search(line)
        if m_end and cur_start is not None:
            silences.append((cur_start, float(m_end.group(1))))
            cur_start = None
    if cur_start is not None:
        silences.append((cur_start, total_dur))

    speech: list[tuple[float, float]] = []
    cursor = 0.0
    for s_start, s_end in silences:
        if s_start - cursor >= min_sec:
            speech.append((cursor, s_start))
        cursor = max(cursor, s_end)
    if total_dur - cursor >= min_sec:
        speech.append((cursor, total_dur))

    # Split overly long segments cleanly into <= max_sec chunks
    bounded: list[tuple[float, float]] = []
    for st, ed in speech:
        while ed - st > max_sec:
            bounded.append((st, st + max_sec))
            st += max_sec
        if ed - st >= min_sec:
            bounded.append((st, ed))
    return bounded


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare single-speaker Japanese dataset for piper-plus.")
    parser.add_argument("--input", required=True, help="Input video/audio file or directory of clips")
    parser.add_argument("--output-dir", default=str(DEFAULT_OUT))
    parser.add_argument("--min-sec", type=float, default=1.8)
    parser.add_argument("--max-sec", type=float, default=10.0)
    parser.add_argument("--silence-db", type=float, default=-35.0)
    parser.add_argument("--silence-dur", type=float, default=0.35)
    parser.add_argument("--separate-vocals", action="store_true", help="Strip BGM with audio-separator")
    parser.add_argument("--transcribe", action="store_true", help="Auto-transcribe Japanese with faster-whisper")
    parser.add_argument("--whisper-model", default="medium")
    args = parser.parse_args()

    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        raise SystemExit("ERROR: ffmpeg and ffprobe are required.")

    in_path = Path(args.input).expanduser().resolve()
    sources = [in_path] if in_path.is_file() else sorted(
        p for p in in_path.iterdir() if p.suffix.lower() in {".mp4", ".mkv", ".wav", ".mp3", ".flac", ".m4a", ".ogg"}
    )
    if not sources:
        raise SystemExit(f"No media files found at {in_path}")

    out_dir = Path(args.output_dir)
    wavs_dir = out_dir / "wavs"
    wavs_dir.mkdir(parents=True, exist_ok=True)

    whisper_model = None
    if args.transcribe:
        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:
            raise SystemExit(
                "faster-whisper not installed. Install it in your training env or omit --transcribe and fill metadata.csv."
            ) from exc
        whisper_model = WhisperModel(args.whisper_model, device="cuda", compute_type="float16")

    rows: list[tuple[str, str]] = []
    idx = 1

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        for src in sources:
            norm_wav = tmp_dir / f"norm_{src.stem}.wav"
            subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-i",
                    str(src),
                    "-vn",
                    "-ac",
                    "1",
                    "-ar",
                    "22050",
                    "-c:a",
                    "pcm_s16le",
                    str(norm_wav),
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=True,
            )

            work_wav = norm_wav
            if args.separate_vocals:
                sep_bin = shutil.which("audio-separator")
                if not sep_bin:
                    raise SystemExit("audio-separator not found in PATH.")
                sep_dir = tmp_dir / f"sep_{src.stem}"
                sep_dir.mkdir(parents=True, exist_ok=True)
                subprocess.run(
                    [sep_bin, str(norm_wav), "--output_dir", str(sep_dir), "--single_stem", "Vocals"],
                    check=True,
                )
                vocals = sorted(sep_dir.glob("*Vocals*.wav"))
                if vocals:
                    work_wav = vocals[-1]

            segments = detect_speech_segments(
                work_wav,
                silence_db=args.silence_db,
                silence_dur=args.silence_dur,
                min_sec=args.min_sec,
                max_sec=args.max_sec,
            )
            for st, ed in segments:
                clip_name = f"iroha_{idx:04d}.wav"
                clip_path = wavs_dir / clip_name
                subprocess.run(
                    [
                        "ffmpeg",
                        "-y",
                        "-ss",
                        f"{st:.3f}",
                        "-t",
                        f"{(ed - st):.3f}",
                        "-i",
                        str(work_wav),
                        "-ac",
                        "1",
                        "-ar",
                        "22050",
                        "-c:a",
                        "pcm_s16le",
                        str(clip_path),
                    ],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    check=True,
                )
                transcript = "ここに日本語のセリフを入力してください。"
                if whisper_model is not None:
                    segs, _ = whisper_model.transcribe(str(clip_path), language="ja")
                    transcript = "".join(s.text for s in segs).strip() or transcript
                rows.append((clip_name, transcript))
                idx += 1

    meta_path = out_dir / "metadata.csv"
    with open(meta_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, delimiter="|")
        for clip_name, text in rows:
            writer.writerow([clip_name, text])

    print(f"Extracted {len(rows)} clips -> {wavs_dir}")
    print(f"Wrote metadata -> {meta_path}")


if __name__ == "__main__":
    main()
