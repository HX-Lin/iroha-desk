#!/usr/bin/env python3
"""Extract 5-10s Iroha voice reference clips from anime media and update voice_profile.json."""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

ROOT_TTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_TTS / "src"))

from iroha_tts.voice_profile import RefClip, VoiceProfile, load_voice_profile, save_voice_profile


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare Iroha reference WAV clips for Genie-TTS.")
    parser.add_argument("--input", required=True, help="Source video or audio file")
    parser.add_argument("--start", default="00:00:00", help="Start timestamp (e.g. 00:01:23.5)")
    parser.add_argument("--duration", type=float, default=7.0, help="Clip duration in seconds (recommended 5-10s)")
    parser.add_argument("--emotion", default="neutral", choices=["neutral", "happy", "alert", "thinking"])
    parser.add_argument("--text", required=True, help="Exact transcript of the clipped line")
    parser.add_argument("--lang", default="jp", choices=["jp", "zh", "en"])
    parser.add_argument("--separate-vocals", action="store_true", help="Strip BGM using audio-separator")
    args = parser.parse_args()

    if not shutil.which("ffmpeg"):
        raise SystemExit("ERROR: ffmpeg is required.")

    refs_dir = ROOT_TTS / "voices" / "iroha" / "refs"
    refs_dir.mkdir(parents=True, exist_ok=True)
    out_wav = refs_dir / f"{args.emotion}.wav"

    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-ss",
            str(args.start),
            "-t",
            str(args.duration),
            "-i",
            args.input,
            "-vn",
            "-ac",
            "1",
            "-ar",
            "32000",
            "-c:a",
            "pcm_s16le",
            str(out_wav),
        ],
        check=True,
    )

    if args.separate_vocals:
        sep_bin = shutil.which("audio-separator")
        if not sep_bin:
            raise SystemExit(
                "audio-separator not installed. Run: uv --directory tts sync --python 3.12 --extra extract"
            )
        sep_dir = refs_dir / "_separated"
        sep_dir.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [sep_bin, str(out_wav), "--output_dir", str(sep_dir), "--single_stem", "Vocals"],
            check=True,
        )
        vocals = sorted(sep_dir.glob(f"{out_wav.stem}*Vocals*.wav"))
        if vocals:
            shutil.move(str(vocals[-1]), str(out_wav))
        shutil.rmtree(sep_dir, ignore_errors=True)

    profile_path = ROOT_TTS / "voices" / "iroha" / "voice_profile.json"
    profile = load_voice_profile(profile_path) or VoiceProfile(
        character_name="iroha",
        onnx_model_dir=str(ROOT_TTS / "models" / "iroha_onnx"),
        language="zh",
    )
    profile.refs[args.emotion] = RefClip(
        audio_path=str(out_wav),
        audio_text=args.text,
        language=args.lang,
    )
    save_voice_profile(profile_path, profile)
    print(f"Saved {args.emotion} reference clip -> {out_wav}")
    print(f"Updated profile -> {profile_path}")


if __name__ == "__main__":
    main()
