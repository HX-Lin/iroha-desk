#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from motion_jepa.latent_probe import run_latent_probe


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Motion-JEPA Latent Space Probe and save JSON cache.")
    parser.add_argument("--version", choices=["v5", "v4"], default="v5")
    parser.add_argument("--ckpt", type=Path, default=None)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--max-obs", type=int, default=96)
    parser.add_argument("--max-audio", type=int, default=96)
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    default_dir = "v5_closed_loop" if args.version == "v5" else "v4_multimodal"
    ckpt = args.ckpt or (ROOT / "outputs" / default_dir / "checkpoints" / "best.pt")
    out_path = args.out or (ROOT / "outputs" / default_dir / "latent_probe_cache.json")

    result = run_latent_probe(
        ckpt_path=ckpt,
        data_root=args.data_root,
        version=args.version,
        max_obs_samples=args.max_obs,
        max_audio_samples=args.max_audio,
        device_str=args.device,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"Saved {args.version.upper()} latent probe -> {out_path} "
        f"(samples={result['num_samples']}, obs={result['obs_samples']}, audio={result['audio_samples']})"
    )


if __name__ == "__main__":
    main()
