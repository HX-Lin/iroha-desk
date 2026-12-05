#!/usr/bin/env python3
"""Convert GPT-SoVITS V2/V2ProPlus (.pth + .ckpt) into Genie ONNX model directory."""
from __future__ import annotations

import argparse
import os
from pathlib import Path

ROOT_TTS = Path(__file__).resolve().parents[1]
os.environ.setdefault("GENIE_DATA_DIR", str(ROOT_TTS / "data" / "GenieData"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert GPT-SoVITS weights to Genie ONNX format.")
    parser.add_argument("--mode", choices=["zeroshot", "custom"], default="zeroshot")
    parser.add_argument("--pth", default="", help="Path to SoVITS .pth file (required for --mode custom)")
    parser.add_argument("--ckpt", default="", help="Path to GPT .ckpt file (required for --mode custom)")
    parser.add_argument("--output-dir", default=str(ROOT_TTS / "models" / "iroha_onnx"))
    args = parser.parse_args()

    try:
        import torch  # noqa: F401
    except ImportError as exc:
        raise SystemExit(
            "PyTorch is required for ONNX conversion. Run:\n"
            "  uv --directory tts sync --python 3.12 --extra convert"
        ) from exc

    pth_path = args.pth
    ckpt_path = args.ckpt

    if args.mode == "zeroshot":
        try:
            from huggingface_hub import hf_hub_download
        except ImportError as exc:
            raise SystemExit(
                "huggingface-hub is required. Run: uv --directory tts sync --python 3.12 --extra convert"
            ) from exc

        cache_dir = ROOT_TTS / "data" / "pretrained_gpt_sovits"
        cache_dir.mkdir(parents=True, exist_ok=True)
        print("Downloading GPT-SoVITS V2ProPlus pretrained weights from lj1995/GPT-SoVITS...")
        pth_path = pth_path or hf_hub_download(
            repo_id="lj1995/GPT-SoVITS",
            filename="v2Pro/s2Gv2ProPlus.pth",
            local_dir=str(cache_dir),
        )
        ckpt_path = ckpt_path or hf_hub_download(
            repo_id="lj1995/GPT-SoVITS",
            filename="s1v3.ckpt",
            local_dir=str(cache_dir),
        )
    else:
        if not pth_path or not ckpt_path:
            raise SystemExit("--mode custom requires both --pth <file.pth> and --ckpt <file.ckpt>")

    data_dir = ROOT_TTS / "data" / "GenieData"
    if not data_dir.exists() or not any(data_dir.iterdir()):
        from huggingface_hub import snapshot_download

        data_dir.parent.mkdir(parents=True, exist_ok=True)
        snapshot_download(
            repo_id="High-Logic/Genie",
            allow_patterns=["GenieData/*"],
            local_dir=str(data_dir.parent),
        )

    import genie_tts as genie

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Converting:\n  pth={pth_path}\n  ckpt={ckpt_path}\n  out={out_dir}")
    genie.convert_to_onnx(
        torch_pth_path=pth_path,
        torch_ckpt_path=ckpt_path,
        output_dir=str(out_dir),
    )
    print(f"ONNX conversion complete -> {out_dir}")


if __name__ == "__main__":
    main()
