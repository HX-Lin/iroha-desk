from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

from .model import NanoMotionJEPA, NanoMotionJEPAConfig
from .train import export_inference_onnx


def benchmark_onnx(onnx_path: Path, cfg: NanoMotionJEPAConfig | None = None, iters: int = 40) -> float:
    c = cfg or NanoMotionJEPAConfig()
    n_fut_tok = c.fut_frames // c.patch_size
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    feeds = {
        "x_ctx": np.random.randn(1, c.ctx_frames, c.in_dim).astype(np.float32),
        "text_emb": np.random.randn(1, c.text_dim).astype(np.float32),
        "spatial_goal": np.zeros((1, c.goal_dim), dtype=np.float32),
        "noise": np.random.randn(1, n_fut_tok, c.d_model).astype(np.float32),
    }
    for _ in range(5):
        sess.run(None, feeds)
    t0 = time.perf_counter()
    for _ in range(iters):
        out = sess.run(None, feeds)
    dt_ms = (time.perf_counter() - t0) * 1000.0 / iters
    assert out[0].shape == (1, c.fut_frames, c.in_dim)
    assert out[1].shape == (1, c.fut_frames, 4)
    return round(dt_ms, 2)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    state = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    cfg = NanoMotionJEPAConfig(**state["cfg"])
    model = NanoMotionJEPA(cfg)
    model.load_state_dict(state["model"])
    export_inference_onnx(model, args.out)
    lat_ms = benchmark_onnx(args.out, cfg)
    print(f"Exported {args.out} ({args.out.stat().st_size / 1e6:.2f} MB), CPU 4-step latency={lat_ms} ms")


if __name__ == "__main__":
    main()
