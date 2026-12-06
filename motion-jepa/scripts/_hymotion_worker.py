#!/usr/bin/env python3
"""Isolated worker executed inside third_party/HY-Motion-1.0/.venv to batch-generate SMPL-H .npz clips."""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from hymotion.pipeline.body_model import construct_smpl_data_dict
from hymotion.utils.loaders import load_object


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompts-json", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--max-prompts", type=int, default=0)
    parser.add_argument("--num-seeds", type=int, default=1)
    parser.add_argument("--cfg-scale", type=float, default=5.0)
    parser.add_argument("--base-seed", type=int, default=42)
    parser.add_argument("--only-ids", default="", help="Comma-separated prompt IDs to generate")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    os.environ.setdefault("USE_HF_MODELS", "0")
    prompts = json.loads(Path(args.prompts_json).read_text(encoding="utf-8"))
    if args.only_ids.strip():
        wanted = {s.strip() for s in args.only_ids.split(",") if s.strip()}
        prompts = [p for p in prompts if p["id"] in wanted]
    if args.max_prompts > 0:
        prompts = prompts[: args.max_prompts]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Check if all target files already exist when --resume is set
    pending: list[tuple[dict, list[int]]] = []
    for item in prompts:
        seeds = [args.base_seed + k * 101 for k in range(args.num_seeds)]
        if args.resume:
            all_exist = all((out_dir / f"{item['id']}_{k:03d}.npz").exists() for k in range(len(seeds)))
            if all_exist:
                continue
        pending.append((item, seeds))

    if not pending:
        print(f"[hy-worker] All {len(prompts)} prompts already generated in {out_dir}.")
        return

    t0 = time.time()
    config_path = Path("ckpts/tencent/HY-Motion-1.0/config.yml")
    ckpt_name = "ckpts/tencent/HY-Motion-1.0/latest.ckpt"
    with config_path.open("r", encoding="utf-8") as f:
        config = yaml.load(f, Loader=yaml.FullLoader)

    pipeline = load_object(
        config["train_pipeline"],
        config["train_pipeline_args"],
        network_module=config["network_module"],
        network_module_args=config["network_module_args"],
    )
    pipeline.load_in_demo(ckpt_name, build_text_encoder=True, allow_empty_ckpt=False)
    pipeline.to(torch.device("cuda:0"))
    # Offload 24k-vertex internal body_model to CPU so GPU VRAM stays <= 20 GB
    pipeline.body_model.to("cpu")
    orig_fwd = pipeline.body_model.forward

    def _cpu_fwd(inp, _orig=orig_fwd):
        return _orig({k: (v.detach().cpu() if torch.is_tensor(v) else v) for k, v in inp.items()})

    pipeline.body_model.forward = _cpu_fwd

    print(
        f"[hy-worker] Loaded HY-Motion-1.0 (1.0B) directly in {time.time() - t0:.1f}s | "
        f"peak_vram={torch.cuda.max_memory_allocated() / 1024**3:.2f} GB | pending={len(pending)}"
    )

    for idx, (item, seeds) in enumerate(pending, 1):
        t_s = time.time()
        model_output = pipeline.generate(
            text=item["prompt"],
            seed_input=seeds,
            duration_slider=float(item.get("duration_sec", 3.2)),
            cfg_scale=float(args.cfg_scale),
            use_special_game_feat=False,
        )
        rot6d = model_output["rot6d"]
        transl = model_output["transl"]
        batch_size = int(rot6d.shape[0])

        meta_path = out_dir / f"{item['id']}_meta.json"
        meta_path.write_text(
            json.dumps(
                {
                    "text": item["prompt"],
                    "num_samples": batch_size,
                    "base_filename": item["id"],
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        for bb in range(batch_size):
            smpl_data = construct_smpl_data_dict(rot6d[bb].clone(), transl[bb].clone())
            npz_dict: dict[str, np.ndarray] = {
                "gender": np.array([smpl_data.get("gender", "neutral")], dtype=str)
            }
            for key in ("Rh", "trans", "poses", "betas"):
                if key in smpl_data:
                    val = smpl_data[key]
                    if isinstance(val, (list, tuple)):
                        val = np.array(val)
                    elif isinstance(val, torch.Tensor):
                        val = val.detach().cpu().numpy()
                    npz_dict[key] = val
            np.savez_compressed(out_dir / f"{item['id']}_{bb:03d}.npz", **npz_dict)

        print(
            f"[hy-worker] [{idx}/{len(pending)}] {item['id']} ({len(seeds)} seeds, "
            f"{item.get('duration_sec', 3.2):.1f}s) done in {time.time() - t_s:.2f}s"
        )


if __name__ == "__main__":
    main()
