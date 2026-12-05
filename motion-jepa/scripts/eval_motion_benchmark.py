#!/usr/bin/env python3
"""Run standardized 6-dimensional Motion-JEPA benchmark across GT, V3, V4, and custom runtimes."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DAEMON_SRC = ROOT.parent / "daemon" / "src"
if str(DAEMON_SRC) not in sys.path:
    sys.path.insert(0, str(DAEMON_SRC))

from iroha_daemon.motion import MotionEngine  # noqa: E402
from motion_jepa.benchmark import (  # noqa: E402
    analyze_clip_kinematics,
    audio_energy_motion_corr,
    raw_272_to_clip,
    score_model,
    trajectory_distance_deg,
)

BENCH_INTENTS = ("nod", "happy", "wave", "stroll", "squat", "dance_groove", "thinking")
SEP_INTENTS = ("nod", "happy", "wave", "squat", "dance_groove")
SEEDS = (42, 1337)


def _mean_dicts(dicts: list[dict[str, float]]) -> dict[str, float]:
    keys = sorted({k for d in dicts for k in d})
    return {k: round(float(np.mean([d[k] for d in dicts if k in d])), 4) for k in keys}


def evaluate_gt_beat2(mm_dir: Path, n_frames: int = 64) -> dict[str, Any]:
    val_manifest = json.loads((mm_dir / "manifest_val.json").read_text(encoding="utf-8"))
    beat2_val = [e for e in val_manifest if e.get("has_audio") and e.get("has_face")]
    wav_dir = ROOT / "data" / "beat2_female" / "wave16k"

    clip_metrics: list[dict[str, float]] = []
    corrs: list[float] = []
    clips: list[dict[str, Any]] = []
    for entry in beat2_val:
        raw = np.load((mm_dir / entry["motion_path"]).resolve()).astype(np.float32)[:n_frames]
        face = np.load(mm_dir / entry["face_path"]).astype(np.float32)[:n_frames]
        if raw.shape[0] < 16:
            continue
        clip = raw_272_to_clip(raw, face, intent=entry["id"], fps=24.0)
        clips.append(clip)
        clip_metrics.append(analyze_clip_kinematics(clip))
        stem = entry["id"].removeprefix("beat2_")
        wav_path = wav_dir / f"{stem}.wav"
        if wav_path.is_file():
            corrs.append(audio_energy_motion_corr(clip, wav_path))

    agg = _mean_dicts(clip_metrics)
    pair_dists = [
        trajectory_distance_deg(clips[i], clips[j])
        for i in range(len(clips))
        for j in range(i + 1, len(clips))
    ]
    agg["seed_diversity_deg"] = 1.0  # N/A for GT; keep neutral baseline
    agg["intent_separability_deg"] = round(float(np.mean(pair_dists)) if pair_dists else 0.0, 4)
    agg["audio_delta_deg"] = 1.5
    agg["audio_energy_corr"] = round(float(np.mean(corrs)) if corrs else 0.0, 4)
    agg["gen_latency_ms"] = 0.0
    return {"name": "GT_BEAT2", "metrics": agg, "scorecard": score_model(agg)}


def evaluate_runtime(name: str, runtime_dir: Path, mm_dir: Path, n_frames: int = 64) -> dict[str, Any]:
    eng = MotionEngine(runtime_dir)
    if not eng.is_available:
        raise FileNotFoundError(f"Runtime bundle missing in {runtime_dir}")

    # Warmup once so ORT session load is excluded from per-generation latency
    _ = eng._generate_sync("nod", n_frames, 42)

    clip_metrics: list[dict[str, float]] = []
    latencies: list[float] = []
    by_intent_seed: dict[tuple[str, int], dict[str, Any]] = {}

    for intent in BENCH_INTENTS:
        emo = intent if intent in ("happy", "alert", "thinking") else "neutral"
        for seed in SEEDS:
            t0 = time.perf_counter()
            clip = eng._generate_sync(intent, n_frames, seed, emotion=emo)
            latencies.append((time.perf_counter() - t0) * 1000.0)
            assert clip is not None
            by_intent_seed[(intent, seed)] = clip
            clip_metrics.append(analyze_clip_kinematics(clip))

    seed_divs = [
        trajectory_distance_deg(by_intent_seed[(it, SEEDS[0])], by_intent_seed[(it, SEEDS[1])])
        for it in BENCH_INTENTS
    ]
    sep_dists = [
        trajectory_distance_deg(by_intent_seed[(SEP_INTENTS[i], SEEDS[0])], by_intent_seed[(SEP_INTENTS[j], SEEDS[0])])
        for i in range(len(SEP_INTENTS))
        for j in range(i + 1, len(SEP_INTENTS))
    ]

    wav_dir = ROOT / "data" / "beat2_female" / "wave16k"
    val_manifest = json.loads((mm_dir / "manifest_val.json").read_text(encoding="utf-8"))
    beat2_wavs = [
        wav_dir / f"{e['id'].removeprefix('beat2_')}.wav"
        for e in val_manifest
        if e.get("has_audio") and (wav_dir / f"{e['id'].removeprefix('beat2_')}.wav").is_file()
    ][:4]

    audio_deltas: list[float] = []
    audio_corrs: list[float] = []
    if eng.model_version == "v4_multimodal" and beat2_wavs:
        silent_ref = by_intent_seed[("nod", 42)]
        for wp in beat2_wavs:
            aud_clip = eng._generate_sync("nod", n_frames, 42, emotion="happy", audio_path=str(wp))
            if aud_clip is not None:
                audio_deltas.append(trajectory_distance_deg(aud_clip, silent_ref))
                audio_corrs.append(audio_energy_motion_corr(aud_clip, wp))
                clip_metrics.append(analyze_clip_kinematics(aud_clip))

    agg = _mean_dicts(clip_metrics)
    agg["seed_diversity_deg"] = round(float(np.mean(seed_divs)), 4)
    agg["intent_separability_deg"] = round(float(np.mean(sep_dists)), 4)
    agg["audio_delta_deg"] = round(float(np.mean(audio_deltas)) if audio_deltas else 0.0, 4)
    agg["audio_energy_corr"] = round(float(np.mean(audio_corrs)) if audio_corrs else 0.0, 4)
    agg["gen_latency_ms"] = round(float(np.mean(latencies)), 2)

    return {
        "name": name,
        "model_version": eng.model_version,
        "metrics": agg,
        "scorecard": score_model(agg),
    }


def format_markdown_report(results: list[dict[str, Any]]) -> str:
    lines = [
        "# Motion-JEPA 六维评测成绩单（Benchmark Scorecard）",
        "",
        "| 模型 | 总分 | 平滑抗抽搐(30%) | 接缝连续(15%) | 解剖物理(20%) | 动态活力(15%) | 多模态对齐(15%) | 运行预算(5%) | 门禁 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in results:
        sc = r["scorecard"]
        d = sc["dimensions"]
        gate_str = "PASS" if sc["all_gates_passed"] else "FAIL"
        lines.append(
            f"| {r['name']} | **{sc['overall_score']}** | {d['smoothness_30']} | {d['continuity_15']} | "
            f"{d['anatomy_20']} | {d['expressiveness_15']} | {d['alignment_15']} | {d['runtime_5']} | {gate_str} |"
        )

    lines.extend(
        [
            "",
            "## 关键运动学与多模态原始指标",
            "",
            "| 模型 | `ang_vel` (°/f) | `ang_jerk` (°/f³) | `flip_rate` | `odd/even` | `seam/int` | `upper_ROM` (°) | `face_jerk` | `audio_corr` | CPU 延迟 (ms) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for r in results:
        m = r["metrics"]
        lines.append(
            f"| {r['name']} | {m.get('ang_vel_deg', 0):.2f} | {m.get('ang_jerk_deg', 0):.2f} | "
            f"{m.get('sign_flip_rate', 0):.3f} | {m.get('odd_even_ratio', 0):.2f}x | "
            f"{m.get('seam_interior_ratio', 0):.2f}x | {m.get('upper_body_rom_deg', 0):.1f}° | "
            f"{m.get('face_jerk', 0):.4f} | {m.get('audio_energy_corr', 0):.3f} | {m.get('gen_latency_ms', 0):.1f} |"
        )

    lines.extend(["", "## 门禁明细（FAIL 项即为当前首要修复目标）", ""])
    for r in results:
        bad = [k for k, ok in r["scorecard"]["gates"].items() if not ok]
        lines.append(f"- **{r['name']}**: {'全部通过' if not bad else '未通过 -> ' + ', '.join(bad)}")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--runtime-dir",
        action="append",
        default=[],
        help="Extra runtime in form name=/path/to/runtime",
    )
    args = parser.parse_args()

    mm_dir = ROOT / "data" / "multimodal_v4"
    results: list[dict[str, Any]] = [evaluate_gt_beat2(mm_dir)]

    v3_dir = ROOT / "outputs" / "v3_graceful" / "runtime"
    if (v3_dir / "motion_jepa_joint.onnx").exists():
        results.append(evaluate_runtime("V3_graceful", v3_dir, mm_dir))

    v4_dir = ROOT / "outputs" / "v4_multimodal" / "runtime"
    if (v4_dir / "motion_jepa_v4.onnx").exists():
        results.append(evaluate_runtime("V4_multimodal", v4_dir, mm_dir))

    for spec in args.runtime_dir:
        if "=" in spec:
            name, path = spec.split("=", 1)
            results.append(evaluate_runtime(name.strip(), Path(path.strip()), mm_dir))

    md = format_markdown_report(results)
    print(md)

    out_json = ROOT / "outputs" / "benchmark_report.json"
    out_md = ROOT / "outputs" / "benchmark_report.md"
    out_json.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    out_md.write_text(md, encoding="utf-8")
    print(f"[benchmark] Saved -> {out_md} & {out_json}")


if __name__ == "__main__":
    main()
