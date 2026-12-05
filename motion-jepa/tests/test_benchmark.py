from __future__ import annotations

import numpy as np

from motion_jepa.benchmark import analyze_clip_kinematics, raw_272_to_clip, score_model


def _make_smooth_clip(n_frames: int = 64) -> dict:
    raw = np.zeros((n_frames, 272), dtype=np.float32)
    t = np.linspace(0.0, 2.0 * np.pi, n_frames, dtype=np.float32)
    # Smooth cosine arm swing on joint 17
    for j in range(22):
        ang = 0.25 * np.sin(t) if j in (16, 17, 18, 19) else np.zeros_like(t)
        c, s = np.cos(ang), np.sin(ang)
        raw[:, 140 + j * 6 + 0] = 1.0
        raw[:, 140 + j * 6 + 4] = c
        raw[:, 140 + j * 6 + 5] = -s
    raw[:, 9] = 0.9
    return raw_272_to_clip(raw, intent="smooth_test")


def test_smooth_clip_passes_anti_jitter() -> None:
    clip = _make_smooth_clip(64)
    m = analyze_clip_kinematics(clip)
    assert m["odd_even_ratio"] < 1.15
    assert m["sign_flip_rate"] < 0.25
    assert m["ang_jerk_deg"] < 0.35
    m["seed_diversity_deg"] = 2.0
    m["intent_separability_deg"] = 5.0
    m["gen_latency_ms"] = 40.0
    sc = score_model(m)
    assert sc["gates"]["anti_jitter"] is True
    assert sc["gates"]["odd_even_ringing"] is True
    assert sc["gates"]["anti_freeze"] is True
    assert sc["overall_score"] >= 80.0


def test_checkerboard_twitch_clip_fails_gates() -> None:
    raw = np.zeros((64, 272), dtype=np.float32)
    for j in range(22):
        # Realistic uneven 15Hz checkerboard + random-amplitude twitching
        ang = np.array(
            [0.09 * np.sin(1.7 * i) + (0.10 if (i % 2 == 0) else -0.04) for i in range(64)],
            dtype=np.float32,
        )
        c, s = np.cos(ang), np.sin(ang)
        raw[:, 140 + j * 6 + 0] = 1.0
        raw[:, 140 + j * 6 + 4] = c
        raw[:, 140 + j * 6 + 5] = -s
    raw[:, 9] = 0.9
    m = analyze_clip_kinematics(raw_272_to_clip(raw, intent="twitch"))
    assert m["ang_jerk_deg"] > 1.0
    sc = score_model(m)
    assert sc["gates"]["anti_jitter"] is False


def test_frozen_clip_fails_anti_freeze() -> None:
    raw = np.zeros((64, 272), dtype=np.float32)
    for j in range(22):
        raw[:, 140 + j * 6 + 0] = 1.0
        raw[:, 140 + j * 6 + 4] = 1.0
    raw[:, 9] = 0.9
    m = analyze_clip_kinematics(raw_272_to_clip(raw, intent="frozen"))
    assert m["upper_body_rom_deg"] < 0.5
    sc = score_model(m)
    assert sc["gates"]["anti_freeze"] is False
