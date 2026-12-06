from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from generate_hymotion_dataset import (  # noqa: E402
    check_motion_272_quality,
    load_iroha_glb_smpl22_offsets,
    npz_to_motion_272,
)


def test_npz_to_motion_272_and_quality_gate(tmp_path: Path) -> None:
    t_len = 48
    poses = np.zeros((t_len, 156), dtype=np.float32)
    t = np.linspace(0.0, 2.0 * np.pi, t_len, dtype=np.float32)
    # Gentle smooth right upper arm + elbow wave (joints 17 and 19)
    poses[:, 17 * 3 + 2] = 0.45 * np.sin(t * 0.5)
    poses[:, 19 * 3 + 1] = 0.35 * np.sin(t)
    trans = np.zeros((t_len, 3), dtype=np.float32)
    trans[:, 1] = 0.95

    npz_p = tmp_path / "sample.npz"
    np.savez_compressed(npz_p, poses=poses, trans=trans, Rh=poses[:, :3])

    mean_272 = np.zeros(272, dtype=np.float32)
    mean_272[8 + 1] = 0.95
    arr = npz_to_motion_272(npz_p, mean_272)
    assert arr.shape == (t_len, 272)
    assert np.isfinite(arr).all()
    ok, reason = check_motion_272_quality(arr)
    assert ok, f"Expected valid clip, got {reason}"

    # Frozen clip must be rejected
    frozen = np.repeat(arr[:1], t_len, axis=0)
    ok_f, reason_f = check_motion_272_quality(frozen)
    assert not ok_f and reason_f.startswith("frozen_clip")

    # NaN clip must be rejected
    bad = arr.copy()
    bad[5, 10] = np.nan
    ok_n, reason_n = check_motion_272_quality(bad)
    assert not ok_n and reason_n == "non_finite"


def test_iroha_glb_skeleton_offsets_and_retarget(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    glb_path = root.parent / "avatar-godot" / "assets" / "models" / "iroha_pbr.glb"
    assert glb_path.is_file(), f"Missing {glb_path}"

    mean_path = root / "data" / "graceful_v3" / "mean_std" / "Mean.npy"
    mean_272 = np.load(mean_path).astype(np.float32)

    offsets, trans_scale = load_iroha_glb_smpl22_offsets(glb_path, mean_272)
    assert offsets.shape == (22, 3)
    assert np.isfinite(offsets).all()
    assert 0.70 <= trans_scale <= 1.30
    # Left vs Right UpperArm (joints 16, 17) should be symmetric in X
    assert np.isclose(offsets[16, 0], -offsets[17, 0], atol=1e-4)

    t_len = 48
    poses = np.zeros((t_len, 156), dtype=np.float32)
    t = np.linspace(0.0, 2.0 * np.pi, t_len, dtype=np.float32)
    poses[:, 17 * 3 + 2] = 0.40 * np.sin(t * 0.5)
    poses[:, 19 * 3 + 1] = 0.30 * np.sin(t)
    trans = np.zeros((t_len, 3), dtype=np.float32)
    trans[:, 1] = 0.90

    npz_p = tmp_path / "iroha_sample.npz"
    np.savez_compressed(npz_p, poses=poses, trans=trans, Rh=poses[:, :3])

    arr = npz_to_motion_272(npz_p, mean_272, skeleton_offsets=offsets, trans_scale=trans_scale)
    assert arr.shape == (t_len, 272)
    ok, reason = check_motion_272_quality(arr)
    assert ok, f"Expected valid Iroha-retargeted clip, got {reason}"
