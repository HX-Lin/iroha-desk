from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from motion_jepa.latent_probe import compute_spectrum_stats, linear_cka, paired_cosine_sim, run_latent_probe

ROOT = Path(__file__).resolve().parents[1]


def test_linear_cka_and_cosine_properties() -> None:
    rng = np.random.default_rng(7)
    x = rng.normal(size=(32, 64))
    assert linear_cka(x, x) == pytest.approx(1.0, abs=1e-5)
    assert paired_cosine_sim(x, x) == pytest.approx(1.0, abs=1e-5)

    # Orthogonal rotation preserves CKA
    q, _ = np.linalg.qr(rng.normal(size=(64, 64)))
    assert linear_cka(x, x @ q) == pytest.approx(1.0, abs=1e-4)

    spec = compute_spectrum_stats(x)
    assert 1.0 <= spec["erank"] <= 32.0
    assert spec["singular_values"][0] == pytest.approx(1.0, abs=1e-5)


def test_run_latent_probe_v5_real_checkpoint() -> None:
    ckpt = ROOT / "outputs" / "v5_closed_loop" / "checkpoints" / "best.pt"
    if not ckpt.exists():
        pytest.skip("v5_closed_loop checkpoint not present")
    res = run_latent_probe(ckpt, ROOT / "data", version="v5", max_obs_samples=16, max_audio_samples=16, device_str="cpu")
    assert res["version"] == "v5"
    assert len(res["modalities"]) == 7
    assert len(res["alignment"]["cka_matrix"]) == 7
    assert "obs_keytar" in res["attention"]
    assert "audio_speech" in res["attention"]
    layer_mat = np.array(res["attention"]["obs_keytar"]["layer_x_kv"], dtype=np.float64)
    assert layer_mat.shape == (6, 7)
    assert np.allclose(layer_mat.sum(axis=-1), 1.0, atol=1e-3)
    for pt in res["projection_pca"]["points"]:
        assert math.isfinite(pt["x"]) and math.isfinite(pt["y"])
