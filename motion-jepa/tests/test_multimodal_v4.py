from __future__ import annotations

import wave
from pathlib import Path

import numpy as np
import torch

from motion_jepa.audio_features import extract_audio_prosody_30fps
from motion_jepa.multimodal_v4 import MultimodalMotionJEPA, MultimodalMotionJEPAConfig


def _write_test_wav(path: Path, sr: int = 16000, sec: float = 1.2) -> None:
    t = np.linspace(0.0, sec, int(sr * sec), endpoint=False, dtype=np.float32)
    sig = np.zeros_like(t)
    # First 0.4s silent, middle 0.5s speech-like modulated tone, last 0.3s silent
    mask = (t >= 0.4) & (t <= 0.9)
    sig[mask] = 0.35 * np.sin(2.0 * np.pi * 220.0 * t[mask]) + 0.15 * np.sin(2.0 * np.pi * 660.0 * t[mask])
    pcm16 = np.clip(sig * 32767.0, -32768, 32767).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm16.tobytes())


def test_audio_prosody_30fps_shape_and_vad(tmp_path: Path) -> None:
    wav_path = tmp_path / "speech.wav"
    _write_test_wav(wav_path, sr=16000, sec=1.2)
    feat = extract_audio_prosody_30fps(wav_path, target_frames=36, fps=30.0)
    assert feat.shape == (36, 16)
    assert np.isfinite(feat).all()
    # Active middle frames (around frame 15..24) must have higher VAD than silent start (0..6)
    assert float(feat[15:24, 15].mean()) > float(feat[0:6, 15].mean()) + 0.3


def test_multimodal_v4_stage1_and_stage2_forward_backward() -> None:
    cfg = MultimodalMotionJEPAConfig(d_model=64, n_heads=4, enc_layers=1, flow_layers=2, dec_layers=1)
    model = MultimodalMotionJEPA(cfg)

    b = 4
    b_full = torch.randn(b, 48, 272)
    f_full = torch.rand(b, 48, 18)
    f_mask = torch.tensor([1.0, 0.0, 1.0, 0.0])

    z_ctx, z_fut_tgt, p_body, p_fc, p_bs, p_gz = model.forward_stage1(b_full, f_full, f_mask)
    assert z_ctx.shape == (b, 8, 64)
    assert z_fut_tgt.shape == (b, 16, 64)
    assert p_body.shape == (b, 32, 272)
    assert p_fc.shape == (b, 32, 4)
    assert p_bs.shape == (b, 32, 16) and float(p_bs.min()) >= 0.0 and float(p_bs.max()) <= 1.0
    assert p_gz.shape == (b, 32, 2)

    out2 = model.forward_stage2(
        x_body_ctx=b_full[:, :16],
        x_face_ctx=f_full[:, :16],
        x_body_fut=b_full[:, 16:],
        x_face_fut=f_full[:, 16:],
        face_mask=f_mask,
        audio_fut=torch.randn(b, 32, 16),
        audio_mask=torch.tensor([1.0, 0.0, 1.0, 0.0]),
        text_emb=torch.randn(b, 384),
        emotion_id=torch.tensor([0, 1, 2, 3]),
        spatial_goal=torch.zeros(b, 3),
        mod_drop=True,
    )
    loss = out2["flow_loss"] + 0.1 * out2["audio_align_loss"]
    loss.backward()
    assert torch.isfinite(loss)
