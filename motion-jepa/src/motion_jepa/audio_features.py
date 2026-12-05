from __future__ import annotations

import wave
from pathlib import Path

import numpy as np


def _hz_to_mel(hz: np.ndarray | float) -> np.ndarray | float:
    return 2595.0 * np.log10(1.0 + np.asarray(hz, dtype=np.float32) / 700.0)


def _mel_to_hz(mel: np.ndarray | float) -> np.ndarray | float:
    return 700.0 * (10.0 ** (np.asarray(mel, dtype=np.float32) / 2595.0) - 1.0)


def _build_mel_filterbank(sr: int = 16000, n_fft: int = 512, n_mels: int = 12) -> np.ndarray:
    f_min = 80.0
    f_max = min(7600.0, 0.48 * sr)
    mels = np.linspace(_hz_to_mel(f_min), _hz_to_mel(f_max), n_mels + 2, dtype=np.float32)
    hz = _mel_to_hz(mels)
    bins = np.floor((n_fft + 1) * hz / float(sr)).astype(np.int32)
    n_freqs = n_fft // 2 + 1
    fb = np.zeros((n_mels, n_freqs), dtype=np.float32)
    for m in range(1, n_mels + 1):
        left = int(bins[m - 1])
        center = int(bins[m])
        right = int(bins[m + 1])
        if center <= left:
            center = left + 1
        if right <= center:
            right = center + 1
        for k in range(max(0, left), min(n_freqs, center)):
            fb[m - 1, k] = float(k - left) / float(center - left)
        for k in range(max(0, center), min(n_freqs, right)):
            fb[m - 1, k] = float(right - k) / float(right - center)
    return fb


_MEL_FB_16K = _build_mel_filterbank(sr=16000, n_fft=512, n_mels=12)
_HANN_512 = np.hanning(512).astype(np.float32)


def read_wav_mono_16k(wav_path: Path | str) -> np.ndarray:
    """Read a PCM WAV file as float32 mono waveform resampled to 16 kHz."""
    with wave.open(str(wav_path), "rb") as wf:
        n_ch = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        sr = wf.getframerate()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)

    if n_frames <= 0 or not raw:
        return np.zeros(0, dtype=np.float32)

    if sampwidth == 1:
        pcm = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif sampwidth == 2:
        pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sampwidth == 4:
        pcm = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"Unsupported WAV sampwidth: {sampwidth}")

    if n_ch > 1:
        pcm = pcm.reshape(-1, n_ch).mean(axis=1)

    if sr != 16000 and pcm.size > 1:
        new_len = max(1, int(round(pcm.size * 16000.0 / float(sr))))
        xp = np.linspace(0.0, 1.0, pcm.size, dtype=np.float64)
        x_new = np.linspace(0.0, 1.0, new_len, dtype=np.float64)
        pcm = np.interp(x_new, xp, pcm).astype(np.float32)
    return pcm.astype(np.float32)


def extract_audio_prosody_30fps(
    wav_path: Path | str,
    target_frames: int | None = None,
    fps: float = 30.0,
) -> np.ndarray:
    """Extract 16-d 30 FPS prosody features [T, 16] from a PCM WAV using pure NumPy."""
    pcm = read_wav_mono_16k(wav_path)
    sr = 16000
    n_fft = 512
    hop = float(sr) / float(fps)

    if pcm.size < 16:
        t_out = target_frames if target_frames is not None else 1
        return np.zeros((max(1, t_out), 16), dtype=np.float32)

    est_frames = max(1, int(np.ceil(pcm.size / hop)))
    n_frames = target_frames if target_frames is not None else est_frames
    if target_frames is not None and est_frames < target_frames:
        need_samples = int(np.ceil((target_frames - 1) * hop)) + n_fft
        if pcm.size < need_samples:
            pcm = np.pad(pcm, (0, need_samples - pcm.size))

    half_win = n_fft // 2
    padded = np.pad(pcm, (half_win, half_win))
    starts = np.round(np.arange(n_frames, dtype=np.float64) * hop).astype(np.int64)
    starts = np.clip(starts, 0, max(0, padded.size - n_fft))

    idx = starts[:, None] + np.arange(n_fft, dtype=np.int64)[None, :]
    frames = padded[idx] * _HANN_512[None, :]

    spec = np.fft.rfft(frames, axis=-1)
    mag = np.abs(spec).astype(np.float32)
    power = mag * mag

    mel = np.log1p(power @ _MEL_FB_16K.T)  # [T, 12]
    rms = np.sqrt(np.mean(frames * frames, axis=-1) + 1e-10)
    rms_db = 20.0 * np.log10(rms + 1e-8)
    log_rms = np.log1p(rms * 50.0)[:, None]

    diff = np.zeros_like(mag)
    diff[1:] = np.maximum(0.0, mag[1:] - mag[:-1])
    flux = np.log1p(diff.mean(axis=-1))[:, None]

    freqs = np.linspace(0.0, 1.0, mag.shape[1], dtype=np.float32)[None, :]
    centroid = (np.sum(mag * freqs, axis=-1) / (np.sum(mag, axis=-1) + 1e-8))[:, None]

    vad = (1.0 / (1.0 + np.exp(-np.clip((rms_db + 42.0) / 6.0, -20.0, 20.0))))[:, None].astype(np.float32)

    feats = np.concatenate([mel, log_rms, flux, centroid, vad], axis=-1).astype(np.float32)

    active = vad[:, 0] > 0.25
    if np.any(active):
        mu = feats[active, :15].mean(axis=0, keepdims=True)
        sd = np.maximum(feats[active, :15].std(axis=0, keepdims=True), 0.15)
        feats[:, :15] = np.clip((feats[:, :15] - mu) / sd, -4.0, 4.0)
        feats[~active, :15] *= 0.25
    else:
        feats[:, :15] = 0.0
    return feats.astype(np.float32)
