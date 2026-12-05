from __future__ import annotations

import asyncio
import struct
import time
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnxruntime as ort

SMPL22_TO_VRM_BONES: tuple[str, ...] = (
    "Hips",
    "LeftUpperLeg",
    "RightUpperLeg",
    "Spine",
    "LeftLowerLeg",
    "RightLowerLeg",
    "Chest",
    "LeftFoot",
    "RightFoot",
    "UpperChest",
    "LeftToes",
    "RightToes",
    "Neck",
    "LeftShoulder",
    "RightShoulder",
    "Head",
    "LeftUpperArm",
    "RightUpperArm",
    "LeftLowerArm",
    "RightLowerArm",
    "LeftHand",
    "RightHand",
)

VROID_FACE_16_NAMES: tuple[str, ...] = (
    "Fcl_EYE_Close_L",
    "Fcl_EYE_Close_R",
    "Fcl_EYE_Joy_L",
    "Fcl_EYE_Joy_R",
    "Fcl_EYE_Surprised",
    "Fcl_EYE_Angry",
    "Fcl_EYE_Sorrow",
    "Fcl_BRW_Joy",
    "Fcl_BRW_Surprised",
    "Fcl_BRW_Angry",
    "Fcl_BRW_Sorrow",
    "Fcl_BRW_Fun",
    "Fcl_MTH_Up",
    "Fcl_MTH_Down",
    "Fcl_MTH_Fun",
    "Fcl_MTH_Surprised",
)

EMOTION_TO_ID: dict[str, int] = {
    "neutral": 0,
    "happy": 1,
    "alert": 2,
    "thinking": 3,
}


def _build_mel_fb_16k(n_fft: int = 512, n_mels: int = 12) -> np.ndarray:
    def _hz_to_mel(hz: np.ndarray | float) -> np.ndarray | float:
        return 2595.0 * np.log10(1.0 + np.asarray(hz, dtype=np.float32) / 700.0)

    def _mel_to_hz(mel: np.ndarray | float) -> np.ndarray | float:
        return 700.0 * (10.0 ** (np.asarray(mel, dtype=np.float32) / 2595.0) - 1.0)

    mels = np.linspace(_hz_to_mel(80.0), _hz_to_mel(7600.0), n_mels + 2, dtype=np.float32)
    bins = np.floor((n_fft + 1) * _mel_to_hz(mels) / 16000.0).astype(np.int32)
    n_freqs = n_fft // 2 + 1
    fb = np.zeros((n_mels, n_freqs), dtype=np.float32)
    for m in range(1, n_mels + 1):
        left, center, right = int(bins[m - 1]), int(bins[m]), int(bins[m + 1])
        center = max(center, left + 1)
        right = max(right, center + 1)
        for k in range(max(0, left), min(n_freqs, center)):
            fb[m - 1, k] = float(k - left) / float(center - left)
        for k in range(max(0, center), min(n_freqs, right)):
            fb[m - 1, k] = float(right - k) / float(right - center)
    return fb


_MEL_FB_16K = _build_mel_fb_16k()
_HANN_512 = np.hanning(512).astype(np.float32)


def extract_audio_prosody_30fps(
    wav_path: Path | str,
    target_frames: int | None = None,
    fps: float = 30.0,
) -> np.ndarray:
    """Extract 16-d 30 FPS prosody features [T, 16] from a PCM WAV using pure NumPy."""
    with wave.open(str(wav_path), "rb") as wf:
        n_ch = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        sr = wf.getframerate()
        n_frames_wav = wf.getnframes()
        raw = wf.readframes(n_frames_wav)

    if n_frames_wav <= 0 or not raw:
        t_out = target_frames if target_frames is not None else 1
        return np.zeros((max(1, t_out), 16), dtype=np.float32)

    if sampwidth == 1:
        pcm = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif sampwidth == 2:
        pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sampwidth == 4:
        pcm = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        t_out = target_frames if target_frames is not None else 1
        return np.zeros((max(1, t_out), 16), dtype=np.float32)

    if n_ch > 1:
        pcm = pcm.reshape(-1, n_ch).mean(axis=1)
    if sr != 16000 and pcm.size > 1:
        new_len = max(1, int(round(pcm.size * 16000.0 / float(sr))))
        xp = np.linspace(0.0, 1.0, pcm.size, dtype=np.float64)
        pcm = np.interp(np.linspace(0.0, 1.0, new_len, dtype=np.float64), xp, pcm).astype(np.float32)

    n_fft = 512
    hop = 16000.0 / float(fps)
    est_frames = max(1, int(np.ceil(pcm.size / hop)))
    n_frames = target_frames if target_frames is not None else est_frames
    if target_frames is not None and est_frames < target_frames:
        need = int(np.ceil((target_frames - 1) * hop)) + n_fft
        if pcm.size < need:
            pcm = np.pad(pcm, (0, need - pcm.size))

    padded = np.pad(pcm, (n_fft // 2, n_fft // 2))
    starts = np.clip(np.round(np.arange(n_frames, dtype=np.float64) * hop).astype(np.int64), 0, max(0, padded.size - n_fft))
    frames = padded[starts[:, None] + np.arange(n_fft, dtype=np.int64)[None, :]] * _HANN_512[None, :]
    mag = np.abs(np.fft.rfft(frames, axis=-1)).astype(np.float32)

    mel = np.log1p((mag * mag) @ _MEL_FB_16K.T)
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


def _rot6d_to_matrix_np(rot6d: np.ndarray) -> np.ndarray:
    a1 = rot6d[..., 0:3]
    a2 = rot6d[..., 3:6]
    b1 = a1 / (np.linalg.norm(a1, axis=-1, keepdims=True) + 1e-8)
    proj = np.sum(b1 * a2, axis=-1, keepdims=True) * b1
    b2 = a2 - proj
    b2 = b2 / (np.linalg.norm(b2, axis=-1, keepdims=True) + 1e-8)
    b3 = np.cross(b1, b2, axis=-1)
    return np.stack((b1, b2, b3), axis=-2)


def _matrix_to_quat_xyzw(mat: np.ndarray) -> np.ndarray:
    m = np.asarray(mat, dtype=np.float64)
    shape = m.shape[:-2]
    m = m.reshape(-1, 3, 3)
    quats = np.empty((m.shape[0], 4), dtype=np.float32)
    for i in range(m.shape[0]):
        r = m[i]
        tr = r[0, 0] + r[1, 1] + r[2, 2]
        if tr > 0.0:
            s = np.sqrt(tr + 1.0) * 2.0
            w = 0.25 * s
            x = (r[2, 1] - r[1, 2]) / s
            y = (r[0, 2] - r[2, 0]) / s
            z = (r[1, 0] - r[0, 1]) / s
        elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
            s = np.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2]) * 2.0
            w = (r[2, 1] - r[1, 2]) / s
            x = 0.25 * s
            y = (r[0, 1] + r[1, 0]) / s
            z = (r[0, 2] + r[2, 0]) / s
        elif r[1, 1] > r[2, 2]:
            s = np.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2]) * 2.0
            w = (r[0, 2] - r[2, 0]) / s
            x = (r[0, 1] + r[1, 0]) / s
            y = 0.25 * s
            z = (r[1, 2] + r[2, 1]) / s
        else:
            s = np.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1]) * 2.0
            w = (r[1, 0] - r[0, 1]) / s
            x = (r[0, 2] + r[2, 0]) / s
            y = (r[1, 2] + r[2, 1]) / s
            z = 0.25 * s
        q = np.array([x, y, z, w], dtype=np.float64)
        q /= np.linalg.norm(q) + 1e-12
        quats[i] = q.astype(np.float32)
    return quats.reshape(*shape, 4)


def _apply_biomechanical_constraints(
    raw: np.ndarray,
    fc: np.ndarray,
    root_speed_scale: float = 0.42,
    max_root_speed: float = 0.014,
    yaw_scale: float = 0.70,
    max_yaw_deg: float = 2.2,
) -> np.ndarray:
    out = raw.copy()
    out[:, 0:2] *= root_speed_scale
    spd = np.linalg.norm(out[:, 0:2], axis=-1, keepdims=True)
    scale = np.minimum(1.0, max_root_speed / np.maximum(spd, 1e-6))
    out[:, 0:2] *= scale
    both_planted = (fc[:, 0] > 0.65) & (fc[:, 2] > 0.65)
    out[both_planted, 0:2] *= 0.20

    out[:, 9] = np.clip(out[:, 9], 0.55, 1.04)

    t_len = out.shape[0]
    mats = _rot6d_to_matrix_np(out[:, 140:272].reshape(t_len, 22, 6))
    for j_idx, max_deg in ((0, 8.0), (3, 8.0), (6, 6.0), (9, 4.0)):
        max_rad = np.deg2rad(max_deg)
        r_j = mats[:, j_idx]
        pitch = np.arctan2(r_j[:, 2, 1], r_j[:, 1, 1])
        over_p = pitch > max_rad
        if np.any(over_p):
            ang = -(pitch[over_p] - max_rad)
            c, s = np.cos(ang), np.sin(ang)
            rx = np.zeros((ang.shape[0], 3, 3), dtype=np.float32)
            rx[:, 0, 0] = 1.0
            rx[:, 1, 1] = c
            rx[:, 1, 2] = -s
            rx[:, 2, 1] = s
            rx[:, 2, 2] = c
            mats[over_p, j_idx] = rx @ r_j[over_p]

    out[:, 140:272] = mats[:, :, :2, :].reshape(t_len, 132)

    if t_len >= 3:
        rot = out[:, 140:272].copy()
        out[1:-1, 140:272] = 0.08 * rot[:-2] + 0.84 * rot[1:-1] + 0.08 * rot[2:]
        hy = out[:, 9].copy()
        out[1:-1, 9] = 0.08 * hy[:-2] + 0.84 * hy[1:-1] + 0.08 * hy[2:]

    # Strict 1-DOF knee hinge + narrow-stance feminine hip alignment
    mats = _rot6d_to_matrix_np(out[:, 140:272].reshape(t_len, 22, 6))
    rx_min, rx_max = float(np.deg2rad(-8.0)), float(np.deg2rad(145.0))
    for j_knee in (4, 5):
        r_k = mats[:, j_knee]
        rx = np.clip(np.arctan2(r_k[:, 2, 1], r_k[:, 1, 1]), rx_min, rx_max)
        c_k, s_k = np.cos(rx), np.sin(rx)
        r_pure = np.zeros((t_len, 3, 3), dtype=np.float32)
        r_pure[:, 0, 0] = 1.0
        r_pure[:, 1, 1] = c_k
        r_pure[:, 1, 2] = -s_k
        r_pure[:, 2, 1] = s_k
        r_pure[:, 2, 2] = c_k
        mats[:, j_knee] = r_pure

    upright = out[:, 9] > 0.74
    max_sin = np.where(upright, float(np.sin(np.deg2rad(4.5))), float(np.sin(np.deg2rad(11.0)))).astype(np.float32)
    min_in_x = -float(np.sin(np.deg2rad(3.5)))
    for j_hip, sign_out in ((1, 1.0), (2, -1.0)):
        r_h = mats[:, j_hip]
        d = -r_h[:, :, 1]
        out_x = d[:, 0] * sign_out
        over_s = (out_x > max_sin) | (out_x < min_in_x)
        if np.any(over_s):
            d_o = d[over_s]
            tgt_ox = np.clip(out_x[over_s], min_in_x, max_sin[over_s])
            d_t = d_o.copy()
            d_t[:, 0] = sign_out * tgt_ox
            yz_scale_target = np.sqrt(np.maximum(1.0 - tgt_ox * tgt_ox, 1e-6))[:, None]
            yz_norm = np.maximum(np.linalg.norm(d_o[:, 1:3], axis=-1, keepdims=True), 1e-6)
            d_t[:, 1:3] = d_o[:, 1:3] * (yz_scale_target / yz_norm)
            v = np.cross(d_o, d_t)
            c_dot = np.sum(d_o * d_t, axis=-1)
            valid = (1.0 + c_dot) > 1e-5
            if np.any(valid):
                idx_v = np.flatnonzero(over_s)[valid]
                vv = v[valid]
                cc = c_dot[valid][:, None, None]
                k_mat = np.zeros((vv.shape[0], 3, 3), dtype=np.float32)
                k_mat[:, 0, 1] = -vv[:, 2]
                k_mat[:, 0, 2] = vv[:, 1]
                k_mat[:, 1, 0] = vv[:, 2]
                k_mat[:, 1, 2] = -vv[:, 0]
                k_mat[:, 2, 0] = -vv[:, 1]
                k_mat[:, 2, 1] = vv[:, 0]
                eye = np.broadcast_to(np.eye(3, dtype=np.float32), k_mat.shape)
                r_corr = eye + k_mat + (k_mat @ k_mat) / (1.0 + cc)
                mats[idx_v, j_hip] = r_corr @ mats[idx_v, j_hip]

    for j_arm, sign_out in ((16, 1.0), (17, -1.0)):
        r_a = mats[:, j_arm]
        u = sign_out * r_a[:, :, 0]
        out_x = u[:, 0] * sign_out
        min_out_x = np.where(u[:, 1] >= 0.55, 0.14, np.where(u[:, 2] >= 0.45, -0.05, 0.16)).astype(np.float32)
        over_a = out_x < min_out_x
        if np.any(over_a):
            u_o = u[over_a]
            tgt_ox = min_out_x[over_a]
            u_t = u_o.copy()
            u_t[:, 0] = sign_out * tgt_ox
            yz_scale_target = np.sqrt(np.maximum(1.0 - tgt_ox * tgt_ox, 1e-6))[:, None]
            yz_norm = np.maximum(np.linalg.norm(u_o[:, 1:3], axis=-1, keepdims=True), 1e-6)
            u_t[:, 1:3] = u_o[:, 1:3] * (yz_scale_target / yz_norm)
            v = np.cross(u_o, u_t)
            c_dot = np.sum(u_o * u_t, axis=-1)
            valid = (1.0 + c_dot) > 1e-5
            if np.any(valid):
                idx_v = np.flatnonzero(over_a)[valid]
                vv = v[valid]
                cc = c_dot[valid][:, None, None]
                k_mat = np.zeros((vv.shape[0], 3, 3), dtype=np.float32)
                k_mat[:, 0, 1] = -vv[:, 2]
                k_mat[:, 0, 2] = vv[:, 1]
                k_mat[:, 1, 0] = vv[:, 2]
                k_mat[:, 1, 2] = -vv[:, 0]
                k_mat[:, 2, 0] = -vv[:, 1]
                k_mat[:, 2, 1] = vv[:, 0]
                eye = np.broadcast_to(np.eye(3, dtype=np.float32), k_mat.shape)
                r_corr = eye + k_mat + (k_mat @ k_mat) / (1.0 + cc)
                mats[idx_v, j_arm] = r_corr @ mats[idx_v, j_arm]

    out[:, 140:272] = mats[:, :, :2, :].reshape(t_len, 132)

    h_mats = _rot6d_to_matrix_np(out[:, 2:8])
    dyaw = np.arctan2(h_mats[:, 0, 2], h_mats[:, 2, 2])
    max_dyaw = np.deg2rad(max_yaw_deg)
    clamped = np.clip(dyaw * yaw_scale, -max_dyaw, max_dyaw)
    c, s = np.cos(clamped), np.sin(clamped)
    out[:, 2] = c
    out[:, 3] = 0.0
    out[:, 4] = s
    out[:, 5] = 0.0
    out[:, 6] = 1.0
    out[:, 7] = 0.0
    return out


_SMOOTH_5TAP = np.array([0.0625, 0.25, 0.375, 0.25, 0.0625], dtype=np.float32)


def _zero_phase_5tap(arr: np.ndarray, passes: int = 1) -> np.ndarray:
    """Apply symmetric zero-phase 5-tap binomial filter along axis 0 (no latency shift)."""
    if arr.shape[0] < 5:
        return arr
    out = arr.astype(np.float32, copy=True)
    for _ in range(passes):
        pad = np.pad(out, ((2, 2),) + ((0, 0),) * (out.ndim - 1), mode="edge")
        out = (
            _SMOOTH_5TAP[0] * pad[:-4]
            + _SMOOTH_5TAP[1] * pad[1:-3]
            + _SMOOTH_5TAP[2] * pad[2:-2]
            + _SMOOTH_5TAP[3] * pad[3:-1]
            + _SMOOTH_5TAP[4] * pad[4:]
        )
    return out


def _smooth_quats_and_face(
    body_quats: np.ndarray,
    out_bs: np.ndarray,
    out_gz: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Canonicalize quaternion hemispheres and remove 15Hz high-frequency jitter."""
    q = body_quats.copy()
    for t in range(1, q.shape[0]):
        flip = np.sum(q[t] * q[t - 1], axis=-1) < 0.0
        q[t, flip] *= -1.0
    for _ in range(2):
        q = _zero_phase_5tap(q, passes=1)
        q /= np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-8)
    bs = np.clip(_zero_phase_5tap(out_bs, passes=1), 0.0, 1.0)
    gz = np.clip(_zero_phase_5tap(out_gz, passes=1), -0.35, 0.35)
    return q, bs, gz


OBS_SHM_DEFAULT = "/dev/shm/iroha_v5_obs.bin"
OBS_MAGIC = b"IROHAOBS"
OBS_PACKET_BYTES = 48 + 16 * 4 + 88 * 4 + (128 * 128 * 3) * 2


@dataclass(slots=True)
class LiveAvatarObs:
    seq: int
    timestamp_ms: int
    keytar_mode: int
    tactile: np.ndarray  # [16] float32
    bone_quats: np.ndarray  # [22, 4] float32
    front_rgb: np.ndarray  # [1, 3, 128, 128] float32 [0, 1]
    side_rgb: np.ndarray  # [1, 3, 128, 128] float32 [0, 1]

    @property
    def s(self) -> float:
        return float(self.tactile[0])


def read_live_obs(shm_path: str | Path = OBS_SHM_DEFAULT, max_age_sec: float = 1.5) -> LiveAvatarObs | None:
    p = Path(shm_path)
    try:
        raw = p.read_bytes()
    except OSError:
        return None
    if len(raw) != OBS_PACKET_BYTES or raw[:8] != OBS_MAGIC:
        return None
    version, seq, ts_ms, w, h, tac_dim, pose_dim, kt_mode = struct.unpack_from("<IQQIIIII", raw, 8)
    if version != 1 or w != 128 or h != 128 or tac_dim != 16 or pose_dim != 88:
        return None
    if max_age_sec > 0.0 and ts_ms > 0:
        age_sec = (time.time() * 1000.0 - float(ts_ms)) / 1000.0
        if age_sec > max_age_sec:
            return None
    off = 48
    tactile = np.frombuffer(raw, dtype="<f4", count=16, offset=off).copy()
    off += 16 * 4
    bone_quats = np.frombuffer(raw, dtype="<f4", count=88, offset=off).reshape(22, 4).copy()
    off += 88 * 4
    rgb_n = 128 * 128 * 3
    fr_u8 = np.frombuffer(raw, dtype=np.uint8, count=rgb_n, offset=off).reshape(128, 128, 3)
    off += rgb_n
    sd_u8 = np.frombuffer(raw, dtype=np.uint8, count=rgb_n, offset=off).reshape(128, 128, 3)
    front_rgb = np.transpose(fr_u8.astype(np.float32) / 255.0, (2, 0, 1))[None, ...].copy()
    side_rgb = np.transpose(sd_u8.astype(np.float32) / 255.0, (2, 0, 1))[None, ...].copy()
    return LiveAvatarObs(
        seq=int(seq),
        timestamp_ms=int(ts_ms),
        keytar_mode=int(kt_mode),
        tactile=tactile,
        bone_quats=bone_quats,
        front_rgb=front_rgb,
        side_rgb=side_rgb,
    )


class MotionEngine:
    """Pure-ONNX CPU full-body + BEAT2 facial expression engine (V5 Closed-Loop / V4 / V3)."""

    def __init__(
        self,
        runtime_dir: Path,
        idle_unload_sec: float = 180.0,
        obs_shm_path: str = OBS_SHM_DEFAULT,
    ) -> None:
        self.runtime_dir = runtime_dir
        self.obs_shm_path = obs_shm_path
        v5_fallback = runtime_dir.parent.parent / "v5_closed_loop" / "runtime"
        self.v5_onnx_path = (
            runtime_dir / "motion_jepa_v5.onnx"
            if (runtime_dir / "motion_jepa_v5.onnx").exists()
            else v5_fallback / "motion_jepa_v5.onnx"
        )
        self.v5_bank_path = self.v5_onnx_path.parent / "motion_runtime_bank_v5.npz"
        self.v4_onnx_path = runtime_dir / "motion_jepa_v4.onnx"
        self.v3_onnx_path = runtime_dir / "motion_jepa_joint.onnx"
        self.bank_path = (
            self.v5_bank_path
            if self.v5_onnx_path.exists() and self.v5_bank_path.exists()
            else runtime_dir / "motion_runtime_bank.npz"
        )
        self.idle_unload_sec = idle_unload_sec

        self._lock = asyncio.Lock()
        self._sess: ort.InferenceSession | None = None
        self._bank: dict[str, np.ndarray] | None = None
        self._intent_idx: dict[str, int] = {}
        self._last_used: float = 0.0
        self._is_v5: bool = self.v5_onnx_path.exists() and self.v5_bank_path.exists()
        self._is_v4: bool = self._is_v5 or self.v4_onnx_path.exists()
        self._last_tail_norm: np.ndarray | None = None
        self._last_tail_face: np.ndarray | None = None
        self._last_tail_ts: float = 0.0
        self._last_cl_s: float | None = None
        self._last_cl_zref: int = -1
        self._cl_z1_streak: int = 0

    def read_live_obs(self, max_age_sec: float = 1.5) -> LiveAvatarObs | None:
        return read_live_obs(self.obs_shm_path, max_age_sec=max_age_sec)

    @property
    def onnx_path(self) -> Path:
        if self.v5_onnx_path.exists() and self.v5_bank_path.exists():
            return self.v5_onnx_path
        return self.v4_onnx_path if self.v4_onnx_path.exists() else self.v3_onnx_path

    @property
    def model_version(self) -> str:
        if self.v5_onnx_path.exists() and self.v5_bank_path.exists():
            return "v5_closed_loop"
        if self.v4_onnx_path.exists():
            return "v4_multimodal"
        if self.v3_onnx_path.exists():
            return "v3_graceful"
        return "none"

    @property
    def is_available(self) -> bool:
        return (
            (self.v5_onnx_path.exists() and self.v5_bank_path.exists())
            or self.v4_onnx_path.exists()
            or self.v3_onnx_path.exists()
        ) and self.bank_path.exists()

    @property
    def is_loaded(self) -> bool:
        return self._sess is not None and self._bank is not None

    @property
    def available_intents(self) -> list[str]:
        if self._intent_idx:
            return list(self._intent_idx.keys())
        if not self.bank_path.exists():
            return []
        try:
            with np.load(self.bank_path) as data:
                return [str(x) for x in data["intent_names"].tolist()]
        except Exception:
            return []

    def _ensure_loaded_sync(self) -> None:
        if self._sess is not None and self._bank is not None:
            return
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self._is_v5 = self.v5_onnx_path.exists() and self.v5_bank_path.exists()
        self._is_v4 = self._is_v5 or self.v4_onnx_path.exists()
        self._sess = ort.InferenceSession(str(self.onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
        with np.load(self.bank_path) as data:
            self._bank = {k: data[k] for k in data.files}
        names = [str(x) for x in self._bank["intent_names"].tolist()]
        self._intent_idx = {n: i for i, n in enumerate(names)}

    def _run_onnx_step(
        self,
        ctx: np.ndarray,
        face_ctx: np.ndarray,
        aud_chunk: np.ndarray,
        aud_mask: np.ndarray,
        text_emb: np.ndarray,
        emo_id: np.ndarray,
        goal: np.ndarray,
        z_ref_k: np.ndarray,
        noise: np.ndarray,
        live_obs: LiveAvatarObs | None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
        assert self._sess is not None
        if self._is_v5:
            if live_obs is not None:
                front_rgb = live_obs.front_rgb
                side_rgb = live_obs.side_rgb
                tactile_obs = live_obs.tactile[None, :]
                obs_mask = np.ones((1, 1), dtype=np.float32)
            else:
                front_rgb = np.zeros((1, 3, 128, 128), dtype=np.float32)
                side_rgb = np.zeros((1, 3, 128, 128), dtype=np.float32)
                tactile_obs = np.zeros((1, 16), dtype=np.float32)
                obs_mask = np.zeros((1, 1), dtype=np.float32)
            pred_norm, fc_prob, bs_prob, gz_pred, aux_geo = self._sess.run(
                None,
                {
                    "x_ctx": ctx[None, :, :],
                    "x_face_ctx": face_ctx[None, :, :],
                    "audio_feat": aud_chunk,
                    "audio_mask": aud_mask,
                    "front_rgb": front_rgb,
                    "side_rgb": side_rgb,
                    "tactile_obs": tactile_obs,
                    "obs_mask": obs_mask,
                    "text_emb": text_emb,
                    "emotion_id": emo_id,
                    "spatial_goal": goal,
                    "z_ref": z_ref_k,
                    "noise": noise,
                },
            )
            return pred_norm, fc_prob, bs_prob, gz_pred, aux_geo
        if self._is_v4:
            pred_norm, fc_prob, bs_prob, gz_pred = self._sess.run(
                None,
                {
                    "x_ctx": ctx[None, :, :],
                    "x_face_ctx": face_ctx[None, :, :],
                    "audio_feat": aud_chunk,
                    "audio_mask": aud_mask,
                    "text_emb": text_emb,
                    "emotion_id": emo_id,
                    "spatial_goal": goal,
                    "z_ref": z_ref_k,
                    "noise": noise,
                },
            )
            return pred_norm, fc_prob, bs_prob, gz_pred, None
        pred_norm, fc_prob, bs_prob, gz_pred = self._sess.run(
            None,
            {
                "x_ctx": ctx[None, :, :],
                "text_emb": text_emb,
                "spatial_goal": goal,
                "z_ref": z_ref_k,
                "noise": noise,
            },
        )
        return pred_norm, fc_prob, bs_prob, gz_pred, None

    def _generate_sync(
        self,
        intent: str,
        n_frames: int | None,
        seed: int,
        emotion: str = "neutral",
        audio_path: str | None = None,
        continuous: bool = False,
    ) -> dict | None:
        if not self.is_available:
            return None
        self._ensure_loaded_sync()
        assert self._sess is not None and self._bank is not None

        intent_key = intent.strip().lower()
        if intent_key not in self._intent_idx:
            intent_key = "nod" if "nod" in self._intent_idx else next(iter(self._intent_idx))
        idx = self._intent_idx[intent_key]

        mean = self._bank["mean"].astype(np.float32)
        std = self._bank["std"].astype(np.float32)
        standing_norm = self._bank["standing_norm"].astype(np.float32)
        standing_face = (
            self._bank["standing_face"].astype(np.float32)
            if "standing_face" in self._bank
            else np.zeros((standing_norm.shape[0], 18), dtype=np.float32)
        )
        start_hips_y = float(self._bank["start_hips_y"][0])
        text_emb = self._bank["text_embs"][idx : idx + 1].astype(np.float32)
        goal = self._bank["goals"][idx : idx + 1].astype(np.float32)
        z_seq = self._bank["z_ref_seqs"][idx].astype(np.float32)

        audio_driven = False
        audio_seq: np.ndarray | None = None
        if self._is_v4 and audio_path and Path(audio_path).is_file():
            try:
                raw_aud = extract_audio_prosody_30fps(audio_path, fps=30.0)
                if raw_aud.shape[0] > 0:
                    audio_driven = True
                    audio_seq = raw_aud
                    if n_frames is None:
                        n_frames = max(48, min(int(round(raw_aud.shape[0] * 24.0 / 30.0)), 192))
            except Exception:
                audio_driven = False
                audio_seq = None
        if n_frames is None:
            n_frames = 64

        fut_frames = 32
        ctx_frames = standing_norm.shape[0]
        stride = fut_frames // 2
        n_fut_tok = z_seq.shape[1]
        d_model = z_seq.shape[2]
        rng = np.random.default_rng(seed)

        total_len = ((n_frames + stride - 1) // stride) * stride + fut_frames
        if audio_seq is not None and audio_seq.shape[0] < total_len:
            audio_seq = np.pad(audio_seq, ((0, total_len - audio_seq.shape[0]), (0, 0)))

        out_motion = np.zeros((total_len, 272), dtype=np.float32)
        out_fc_buf = np.zeros((total_len, 4), dtype=np.float32)
        out_bs_buf = np.zeros((total_len, 16), dtype=np.float32)
        out_gz_buf = np.zeros((total_len, 2), dtype=np.float32)

        decay_len = min(8, stride)
        t_dec = np.linspace(0.0, 1.0, decay_len, dtype=np.float32)
        dec_w = ((1.0 - t_dec) ** 2 * (1.0 + 2.0 * t_dec))[:, None]

        k_fade = min(12, n_frames, fut_frames)
        t_in = np.linspace(0.0, 1.0, max(1, k_fade), dtype=np.float32)
        dec_in = ((1.0 - t_in) ** 2 * (1.0 + 2.0 * t_in))[:, None]

        use_cont = (
            continuous
            and self._last_tail_norm is not None
            and self._last_tail_norm.shape == standing_norm.shape
            and (time.monotonic() - self._last_tail_ts) < 6.0
        )
        if use_cont and self._last_tail_norm is not None:
            ctx = (0.65 * self._last_tail_norm + 0.35 * standing_norm).astype(np.float32)
            if (
                self._last_tail_face is not None
                and self._last_tail_face.shape == standing_face.shape
            ):
                face_ctx = (0.65 * self._last_tail_face + 0.35 * standing_face).astype(np.float32)
            else:
                face_ctx = standing_face.copy()
        else:
            ctx = standing_norm.copy()
            face_ctx = standing_face.copy()
        start_pose_norm = ctx[-1].copy()
        start_bs = face_ctx[-1, :16].copy()
        start_gz = face_ctx[-1, 16:18].copy()

        emo_id = np.array([EMOTION_TO_ID.get(emotion.strip().lower(), 0)], dtype=np.int64)
        live_obs = self.read_live_obs() if self._is_v5 else None
        pos = 0
        chunk_idx = 0
        while pos < n_frames:
            z_ref_k = z_seq[min(chunk_idx, z_seq.shape[0] - 1) : min(chunk_idx, z_seq.shape[0] - 1) + 1]
            noise = rng.standard_normal((1, n_fut_tok, d_model)).astype(np.float32)
            if audio_seq is not None:
                aud_chunk = audio_seq[pos : pos + fut_frames][None, :, :]
                aud_mask = np.ones((1, 1), dtype=np.float32)
            else:
                aud_chunk = np.zeros((1, fut_frames, 16), dtype=np.float32)
                aud_mask = np.zeros((1, 1), dtype=np.float32)
            pred_norm, fc_prob, bs_prob, gz_pred, _ = self._run_onnx_step(
                ctx,
                face_ctx,
                aud_chunk,
                aud_mask,
                text_emb,
                emo_id,
                goal,
                z_ref_k,
                noise,
                live_obs if pos == 0 else None,
            )
            chunk_m = pred_norm[0].copy()
            chunk_fc = fc_prob[0].copy()
            chunk_bs = bs_prob[0].copy()
            chunk_gz = gz_pred[0].copy()

            if pos > 0:
                prev_v = out_motion[pos - 1] - out_motion[pos - 2] if pos >= 2 else np.zeros(272, dtype=np.float32)
                tgt0 = out_motion[pos - 1] + 0.5 * prev_v
                chunk_m[:decay_len] += dec_w * (tgt0 - chunk_m[0])[None, :]
                chunk_bs[:decay_len] += dec_w * (out_bs_buf[pos - 1] - chunk_bs[0])[None, :]
                chunk_gz[:decay_len] += dec_w * (out_gz_buf[pos - 1] - chunk_gz[0])[None, :]
            else:
                chunk_m[:k_fade] += dec_in * (start_pose_norm - chunk_m[0])[None, :]
                if use_cont:
                    chunk_bs[:k_fade] += dec_in * (start_bs - chunk_bs[0])[None, :]
                    chunk_gz[:k_fade] += dec_in * (start_gz - chunk_gz[0])[None, :]

            out_motion[pos : pos + stride] = chunk_m[:stride]
            out_fc_buf[pos : pos + stride] = chunk_fc[:stride]
            out_bs_buf[pos : pos + stride] = chunk_bs[:stride]
            out_gz_buf[pos : pos + stride] = chunk_gz[:stride]

            ctx = out_motion[pos + stride - ctx_frames : pos + stride].copy()
            if self._is_v4:
                end_bs = out_bs_buf[pos + stride - ctx_frames : pos + stride]
                end_gz = out_gz_buf[pos + stride - ctx_frames : pos + stride]
                if end_bs.shape[0] == ctx_frames:
                    face_ctx = np.concatenate([end_bs, end_gz], axis=-1).astype(np.float32)
            pos += stride
            chunk_idx += 1

        out_norm = out_motion[:n_frames]
        out_fc = out_fc_buf[:n_frames]
        out_bs = np.clip(out_bs_buf[:n_frames], 0.0, 1.0)
        out_gz = np.clip(out_gz_buf[:n_frames], -0.35, 0.35)

        if use_cont and not audio_driven and n_frames >= 24:
            k_out = min(8, n_frames // 4)
            for i in range(k_out):
                a = 0.35 * 0.5 * (1.0 - float(np.cos(np.pi * float(i + 1) / float(k_out))))
                idx_out = n_frames - k_out + i
                out_norm[idx_out] = (1.0 - a) * out_norm[idx_out] + a * standing_norm[-1]

        if continuous and n_frames >= ctx_frames:
            self._last_tail_norm = out_norm[-ctx_frames:].astype(np.float32, copy=True)
            self._last_tail_face = np.concatenate(
                [out_bs[-ctx_frames:], out_gz[-ctx_frames:]], axis=-1
            ).astype(np.float32, copy=True)
            self._last_tail_ts = time.monotonic()

        out_raw = out_norm * std[None, :] + mean[None, :]
        out_raw = _apply_biomechanical_constraints(out_raw, out_fc)
        out_raw[:, 9] = _zero_phase_5tap(out_raw[:, 9:10], passes=1)[:, 0]

        heading_mats = _rot6d_to_matrix_np(out_raw[:, 2:8])
        dyaws = np.arctan2(heading_mats[:, 0, 2], heading_mats[:, 2, 2])
        body_mats = _rot6d_to_matrix_np(out_raw[:, 140:272].reshape(n_frames, 22, 6))
        body_quats = _matrix_to_quat_xyzw(body_mats)
        body_quats[:, :, 0] = -body_quats[:, :, 0]
        body_quats[:, :, 2] = -body_quats[:, :, 2]
        body_quats, out_bs, out_gz = _smooth_quats_and_face(body_quats, out_bs, out_gz)

        cum_x, cum_z, cum_yaw = 0.0, 0.0, 0.0
        frames_out = []
        for f in range(n_frames):
            vx, vz = float(out_raw[f, 0]), float(out_raw[f, 1])
            c, s = float(np.cos(cum_yaw)), float(np.sin(cum_yaw))
            cum_x += c * vx - s * vz
            cum_z += s * vx + c * vz
            cum_yaw += float(dyaws[f])
            frames_out.append(
                {
                    "p": [round(cum_x, 3), round(float(out_raw[f, 9]) - start_hips_y, 3), round(cum_z, 3)],
                    "y": round(cum_yaw, 3),
                    "b": [round(float(v), 3) for v in body_quats[f].reshape(-1)],
                    "f": [round(float(v), 3) for v in out_bs[f]],
                    "g": [round(float(out_gz[f, 0]), 3), round(float(out_gz[f, 1]), 3)],
                }
            )

        self._last_used = time.monotonic()
        return {
            "type": "motion",
            "intent": intent_key,
            "model_version": self.model_version,
            "audio_driven": audio_driven,
            "fps": 24.0,
            "bone_names": list(SMPL22_TO_VRM_BONES),
            "face_names": list(VROID_FACE_16_NAMES),
            "frames": frames_out,
        }

    async def generate(
        self,
        intent: str,
        n_frames: int | None = 64,
        seed: int | None = None,
        emotion: str = "neutral",
        audio_path: str | None = None,
        continuous: bool = True,
    ) -> dict | None:
        if not self.is_available:
            return None
        s = seed if seed is not None else int(time.time() * 1000) % 100000
        async with self._lock:
            return await asyncio.to_thread(
                self._generate_sync, intent, n_frames, s, emotion, audio_path, continuous
            )

    def _select_closed_loop_z_ref_idx(
        self,
        intent_key: str,
        live_obs: LiveAvatarObs | None,
        step_idx: int,
        max_idx: int,
    ) -> int:
        if intent_key == "sling_keytar_back":
            if live_obs is None:
                return min(step_idx, max_idx)
            if live_obs.s >= 0.92:
                return min(3, max_idx)
            if live_obs.s >= 0.52:
                return min(2, max_idx)
            # Keytar not yet over the shoulder crest (s < 0.52): never release (z_ref=2)!
            if step_idx == 0:
                return 0
            if self._last_cl_zref == 0:
                return min(1, max_idx)
            if self._last_cl_zref == 1 and self._cl_z1_streak < 2 and live_obs.s > 0.30:
                return min(1, max_idx)
            return 0
        if intent_key == "sling_keytar_front":
            if live_obs is None:
                return min(step_idx, max_idx)
            if live_obs.s <= 0.08:
                return min(3, max_idx)
            if live_obs.s <= 0.48:
                return min(2, max_idx)
            # Keytar not yet back over the crest (s > 0.48): never release (z_ref=2)!
            if step_idx == 0:
                return 0
            if self._last_cl_zref == 0:
                return min(1, max_idx)
            if self._last_cl_zref == 1 and self._cl_z1_streak < 2 and live_obs.s < 0.70:
                return min(1, max_idx)
            return 0
        return min(step_idx, max_idx)

    def _generate_closed_loop_step_sync(
        self,
        intent: str,
        live_obs: LiveAvatarObs | None,
        step_idx: int,
        chunk_frames: int,
        seed: int,
        emotion: str = "neutral",
        audio_chunk: np.ndarray | None = None,
    ) -> tuple[dict | None, dict]:
        if not self.is_available:
            return None, {"error": "unavailable"}
        self._ensure_loaded_sync()
        assert self._sess is not None and self._bank is not None

        t0 = time.perf_counter()
        intent_key = intent.strip().lower()
        if intent_key not in self._intent_idx:
            intent_key = "nod" if "nod" in self._intent_idx else next(iter(self._intent_idx))
        idx = self._intent_idx[intent_key]

        mean = self._bank["mean"].astype(np.float32)
        std = self._bank["std"].astype(np.float32)
        standing_norm = self._bank["standing_norm"].astype(np.float32)
        standing_face = (
            self._bank["standing_face"].astype(np.float32)
            if "standing_face" in self._bank
            else np.zeros((standing_norm.shape[0], 18), dtype=np.float32)
        )
        start_hips_y = float(self._bank["start_hips_y"][0])
        text_emb = self._bank["text_embs"][idx : idx + 1].astype(np.float32)
        goal = self._bank["goals"][idx : idx + 1].astype(np.float32)
        z_seq = self._bank["z_ref_seqs"][idx].astype(np.float32)

        n_fut_tok = z_seq.shape[1]
        d_model = z_seq.shape[2]
        ctx_frames = standing_norm.shape[0]
        rng = np.random.default_rng(seed)

        if step_idx == 0:
            self._last_cl_s = None
            self._last_cl_zref = -1
            self._cl_z1_streak = 0
        z_ref_idx = self._select_closed_loop_z_ref_idx(intent_key, live_obs, step_idx, z_seq.shape[0] - 1)
        z_ref_k = z_seq[z_ref_idx : z_ref_idx + 1]

        use_cont = (
            self._last_tail_norm is not None
            and self._last_tail_norm.shape == standing_norm.shape
            and (time.monotonic() - self._last_tail_ts) < 6.0
        )
        if use_cont and self._last_tail_norm is not None:
            if intent_key.startswith("sling_keytar") and step_idx > 0 and z_ref_idx == 0:
                ctx = (0.35 * self._last_tail_norm + 0.65 * standing_norm).astype(np.float32)
            else:
                ctx = self._last_tail_norm.copy()
            face_ctx = (
                self._last_tail_face.copy()
                if self._last_tail_face is not None and self._last_tail_face.shape == standing_face.shape
                else standing_face.copy()
            )
        else:
            ctx = standing_norm.copy()
            face_ctx = standing_face.copy()
        noise = rng.standard_normal((1, n_fut_tok, d_model)).astype(np.float32)
        if audio_chunk is not None and audio_chunk.shape[0] >= 32:
            aud_in = audio_chunk[:32][None, :, :].astype(np.float32)
            aud_mask = np.ones((1, 1), dtype=np.float32)
        else:
            aud_in = np.zeros((1, 32, 16), dtype=np.float32)
            aud_mask = np.zeros((1, 1), dtype=np.float32)
        emo_id = np.array([EMOTION_TO_ID.get(emotion.strip().lower(), 0)], dtype=np.int64)

        pred_norm, fc_prob, bs_prob, gz_pred, aux_geo = self._run_onnx_step(
            ctx,
            face_ctx,
            aud_in,
            aud_mask,
            text_emb,
            emo_id,
            goal,
            z_ref_k,
            noise,
            live_obs,
        )

        k_out = max(4, min(chunk_frames, pred_norm.shape[1]))
        full_m = pred_norm[0].copy()
        full_fc = fc_prob[0].copy()
        full_bs = np.clip(bs_prob[0].copy(), 0.0, 1.0)
        full_gz = np.clip(gz_pred[0].copy(), -0.35, 0.35)

        if step_idx == 0 or (intent_key.startswith("sling_keytar") and z_ref_idx == 0):
            k_fade = min(12, full_m.shape[0])
            t_in = np.linspace(0.0, 1.0, max(1, k_fade), dtype=np.float32)
            dec_in = ((1.0 - t_in) ** 2 * (1.0 + 2.0 * t_in))[:, None]
            full_m[:k_fade] += dec_in * (ctx[-1] - full_m[0])[None, :]
            if use_cont:
                full_bs[:k_fade] += dec_in * (face_ctx[-1, :16] - full_bs[0])[None, :]
                full_gz[:k_fade] += dec_in * (face_ctx[-1, 16:18] - full_gz[0])[None, :]
        else:
            prev_v = ctx[-1] - ctx[-2] if ctx.shape[0] >= 2 else np.zeros(272, dtype=np.float32)
            tgt0 = ctx[-1] + 0.5 * prev_v
            decay_len = min(8, full_m.shape[0])
            t_dec = np.linspace(0.0, 1.0, decay_len, dtype=np.float32)
            dec_w = ((1.0 - t_dec) ** 2 * (1.0 + 2.0 * t_dec))[:, None]
            full_m[:decay_len] += dec_w * (tgt0 - full_m[0])[None, :]
            full_bs[:decay_len] += dec_w * (face_ctx[-1, :16] - full_bs[0])[None, :]
            full_gz[:decay_len] += dec_w * (face_ctx[-1, 16:18] - full_gz[0])[None, :]

        chunk_m = full_m[:k_out]
        chunk_bs = full_bs[:k_out]
        chunk_gz = full_gz[:k_out]

        if k_out >= ctx_frames:
            self._last_tail_norm = chunk_m[-ctx_frames:].astype(np.float32, copy=True)
            self._last_tail_face = np.concatenate([chunk_bs[-ctx_frames:], chunk_gz[-ctx_frames:]], axis=-1).astype(
                np.float32, copy=True
            )
        else:
            self._last_tail_norm = np.concatenate([ctx[k_out:], chunk_m], axis=0).astype(np.float32, copy=True)
            self._last_tail_face = np.concatenate(
                [face_ctx[k_out:], np.concatenate([chunk_bs, chunk_gz], axis=-1)], axis=0
            ).astype(np.float32, copy=True)
        self._last_tail_ts = time.monotonic()

        if step_idx > 0 and z_ref_idx != 0 and ctx.shape[0] >= 4:
            pad_pre = 4
            win_m = np.concatenate([ctx[-pad_pre:], full_m], axis=0)
            win_fc = np.concatenate([np.repeat(full_fc[:1], pad_pre, axis=0), full_fc], axis=0)
            win_bs = np.concatenate([np.clip(face_ctx[-pad_pre:, :16], 0.0, 1.0), full_bs], axis=0)
            win_gz = np.concatenate([np.clip(face_ctx[-pad_pre:, 16:18], -0.35, 0.35), full_gz], axis=0)
        else:
            pad_pre = 0
            win_m = full_m
            win_fc = full_fc
            win_bs = full_bs
            win_gz = full_gz

        out_raw_win = win_m * std[None, :] + mean[None, :]
        out_raw_win = _apply_biomechanical_constraints(out_raw_win, win_fc)
        out_raw_win[:, 9] = _zero_phase_5tap(out_raw_win[:, 9:10], passes=1)[:, 0]

        heading_mats_win = _rot6d_to_matrix_np(out_raw_win[:, 2:8])
        dyaws_win = np.arctan2(heading_mats_win[:, 0, 2], heading_mats_win[:, 2, 2])
        body_mats_win = _rot6d_to_matrix_np(out_raw_win[:, 140:272].reshape(win_m.shape[0], 22, 6))
        body_quats_win = _matrix_to_quat_xyzw(body_mats_win)
        body_quats_win[:, :, 0] = -body_quats_win[:, :, 0]
        body_quats_win[:, :, 2] = -body_quats_win[:, :, 2]
        body_quats_win, win_bs, win_gz = _smooth_quats_and_face(body_quats_win, win_bs, win_gz)

        out_raw = out_raw_win[pad_pre : pad_pre + k_out]
        dyaws = dyaws_win[pad_pre : pad_pre + k_out]
        body_quats = body_quats_win[pad_pre : pad_pre + k_out]
        chunk_bs = win_bs[pad_pre : pad_pre + k_out]
        chunk_gz = win_gz[pad_pre : pad_pre + k_out]

        cum_x, cum_z, cum_yaw = 0.0, 0.0, 0.0
        frames_out = []
        for f in range(k_out):
            vx, vz = float(out_raw[f, 0]), float(out_raw[f, 1])
            c, s = float(np.cos(cum_yaw)), float(np.sin(cum_yaw))
            cum_x += c * vx - s * vz
            cum_z += s * vx + c * vz
            cum_yaw += float(dyaws[f])
            frames_out.append(
                {
                    "p": [round(cum_x, 3), round(float(out_raw[f, 9]) - start_hips_y, 3), round(cum_z, 3)],
                    "y": round(cum_yaw, 3),
                    "b": [round(float(v), 3) for v in body_quats[f].reshape(-1)],
                    "f": [round(float(v), 3) for v in chunk_bs[f]],
                    "g": [round(float(chunk_gz[f, 0]), 3), round(float(chunk_gz[f, 1]), 3)],
                }
            )

        self._last_cl_zref = z_ref_idx
        self._cl_z1_streak = (self._cl_z1_streak + 1) if z_ref_idx == 1 else 0
        self._last_cl_s = live_obs.s if live_obs is not None else None
        self._last_used = time.monotonic()
        latency_ms = (time.perf_counter() - t0) * 1000.0
        payload = {
            "type": "motion",
            "intent": intent_key,
            "model_version": self.model_version,
            "audio_driven": False,
            "closed_loop": True,
            "fps": 24.0,
            "bone_names": list(SMPL22_TO_VRM_BONES),
            "face_names": list(VROID_FACE_16_NAMES),
            "frames": frames_out,
        }
        meta = {
            "obs_s": live_obs.s if live_obs is not None else None,
            "obs_seq": live_obs.seq if live_obs is not None else None,
            "aux_geo_s": float(aux_geo[0, 0]) if aux_geo is not None else None,
            "z_ref_idx": z_ref_idx,
            "latency_ms": round(latency_ms, 2),
        }
        return payload, meta

    async def generate_closed_loop_step(
        self,
        intent: str,
        live_obs: LiveAvatarObs | None,
        step_idx: int = 0,
        chunk_frames: int = 16,
        emotion: str = "neutral",
        audio_chunk: np.ndarray | None = None,
        seed: int | None = None,
    ) -> tuple[dict | None, dict]:
        if not self.is_available:
            return None, {"error": "unavailable"}
        s = seed if seed is not None else int(time.time() * 1000) % 100000
        async with self._lock:
            return await asyncio.to_thread(
                self._generate_closed_loop_step_sync,
                intent,
                live_obs,
                step_idx,
                chunk_frames,
                s,
                emotion,
                audio_chunk,
            )

    async def unload(self) -> bool:
        async with self._lock:
            was_loaded = self.is_loaded
            self._sess = None
            self._bank = None
            self._intent_idx.clear()
            self._last_tail_norm = None
            self._last_tail_face = None
            self._last_tail_ts = 0.0
            self._last_cl_s = None
            self._last_cl_zref = -1
            self._cl_z1_streak = 0
            return was_loaded

    async def maybe_unload_idle(self) -> bool:
        if not self.is_loaded or self.idle_unload_sec <= 0:
            return False
        if (time.monotonic() - self._last_used) >= self.idle_unload_sec:
            return await self.unload()
        return False
