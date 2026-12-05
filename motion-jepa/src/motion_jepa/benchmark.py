from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from .audio_features import extract_audio_prosody_30fps

UPPER_BODY_JOINTS: tuple[int, ...] = (12, 13, 14, 15, 16, 17, 18, 19, 20, 21)
KNEE_JOINTS: tuple[int, ...] = (4, 5)
TORSO_JOINTS: tuple[int, ...] = (3, 6, 9)


def rot6d_to_matrix_np(rot6d: np.ndarray) -> np.ndarray:
    """Convert [..., 6] 6D rotations to [..., 3, 3] rotation matrices."""
    a1 = rot6d[..., 0:3]
    a2 = rot6d[..., 3:6]
    b1 = a1 / (np.linalg.norm(a1, axis=-1, keepdims=True) + 1e-8)
    proj = np.sum(b1 * a2, axis=-1, keepdims=True) * b1
    b2 = a2 - proj
    b2 = b2 / (np.linalg.norm(b2, axis=-1, keepdims=True) + 1e-8)
    b3 = np.cross(b1, b2, axis=-1)
    return np.stack((b1, b2, b3), axis=-2)


def matrix_to_quat_xyzw_np(mat: np.ndarray) -> np.ndarray:
    """Convert [..., 3, 3] rotation matrices to normalized xyzw quaternions."""
    m = np.asarray(mat, dtype=np.float64)
    shape = m.shape[:-2]
    m = m.reshape(-1, 3, 3)
    quats = np.empty((m.shape[0], 4), dtype=np.float32)
    for i in range(m.shape[0]):
        r = m[i]
        tr = r[0, 0] + r[1, 1] + r[2, 2]
        if tr > 0.0:
            s = np.sqrt(tr + 1.0) * 2.0
            w, x, y, z = 0.25 * s, (r[2, 1] - r[1, 2]) / s, (r[0, 2] - r[2, 0]) / s, (r[1, 0] - r[0, 1]) / s
        elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
            s = np.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2]) * 2.0
            w, x, y, z = (r[2, 1] - r[1, 2]) / s, 0.25 * s, (r[0, 1] + r[1, 0]) / s, (r[0, 2] + r[2, 0]) / s
        elif r[1, 1] > r[2, 2]:
            s = np.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2]) * 2.0
            w, x, y, z = (r[0, 2] - r[2, 0]) / s, (r[0, 1] + r[1, 0]) / s, 0.25 * s, (r[1, 2] + r[2, 1]) / s
        else:
            s = np.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1]) * 2.0
            w, x, y, z = (r[1, 0] - r[0, 1]) / s, (r[0, 2] + r[2, 0]) / s, (r[1, 2] + r[2, 1]) / s, 0.25 * s
        q = np.array([x, y, z, w], dtype=np.float64)
        q /= np.linalg.norm(q) + 1e-12
        quats[i] = q.astype(np.float32)
    return quats.reshape(*shape, 4)


def quat_to_matrix_np(q: np.ndarray) -> np.ndarray:
    """Convert xyzw quaternions [..., 4] to [..., 3, 3] rotation matrices."""
    q = np.asarray(q, dtype=np.float64)
    q = q / np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-12)
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    m = np.empty((*q.shape[:-1], 3, 3), dtype=np.float32)
    m[..., 0, 0] = 1.0 - 2.0 * (yy + zz)
    m[..., 0, 1] = 2.0 * (xy - wz)
    m[..., 0, 2] = 2.0 * (xz + wy)
    m[..., 1, 0] = 2.0 * (xy + wz)
    m[..., 1, 1] = 1.0 - 2.0 * (xx + zz)
    m[..., 1, 2] = 2.0 * (yz - wx)
    m[..., 2, 0] = 2.0 * (xz - wy)
    m[..., 2, 1] = 2.0 * (yz + wx)
    m[..., 2, 2] = 1.0 - 2.0 * (xx + yy)
    return m


def quat_angle_deg(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Geodesic angle in degrees between xyzw quaternions."""
    dot = np.clip(np.abs(np.sum(q1 * q2, axis=-1)), 0.0, 1.0)
    return np.rad2deg(2.0 * np.arccos(dot))


def raw_272_to_clip(
    raw: np.ndarray,
    face18: np.ndarray | None = None,
    intent: str = "gt",
    fps: float = 24.0,
) -> dict[str, Any]:
    """Convert raw 272-d motion array (+ optional [T,18] face) into MotionEngine payload format."""
    n = raw.shape[0]
    body_mats = rot6d_to_matrix_np(raw[:, 140:272].reshape(n, 22, 6))
    quats = matrix_to_quat_xyzw_np(body_mats)
    quats[:, :, 0] = -quats[:, :, 0]
    quats[:, :, 2] = -quats[:, :, 2]
    heading = rot6d_to_matrix_np(raw[:, 2:8])
    dyaws = np.arctan2(heading[:, 0, 2], heading[:, 2, 2])
    start_y = float(raw[0, 9]) if n > 0 else 0.0
    cx, cz, cy = 0.0, 0.0, 0.0
    frames = []
    for f in range(n):
        vx, vz = float(raw[f, 0]), float(raw[f, 1])
        c, s = float(np.cos(cy)), float(np.sin(cy))
        cx += c * vx - s * vz
        cz += s * vx + c * vz
        cy += float(dyaws[f])
        bs = face18[f, :16] if face18 is not None and f < len(face18) else np.zeros(16, dtype=np.float32)
        gz = face18[f, 16:18] if face18 is not None and f < len(face18) else np.zeros(2, dtype=np.float32)
        frames.append(
            {
                "p": [round(cx, 3), round(float(raw[f, 9]) - start_y, 3), round(cz, 3)],
                "y": round(cy, 3),
                "b": [round(float(v), 3) for v in quats[f].reshape(-1)],
                "f": [round(float(v), 3) for v in bs],
                "g": [round(float(gz[0]), 3), round(float(gz[1]), 3)],
            }
        )
    return {"type": "motion", "intent": intent, "fps": fps, "frames": frames}


def extract_clip_arrays(payload: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (quats [T, 22, 4], face [T, 16], hips [T, 3]) from a MotionEngine clip."""
    frames = payload["frames"]
    quats = np.array([np.array(fr["b"], dtype=np.float32).reshape(22, 4) for fr in frames], dtype=np.float32)
    quats /= np.maximum(np.linalg.norm(quats, axis=-1, keepdims=True), 1e-8)
    # Canonicalize hemisphere per joint over time so sign-flip checks measure true direction reversals
    for t in range(1, quats.shape[0]):
        flip = np.sum(quats[t] * quats[t - 1], axis=-1) < 0.0
        quats[t, flip] *= -1.0
    face = np.array([fr.get("f") or [0.0] * 16 for fr in frames], dtype=np.float32)
    hips = np.array([fr.get("p") or [0.0, 0.0, 0.0] for fr in frames], dtype=np.float32)
    return quats, face, hips


def analyze_clip_kinematics(payload: dict[str, Any]) -> dict[str, float]:
    """Compute per-clip kinematic, continuity, anatomical, and expressiveness metrics."""
    quats, face, hips = extract_clip_arrays(payload)
    t_len = quats.shape[0]
    if t_len < 4:
        return {}

    ang_vel = quat_angle_deg(quats[:-1], quats[1:])  # [T-1, 22]
    ang_acc = np.abs(np.diff(ang_vel, axis=0))
    ang_jerk = np.abs(np.diff(ang_vel, n=2, axis=0))

    dq = np.diff(quats, axis=0)
    sign_flip_rate = float(np.mean((dq[:-1] * dq[1:]) < -1e-9))

    even_vel = float(ang_vel[0::2].mean())
    odd_vel = float(ang_vel[1::2].mean()) if ang_vel.shape[0] > 1 else even_vel
    odd_even_ratio = float(max(even_vel, odd_vel) / max(min(even_vel, odd_vel), 1e-6))

    seams = [i for i in (15, 16, 31, 32, 47, 48) if i < ang_vel.shape[0]]
    interior = [i for i in range(ang_vel.shape[0]) if i not in seams]
    seam_vel = float(ang_vel[seams].mean()) if seams else float(ang_vel.mean())
    int_vel = float(ang_vel[interior].mean()) if interior else float(ang_vel.mean())
    seam_interior_ratio = float(seam_vel / max(int_vel, 1e-6))
    start_jump_deg = float(ang_vel[0].mean())

    # Anatomy: knee off-axis rotation error & torso forward pitch
    mats = quat_to_matrix_np(quats)
    knee_mats = mats[:, list(KNEE_JOINTS)]
    knee_off = np.sqrt(
        knee_mats[..., 0, 1] ** 2
        + knee_mats[..., 0, 2] ** 2
        + knee_mats[..., 1, 0] ** 2
        + knee_mats[..., 2, 0] ** 2
    )
    knee_off_axis_deg = float(np.rad2deg(np.arcsin(np.clip(knee_off * 0.5, 0.0, 1.0))).mean())

    torso_mats = mats[:, list(TORSO_JOINTS)]
    torso_pitch_deg = np.abs(np.rad2deg(np.arctan2(torso_mats[..., 2, 1], torso_mats[..., 1, 1])))
    torso_pitch_violation_rate = float(np.mean(torso_pitch_deg > 12.0))

    hips_acc = float(np.linalg.norm(np.diff(hips, n=2, axis=0), axis=-1).mean())

    # Upper body ROM relative to frame 0
    rom_from_0 = quat_angle_deg(quats[0:1, list(UPPER_BODY_JOINTS)], quats[:, list(UPPER_BODY_JOINTS)])
    upper_body_rom_deg = float(rom_from_0.max(axis=0).mean())

    face_jerk = float(np.abs(np.diff(face, n=2, axis=0)).mean()) if face.shape[0] >= 4 else 0.0
    finite_ok = float(
        np.isfinite(quats).all() and np.isfinite(face).all() and np.isfinite(hips).all()
    )
    payload_kb = len(json.dumps(payload, separators=(",", ":"))) / 1024.0

    return {
        "ang_vel_deg": float(ang_vel.mean()),
        "ang_acc_deg": float(ang_acc.mean()),
        "ang_jerk_deg": float(ang_jerk.mean()),
        "ang_jerk_p95_deg": float(np.percentile(ang_jerk, 95)),
        "sign_flip_rate": sign_flip_rate,
        "odd_even_ratio": odd_even_ratio,
        "seam_interior_ratio": seam_interior_ratio,
        "start_jump_deg": start_jump_deg,
        "knee_off_axis_deg": knee_off_axis_deg,
        "torso_pitch_violation_rate": torso_pitch_violation_rate,
        "hips_acc": hips_acc,
        "upper_body_rom_deg": upper_body_rom_deg,
        "face_jerk": face_jerk,
        "payload_kb": float(payload_kb),
        "finite_ok": finite_ok,
    }


def trajectory_distance_deg(payload_a: dict[str, Any], payload_b: dict[str, Any]) -> float:
    """Mean per-frame quaternion angle difference between two clips."""
    qa, _, _ = extract_clip_arrays(payload_a)
    qb, _, _ = extract_clip_arrays(payload_b)
    n = min(qa.shape[0], qb.shape[0])
    if n == 0:
        return 0.0
    return float(quat_angle_deg(qa[:n], qb[:n]).mean())


def audio_energy_motion_corr(payload: dict[str, Any], wav_path: Path | str) -> float:
    """Pearson correlation between audio speech envelope and upper-body angular velocity."""
    quats, _, _ = extract_clip_arrays(payload)
    n = quats.shape[0]
    if n < 8:
        return 0.0
    ang_vel = quat_angle_deg(quats[:-1, list(UPPER_BODY_JOINTS)], quats[1:, list(UPPER_BODY_JOINTS)]).mean(axis=-1)
    aud = extract_audio_prosody_30fps(wav_path, target_frames=max(8, int(round(n * 30.0 / 24.0))), fps=30.0)
    # Resample audio energy (log_rms col 12 + flux col 13) to n - 1 frames
    env_30 = 0.6 * aud[:, 12] + 0.4 * aud[:, 13]
    env = np.interp(
        np.linspace(0.0, 1.0, ang_vel.shape[0]),
        np.linspace(0.0, 1.0, env_30.shape[0]),
        env_30,
    )
    if float(env.std()) < 1e-6 or float(ang_vel.std()) < 1e-6:
        return 0.0
    corr = float(np.corrcoef(env, ang_vel)[0, 1])
    return 0.0 if not np.isfinite(corr) else corr


def _clamp_score(val: float) -> float:
    return round(float(np.clip(val, 0.0, 100.0)), 1)


def score_model(metrics: dict[str, float]) -> dict[str, Any]:
    """Compute strict GT-calibrated 6-dimensional 0..100 scorecard and PASS/FAIL release gates."""
    jerk = metrics.get("ang_jerk_deg", 2.0)
    jerk_p95 = metrics.get("ang_jerk_p95_deg", 5.0)
    flip = metrics.get("sign_flip_rate", 0.5)
    odd_even = metrics.get("odd_even_ratio", 1.5)
    seam = metrics.get("seam_interior_ratio", 1.5)
    start_jump = metrics.get("start_jump_deg", 5.0)
    knee = metrics.get("knee_off_axis_deg", 5.0)
    torso_viol = metrics.get("torso_pitch_violation_rate", 0.1)
    hips_acc = metrics.get("hips_acc", 0.01)
    rom = metrics.get("upper_body_rom_deg", 0.0)
    seed_div = metrics.get("seed_diversity_deg", 0.0)
    intent_sep = metrics.get("intent_separability_deg", 0.0)
    audio_delta = metrics.get("audio_delta_deg", 0.0)
    audio_corr = metrics.get("audio_energy_corr", 0.0)
    face_jerk = metrics.get("face_jerk", 0.01)
    latency_ms = metrics.get("gen_latency_ms", 0.0)
    payload_kb = metrics.get("payload_kb", 30.0)
    finite_ok = metrics.get("finite_ok", 1.0) >= 0.99

    # 1. Smoothness & Anti-Jitter (30%) — strictly calibrated to GT BEAT2 (jerk~0.17, p95~0.45, flip~0.10, odd/even~1.06)
    s_jerk = 100.0 * np.exp(-max(0.0, jerk - 0.20) / 0.28)
    s_p95 = 100.0 * np.exp(-max(0.0, jerk_p95 - 0.55) / 0.65)
    s_flip = 100.0 * np.exp(-max(0.0, flip - 0.14) / 0.10)
    s_odd = 100.0 * np.exp(-max(0.0, odd_even - 1.06) / 0.15)
    smoothness_score = _clamp_score(0.35 * s_jerk + 0.15 * s_p95 + 0.30 * s_flip + 0.20 * s_odd)

    # 2. Chunk & Transition Continuity (15%)
    s_seam = 100.0 * np.exp(-abs(seam - 1.0) / 0.25)
    s_start = 100.0 * np.exp(-max(0.0, start_jump - 1.5) / 3.0)
    continuity_score = _clamp_score(0.65 * s_seam + 0.35 * s_start)

    # 3. Physical & Anatomical Plausibility (20%)
    s_knee = 100.0 * np.exp(-max(0.0, knee - 1.5) / 5.0)
    s_torso = 100.0 * np.exp(-torso_viol / 0.10)
    s_hips = 100.0 * np.exp(-max(0.0, hips_acc - 0.004) / 0.008)
    anatomy_score = _clamp_score(0.45 * s_knee + 0.35 * s_torso + 0.20 * s_hips)

    # 4. Expressiveness & Anti-Collapse (15%)
    if rom < 4.0:
        s_rom = 25.0 * (rom / 4.0)
    elif rom <= 28.0:
        s_rom = 100.0
    else:
        s_rom = 100.0 * np.exp(-(rom - 28.0) / 22.0)
    s_div = 100.0 if seed_div >= 0.5 else 40.0 + 60.0 * (seed_div / 0.5)
    expressiveness_score = _clamp_score(0.70 * s_rom + 0.30 * s_div)

    # 5. Multimodal Alignment (15%)
    s_intent = 100.0 * min(1.0, intent_sep / 4.0)
    s_face = 100.0 * np.exp(-max(0.0, face_jerk - 0.0035) / 0.0030)
    s_audio = 100.0 * min(1.0, audio_delta / 1.5) if audio_delta > 0 else 0.0
    s_corr = 100.0 * min(1.0, max(0.0, audio_corr) / 0.20)
    if audio_delta > 0 or audio_corr != 0:
        alignment_score = _clamp_score(0.35 * s_intent + 0.25 * s_face + 0.20 * s_audio + 0.20 * s_corr)
    else:
        alignment_score = _clamp_score(0.55 * s_intent + 0.45 * s_face)

    # 6. Runtime Budget (5%)
    s_lat = 100.0 if latency_ms <= 200.0 else 100.0 * np.exp(-(latency_ms - 200.0) / 300.0)
    s_kb = 100.0 if payload_kb <= 55.0 else 100.0 * np.exp(-(payload_kb - 55.0) / 20.0)
    runtime_score = _clamp_score((0.5 * s_lat + 0.5 * s_kb) if finite_ok else 0.0)

    gates = {
        "anti_jitter": jerk <= 0.30 and jerk_p95 <= 0.90 and flip <= 0.22,
        "odd_even_ringing": odd_even <= 1.12,
        "face_smooth": face_jerk <= 0.0040,
        "seam_continuity": 0.85 <= seam <= 1.15,
        "anatomy": knee <= 2.5 and torso_viol <= 0.05,
        "anti_freeze": rom >= 4.0,
        "runtime_budget": finite_ok and payload_kb < 64.0 and latency_ms <= 250.0,
    }

    raw_overall = (
        0.30 * smoothness_score
        + 0.15 * continuity_score
        + 0.20 * anatomy_score
        + 0.15 * expressiveness_score
        + 0.15 * alignment_score
        + 0.05 * runtime_score
    )
    gate_ratio = sum(1 for v in gates.values() if v) / float(len(gates))
    overall = raw_overall * (0.70 + 0.30 * gate_ratio)
    if not gates["anti_jitter"] or not gates["odd_even_ringing"]:
        overall = min(overall, 58.0)

    return {
        "overall_score": round(float(overall), 1),
        "dimensions": {
            "smoothness_30": smoothness_score,
            "continuity_15": continuity_score,
            "anatomy_20": anatomy_score,
            "expressiveness_15": expressiveness_score,
            "alignment_15": alignment_score,
            "runtime_5": runtime_score,
        },
        "gates": gates,
        "all_gates_passed": all(gates.values()),
    }
