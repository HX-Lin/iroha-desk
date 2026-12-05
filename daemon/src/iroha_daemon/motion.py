from __future__ import annotations

import asyncio
import time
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


class MotionEngine:
    """Pure-ONNX CPU full-body + BEAT2 facial expression engine (0 VRAM, lazy load, idle unload)."""

    def __init__(self, runtime_dir: Path, idle_unload_sec: float = 180.0) -> None:
        self.runtime_dir = runtime_dir
        self.onnx_path = runtime_dir / "motion_jepa_joint.onnx"
        self.bank_path = runtime_dir / "motion_runtime_bank.npz"
        self.idle_unload_sec = idle_unload_sec

        self._lock = asyncio.Lock()
        self._sess: ort.InferenceSession | None = None
        self._bank: dict[str, np.ndarray] | None = None
        self._intent_idx: dict[str, int] = {}
        self._last_used: float = 0.0

    @property
    def is_available(self) -> bool:
        return self.onnx_path.exists() and self.bank_path.exists()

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
        opts.intra_op_num_threads = 2
        opts.inter_op_num_threads = 1
        self._sess = ort.InferenceSession(str(self.onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
        with np.load(self.bank_path) as data:
            self._bank = {k: data[k] for k in data.files}
        names = [str(x) for x in self._bank["intent_names"].tolist()]
        self._intent_idx = {n: i for i, n in enumerate(names)}

    def _generate_sync(self, intent: str, n_frames: int, seed: int) -> dict | None:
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
        start_hips_y = float(self._bank["start_hips_y"][0])
        text_emb = self._bank["text_embs"][idx : idx + 1].astype(np.float32)
        goal = self._bank["goals"][idx : idx + 1].astype(np.float32)
        z_seq = self._bank["z_ref_seqs"][idx].astype(np.float32)  # [M, 8, 192]

        fut_frames = 32
        ctx_frames = standing_norm.shape[0]
        stride = fut_frames // 2
        n_fut_tok = z_seq.shape[1]
        d_model = z_seq.shape[2]
        rng = np.random.default_rng(seed)

        total_len = ((n_frames + stride - 1) // stride) * stride + fut_frames
        accum_motion = np.zeros((total_len, 272), dtype=np.float32)
        accum_fc = np.zeros((total_len, 4), dtype=np.float32)
        accum_bs = np.zeros((total_len, 16), dtype=np.float32)
        accum_gz = np.zeros((total_len, 2), dtype=np.float32)
        accum_w = np.zeros((total_len, 1), dtype=np.float32)

        fade_w = np.linspace(0.0, 1.0, stride, dtype=np.float32)
        cos_in = (0.5 * (1.0 - np.cos(np.pi * fade_w)))[:, None]
        cos_out = 1.0 - cos_in

        ctx = standing_norm.copy()
        pos = 0
        chunk_idx = 0
        while pos < n_frames:
            z_ref_k = z_seq[min(chunk_idx, z_seq.shape[0] - 1) : min(chunk_idx, z_seq.shape[0] - 1) + 1]
            noise = rng.standard_normal((1, n_fut_tok, d_model)).astype(np.float32)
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
            chunk_m = pred_norm[0]
            w = np.ones((fut_frames, 1), dtype=np.float32)
            if pos > 0:
                w[:stride] = cos_in
            w[stride:] = cos_out

            accum_motion[pos : pos + fut_frames] += chunk_m * w
            accum_fc[pos : pos + fut_frames] += fc_prob[0] * w
            accum_bs[pos : pos + fut_frames] += bs_prob[0] * w
            accum_gz[pos : pos + fut_frames] += gz_pred[0] * w
            accum_w[pos : pos + fut_frames] += w

            blended_end = accum_motion[pos + stride - ctx_frames : pos + stride] / np.maximum(
                accum_w[pos + stride - ctx_frames : pos + stride], 1e-6
            )
            ctx = blended_end if blended_end.shape[0] == ctx_frames else chunk_m[-ctx_frames:]
            pos += stride
            chunk_idx += 1

        w_den = np.maximum(accum_w[:n_frames], 1e-6)
        out_norm = accum_motion[:n_frames] / w_den
        out_fc = accum_fc[:n_frames] / w_den
        out_bs = np.clip(accum_bs[:n_frames] / w_den, 0.0, 1.0)
        out_gz = np.clip(accum_gz[:n_frames] / w_den, -0.35, 0.35)

        k_fade = min(6, n_frames)
        for i in range(k_fade):
            a = float(i + 1) / float(k_fade + 1)
            out_norm[i] = (1.0 - a) * standing_norm[-1] + a * out_norm[i]

        out_raw = out_norm * std[None, :] + mean[None, :]
        out_raw = _apply_biomechanical_constraints(out_raw, out_fc)

        heading_mats = _rot6d_to_matrix_np(out_raw[:, 2:8])
        dyaws = np.arctan2(heading_mats[:, 0, 2], heading_mats[:, 2, 2])
        body_mats = _rot6d_to_matrix_np(out_raw[:, 140:272].reshape(n_frames, 22, 6))
        body_quats = _matrix_to_quat_xyzw(body_mats)
        body_quats[:, :, 0] = -body_quats[:, :, 0]
        body_quats[:, :, 2] = -body_quats[:, :, 2]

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
            "fps": 24.0,
            "bone_names": list(SMPL22_TO_VRM_BONES),
            "face_names": list(VROID_FACE_16_NAMES),
            "frames": frames_out,
        }

    async def generate(self, intent: str, n_frames: int = 64, seed: int | None = None) -> dict | None:
        if not self.is_available:
            return None
        s = seed if seed is not None else int(time.time() * 1000) % 100000
        async with self._lock:
            return await asyncio.to_thread(self._generate_sync, intent, n_frames, s)

    async def unload(self) -> bool:
        async with self._lock:
            was_loaded = self.is_loaded
            self._sess = None
            self._bank = None
            self._intent_idx.clear()
            return was_loaded

    async def maybe_unload_idle(self) -> bool:
        if not self.is_loaded or self.idle_unload_sec <= 0:
            return False
        if (time.monotonic() - self._last_used) >= self.idle_unload_sec:
            return await self.unload()
        return False
