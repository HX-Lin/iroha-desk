from __future__ import annotations

import numpy as np
import torch

# Exact 1-to-1 ordering of the 22 SMPL joints in 272-dim HumanML3D -> VRM Humanoid bones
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

# SMPL foot & toe joint indices for contact / foot-skating regularization
SMPL_FOOT_JOINTS: tuple[int, ...] = (7, 10, 8, 11)  # LeftFoot, LeftToes, RightFoot, RightToes


def rot6d_to_matrix(rot6d: torch.Tensor) -> torch.Tensor:
    """Convert 6D rotation representation [..., 6] to orthonormal 3x3 rotation matrices [..., 3, 3]."""
    a1 = rot6d[..., 0:3]
    a2 = rot6d[..., 3:6]
    b1 = a1 / (torch.linalg.norm(a1, dim=-1, keepdim=True) + 1e-8)
    proj = torch.sum(b1 * a2, dim=-1, keepdim=True) * b1
    b2 = a2 - proj
    b2 = b2 / (torch.linalg.norm(b2, dim=-1, keepdim=True) + 1e-8)
    b3 = torch.cross(b1, b2, dim=-1)
    return torch.stack((b1, b2, b3), dim=-2)


def matrix_to_quat_xyzw(mat: np.ndarray) -> np.ndarray:
    """Convert rotation matrix [..., 3, 3] to unit quaternion [..., 4] in (x, y, z, w) order for Godot."""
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


def motion272_to_vrm_pose(frame_272: np.ndarray) -> dict[str, object]:
    """Convert unnormalized 272-dim HumanML3D frame into Godot VRM pose dictionary."""
    arr = np.asarray(frame_272, dtype=np.float32)
    root_vel_xz = arr[0:2]
    heading_6d = torch.from_numpy(arr[2:8]).unsqueeze(0)
    heading_mat = rot6d_to_matrix(heading_6d)[0].numpy()
    delta_yaw_rad = float(np.arctan2(heading_mat[0, 2], heading_mat[2, 2]))

    rot6d = torch.from_numpy(arr[140:272].reshape(22, 6))
    mats = rot6d_to_matrix(rot6d).numpy()
    quats = matrix_to_quat_xyzw(mats)
    # Conjugate from +Z-facing SMPL space into -Z-facing VRM space: C = diag(-1, 1, -1) -> (-qx, qy, -qz, qw)
    quats[:, 0] = -quats[:, 0]
    quats[:, 2] = -quats[:, 2]

    hips_y = float(arr[9])
    return {
        "root_vel_xz": [float(root_vel_xz[0]), float(root_vel_xz[1])],
        "delta_yaw_rad": delta_yaw_rad,
        "hips_y": hips_y,
        "bones": {name: quats[idx].tolist() for idx, name in enumerate(SMPL22_TO_VRM_BONES)},
    }


def enforce_anatomical_leg_dof(raw_272: np.ndarray) -> np.ndarray:
    """Project SMPL knees onto 1-DOF flexion hinge (Rx) and enforce narrow-stance feminine hip alignment."""
    out = np.asarray(raw_272, dtype=np.float32).copy()
    t_len = out.shape[0]
    mats = rot6d_to_matrix(torch.from_numpy(out[:, 140:272].reshape(t_len, 22, 6))).numpy()

    # 1. Pure 1-DOF knee hinge (LeftLowerLeg=4, RightLowerLeg=5): eliminate SMPL varus/valgus rz & twist ry
    rx_min = float(np.deg2rad(-8.0))
    rx_max = float(np.deg2rad(145.0))
    for j_knee in (4, 5):
        r_k = mats[:, j_knee]
        rx = np.clip(np.arctan2(r_k[:, 2, 1], r_k[:, 1, 1]), rx_min, rx_max)
        c, s = np.cos(rx), np.sin(rx)
        r_pure = np.zeros((t_len, 3, 3), dtype=np.float32)
        r_pure[:, 0, 0] = 1.0
        r_pure[:, 1, 1] = c
        r_pure[:, 1, 2] = -s
        r_pure[:, 2, 1] = s
        r_pure[:, 2, 2] = c
        mats[:, j_knee] = r_pure

    # 2. Narrow-stance thigh abduction & inward cross-leg clearance
    upright = out[:, 9] > 0.74
    sin_up = float(np.sin(np.deg2rad(4.5)))
    sin_sq = float(np.sin(np.deg2rad(11.0)))
    max_sin = np.where(upright, sin_up, sin_sq).astype(np.float32)
    min_in_x = -float(np.sin(np.deg2rad(3.5)))

    for j_hip, sign_out in ((1, 1.0), (2, -1.0)):
        r_h = mats[:, j_hip]
        d = -r_h[:, :, 1]  # hip -> knee unit vector in Hips frame
        out_x = d[:, 0] * sign_out
        over = (out_x > max_sin) | (out_x < min_in_x)
        if np.any(over):
            d_o = d[over]
            target_ox = np.clip(out_x[over], min_in_x, max_sin[over])
            d_t = d_o.copy()
            d_t[:, 0] = sign_out * target_ox
            yz_scale = np.sqrt(np.maximum(1.0 - target_ox * target_ox, 1e-6))[:, None]
            yz_norm = np.maximum(np.linalg.norm(d_o[:, 1:3], axis=-1, keepdims=True), 1e-6)
            d_t[:, 1:3] = d_o[:, 1:3] * (yz_scale / yz_norm)
            v = np.cross(d_o, d_t)
            c_dot = np.sum(d_o * d_t, axis=-1)
            valid = (1.0 + c_dot) > 1e-5
            if np.any(valid):
                idx_v = np.flatnonzero(over)[valid]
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

    out[:, 140:272] = mats[:, :, :2, :].reshape(t_len, 132)
    return out


def enforce_arm_torso_clearance(raw_272: np.ndarray) -> np.ndarray:
    """Keep upper arms and wide sleeves outside torso, front keytar, and head."""
    out = np.asarray(raw_272, dtype=np.float32).copy()
    t_len = out.shape[0]
    mats = rot6d_to_matrix(torch.from_numpy(out[:, 140:272].reshape(t_len, 22, 6))).numpy()

    for j_arm, sign_out in ((16, 1.0), (17, -1.0)):
        r_a = mats[:, j_arm]
        u = sign_out * r_a[:, :, 0]  # unit shoulder -> elbow vector in Shoulder frame
        out_x = u[:, 0] * sign_out
        min_out_x = np.where(
            u[:, 1] >= 0.55,
            0.14,
            np.where(u[:, 2] >= 0.45, -0.05, 0.16),
        ).astype(np.float32)
        over = out_x < min_out_x
        if np.any(over):
            u_o = u[over]
            tgt_ox = min_out_x[over]
            u_t = u_o.copy()
            u_t[:, 0] = sign_out * tgt_ox
            yz_scale = np.sqrt(np.maximum(1.0 - tgt_ox * tgt_ox, 1e-6))[:, None]
            yz_norm = np.maximum(np.linalg.norm(u_o[:, 1:3], axis=-1, keepdims=True), 1e-6)
            u_t[:, 1:3] = u_o[:, 1:3] * (yz_scale / yz_norm)
            v = np.cross(u_o, u_t)
            c_dot = np.sum(u_o * u_t, axis=-1)
            valid = (1.0 + c_dot) > 1e-5
            if np.any(valid):
                idx_v = np.flatnonzero(over)[valid]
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
    return out
