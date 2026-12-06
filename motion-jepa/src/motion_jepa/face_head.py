from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Exact 51 ARKit blendshape names matching H-Liu1997/BEAT2_Tools/mat_final.npy (51, 103)
ARKIT_51_NAMES: tuple[str, ...] = (
    "browDownLeft",
    "browDownRight",
    "browInnerUp",
    "browOuterUpLeft",
    "browOuterUpRight",
    "cheekPuff",
    "cheekSquintLeft",
    "cheekSquintRight",
    "eyeBlinkLeft",
    "eyeBlinkRight",
    "eyeLookDownLeft",
    "eyeLookDownRight",
    "eyeLookInLeft",
    "eyeLookInRight",
    "eyeLookOutLeft",
    "eyeLookOutRight",
    "eyeLookUpLeft",
    "eyeLookUpRight",
    "eyeSquintLeft",
    "eyeSquintRight",
    "eyeWideLeft",
    "eyeWideRight",
    "jawForward",
    "jawLeft",
    "jawOpen",
    "jawRight",
    "mouthClose",
    "mouthDimpleLeft",
    "mouthDimpleRight",
    "mouthFrownLeft",
    "mouthFrownRight",
    "mouthFunnel",
    "mouthLeft",
    "mouthLowerDownLeft",
    "mouthLowerDownRight",
    "mouthPressLeft",
    "mouthPressRight",
    "mouthPucker",
    "mouthRight",
    "mouthRollLower",
    "mouthRollUpper",
    "mouthShrugLower",
    "mouthShrugUpper",
    "mouthSmileLeft",
    "mouthSmileRight",
    "mouthStretchLeft",
    "mouthStretchRight",
    "mouthUpperUpLeft",
    "mouthUpperUpRight",
    "noseSneerLeft",
    "noseSneerRight",
)

_ARKIT_IDX: dict[str, int] = {name: i for i, name in enumerate(ARKIT_51_NAMES)}

# Exact 16 VRoid blendshape targets present in iroha.vrm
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

SMPL22_PARENTS: tuple[int, ...] = (
    -1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19
)


def compute_flame_pinv(mat_final: np.ndarray) -> np.ndarray:
    """Compute pseudoinverse (103, 51) mapping FLAME-103 -> ARKit-51."""
    return np.linalg.pinv(np.asarray(mat_final, dtype=np.float32)).astype(np.float32)


def flame103_to_arkit51(flame103: np.ndarray, pinv_mat: np.ndarray) -> np.ndarray:
    """Project FLAME [..., 103] ([exp100, jaw3]) into ARKit-51 weights in [0, 1]."""
    return np.clip(np.asarray(flame103, dtype=np.float32) @ pinv_mat, 0.0, 1.0).astype(np.float32)


def arkit51_to_vroid18(arkit51: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Map ARKit-51 [..., 51] -> (vroid_bs [..., 16] in [0, 1], gaze_xy [..., 2] in [-0.35, 0.35])."""
    a = np.asarray(arkit51, dtype=np.float32)
    g = lambda name: a[..., _ARKIT_IDX[name]]

    vroid = np.stack(
        [
            g("eyeBlinkLeft"),
            g("eyeBlinkRight"),
            0.65 * g("cheekSquintLeft") + 0.35 * g("eyeSquintLeft"),
            0.65 * g("cheekSquintRight") + 0.35 * g("eyeSquintRight"),
            0.50 * (g("eyeWideLeft") + g("eyeWideRight")),
            0.35 * (g("browDownLeft") + g("browDownRight")) + 0.15 * (g("noseSneerLeft") + g("noseSneerRight")),
            0.65 * g("browInnerUp") + 0.175 * (g("mouthFrownLeft") + g("mouthFrownRight")),
            0.50 * (g("browOuterUpLeft") + g("browOuterUpRight")),
            0.55 * g("browInnerUp") + 0.225 * (g("browOuterUpLeft") + g("browOuterUpRight")),
            0.50 * (g("browDownLeft") + g("browDownRight")),
            g("browInnerUp"),
            0.25 * (g("mouthSmileLeft") + g("mouthSmileRight")) + 0.25 * (g("browOuterUpLeft") + g("browOuterUpRight")),
            0.50 * (g("mouthSmileLeft") + g("mouthSmileRight")),
            0.50 * (g("mouthFrownLeft") + g("mouthFrownRight")),
            0.30 * (g("mouthSmileLeft") + g("mouthSmileRight")) + 0.20 * (g("mouthDimpleLeft") + g("mouthDimpleRight")),
            0.60 * g("jawOpen") + 0.40 * g("mouthFunnel"),
        ],
        axis=-1,
    )
    vroid = np.clip(vroid, 0.0, 1.0).astype(np.float32)

    gaze_yaw = 0.35 * 0.5 * ((g("eyeLookOutLeft") - g("eyeLookInLeft")) + (g("eyeLookInRight") - g("eyeLookOutRight")))
    gaze_pitch = 0.30 * 0.5 * ((g("eyeLookUpLeft") - g("eyeLookDownLeft")) + (g("eyeLookUpRight") - g("eyeLookDownRight")))
    gaze = np.clip(np.stack([gaze_yaw, gaze_pitch], axis=-1), -0.35, 0.35).astype(np.float32)
    return vroid, gaze


def _axis_angle_to_matrix(aa: np.ndarray) -> np.ndarray:
    """Vectorized Rodrigues formula: [..., 3] -> [..., 3, 3]."""
    aa_f = np.asarray(aa, dtype=np.float32)
    orig_shape = aa_f.shape[:-1]
    v = aa_f.reshape(-1, 3)
    theta = np.linalg.norm(v, axis=-1, keepdims=True)
    small = theta[..., 0] < 1e-6

    axis = np.where(theta > 1e-6, v / np.maximum(theta, 1e-6), 0.0)
    kx, ky, kz = axis[:, 0], axis[:, 1], axis[:, 2]
    zero = np.zeros_like(kx)
    k_mat = np.stack(
        [
            np.stack([zero, -kz, ky], axis=-1),
            np.stack([kz, zero, -kx], axis=-1),
            np.stack([-ky, kx, zero], axis=-1),
        ],
        axis=-2,
    )
    eye = np.broadcast_to(np.eye(3, dtype=np.float32), k_mat.shape).copy()
    sin_t = np.sin(theta)[:, :, None]
    cos_t = np.cos(theta)[:, :, None]
    mats = eye + sin_t * k_mat + (1.0 - cos_t) * (k_mat @ k_mat)

    if np.any(small):
        vs = v[small]
        ks = np.zeros((vs.shape[0], 3, 3), dtype=np.float32)
        ks[:, 0, 1] = -vs[:, 2]
        ks[:, 0, 2] = vs[:, 1]
        ks[:, 1, 0] = vs[:, 2]
        ks[:, 1, 2] = -vs[:, 0]
        ks[:, 2, 0] = -vs[:, 1]
        ks[:, 2, 1] = vs[:, 0]
        mats[small] = np.eye(3, dtype=np.float32) + ks

    return mats.reshape(*orig_shape, 3, 3)


def beat2_smplx_to_272(
    poses: np.ndarray,
    trans: np.ndarray,
    mean_272: np.ndarray,
    skeleton_offsets: np.ndarray | None = None,
    trans_scale: float = 1.0,
) -> np.ndarray:
    """Convert BEAT2 SMPL-X poses [T, 165] + trans [T, 3] into 272-dim HumanML3D motion [T, 272]."""
    t_len = poses.shape[0]
    aa22 = np.asarray(poses[:, :66], dtype=np.float32).reshape(t_len, 22, 3)
    tr = np.asarray(trans, dtype=np.float32) * float(trans_scale)
    mats = _axis_angle_to_matrix(aa22)  # [T, 22, 3, 3]

    # Extract root heading yaw & normalize joint 0 into +Z-facing heading frame
    r_root = mats[:, 0]
    yaw = np.arctan2(r_root[:, 0, 2], r_root[:, 2, 2])
    c_neg, s_neg = np.cos(-yaw), np.sin(-yaw)
    ry_neg = np.zeros((t_len, 3, 3), dtype=np.float32)
    ry_neg[:, 0, 0] = c_neg
    ry_neg[:, 0, 2] = s_neg
    ry_neg[:, 1, 1] = 1.0
    ry_neg[:, 2, 0] = -s_neg
    ry_neg[:, 2, 2] = c_neg
    mats[:, 0] = ry_neg @ r_root

    # Root planar velocity in local heading frame & delta heading 6D
    out = np.zeros((t_len, 272), dtype=np.float32)
    if t_len >= 2:
        dxz = tr[1:, [0, 2]] - tr[:-1, [0, 2]]
        c_h = np.cos(-yaw[:-1])
        s_h = np.sin(-yaw[:-1])
        out[1:, 0] = c_h * dxz[:, 0] + s_h * dxz[:, 1]
        out[1:, 1] = -s_h * dxz[:, 0] + c_h * dxz[:, 1]
        dyaw = np.arctan2(np.sin(yaw[1:] - yaw[:-1]), np.cos(yaw[1:] - yaw[:-1]))
    else:
        dyaw = np.zeros((0,), dtype=np.float32)

    dyaw_all = np.zeros((t_len,), dtype=np.float32)
    if t_len >= 2:
        dyaw_all[1:] = dyaw
    cd, sd = np.cos(dyaw_all), np.sin(dyaw_all)
    out[:, 2] = cd
    out[:, 4] = sd
    out[:, 6] = 1.0

    # Forward kinematics using custom model skeleton offsets if provided, else HumanML3D Mean.npy
    if skeleton_offsets is not None:
        offsets = np.asarray(skeleton_offsets, dtype=np.float32).reshape(22, 3)
    else:
        pos_mean = np.asarray(mean_272[8:74], dtype=np.float32).reshape(22, 3)
        offsets = np.zeros((22, 3), dtype=np.float32)
        for j in range(1, 22):
            offsets[j] = pos_mean[j] - pos_mean[SMPL22_PARENTS[j]]

    g_rot = np.zeros((t_len, 22, 3, 3), dtype=np.float32)
    pos = np.zeros((t_len, 22, 3), dtype=np.float32)
    g_rot[:, 0] = mats[:, 0]
    for j in range(1, 22):
        p = SMPL22_PARENTS[j]
        g_rot[:, j] = g_rot[:, p] @ mats[:, j]
        pos[:, j] = pos[:, p] + np.einsum("tij,j->ti", g_rot[:, p], offsets[j])

    min_foot_y = float(np.percentile(np.minimum(pos[:, 7, 1], pos[:, 8, 1]), 5))
    pos[:, :, 1] += 0.06 - min_foot_y

    vel = np.zeros_like(pos)
    if t_len >= 2:
        vel[1:] = pos[1:] - pos[:-1]

    out[:, 8:74] = pos.reshape(t_len, 66)
    out[:, 74:140] = vel.reshape(t_len, 66)
    out[:, 140:272] = mats[:, :, :2, :].reshape(t_len, 132)
    return out


@dataclass(slots=True)
class FaceHeadConfig:
    body_dim: int = 192
    text_dim: int = 384
    d_face: int = 96
    n_heads: int = 4
    n_layers: int = 2
    fut_frames: int = 32
    patch_size: int = 4
    n_vroid_bs: int = 16
    n_gaze: int = 2
    n_flame: int = 103
    dropout: float = 0.05


class _FaceCrossBlock(nn.Module):
    """Lightweight pre-norm self-attn + text cross-attn block (ONNX-friendly)."""

    def __init__(self, d_face: int, n_heads: int, dropout: float = 0.05) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_face)
        self.self_attn = nn.MultiheadAttention(d_face, n_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(d_face)
        self.cross_attn = nn.MultiheadAttention(d_face, n_heads, dropout=dropout, batch_first=True)
        self.norm3 = nn.LayerNorm(d_face)
        self.mlp = nn.Sequential(
            nn.Linear(d_face, d_face * 3),
            nn.GELU(),
            nn.Linear(d_face * 3, d_face),
        )

    def forward(self, x: torch.Tensor, text_kv: torch.Tensor) -> torch.Tensor:
        h1 = self.norm1(x)
        s_out, _ = self.self_attn(h1, h1, h1, need_weights=False)
        x = x + s_out

        h2 = self.norm2(x)
        c_out, _ = self.cross_attn(h2, text_kv, text_kv, need_weights=False)
        x = x + c_out

        x = x + self.mlp(self.norm3(x))
        return x


class FacialExpressionHead(nn.Module):
    """Predicts synchronized VRoid-16 blendshapes + 2D eye gaze from body JEPA latent z_fut."""

    def __init__(self, cfg: FaceHeadConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or FaceHeadConfig()
        d = self.cfg.d_face
        n_tok = self.cfg.fut_frames // self.cfg.patch_size

        self.z_proj = nn.Linear(self.cfg.body_dim, d)
        self.pos_emb = nn.Parameter(torch.randn(1, n_tok, d) * 0.02)
        self.text_kv_proj = nn.Sequential(
            nn.Linear(self.cfg.text_dim, d * 2),
            nn.GELU(),
            nn.Linear(d * 2, 2 * d),
        )
        self.text_bias_proj = nn.Linear(self.cfg.text_dim, d)
        self.blocks = nn.ModuleList(
            [_FaceCrossBlock(d, self.cfg.n_heads, self.cfg.dropout) for _ in range(self.cfg.n_layers)]
        )
        self.norm = nn.LayerNorm(d)
        self.upsample = nn.Linear(d, self.cfg.patch_size * d)
        self.refine = nn.Sequential(
            nn.Conv1d(d, d, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(d, d, kernel_size=3, padding=1),
            nn.GELU(),
        )
        self.vroid_head = nn.Linear(d, self.cfg.n_vroid_bs)
        self.gaze_head = nn.Linear(d, self.cfg.n_gaze)
        self.flame_aux_head = nn.Linear(d, self.cfg.n_flame)

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(
        self, z_fut: torch.Tensor, text_emb: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b, n_tok, _ = z_fut.shape
        d = self.cfg.d_face
        h = self.z_proj(z_fut) + self.pos_emb[:, :n_tok] + self.text_bias_proj(text_emb).unsqueeze(1)
        text_kv = self.text_kv_proj(text_emb).view(b, 2, d)
        for blk in self.blocks:
            h = blk(h, text_kv)
        h = self.norm(h)
        up = self.upsample(h).reshape(b, n_tok * self.cfg.patch_size, d)
        feat = up + self.refine(up.transpose(1, 2)).transpose(1, 2)

        vroid_bs = torch.sigmoid(self.vroid_head(feat))
        gaze_xy = 0.35 * torch.tanh(self.gaze_head(feat))
        flame_pred = self.flame_aux_head(feat)
        return vroid_bs, gaze_xy, flame_pred
