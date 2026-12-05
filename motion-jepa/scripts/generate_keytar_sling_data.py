#!/usr/bin/env python3
"""Synthesize diverse 30 FPS keytar-sling (front<->back) HOI sequences for Motion-JEPA V4.2."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

from motion_jepa.retarget import rot6d_to_matrix

# SMPL-22 parent indices matching SMPL22_TO_VRM_BONES
SMPL22_PARENTS: tuple[int, ...] = (
    -1,  # 0 Hips
    0,   # 1 LeftUpperLeg
    0,   # 2 RightUpperLeg
    0,   # 3 Spine
    1,   # 4 LeftLowerLeg
    2,   # 5 RightLowerLeg
    3,   # 6 Chest
    4,   # 7 LeftFoot
    5,   # 8 RightFoot
    6,   # 9 UpperChest
    7,   # 10 LeftToes
    8,   # 11 RightToes
    9,   # 12 Neck
    9,   # 13 LeftShoulder
    9,   # 14 RightShoulder
    12,  # 15 Head
    13,  # 16 LeftUpperArm
    14,  # 17 RightUpperArm
    16,  # 18 LeftLowerArm
    17,  # 19 RightLowerArm
    18,  # 20 LeftHand
    19,  # 21 RightHand
)

BACK_CAPTIONS: list[str] = [
    "a woman grabs her keytar at her chest and slings it smoothly onto her back before dancing",
    "she holds the keytar with both hands and swings it around her right side onto her back",
    "a woman takes her keytar off her chest and straps it behind her back",
    "she twists her torso and moves her keytar to her back ready to dance",
    "a woman gracefully slings her keyboard guitar onto her back",
    "she reaches for her keytar and slides it smoothly behind her back",
]

FRONT_CAPTIONS: list[str] = [
    "a woman reaches behind her back and swings her keytar smoothly back to her chest",
    "she grabs the keytar from her back and brings it around her right side to play",
    "a woman pulls her keytar from behind her back back onto her chest",
    "she reaches back with her right hand and swings the keytar to the front",
    "a woman smoothly returns her keyboard guitar from her back to her chest",
    "she brings her keytar around her right hip back to playing position",
]


def _euler_xyz(rx: float, ry: float, rz: float) -> np.ndarray:
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    rx_m = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=np.float64)
    ry_m = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float64)
    rz_m = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=np.float64)
    return rz_m @ ry_m @ rx_m


def _smoothstep(t: float) -> float:
    c = max(0.0, min(1.0, t))
    return c * c * (3.0 - 2.0 * c)


def _bell(t: float, a: float, b: float) -> float:
    if t <= a or t >= b:
        return 0.0
    u = (t - a) / (b - a)
    return math.sin(math.pi * u) ** 1.2


def _find_standing_frame(graceful_dir: Path) -> np.ndarray:
    manifest = json.loads((graceful_dir / "manifest_val.json").read_text(encoding="utf-8"))
    best_ctx, best_speed = None, 1e9
    for entry in manifest[:200]:
        arr = np.load(graceful_dir / entry["path"]).astype(np.float32)
        if arr.shape[0] < 24:
            continue
        ctx = arr[:16]
        rhand_x = abs(float(ctx[-1, 8 + 21 * 3]))
        lhand_x = abs(float(ctx[-1, 8 + 20 * 3]))
        if float(ctx[:, 9].mean()) > 0.85 and rhand_x < 0.35 and lhand_x < 0.35:
            spd = float(np.linalg.norm(ctx[:, 0:2], axis=-1).mean())
            if spd < best_speed:
                best_speed = spd
                best_ctx = ctx
    assert best_ctx is not None
    return best_ctx


def _extract_rest_skeleton(standing_ctx: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return base_mats [22,3,3], local_offsets [22,3], hips_pos [3]."""
    ref = standing_ctx[-1]
    pos = ref[8:74].reshape(22, 3).astype(np.float64)
    mats = rot6d_to_matrix(torch.from_numpy(ref[140:272].reshape(22, 6))).numpy().astype(np.float64)

    global_r = [np.eye(3, dtype=np.float64) for _ in range(22)]
    offsets = np.zeros((22, 3), dtype=np.float64)
    for j in range(22):
        p = SMPL22_PARENTS[j]
        if p < 0:
            global_r[j] = mats[j]
            offsets[j] = pos[j]
        else:
            global_r[j] = global_r[p] @ mats[j]
            offsets[j] = global_r[p].T @ (pos[j] - pos[p])
    return mats, offsets, pos[0].copy()


def _fk_22(local_mats: np.ndarray, offsets: np.ndarray, hips_pos: np.ndarray) -> np.ndarray:
    pos = np.zeros((22, 3), dtype=np.float64)
    g_r = [np.eye(3, dtype=np.float64) for _ in range(22)]
    for j in range(22):
        p = SMPL22_PARENTS[j]
        if p < 0:
            g_r[j] = local_mats[j]
            pos[j] = hips_pos
        else:
            g_r[j] = g_r[p] @ local_mats[j]
            pos[j] = pos[p] + g_r[p] @ offsets[j]
    return pos


def _rot_arc(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    u_n = u / max(np.linalg.norm(u), 1e-8)
    v_n = v / max(np.linalg.norm(v), 1e-8)
    d = float(np.clip(np.dot(u_n, v_n), -1.0, 1.0))
    if d > 0.99999:
        return np.eye(3, dtype=np.float64)
    if d < -0.9999:
        ax = np.cross(u_n, np.array([0.0, 1.0, 0.0], dtype=np.float64))
        if np.linalg.norm(ax) < 1e-4:
            ax = np.cross(u_n, np.array([1.0, 0.0, 0.0], dtype=np.float64))
        ax /= max(np.linalg.norm(ax), 1e-8)
        K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]], dtype=np.float64)
        return np.eye(3, dtype=np.float64) + 2.0 * (K @ K)
    ax = np.cross(u_n, v_n)
    K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]], dtype=np.float64)
    return np.eye(3, dtype=np.float64) + K + (K @ K) * (1.0 / (1.0 + d))


def _solve_smpl_arm_ik(
    mats: np.ndarray,
    offsets: np.ndarray,
    hips_pos: np.ndarray,
    side: str,
    target_vrm_sp: np.ndarray,
    pole_vrm_sp: np.ndarray,
    weight: float,
) -> None:
    """Solve analytical 2-bone IK in SMPL-22 space from a VRM Spine-space target."""
    if weight <= 1e-3:
        return
    if side == "left":
        u_idx, l_idx, h_idx, sh_parent = 16, 18, 20, 13
    else:
        u_idx, l_idx, h_idx, sh_parent = 17, 19, 21, 14

    def _fk_full():
        pos = np.zeros((22, 3), dtype=np.float64)
        g_r = [np.eye(3, dtype=np.float64) for _ in range(22)]
        for j in range(22):
            p = SMPL22_PARENTS[j]
            if p < 0:
                g_r[j] = mats[j]
                pos[j] = hips_pos
            else:
                g_r[j] = g_r[p] @ mats[j]
                pos[j] = pos[p] + g_r[p] @ offsets[j]
        return pos, g_r

    pos, g_r = _fk_full()
    sp_pos = pos[3]
    sp_rot = g_r[3]
    # Convert VRM Spine-space (X=Right, Y=Up, Z=Back -> SMPL X=Left, Y=Up, Z=Front) & scale 1.12
    tgt_smpl_local = np.array([-target_vrm_sp[0] * 1.12, target_vrm_sp[1] * 1.12, -target_vrm_sp[2] * 1.12], dtype=np.float64)
    pole_smpl_local = np.array([-pole_vrm_sp[0], pole_vrm_sp[1], -pole_vrm_sp[2]], dtype=np.float64)
    tgt_w = sp_pos + sp_rot @ tgt_smpl_local
    pole_w = sp_rot @ pole_smpl_local

    sh = pos[u_idx]
    el = pos[l_idx]
    ha = pos[h_idx]
    l1 = max(float(np.linalg.norm(el - sh)), 0.05)
    l2 = max(float(np.linalg.norm(ha - el)), 0.05)

    to_t = tgt_w - sh
    dist_raw = float(np.linalg.norm(to_t))
    if dist_raw < 1e-4:
        return
    d = float(np.clip(dist_raw, max(abs(l1 - l2), 0.14), (l1 + l2) * 0.98))
    u_dir = to_t / dist_raw
    cos_a = float(np.clip((l1 * l1 + d * d - l2 * l2) / (2.0 * l1 * d), -1.0, 1.0))
    sin_a = math.sqrt(max(0.0, 1.0 - cos_a * cos_a))
    bend = pole_w - u_dir * float(np.dot(pole_w, u_dir))
    bn = float(np.linalg.norm(bend))
    bend_u = bend / bn if bn > 1e-5 else np.array([0.0, -1.0, 0.0], dtype=np.float64)

    des_el = sh + (u_dir * cos_a + bend_u * sin_a) * l1
    des_ha = sh + u_dir * d

    # Aim upper arm
    r_delta_u = _rot_arc(el - sh, des_el - sh)
    r_blend_u = _rot_arc(np.array([1.0, 0.0, 0.0]), (1.0 - weight) * np.array([1.0, 0.0, 0.0]) + weight * (r_delta_u @ np.array([1.0, 0.0, 0.0])))
    if weight >= 0.99:
        r_apply_u = r_delta_u
    else:
        # Matrix SLERP via axis-angle of r_delta_u
        ang_u = math.acos(float(np.clip((np.trace(r_delta_u) - 1.0) * 0.5, -1.0, 1.0)))
        if ang_u < 1e-5:
            r_apply_u = np.eye(3, dtype=np.float64)
        else:
            ax_u = np.array([r_delta_u[2, 1] - r_delta_u[1, 2], r_delta_u[0, 2] - r_delta_u[2, 0], r_delta_u[1, 0] - r_delta_u[0, 1]]) / (2.0 * math.sin(ang_u))
            ax_u /= max(np.linalg.norm(ax_u), 1e-8)
            th = ang_u * weight
            K = np.array([[0, -ax_u[2], ax_u[1]], [ax_u[2], 0, -ax_u[0]], [-ax_u[1], ax_u[0], 0]], dtype=np.float64)
            r_apply_u = np.eye(3, dtype=np.float64) + math.sin(th) * K + (1.0 - math.cos(th)) * (K @ K)

    g_parent_u = g_r[sh_parent]
    mats[u_idx] = g_parent_u.T @ r_apply_u @ g_parent_u @ mats[u_idx]

    # Recompute FK and aim lower arm
    pos2, g_r2 = _fk_full()
    el2 = pos2[l_idx]
    ha2 = pos2[h_idx]
    r_delta_l = _rot_arc(ha2 - el2, des_ha - el2)
    if weight >= 0.99:
        r_apply_l = r_delta_l
    else:
        ang_l = math.acos(float(np.clip((np.trace(r_delta_l) - 1.0) * 0.5, -1.0, 1.0)))
        if ang_l < 1e-5:
            r_apply_l = np.eye(3, dtype=np.float64)
        else:
            ax_l = np.array([r_delta_l[2, 1] - r_delta_l[1, 2], r_delta_l[0, 2] - r_delta_l[2, 0], r_delta_l[1, 0] - r_delta_l[0, 1]]) / (2.0 * math.sin(ang_l))
            ax_l /= max(np.linalg.norm(ax_l), 1e-8)
            th = ang_l * weight
            K = np.array([[0, -ax_l[2], ax_l[1]], [ax_l[2], 0, -ax_l[0]], [-ax_l[1], ax_l[0], 0]], dtype=np.float64)
            r_apply_l = np.eye(3, dtype=np.float64) + math.sin(th) * K + (1.0 - math.cos(th)) * (K @ K)

    g_parent_l = g_r2[u_idx]
    mats[l_idx] = g_parent_l.T @ r_apply_l @ g_parent_l @ mats[l_idx]


def synthesize_clip(
    standing_ctx: np.ndarray,
    base_mats: np.ndarray,
    offsets: np.ndarray,
    hips_pos: np.ndarray,
    mode: str,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate [64, 272] body and [64, 18] face arrays starting from standing_ctx."""
    n_frames = 64
    ctx_len = 16
    body = np.zeros((n_frames, 272), dtype=np.float32)
    face = np.zeros((n_frames, 18), dtype=np.float32)

    body[:ctx_len] = standing_ctx[:ctx_len]

    speed = float(rng.uniform(0.92, 1.08))
    twist_amp = float(rng.uniform(0.88, 1.12))
    knee_amp = float(rng.uniform(0.80, 1.15))
    happy_amp = float(rng.uniform(0.35, 0.70))
    j_l = rng.uniform(-0.012, 0.012, size=3)
    j_r = rng.uniform(-0.012, 0.012, size=3)

    # Build local rotation matrices for frames 16..64
    all_pos = np.zeros((n_frames, 22, 3), dtype=np.float64)
    all_pos[:ctx_len] = standing_ctx[:ctx_len, 8:74].reshape(ctx_len, 22, 3)

    for f in range(ctx_len, n_frames):
        u_raw = (f - ctx_len) / float(n_frames - ctx_len - 1)
        u = max(0.0, min(1.0, u_raw * speed))
        # Fade in smoothly from frame 16 over 4 frames so seam C0/C1 is exact
        env = _smoothstep((f - ctx_len) / 5.0) * _smoothstep((n_frames - 1 - f) / 6.0)

        mats = base_mats.copy()

        # Subtle knee bounce & torso sway
        knee_flex = math.radians(6.0 * knee_amp) * _bell(u, 0.08, 0.92)
        hip_pitch = math.radians(-3.0 * knee_amp) * _bell(u, 0.08, 0.92)
        reach = _smoothstep(u / 0.24) * _smoothstep((1.0 - u) / 0.22)
        pull = _smoothstep((u - 0.18) / 0.58)

        z_arc = -0.065 * _bell(u, 0.0, 0.30) - 0.065 * _bell(u, 0.70, 1.0)
        if mode == "back":
            torso_yaw = math.radians(6.0 * _bell(u, 0.0, 0.40) - 10.0 * twist_amp * _bell(u, 0.25, 0.85))
            torso_pitch = math.radians(4.0 * reach)
            head_yaw = math.radians(8.0 * _bell(u, 0.0, 0.40) - 10.0 * _bell(u, 0.25, 0.85))
            head_pitch = math.radians(6.0 * reach)

            tgt_l = (1.0 - pull) * np.array([-0.125, 0.185, -0.220]) + pull * np.array([-0.045, 0.225, -0.168]) + j_l
            tgt_r = (1.0 - pull) * np.array([0.175, 0.215, -0.155]) + pull * np.array([0.100, 0.295, -0.140]) + j_r
        else:
            torso_yaw = math.radians(-10.0 * twist_amp * _bell(u, 0.05, 0.55) + 6.0 * _bell(u, 0.50, 0.95))
            torso_pitch = math.radians(4.0 * reach)
            head_yaw = math.radians(-10.0 * _bell(u, 0.05, 0.55) + 8.0 * _bell(u, 0.50, 0.95))
            head_pitch = math.radians(6.0 * reach)

            tgt_l = (1.0 - pull) * np.array([-0.045, 0.225, -0.168]) + pull * np.array([-0.130, 0.180, -0.225]) + j_l
            tgt_r = (1.0 - pull) * np.array([0.100, 0.295, -0.140]) + pull * np.array([0.180, 0.210, -0.165]) + j_r
        tgt_l[2] += z_arc
        tgt_r[2] += z_arc

        # Apply torso/leg first so IK aims from live shoulders
        mats[3] = mats[3] @ _euler_xyz(torso_pitch * 0.4 * env, torso_yaw * 0.45 * env, 0.0)
        mats[6] = mats[6] @ _euler_xyz(torso_pitch * 0.4 * env, torso_yaw * 0.35 * env, 0.0)
        mats[9] = mats[9] @ _euler_xyz(torso_pitch * 0.2 * env, torso_yaw * 0.20 * env, 0.0)
        mats[15] = mats[15] @ _euler_xyz(head_pitch * env, head_yaw * env, 0.0)
        mats[1] = mats[1] @ _euler_xyz(hip_pitch * env, 0.0, 0.0)
        mats[2] = mats[2] @ _euler_xyz(hip_pitch * env, 0.0, 0.0)
        mats[4] = mats[4] @ _euler_xyz(knee_flex * env, 0.0, 0.0)
        mats[5] = mats[5] @ _euler_xyz(knee_flex * env, 0.0, 0.0)

        hp = hips_pos.copy()
        hp[1] -= 0.015 * knee_amp * _bell(u, 0.08, 0.92) * env

        w_ik = float(reach * env)
        _solve_smpl_arm_ik(mats, offsets, hp, "left", tgt_l, np.array([-0.52, -0.70, 0.49]), w_ik)
        _solve_smpl_arm_ik(mats, offsets, hp, "right", tgt_r, np.array([0.52, -0.70, 0.49]), w_ik)

        pos_f = _fk_22(mats, offsets, hp)
        all_pos[f] = pos_f

        body[f, 0:2] = 0.0
        body[f, 2:8] = standing_ctx[-1, 2:8]
        body[f, 8:74] = pos_f.reshape(-1).astype(np.float32)
        body[f, 140:272] = mats[:, :2, :].reshape(-1).astype(np.float32)

        # Face expression: subtle joyful smile + eye squint
        f_env = _smoothstep(u * 2.5)
        face[f, 2] = 0.35 * happy_amp * f_env  # Fcl_EYE_Joy_L
        face[f, 3] = 0.35 * happy_amp * f_env  # Fcl_EYE_Joy_R
        face[f, 7] = 0.50 * happy_amp * f_env  # Fcl_BRW_Joy
        face[f, 12] = 0.45 * happy_amp * f_env # Fcl_MTH_Up
        face[f, 14] = 0.30 * happy_amp * f_env # Fcl_MTH_Fun

    # Compute joint velocities 74:140
    for f in range(ctx_len, n_frames):
        vel = (all_pos[f] - all_pos[f - 1]).astype(np.float32)
        body[f, 74:140] = vel.reshape(-1)

    return body, face


def encode_texts(texts: list[str], model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> dict[str, torch.Tensor]:
    tok = AutoTokenizer.from_pretrained(model_name)
    enc = AutoModel.from_pretrained(model_name).eval()
    with torch.no_grad():
        inputs = tok(texts, padding=True, truncation=True, max_length=64, return_tensors="pt")
        out = enc(**inputs).last_hidden_state
        mask = inputs["attention_mask"].unsqueeze(-1).float()
        pooled = (out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
        normed = F.normalize(pooled, p=2, dim=-1).cpu()
    return {txt: normed[i] for i, txt in enumerate(texts)}


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    graceful_dir = root / "data" / "graceful_v3"
    mm_dir = root / "data" / "multimodal_v4"
    syn_dir = mm_dir / "synthetic_keytar"
    syn_dir.mkdir(parents=True, exist_ok=True)

    standing_ctx = _find_standing_frame(graceful_dir)
    base_mats, offsets, hips_pos = _extract_rest_skeleton(standing_ctx)

    # Encode and merge captions into text_embeddings.pt
    emb_path = graceful_dir / "text_embeddings.pt"
    text_map: dict[str, torch.Tensor] = torch.load(emb_path, map_location="cpu", weights_only=True)
    new_embs = encode_texts(BACK_CAPTIONS + FRONT_CAPTIONS)
    text_map.update(new_embs)
    torch.save(text_map, emb_path)

    rng = np.random.default_rng(42)
    train_entries: list[dict] = []
    val_entries: list[dict] = []

    for mode, caps in [("back", BACK_CAPTIONS), ("front", FRONT_CAPTIONS)]:
        for idx in range(156):
            cid = f"keytar_sling_{mode}_{idx:03d}"
            body, face = synthesize_clip(standing_ctx, base_mats, offsets, hips_pos, mode, rng)
            m_rel = f"synthetic_keytar/{cid}_body.npy"
            f_rel = f"synthetic_keytar/{cid}_face.npy"
            np.save(mm_dir / m_rel, body)
            np.save(mm_dir / f_rel, face)
            entry = {
                "id": cid,
                "motion_path": m_rel,
                "audio_path": None,
                "face_path": f_rel,
                "has_audio": False,
                "has_face": True,
                "emotion_id": 1,  # happy
                "captions": caps,
                "spatial_goal": [0.6, 0.0, 0.0] if mode == "back" else [-0.6, 0.0, 0.0],
                "weight": 6.0,
                "source": "synthetic_keytar",
            }
            if idx < 140:
                train_entries.append(entry)
            else:
                val_entries.append(entry)

    for split, extra in [("train", train_entries), ("val", val_entries)]:
        mpath = mm_dir / f"manifest_{split}.json"
        cur = json.loads(mpath.read_text(encoding="utf-8"))
        kept = [e for e in cur if e.get("source") != "synthetic_keytar"]
        kept.extend(extra)
        mpath.write_text(json.dumps(kept, indent=2), encoding="utf-8")

    print(f"Generated {len(train_entries)} train + {len(val_entries)} val keytar-sling clips -> {syn_dir}")


if __name__ == "__main__":
    main()
