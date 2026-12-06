"""Curated natural motion template library & multi-step sequence planner for AetherLab."""

from __future__ import annotations

import asyncio
import math
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable


def _euler_yxz_to_quat(yaw_deg: float, pitch_deg: float, roll_deg: float) -> list[float]:
    """Convert Euler angles (YXZ intrinsic, degrees) to unit quaternion [x, y, z, w]."""
    hy = math.radians(yaw_deg) * 0.5
    hx = math.radians(pitch_deg) * 0.5
    hz = math.radians(roll_deg) * 0.5

    cy, sy = math.cos(hy), math.sin(hy)
    cx, sx = math.cos(hx), math.sin(hx)
    cz, sz = math.cos(hz), math.sin(hz)

    # q = q_y * q_x * q_z (matches glam::Quat::from_euler(EulerRot::YXZ, y, x, z))
    w = cy * cx * cz + sy * sx * sz
    x = cy * sx * cz + sy * cx * sz
    y = sy * cx * cz - cy * sx * sz
    z = cy * cx * sz - sy * sx * cz
    n = math.sqrt(x * x + y * y + z * z + w * w) or 1.0
    return [round(x / n, 6), round(y / n, 6), round(z / n, 6), round(w / n, 6)]


def _quintic(t: float) -> float:
    u = max(0.0, min(1.0, t))
    return u * u * u * (u * (u * 6.0 - 15.0) + 10.0)


def _smooth_envelope(u: float, rise: float = 0.22, fall: float = 0.25) -> float:
    """C2 smooth envelope 0 -> 1 -> 0 over normalized clip progress u in [0, 1]."""
    if u <= 0.0 or u >= 1.0:
        return 0.0
    if u < rise:
        return _quintic(u / max(1e-4, rise))
    if u > 1.0 - fall:
        return _quintic((1.0 - u) / max(1e-4, fall))
    return 1.0


TEMPLATES: list[dict[str, Any]] = [
    {
        "id": "natural_shift",
        "name": "自然换重心站姿",
        "category": "自然姿态",
        "duration_sec": 3.2,
        "default_mask": "full",
        "description": "骨盆与双腿在左右重心间柔和切换，伴随脊柱反向平衡与放松垂臂。",
    },
    {
        "id": "gentle_greet",
        "name": "轻柔挥手问候",
        "category": "对话交互",
        "duration_sec": 2.6,
        "default_mask": "upper",
        "description": "保持下盘自然重心，右手优雅抬起轻摆问候并伴随温和微笑。",
    },
    {
        "id": "talk_explain",
        "name": "自然对话手势",
        "category": "对话交互",
        "duration_sec": 3.0,
        "default_mask": "upper",
        "description": "交谈时的双手交替开放手势与轻微躯干前倾，适合日常对话场景。",
    },
    {
        "id": "thoughtful_chin",
        "name": "托腮思考",
        "category": "对话交互",
        "duration_sec": 3.2,
        "default_mask": "upper",
        "description": "左手轻收托腮、头部微偏并伴随思考眼神，展现安静思索神态。",
    },
    {
        "id": "warm_nod",
        "name": "微笑点头认同",
        "category": "对话交互",
        "duration_sec": 2.0,
        "default_mask": "head",
        "description": "仅驱动颈部、头部与面部微表情的轻快二次点头，可叠加任意站姿。",
    },
    {
        "id": "curious_tilt",
        "name": "歪头倾听",
        "category": "自然姿态",
        "duration_sec": 2.4,
        "default_mask": "upper",
        "description": "温柔歪头倾听对方讲话，肩颈放松并略微舒展上身。",
    },
    {
        "id": "stage_bow",
        "name": "优雅鞠躬致谢",
        "category": "舞台表演",
        "duration_sec": 3.0,
        "default_mask": "full",
        "description": "平稳重心配合 18° 脊柱前倾致意，双臂自然垂落不穿模。",
    },
    {
        "id": "keytar_jam",
        "name": "吉他弹奏律动",
        "category": "舞台表演",
        "duration_sec": 3.6,
        "default_mask": "full",
        "keytar_mode": "front",
        "description": "自动拿起靠边放置的 Keytar 吉他进入前方弹奏律动姿态。",
    },
]

TEMPLATE_BY_ID: dict[str, dict[str, Any]] = {t["id"]: t for t in TEMPLATES}

PRESET_SEQUENCES: list[dict[str, Any]] = [
    {
        "id": "greet_flow",
        "name": "日常问候连招",
        "steps": [
            {"source": "template", "id": "curious_tilt", "layer_mask": "upper", "transition_sec": 0.42},
            {"source": "template", "id": "gentle_greet", "layer_mask": "upper", "transition_sec": 0.45},
            {"source": "template", "id": "warm_nod", "layer_mask": "head", "transition_sec": 0.35},
        ],
    },
    {
        "id": "think_reply",
        "name": "思考回应连招",
        "steps": [
            {"source": "template", "id": "thoughtful_chin", "layer_mask": "upper", "transition_sec": 0.45},
            {"source": "template", "id": "talk_explain", "layer_mask": "upper", "transition_sec": 0.45},
            {"source": "template", "id": "warm_nod", "layer_mask": "head", "transition_sec": 0.35},
        ],
    },
    {
        "id": "stage_show",
        "name": "吉他舞台秀",
        "steps": [
            {"source": "template", "id": "natural_shift", "layer_mask": "full", "transition_sec": 0.45},
            {"source": "template", "id": "keytar_jam", "layer_mask": "full", "transition_sec": 0.55},
            {"source": "template", "id": "stage_bow", "layer_mask": "full", "transition_sec": 0.50},
        ],
    },
]


def _eval_template_frame(template_id: str, u: float) -> tuple[dict[str, list[float]], dict[str, float], list[float]]:
    """Return (bones_euler_yxz_deg, face_bs, gaze_xy) at normalized progress u in [0, 1]."""
    env = _smooth_envelope(u)
    bones: dict[str, tuple[float, float, float]] = {}
    face: dict[str, float] = {}
    gaze = [0.0, 0.0]

    if template_id == "natural_shift":
        s = math.sin(u * math.pi * 2.0) * env
        r_load = max(0.0, min(1.0, 0.5 - 0.45 * s))
        l_load = 1.0 - r_load
        bones = {
            "Hips": (-4.5 * s, -1.0, -3.2 * s),
            "Spine": (2.0 * s, 1.0, 1.8 * s),
            "Chest": (1.8 * s, -1.2, 1.5 * s),
            "UpperChest": (1.2 * s, -0.6, 0.8 * s),
            "LeftUpperLeg": (8.0 + 3.5 * r_load, 2.0 + 6.5 * r_load, 3.2 * s - 4.0),
            "LeftLowerLeg": (0.0, -(4.0 + 10.5 * r_load), 0.0),
            "LeftFoot": (0.0, 2.0 + 3.5 * r_load, 2.0),
            "RightUpperLeg": (-(8.0 + 3.5 * l_load), 2.0 + 6.5 * l_load, 3.2 * s + 4.0),
            "RightLowerLeg": (0.0, -(4.0 + 10.5 * l_load), 0.0),
            "RightFoot": (0.0, 2.0 + 3.5 * l_load, -2.0),
            "LeftUpperArm": (4.0, -3.0, 71.0 - 2.0 * s),
            "RightUpperArm": (-5.0, -4.0, -(71.0 + 2.0 * s)),
            "LeftLowerArm": (-17.0, 6.0, 0.0),
            "RightLowerArm": (19.0, -6.0, 0.0),
            "Head": (3.0 * s, -1.0, 2.2 * s),
        }
        face = {"Fcl_BRW_Fun": 0.22 * env, "Fcl_MTH_Up": 0.18 * env}

    elif template_id == "gentle_greet":
        sway = math.sin(u * math.pi * 4.0) * env
        bones = {
            "Chest": (-4.0 * env, -2.0 * env, 2.0 * env),
            "UpperChest": (-3.0 * env, -1.5 * env, 1.5 * env),
            "RightShoulder": (-4.0 * env, 0.0, 8.0 * env),
            "RightUpperArm": (8.0 * env, -28.0 * env, 18.0 * env - 70.0 * (1.0 - env)),
            "RightLowerArm": (62.0 * env + 14.0 * sway, -12.0 * env, 10.0 * sway),
            "RightHand": (12.0 * sway, -6.0 * env, -14.0 * env),
            "LeftUpperArm": (5.0, -4.0, 72.0),
            "LeftLowerArm": (-20.0, 7.0, 0.0),
            "Neck": (-2.0 * env, -2.0 * env, -1.5 * env),
            "Head": (-4.0 * env, -2.5 * env, -3.5 * env),
        }
        face = {"Fcl_ALL_Joy": 0.60 * env, "Fcl_BRW_Joy": 0.45 * env, "Fcl_MTH_Up": 0.35 * env}
        gaze = [0.02 * sway, 0.01 * env]

    elif template_id == "talk_explain":
        ph1 = math.sin(u * math.pi * 2.0) * env
        ph2 = math.sin(u * math.pi * 2.0 + 0.9) * env
        bones = {
            "Spine": (2.0 * ph1, 1.5 * env, 0.0),
            "Chest": (3.0 * ph1, 2.0 * env, 1.2 * ph1),
            "LeftUpperArm": (14.0 * env, -26.0 * env - 8.0 * ph1, 52.0 - 16.0 * env),
            "LeftLowerArm": (-56.0 * env - 12.0 * ph1, 12.0 * env, -6.0 * ph1),
            "LeftHand": (-14.0 * env, 8.0 * env, 16.0 * env),
            "RightUpperArm": (-16.0 * env, -24.0 * env - 8.0 * ph2, -50.0 + 18.0 * env),
            "RightLowerArm": (58.0 * env + 12.0 * ph2, -12.0 * env, 6.0 * ph2),
            "RightHand": (14.0 * env, -8.0 * env, -16.0 * env),
            "Head": (4.5 * ph1, 2.5 * math.sin(u * math.pi * 3.0) * env, 2.0 * ph2),
        }
        face = {"Fcl_BRW_Fun": 0.35 * env, "Fcl_MTH_Fun": 0.25 * env}

    elif template_id == "thoughtful_chin":
        bones = {
            "Chest": (3.0 * env, 2.5 * env, -1.5 * env),
            "LeftShoulder": (3.0 * env, 0.0, -4.0 * env),
            "LeftUpperArm": (-14.0 * env, -38.0 * env, 40.0 * env + 72.0 * (1.0 - env)),
            "LeftLowerArm": (-98.0 * env, 14.0 * env, -10.0 * env),
            "LeftHand": (-16.0 * env, 14.0 * env, 12.0 * env),
            "RightUpperArm": (-6.0, -5.0, -70.0),
            "RightLowerArm": (26.0, -8.0, 0.0),
            "Neck": (4.0 * env, 2.0 * env, 3.0 * env),
            "Head": (6.0 * env, 3.5 * env, 5.5 * env),
        }
        face = {"Fcl_ALL_Fun": 0.35 * env, "Fcl_BRW_Fun": 0.40 * env}
        gaze = [0.05 * env, 0.04 * env]

    elif template_id == "warm_nod":
        nod = (math.sin(u * math.pi * 3.5) * 0.5 + 0.5) * env
        bones = {
            "Neck": (0.0, -5.0 * nod, -1.5 * env),
            "Head": (1.5 * env, -10.5 * nod, -2.5 * env),
        }
        face = {"Fcl_ALL_Joy": 0.50 * env, "Fcl_BRW_Joy": 0.35 * env, "Fcl_MTH_Up": 0.30 * env}

    elif template_id == "curious_tilt":
        bones = {
            "Chest": (2.5 * env, -1.0 * env, 2.0 * env),
            "Neck": (-3.0 * env, 1.5 * env, 5.0 * env),
            "Head": (-5.0 * env, 2.0 * env, 11.5 * env),
            "LeftUpperArm": (5.0, -4.0, 72.0 - 4.0 * env),
            "RightUpperArm": (-6.0, -5.0, -(70.0 - 4.0 * env)),
            "LeftLowerArm": (-22.0, 8.0, 0.0),
            "RightLowerArm": (24.0, -8.0, 0.0),
        }
        face = {"Fcl_BRW_Fun": 0.38 * env, "Fcl_MTH_Up": 0.24 * env}
        gaze = [-0.03 * env, 0.02 * env]

    elif template_id == "stage_bow":
        bones = {
            "Hips": (0.0, -5.0 * env, 0.0),
            "Spine": (0.0, -7.5 * env, 0.0),
            "Chest": (0.0, -7.0 * env, 0.0),
            "UpperChest": (0.0, -4.5 * env, 0.0),
            "Neck": (0.0, -3.0 * env, 0.0),
            "Head": (0.0, -5.0 * env, -1.5 * env),
            "LeftUpperLeg": (7.5, 4.0 * env, -3.5),
            "LeftLowerLeg": (0.0, -7.0, 0.0),
            "RightUpperLeg": (-7.5, 4.0 * env, 3.5),
            "RightLowerLeg": (0.0, -7.0, 0.0),
            "LeftUpperArm": (8.0 * env, 8.0 * env, 73.0),
            "RightUpperArm": (-8.0 * env, 8.0 * env, -73.0),
            "LeftLowerArm": (-18.0, 8.0, 0.0),
            "RightLowerArm": (18.0, -8.0, 0.0),
        }
        face = {"Fcl_ALL_Joy": 0.55 * env, "Fcl_EYE_Joy_L": 0.40 * env, "Fcl_EYE_Joy_R": 0.40 * env}

    elif template_id == "keytar_jam":
        groove = math.sin(u * math.pi * 4.0) * env
        strum = math.sin(u * math.pi * 8.0) * env
        bones = {
            "Hips": (4.0 * groove, 2.0 * abs(groove), 2.5 * groove),
            "Chest": (-3.0 * groove, 2.5 * env, -2.0 * groove),
            "LeftUpperLeg": (9.0, 6.0, -4.5),
            "LeftLowerLeg": (0.0, -10.0, 0.0),
            "RightUpperLeg": (-9.0, 6.0, 4.5),
            "RightLowerLeg": (0.0, -10.0, 0.0),
            "RightUpperArm": (-14.0 * env, -26.0 * env, -44.0 + 10.0 * strum),
            "RightLowerArm": (58.0 * env + 14.0 * strum, -12.0 * env, 6.0 * strum),
            "Head": (4.0 * groove, 3.5 * abs(groove), 3.5 * groove),
        }
        face = {"Fcl_ALL_Joy": 0.65 * env, "Fcl_BRW_Joy": 0.45 * env}

    quats = {b: _euler_yxz_to_quat(y, p, r) for b, (y, p, r) in bones.items()}
    return quats, face, gaze


def build_template_clip(
    template_id: str,
    *,
    layer_mask: str = "full",
    upper_weight: float = 1.0,
    lower_weight: float = 1.0,
    transition_sec: float = 0.48,
    speed: float = 1.0,
    foot_lock: bool = True,
    fps: float = 24.0,
) -> dict[str, Any]:
    """Generate a compact MotionClip dictionary from a curated natural motion template."""
    meta = TEMPLATE_BY_ID.get(template_id)
    if meta is None:
        raise ValueError(f"Unknown motion template: {template_id}")

    dur = float(meta["duration_sec"])
    n_frames = max(16, int(round(dur * fps)))
    frames: list[dict[str, Any]] = []
    for i in range(n_frames):
        u = i / max(1, n_frames - 1)
        quats, face_bs, gaze = _eval_template_frame(template_id, u)
        frames.append(
            {
                "p": [0.0, 0.0, 0.0],
                "y": 0.0,
                "bones": quats,
                "face_bs": face_bs,
                "gaze": gaze,
            }
        )

    return {
        "type": "motion",
        "intent": template_id,
        "fps": fps,
        "frames": frames,
        "closed_loop": False,
        "layer_mask": layer_mask,
        "upper_weight": max(0.0, min(1.0, float(upper_weight))),
        "lower_weight": max(0.0, min(1.0, float(lower_weight))),
        "transition_sec": max(0.08, min(1.50, float(transition_sec))),
        "speed": max(0.35, min(2.0, float(speed))),
        "foot_lock": bool(foot_lock),
        "source": "template",
    }


@dataclass
class MotionPlannerManager:
    """Coordinates single-clip previews and multi-step motion sequences with overlap crossfading."""

    hub: Any
    motion_engine: Any
    live_renderer: Any
    set_keytar_cb: Callable[[str], Awaitable[None]] | None = None
    _task: asyncio.Task[None] | None = None
    _playing: bool = False
    _loop: bool = False
    _active_index: int = -1
    _active_label: str = ""
    _total_steps: int = 0
    _steps_meta: list[dict[str, Any]] = field(default_factory=list)

    def get_status(self) -> dict[str, Any]:
        return {
            "playing": self._playing,
            "loop": self._loop,
            "active_index": self._active_index,
            "active_label": self._active_label,
            "total_steps": self._total_steps,
            "steps": list(self._steps_meta),
        }

    async def _ensure_live(self) -> None:
        if self.live_renderer is not None and not self.live_renderer.is_running():
            try:
                await self.live_renderer.start()
            except Exception:
                pass

    async def preview(
        self,
        *,
        source: str,
        item_id: str,
        layer_mask: str = "full",
        upper_weight: float = 1.0,
        lower_weight: float = 1.0,
        transition_sec: float = 0.48,
        speed: float = 1.0,
        foot_lock: bool = True,
    ) -> dict[str, Any]:
        await self.stop(return_idle=False)
        await self._ensure_live()
        payload = await self._build_step_payload(
            {
                "source": source,
                "id": item_id,
                "layer_mask": layer_mask,
                "upper_weight": upper_weight,
                "lower_weight": lower_weight,
                "transition_sec": transition_sec,
                "speed": speed,
                "foot_lock": foot_lock,
            }
        )
        await self.hub.broadcast(payload)
        self._active_label = item_id
        return {
            "ok": True,
            "source": source,
            "id": item_id,
            "frames": len(payload.get("frames", [])),
            "layer_mask": payload.get("layer_mask", layer_mask),
        }

    async def _build_step_payload(self, step: dict[str, Any]) -> dict[str, Any]:
        source = str(step.get("source", "template"))
        item_id = str(step.get("id", "gentle_greet"))
        layer_mask = str(step.get("layer_mask", "full"))
        upper_w = float(step.get("upper_weight", 1.0))
        lower_w = float(step.get("lower_weight", 1.0))
        trans = float(step.get("transition_sec", 0.48))
        speed = float(step.get("speed", 1.0))
        foot_lock = bool(step.get("foot_lock", True))

        if source == "jepa":
            if self.motion_engine is None or not self.motion_engine.is_available:
                raise RuntimeError("Motion-JEPA ONNX runtime is not available")
            n_frames = max(24, min(128, int(step.get("frames", 64))))
            payload = await self.motion_engine.generate(intent=item_id, n_frames=n_frames, continuous=True)
            if payload is None:
                raise RuntimeError(f"Motion-JEPA failed to generate '{item_id}'")
            payload["closed_loop"] = False
            payload["layer_mask"] = layer_mask
            payload["upper_weight"] = upper_w
            payload["lower_weight"] = lower_w
            payload["transition_sec"] = trans
            payload["speed"] = speed
            payload["foot_lock"] = foot_lock
            payload["source"] = "jepa"
            return payload

        meta = TEMPLATE_BY_ID.get(item_id)
        if meta and meta.get("keytar_mode") and self.set_keytar_cb is not None:
            await self.set_keytar_cb(str(meta["keytar_mode"]))
            await asyncio.sleep(0.08)

        return build_template_clip(
            item_id,
            layer_mask=layer_mask,
            upper_weight=upper_w,
            lower_weight=lower_w,
            transition_sec=trans,
            speed=speed,
            foot_lock=foot_lock,
        )

    async def play_sequence(self, steps: list[dict[str, Any]], *, loop: bool = False) -> dict[str, Any]:
        if not steps:
            raise ValueError("Sequence must contain at least one step")
        await self.stop(return_idle=False)
        await self._ensure_live()

        self._playing = True
        self._loop = bool(loop)
        self._total_steps = len(steps)
        self._steps_meta = [
            {"id": str(s.get("id", "")), "source": str(s.get("source", "template")), "layer_mask": str(s.get("layer_mask", "full"))}
            for s in steps
        ]
        self._active_index = 0
        self._active_label = self._steps_meta[0]["id"]

        async def _runner() -> None:
            try:
                while True:
                    for idx, step in enumerate(steps):
                        if not self._playing:
                            return
                        self._active_index = idx
                        self._active_label = str(step.get("id", ""))
                        payload = await self._build_step_payload(step)
                        await self.hub.broadcast(payload)

                        fps = max(1.0, float(payload.get("fps", 24.0)))
                        raw_dur = len(payload.get("frames", [])) / fps
                        speed = max(0.35, min(2.0, float(payload.get("speed", 1.0))))
                        trans = max(0.08, min(1.50, float(payload.get("transition_sec", 0.48))))
                        wait_s = max(0.25, raw_dur / (0.85 * speed) - trans * 0.55)
                        await asyncio.sleep(wait_s)
                    if not self._loop:
                        break
            except asyncio.CancelledError:
                return
            finally:
                self._playing = False
                self._active_index = -1
                self._active_label = ""

        self._task = asyncio.create_task(_runner())
        return self.get_status()

    async def stop(self, *, return_idle: bool = True) -> dict[str, Any]:
        self._playing = False
        self._active_index = -1
        self._active_label = ""
        if self._task is not None and not self._task.done():
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
        self._task = None
        if return_idle:
            await self.hub.broadcast(
                {
                    "type": "motion",
                    "intent": "__return_idle__",
                    "fps": 24.0,
                    "frames": [{"p": [0.0, 0.0, 0.0], "y": 0.0}],
                    "transition_sec": 0.55,
                }
            )
        return self.get_status()
