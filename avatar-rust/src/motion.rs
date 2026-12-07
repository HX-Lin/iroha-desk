use glam::{EulerRot, Quat, Vec3};
use serde::Deserialize;
use serde_json::Value;
use std::collections::HashMap;

use crate::vrm::VrmAvatar;

#[derive(Clone, Debug, Deserialize, Default)]
pub struct MotionFrame {
    #[serde(default)]
    pub p: Option<[f32; 3]>,
    #[serde(default)]
    pub cum_pos: Option<[f32; 3]>,
    #[serde(default)]
    pub y: Option<f32>,
    #[serde(default)]
    pub cum_yaw_rad: Option<f32>,
    #[serde(default)]
    pub b: Option<Vec<f32>>,
    #[serde(default)]
    pub bones: Option<HashMap<String, [f32; 4]>>,
    #[serde(default)]
    pub f: Option<Vec<f32>>,
    #[serde(default)]
    pub face_bs: Option<HashMap<String, f32>>,
    #[serde(default)]
    pub g: Option<[f32; 2]>,
    #[serde(default)]
    pub gaze: Option<[f32; 2]>,
}

impl MotionFrame {
    pub fn pos(&self) -> [f32; 3] {
        self.p.or(self.cum_pos).unwrap_or([0.0, 0.0, 0.0])
    }

    pub fn yaw(&self) -> f32 {
        self.y.or(self.cum_yaw_rad).unwrap_or(0.0)
    }

    pub fn gaze_xy(&self) -> [f32; 2] {
        self.g.or(self.gaze).unwrap_or([0.0, 0.0])
    }
}

#[derive(Clone, Debug, Deserialize, Default)]
pub struct MotionClip {
    #[allow(dead_code)]
    #[serde(default)]
    pub intent: String,
    #[serde(default = "default_fps")]
    pub fps: f32,
    #[serde(default)]
    pub bone_names: Vec<String>,
    #[serde(default)]
    pub face_names: Vec<String>,
    #[serde(default)]
    pub frames: Vec<MotionFrame>,
    #[serde(default)]
    pub return_walk_frames: Vec<MotionFrame>,
    #[serde(default)]
    pub closed_loop: bool,
    #[serde(default)]
    pub root_motion: bool,
    #[serde(default = "default_layer_mask")]
    pub layer_mask: String,
    #[serde(default = "default_unit_weight")]
    pub upper_weight: f32,
    #[serde(default = "default_unit_weight")]
    pub lower_weight: f32,
    #[serde(default = "default_transition_sec")]
    pub transition_sec: f32,
    #[serde(default = "default_unit_weight")]
    pub speed: f32,
    #[serde(default = "default_true")]
    pub foot_lock: bool,
}

fn default_fps() -> f32 {
    24.0
}

fn default_layer_mask() -> String {
    "full".to_string()
}

fn default_unit_weight() -> f32 {
    1.0
}

fn default_transition_sec() -> f32 {
    0.48
}

fn default_true() -> bool {
    true
}

/// Returns the effective blend weight for `bone_name` under the requested body-layer mask.
pub fn bone_layer_weight(bone_name: &str, layer_mask: &str, upper_w: f32, lower_w: f32) -> f32 {
    let uw = upper_w.clamp(0.0, 1.0);
    let lw = lower_w.clamp(0.0, 1.0);
    let is_lower = matches!(
        bone_name,
        "Hips"
            | "LeftUpperLeg"
            | "RightUpperLeg"
            | "LeftLowerLeg"
            | "RightLowerLeg"
            | "LeftFoot"
            | "RightFoot"
            | "LeftToes"
            | "RightToes"
    );
    let is_head = matches!(bone_name, "Neck" | "Head" | "LeftEye" | "RightEye");
    match layer_mask {
        "upper" => if is_lower { 0.0 } else { uw },
        "lower" => if is_lower { lw } else { 0.0 },
        "head" => if is_head { uw } else { 0.0 },
        _ => if is_lower { lw } else { uw },
    }
}

impl MotionClip {
    pub fn from_json_value(val: &Value) -> Option<Self> {
        let clip: Self = serde_json::from_value(val.clone()).ok()?;
        if clip.frames.is_empty() {
            return None;
        }
        Some(clip)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ReturnPhase {
    None,
    TurnToOrigin,
    WalkToOrigin,
    TurnToFront,
}

pub struct MotionPlayer {
    clip: Option<MotionClip>,
    time: f32,
    active: bool,
    blend: f32,
    smooth_bones: HashMap<String, Quat>,
    root_pos: Vec3,
    root_yaw: f32,
    last_face: HashMap<String, f32>,
    last_gaze: [f32; 2],
    xfade_bones: HashMap<String, Quat>,
    xfade_pos: Vec3,
    xfade_yaw: f32,
    xfade_face: HashMap<String, f32>,
    xfade_gaze: [f32; 2],
    xfade_t: f32,
    xfade_dur: f32,
    blend_in_dur: f32,
    blend_out_dur: f32,
    return_phase: ReturnPhase,
    return_phase_t: f32,
    return_start_yaw: f32,
    return_walk_loop_t: f32,
    return_gait_weight: f32,
    prev_stance_contact: Option<(u8, glam::Vec2)>,
    root_slip_offset: glam::Vec2,
    ref_pose: Option<ReferenceSkeletonPose>,
}

#[derive(Clone, Debug, Default)]
pub struct ReferenceSkeletonPose {
    pub joints_zup: HashMap<String, Vec3>,
}

#[derive(Clone, Debug, Default)]
pub struct RefTrackingError {
    pub active: bool,
    pub mean_err_cm: f32,
    pub max_err_cm: f32,
    pub max_joint: String,
    pub hips_err_cm: f32,
    pub head_err_cm: f32,
    pub hands_err_cm: f32,
    pub feet_err_cm: f32,
    pub root_xz_err_cm: f32,
}

impl Default for MotionPlayer {
    fn default() -> Self {
        Self::new()
    }
}

#[inline]
fn quintic01(t: f32) -> f32 {
    let u = t.clamp(0.0, 1.0);
    u * u * u * (u * (u * 6.0 - 15.0) + 10.0)
}

#[inline]
fn max_ang_rate_rad(bone_name: &str, root_motion: bool) -> f32 {
    if root_motion {
        if bone_name.contains("Leg")
            || bone_name.contains("Foot")
            || bone_name.contains("Toes")
            || bone_name == "Hips"
        {
            9.0
        } else {
            5.5
        }
    } else if bone_name.contains("Arm") || bone_name.contains("Hand") || bone_name.contains("Shoulder") {
        1.85
    } else {
        1.50
    }
}

#[inline]
fn step_quat_capped(prev: Quat, target: Quat, damp: f32, max_ang: f32) -> Quat {
    let mut tgt = target.normalize();
    if prev.dot(tgt) < 0.0 {
        tgt = -tgt;
    }
    let ang = prev.angle_between(tgt);
    if ang < 1e-5 {
        return tgt;
    }
    let t = if ang > max_ang {
        damp.min(max_ang / ang)
    } else {
        damp
    };
    prev.slerp(tgt, t.clamp(0.0, 1.0)).normalize()
}

impl MotionPlayer {
    pub fn new() -> Self {
        Self {
            clip: None,
            time: 0.0,
            active: false,
            blend: 0.0,
            smooth_bones: HashMap::new(),
            root_pos: Vec3::ZERO,
            root_yaw: std::f32::consts::PI,
            last_face: HashMap::new(),
            last_gaze: [0.0, 0.0],
            xfade_bones: HashMap::new(),
            xfade_pos: Vec3::ZERO,
            xfade_yaw: std::f32::consts::PI,
            xfade_face: HashMap::new(),
            xfade_gaze: [0.0, 0.0],
            xfade_t: 0.55,
            xfade_dur: 0.55,
            blend_in_dur: 0.48,
            blend_out_dur: 0.65,
            return_phase: ReturnPhase::None,
            return_phase_t: 0.0,
            return_start_yaw: std::f32::consts::PI,
            return_walk_loop_t: 0.0,
            return_gait_weight: 0.0,
            prev_stance_contact: None,
            root_slip_offset: glam::Vec2::ZERO,
            ref_pose: None,
        }
    }

    pub fn reference_pose(&self) -> Option<&ReferenceSkeletonPose> {
        self.ref_pose.as_ref()
    }

    pub fn is_active(&self) -> bool {
        self.active || self.return_phase != ReturnPhase::None || self.blend > 0.005
    }

    pub fn is_closed_loop_active(&self) -> bool {
        self.active
            && self
                .clip
                .as_ref()
                .map(|c| c.closed_loop || c.intent.starts_with("sling_keytar"))
                .unwrap_or(false)
    }

    pub fn start_clip(&mut self, mut clip: MotionClip) {
        if clip.intent == "__return_idle__" {
            self.blend_out_dur = clip.transition_sec.clamp(0.15, 1.50);
            self.active = false;
            return;
        }
        if clip.frames.is_empty() {
            return;
        }
        clip.fps = clip.fps.max(1.0);
        let trans = clip.transition_sec.clamp(0.08, 1.50);
        self.blend_in_dur = trans;
        self.blend_out_dur = (trans * 1.25).clamp(0.25, 1.50);
        if self.is_active() && !self.smooth_bones.is_empty() {
            self.xfade_bones = self.smooth_bones.clone();
            self.xfade_pos = self.root_pos;
            self.xfade_yaw = self.root_yaw;
            self.xfade_face = self.last_face.clone();
            self.xfade_gaze = self.last_gaze;
            self.xfade_t = 0.0;
            self.xfade_dur = trans;
        } else {
            self.xfade_bones.clear();
            self.xfade_face.clear();
            self.xfade_dur = trans;
            self.xfade_t = self.xfade_dur;
            self.blend = 0.0;
        }
        self.clip = Some(clip);
        self.time = 0.0;
        self.active = true;
        self.return_phase = ReturnPhase::None;
        self.return_phase_t = 0.0;
        self.return_gait_weight = 0.0;
        self.prev_stance_contact = None;
        self.root_slip_offset = glam::Vec2::ZERO;
        self.ref_pose = None;
    }

    pub fn push_closed_loop_chunk(&mut self, mut clip: MotionClip) {
        if clip.frames.is_empty() {
            return;
        }
        clip.fps = clip.fps.max(1.0);
        if self.is_active() && !self.smooth_bones.is_empty() {
            self.xfade_bones = self.smooth_bones.clone();
            self.xfade_pos = self.root_pos;
            self.xfade_yaw = self.root_yaw;
            self.xfade_face = self.last_face.clone();
            self.xfade_gaze = self.last_gaze;
            self.xfade_t = 0.0;
            self.xfade_dur = 0.05;
            self.blend = self.blend.max(0.95);
            self.clip = Some(clip);
            self.time = 0.0;
            self.active = true;
            self.return_phase = ReturnPhase::None;
            self.return_phase_t = 0.0;
            self.return_gait_weight = 0.0;
            self.prev_stance_contact = None;
            self.root_slip_offset = glam::Vec2::ZERO;
            self.ref_pose = None;
        } else {
            self.start_clip(clip);
        }
    }

    pub fn stop(&mut self, avatar: &mut VrmAvatar) {
        self.active = false;
        self.blend = 0.0;
        self.return_phase = ReturnPhase::None;
        self.return_phase_t = 0.0;
        self.return_gait_weight = 0.0;
        self.prev_stance_contact = None;
        self.root_slip_offset = glam::Vec2::ZERO;
        self.ref_pose = None;
        self.clip = None;
        self.smooth_bones.clear();
        self.last_face.clear();
        self.last_gaze = [0.0, 0.0];
        self.xfade_bones.clear();
        self.xfade_face.clear();
        self.xfade_t = self.xfade_dur;
        self.root_pos = Vec3::ZERO;
        self.root_yaw = std::f32::consts::PI;
        avatar.root_pos = Vec3::ZERO;
        avatar.root_yaw = std::f32::consts::PI;
        for bs_name in [
            "Fcl_EYE_Close_L", "Fcl_EYE_Close_R", "Fcl_EYE_Joy_L", "Fcl_EYE_Joy_R",
            "Fcl_EYE_Surprised", "Fcl_EYE_Angry", "Fcl_EYE_Sorrow",
            "Fcl_BRW_Joy", "Fcl_BRW_Surprised", "Fcl_BRW_Angry", "Fcl_BRW_Sorrow", "Fcl_BRW_Fun",
            "Fcl_MTH_Up", "Fcl_MTH_Down", "Fcl_MTH_Fun", "Fcl_MTH_Surprised",
        ] {
            avatar.set_blend_weight(bs_name, 0.0);
        }
    }

    /// Returns `true` while motion is playing or blending out.
    pub fn update(&mut self, avatar: &mut VrmAvatar, dt: f32, docked: bool, speaking: bool) -> bool {
        if !self.active && self.return_phase == ReturnPhase::None && self.blend <= 0.005 {
            return false;
        }
        let Some(clip) = self.clip.as_ref() else {
            self.stop(avatar);
            return false;
        };
        if clip.frames.is_empty() {
            self.stop(avatar);
            return false;
        }

        let dt = dt.clamp(0.0005, 0.05);
        let dur = (clip.frames.len() as f32) / clip.fps.max(1.0);
        let mut return_step_dir = glam::Vec2::ZERO;
        let mut return_step_len = 0.0_f32;
        if self.active {
            let base_speed = if clip.intent.starts_with("sling_keytar") { 0.43 } else { 0.85 };
            let play_speed = base_speed * clip.speed.clamp(0.35, 2.0);
            self.time += dt * play_speed;
            self.blend = (self.blend + dt / self.blend_in_dur.max(0.08)).min(1.0);
            if self.time >= dur {
                self.active = false;
                let dist_xz = glam::Vec2::new(
                    self.root_pos.x + self.root_slip_offset.x,
                    self.root_pos.z + self.root_slip_offset.y,
                )
                .length();
                if clip.root_motion && dist_xz > 0.25 {
                    self.root_pos.x += self.root_slip_offset.x;
                    self.root_pos.z += self.root_slip_offset.y;
                    self.root_slip_offset = glam::Vec2::ZERO;
                    self.prev_stance_contact = None;
                    self.return_phase = ReturnPhase::TurnToOrigin;
                    self.return_phase_t = 0.0;
                    self.return_start_yaw = self.root_yaw;
                    self.return_walk_loop_t = if !clip.return_walk_frames.is_empty() { 0.0 } else { dur * 0.15 };
                    self.return_gait_weight = 0.0;
                }
            }
        } else if self.return_phase != ReturnPhase::None {
            match self.return_phase {
                ReturnPhase::TurnToOrigin => {
                    self.blend = 1.0;
                    self.return_phase_t += dt;
                    let to_orig = glam::Vec2::new(-self.root_pos.x, -self.root_pos.z)
                        .normalize_or(glam::Vec2::new(0.0, -1.0));
                    let tgt_yaw = (-to_orig.x).atan2(-to_orig.y);
                    let u = quintic01(self.return_phase_t / 0.80);
                    self.root_yaw = lerp_angle(self.return_start_yaw, tgt_yaw, u);
                    self.root_pos.y *= (-6.0 * dt).exp();
                    self.return_gait_weight = 0.15 * (u * std::f32::consts::PI).sin();
                    if self.return_phase_t >= 0.80 {
                        self.return_phase = ReturnPhase::WalkToOrigin;
                        self.return_phase_t = 0.0;
                        self.prev_stance_contact = None;
                    }
                }
                ReturnPhase::WalkToOrigin => {
                    self.blend = 1.0;
                    self.return_phase_t += dt;
                    let to_orig = glam::Vec2::new(-self.root_pos.x, -self.root_pos.z);
                    let dist = to_orig.length();
                    if dist <= 0.05 || self.return_phase_t >= 12.0 {
                        self.return_phase = ReturnPhase::TurnToFront;
                        self.return_phase_t = 0.0;
                        self.return_start_yaw = self.root_yaw;
                        self.return_gait_weight = 0.0;
                        self.prev_stance_contact = None;
                    } else {
                        let dir = to_orig / dist;
                        let ease_in = quintic01(self.return_phase_t / 0.45);
                        let ease_out = (dist / 0.45).clamp(0.20, 1.0);
                        let speed = 0.58 * ease_in * ease_out;
                        let step = (speed * dt).min(dist);
                        return_step_dir = dir;
                        return_step_len = step;
                        self.root_pos.x += dir.x * step;
                        self.root_pos.z += dir.y * step;
                        self.root_pos.y *= (-6.0 * dt).exp();
                        let walk_yaw = (-dir.x).atan2(-dir.y);
                        self.root_yaw = lerp_angle(self.root_yaw, walk_yaw, 1.0 - (-6.0 * dt).exp());

                        let (loop_lo, loop_span) = if !clip.return_walk_frames.is_empty() {
                            let r_dur = (clip.return_walk_frames.len() as f32) / clip.fps.max(1.0);
                            (0.0_f32, r_dur.max(0.20))
                        } else {
                            (dur * 0.15, (dur * 0.70).max(0.20))
                        };
                        self.return_walk_loop_t += dt * (speed / 0.78).clamp(0.05, 0.90);
                        if self.return_walk_loop_t >= loop_lo + loop_span {
                            self.return_walk_loop_t = loop_lo + (self.return_walk_loop_t - loop_lo) % loop_span;
                        }
                        self.return_gait_weight = ease_in * (dist / 0.35).clamp(0.0, 1.0);
                    }
                }
                ReturnPhase::TurnToFront => {
                    self.return_phase_t += dt;
                    let u = quintic01(self.return_phase_t / 0.85);
                    self.root_yaw = lerp_angle(self.return_start_yaw, std::f32::consts::PI, u);
                    self.root_pos = self.root_pos.lerp(Vec3::ZERO, 1.0 - (-6.0 * dt).exp());
                    self.return_gait_weight = 0.0;
                    self.blend = (1.0 - u).max(0.0);
                    if self.return_phase_t >= 0.85 {
                        self.stop(avatar);
                        return false;
                    }
                }
                ReturnPhase::None => {}
            }
        } else {
            self.blend = (self.blend - dt / self.blend_out_dur.max(0.10)).max(0.0);
            if self.blend <= 0.001 {
                self.stop(avatar);
                return false;
            }
        }

        let smooth_w = quintic01(self.blend);
        let in_xfade = !self.xfade_bones.is_empty() && self.xfade_t < self.xfade_dur;
        let xf = if in_xfade {
            self.xfade_t = (self.xfade_t + dt).min(self.xfade_dur);
            quintic01(self.xfade_t / self.xfade_dur)
        } else {
            1.0
        };
        let lower_eff = match clip.layer_mask.as_str() {
            "upper" | "head" => 0.0,
            _ => clip.lower_weight.clamp(0.0, 1.0),
        };

        let active_frames: &[MotionFrame] =
            if self.return_phase != ReturnPhase::None && !clip.return_walk_frames.is_empty() {
                &clip.return_walk_frames
            } else {
                &clip.frames
            };
        let active_dur = (active_frames.len() as f32) / clip.fps.max(1.0);
        let sample_t = if self.return_phase != ReturnPhase::None {
            self.return_walk_loop_t.clamp(0.0, (active_dur - 0.001).max(0.0))
        } else {
            self.time.clamp(0.0, (active_dur - 0.001).max(0.0))
        };
        let bone_w = if self.return_phase != ReturnPhase::None {
            self.return_gait_weight
        } else {
            smooth_w
        };
        let f_float = sample_t * clip.fps;
        let f0 = (f_float.floor() as usize).min(active_frames.len() - 1);
        let f1 = if self.return_phase != ReturnPhase::None && !clip.return_walk_frames.is_empty() {
            (f0 + 1) % active_frames.len()
        } else {
            (f0 + 1).min(active_frames.len() - 1)
        };
        let alpha = f_float - f_float.floor();
        let kf0 = &active_frames[f0];
        let kf1 = &active_frames[f1];

        let damp = 1.0 - (-12.0_f32 * dt).exp();
        let bone_damp = if clip.root_motion { 1.0 - (-28.0_f32 * dt).exp() } else { damp };
        let pos_damp = if clip.root_motion { 1.0 - (-28.0_f32 * dt).exp() } else { damp };
        let mut raw_root_pos = Vec3::ZERO;
        let mut raw_root_yaw = std::f32::consts::PI;
        let mut clip_vel_xz = glam::Vec2::ZERO;
        if self.active {
            let cp0 = kf0.pos();
            let cp1 = kf1.pos();
            let (vp0, vp1) = if f1 > f0 {
                (cp0, cp1)
            } else if f0 > 0 {
                (active_frames[f0 - 1].pos(), cp0)
            } else {
                (cp0, cp1)
            };
            let base_speed = if clip.intent.starts_with("sling_keytar") { 0.43 } else { 0.85 };
            let play_speed = base_speed * clip.speed.clamp(0.35, 2.0);
            let dv_x = (vp1[0] - vp0[0]) * clip.fps * play_speed;
            let dv_z = (vp1[2] - vp0[2]) * clip.fps * play_speed;
            clip_vel_xz = if clip.root_motion {
                glam::Vec2::new(dv_x, dv_z)
            } else {
                glam::Vec2::new(-dv_x, -dv_z)
            };
            let x_lim = if clip.root_motion { 6.0 } else if docked { 0.10 } else { 0.22 };
            let z_lim = if clip.root_motion { 6.0 } else if docked { 0.08 } else { 0.14 };
            let px = (cp0[0] + (cp1[0] - cp0[0]) * alpha).clamp(-x_lim, x_lim);
            let py = cp0[1] + (cp1[1] - cp0[1]) * alpha;
            let pz = (cp0[2] + (cp1[2] - cp0[2]) * alpha).clamp(-z_lim, z_lim);
            let mut target_pos = if clip.root_motion {
                Vec3::new(px, py, pz)
            } else {
                Vec3::new(-px, py, -pz)
            };
            raw_root_pos = target_pos;
            let y0 = kf0.yaw();
            let y1 = kf1.yaw();
            let mut target_yaw = std::f32::consts::PI + lerp_angle(y0, y1, alpha);
            raw_root_yaw = target_yaw;
            if in_xfade {
                target_pos = self.xfade_pos.lerp(target_pos, xf);
                target_yaw = lerp_angle(self.xfade_yaw, target_yaw, xf);
            }
            self.root_pos = self.root_pos.lerp(target_pos, pos_damp);
            self.root_yaw = lerp_angle(self.root_yaw, target_yaw, pos_damp);
        }
        if self.return_phase != ReturnPhase::None {
            avatar.root_pos = self.root_pos * lower_eff;
            avatar.root_yaw = lerp_angle(std::f32::consts::PI, self.root_yaw, lower_eff);
        } else {
            avatar.root_pos.x = (self.root_pos.x + self.root_slip_offset.x) * smooth_w * lower_eff;
            avatar.root_pos.y = self.root_pos.y * smooth_w * lower_eff;
            avatar.root_pos.z = (self.root_pos.z + self.root_slip_offset.y) * smooth_w * lower_eff;
            avatar.root_yaw = lerp_angle(std::f32::consts::PI, self.root_yaw, smooth_w * lower_eff);
        }

        let mut raw_bones: Option<HashMap<String, Quat>> = if self.active {
            Some(HashMap::with_capacity(24))
        } else {
            None
        };
        if let (Some(b0), false) = (&kf0.b, clip.bone_names.is_empty()) {
            let b1 = kf1.b.as_ref().unwrap_or(b0);
            let bn_cnt = clip.bone_names.len().min(b0.len() / 4).min(b1.len() / 4);
            for j in 0..bn_cnt {
                let bname = &clip.bone_names[j];
                let off = j * 4;
                let q0 = Quat::from_xyzw(b0[off], b0[off + 1], b0[off + 2], b0[off + 3]).normalize();
                let q1 = Quat::from_xyzw(b1[off], b1[off + 1], b1[off + 2], b1[off + 3]).normalize();
                let mut target_q = q0.slerp(q1, alpha);
                if let Some(rb) = raw_bones.as_mut() {
                    rb.insert(bname.clone(), target_q);
                }
                if in_xfade {
                    if let Some(&q_old) = self.xfade_bones.get(bname) {
                        target_q = q_old.slerp(target_q, xf);
                    }
                }
                let prev = *self.smooth_bones.get(bname).unwrap_or(&target_q);
                let sm = step_quat_capped(prev, target_q, bone_damp, max_ang_rate_rad(bname, clip.root_motion) * dt);
                self.smooth_bones.insert(bname.clone(), sm);
                let bw = bone_w * bone_layer_weight(bname, &clip.layer_mask, clip.upper_weight, clip.lower_weight);
                if bw > 0.001 {
                    avatar.blend_bone_skel_rotation(bname, sm, bw);
                }
            }
        } else if let Some(bones0) = &kf0.bones {
            let bones1 = kf1.bones.as_ref().unwrap_or(bones0);
            for (bname, a0) in bones0 {
                let a1 = bones1.get(bname).unwrap_or(a0);
                let q0 = Quat::from_xyzw(a0[0], a0[1], a0[2], a0[3]).normalize();
                let q1 = Quat::from_xyzw(a1[0], a1[1], a1[2], a1[3]).normalize();
                let mut target_q = q0.slerp(q1, alpha);
                if let Some(rb) = raw_bones.as_mut() {
                    rb.insert(bname.clone(), target_q);
                }
                if in_xfade {
                    if let Some(&q_old) = self.xfade_bones.get(bname) {
                        target_q = q_old.slerp(target_q, xf);
                    }
                }
                let prev = *self.smooth_bones.get(bname).unwrap_or(&target_q);
                let sm = step_quat_capped(prev, target_q, bone_damp, max_ang_rate_rad(bname, clip.root_motion) * dt);
                self.smooth_bones.insert(bname.clone(), sm);
                let bw = bone_w * bone_layer_weight(bname, &clip.layer_mask, clip.upper_weight, clip.lower_weight);
                if bw > 0.001 {
                    avatar.blend_bone_skel_rotation(bname, sm, bw);
                }
            }
        }

        if let Some(rb) = raw_bones {
            let ref_rpos = raw_root_pos * lower_eff;
            let ref_ryaw = lerp_angle(std::f32::consts::PI, raw_root_yaw, lower_eff);
            let joints_zup = avatar.eval_skel_world_positions_zup(ref_rpos, ref_ryaw, &rb, clip.foot_lock);
            self.ref_pose = Some(ReferenceSkeletonPose { joints_zup });
        } else {
            self.ref_pose = None;
        }

        avatar.update_global_poses();
        if clip.foot_lock {
            avatar.ground_feet_to_floor_weighted(if self.return_phase != ReturnPhase::None { 1.0 } else { smooth_w });
        }
        let is_locomoting = self.return_phase == ReturnPhase::WalkToOrigin
            || (self.active && clip_vel_xz.length() > 0.15);
        if clip.foot_lock
            && clip.root_motion
            && lower_eff > 0.5
            && ((self.active && smooth_w > 0.5 && is_locomoting)
                || self.return_phase == ReturnPhase::WalkToOrigin)
        {
            let root_m = glam::Mat4::from_translation(avatar.root_pos)
                * glam::Mat4::from_rotation_y(avatar.root_yaw);
            let contacts: [(u8, &str, f32); 4] = [
                (0, "LeftFoot", avatar.rest_foot_y),
                (1, "LeftToes", avatar.rest_toe_y),
                (2, "RightFoot", avatar.rest_foot_y),
                (3, "RightToes", avatar.rest_toe_y),
            ];
            let mut best: Option<(u8, f32, glam::Vec2)> = None;
            for &(cid, bname, rest_y) in &contacts {
                if let Some(&idx) = avatar.bone_idx.get(bname) {
                    let wp = root_m.transform_point3(avatar.global_pose[idx].w_axis.truncate());
                    let clr = wp.y - rest_y;
                    let xz = glam::Vec2::new(wp.x, wp.z);
                    if best.map_or(true, |(_, bclr, _)| clr < bclr) {
                        best = Some((cid, clr, xz));
                    }
                }
            }
            if let Some((best_id, best_clr, best_xz)) = best {
                if best_clr < 0.028 {
                    if let Some((prev_id, prev_xz)) = self.prev_stance_contact {
                        if prev_id == best_id {
                            let slide = best_xz - prev_xz;
                            let w_stance = (1.0 - best_clr.max(0.0) / 0.028).clamp(0.0, 1.0) * 0.98;
                            let corr = (slide * w_stance).clamp_length_max(0.045);
                            if self.return_phase == ReturnPhase::WalkToOrigin {
                                let dist_orig =
                                    glam::Vec2::new(self.root_pos.x, self.root_pos.z).length();
                                let approach_fade = ((dist_orig - 0.12) / 0.25).clamp(0.0, 1.0);
                                let mut ret_corr = corr * approach_fade;
                                // Never allow stance-foot correction to cancel more than 65% of forward progress toward origin.
                                if return_step_dir.length_squared() > 0.5 {
                                    let back_proj = ret_corr.dot(return_step_dir);
                                    let max_back = return_step_len * 0.65;
                                    if back_proj > max_back {
                                        ret_corr -= return_step_dir * (back_proj - max_back);
                                    }
                                }
                                self.root_pos.x -= ret_corr.x;
                                self.root_pos.z -= ret_corr.y;
                                avatar.root_pos.x -= ret_corr.x;
                                avatar.root_pos.z -= ret_corr.y;
                                self.prev_stance_contact = Some((best_id, best_xz - ret_corr));
                            } else {
                                // Directional anti-slip: strong lock along travel direction, bounded lock laterally during stance
                                let fwd = clip_vel_xz.normalize_or(glam::Vec2::new(0.0, 1.0));
                                let lat = glam::Vec2::new(-fwd.y, fwd.x);
                                let corr_fwd = fwd * (slide.dot(fwd) * w_stance).clamp(-0.045, 0.045);
                                let corr_lat = lat * (slide.dot(lat) * w_stance * 0.78).clamp(-0.018, 0.018);
                                let prev_off = self.root_slip_offset;
                                let mut next_off = prev_off - (corr_fwd + corr_lat);
                                let off_f = next_off.dot(fwd).clamp(-1.20, 1.20);
                                let off_l = next_off.dot(lat).clamp(-0.045, 0.045);
                                next_off = fwd * off_f + lat * off_l;
                                let applied = prev_off - next_off;
                                self.root_slip_offset = next_off;
                                avatar.root_pos.x -= applied.x;
                                avatar.root_pos.z -= applied.y;
                                self.prev_stance_contact = Some((best_id, best_xz - applied));
                            }
                        } else {
                            if self.active {
                                let fwd = clip_vel_xz.normalize_or(glam::Vec2::new(0.0, 1.0));
                                let lat = glam::Vec2::new(-fwd.y, fwd.x);
                                let off_f = self.root_slip_offset.dot(fwd);
                                let off_l = self.root_slip_offset.dot(lat) * 0.65;
                                self.root_slip_offset = fwd * off_f + lat * off_l;
                            }
                            self.prev_stance_contact = Some((best_id, best_xz));
                        }
                    } else {
                        self.prev_stance_contact = Some((best_id, best_xz));
                    }
                } else {
                    self.prev_stance_contact = None;
                }
            } else {
                self.prev_stance_contact = None;
            }
        } else {
            if self.active && !is_locomoting {
                self.root_slip_offset *= (-8.0 * dt).exp();
            }
            self.prev_stance_contact = None;
        }

        if let (Some(f0_arr), false) = (&kf0.f, clip.face_names.is_empty()) {
            let f1_arr = kf1.f.as_ref().unwrap_or(f0_arr);
            let fn_cnt = clip.face_names.len().min(f0_arr.len()).min(f1_arr.len());
            for j in 0..fn_cnt {
                let bs_name = &clip.face_names[j];
                let mut tgt = f0_arr[j] + (f1_arr[j] - f0_arr[j]) * alpha;
                if in_xfade {
                    let old_v = *self.xfade_face.get(bs_name).unwrap_or(&tgt);
                    tgt = old_v + (tgt - old_v) * xf;
                }
                let prev_v = *self.last_face.get(bs_name).unwrap_or(&tgt);
                let sm_v = prev_v + (tgt - prev_v) * damp;
                self.last_face.insert(bs_name.clone(), sm_v);
                let mut w = sm_v * smooth_w;
                if bs_name == "Fcl_MTH_Surprised" && speaking {
                    w *= 0.25;
                }
                avatar.set_blend_weight(bs_name, w);
            }
        } else if let Some(fb0) = &kf0.face_bs {
            let fb1 = kf1.face_bs.as_ref().unwrap_or(fb0);
            for (bs_name, &v0) in fb0 {
                let v1 = *fb1.get(bs_name).unwrap_or(&v0);
                let mut tgt = v0 + (v1 - v0) * alpha;
                if in_xfade {
                    let old_v = *self.xfade_face.get(bs_name).unwrap_or(&tgt);
                    tgt = old_v + (tgt - old_v) * xf;
                }
                let prev_v = *self.last_face.get(bs_name).unwrap_or(&tgt);
                let sm_v = prev_v + (tgt - prev_v) * damp;
                self.last_face.insert(bs_name.clone(), sm_v);
                let mut w = sm_v * smooth_w;
                if bs_name == "Fcl_MTH_Surprised" && speaking {
                    w *= 0.25;
                }
                avatar.set_blend_weight(bs_name, w);
            }
        }

        let gz0 = kf0.gaze_xy();
        let gz1 = kf1.gaze_xy();
        let mut tgt_gx = gz0[0] + (gz1[0] - gz0[0]) * alpha;
        let mut tgt_gy = gz0[1] + (gz1[1] - gz0[1]) * alpha;
        if in_xfade {
            tgt_gx = self.xfade_gaze[0] + (tgt_gx - self.xfade_gaze[0]) * xf;
            tgt_gy = self.xfade_gaze[1] + (tgt_gy - self.xfade_gaze[1]) * xf;
        }
        self.last_gaze[0] += (tgt_gx - self.last_gaze[0]) * damp;
        self.last_gaze[1] += (tgt_gy - self.last_gaze[1]) * damp;
        let q_eye = Quat::from_euler(EulerRot::YXZ, self.last_gaze[0], self.last_gaze[1], 0.0);
        avatar.blend_bone_skel_rotation("LeftEye", q_eye, smooth_w);
        avatar.blend_bone_skel_rotation("RightEye", q_eye, smooth_w);
        true
    }
}

fn lerp_angle(a: f32, b: f32, t: f32) -> f32 {
    let diff = (b - a + std::f32::consts::PI).rem_euclid(std::f32::consts::TAU) - std::f32::consts::PI;
    a + diff * t
}

pub fn compute_ref_tracking_error(
    avatar: &VrmAvatar,
    ref_pose: Option<&ReferenceSkeletonPose>,
) -> RefTrackingError {
    let Some(rp) = ref_pose else {
        return RefTrackingError::default();
    };
    const KEY_BONES: [&str; 22] = [
        "Hips", "Spine", "Chest", "UpperChest", "Neck", "Head",
        "LeftShoulder", "LeftUpperArm", "LeftLowerArm", "LeftHand",
        "RightShoulder", "RightUpperArm", "RightLowerArm", "RightHand",
        "LeftUpperLeg", "LeftLowerLeg", "LeftFoot", "LeftToes",
        "RightUpperLeg", "RightLowerLeg", "RightFoot", "RightToes",
    ];
    let root_m_zup = glam::Mat4::from_rotation_x(std::f32::consts::FRAC_PI_2)
        * glam::Mat4::from_translation(avatar.root_pos)
        * glam::Mat4::from_rotation_y(avatar.root_yaw);

    let mut sum = 0.0_f32;
    let mut cnt = 0_u32;
    let mut max_err_cm = 0.0_f32;
    let mut max_joint = String::new();
    let mut hips_err_cm = 0.0_f32;
    let mut head_err_cm = 0.0_f32;
    let mut hands_sum = 0.0_f32;
    let mut hands_cnt = 0_u32;
    let mut feet_sum = 0.0_f32;
    let mut feet_cnt = 0_u32;
    let mut root_xz_err_cm = 0.0_f32;

    for bname in KEY_BONES {
        if let (Some(&idx), Some(&p_ref)) = (avatar.bone_idx.get(bname), rp.joints_zup.get(bname)) {
            let p_act = root_m_zup.transform_point3(avatar.global_pose[idx].w_axis.truncate());
            let err_cm = (p_act - p_ref).length() * 100.0;
            sum += err_cm;
            cnt += 1;
            if err_cm > max_err_cm {
                max_err_cm = err_cm;
                max_joint = bname.to_string();
            }
            match bname {
                "Hips" => {
                    hips_err_cm = err_cm;
                    root_xz_err_cm = glam::Vec2::new(p_act.x - p_ref.x, p_act.y - p_ref.y).length() * 100.0;
                }
                "Head" => head_err_cm = err_cm,
                "LeftHand" | "RightHand" => {
                    hands_sum += err_cm;
                    hands_cnt += 1;
                }
                "LeftFoot" | "RightFoot" => {
                    feet_sum += err_cm;
                    feet_cnt += 1;
                }
                _ => {}
            }
        }
    }

    RefTrackingError {
        active: cnt > 0,
        mean_err_cm: if cnt > 0 { sum / (cnt as f32) } else { 0.0 },
        max_err_cm,
        max_joint,
        hips_err_cm,
        head_err_cm,
        hands_err_cm: if hands_cnt > 0 { hands_sum / (hands_cnt as f32) } else { 0.0 },
        feet_err_cm: if feet_cnt > 0 { feet_sum / (feet_cnt as f32) } else { 0.0 },
        root_xz_err_cm,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_compact_and_verbose_motion_clips() {
        let compact = serde_json::json!({
            "type": "motion",
            "intent": "wave",
            "fps": 24.0,
            "bone_names": ["RightUpperArm"],
            "face_names": ["Fcl_ALL_Joy"],
            "frames": [
                {"p": [0.0, 0.0, 0.0], "y": 0.1, "b": [0.0, 0.0, 0.0, 1.0], "f": [0.5], "g": [0.02, 0.0]},
                {"p": [0.1, 0.0, 0.0], "y": 0.2, "b": [0.0, 0.7071, 0.0, 0.7071], "f": [1.0], "g": [0.04, 0.0]}
            ]
        });
        let clip = MotionClip::from_json_value(&compact).expect("compact clip");
        assert_eq!(clip.intent, "wave");
        assert_eq!(clip.frames.len(), 2);
        assert_eq!(clip.frames[1].pos(), [0.1, 0.0, 0.0]);

        let verbose = serde_json::json!({
            "intent": "happy",
            "fps": 30.0,
            "frames": [
                {"cum_pos": [0.02, 0.0, 0.0], "cum_yaw_rad": 0.05, "bones": {"Head": [0.0, 0.0, 0.0, 1.0]}, "face_bs": {"Fcl_BRW_Joy": 0.8}, "gaze": [0.0, 0.01]}
            ]
        });
        let vclip = MotionClip::from_json_value(&verbose).expect("verbose clip");
        assert_eq!(vclip.fps, 30.0);
        assert_eq!(vclip.frames[0].yaw(), 0.05);
    }

    #[test]
    fn angle_lerp_wraps_shortest_path() {
        let a = std::f32::consts::PI - 0.1;
        let b = -std::f32::consts::PI + 0.1;
        let mid = lerp_angle(a, b, 0.5);
        assert!(mid.abs() > 3.0);
    }

    #[test]
    fn step_quat_capped_prevents_instant_snaps() {
        let dt = 1.0 / 60.0;
        let damp = 1.0 - (-6.5_f32 * dt).exp();
        let q_prev = Quat::IDENTITY;
        let q_jump = Quat::from_rotation_z(std::f32::consts::FRAC_PI_2);
        let q_next = step_quat_capped(q_prev, q_jump, damp, max_ang_rate_rad("RightUpperArm", false) * dt);
        let step_deg = q_prev.angle_between(q_next).to_degrees();
        assert!(step_deg > 0.5 && step_deg < 4.0, "expected capped step, got {step_deg} deg");
    }

    #[test]
    fn start_clip_snapshots_xfade_when_active() {
        let mut player = MotionPlayer::new();
        let q1 = Quat::from_rotation_x(0.8);
        player.active = true;
        player.blend = 1.0;
        player.smooth_bones.insert("Head".to_string(), q1);
        player.root_pos = Vec3::new(0.05, 0.0, 0.0);

        let clip = MotionClip {
            intent: "wave".to_string(),
            fps: 24.0,
            bone_names: vec!["Head".to_string()],
            face_names: vec![],
            frames: vec![MotionFrame {
                b: Some(vec![0.0, 0.0, 0.0, 1.0]),
                ..Default::default()
            }],
            closed_loop: false,
            ..Default::default()
        };
        player.start_clip(clip);
        assert_eq!(player.xfade_t, 0.0);
        assert!(player.xfade_bones.contains_key("Head"));
        assert!((player.xfade_pos.x - 0.05).abs() < 1e-6);
    }

    #[test]
    fn push_closed_loop_chunk_splices_fast_and_preserves_blend() {
        let mut player = MotionPlayer::new();
        player.active = true;
        player.blend = 0.98;
        player.smooth_bones.insert("Head".to_string(), Quat::from_rotation_y(0.4));
        let clip = MotionClip {
            intent: "sling_keytar_back".to_string(),
            fps: 24.0,
            bone_names: vec!["Head".to_string()],
            face_names: vec![],
            frames: vec![MotionFrame {
                b: Some(vec![0.0, 0.0, 0.0, 1.0]),
                ..Default::default()
            }],
            closed_loop: true,
            ..Default::default()
        };
        player.push_closed_loop_chunk(clip);
        assert_eq!(player.xfade_t, 0.0);
        assert!((player.xfade_dur - 0.05).abs() < 1e-6);
        assert!(player.blend >= 0.95);
        assert!(player.active);
    }

    #[test]
    fn layered_body_mask_isolates_upper_lower_and_head_bones() {
        assert!((bone_layer_weight("RightUpperArm", "upper", 0.85, 0.5) - 0.85).abs() < 1e-6);
        assert_eq!(bone_layer_weight("LeftUpperLeg", "upper", 0.85, 0.5), 0.0);
        assert_eq!(bone_layer_weight("Hips", "upper", 0.85, 0.5), 0.0);

        assert!((bone_layer_weight("LeftUpperLeg", "lower", 0.85, 0.6) - 0.6).abs() < 1e-6);
        assert_eq!(bone_layer_weight("RightUpperArm", "lower", 0.85, 0.6), 0.0);

        assert!((bone_layer_weight("Head", "head", 0.9, 1.0) - 0.9).abs() < 1e-6);
        assert_eq!(bone_layer_weight("RightUpperArm", "head", 0.9, 1.0), 0.0);
    }

    #[test]
    fn custom_planner_fields_parse_and_return_idle_fades_smoothly() {
        let j = serde_json::json!({
            "intent": "gentle_greet",
            "fps": 24.0,
            "layer_mask": "upper",
            "upper_weight": 0.9,
            "lower_weight": 0.0,
            "transition_sec": 0.35,
            "speed": 1.25,
            "foot_lock": false,
            "frames": [{"bones": {"RightUpperArm": [0.0, 0.0, 0.0, 1.0]}}]
        });
        let clip = MotionClip::from_json_value(&j).expect("planner clip");
        assert_eq!(clip.layer_mask, "upper");
        assert!((clip.transition_sec - 0.35).abs() < 1e-6);
        assert!((clip.speed - 1.25).abs() < 1e-6);
        assert!(!clip.foot_lock);

        let mut player = MotionPlayer::new();
        player.start_clip(clip);
        assert!(player.active);
        let stop_clip = MotionClip {
            intent: "__return_idle__".to_string(),
            transition_sec: 0.40,
            ..Default::default()
        };
        player.start_clip(stop_clip);
        assert!(!player.active);
        assert!((player.blend_out_dur - 0.40).abs() < 1e-6);
    }

    #[test]
    fn root_motion_returns_to_origin_by_turning_and_walking_slowly() {
        let glb_path = std::path::Path::new("../avatar-godot/assets/models/iroha_pbr.glb");
        let mut av = VrmAvatar::load(glb_path, None, None, crate::vrm::KeytarMode::Stand).expect("load glb");
        av.apply_natural_pose(0.0, false, 0.0, 0.0);
        av.update_global_poses();

        let frames: Vec<MotionFrame> = (0..30)
            .map(|i| {
                let t = (i as f32) / 29.0;
                let sw = 20.0_f32.to_radians() * (t * std::f32::consts::TAU).sin();
                let ql = Quat::from_rotation_x(sw);
                let qr = Quat::from_rotation_x(-sw);
                let mut bones = HashMap::new();
                bones.insert("LeftUpperLeg".to_string(), [ql.x, ql.y, ql.z, ql.w]);
                bones.insert("RightUpperLeg".to_string(), [qr.x, qr.y, qr.z, qr.w]);
                MotionFrame {
                    p: Some([0.0, 0.0, 2.0 * t]),
                    y: Some(0.0),
                    bones: Some(bones),
                    ..Default::default()
                }
            })
            .collect();
        let clip = MotionClip {
            intent: "walk_test".to_string(),
            fps: 30.0,
            frames,
            layer_mask: "full".to_string(),
            upper_weight: 1.0,
            lower_weight: 1.0,
            speed: 1.0,
            transition_sec: 0.25,
            root_motion: true,
            foot_lock: false,
            ..Default::default()
        };

        let mut player = MotionPlayer::new();
        player.start_clip(clip);

        let dt = 1.0 / 30.0;
        for _ in 0..40 {
            av.apply_natural_pose(0.0, false, 0.0, 0.0);
            player.update(&mut av, dt, false, false);
        }
        assert!(av.root_pos.z > 1.75, "Expected forward reach near 2.0m, got {:?}", av.root_pos);

        // 0.6s after clip end, avatar must still be turning/returning calmly rather than snapping back
        for _ in 0..18 {
            av.apply_natural_pose(0.0, false, 0.0, 0.0);
            player.update(&mut av, dt, false, false);
        }
        assert!(player.is_active(), "Player should still be in smooth return cycle");
        assert!(av.root_pos.z > 1.5, "Avatar snapped back too fast: {:?}", av.root_pos);

        let mut prev_pos = av.root_pos;
        let mut max_speed = 0.0_f32;
        let mut finished = false;
        for _ in 0..240 {
            av.apply_natural_pose(0.0, false, 0.0, 0.0);
            let running = player.update(&mut av, dt, false, false);
            let sp = (av.root_pos - prev_pos).length() / dt;
            max_speed = max_speed.max(sp);
            prev_pos = av.root_pos;
            if !running {
                finished = true;
                break;
            }
        }
        assert!(finished, "Smooth walk-back did not finish within 8s (pos={:?})", av.root_pos);
        assert!(max_speed <= 0.85, "Return walk speed too fast: {max_speed:.3} m/s");
        assert!(
            glam::Vec2::new(av.root_pos.x, av.root_pos.z).length() < 0.05,
            "Did not return to origin: {:?}",
            av.root_pos
        );
        assert!(
            (av.root_yaw - std::f32::consts::PI).sin().abs() < 0.15
                && (av.root_yaw - std::f32::consts::PI).cos() > 0.95,
            "Did not return to facing front (PI): yaw={:.3}",
            av.root_yaw
        );
    }

    #[test]
    fn walking_root_motion_prevents_stance_foot_skating() {
        let glb_path = std::path::Path::new("../avatar-godot/assets/models/iroha_pbr.glb");
        let mut av = VrmAvatar::load(glb_path, None, None, crate::vrm::KeytarMode::Stand).expect("load glb");
        av.apply_natural_pose(0.0, false, 0.0, 0.0);
        av.update_global_poses();

        // Build a deterministic 30 FPS forward walking clip with fast knee flexion (~4.5 rad/s peak)
        // and forward root motion (~0.8 m/s).
        let n_frames = 45;
        let frames: Vec<MotionFrame> = (0..n_frames)
            .map(|i| {
                let t = (i as f32) / 30.0;
                let phase = t * std::f32::consts::TAU * 1.15;
                let hip_l = 22.0_f32.to_radians() * phase.sin();
                let hip_r = -22.0_f32.to_radians() * phase.sin();
                let knee_l = -35.0_f32.to_radians() * (-phase.cos()).max(0.0);
                let knee_r = -35.0_f32.to_radians() * (phase.cos()).max(0.0);
                let mut bones = HashMap::new();
                for (name, ang) in [
                    ("LeftUpperLeg", hip_l),
                    ("RightUpperLeg", hip_r),
                    ("LeftLowerLeg", knee_l),
                    ("RightLowerLeg", knee_r),
                ] {
                    let q = Quat::from_rotation_x(ang);
                    bones.insert(name.to_string(), [q.x, q.y, q.z, q.w]);
                }
                MotionFrame {
                    p: Some([0.0, 0.0, 0.80 * t]),
                    y: Some(0.0),
                    bones: Some(bones),
                    ..Default::default()
                }
            })
            .collect();

        let clip = MotionClip {
            intent: "walk_anti_slip_test".to_string(),
            fps: 30.0,
            frames,
            layer_mask: "full".to_string(),
            upper_weight: 1.0,
            lower_weight: 1.0,
            speed: 1.0,
            transition_sec: 0.15,
            root_motion: true,
            foot_lock: true,
            ..Default::default()
        };

        let mut player = MotionPlayer::new();
        player.start_clip(clip);

        let dt = 1.0 / 60.0;
        let mut max_knee_rad = 0.0_f32;
        let mut prev_stance: Option<(u8, glam::Vec2)> = None;
        let mut slip_speeds = Vec::new();

        for step in 0..85 {
            av.apply_natural_pose(0.0, false, 0.0, 0.0);
            player.update(&mut av, dt, false, false);
            if let Some(&q_lk) = player.smooth_bones.get("LeftLowerLeg") {
                max_knee_rad = max_knee_rad.max(q_lk.angle_between(Quat::IDENTITY));
            }
            if step >= 15 {
                let root_m = glam::Mat4::from_translation(av.root_pos)
                    * glam::Mat4::from_rotation_y(av.root_yaw);
                let contacts: [(u8, &str, f32); 4] = [
                    (0, "LeftFoot", av.rest_foot_y),
                    (1, "LeftToes", av.rest_toe_y),
                    (2, "RightFoot", av.rest_foot_y),
                    (3, "RightToes", av.rest_toe_y),
                ];
                let mut best: Option<(u8, f32, glam::Vec2)> = None;
                for &(cid, bname, rest_y) in &contacts {
                    if let Some(&idx) = av.bone_idx.get(bname) {
                        let wp = root_m.transform_point3(av.global_pose[idx].w_axis.truncate());
                        let clr = wp.y - rest_y;
                        let xz = glam::Vec2::new(wp.x, wp.z);
                        if best.map_or(true, |(_, bclr, _)| clr < bclr) {
                            best = Some((cid, clr, xz));
                        }
                    }
                }
                if let Some((cid, clr, xz)) = best {
                    if clr < 0.015 {
                        if let Some((pid, pxz)) = prev_stance {
                            if pid == cid {
                                slip_speeds.push((xz - pxz).length() / dt);
                            }
                        }
                        prev_stance = Some((cid, xz));
                    } else {
                        prev_stance = None;
                    }
                }
            }
        }

        let target_knee_rad = 35.0_f32.to_radians();
        assert!(
            max_knee_rad >= target_knee_rad * 0.80,
            "Knee flexion throttled: max={:.3} rad vs target={:.3} rad",
            max_knee_rad,
            target_knee_rad
        );
        assert!(!slip_speeds.is_empty(), "Expected grounded stance samples");
        let mean_slip = slip_speeds.iter().sum::<f32>() / (slip_speeds.len() as f32);
        assert!(
            mean_slip < 0.08,
            "Stance foot skated too much: mean_slip={mean_slip:.4} m/s"
        );
    }

    #[test]
    fn root_motion_with_foot_lock_completes_return_to_idle() {
        let glb_path = std::path::Path::new("../avatar-godot/assets/models/iroha_pbr.glb");
        let mut av = VrmAvatar::load(glb_path, None, None, crate::vrm::KeytarMode::Stand).expect("load glb");
        av.apply_natural_pose(0.0, false, 0.0, 0.0);
        av.update_global_poses();

        let make_walk_frame = |t: f32, z_pos: f32| {
            let phase = t * std::f32::consts::TAU * 1.15;
            let hip_l = 22.0_f32.to_radians() * phase.sin();
            let hip_r = -22.0_f32.to_radians() * phase.sin();
            let knee_l = -35.0_f32.to_radians() * (-phase.cos()).max(0.0);
            let knee_r = -35.0_f32.to_radians() * (phase.cos()).max(0.0);
            let mut bones = HashMap::new();
            for (name, ang) in [
                ("LeftUpperLeg", hip_l),
                ("RightUpperLeg", hip_r),
                ("LeftLowerLeg", knee_l),
                ("RightLowerLeg", knee_r),
            ] {
                let q = Quat::from_rotation_x(ang);
                bones.insert(name.to_string(), [q.x, q.y, q.z, q.w]);
            }
            MotionFrame {
                p: Some([0.0, 0.0, z_pos]),
                y: Some(0.0),
                bones: Some(bones),
                ..Default::default()
            }
        };

        let frames: Vec<MotionFrame> = (0..45)
            .map(|i| {
                let t = (i as f32) / 30.0;
                make_walk_frame(t, 1.35 * t)
            })
            .collect();
        let return_walk_frames: Vec<MotionFrame> = (0..30)
            .map(|i| {
                let t = (i as f32) / 30.0;
                make_walk_frame(t, 0.0)
            })
            .collect();

        let clip = MotionClip {
            intent: "walk_foot_lock_return_test".to_string(),
            fps: 30.0,
            frames,
            return_walk_frames,
            layer_mask: "full".to_string(),
            upper_weight: 1.0,
            lower_weight: 1.0,
            speed: 1.0,
            transition_sec: 0.20,
            root_motion: true,
            foot_lock: true,
            ..Default::default()
        };

        let mut player = MotionPlayer::new();
        player.start_clip(clip);

        let dt = 1.0 / 60.0;
        let mut max_z = 0.0_f32;
        let mut finished = false;
        for _ in 0..720 {
            av.apply_natural_pose(0.0, false, 0.0, 0.0);
            let running = player.update(&mut av, dt, false, false);
            max_z = max_z.max(av.root_pos.z);
            if !running {
                finished = true;
                break;
            }
        }

        assert!(max_z > 0.35, "Expected forward walk z > 0.35m, got {max_z:.3}");
        assert!(finished, "Walk-back with foot_lock=true stalled (phase={:?}, pos={:?})", player.return_phase, av.root_pos);
        assert!(!player.is_active());
        assert_eq!(player.return_phase, ReturnPhase::None);
        assert!(
            glam::Vec2::new(av.root_pos.x, av.root_pos.z).length() < 0.05,
            "Did not return to origin: {:?}",
            av.root_pos
        );
        assert!(
            (av.root_yaw - std::f32::consts::PI).sin().abs() < 0.15
                && (av.root_yaw - std::f32::consts::PI).cos() > 0.95,
            "Did not return to facing front (PI): yaw={:.3}",
            av.root_yaw
        );
    }

    #[test]
    fn reference_pose_overlay_and_error_metric_track_raw_dataset_gt() {
        let glb_path = std::path::Path::new("../avatar-godot/assets/models/iroha_pbr.glb");
        let mut av = VrmAvatar::load(glb_path, None, None, crate::vrm::KeytarMode::Stand).expect("load glb");
        av.apply_natural_pose(0.0, false, 0.0, 0.0);
        av.update_global_poses();

        let q_arm = Quat::from_rotation_z(30.0_f32.to_radians());
        let mut bones = HashMap::new();
        bones.insert("LeftUpperArm".to_string(), [q_arm.x, q_arm.y, q_arm.z, q_arm.w]);
        let frames: Vec<MotionFrame> = (0..30)
            .map(|_| MotionFrame {
                p: Some([0.0, 0.0, 0.0]),
                y: Some(0.1),
                bones: Some(bones.clone()),
                ..Default::default()
            })
            .collect();
        let clip = MotionClip {
            intent: "ref_gt_test".to_string(),
            fps: 30.0,
            frames,
            layer_mask: "full".to_string(),
            upper_weight: 1.0,
            lower_weight: 1.0,
            speed: 1.0,
            transition_sec: 0.08,
            root_motion: true,
            foot_lock: true,
            ..Default::default()
        };

        let mut player = MotionPlayer::new();
        player.start_clip(clip);
        for _ in 0..25 {
            av.node_r.copy_from_slice(&av.node_rest_r);
            player.update(&mut av, 1.0 / 60.0, false, false);
        }
        let rp = player.reference_pose().expect("reference pose should be active");
        assert!(rp.joints_zup.contains_key("Head"));
        assert!(rp.joints_zup.contains_key("LeftHand"));

        // Converged actual pose should closely match raw GT
        let err_ok = compute_ref_tracking_error(&av, Some(rp));
        assert!(err_ok.active);
        assert!(err_ok.mean_err_cm < 1.5, "expected <1.5 cm converged error, got {:.2}", err_ok.mean_err_cm);

        // Perturb root_pos by 0.20 m -> error should jump by ~20 cm
        av.root_pos.x += 0.20;
        let err_dev = compute_ref_tracking_error(&av, Some(rp));
        assert!(err_dev.root_xz_err_cm > 18.0 && err_dev.root_xz_err_cm < 22.0, "got {:.2}", err_dev.root_xz_err_cm);
    }
}
