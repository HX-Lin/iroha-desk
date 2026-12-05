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
}

fn default_fps() -> f32 {
    24.0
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

pub struct MotionPlayer {
    clip: Option<MotionClip>,
    time: f32,
    active: bool,
    blend: f32,
    smooth_bones: HashMap<String, Quat>,
    root_pos: Vec3,
    root_yaw: f32,
}

impl Default for MotionPlayer {
    fn default() -> Self {
        Self::new()
    }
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
        }
    }

    pub fn is_active(&self) -> bool {
        self.active || self.blend > 0.005
    }

    pub fn start_clip(&mut self, mut clip: MotionClip) {
        if clip.frames.is_empty() {
            return;
        }
        clip.fps = clip.fps.max(1.0);
        self.clip = Some(clip);
        self.time = 0.0;
        self.active = true;
    }

    pub fn stop(&mut self, avatar: &mut VrmAvatar) {
        self.active = false;
        self.blend = 0.0;
        self.clip = None;
        self.smooth_bones.clear();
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
        if !self.active && self.blend <= 0.005 {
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

        let dur = (clip.frames.len() as f32) / clip.fps.max(1.0);
        if self.active {
            self.time += dt;
            self.blend = (self.blend + dt / 0.45).min(1.0);
            if self.time >= dur {
                self.active = false;
            }
        } else {
            self.blend = (self.blend - dt / 0.75).max(0.0);
            if self.blend <= 0.001 {
                self.stop(avatar);
                return false;
            }
        }

        let smooth_w = 0.5 - 0.5 * (std::f32::consts::PI * self.blend.clamp(0.0, 1.0)).cos();
        let clamped_t = self.time.clamp(0.0, (dur - 0.001).max(0.0));
        let f_float = clamped_t * clip.fps;
        let f0 = (f_float.floor() as usize).min(clip.frames.len() - 1);
        let f1 = (f0 + 1).min(clip.frames.len() - 1);
        let alpha = f_float - f_float.floor();
        let kf0 = &clip.frames[f0];
        let kf1 = &clip.frames[f1];

        let damp = 1.0 - (-18.0 * dt).exp();
        if self.active {
            let cp0 = kf0.pos();
            let cp1 = kf1.pos();
            let x_lim = if docked { 0.10 } else { 0.22 };
            let z_lim = if docked { 0.08 } else { 0.14 };
            let target_pos = Vec3::new(
                -(cp0[0] + (cp1[0] - cp0[0]) * alpha).clamp(-x_lim, x_lim),
                cp0[1] + (cp1[1] - cp0[1]) * alpha,
                -(cp0[2] + (cp1[2] - cp0[2]) * alpha).clamp(-z_lim, z_lim),
            );
            let y0 = kf0.yaw();
            let y1 = kf1.yaw();
            let target_yaw = std::f32::consts::PI + lerp_angle(y0, y1, alpha);
            self.root_pos = self.root_pos.lerp(target_pos, damp);
            self.root_yaw = lerp_angle(self.root_yaw, target_yaw, damp);
        }
        avatar.root_pos.x = self.root_pos.x * smooth_w;
        avatar.root_pos.y = self.root_pos.y * smooth_w;
        avatar.root_pos.z = self.root_pos.z * smooth_w;
        avatar.root_yaw = lerp_angle(std::f32::consts::PI, self.root_yaw, smooth_w);

        if let (Some(b0), false) = (&kf0.b, clip.bone_names.is_empty()) {
            let b1 = kf1.b.as_ref().unwrap_or(b0);
            let bn_cnt = clip.bone_names.len().min(b0.len() / 4).min(b1.len() / 4);
            for j in 0..bn_cnt {
                let bname = &clip.bone_names[j];
                let off = j * 4;
                let q0 = Quat::from_xyzw(b0[off], b0[off + 1], b0[off + 2], b0[off + 3]).normalize();
                let q1 = Quat::from_xyzw(b1[off], b1[off + 1], b1[off + 2], b1[off + 3]).normalize();
                let prev = *self.smooth_bones.get(bname).unwrap_or(&q0);
                let sm = prev.slerp(q0.slerp(q1, alpha), damp);
                self.smooth_bones.insert(bname.clone(), sm);
                avatar.blend_bone_skel_rotation(bname, sm, smooth_w);
            }
        } else if let Some(bones0) = &kf0.bones {
            let bones1 = kf1.bones.as_ref().unwrap_or(bones0);
            for (bname, a0) in bones0 {
                let a1 = bones1.get(bname).unwrap_or(a0);
                let q0 = Quat::from_xyzw(a0[0], a0[1], a0[2], a0[3]).normalize();
                let q1 = Quat::from_xyzw(a1[0], a1[1], a1[2], a1[3]).normalize();
                let prev = *self.smooth_bones.get(bname).unwrap_or(&q0);
                let sm = prev.slerp(q0.slerp(q1, alpha), damp);
                self.smooth_bones.insert(bname.clone(), sm);
                avatar.blend_bone_skel_rotation(bname, sm, smooth_w);
            }
        }

        avatar.update_global_poses();
        avatar.ground_feet_to_floor_weighted(smooth_w);

        if let (Some(f0_arr), false) = (&kf0.f, clip.face_names.is_empty()) {
            let f1_arr = kf1.f.as_ref().unwrap_or(f0_arr);
            let fn_cnt = clip.face_names.len().min(f0_arr.len()).min(f1_arr.len());
            for j in 0..fn_cnt {
                let bs_name = &clip.face_names[j];
                let mut w = (f0_arr[j] + (f1_arr[j] - f0_arr[j]) * alpha) * smooth_w;
                if bs_name == "Fcl_MTH_Surprised" && speaking {
                    w *= 0.25;
                }
                avatar.set_blend_weight(bs_name, w);
            }
        } else if let Some(fb0) = &kf0.face_bs {
            let fb1 = kf1.face_bs.as_ref().unwrap_or(fb0);
            for (bs_name, &v0) in fb0 {
                let v1 = *fb1.get(bs_name).unwrap_or(&v0);
                let mut w = (v0 + (v1 - v0) * alpha) * smooth_w;
                if bs_name == "Fcl_MTH_Surprised" && speaking {
                    w *= 0.25;
                }
                avatar.set_blend_weight(bs_name, w);
            }
        }

        let gz0 = kf0.gaze_xy();
        let gz1 = kf1.gaze_xy();
        let q_eye = Quat::from_euler(
            EulerRot::YXZ,
            gz0[0] + (gz1[0] - gz0[0]) * alpha,
            gz0[1] + (gz1[1] - gz0[1]) * alpha,
            0.0,
        );
        avatar.blend_bone_skel_rotation("LeftEye", q_eye, smooth_w);
        avatar.blend_bone_skel_rotation("RightEye", q_eye, smooth_w);
        true
    }
}

fn lerp_angle(a: f32, b: f32, t: f32) -> f32 {
    let diff = (b - a + std::f32::consts::PI).rem_euclid(std::f32::consts::TAU) - std::f32::consts::PI;
    a + diff * t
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
}
