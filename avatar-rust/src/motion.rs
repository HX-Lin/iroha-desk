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
    pub closed_loop: bool,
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
fn max_ang_rate_rad(bone_name: &str) -> f32 {
    if bone_name.contains("Arm") || bone_name.contains("Hand") || bone_name.contains("Shoulder") {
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
        }
    }

    pub fn is_active(&self) -> bool {
        self.active || self.blend > 0.005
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
        } else {
            self.start_clip(clip);
        }
    }

    pub fn stop(&mut self, avatar: &mut VrmAvatar) {
        self.active = false;
        self.blend = 0.0;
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

        let dt = dt.clamp(0.0005, 0.05);
        let dur = (clip.frames.len() as f32) / clip.fps.max(1.0);
        if self.active {
            let base_speed = if clip.intent.starts_with("sling_keytar") { 0.43 } else { 0.85 };
            let play_speed = base_speed * clip.speed.clamp(0.35, 2.0);
            self.time += dt * play_speed;
            self.blend = (self.blend + dt / self.blend_in_dur.max(0.08)).min(1.0);
            if self.time >= dur {
                self.active = false;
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

        let clamped_t = self.time.clamp(0.0, (dur - 0.001).max(0.0));
        let f_float = clamped_t * clip.fps;
        let f0 = (f_float.floor() as usize).min(clip.frames.len() - 1);
        let f1 = (f0 + 1).min(clip.frames.len() - 1);
        let alpha = f_float - f_float.floor();
        let kf0 = &clip.frames[f0];
        let kf1 = &clip.frames[f1];

        let damp = 1.0 - (-6.5_f32 * dt).exp();
        if self.active {
            let cp0 = kf0.pos();
            let cp1 = kf1.pos();
            let x_lim = if docked { 0.10 } else { 0.22 };
            let z_lim = if docked { 0.08 } else { 0.14 };
            let mut target_pos = Vec3::new(
                -(cp0[0] + (cp1[0] - cp0[0]) * alpha).clamp(-x_lim, x_lim),
                cp0[1] + (cp1[1] - cp0[1]) * alpha,
                -(cp0[2] + (cp1[2] - cp0[2]) * alpha).clamp(-z_lim, z_lim),
            );
            let y0 = kf0.yaw();
            let y1 = kf1.yaw();
            let mut target_yaw = std::f32::consts::PI + lerp_angle(y0, y1, alpha);
            if in_xfade {
                target_pos = self.xfade_pos.lerp(target_pos, xf);
                target_yaw = lerp_angle(self.xfade_yaw, target_yaw, xf);
            }
            self.root_pos = self.root_pos.lerp(target_pos, damp);
            self.root_yaw = lerp_angle(self.root_yaw, target_yaw, damp);
        }
        avatar.root_pos.x = self.root_pos.x * smooth_w * lower_eff;
        avatar.root_pos.y = self.root_pos.y * smooth_w * lower_eff;
        avatar.root_pos.z = self.root_pos.z * smooth_w * lower_eff;
        avatar.root_yaw = lerp_angle(std::f32::consts::PI, self.root_yaw, smooth_w * lower_eff);

        if let (Some(b0), false) = (&kf0.b, clip.bone_names.is_empty()) {
            let b1 = kf1.b.as_ref().unwrap_or(b0);
            let bn_cnt = clip.bone_names.len().min(b0.len() / 4).min(b1.len() / 4);
            for j in 0..bn_cnt {
                let bname = &clip.bone_names[j];
                let off = j * 4;
                let q0 = Quat::from_xyzw(b0[off], b0[off + 1], b0[off + 2], b0[off + 3]).normalize();
                let q1 = Quat::from_xyzw(b1[off], b1[off + 1], b1[off + 2], b1[off + 3]).normalize();
                let mut target_q = q0.slerp(q1, alpha);
                if in_xfade {
                    if let Some(&q_old) = self.xfade_bones.get(bname) {
                        target_q = q_old.slerp(target_q, xf);
                    }
                }
                let prev = *self.smooth_bones.get(bname).unwrap_or(&target_q);
                let sm = step_quat_capped(prev, target_q, damp, max_ang_rate_rad(bname) * dt);
                self.smooth_bones.insert(bname.clone(), sm);
                let bw = smooth_w * bone_layer_weight(bname, &clip.layer_mask, clip.upper_weight, clip.lower_weight);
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
                if in_xfade {
                    if let Some(&q_old) = self.xfade_bones.get(bname) {
                        target_q = q_old.slerp(target_q, xf);
                    }
                }
                let prev = *self.smooth_bones.get(bname).unwrap_or(&target_q);
                let sm = step_quat_capped(prev, target_q, damp, max_ang_rate_rad(bname) * dt);
                self.smooth_bones.insert(bname.clone(), sm);
                let bw = smooth_w * bone_layer_weight(bname, &clip.layer_mask, clip.upper_weight, clip.lower_weight);
                if bw > 0.001 {
                    avatar.blend_bone_skel_rotation(bname, sm, bw);
                }
            }
        }

        avatar.update_global_poses();
        if clip.foot_lock {
            avatar.ground_feet_to_floor_weighted(smooth_w);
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
        let q_next = step_quat_capped(q_prev, q_jump, damp, max_ang_rate_rad("RightUpperArm") * dt);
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
}
