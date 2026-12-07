use bytemuck::{Pod, Zeroable};
use glam::{Mat3, Mat4, Quat, Vec3, Vec4};
use std::time::Instant;

use crate::micro_dyn::{
    BodyDef, ContactPadDef, ContactResult, MicroDynParams, MicroDynamicsEngine, MAX_BODIES,
    MAX_CONTACTS,
};
use crate::vrm::{KeytarMode, VrmAvatar};

pub const MAX_DEBUG_VERTICES: usize = 8192;
const BODY_MASS_KG: f32 = 52.0;

#[inline]
pub fn z_up_mat() -> Mat4 {
    Mat4::from_rotation_x(std::f32::consts::FRAC_PI_2)
}

#[inline]
pub fn z_up_quat() -> Quat {
    Quat::from_rotation_x(std::f32::consts::FRAC_PI_2)
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PhysicsParams {
    pub enabled: bool,
    pub kp: f32,
    pub kd: f32,
    pub torque_limit: f32,
    pub gravity: f32,
    pub body_mass: f32,
    pub keytar_mass: f32,
    pub floor_friction: f32,
    pub solref_tc: f32,
    pub show_floor: bool,
    pub show_com: bool,
    pub show_forces: bool,
    pub show_skeleton: bool,
    pub show_colliders: bool,
}

impl Default for PhysicsParams {
    fn default() -> Self {
        Self {
            enabled: true,
            kp: 240.0,
            kd: 11.0,
            torque_limit: 95.0,
            gravity: 9.81,
            body_mass: BODY_MASS_KG,
            keytar_mass: 3.4,
            floor_friction: 1.35,
            solref_tc: 0.020,
            show_floor: true,
            show_com: true,
            show_forces: true,
            show_skeleton: false,
            show_colliders: false,
        }
    }
}

impl PhysicsParams {
    pub fn sanitized(mut self) -> Self {
        self.kp = self.kp.clamp(10.0, 400.0);
        self.kd = self.kd.clamp(1.0, 80.0);
        self.torque_limit = self.torque_limit.clamp(5.0, 200.0);
        self.gravity = self.gravity.clamp(0.0, 25.0);
        self.body_mass = self.body_mass.clamp(25.0, 110.0);
        self.keytar_mass = self.keytar_mass.clamp(0.2, 15.0);
        self.floor_friction = self.floor_friction.clamp(0.05, 2.0);
        self.solref_tc = self.solref_tc.clamp(0.006, 0.10);
        self
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct PhysicsTelemetry {
    pub com: Vec3,
    pub com_vel: Vec3,
    pub grf_left: Vec3,
    pub grf_right: Vec3,
    pub foot_contact_l: bool,
    pub foot_contact_r: bool,
    pub kinetic_energy_j: f32,
    pub peak_torque_nm: f32,
    pub com_support_offset_m: f32,
    pub physics_hz: f32,
    pub total_mass_kg: f32,
    pub step_us: f32,
    pub memory_kb: f32,
    pub pgs_iters: u32,
    pub pgs_residual: f32,
    pub active_contacts: u32,
    pub sliding_contacts: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct DebugVertex {
    pub pos: [f32; 3],
    pub color: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct StageUniform {
    pub shadow_casters: [[f32; 4]; 4],
    pub stage_params: [f32; 4],
    pub bg_color: [f32; 4],
}

impl Default for StageUniform {
    fn default() -> Self {
        Self {
            shadow_casters: [[0.0; 4]; 4],
            stage_params: [1.0, 0.5, 5.5, 0.0],
            bg_color: [0.941, 0.961, 0.949, 1.0],
        }
    }
}

#[derive(Clone, Copy)]
struct BoneTemplate {
    name: &'static str,
    parent_name: Option<&'static str>,
    fallback_parent: Option<&'static str>,
    mass: f32,
    diag_inertia: Vec3,
    kp_scale: f32,
    kd_scale: f32,
    t_scale: f32,
    min_inertia: f32,
    max_err: f32,
}

const BONE_TEMPLATES: [BoneTemplate; 22] = [
    BoneTemplate { name: "Hips", parent_name: None, fallback_parent: None, mass: 11.0, diag_inertia: Vec3::splat(0.22), kp_scale: 1.35, kd_scale: 0.85, t_scale: 1.8, min_inertia: 0.04, max_err: 1.2 },
    BoneTemplate { name: "Spine", parent_name: Some("Hips"), fallback_parent: None, mass: 8.5, diag_inertia: Vec3::splat(0.16), kp_scale: 1.25, kd_scale: 0.80, t_scale: 1.6, min_inertia: 0.04, max_err: 1.2 },
    BoneTemplate { name: "Chest", parent_name: Some("Spine"), fallback_parent: Some("Hips"), mass: 7.5, diag_inertia: Vec3::splat(0.14), kp_scale: 1.20, kd_scale: 0.80, t_scale: 1.5, min_inertia: 0.04, max_err: 1.2 },
    BoneTemplate { name: "UpperChest", parent_name: Some("Chest"), fallback_parent: Some("Spine"), mass: 3.5, diag_inertia: Vec3::splat(0.08), kp_scale: 1.15, kd_scale: 0.78, t_scale: 1.2, min_inertia: 0.04, max_err: 1.2 },
    BoneTemplate { name: "Neck", parent_name: Some("UpperChest"), fallback_parent: Some("Chest"), mass: 1.2, diag_inertia: Vec3::splat(0.025), kp_scale: 1.05, kd_scale: 0.75, t_scale: 0.60, min_inertia: 0.04, max_err: 1.2 },
    BoneTemplate { name: "Head", parent_name: Some("Neck"), fallback_parent: Some("Chest"), mass: 4.2, diag_inertia: Vec3::splat(0.045), kp_scale: 1.00, kd_scale: 0.75, t_scale: 0.80, min_inertia: 0.04, max_err: 1.2 },
    BoneTemplate { name: "LeftShoulder", parent_name: Some("UpperChest"), fallback_parent: Some("Chest"), mass: 1.1, diag_inertia: Vec3::splat(0.03), kp_scale: 1.10, kd_scale: 0.75, t_scale: 0.95, min_inertia: 0.04, max_err: 1.2 },
    BoneTemplate { name: "LeftUpperArm", parent_name: Some("LeftShoulder"), fallback_parent: Some("Chest"), mass: 1.9, diag_inertia: Vec3::splat(0.04), kp_scale: 1.05, kd_scale: 0.72, t_scale: 1.10, min_inertia: 0.04, max_err: 1.2 },
    BoneTemplate { name: "LeftLowerArm", parent_name: Some("LeftUpperArm"), fallback_parent: None, mass: 1.2, diag_inertia: Vec3::splat(0.025), kp_scale: 1.00, kd_scale: 0.70, t_scale: 0.80, min_inertia: 0.04, max_err: 1.2 },
    BoneTemplate { name: "LeftHand", parent_name: Some("LeftLowerArm"), fallback_parent: None, mass: 0.45, diag_inertia: Vec3::splat(0.01), kp_scale: 0.95, kd_scale: 0.70, t_scale: 0.45, min_inertia: 0.04, max_err: 1.2 },
    BoneTemplate { name: "RightShoulder", parent_name: Some("UpperChest"), fallback_parent: Some("Chest"), mass: 1.1, diag_inertia: Vec3::splat(0.03), kp_scale: 1.10, kd_scale: 0.75, t_scale: 0.95, min_inertia: 0.04, max_err: 1.2 },
    BoneTemplate { name: "RightUpperArm", parent_name: Some("RightShoulder"), fallback_parent: Some("Chest"), mass: 1.9, diag_inertia: Vec3::splat(0.04), kp_scale: 1.05, kd_scale: 0.72, t_scale: 1.10, min_inertia: 0.04, max_err: 1.2 },
    BoneTemplate { name: "RightLowerArm", parent_name: Some("RightUpperArm"), fallback_parent: None, mass: 1.2, diag_inertia: Vec3::splat(0.025), kp_scale: 1.00, kd_scale: 0.70, t_scale: 0.80, min_inertia: 0.04, max_err: 1.2 },
    BoneTemplate { name: "RightHand", parent_name: Some("RightLowerArm"), fallback_parent: None, mass: 0.45, diag_inertia: Vec3::splat(0.01), kp_scale: 0.95, kd_scale: 0.70, t_scale: 0.45, min_inertia: 0.04, max_err: 1.2 },
    BoneTemplate { name: "LeftUpperLeg", parent_name: Some("Hips"), fallback_parent: None, mass: 5.2, diag_inertia: Vec3::splat(0.12), kp_scale: 1.75, kd_scale: 0.95, t_scale: 6.0, min_inertia: 0.90, max_err: 0.45 },
    BoneTemplate { name: "LeftLowerLeg", parent_name: Some("LeftUpperLeg"), fallback_parent: None, mass: 2.6, diag_inertia: Vec3::splat(0.06), kp_scale: 1.75, kd_scale: 0.95, t_scale: 5.5, min_inertia: 0.65, max_err: 0.40 },
    BoneTemplate { name: "LeftFoot", parent_name: Some("LeftLowerLeg"), fallback_parent: None, mass: 0.85, diag_inertia: Vec3::splat(0.02), kp_scale: 1.70, kd_scale: 0.95, t_scale: 4.2, min_inertia: 0.40, max_err: 0.35 },
    BoneTemplate { name: "LeftToes", parent_name: Some("LeftFoot"), fallback_parent: None, mass: 0.25, diag_inertia: Vec3::splat(0.008), kp_scale: 1.50, kd_scale: 0.95, t_scale: 2.2, min_inertia: 0.16, max_err: 0.30 },
    BoneTemplate { name: "RightUpperLeg", parent_name: Some("Hips"), fallback_parent: None, mass: 5.2, diag_inertia: Vec3::splat(0.12), kp_scale: 1.75, kd_scale: 0.95, t_scale: 6.0, min_inertia: 0.90, max_err: 0.45 },
    BoneTemplate { name: "RightLowerLeg", parent_name: Some("RightUpperLeg"), fallback_parent: None, mass: 2.6, diag_inertia: Vec3::splat(0.06), kp_scale: 1.75, kd_scale: 0.95, t_scale: 5.5, min_inertia: 0.65, max_err: 0.40 },
    BoneTemplate { name: "RightFoot", parent_name: Some("RightLowerLeg"), fallback_parent: None, mass: 0.85, diag_inertia: Vec3::splat(0.02), kp_scale: 1.70, kd_scale: 0.95, t_scale: 4.2, min_inertia: 0.40, max_err: 0.35 },
    BoneTemplate { name: "RightToes", parent_name: Some("RightFoot"), fallback_parent: None, mass: 0.25, diag_inertia: Vec3::splat(0.008), kp_scale: 1.50, kd_scale: 0.95, t_scale: 2.2, min_inertia: 0.16, max_err: 0.30 },
];

const SKELETON_EDGES: [(&str, &str); 20] = [
    ("Hips", "Spine"),
    ("Spine", "Chest"),
    ("Chest", "Neck"),
    ("Neck", "Head"),
    ("Chest", "LeftShoulder"),
    ("LeftShoulder", "LeftUpperArm"),
    ("LeftUpperArm", "LeftLowerArm"),
    ("LeftLowerArm", "LeftHand"),
    ("Chest", "RightShoulder"),
    ("RightShoulder", "RightUpperArm"),
    ("RightUpperArm", "RightLowerArm"),
    ("RightLowerArm", "RightHand"),
    ("Hips", "LeftUpperLeg"),
    ("LeftUpperLeg", "LeftLowerLeg"),
    ("LeftLowerLeg", "LeftFoot"),
    ("LeftFoot", "LeftToes"),
    ("Hips", "RightUpperLeg"),
    ("RightUpperLeg", "RightLowerLeg"),
    ("RightLowerLeg", "RightFoot"),
    ("RightFoot", "RightToes"),
];

pub struct ArticulatedBodySim {
    engine: MicroDynamicsEngine,
    body_nodes: [Option<usize>; MAX_BODIES],
    chest_body_idx: Option<usize>,
    rest_hips_world: Vec3,
    rest_hips_rot: Quat,
    prev_target_xy_zup: glam::Vec2,
    prev_target_vel_xy: glam::Vec2,
    prev_target_base_rot: Quat,
    prev_target_base_angvel: Vec3,
    prev_q_targets: [Quat; MAX_BODIES],
    prev_qvel_targets: [Vec3; MAX_BODIES],
    has_prev_targets: bool,
    pub telemetry: PhysicsTelemetry,
}

impl ArticulatedBodySim {
    pub fn new(avatar: &VrmAvatar) -> Self {
        let root_m_zup = z_up_mat() * Mat4::from_rotation_y(std::f32::consts::PI);
        let mut body_nodes = [None; MAX_BODIES];
        let mut bodies = [BodyDef::default(); MAX_BODIES];
        let mut name_to_body: std::collections::HashMap<&'static str, usize> = std::collections::HashMap::new();
        let mut n_bodies = 0_usize;
        let mut total_spec_mass = 0.0_f32;

        for tmpl in &BONE_TEMPLATES {
            let Some(&node_i) = avatar.bone_idx.get(tmpl.name) else {
                continue;
            };
            let parent_body = if n_bodies == 0 {
                None
            } else {
                tmpl.parent_name
                    .and_then(|pn| name_to_body.get(pn).copied())
                    .or_else(|| tmpl.fallback_parent.and_then(|fnm| name_to_body.get(fnm).copied()))
                    .or(Some(0))
            };
            let b_idx = n_bodies;
            body_nodes[b_idx] = Some(node_i);
            name_to_body.insert(tmpl.name, b_idx);
            bodies[b_idx] = BodyDef {
                parent: parent_body,
                mass: tmpl.mass,
                diag_inertia: tmpl.diag_inertia,
                kp_scale: tmpl.kp_scale,
                kd_scale: tmpl.kd_scale,
                torque_scale: tmpl.t_scale,
                min_actuator_inertia: tmpl.min_inertia,
                max_target_err_rad: tmpl.max_err,
                ..Default::default()
            };
            total_spec_mass += tmpl.mass;
            n_bodies += 1;
        }

        let mass_scale = if total_spec_mass > 1e-3 {
            BODY_MASS_KG / total_spec_mass
        } else {
            1.0
        };
        for b in &mut bodies[..n_bodies] {
            b.mass *= mass_scale;
        }

        // Compute rest offsets & bridge quaternions in Z-up world frame
        let mut rest_world_m = [Mat4::IDENTITY; MAX_BODIES];
        for i in 0..n_bodies {
            if let Some(ni) = body_nodes[i] {
                rest_world_m[i] = root_m_zup * avatar.global_rest[ni];
            }
            if i > 0 {
                let p = bodies[i].parent.unwrap_or(0);
                let rel = rest_world_m[p].inverse() * rest_world_m[i];
                bodies[i].local_offset = rel.w_axis.truncate();
                let rel_q = Quat::from_mat4(&rel).normalize();
                let rest_r = body_nodes[i].map(|ni| avatar.node_rest_r[ni]).unwrap_or(Quat::IDENTITY);
                bodies[i].rest_bridge = (rel_q * rest_r.conjugate()).normalize();
            }
        }

        let rest_hips_world = rest_world_m[0].w_axis.truncate();
        let rest_hips_rot = Quat::from_mat4(&rest_world_m[0]).normalize();

        // Calibrate 4 foot contact pads (LeftHeel/LeftBall, RightHeel/RightBall) on LeftFoot/RightFoot soles (z == 0.0 in Z-up, -Y forward)
        let mut pads = [ContactPadDef::default(); MAX_CONTACTS];
        let mut n_pads = 0_usize;
        let pad_specs: [(&str, f32, bool); 4] = [
            ("LeftFoot", 0.04, true),
            ("LeftFoot", -0.07, true),
            ("RightFoot", 0.04, false),
            ("RightFoot", -0.07, false),
        ];
        for (bname, y_bias, is_left) in pad_specs {
            if let (Some(&bi), Some(&ni)) = (name_to_body.get(bname), avatar.bone_idx.get(bname)) {
                let b_world = root_m_zup * avatar.global_rest[ni];
                let dz = -b_world.w_axis.z;
                let rot_b = Mat3::from_mat4(b_world);
                let local_off = rot_b.transpose() * Vec3::new(0.0, y_bias, dz);
                pads[n_pads] = ContactPadDef {
                    body_idx: bi,
                    local_offset: local_off,
                    is_left,
                };
                n_pads += 1;
            }
        }

        let chest_body_idx = name_to_body.get("Chest").or_else(|| name_to_body.get("Spine")).copied();
        let mut engine = MicroDynamicsEngine::new(n_bodies, bodies, n_pads, pads, rest_hips_world);
        let mut q_init = [Quat::IDENTITY; MAX_BODIES];
        for i in 1..n_bodies {
            if let Some(ni) = body_nodes[i] {
                q_init[i] = avatar.node_r[ni];
            }
        }
        engine.reset_pose(rest_hips_world, rest_hips_rot, &q_init);

        Self {
            engine,
            body_nodes,
            chest_body_idx,
            rest_hips_world,
            rest_hips_rot,
            prev_target_xy_zup: glam::Vec2::new(rest_hips_world.x, rest_hips_world.y),
            prev_target_vel_xy: glam::Vec2::ZERO,
            prev_target_base_rot: rest_hips_rot,
            prev_target_base_angvel: Vec3::ZERO,
            prev_q_targets: q_init,
            prev_qvel_targets: [Vec3::ZERO; MAX_BODIES],
            has_prev_targets: false,
            telemetry: PhysicsTelemetry {
                physics_hz: 80.0,
                total_mass_kg: BODY_MASS_KG,
                memory_kb: MicroDynamicsEngine::state_memory_kb(),
                ..Default::default()
            },
        }
    }

    pub fn reset(&mut self, avatar: &VrmAvatar) {
        let mut q_init = [Quat::IDENTITY; MAX_BODIES];
        for i in 1..self.engine.n_bodies {
            if let Some(ni) = self.body_nodes[i] {
                q_init[i] = avatar.node_r[ni];
            }
        }
        self.engine.reset_pose(self.rest_hips_world, self.rest_hips_rot, &q_init);
        self.prev_target_xy_zup = glam::Vec2::new(self.rest_hips_world.x, self.rest_hips_world.y);
        self.prev_target_vel_xy = glam::Vec2::ZERO;
        self.prev_target_base_rot = self.rest_hips_rot;
        self.prev_target_base_angvel = Vec3::ZERO;
        self.prev_q_targets = q_init;
        self.prev_qvel_targets = [Vec3::ZERO; MAX_BODIES];
        self.has_prev_targets = false;
    }

    pub fn apply_drop_test(&mut self, height_m: f32) {
        self.engine.apply_drop_test(height_m);
    }

    pub fn apply_push_impulse(&mut self, impulse_world: Vec3) {
        self.engine.apply_push_impulse(impulse_world);
    }

    pub fn is_active(&self) -> bool {
        self.telemetry.kinetic_energy_j > 0.04
            || (self.engine.base_pos.z - self.rest_hips_world.z).abs() > 0.015
            || self.telemetry.com_vel.length() > 0.04
    }

    pub fn step(&mut self, avatar: &mut VrmAvatar, dt: f32, raw_params: &PhysicsParams) {
        let params = raw_params.sanitized();
        let nb = self.engine.n_bodies;
        let mut q_targets = [Quat::IDENTITY; MAX_BODIES];
        for i in 1..nb {
            if let Some(ni) = self.body_nodes[i] {
                q_targets[i] = avatar.node_r[ni].normalize();
            }
        }

        let root_q_zup = (z_up_quat() * Quat::from_rotation_y(avatar.root_yaw)).normalize();
        let target_hips_zup = self.body_nodes[0]
            .map(|ni| (root_q_zup * avatar.node_r[ni]).normalize())
            .unwrap_or(self.rest_hips_rot);
        let tgt_hips_pos_zup = self.rest_hips_world + z_up_quat() * avatar.root_pos;
        let tgt_xy = glam::Vec2::new(tgt_hips_pos_zup.x, tgt_hips_pos_zup.y);
        let dt_c = dt.clamp(0.002, 0.08);
        let prev_xy = if self.has_prev_targets { self.prev_target_xy_zup } else { tgt_xy };
        let prev_rot = if self.has_prev_targets { self.prev_target_base_rot } else { target_hips_zup };
        let prev_q = if self.has_prev_targets { self.prev_q_targets } else { q_targets };
        let tgt_vel_xy = ((tgt_xy - prev_xy) / dt_c).clamp_length_max(3.5);

        let quat_angvel = |q_prev: Quat, q_cur: Quat, max_w: f32| -> Vec3 {
            let mut dq = (q_cur * q_prev.conjugate()).normalize();
            if dq.w < 0.0 {
                dq = -dq;
            }
            let (ax, ang) = dq.to_axis_angle();
            if ang.is_finite() && ang > 1e-6 {
                (ax * (ang / dt_c)).clamp_length_max(max_w)
            } else {
                Vec3::ZERO
            }
        };
        let target_base_angvel = quat_angvel(prev_rot, target_hips_zup, 10.0);
        let mut qvel_targets_local = [Vec3::ZERO; MAX_BODIES];
        let mut qacc_targets_local = [Vec3::ZERO; MAX_BODIES];
        for i in 1..nb {
            let w_cur = quat_angvel(prev_q[i], q_targets[i], 14.0);
            qvel_targets_local[i] = w_cur;
            if self.has_prev_targets {
                qacc_targets_local[i] = ((w_cur - self.prev_qvel_targets[i]) / dt_c * 0.65).clamp_length_max(90.0);
            }
        }
        let target_base_acc_xy = if self.has_prev_targets {
            ((tgt_vel_xy - self.prev_target_vel_xy) / dt_c * 0.65).clamp_length_max(25.0)
        } else {
            glam::Vec2::ZERO
        };
        let target_base_angacc = if self.has_prev_targets {
            ((target_base_angvel - self.prev_target_base_angvel) / dt_c * 0.65).clamp_length_max(60.0)
        } else {
            Vec3::ZERO
        };

        self.prev_target_xy_zup = tgt_xy;
        self.prev_target_vel_xy = tgt_vel_xy;
        self.prev_target_base_rot = target_hips_zup;
        self.prev_target_base_angvel = target_base_angvel;
        self.prev_q_targets = q_targets;
        self.prev_qvel_targets = qvel_targets_local;
        self.has_prev_targets = true;

        let mut md_params = MicroDynParams {
            kp: params.kp,
            kd: params.kd,
            torque_limit: params.torque_limit,
            gravity: params.gravity,
            floor_friction: params.floor_friction,
            solref_tc: params.solref_tc,
            extra_torso_body: if avatar.is_keytar_worn_active() {
                self.chest_body_idx
            } else {
                None
            },
            extra_torso_mass: if avatar.is_keytar_worn_active() {
                params.keytar_mass
            } else {
                0.0
            },
            extra_torso_offset: {
                let s_t = avatar.keytar_sling_t.clamp(0.0, 1.0);
                let u_s = s_t * s_t * (3.0 - 2.0 * s_t);
                let arc_s = (u_s * std::f32::consts::PI).sin();
                Vec3::new(
                    0.34 * arc_s,
                    -0.16 * (1.0 - 2.0 * u_s),
                    0.14 * u_s,
                )
            },
            target_base_rot: Some(target_hips_zup),
            target_base_pos_xy: Some(tgt_xy),
            target_base_vel_xy: tgt_vel_xy,
            target_base_acc_xy,
            target_base_angvel,
            target_base_angacc,
            qvel_targets_local,
            qacc_targets_local,
            body_mass_scale: params.body_mass / BODY_MASS_KG,
        };

        let t0 = Instant::now();
        let n_sub = ((dt_c * 120.0).ceil() as u32).clamp(3, 8);
        let h = dt_c / n_sub as f32;

        if params.enabled {
            let mut sub_q = [Quat::IDENTITY; MAX_BODIES];
            for s in 1..=n_sub {
                let frac = (s as f32) / (n_sub as f32);
                md_params.target_base_pos_xy = Some(prev_xy.lerp(tgt_xy, frac));
                md_params.target_base_rot = Some(prev_rot.slerp(target_hips_zup, frac).normalize());
                for i in 1..nb {
                    sub_q[i] = prev_q[i].slerp(q_targets[i], frac).normalize();
                }
                self.engine.step(h, &md_params, &sub_q, true);
            }
            if let Some(hips_ni) = self.body_nodes[0] {
                avatar.node_r[hips_ni] = (root_q_zup.conjugate() * self.engine.base_rot).normalize();
            }
            for i in 1..nb {
                if let Some(ni) = self.body_nodes[i] {
                    avatar.node_r[ni] = self.engine.q_local[i];
                }
            }
            let delta_zup = self.engine.base_pos - self.rest_hips_world;
            let delta_yup = z_up_quat().conjugate() * delta_zup;
            avatar.root_pos = Vec3::new(
                delta_yup.x.clamp(-6.0, 6.0),
                delta_yup.y.max(-0.35),
                delta_yup.z.clamp(-6.0, 6.0),
            );
        } else {
            self.engine.reset_pose(tgt_hips_pos_zup, target_hips_zup, &q_targets);
            self.engine.fk_and_cdof(&md_params);
            self.engine.stats.total_mass_kg = params.body_mass + md_params.extra_torso_mass;
            let half_mg = self.engine.stats.total_mass_kg * params.gravity * 0.5;
            self.engine.stats.grf_left = Vec3::new(0.0, 0.0, half_mg);
            self.engine.stats.grf_right = Vec3::new(0.0, 0.0, half_mg);
            self.engine.stats.kinetic_energy_j = 0.0;
            self.engine.stats.peak_torque_nm = 0.0;
            self.engine.stats.pgs_iters = 0;
            self.engine.stats.active_contacts = 0;
        }
        let step_us = t0.elapsed().as_secs_f32() * 1e6;

        avatar.update_global_poses();
        let mut dz_pen = 0.0_f32;
        if params.enabled {
            let root_m_zup = z_up_mat() * Mat4::from_translation(avatar.root_pos) * Mat4::from_rotation_y(avatar.root_yaw);
            for (bname, rest_h) in [
                ("LeftFoot", avatar.rest_foot_y),
                ("RightFoot", avatar.rest_foot_y),
                ("LeftToes", avatar.rest_toe_y),
                ("RightToes", avatar.rest_toe_y),
            ] {
                if let Some(p) = Self::world_bone_pos(avatar, &root_m_zup, bname) {
                    dz_pen = dz_pen.max(rest_h - p.z);
                }
            }
            if dz_pen > 0.0 {
                avatar.root_pos.y += dz_pen;
                self.engine.enforce_sole_floor_lift(dz_pen);
            }
        } else {
            avatar.ground_feet_to_floor();
        }

        let root_m_zup = z_up_mat() * Mat4::from_translation(avatar.root_pos) * Mat4::from_rotation_y(avatar.root_yaw);
        let l_foot = Self::world_bone_pos(avatar, &root_m_zup, "LeftFoot").unwrap_or(Vec3::new(-0.1, 0.0, 0.08));
        let r_foot = Self::world_bone_pos(avatar, &root_m_zup, "RightFoot").unwrap_or(Vec3::new(0.1, 0.0, 0.08));
        let support_c = (l_foot + r_foot) * 0.5;
        let st = self.engine.stats;
        let com_zup = st.com + Vec3::new(0.0, 0.0, dz_pen);

        self.telemetry = PhysicsTelemetry {
            com: com_zup,
            com_vel: st.com_vel,
            grf_left: st.grf_left,
            grf_right: st.grf_right,
            foot_contact_l: st.grf_left.z > 5.0 || !params.enabled,
            foot_contact_r: st.grf_right.z > 5.0 || !params.enabled,
            kinetic_energy_j: st.kinetic_energy_j,
            peak_torque_nm: st.peak_torque_nm,
            com_support_offset_m: ((com_zup - support_c).with_z(0.0)).length(),
            physics_hz: 1.0 / h,
            total_mass_kg: st.total_mass_kg,
            step_us,
            memory_kb: MicroDynamicsEngine::state_memory_kb(),
            pgs_iters: st.pgs_iters,
            pgs_residual: st.pgs_residual,
            active_contacts: st.active_contacts,
            sliding_contacts: st.sliding_contacts,
        };
    }

    pub fn build_stage_and_overlays(
        &self,
        avatar: &VrmAvatar,
        raw_params: &PhysicsParams,
        bg: Vec4,
        ref_pose: Option<&crate::motion::ReferenceSkeletonPose>,
    ) -> (StageUniform, Vec<DebugVertex>, Vec<DebugVertex>) {
        let params = raw_params.sanitized();
        let root_m_zup = z_up_mat() * Mat4::from_translation(avatar.root_pos) * Mat4::from_rotation_y(avatar.root_yaw);
        let l_foot = Self::world_bone_pos(avatar, &root_m_zup, "LeftFoot").unwrap_or(Vec3::new(-0.1, 0.0, avatar.rest_foot_y));
        let r_foot = Self::world_bone_pos(avatar, &root_m_zup, "RightFoot").unwrap_or(Vec3::new(0.1, 0.0, avatar.rest_foot_y));

        let clr_l = (l_foot.z - avatar.rest_foot_y).max(0.0);
        let clr_r = (r_foot.z - avatar.rest_foot_y).max(0.0);

        let kt_caster = if avatar.keytar_mode != KeytarMode::Hidden {
            let root_m_yup = Mat4::from_translation(avatar.root_pos) * Mat4::from_rotation_y(avatar.root_yaw);
            let kt_w = z_up_mat().transform_point3(avatar.get_keytar_display_world_mat(root_m_yup).w_axis.truncate());
            [kt_w.x, kt_w.y, 0.24, if avatar.is_keytar_worn_active() { 0.14 } else { 0.28 }]
        } else {
            [0.0; 4]
        };

        let stage = StageUniform {
            shadow_casters: [
                [l_foot.x, l_foot.y, 0.14 + clr_l * 0.35, 0.36 * (-clr_l * 5.0).exp()],
                [r_foot.x, r_foot.y, 0.14 + clr_r * 0.35, 0.36 * (-clr_r * 5.0).exp()],
                [self.telemetry.com.x, self.telemetry.com.y, 0.28, 0.16],
                kt_caster,
            ],
            stage_params: [if params.show_floor { 1.0 } else { 0.0 }, 0.5, 5.5, 0.0],
            bg_color: [bg.x, bg.y, bg.z, bg.w],
        };

        let mut depth_lines = Vec::with_capacity(512);
        let mut xray_lines = Vec::with_capacity(256);

        let amber = [0.851, 0.467, 0.027, 0.96];
        let teal = [0.0, 0.408, 0.373, 0.96];
        let mint_line = [0.0, 0.537, 0.482, 0.88];
        let slate_line = [0.28, 0.36, 0.35, 0.85];

        if params.show_com {
            let com = self.telemetry.com;
            let ground_com = Vec3::new(com.x, com.y, 0.004);
            push_line(&mut depth_lines, com, ground_com, amber);
            push_circle_xy(&mut depth_lines, ground_com, 0.055, 16, amber);
            push_line(
                &mut depth_lines,
                Vec3::new(l_foot.x, l_foot.y, 0.004),
                Vec3::new(r_foot.x, r_foot.y, 0.004),
                [0.851, 0.467, 0.027, 0.55],
            );
            push_octahedron(&mut xray_lines, com, 0.045, amber);
            push_crosshair(&mut xray_lines, com, 0.065, [1.0, 0.62, 0.12, 1.0]);
        }

        if params.show_forces {
            let scale = 0.0014;
            let mut drew_pad = false;
            for cr in self.engine.stats.contact_results {
                if cr.active {
                    drew_pad = true;
                    let base = Vec3::new(cr.world_pos.x, cr.world_pos.y, 0.004);
                    let col = if cr.is_sliding { amber } else if cr.is_left { teal } else { mint_line };
                    push_circle_xy(&mut depth_lines, base, 0.032, 12, col);
                    push_arrow(&mut depth_lines, base, base + cr.force * scale, col);
                }
            }
            if !drew_pad {
                let l_base = Vec3::new(l_foot.x, l_foot.y, 0.004);
                let r_base = Vec3::new(r_foot.x, r_foot.y, 0.004);
                if self.telemetry.grf_left.length() > 5.0 {
                    push_arrow(&mut depth_lines, l_base, l_base + self.telemetry.grf_left * scale, teal);
                }
                if self.telemetry.grf_right.length() > 5.0 {
                    push_arrow(&mut depth_lines, r_base, r_base + self.telemetry.grf_right * scale, mint_line);
                }
            }
            if avatar.is_keytar_worn_active()
                && (avatar.strap_phys.l_grip > 0.1 || avatar.strap_phys.r_grip > 0.1)
            {
                if let Some(sp_frame) = Self::world_bone_mat(avatar, &root_m_zup, "Spine") {
                    let grip_sp = if avatar.strap_phys.l_grip >= avatar.strap_phys.r_grip {
                        avatar.strap_phys.l_pinch_sp
                    } else {
                        avatar.strap_phys.r_pinch_sp
                    };
                    let grip_w = sp_frame.transform_point3(grip_sp);
                    let f_mag = (0.15 + 0.18 * (params.keytar_mass / 3.4)).clamp(0.12, 0.42);
                    push_arrow(&mut depth_lines, grip_w, grip_w + Vec3::new(0.0, 0.0, f_mag), amber);
                }
            }
        }

        if params.show_skeleton {
            for (a, b) in SKELETON_EDGES {
                if let (Some(pa), Some(pb)) = (
                    Self::world_bone_pos(avatar, &root_m_zup, a),
                    Self::world_bone_pos(avatar, &root_m_zup, b),
                ) {
                    push_line(&mut xray_lines, pa, pb, teal);
                    push_crosshair(&mut xray_lines, pa, 0.014, mint_line);
                }
            }
            if let Some(rp) = ref_pose {
                let gt_magenta = [0.98_f32, 0.16, 0.42, 0.98];
                let gt_rose = [1.00_f32, 0.42, 0.58, 0.98];
                for (a, b) in SKELETON_EDGES {
                    if let (Some(&pa), Some(&pb)) = (rp.joints_zup.get(a), rp.joints_zup.get(b)) {
                        push_line(&mut xray_lines, pa, pb, gt_magenta);
                        push_crosshair(&mut xray_lines, pa, 0.018, gt_rose);
                    }
                }
                for bname in ["Hips", "Chest", "Head", "LeftHand", "RightHand", "LeftFoot", "RightFoot"] {
                    if let (Some(p_act), Some(&p_ref)) =
                        (Self::world_bone_pos(avatar, &root_m_zup, bname), rp.joints_zup.get(bname))
                    {
                        if (p_act - p_ref).length() > 0.01 {
                            push_line(&mut xray_lines, p_ref, p_act, amber);
                        }
                    }
                }
            }
        }

        if params.show_colliders {
            if avatar.is_keytar_worn_active() && avatar.gpu_kt_shield.flags[0] > 0.5 {
                let kt_w = z_up_mat() * Mat4::from_cols_array_2d(&avatar.gpu_kt_shield.kt_world);
                let c0 = Vec3::new(
                    avatar.gpu_kt_shield.obb0_c[0],
                    avatar.gpu_kt_shield.obb0_c[1],
                    avatar.gpu_kt_shield.obb0_c[2],
                );
                let h0 = Vec3::new(
                    avatar.gpu_kt_shield.obb0_h[0],
                    avatar.gpu_kt_shield.obb0_h[1],
                    avatar.gpu_kt_shield.obb0_h[2],
                );
                let c1 = Vec3::new(
                    avatar.gpu_kt_shield.obb1_c[0],
                    avatar.gpu_kt_shield.obb1_c[1],
                    avatar.gpu_kt_shield.obb1_c[2],
                );
                let h1 = Vec3::new(
                    avatar.gpu_kt_shield.obb1_h[0],
                    avatar.gpu_kt_shield.obb1_h[1],
                    avatar.gpu_kt_shield.obb1_h[2],
                );
                push_obb_wireframe(&mut depth_lines, kt_w, c0, h0, teal);
                push_obb_wireframe(&mut depth_lines, kt_w, c1, h1, mint_line);
            }
            if let Some(chest) = Self::world_bone_pos(avatar, &root_m_zup, "Chest") {
                push_circle_xy(&mut depth_lines, chest, 0.145, 20, slate_line);
            }
            if let Some(hips) = Self::world_bone_pos(avatar, &root_m_zup, "Hips") {
                push_circle_xy(&mut depth_lines, hips, 0.155, 20, slate_line);
            }
            push_rect_xy(&mut depth_lines, Vec3::new(l_foot.x, l_foot.y, 0.003), 0.06, 0.11, teal);
            push_rect_xy(&mut depth_lines, Vec3::new(r_foot.x, r_foot.y, 0.003), 0.06, 0.11, mint_line);
        }

        let _ = ContactResult::default();
        (stage, depth_lines, xray_lines)
    }

    fn world_bone_pos(avatar: &VrmAvatar, root_m: &Mat4, name: &str) -> Option<Vec3> {
        let idx = *avatar.bone_idx.get(name)?;
        Some(root_m.transform_point3(avatar.global_pose[idx].w_axis.truncate()))
    }

    fn world_bone_mat(avatar: &VrmAvatar, root_m: &Mat4, name: &str) -> Option<Mat4> {
        let idx = *avatar.bone_idx.get(name)?;
        Some(*root_m * avatar.global_pose[idx])
    }
}

fn push_line(out: &mut Vec<DebugVertex>, a: Vec3, b: Vec3, color: [f32; 4]) {
    if out.len() + 2 <= MAX_DEBUG_VERTICES {
        out.push(DebugVertex { pos: a.to_array(), color });
        out.push(DebugVertex { pos: b.to_array(), color });
    }
}

fn push_crosshair(out: &mut Vec<DebugVertex>, c: Vec3, r: f32, color: [f32; 4]) {
    push_line(out, c - Vec3::X * r, c + Vec3::X * r, color);
    push_line(out, c - Vec3::Y * r, c + Vec3::Y * r, color);
    push_line(out, c - Vec3::Z * r, c + Vec3::Z * r, color);
}

fn push_octahedron(out: &mut Vec<DebugVertex>, c: Vec3, r: f32, color: [f32; 4]) {
    let top = c + Vec3::Z * r;
    let bot = c - Vec3::Z * r;
    let px = c + Vec3::X * r;
    let nx = c - Vec3::X * r;
    let py = c + Vec3::Y * r;
    let ny = c - Vec3::Y * r;
    for p in [px, py, nx, ny] {
        push_line(out, top, p, color);
        push_line(out, bot, p, color);
    }
    push_line(out, px, py, color);
    push_line(out, py, nx, color);
    push_line(out, nx, ny, color);
    push_line(out, ny, px, color);
}

fn push_circle_xy(out: &mut Vec<DebugVertex>, c: Vec3, r: f32, segs: usize, color: [f32; 4]) {
    let n = segs.max(6);
    for i in 0..n {
        let a0 = (i as f32 / n as f32) * std::f32::consts::TAU;
        let a1 = ((i + 1) as f32 / n as f32) * std::f32::consts::TAU;
        let p0 = c + Vec3::new(a0.cos() * r, a0.sin() * r, 0.0);
        let p1 = c + Vec3::new(a1.cos() * r, a1.sin() * r, 0.0);
        push_line(out, p0, p1, color);
    }
}

fn push_rect_xy(out: &mut Vec<DebugVertex>, c: Vec3, hx: f32, hy: f32, color: [f32; 4]) {
    let p0 = c + Vec3::new(-hx, -hy, 0.0);
    let p1 = c + Vec3::new(hx, -hy, 0.0);
    let p2 = c + Vec3::new(hx, hy, 0.0);
    let p3 = c + Vec3::new(-hx, hy, 0.0);
    push_line(out, p0, p1, color);
    push_line(out, p1, p2, color);
    push_line(out, p2, p3, color);
    push_line(out, p3, p0, color);
}

fn push_arrow(out: &mut Vec<DebugVertex>, start: Vec3, end: Vec3, color: [f32; 4]) {
    push_line(out, start, end, color);
    let diff = end - start;
    let len = diff.length();
    if len < 1e-4 {
        return;
    }
    let dir = diff / len;
    let ref_v = if dir.y.abs() < 0.9 { Vec3::Y } else { Vec3::X };
    let side1 = dir.cross(ref_v).normalize();
    let side2 = dir.cross(side1).normalize();
    let head_len = (len * 0.18).clamp(0.015, 0.055);
    let head_r = head_len * 0.45;
    let base = end - dir * head_len;
    for s in [side1, -side1, side2, -side2] {
        push_line(out, end, base + s * head_r, color);
    }
}

pub fn push_obb_wireframe(out: &mut Vec<DebugVertex>, xform: Mat4, center: Vec3, half: Vec3, color: [f32; 4]) {
    let mut corners = [Vec3::ZERO; 8];
    for i in 0..8 {
        let sx = if i & 1 != 0 { 1.0 } else { -1.0 };
        let sy = if i & 2 != 0 { 1.0 } else { -1.0 };
        let sz = if i & 4 != 0 { 1.0 } else { -1.0 };
        let local = center + Vec3::new(sx * half.x, sy * half.y, sz * half.z);
        corners[i] = xform.transform_point3(local);
    }
    const EDGES: [(usize, usize); 12] = [
        (0, 1), (2, 3), (4, 5), (6, 7),
        (0, 2), (1, 3), (4, 6), (5, 7),
        (0, 4), (1, 5), (2, 6), (3, 7),
    ];
    for (a, b) in EDGES {
        push_line(out, corners[a], corners[b], color);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn params_sanitized_clamps_extremes() {
        let p = PhysicsParams {
            kp: 9999.0,
            kd: -5.0,
            torque_limit: 0.1,
            gravity: 100.0,
            body_mass: 500.0,
            keytar_mass: 0.0,
            floor_friction: 50.0,
            solref_tc: 0.0001,
            ..Default::default()
        }
        .sanitized();
        assert_eq!(p.kp, 400.0);
        assert_eq!(p.kd, 1.0);
        assert_eq!(p.torque_limit, 5.0);
        assert_eq!(p.gravity, 25.0);
        assert_eq!(p.body_mass, 110.0);
        assert_eq!(p.keytar_mass, 0.2);
        assert_eq!(p.floor_friction, 2.0);
        assert_eq!(p.solref_tc, 0.006);
    }

    #[test]
    fn debug_arrow_and_obb_generate_even_line_vertices() {
        let mut verts = Vec::new();
        push_arrow(&mut verts, Vec3::ZERO, Vec3::new(0.0, 0.5, 0.0), [0.0, 0.4, 0.37, 1.0]);
        push_obb_wireframe(&mut verts, Mat4::IDENTITY, Vec3::ZERO, Vec3::splat(0.2), [1.0; 4]);
        assert_eq!(verts.len() % 2, 0);
        assert!(verts.iter().all(|v| v.pos.iter().all(|x| x.is_finite())));
    }

    #[test]
    fn walking_root_motion_advances_forward_without_backward_lean() {
        let glb_path = std::path::Path::new("../avatar-godot/assets/models/iroha_pbr.glb");
        let mut av = VrmAvatar::load(glb_path, None, None, KeytarMode::Stand).expect("load glb");
        av.root_yaw = std::f32::consts::PI;
        av.apply_natural_pose(0.0, false, 0.0, 0.0);
        av.update_global_poses();

        let params = PhysicsParams::default();
        let mut sim = ArticulatedBodySim::new(&av);
        let dt = 1.0 / 30.0;
        for f in 0..90 {
            let phase = (f as f32) * 0.25;
            av.root_pos = Vec3::new(0.0, 0.0, 2.0 * (f as f32 / 89.0));
            av.root_yaw = std::f32::consts::PI;
            av.apply_natural_pose(0.0, false, 0.0, 0.0);
            let sw = 24.0_f32.to_radians() * phase.sin();
            av.set_skel_rot("LeftUpperLeg", Quat::from_rotation_x(sw));
            av.set_skel_rot("RightUpperLeg", Quat::from_rotation_x(-sw));
            av.update_global_poses();
            sim.step(&mut av, dt, &params);
        }

        assert!(
            av.root_pos.z > 1.75,
            "Walking root motion did not advance forward: root_pos={:?}",
            av.root_pos
        );
        let hips_i = av.bone_idx["Hips"];
        let rel_hips = (av.node_rest_r[hips_i].inverse() * av.node_r[hips_i]).normalize();
        let (_, pitch_rad, _) = rel_hips.to_euler(glam::EulerRot::YXZ);
        let pitch_deg = pitch_rad.to_degrees();
        assert!(
            pitch_deg.abs() < 10.0,
            "Avatar leaned backward/forward excessively while walking: pitch_deg={pitch_deg:.2}"
        );
    }
}
