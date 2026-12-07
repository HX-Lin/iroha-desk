use glam::{Mat3, Quat, Vec3};

pub const MAX_BODIES: usize = 22;
pub const MAX_DOFS: usize = 69; // Body 0 floating base (6) + 21 child 3-DoF spherical joints (63)
pub const MAX_CONTACTS: usize = 8;
pub const MAX_CROWS: usize = MAX_CONTACTS * 3;

#[derive(Clone, Copy, Debug, Default)]
pub struct SpatialVec {
    pub ang: Vec3,
    pub lin: Vec3,
}

impl SpatialVec {
    pub const ZERO: Self = Self {
        ang: Vec3::ZERO,
        lin: Vec3::ZERO,
    };

    #[inline]
    pub fn dot(self, rhs: Self) -> f32 {
        self.ang.dot(rhs.ang) + self.lin.dot(rhs.lin)
    }

    #[inline]
    pub fn add(self, rhs: Self) -> Self {
        Self {
            ang: self.ang + rhs.ang,
            lin: self.lin + rhs.lin,
        }
    }

    #[inline]
    pub fn scale(self, s: f32) -> Self {
        Self {
            ang: self.ang * s,
            lin: self.lin * s,
        }
    }

    #[inline]
    pub fn cross_motion(self, rhs: Self) -> Self {
        Self {
            ang: self.ang.cross(rhs.ang),
            lin: self.ang.cross(rhs.lin) + self.lin.cross(rhs.ang),
        }
    }

    #[inline]
    pub fn cross_force(self, rhs: Self) -> Self {
        Self {
            ang: self.ang.cross(rhs.ang) + self.lin.cross(rhs.lin),
            lin: self.ang.cross(rhs.lin),
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct SpatialInertia {
    pub mass: f32,
    pub com: Vec3,
    pub rot_com: Mat3,
}

impl SpatialInertia {
    #[inline]
    pub fn mul_twist(&self, v: SpatialVec) -> SpatialVec {
        let v_com = v.lin + v.ang.cross(self.com);
        let p = self.mass * v_com;
        let h_origin = self.rot_com * v.ang + self.com.cross(p);
        SpatialVec { ang: h_origin, lin: p }
    }

    #[inline]
    pub fn combine(&self, other: &Self) -> Self {
        let m = self.mass + other.mass;
        if m <= 1e-6 {
            return Self::default();
        }
        let com = (self.com * self.mass + other.com * other.mass) / m;
        let d1 = self.com - com;
        let d2 = other.com - com;
        let shift = |m_i: f32, d: Vec3| -> Mat3 {
            let d2_len = d.length_squared();
            Mat3::from_cols(
                Vec3::new(d2_len - d.x * d.x, -d.y * d.x, -d.z * d.x) * m_i,
                Vec3::new(-d.x * d.y, d2_len - d.y * d.y, -d.z * d.y) * m_i,
                Vec3::new(-d.x * d.z, -d.y * d.z, d2_len - d.z * d.z) * m_i,
            )
        };
        Self {
            mass: m,
            com,
            rot_com: self.rot_com + other.rot_com + shift(self.mass, d1) + shift(other.mass, d2),
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct BodyDef {
    pub parent: Option<usize>,
    pub local_offset: Vec3,
    pub rest_bridge: Quat,
    pub local_com: Vec3,
    pub mass: f32,
    pub diag_inertia: Vec3,
    pub kp_scale: f32,
    pub kd_scale: f32,
    pub torque_scale: f32,
    pub min_actuator_inertia: f32,
    pub max_target_err_rad: f32,
}

impl Default for BodyDef {
    fn default() -> Self {
        Self {
            parent: None,
            local_offset: Vec3::ZERO,
            rest_bridge: Quat::IDENTITY,
            local_com: Vec3::ZERO,
            mass: 1.0,
            diag_inertia: Vec3::splat(0.02),
            kp_scale: 1.0,
            kd_scale: 1.0,
            torque_scale: 1.0,
            min_actuator_inertia: 0.02,
            max_target_err_rad: 1.2,
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct ContactPadDef {
    pub body_idx: usize,
    pub local_offset: Vec3,
    pub is_left: bool,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct ContactResult {
    pub active: bool,
    pub is_left: bool,
    pub is_sliding: bool,
    pub world_pos: Vec3,
    pub force: Vec3,
}

#[derive(Clone, Copy, Debug)]
pub struct MicroDynParams {
    pub kp: f32,
    pub kd: f32,
    pub torque_limit: f32,
    pub gravity: f32,
    pub floor_friction: f32,
    pub solref_tc: f32,
    pub extra_torso_body: Option<usize>,
    pub extra_torso_mass: f32,
    pub extra_torso_offset: Vec3,
    pub target_base_rot: Option<Quat>,
    pub target_base_pos_xy: Option<glam::Vec2>,
    pub target_base_vel_xy: glam::Vec2,
    pub target_base_acc_xy: glam::Vec2,
    pub target_base_angvel: Vec3,
    pub target_base_angacc: Vec3,
    pub qvel_targets_local: [Vec3; MAX_BODIES],
    pub qacc_targets_local: [Vec3; MAX_BODIES],
    pub body_mass_scale: f32,
}

impl Default for MicroDynParams {
    fn default() -> Self {
        Self {
            kp: 240.0,
            kd: 11.0,
            torque_limit: 95.0,
            gravity: 9.81,
            floor_friction: 1.35,
            solref_tc: 0.020,
            extra_torso_body: None,
            extra_torso_mass: 0.0,
            extra_torso_offset: Vec3::ZERO,
            target_base_rot: None,
            target_base_pos_xy: None,
            target_base_vel_xy: glam::Vec2::ZERO,
            target_base_acc_xy: glam::Vec2::ZERO,
            target_base_angvel: Vec3::ZERO,
            target_base_angacc: Vec3::ZERO,
            qvel_targets_local: [Vec3::ZERO; MAX_BODIES],
            qacc_targets_local: [Vec3::ZERO; MAX_BODIES],
            body_mass_scale: 1.0,
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct MicroDynStats {
    pub total_mass_kg: f32,
    pub com: Vec3,
    pub com_vel: Vec3,
    pub kinetic_energy_j: f32,
    pub peak_torque_nm: f32,
    pub pgs_iters: u32,
    pub pgs_residual: f32,
    pub active_contacts: u32,
    pub sliding_contacts: u32,
    pub grf_left: Vec3,
    pub grf_right: Vec3,
    pub contact_results: [ContactResult; MAX_CONTACTS],
}

pub struct MicroDynamicsEngine {
    pub n_bodies: usize,
    pub n_dofs: usize,
    pub n_pads: usize,
    pub bodies: [BodyDef; MAX_BODIES],
    pub pads: [ContactPadDef; MAX_CONTACTS],

    // Generalized coordinates & velocities
    pub base_pos: Vec3,
    pub base_rot: Quat,
    pub rest_base_pos: Vec3,
    pub rest_base_rot: Quat,
    pub q_local: [Quat; MAX_BODIES],
    pub qvel: [f32; MAX_DOFS],

    // Scratch buffers (zero heap allocation inside step)
    body_pos: [Vec3; MAX_BODIES],
    body_rot: [Mat3; MAX_BODIES],
    world_inertia: [SpatialInertia; MAX_BODIES],
    crb_inertia: [SpatialInertia; MAX_BODIES],
    body_vel: [SpatialVec; MAX_BODIES],
    body_acc: [SpatialVec; MAX_BODIES],
    body_frc: [SpatialVec; MAX_BODIES],
    cdof: [SpatialVec; MAX_DOFS],

    mass_mat: [[f32; MAX_DOFS]; MAX_DOFS],
    ldlt_l: [[f32; MAX_DOFS]; MAX_DOFS],
    ldlt_d: [f32; MAX_DOFS],
    qfrc_bias: [f32; MAX_DOFS],
    qfrc_ctrl: [f32; MAX_DOFS],
    qfrc_c: [f32; MAX_DOFS],
    qacc0: [f32; MAX_DOFS],
    qacc: [f32; MAX_DOFS],

    j_mat: [[f32; MAX_DOFS]; MAX_CROWS],
    delassus: [[f32; MAX_CROWS]; MAX_CROWS],
    c_reg: [f32; MAX_CROWS],
    c_a0: [f32; MAX_CROWS],
    c_aref: [f32; MAX_CROWS],
    c_force: [f32; MAX_CROWS],
    active_pad_map: [usize; MAX_CONTACTS],
    pad_stick_xy: [glam::Vec2; MAX_CONTACTS],
    pad_stuck: [bool; MAX_CONTACTS],
    err_integral: [f32; MAX_DOFS],
    pub stats: MicroDynStats,
}

impl MicroDynamicsEngine {
    pub fn new(
        n_bodies: usize,
        bodies: [BodyDef; MAX_BODIES],
        n_pads: usize,
        pads: [ContactPadDef; MAX_CONTACTS],
        rest_base_pos: Vec3,
    ) -> Self {
        let nb = n_bodies.clamp(1, MAX_BODIES);
        let nd = 6 + (nb - 1) * 3;
        Self {
            n_bodies: nb,
            n_dofs: nd,
            n_pads: n_pads.min(MAX_CONTACTS),
            bodies,
            pads,
            base_pos: rest_base_pos,
            base_rot: Quat::IDENTITY,
            rest_base_pos,
            rest_base_rot: Quat::IDENTITY,
            q_local: [Quat::IDENTITY; MAX_BODIES],
            qvel: [0.0; MAX_DOFS],
            body_pos: [Vec3::ZERO; MAX_BODIES],
            body_rot: [Mat3::IDENTITY; MAX_BODIES],
            world_inertia: [SpatialInertia::default(); MAX_BODIES],
            crb_inertia: [SpatialInertia::default(); MAX_BODIES],
            body_vel: [SpatialVec::ZERO; MAX_BODIES],
            body_acc: [SpatialVec::ZERO; MAX_BODIES],
            body_frc: [SpatialVec::ZERO; MAX_BODIES],
            cdof: [SpatialVec::ZERO; MAX_DOFS],
            mass_mat: [[0.0; MAX_DOFS]; MAX_DOFS],
            ldlt_l: [[0.0; MAX_DOFS]; MAX_DOFS],
            ldlt_d: [1.0; MAX_DOFS],
            qfrc_bias: [0.0; MAX_DOFS],
            qfrc_ctrl: [0.0; MAX_DOFS],
            qfrc_c: [0.0; MAX_DOFS],
            qacc0: [0.0; MAX_DOFS],
            qacc: [0.0; MAX_DOFS],
            j_mat: [[0.0; MAX_DOFS]; MAX_CROWS],
            delassus: [[0.0; MAX_CROWS]; MAX_CROWS],
            c_reg: [0.0; MAX_CROWS],
            c_a0: [0.0; MAX_CROWS],
            c_aref: [0.0; MAX_CROWS],
            c_force: [0.0; MAX_CROWS],
            active_pad_map: [0; MAX_CONTACTS],
            pad_stick_xy: [glam::Vec2::ZERO; MAX_CONTACTS],
            pad_stuck: [false; MAX_CONTACTS],
            err_integral: [0.0; MAX_DOFS],
            stats: MicroDynStats::default(),
        }
    }

    pub fn state_memory_kb() -> f32 {
        (std::mem::size_of::<Self>() as f32) / 1024.0
    }

    pub fn reset_pose(&mut self, base_pos: Vec3, base_rot: Quat, q_targets: &[Quat]) {
        self.base_pos = base_pos;
        self.base_rot = base_rot.normalize();
        self.rest_base_rot = self.base_rot;
        for i in 1..self.n_bodies {
            self.q_local[i] = q_targets.get(i).copied().unwrap_or(Quat::IDENTITY).normalize();
        }
        self.qvel.fill(0.0);
        self.pad_stuck.fill(false);
        self.err_integral.fill(0.0);
    }

    pub fn apply_drop_test(&mut self, height_m: f32) {
        self.base_pos.z += height_m.clamp(0.05, 0.85);
        self.qvel[2] = 0.0;
        self.pad_stuck.fill(false);
        self.err_integral.fill(0.0);
    }

    pub fn enforce_sole_floor_lift(&mut self, lift_z: f32) {
        if lift_z > 0.0 {
            self.base_pos.z += lift_z;
            if self.qvel[2] < 0.0 {
                self.qvel[2] = 0.0;
            }
        }
    }

    pub fn apply_push_impulse(&mut self, impulse_world: Vec3) {
        let m = self.stats.total_mass_kg.max(20.0);
        let dv = impulse_world / m;
        self.qvel[0] = (self.qvel[0] + dv.x).clamp(-3.0, 3.0);
        self.qvel[1] = (self.qvel[1] + dv.y).clamp(-3.0, 3.0);
        self.qvel[2] = (self.qvel[2] + dv.z).clamp(-3.0, 3.0);
        // Subtle pitch/roll angular recoil in Z-up
        self.qvel[3] = (self.qvel[3] - dv.y * 0.45).clamp(-3.0, 3.0);
        self.qvel[4] = (self.qvel[4] + dv.x * 0.45).clamp(-3.0, 3.0);
        self.err_integral[..6].fill(0.0);
    }

    #[inline]
    fn body_dof_range(body_idx: usize) -> (usize, usize) {
        if body_idx == 0 {
            (0, 6)
        } else {
            let s = 6 + (body_idx - 1) * 3;
            (s, s + 3)
        }
    }

    pub fn fk_and_cdof(&mut self, params: &MicroDynParams) -> (f32, Vec3, Vec3) {
        let basis = [Vec3::X, Vec3::Y, Vec3::Z];

        // Body 0: Floating base
        self.body_pos[0] = self.base_pos;
        self.body_rot[0] = Mat3::from_quat(self.base_rot.normalize());
        for k in 0..3 {
            self.cdof[k] = SpatialVec {
                ang: Vec3::ZERO,
                lin: basis[k],
            };
            self.cdof[3 + k] = SpatialVec {
                ang: basis[k],
                lin: self.body_pos[0].cross(basis[k]),
            };
        }

        let mut total_mass = 0.0_f32;
        let mut weighted_com = Vec3::ZERO;
        let mut weighted_vel = Vec3::ZERO;

        for i in 0..self.n_bodies {
            let b = &self.bodies[i];
            if i > 0 {
                let p = b.parent.unwrap_or(0).min(i - 1);
                self.body_pos[i] = self.body_pos[p] + self.body_rot[p] * b.local_offset;
                let q_rel = (b.rest_bridge * self.q_local[i]).normalize();
                self.body_rot[i] = self.body_rot[p] * Mat3::from_quat(q_rel);
                let d0 = 6 + (i - 1) * 3;
                for k in 0..3 {
                    self.cdof[d0 + k] = SpatialVec {
                        ang: basis[k],
                        lin: self.body_pos[i].cross(basis[k]),
                    };
                }
            }

            let mass_scale = params.body_mass_scale.clamp(0.4, 2.5);
            let mut mass_i = (b.mass * mass_scale).max(0.05);
            let mut com_w = self.body_pos[i] + self.body_rot[i] * b.local_com;
            let mut rot_com = self.body_rot[i] * Mat3::from_diagonal(b.diag_inertia * mass_scale) * self.body_rot[i].transpose();

            if params.extra_torso_body == Some(i) && params.extra_torso_mass > 0.01 {
                let m_ex = params.extra_torso_mass;
                let com_ex = self.body_pos[i] + self.body_rot[i] * params.extra_torso_offset;
                let inert_ex = SpatialInertia {
                    mass: m_ex,
                    com: com_ex,
                    rot_com: Mat3::from_diagonal(Vec3::splat(0.04 * m_ex)),
                };
                let base_inert = SpatialInertia {
                    mass: mass_i,
                    com: com_w,
                    rot_com,
                };
                let merged = base_inert.combine(&inert_ex);
                mass_i = merged.mass;
                com_w = merged.com;
                rot_com = merged.rot_com;
            }

            self.world_inertia[i] = SpatialInertia {
                mass: mass_i,
                com: com_w,
                rot_com,
            };

            // Body twist for CoM velocity & kinetic energy
            let (ds, de) = Self::body_dof_range(i);
            let mut v_j = SpatialVec::ZERO;
            for d in ds..de {
                v_j = v_j.add(self.cdof[d].scale(self.qvel[d]));
            }
            self.body_vel[i] = if let Some(p) = b.parent {
                self.body_vel[p].add(v_j)
            } else {
                v_j
            };

            let v_com = self.body_vel[i].lin + self.body_vel[i].ang.cross(com_w);
            total_mass += mass_i;
            weighted_com += com_w * mass_i;
            weighted_vel += v_com * mass_i;
        }

        let com = if total_mass > 1e-4 {
            weighted_com / total_mass
        } else {
            self.base_pos
        };
        let com_vel = if total_mass > 1e-4 {
            weighted_vel / total_mass
        } else {
            Vec3::ZERO
        };
        (total_mass, com, com_vel)
    }

    pub fn rnea_bias(&mut self, gravity: f32) {
        let nb = self.n_bodies;
        let nd = self.n_dofs;
        self.qfrc_bias[..nd].fill(0.0);

        for i in 0..nb {
            let (ds, de) = Self::body_dof_range(i);
            let mut v_j = SpatialVec::ZERO;
            for d in ds..de {
                v_j = v_j.add(self.cdof[d].scale(self.qvel[d]));
            }
            if i == 0 {
                self.body_vel[0] = v_j;
                self.body_acc[0] = SpatialVec {
                    ang: Vec3::ZERO,
                    lin: Vec3::new(0.0, 0.0, gravity),
                }
                .add(self.body_vel[0].cross_motion(v_j));
            } else {
                let p = self.bodies[i].parent.unwrap_or(0).min(i - 1);
                self.body_vel[i] = self.body_vel[p].add(v_j);
                self.body_acc[i] = self.body_acc[p].add(self.body_vel[i].cross_motion(v_j));
            }
            let iv = self.world_inertia[i].mul_twist(self.body_vel[i]);
            self.body_frc[i] = self.world_inertia[i]
                .mul_twist(self.body_acc[i])
                .add(self.body_vel[i].cross_force(iv));
        }

        for i in (0..nb).rev() {
            let (ds, de) = Self::body_dof_range(i);
            for d in ds..de {
                self.qfrc_bias[d] = self.cdof[d].dot(self.body_frc[i]);
            }
            if i > 0 {
                let p = self.bodies[i].parent.unwrap_or(0).min(i - 1);
                self.body_frc[p] = self.body_frc[p].add(self.body_frc[i]);
            }
        }
    }

    pub fn crba_mass_matrix(&mut self) {
        let nb = self.n_bodies;
        let nd = self.n_dofs;
        for i in 0..nd {
            self.mass_mat[i][..nd].fill(0.0);
        }
        for i in 0..nb {
            self.crb_inertia[i] = self.world_inertia[i];
        }

        for i in (0..nb).rev() {
            if i > 0 {
                let p = self.bodies[i].parent.unwrap_or(0).min(i - 1);
                self.crb_inertia[p] = self.crb_inertia[p].combine(&self.crb_inertia[i]);
            }
            let (ds, de) = Self::body_dof_range(i);
            for d in ds..de {
                let f = self.crb_inertia[i].mul_twist(self.cdof[d]);
                let mut cur = Some(i);
                while let Some(j) = cur {
                    let (ks, ke) = Self::body_dof_range(j);
                    for k in ks..ke {
                        if k <= d {
                            let val = self.cdof[k].dot(f);
                            self.mass_mat[d][k] = val;
                            self.mass_mat[k][d] = val;
                        }
                    }
                    cur = if j == 0 { None } else { self.bodies[j].parent };
                }
            }
        }
    }

    fn factor_ldlt(&mut self, kp_imp: &[f32; MAX_DOFS], kd_imp: &[f32; MAX_DOFS], h: f32) {
        let nd = self.n_dofs;
        for i in 0..nd {
            for j in 0..nd {
                self.ldlt_l[i][j] = self.mass_mat[i][j];
            }
            self.ldlt_l[i][i] += h * kd_imp[i] + h * h * kp_imp[i] + 1e-5;
        }

        for j in 0..nd {
            let mut d = self.ldlt_l[j][j];
            for k in 0..j {
                let ljk = self.ldlt_l[j][k];
                d -= ljk * ljk * self.ldlt_d[k];
            }
            d = d.max(1e-6);
            self.ldlt_d[j] = d;
            self.ldlt_l[j][j] = 1.0;
            for i in (j + 1)..nd {
                let mut s = self.ldlt_l[i][j];
                for k in 0..j {
                    s -= self.ldlt_l[i][k] * self.ldlt_l[j][k] * self.ldlt_d[k];
                }
                self.ldlt_l[i][j] = s / d;
            }
        }
    }

    fn solve_ldlt(&self, rhs: &[f32; MAX_DOFS], out: &mut [f32; MAX_DOFS]) {
        let nd = self.n_dofs;
        let mut y = [0.0_f32; MAX_DOFS];
        for i in 0..nd {
            let mut s = rhs[i];
            for k in 0..i {
                s -= self.ldlt_l[i][k] * y[k];
            }
            y[i] = s;
        }
        for i in (0..nd).rev() {
            let mut s = y[i] / self.ldlt_d[i];
            for k in (i + 1)..nd {
                s -= self.ldlt_l[k][i] * out[k];
            }
            out[i] = s;
        }
    }

    pub fn step(
        &mut self,
        dt: f32,
        params: &MicroDynParams,
        q_targets: &[Quat],
        enable_balance: bool,
    ) {
        let h = dt.clamp(0.002, 0.025);
        let nd = self.n_dofs;
        let nb = self.n_bodies;

        let (total_mass, com, com_vel) = self.fk_and_cdof(params);
        self.rnea_bias(params.gravity);
        self.crba_mass_matrix();

        // Build IMPLICITFAST implicit stiffness/damping & explicit control torques
        let mut kp_imp = [0.0_f32; MAX_DOFS];
        let mut kd_imp = [0.0_f32; MAX_DOFS];
        self.qfrc_ctrl[..nd].fill(0.0);

        let tgt_xy = params
            .target_base_pos_xy
            .unwrap_or(glam::Vec2::new(self.rest_base_pos.x, self.rest_base_pos.y));
        let tgt_rot = params.target_base_rot.unwrap_or(self.rest_base_rot).normalize();
        let mut q_err_b = (tgt_rot * self.base_rot.conjugate()).normalize();
        if q_err_b.w < 0.0 {
            q_err_b = -q_err_b;
        }
        let (ax_b, base_rot_err_raw) = q_err_b.to_axis_angle();
        let base_rot_err = if base_rot_err_raw.is_finite() { base_rot_err_raw } else { 0.0 };
        let moving_root = params.target_base_vel_xy.length() > 0.05
            || (tgt_xy - glam::Vec2::new(self.rest_base_pos.x, self.rest_base_pos.y)).length() > 0.05;
        let active_loco = moving_root || base_rot_err > 0.08;

        let grav_ratio = (9.81 / params.gravity.max(0.5)).clamp(0.0, 1.0);
        let int_decay_base = (-5.0 * h).exp();
        if enable_balance {
            // DoF 2 (vertical Z) stays 100% free of artificial spring!
            let (bal_xy_kp, bal_xy_kd, xy_lim) = if moving_root {
                (total_mass * 165.0, total_mass * 19.5, 1300.0)
            } else {
                (total_mass * 95.0, total_mass * 14.0, 520.0)
            };
            let err_x = tgt_xy.x - self.base_pos.x;
            let err_y = tgt_xy.y - self.base_pos.y;
            let vx_err = params.target_base_vel_xy.x - self.qvel[0];
            let vy_err = params.target_base_vel_xy.y - self.qvel[1];
            self.err_integral[0] = (self.err_integral[0] * int_decay_base + err_x * h).clamp(-0.04, 0.04);
            self.err_integral[1] = (self.err_integral[1] * int_decay_base + err_y * h).clamp(-0.04, 0.04);
            let ki_xy = bal_xy_kp * 3.0;
            self.qfrc_ctrl[0] = (total_mass * params.target_base_acc_xy.x
                + bal_xy_kp * (err_x + h * vx_err)
                + bal_xy_kd * vx_err
                + ki_xy * self.err_integral[0])
                .clamp(-xy_lim, xy_lim);
            self.qfrc_ctrl[1] = (total_mass * params.target_base_acc_xy.y
                + bal_xy_kp * (err_y + h * vy_err)
                + bal_xy_kd * vy_err
                + ki_xy * self.err_integral[1])
                .clamp(-xy_lim, xy_lim);
            kp_imp[0] = bal_xy_kp * 0.25;
            kd_imp[0] = bal_xy_kd;
            kp_imp[1] = bal_xy_kp * 0.25;
            kd_imp[1] = bal_xy_kd;

            // Upright orientation controller on base rot (DoFs 3..6) with angvel feedforward + RNEA bias + leaky I
            let err_b = if base_rot_err > 1e-6 { ax_b * base_rot_err } else { Vec3::ZERO };
            let kp_r = total_mass * if active_loco { 72.0 } else { 52.0 };
            let kd_r = total_mass * if active_loco { 3.8 } else { 3.0 };
            let r_lim = if active_loco { 960.0 } else { 720.0 };
            for k in 0..3 {
                let w_err = params.target_base_angvel[k] - self.qvel[3 + k];
                self.err_integral[3 + k] =
                    (self.err_integral[3 + k] * int_decay_base + err_b[k] * h).clamp(-0.08, 0.08);
                let ff_r = (self.qfrc_bias[3 + k] * 0.85 * grav_ratio).clamp(-r_lim * 0.45, r_lim * 0.45);
                self.qfrc_ctrl[3 + k] = (self.mass_mat[3 + k][3 + k] * params.target_base_angacc[k]
                    + kp_r * (err_b[k] + h * w_err)
                    + kd_r * w_err
                    + kp_r * 2.5 * self.err_integral[3 + k]
                    + ff_r)
                    .clamp(-r_lim, r_lim);
                kp_imp[3 + k] = kp_r * 0.35;
                kd_imp[3 + k] = kd_r;
            }
        }

        // Pass 1: Compute SPD lookahead + velocity-tracking + leaky-integral desired accelerations for all actuated joints
        let mut qacc_des = [0.0_f32; MAX_DOFS];
        let mut qacc_ff = [0.0_f32; MAX_DOFS];
        let int_decay_j = (-4.5 * h).exp();
        for i in 1..nb {
            let b = &self.bodies[i];
            let q_tgt = q_targets.get(i).copied().unwrap_or(Quat::IDENTITY).normalize();
            let mut q_err = (q_tgt * self.q_local[i].conjugate()).normalize();
            if q_err.w < 0.0 {
                q_err = -q_err;
            }
            let (ax, ang) = q_err.to_axis_angle();
            let err_local = if ang.is_finite() && ang > 1e-6 { ax * ang } else { Vec3::ZERO };
            let p = b.parent.unwrap_or(0).min(i - 1);
            let joint_frame = self.body_rot[p] * Mat3::from_quat(b.rest_bridge);
            let err_world = joint_frame * err_local;
            let vel_des_world = joint_frame * params.qvel_targets_local[i];
            let acc_des_world = joint_frame * params.qacc_targets_local[i];

            let d0 = 6 + (i - 1) * 3;
            let kp_eff = params.kp * b.kp_scale;
            let kd_eff = params.kd * b.kd_scale;
            for k in 0..3 {
                let d = d0 + k;
                let v_err = vel_des_world[k] - self.qvel[d];
                self.err_integral[d] = (self.err_integral[d] * int_decay_j + err_world[k] * h).clamp(-0.10, 0.10);
                let e_lookahead = err_world[k] + h * v_err;
                qacc_ff[d] = acc_des_world[k].clamp(-120.0, 120.0);
                // True Computed-Torque desired acceleration = acc_ff + SPD(e, v_err) + I
                qacc_des[d] = (qacc_ff[d]
                    + kp_eff * e_lookahead
                    + kd_eff * v_err
                    + kp_eff * 2.2 * self.err_integral[d])
                    .clamp(-450.0, 450.0);
                let m_diag = self.mass_mat[d][d].max(b.min_actuator_inertia);
                kp_imp[d] = kp_eff * m_diag;
                kd_imp[d] = kd_eff * m_diag;
            }
        }

        // Pass 2: Exact Implicit-SPD Coupled Computed-Torque Control (CRBA M_act * qacc_des + implicit FF) + 98% RNEA bias
        let mut peak_torque_nm = 0.0_f32;
        for i in 1..nb {
            let b = &self.bodies[i];
            let t_lim = params.torque_limit * b.torque_scale;
            let d0 = 6 + (i - 1) * 3;
            let mut tau_j = Vec3::ZERO;
            for k in 0..3 {
                let d = d0 + k;
                let m_diag = self.mass_mat[d][d].max(b.min_actuator_inertia);
                let mut tau_ctc = m_diag * qacc_des[d]
                    + (h * kd_imp[d] + h * h * kp_imp[d]) * qacc_ff[d];
                for j in 6..nd {
                    if j != d {
                        tau_ctc += self.mass_mat[d][j] * qacc_des[j];
                    }
                }
                let ff = (self.qfrc_bias[d] * 0.98 * grav_ratio).clamp(-t_lim * 0.85, t_lim * 0.85);
                let tau_k = (tau_ctc + ff).clamp(-t_lim, t_lim);
                self.qfrc_ctrl[d] = tau_k;
                tau_j[k] = tau_k;
            }
            peak_torque_nm = peak_torque_nm.max(tau_j.length());
        }

        // Factor M_eff = M + h*kd + h^2*kp via LDL^T
        self.factor_ldlt(&kp_imp, &kd_imp, h);

        let mut rhs_free = [0.0_f32; MAX_DOFS];
        for d in 0..nd {
            rhs_free[d] = self.qfrc_ctrl[d] - self.qfrc_bias[d];
        }
        let mut qacc0 = [0.0_f32; MAX_DOFS];
        self.solve_ldlt(&rhs_free, &mut qacc0);
        self.qacc0 = qacc0;

        // Contact detection + MuJoCo solref/solimp + PGS elliptic friction cone
        let mut n_active_pads = 0_usize;
        for c in 0..MAX_CONTACTS {
            self.stats.contact_results[c] = ContactResult::default();
        }
        let mut pad_world = [Vec3::ZERO; MAX_CONTACTS];
        for p_idx in 0..self.n_pads {
            let pad = &self.pads[p_idx];
            if pad.body_idx >= nb {
                continue;
            }
            let wp = self.body_pos[pad.body_idx] + self.body_rot[pad.body_idx] * pad.local_offset;
            if wp.z <= 0.008 {
                if !self.pad_stuck[p_idx] {
                    self.pad_stick_xy[p_idx] = glam::Vec2::new(wp.x, wp.y);
                    self.pad_stuck[p_idx] = true;
                }
                self.active_pad_map[n_active_pads] = p_idx;
                pad_world[n_active_pads] = wp;
                n_active_pads += 1;
            } else {
                self.pad_stuck[p_idx] = false;
            }
        }

        self.qfrc_c[..nd].fill(0.0);
        let mut pgs_iters = 0_u32;
        let mut pgs_residual = 0.0_f32;
        let mut sliding_contacts = 0_u32;
        let mut grf_left = Vec3::ZERO;
        let mut grf_right = Vec3::ZERO;

        if n_active_pads > 0 {
            let n_rows = n_active_pads * 3;
            for r in 0..n_rows {
                self.j_mat[r][..nd].fill(0.0);
            }
            self.c_force[..n_rows].fill(0.0);

            let tc = params.solref_tc.clamp(0.006, 0.10);
            let dr = 1.0_f32;
            let dmin = 0.90_f32;
            let dmax = 0.96_f32;
            let width = 0.008_f32;
            let b_imp = 2.0 / (dr * tc);
            let k_imp = 1.0 / (dr * dr * tc * tc * dmax * dmax);

            for ci in 0..n_active_pads {
                let pad = &self.pads[self.active_pad_map[ci]];
                let wp = pad_world[ci];
                let r_base = ci * 3;

                // Walk ancestor chain to fill Jacobian rows [Z normal, X t1, Y t2]
                let mut cur = Some(pad.body_idx);
                while let Some(bi) = cur {
                    let (ds, de) = Self::body_dof_range(bi);
                    for d in ds..de {
                        let vp = self.cdof[d].lin + self.cdof[d].ang.cross(wp);
                        self.j_mat[r_base][d] = vp.z;
                        self.j_mat[r_base + 1][d] = vp.x;
                        self.j_mat[r_base + 2][d] = vp.y;
                    }
                    cur = if bi == 0 { None } else { self.bodies[bi].parent };
                }

                // Compute contact point velocity & unconstrained acceleration
                let mut v_c = Vec3::ZERO;
                let mut a0_c = Vec3::ZERO;
                for d in 0..nd {
                    v_c.z += self.j_mat[r_base][d] * self.qvel[d];
                    v_c.x += self.j_mat[r_base + 1][d] * self.qvel[d];
                    v_c.y += self.j_mat[r_base + 2][d] * self.qvel[d];
                    a0_c.z += self.j_mat[r_base][d] * self.qacc0[d];
                    a0_c.x += self.j_mat[r_base + 1][d] * self.qacc0[d];
                    a0_c.y += self.j_mat[r_base + 2][d] * self.qacc0[d];
                }
                self.c_a0[r_base] = a0_c.z;
                self.c_a0[r_base + 1] = a0_c.x;
                self.c_a0[r_base + 2] = a0_c.y;

                let pen = (-wp.z).max(0.0);
                let s = (pen / width).clamp(0.0, 1.0);
                let smooth_s = s * s * (3.0 - 2.0 * s);
                let d_imp = dmin + (dmax - dmin) * smooth_s;

                let pad_i = self.active_pad_map[ci];
                let d_t = 0.992_f32;
                let drift_x = (wp.x - self.pad_stick_xy[pad_i].x).clamp(-0.025, 0.025);
                let drift_y = (wp.y - self.pad_stick_xy[pad_i].y).clamp(-0.025, 0.025);
                let stick_scale = if moving_root {
                    0.70
                } else if active_loco {
                    0.30
                } else {
                    1.0
                };
                let k_stick = 0.45 * k_imp * d_t * stick_scale;
                self.c_aref[r_base] = -b_imp * v_c.z - k_imp * d_imp * wp.z;
                self.c_aref[r_base + 1] = -b_imp * v_c.x - k_stick * drift_x;
                self.c_aref[r_base + 2] = -b_imp * v_c.y - k_stick * drift_y;
                self.c_reg[r_base] = d_imp; // temp store d_imp
                self.c_reg[r_base + 1] = d_t;
                self.c_reg[r_base + 2] = d_t;
            }

            // Build Delassus matrix A = J * M_eff^{-1} * J^T
            let mut j_col = [0.0_f32; MAX_DOFS];
            let mut m_inv_j = [0.0_f32; MAX_DOFS];
            for r2 in 0..n_rows {
                j_col[..nd].copy_from_slice(&self.j_mat[r2][..nd]);
                self.solve_ldlt(&j_col, &mut m_inv_j);
                for r1 in 0..n_rows {
                    let mut sum = 0.0_f32;
                    for d in 0..nd {
                        sum += self.j_mat[r1][d] * m_inv_j[d];
                    }
                    self.delassus[r1][r2] = sum;
                }
            }
            for r in 0..n_rows {
                let d_imp = self.c_reg[r].clamp(0.5, 0.995);
                self.c_reg[r] = ((1.0 - d_imp) / d_imp) * self.delassus[r][r].max(1e-5);
            }

            // Projected Gauss-Seidel (PGS) with elliptic Coulomb friction cone
            let mu = params.floor_friction.max(0.01);
            for iter in 0..24 {
                pgs_iters = iter + 1;
                let mut max_df = 0.0_f32;
                for ci in 0..n_active_pads {
                    let rn = ci * 3;
                    let rt1 = rn + 1;
                    let rt2 = rn + 2;

                    // Normal row
                    let mut res_n = self.c_a0[rn] - self.c_aref[rn] + self.c_reg[rn] * self.c_force[rn];
                    for k in 0..n_rows {
                        res_n += self.delassus[rn][k] * self.c_force[k];
                    }
                    let denom_n = (self.delassus[rn][rn] + self.c_reg[rn]).max(1e-6);
                    let fn_old = self.c_force[rn];
                    let fn_new = (fn_old - res_n / denom_n).max(0.0);
                    self.c_force[rn] = fn_new;
                    max_df = max_df.max((fn_new - fn_old).abs());

                    // Tangential rows
                    let ft1_old = self.c_force[rt1];
                    let ft2_old = self.c_force[rt2];
                    let mut res_t1 = self.c_a0[rt1] - self.c_aref[rt1] + self.c_reg[rt1] * ft1_old;
                    for k in 0..n_rows {
                        res_t1 += self.delassus[rt1][k] * self.c_force[k];
                    }
                    let ft1_unc = ft1_old - res_t1 / (self.delassus[rt1][rt1] + self.c_reg[rt1]).max(1e-6);
                    self.c_force[rt1] = ft1_unc;

                    let mut res_t2 = self.c_a0[rt2] - self.c_aref[rt2] + self.c_reg[rt2] * ft2_old;
                    for k in 0..n_rows {
                        res_t2 += self.delassus[rt2][k] * self.c_force[k];
                    }
                    let ft2_unc = ft2_old - res_t2 / (self.delassus[rt2][rt2] + self.c_reg[rt2]).max(1e-6);

                    let max_t = mu * fn_new;
                    let t_norm = (ft1_unc * ft1_unc + ft2_unc * ft2_unc).sqrt();
                    let (ft1_new, ft2_new) = if t_norm > max_t && t_norm > 1e-6 {
                        let sc = max_t / t_norm;
                        (ft1_unc * sc, ft2_unc * sc)
                    } else {
                        (ft1_unc, ft2_unc)
                    };
                    self.c_force[rt1] = ft1_new;
                    self.c_force[rt2] = ft2_new;
                    max_df = max_df.max((ft1_new - ft1_old).abs()).max((ft2_new - ft2_old).abs());
                }
                pgs_residual = max_df;
                if max_df < 1e-3 {
                    break;
                }
            }

            for r in 0..n_rows {
                let f = self.c_force[r];
                if f.abs() > 1e-6 {
                    for d in 0..nd {
                        self.qfrc_c[d] += self.j_mat[r][d] * f;
                    }
                }
            }

            for ci in 0..n_active_pads {
                let pad_i = self.active_pad_map[ci];
                let pad = &self.pads[pad_i];
                let rn = ci * 3;
                let fz = self.c_force[rn];
                let fx = self.c_force[rn + 1];
                let fy = self.c_force[rn + 2];
                let f_vec = Vec3::new(fx, fy, fz);
                let t_mag = (fx * fx + fy * fy).sqrt();
                let is_sliding = fz > 1.0 && t_mag >= mu * fz * 0.96;
                if is_sliding {
                    sliding_contacts += 1;
                    self.pad_stick_xy[pad_i] = glam::Vec2::new(pad_world[ci].x, pad_world[ci].y);
                }
                self.stats.contact_results[pad_i] = ContactResult {
                    active: fz > 0.5,
                    is_left: pad.is_left,
                    is_sliding,
                    world_pos: pad_world[ci],
                    force: f_vec,
                };
                if pad.is_left {
                    grf_left += f_vec;
                } else {
                    grf_right += f_vec;
                }
            }
        }

        // Solve final qacc = M_eff^{-1} (qfrc_ctrl - qfrc_bias + qfrc_c)
        let mut rhs_tot = [0.0_f32; MAX_DOFS];
        for d in 0..nd {
            rhs_tot[d] = self.qfrc_ctrl[d] - self.qfrc_bias[d] + self.qfrc_c[d];
        }
        let mut qacc = [0.0_f32; MAX_DOFS];
        self.solve_ldlt(&rhs_tot, &mut qacc);
        self.qacc = qacc;

        // Symplectic Euler integration
        for d in 0..nd {
            let v_new = self.qvel[d] + h * self.qacc[d];
            self.qvel[d] = if d < 6 {
                v_new.clamp(-8.0, 8.0)
            } else {
                v_new.clamp(-20.0, 20.0)
            };
        }

        let v_lin = Vec3::new(self.qvel[0], self.qvel[1], self.qvel[2]);
        let w_base = Vec3::new(self.qvel[3], self.qvel[4], self.qvel[5]);
        self.base_pos += v_lin * h;
        let min_base_z = self.rest_base_pos.z - 0.35;
        if self.base_pos.z < min_base_z {
            self.base_pos.z = min_base_z;
            if self.qvel[2] < 0.0 {
                self.qvel[2] = 0.0;
            }
        }
        let mut base_rot_next = (Quat::from_scaled_axis(w_base * h) * self.base_rot).normalize();
        let tgt_rot = params.target_base_rot.unwrap_or(self.rest_base_rot).normalize();
        let tgt_pos = if tgt_rot.dot(base_rot_next) < 0.0 { -tgt_rot } else { tgt_rot };
        let base_ang_err = 2.0 * tgt_pos.dot(base_rot_next).clamp(-1.0, 1.0).acos();
        let max_base_ang = if active_loco { 0.16_f32 } else { 0.38_f32 };
        if base_ang_err > max_base_ang {
            base_rot_next = tgt_pos.slerp(base_rot_next, max_base_ang / base_ang_err).normalize();
            for k in 3..6 {
                self.qvel[k] *= 0.5;
            }
        }
        self.base_rot = base_rot_next;

        for i in 1..nb {
            let p = self.bodies[i].parent.unwrap_or(0).min(i - 1);
            let d0 = 6 + (i - 1) * 3;
            let w_world = Vec3::new(self.qvel[d0], self.qvel[d0 + 1], self.qvel[d0 + 2]);
            let joint_frame = self.body_rot[p] * Mat3::from_quat(self.bodies[i].rest_bridge);
            let w_local = joint_frame.transpose() * w_world;
            let mut q_next = (Quat::from_scaled_axis(w_local * h) * self.q_local[i]).normalize();

            // Soft anatomical ROM clamp relative to kinematic target
            let q_tgt = q_targets.get(i).copied().unwrap_or(Quat::IDENTITY).normalize();
            let q_tgt_pos = if q_tgt.dot(q_next) < 0.0 { -q_tgt } else { q_tgt };
            let ang_err = 2.0 * q_tgt_pos.dot(q_next).clamp(-1.0, 1.0).acos();
            let max_err = self.bodies[i].max_target_err_rad.max(0.1);
            if ang_err > max_err {
                let t = max_err / ang_err;
                q_next = q_tgt_pos.slerp(q_next, t).normalize();
                for k in 0..3 {
                    self.qvel[d0 + k] *= 0.4;
                }
            }
            self.q_local[i] = q_next;
        }

        // Compute kinetic energy = 0.5 * qvel^T * M * qvel
        let mut ke = 0.0_f32;
        for i in 0..nd {
            let mut mv = 0.0_f32;
            for j in 0..nd {
                mv += self.mass_mat[i][j] * self.qvel[j];
            }
            ke += 0.5 * self.qvel[i] * mv;
        }

        self.stats.total_mass_kg = total_mass;
        self.stats.com = com;
        self.stats.com_vel = com_vel;
        self.stats.kinetic_energy_j = ke.max(0.0);
        self.stats.peak_torque_nm = peak_torque_nm;
        self.stats.pgs_iters = pgs_iters;
        self.stats.pgs_residual = pgs_residual;
        self.stats.active_contacts = n_active_pads as u32;
        self.stats.sliding_contacts = sliding_contacts;
        self.stats.grf_left = grf_left;
        self.stats.grf_right = grf_right;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn two_body_pendulum(l_arm: f32, mass: f32) -> MicroDynamicsEngine {
        let mut bodies = [BodyDef::default(); MAX_BODIES];
        bodies[0] = BodyDef {
            parent: None,
            mass: 10.0,
            diag_inertia: Vec3::splat(0.2),
            ..Default::default()
        };
        bodies[1] = BodyDef {
            parent: Some(0),
            local_offset: Vec3::ZERO,
            local_com: Vec3::new(l_arm, 0.0, 0.0),
            mass,
            diag_inertia: Vec3::splat(0.01),
            ..Default::default()
        };
        let pads = [ContactPadDef::default(); MAX_CONTACTS];
        MicroDynamicsEngine::new(2, bodies, 0, pads, Vec3::new(0.0, 0.0, 1.0))
    }

    #[test]
    fn rnea_stationary_gravity_equals_mg() {
        let mut eng = two_body_pendulum(0.0, 5.0);
        let params = MicroDynParams {
            gravity: 9.81,
            ..Default::default()
        };
        eng.fk_and_cdof(&params);
        eng.rnea_bias(params.gravity);
        // Total mass = 15 kg -> vertical bias force qfrc_bias[2] (Z) = 15 * 9.81
        let expected = 15.0 * 9.81;
        assert!(
            (eng.qfrc_bias[2] - expected).abs() < 1e-3,
            "qfrc_bias[2]={} expected={}",
            eng.qfrc_bias[2],
            expected
        );
    }

    #[test]
    fn rnea_single_pendulum_gravity_torque_exact() {
        let l = 0.5_f32;
        let m = 2.0_f32;
        let g = 9.81_f32;
        let mut eng = two_body_pendulum(l, m);
        let params = MicroDynParams {
            gravity: g,
            ..Default::default()
        };
        eng.fk_and_cdof(&params);
        eng.rnea_bias(g);
        // Body 1 CoM at (+0.5, 0.0, 1.0), joint anchor at (0.0, 0.0, 1.0) -> Z-up bias around Y (DoF 7) = -m*g*l
        let expected_y = -m * g * l;
        assert!(
            (eng.qfrc_bias[7] - expected_y).abs() < 1e-3,
            "pendulum bias tau_y={} expected={}",
            eng.qfrc_bias[7],
            expected_y
        );
    }

    #[test]
    fn crba_mass_matrix_spd_and_ldlt_solve_exact() {
        let mut eng = two_body_pendulum(0.4, 3.0);
        let params = MicroDynParams::default();
        eng.fk_and_cdof(&params);
        eng.crba_mass_matrix();
        let kp_imp = [0.0; MAX_DOFS];
        let kd_imp = [0.0; MAX_DOFS];
        eng.factor_ldlt(&kp_imp, &kd_imp, 0.01);

        let mut rhs = [0.0_f32; MAX_DOFS];
        rhs[0] = 3.0;
        rhs[2] = 15.0;
        rhs[7] = 1.2;
        let mut sol = [0.0_f32; MAX_DOFS];
        eng.solve_ldlt(&rhs, &mut sol);

        for i in 0..eng.n_dofs {
            let mut prod = 0.0_f32;
            for j in 0..eng.n_dofs {
                prod += eng.mass_mat[i][j] * sol[j];
            }
            assert!((prod - rhs[i]).abs() < 1e-3, "row {i}: prod={prod} rhs={}", rhs[i]);
        }
    }

    #[test]
    fn pgs_free_fall_lands_and_settles_with_exact_mg_grf() {
        let mut bodies = [BodyDef::default(); MAX_BODIES];
        bodies[0] = BodyDef {
            parent: None,
            mass: 50.0,
            diag_inertia: Vec3::splat(1.2),
            ..Default::default()
        };
        let mut pads = [ContactPadDef::default(); MAX_CONTACTS];
        pads[0] = ContactPadDef {
            body_idx: 0,
            local_offset: Vec3::new(-0.1, 0.0, -0.9),
            is_left: true,
        };
        pads[1] = ContactPadDef {
            body_idx: 0,
            local_offset: Vec3::new(0.1, 0.0, -0.9),
            is_left: false,
        };
        let mut eng = MicroDynamicsEngine::new(1, bodies, 2, pads, Vec3::new(0.0, 0.0, 0.9));
        eng.apply_drop_test(0.30); // drop from z = 1.2m
        let params = MicroDynParams {
            gravity: 9.81,
            solref_tc: 0.020,
            ..Default::default()
        };
        let q_targets = [Quat::IDENTITY; MAX_BODIES];
        for _ in 0..240 {
            eng.step(1.0 / 120.0, &params, &q_targets, true);
        }
        let sole_z = eng.base_pos.z - 0.9;
        assert!(sole_z.abs() < 0.008, "sole_z={sole_z} did not settle near 0");
        let total_grf_z = eng.stats.grf_left.z + eng.stats.grf_right.z;
        let mg = 50.0 * 9.81;
        assert!(
            (total_grf_z - mg).abs() < mg * 0.05,
            "total_grf_z={total_grf_z} vs mg={mg}"
        );
    }

    #[test]
    fn pgs_friction_cone_respects_coulomb_limit() {
        let mut bodies = [BodyDef::default(); MAX_BODIES];
        bodies[0] = BodyDef {
            parent: None,
            mass: 40.0,
            diag_inertia: Vec3::splat(1.0),
            ..Default::default()
        };
        let mut pads = [ContactPadDef::default(); MAX_CONTACTS];
        pads[0] = ContactPadDef {
            body_idx: 0,
            local_offset: Vec3::new(0.0, 0.0, -0.5),
            is_left: true,
        };
        let mut eng = MicroDynamicsEngine::new(1, bodies, 1, pads, Vec3::new(0.0, 0.0, 0.5));
        eng.apply_push_impulse(Vec3::new(200.0, 120.0, 0.0));
        let mu = 0.40_f32;
        let params = MicroDynParams {
            floor_friction: mu,
            ..Default::default()
        };
        let q_targets = [Quat::IDENTITY; MAX_BODIES];
        for _ in 0..10 {
            eng.step(1.0 / 120.0, &params, &q_targets, false);
            let f = eng.stats.grf_left;
            let horiz = (f.x * f.x + f.y * f.y).sqrt();
            assert!(
                horiz <= mu * f.z + 1e-2,
                "friction cone violated: horiz={horiz} > mu*fn={}",
                mu * f.z
            );
        }
    }

    #[test]
    fn implicitfast_stable_at_high_stiffness_low_hz() {
        let mut eng = two_body_pendulum(0.3, 2.0);
        let params = MicroDynParams {
            kp: 380.0,
            kd: 20.0,
            torque_limit: 120.0,
            ..Default::default()
        };
        let mut q_targets = [Quat::IDENTITY; MAX_BODIES];
        q_targets[1] = Quat::from_rotation_y(0.6);
        for _ in 0..80 {
            eng.step(1.0 / 50.0, &params, &q_targets, true);
            assert!(eng.base_pos.is_finite());
            assert!(eng.q_local[1].is_finite());
        }
        assert!(eng.q_local[1].dot(q_targets[1]).abs() > 0.96);
    }

    #[test]
    fn humanoid_biped_stands_and_recovers_drop_without_buckling() {
        let mut bodies = [BodyDef::default(); MAX_BODIES];
        bodies[0] = BodyDef {
            parent: None,
            mass: 18.0,
            diag_inertia: Vec3::splat(0.35),
            ..Default::default()
        };
        bodies[1] = BodyDef {
            parent: Some(0),
            local_offset: Vec3::new(0.0, 0.0, 0.25),
            mass: 16.0,
            diag_inertia: Vec3::splat(0.30),
            min_actuator_inertia: 0.2,
            ..Default::default()
        };
        for (idx, off_x) in [(2, 0.10), (5, -0.10)] {
            bodies[idx] = BodyDef {
                parent: Some(0),
                local_offset: Vec3::new(off_x, 0.0, -0.05),
                mass: 5.0,
                diag_inertia: Vec3::splat(0.12),
                kp_scale: 1.6,
                kd_scale: 1.4,
                torque_scale: 5.5,
                min_actuator_inertia: 1.8,
                max_target_err_rad: 0.45,
                ..Default::default()
            };
            bodies[idx + 1] = BodyDef {
                parent: Some(idx),
                local_offset: Vec3::new(0.0, 0.0, -0.40),
                mass: 3.0,
                diag_inertia: Vec3::splat(0.06),
                kp_scale: 1.6,
                kd_scale: 1.4,
                torque_scale: 5.0,
                min_actuator_inertia: 1.6,
                max_target_err_rad: 0.40,
                ..Default::default()
            };
            bodies[idx + 2] = BodyDef {
                parent: Some(idx + 1),
                local_offset: Vec3::new(0.0, 0.0, -0.40),
                mass: 1.0,
                diag_inertia: Vec3::splat(0.02),
                kp_scale: 1.5,
                kd_scale: 1.4,
                torque_scale: 3.6,
                min_actuator_inertia: 1.2,
                max_target_err_rad: 0.35,
                ..Default::default()
            };
        }

        let mut pads = [ContactPadDef::default(); MAX_CONTACTS];
        pads[0] = ContactPadDef { body_idx: 4, local_offset: Vec3::new(0.0, 0.04, -0.10), is_left: true };
        pads[1] = ContactPadDef { body_idx: 4, local_offset: Vec3::new(0.0, -0.07, -0.10), is_left: true };
        pads[2] = ContactPadDef { body_idx: 7, local_offset: Vec3::new(0.0, 0.04, -0.10), is_left: false };
        pads[3] = ContactPadDef { body_idx: 7, local_offset: Vec3::new(0.0, -0.07, -0.10), is_left: false };

        let mut eng = MicroDynamicsEngine::new(8, bodies, 4, pads, Vec3::new(0.0, 0.0, 0.95));
        let q_targets = [Quat::IDENTITY; MAX_BODIES];
        let base_rot = Quat::from_rotation_z(std::f32::consts::PI);
        eng.reset_pose(Vec3::new(0.0, 0.0, 0.95), base_rot, &q_targets);

        let params = MicroDynParams::default();
        for _ in 0..160 {
            eng.step(1.0 / 80.0, &params, &q_targets, true);
        }
        eng.apply_drop_test(0.35);
        for _ in 0..200 {
            eng.step(1.0 / 80.0, &params, &q_targets, true);
        }
        let mg = 52.0 * 9.81;
        let grf_sum = eng.stats.grf_left.z + eng.stats.grf_right.z;
        assert!((eng.base_pos.z - 0.95).abs() < 0.04, "hip sagged: base_z={}", eng.base_pos.z);
        assert!(eng.stats.kinetic_energy_j < 1.0, "high residual ke={}", eng.stats.kinetic_energy_j);
        assert!((grf_sum - mg).abs() < mg * 0.06, "grf_sum={grf_sum} vs mg={mg}");
        assert!(eng.stats.active_contacts >= 2, "contacts={}", eng.stats.active_contacts);
    }

    #[test]
    fn ctc_velocity_feedforward_tracks_fast_sinusoidal_motion_accurately() {
        // Two-link arm under 1g gravity driven by a brisk 1.2 Hz sinusoidal trajectory
        let mut bodies = [BodyDef::default(); MAX_BODIES];
        bodies[0] = BodyDef {
            parent: None,
            mass: 30.0,
            diag_inertia: Vec3::splat(0.6),
            ..Default::default()
        };
        bodies[1] = BodyDef {
            parent: Some(0),
            local_offset: Vec3::new(0.2, 0.0, 0.2),
            local_com: Vec3::new(0.0, 0.0, -0.15),
            mass: 2.2,
            diag_inertia: Vec3::splat(0.05),
            kp_scale: 1.1,
            kd_scale: 0.75,
            torque_scale: 1.2,
            min_actuator_inertia: 0.04,
            max_target_err_rad: 1.2,
            ..Default::default()
        };
        bodies[2] = BodyDef {
            parent: Some(1),
            local_offset: Vec3::new(0.0, 0.0, -0.30),
            local_com: Vec3::new(0.0, 0.0, -0.12),
            mass: 1.4,
            diag_inertia: Vec3::splat(0.03),
            kp_scale: 1.0,
            kd_scale: 0.72,
            torque_scale: 0.9,
            min_actuator_inertia: 0.04,
            max_target_err_rad: 1.2,
            ..Default::default()
        };
        let pads = [ContactPadDef::default(); MAX_CONTACTS];
        let mut eng = MicroDynamicsEngine::new(3, bodies, 0, pads, Vec3::new(0.0, 0.0, 1.0));
        let mut q_targets = [Quat::IDENTITY; MAX_BODIES];
        eng.reset_pose(Vec3::new(0.0, 0.0, 1.0), Quat::IDENTITY, &q_targets);

        let h = 1.0 / 120.0;
        let omega = std::f32::consts::TAU * 1.2;
        let amp1 = 0.55_f32;
        let amp2 = 0.65_f32;
        let mut sq_err_sum = 0.0_f32;
        let mut cnt = 0_u32;

        for step in 0..180 {
            let t = (step as f32) * h;
            let a1 = amp1 * (omega * t).sin();
            let a2 = amp2 * (omega * t - 0.5).sin();
            let w1 = amp1 * omega * (omega * t).cos();
            let w2 = amp2 * omega * (omega * t - 0.5).cos();
            let dd1 = -amp1 * omega * omega * (omega * t).sin();
            let dd2 = -amp2 * omega * omega * (omega * t - 0.5).sin();
            q_targets[1] = Quat::from_rotation_x(a1);
            q_targets[2] = Quat::from_rotation_x(a2);

            let mut params = MicroDynParams::default();
            params.target_base_pos_xy = Some(glam::Vec2::ZERO);
            params.target_base_rot = Some(Quat::IDENTITY);
            params.qvel_targets_local[1] = Vec3::new(w1, 0.0, 0.0);
            params.qvel_targets_local[2] = Vec3::new(w2, 0.0, 0.0);
            params.qacc_targets_local[1] = Vec3::new(dd1, 0.0, 0.0);
            params.qacc_targets_local[2] = Vec3::new(dd2, 0.0, 0.0);

            eng.step(h, &params, &q_targets, true);
            if step >= 40 {
                let e1 = eng.q_local[1].angle_between(q_targets[1]).to_degrees();
                let e2 = eng.q_local[2].angle_between(q_targets[2]).to_degrees();
                sq_err_sum += 0.5 * (e1 * e1 + e2 * e2);
                cnt += 1;
            }
        }
        let rms_deg = (sq_err_sum / (cnt as f32)).sqrt();
        assert!(rms_deg < 3.5, "CTC + vel-FF RMS tracking error too high: {rms_deg:.2} deg");
    }
}
