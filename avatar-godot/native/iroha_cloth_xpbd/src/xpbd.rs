use std::collections::HashSet;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Vec3 {
    pub x: f32,
    pub y: f32,
    pub z: f32,
}

impl Vec3 {
    pub const ZERO: Self = Self { x: 0.0, y: 0.0, z: 0.0 };
    pub const UP: Self = Self { x: 0.0, y: 1.0, z: 0.0 };
    pub const FORWARD: Self = Self { x: 0.0, y: 0.0, z: -1.0 };

    #[inline(always)]
    pub const fn new(x: f32, y: f32, z: f32) -> Self {
        Self { x, y, z }
    }

    #[inline(always)]
    pub fn add(self, o: Self) -> Self {
        Self::new(self.x + o.x, self.y + o.y, self.z + o.z)
    }

    #[inline(always)]
    pub fn sub(self, o: Self) -> Self {
        Self::new(self.x - o.x, self.y - o.y, self.z - o.z)
    }

    #[inline(always)]
    pub fn mul(self, s: f32) -> Self {
        Self::new(self.x * s, self.y * s, self.z * s)
    }

    #[inline(always)]
    pub fn dot(self, o: Self) -> f32 {
        self.x * o.x + self.y * o.y + self.z * o.z
    }

    #[inline(always)]
    pub fn cross(self, o: Self) -> Self {
        Self::new(
            self.y * o.z - self.z * o.y,
            self.z * o.x - self.x * o.z,
            self.x * o.y - self.y * o.x,
        )
    }

    #[inline(always)]
    pub fn length_squared(self) -> f32 {
        self.dot(self)
    }

    #[inline(always)]
    pub fn length(self) -> f32 {
        self.length_squared().sqrt()
    }

    #[inline(always)]
    pub fn distance_to(self, o: Self) -> f32 {
        self.sub(o).length()
    }

    #[inline(always)]
    pub fn normalized_or(self, fallback: Self) -> Self {
        let len2 = self.length_squared();
        if len2 > 1e-10 {
            self.mul(len2.sqrt().recip())
        } else {
            fallback
        }
    }

    #[inline(always)]
    pub fn lerp(self, o: Self, t: f32) -> Self {
        Self::new(
            self.x + (o.x - self.x) * t,
            self.y + (o.y - self.y) * t,
            self.z + (o.z - self.z) * t,
        )
    }
}

/// 3x4 row-major affine matrix:
/// x' = r0.x*x + r0.y*y + r0.z*z + r0.w
#[derive(Clone, Copy, Debug)]
pub struct Mat3x4 {
    pub m: [f32; 12],
}

impl Mat3x4 {
    #[inline(always)]
    pub fn transform_point(&self, p: Vec3) -> Vec3 {
        Vec3::new(
            self.m[0] * p.x + self.m[1] * p.y + self.m[2] * p.z + self.m[3],
            self.m[4] * p.x + self.m[5] * p.y + self.m[6] * p.z + self.m[7],
            self.m[8] * p.x + self.m[9] * p.y + self.m[10] * p.z + self.m[11],
        )
    }
}

#[derive(Clone, Copy, Debug)]
pub struct FrameColliders {
    pub has_torso: bool,
    pub torso_a: Vec3,
    pub torso_b: Vec3,
    pub has_head: bool,
    pub head_c: Vec3,
    pub has_lu: bool,
    pub lua: Vec3,
    pub lla: Vec3,
    pub has_lh: bool,
    pub lha: Vec3,
    pub has_ru: bool,
    pub rua: Vec3,
    pub rla: Vec3,
    pub has_rh: bool,
    pub rha: Vec3,
    pub has_ll: bool,
    pub lla_leg: Vec3,
    pub llb_leg: Vec3,
    pub has_rl: bool,
    pub rla_leg: Vec3,
    pub rlb_leg: Vec3,
    pub has_pelvis: bool,
    pub hips_p: Vec3,
    pub spine_p: Vec3,
    pub check_keytar: bool,
    pub kt_bx: Vec3,
    pub kt_by: Vec3,
    pub kt_bz: Vec3,
    pub kt_orig: Vec3,
    pub kt_body_c: Vec3,
    pub kt_body_h: Vec3,
    pub kt_neck_c: Vec3,
    pub kt_neck_h: Vec3,
}

impl Default for FrameColliders {
    fn default() -> Self {
        Self {
            has_torso: false,
            torso_a: Vec3::ZERO,
            torso_b: Vec3::ZERO,
            has_head: false,
            head_c: Vec3::ZERO,
            has_lu: false,
            lua: Vec3::ZERO,
            lla: Vec3::ZERO,
            has_lh: false,
            lha: Vec3::ZERO,
            has_ru: false,
            rua: Vec3::ZERO,
            rla: Vec3::ZERO,
            has_rh: false,
            rha: Vec3::ZERO,
            has_ll: false,
            lla_leg: Vec3::ZERO,
            llb_leg: Vec3::ZERO,
            has_rl: false,
            rla_leg: Vec3::ZERO,
            rlb_leg: Vec3::ZERO,
            has_pelvis: false,
            hips_p: Vec3::ZERO,
            spine_p: Vec3::ZERO,
            check_keytar: false,
            kt_bx: Vec3::new(1.0, 0.0, 0.0),
            kt_by: Vec3::new(0.0, 1.0, 0.0),
            kt_bz: Vec3::new(0.0, 0.0, 1.0),
            kt_orig: Vec3::ZERO,
            kt_body_c: Vec3::ZERO,
            kt_body_h: Vec3::ZERO,
            kt_neck_c: Vec3::ZERO,
            kt_neck_h: Vec3::ZERO,
        }
    }
}

impl FrameColliders {
    #[inline]
    pub fn lerp(&self, other: &Self, t: f32) -> Self {
        let mut out = *other;
        if self.has_torso && other.has_torso {
            out.torso_a = self.torso_a.lerp(other.torso_a, t);
            out.torso_b = self.torso_b.lerp(other.torso_b, t);
        }
        if self.has_head && other.has_head {
            out.head_c = self.head_c.lerp(other.head_c, t);
        }
        if self.has_lu && other.has_lu {
            out.lua = self.lua.lerp(other.lua, t);
            out.lla = self.lla.lerp(other.lla, t);
        }
        if self.has_lh && other.has_lh {
            out.lha = self.lha.lerp(other.lha, t);
        }
        if self.has_ru && other.has_ru {
            out.rua = self.rua.lerp(other.rua, t);
            out.rla = self.rla.lerp(other.rla, t);
        }
        if self.has_rh && other.has_rh {
            out.rha = self.rha.lerp(other.rha, t);
        }
        if self.has_ll && other.has_ll {
            out.lla_leg = self.lla_leg.lerp(other.lla_leg, t);
            out.llb_leg = self.llb_leg.lerp(other.llb_leg, t);
        }
        if self.has_rl && other.has_rl {
            out.rla_leg = self.rla_leg.lerp(other.rla_leg, t);
            out.rlb_leg = self.rlb_leg.lerp(other.rlb_leg, t);
        }
        if self.has_pelvis && other.has_pelvis {
            out.hips_p = self.hips_p.lerp(other.hips_p, t);
            out.spine_p = self.spine_p.lerp(other.spine_p, t);
        }
        if self.check_keytar && other.check_keytar {
            out.kt_bx = self.kt_bx.lerp(other.kt_bx, t).normalized_or(other.kt_bx);
            out.kt_by = self.kt_by.lerp(other.kt_by, t).normalized_or(other.kt_by);
            out.kt_bz = self.kt_bz.lerp(other.kt_bz, t).normalized_or(other.kt_bz);
            out.kt_orig = self.kt_orig.lerp(other.kt_orig, t);
        }
        out
    }

    #[inline(always)]
    pub fn kt_to_local(&self, p: Vec3) -> Vec3 {
        let d = p.sub(self.kt_orig);
        Vec3::new(d.dot(self.kt_bx), d.dot(self.kt_by), d.dot(self.kt_bz))
    }

    #[inline(always)]
    pub fn kt_to_world(&self, p_sp: Vec3) -> Vec3 {
        self.kt_orig
            .add(self.kt_bx.mul(p_sp.x))
            .add(self.kt_by.mul(p_sp.y))
            .add(self.kt_bz.mul(p_sp.z))
    }
}

// Precomputed -11 degree Z-tilt rotation for keytar OBB
const COS_M11: f32 = 0.9816272;
const SIN_M11: f32 = -0.1908090;

#[inline(always)]
fn r_tilt_t(v: Vec3) -> Vec3 {
    // Basis(BACK, -11 deg).transposed() * v
    Vec3::new(COS_M11 * v.x + SIN_M11 * v.y, -SIN_M11 * v.x + COS_M11 * v.y, v.z)
}

#[inline(always)]
fn r_tilt(v: Vec3) -> Vec3 {
    Vec3::new(COS_M11 * v.x - SIN_M11 * v.y, SIN_M11 * v.x + COS_M11 * v.y, v.z)
}

#[inline(always)]
fn closest_point_on_segment(pt: Vec3, a: Vec3, b: Vec3) -> Vec3 {
    let ab = b.sub(a);
    let ab2 = ab.length_squared();
    if ab2 < 1e-8 {
        return a;
    }
    let t = (pt.sub(a).dot(ab) / ab2).clamp(0.0, 1.0);
    a.add(ab.mul(t))
}

#[inline(always)]
fn push_capsule(pt: Vec3, a: Vec3, b: Vec3, radius: f32) -> (Vec3, bool) {
    let cp = closest_point_on_segment(pt, a, b);
    let d = pt.sub(cp);
    let dist2 = d.length_squared();
    if dist2 < radius * radius {
        let dist = dist2.sqrt();
        if dist < 1e-5 {
            return (cp.add(Vec3::new(0.0, radius, 0.0)), true);
        }
        return (cp.add(d.mul(radius / dist)), true);
    }
    (pt, false)
}

#[inline(always)]
fn push_sphere(pt: Vec3, c: Vec3, radius: f32) -> (Vec3, bool) {
    let d = pt.sub(c);
    let dist2 = d.length_squared();
    if dist2 < radius * radius {
        let dist = dist2.sqrt();
        if dist < 1e-5 {
            return (c.add(Vec3::new(0.0, radius, 0.0)), true);
        }
        return (c.add(d.mul(radius / dist)), true);
    }
    (pt, false)
}

#[inline]
fn push_obb_arm_consistent(
    pt_sp: Vec3,
    center_k: Vec3,
    half_k: Vec3,
    arm_k: Vec3,
    arm_side: i32,
) -> (Vec3, bool) {
    let mut p_k = r_tilt_t(pt_sp);
    let d = p_k.sub(center_k);
    if d.x.abs() >= half_k.x || d.y.abs() >= half_k.y || d.z.abs() >= half_k.z {
        return (pt_sp, false);
    }

    let ad = arm_k.sub(center_k);

    let use_y_pos = ad.y >= -0.03;
    let py_legal = if use_y_pos { half_k.y - d.y } else { half_k.y + d.y };
    let py_cost = py_legal * if use_y_pos && ad.y > half_k.y * 0.60 { 0.70 } else { 1.0 };

    let use_z_pos = if ad.z > 0.015 {
        true
    } else if ad.z < -0.015 {
        false
    } else {
        ad.y < -0.02
    };
    let pz_legal = if use_z_pos { half_k.z - d.z } else { half_k.z + d.z };

    let mut px_legal = 1e9_f32;
    let use_x_pos = arm_side == 1;
    if use_x_pos && ad.x > 0.0 {
        px_legal = half_k.x - d.x;
    } else if !use_x_pos && ad.x < 0.0 {
        px_legal = half_k.x + d.x;
    }

    if pz_legal <= py_cost && pz_legal <= px_legal {
        p_k.z = center_k.z + if use_z_pos { half_k.z } else { -half_k.z };
    } else if py_cost <= px_legal {
        p_k.y = center_k.y + if use_y_pos { half_k.y } else { -half_k.y };
    } else {
        p_k.x = center_k.x + if use_x_pos { half_k.x } else { -half_k.x };
    }

    (r_tilt(p_k), true)
}

#[inline(always)]
fn capsule_pen(pt: Vec3, a: Vec3, b: Vec3, radius: f32) -> f32 {
    let cp = closest_point_on_segment(pt, a, b);
    (radius - pt.distance_to(cp)).max(0.0)
}

#[inline(always)]
fn obb_pen(pt_sp: Vec3, center_k: Vec3, half_k: Vec3) -> f32 {
    let p_k = r_tilt_t(pt_sp);
    let d = p_k.sub(center_k);
    if d.x.abs() >= half_k.x || d.y.abs() >= half_k.y || d.z.abs() >= half_k.z {
        return 0.0;
    }
    let px = half_k.x - d.x.abs();
    let py = half_k.y - d.y.abs();
    let pz = half_k.z - d.z.abs();
    px.min(py.min(pz))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ClothZone {
    Sleeves,
    Skirt,
}

const HASH_BUCKETS: usize = 4096;

pub struct ClothSim {
    pub zone: ClothZone,
    pub n_part: usize,
    pub rest_pos: Vec<Vec3>,
    pub pos: Vec<Vec3>,
    pub prev_pos: Vec<Vec3>,
    pub skin_pos: Vec<Vec3>,
    pub prev_skin_pos: Vec<Vec3>,
    pub normals: Vec<Vec3>,
    pub pin: Vec<f32>,
    pub inv_mass: Vec<f32>,
    pub max_tether: Vec<f32>,
    pub arm_side: Vec<i32>,

    pub part_bones: Vec<[u32; 4]>,
    pub part_weights: Vec<[f32; 4]>,

    pub edges: Vec<(u32, u32, f32)>,
    pub bends: Vec<(u32, u32, f32)>,
    pub norm_tris: Vec<[u32; 3]>,
    pub all_tris: Vec<[u32; 3]>,

    pub surf_v2p: Vec<Vec<u32>>,
    pub out_vs: Vec<Vec<Vec3>>,
    pub out_ns: Vec<Vec<Vec3>>,

    skip_self_pairs: HashSet<u64>,
    lambda_stretch: Vec<f32>,
    lambda_bend: Vec<f32>,
    skin_sub: Vec<Vec3>,
    buckets: Vec<u32>,
    next_in_bucket: Vec<u32>,

    prev_coll: FrameColliders,
    has_prev_coll: bool,
}

#[inline(always)]
fn pair_key(a: u32, b: u32) -> u64 {
    let lo = a.min(b) as u64;
    let hi = a.max(b) as u64;
    (lo << 32) | hi
}

impl ClothSim {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        zone: ClothZone,
        rest_pos: Vec<Vec3>,
        pin: Vec<f32>,
        max_tether: Vec<f32>,
        arm_side: Vec<i32>,
        part_bones: Vec<[u32; 4]>,
        part_weights: Vec<[f32; 4]>,
        edges: Vec<(u32, u32, f32)>,
        bends: Vec<(u32, u32, f32)>,
        norm_tris: Vec<[u32; 3]>,
        all_tris: Vec<[u32; 3]>,
        surf_v2p: Vec<Vec<u32>>,
    ) -> Self {
        let n_part = rest_pos.len();
        let inv_mass: Vec<f32> = pin.iter().map(|&p| if p >= 0.999 { 0.0 } else { (1.0 - p).max(0.0) }).collect();

        // Precompute 1-ring + 2-ring adjacency pairs to skip in self-collision
        let mut adj: Vec<Vec<u32>> = vec![Vec::new(); n_part];
        let mut skip_self_pairs = HashSet::with_capacity(edges.len() * 4);
        for &(a, b, _) in &edges {
            adj[a as usize].push(b);
            adj[b as usize].push(a);
            skip_self_pairs.insert(pair_key(a, b));
        }
        for &(a, b, _) in &bends {
            skip_self_pairs.insert(pair_key(a, b));
        }
        for (i, nbrs) in adj.iter().enumerate() {
            let iu = i as u32;
            for &n1 in nbrs {
                for &n2 in &adj[n1 as usize] {
                    if n2 != iu {
                        skip_self_pairs.insert(pair_key(iu, n2));
                    }
                }
            }
        }

        let out_vs = surf_v2p.iter().map(|v| vec![Vec3::ZERO; v.len()]).collect();
        let out_ns = surf_v2p.iter().map(|v| vec![Vec3::ZERO; v.len()]).collect();

        Self {
            zone,
            n_part,
            pos: rest_pos.clone(),
            prev_pos: rest_pos.clone(),
            skin_pos: rest_pos.clone(),
            prev_skin_pos: rest_pos.clone(),
            rest_pos,
            normals: vec![Vec3::ZERO; n_part],
            pin,
            inv_mass,
            max_tether,
            arm_side,
            part_bones,
            part_weights,
            lambda_stretch: vec![0.0; edges.len()],
            lambda_bend: vec![0.0; bends.len()],
            edges,
            bends,
            norm_tris,
            all_tris,
            surf_v2p,
            out_vs,
            out_ns,
            skip_self_pairs,
            skin_sub: vec![Vec3::ZERO; n_part],
            buckets: vec![u32::MAX; HASH_BUCKETS],
            next_in_bucket: vec![u32::MAX; n_part],
            prev_coll: FrameColliders::default(),
            has_prev_coll: false,
        }
    }

    fn eval_skin_positions(&mut self, bone_mats: &[Mat3x4]) {
        for p in 0..self.n_part {
            let rp = self.rest_pos[p];
            let bs = self.part_bones[p];
            let ws = self.part_weights[p];
            let mut acc = Vec3::ZERO;
            let mut wsum = 0.0_f32;
            for k in 0..4 {
                let w = ws[k];
                if w > 0.0001 {
                    let b = bs[k] as usize;
                    if b < bone_mats.len() {
                        acc = acc.add(bone_mats[b].transform_point(rp).mul(w));
                        wsum += w;
                    }
                }
            }
            self.skin_pos[p] = if wsum > 0.001 { acc } else { rp };
        }
    }

    #[inline]
    fn resolve_arm_vertex(
        pt_in: Vec3,
        side: i32,
        coll: &FrameColliders,
    ) -> (Vec3, bool) {
        let mut pt = pt_in;
        let mut hit = false;
        if side == -1 {
            if (coll.has_ru || coll.has_rh) && pt.sub(coll.rla).length_squared() < 0.34 * 0.34 {
                if coll.has_ru {
                    let (p2, h) = push_capsule(pt, coll.rua, coll.rla, 0.040);
                    pt = p2;
                    hit |= h;
                }
                if coll.has_rh {
                    let (p2, h) = push_capsule(pt, coll.rla, coll.rha, 0.038);
                    pt = p2;
                    hit |= h;
                }
            }
            if coll.has_lu {
                let (p2, h) = push_capsule(pt, coll.lua, coll.lla, 0.052);
                pt = p2;
                hit |= h;
            }
            if coll.has_lh {
                let (p2, h) = push_capsule(pt, coll.lla, coll.lha, 0.050);
                pt = p2;
                hit |= h;
            }
            if coll.has_lu {
                let (p2, h) = push_sphere(pt, coll.lla, 0.054);
                pt = p2;
                hit |= h;
            }
            if coll.has_lh {
                let (p2, h) = push_sphere(pt, coll.lha, 0.044);
                pt = p2;
                hit |= h;
            }
        } else {
            if (coll.has_lu || coll.has_lh) && pt.sub(coll.lla).length_squared() < 0.34 * 0.34 {
                if coll.has_lu {
                    let (p2, h) = push_capsule(pt, coll.lua, coll.lla, 0.040);
                    pt = p2;
                    hit |= h;
                }
                if coll.has_lh {
                    let (p2, h) = push_capsule(pt, coll.lla, coll.lha, 0.038);
                    pt = p2;
                    hit |= h;
                }
            }
            if coll.has_ru {
                let (p2, h) = push_capsule(pt, coll.rua, coll.rla, 0.052);
                pt = p2;
                hit |= h;
            }
            if coll.has_rh {
                let (p2, h) = push_capsule(pt, coll.rla, coll.rha, 0.050);
                pt = p2;
                hit |= h;
            }
            if coll.has_ru {
                let (p2, h) = push_sphere(pt, coll.rla, 0.054);
                pt = p2;
                hit |= h;
            }
            if coll.has_rh {
                let (p2, h) = push_sphere(pt, coll.rha, 0.044);
                pt = p2;
                hit |= h;
            }
        }
        (pt, hit)
    }

    #[inline]
    fn resolve_sleeve_obstacles_vertex(
        pt_in: Vec3,
        side: i32,
        coll: &FrameColliders,
        l_arm_k: Vec3,
        r_arm_k: Vec3,
    ) -> (Vec3, bool) {
        let mut pt = pt_in;
        let mut hit = false;
        if coll.has_torso {
            let (p2, h) = push_capsule(pt, coll.torso_a, coll.torso_b, 0.082);
            pt = p2;
            hit |= h;
        }
        if coll.has_head && pt.y > coll.head_c.y - 0.14 {
            let (p2, h) = push_sphere(pt, coll.head_c, 0.125);
            pt = p2;
            hit |= h;
        }
        if coll.has_ll && pt.y < coll.lla_leg.y + 0.08 {
            let (p2, h) = push_capsule(pt, coll.lla_leg, coll.llb_leg, 0.074);
            pt = p2;
            hit |= h;
        }
        if coll.has_rl && pt.y < coll.rla_leg.y + 0.08 {
            let (p2, h) = push_capsule(pt, coll.rla_leg, coll.rlb_leg, 0.074);
            pt = p2;
            hit |= h;
        }
        let (p_arm, h_arm) = Self::resolve_arm_vertex(pt, side, coll);
        pt = p_arm;
        hit |= h_arm;
        if coll.check_keytar {
            let arm_k = if side == -1 { l_arm_k } else { r_arm_k };
            let p_sp = coll.kt_to_local(pt);
            let (mut p_out, h1) = push_obb_arm_consistent(p_sp, coll.kt_body_c, coll.kt_body_h, arm_k, side);
            let (p_out2, h2) = push_obb_arm_consistent(p_out, coll.kt_neck_c, coll.kt_neck_h, arm_k, side);
            p_out = p_out2;
            if h1 || h2 {
                pt = coll.kt_to_world(p_out);
                hit = true;
            }
        }
        (pt, hit)
    }

    #[inline]
    fn resolve_skirt_vertex(pt_in: Vec3, coll: &FrameColliders) -> (Vec3, bool) {
        let mut pt = pt_in;
        let mut hit = false;
        if coll.has_pelvis {
            let (p2, h) = push_capsule(pt, coll.hips_p, coll.spine_p, 0.104);
            pt = p2;
            hit |= h;
        }
        if coll.has_ll {
            let (p2, h1) = push_sphere(pt, coll.lla_leg, 0.078);
            let (p3, h2) = push_capsule(p2, coll.lla_leg, coll.llb_leg, 0.074);
            pt = p3;
            hit |= h1 || h2;
        }
        if coll.has_rl {
            let (p2, h1) = push_sphere(pt, coll.rla_leg, 0.078);
            let (p3, h2) = push_capsule(p2, coll.rla_leg, coll.rlb_leg, 0.074);
            pt = p3;
            hit |= h1 || h2;
        }
        (pt, hit)
    }

    fn resolve_edge_and_tri_collisions(
        &mut self,
        coll: &FrameColliders,
        l_arm_k: Vec3,
        r_arm_k: Vec3,
        do_tris: bool,
    ) {
        if self.zone != ClothZone::Sleeves {
            return;
        }
        // Edge midpoints vs own arm & keytar OBB
        for ei in 0..self.edges.len() {
            let (a, b, _) = self.edges[ei];
            let ia = a as usize;
            let ib = b as usize;
            let wa = self.inv_mass[ia];
            let wb = self.inv_mass[ib];
            let wsum = wa + wb;
            if wsum < 1e-6 {
                continue;
            }
            let mid0 = self.pos[ia].add(self.pos[ib]).mul(0.5);
            let mut mid = mid0;
            let side = self.arm_side[ia];
            if side == -1 {
                if coll.has_lu {
                    mid = push_capsule(mid, coll.lua, coll.lla, 0.050).0;
                }
                if coll.has_lh {
                    mid = push_capsule(mid, coll.lla, coll.lha, 0.048).0;
                }
            } else {
                if coll.has_ru {
                    mid = push_capsule(mid, coll.rua, coll.rla, 0.050).0;
                }
                if coll.has_rh {
                    mid = push_capsule(mid, coll.rla, coll.rha, 0.048).0;
                }
            }
            if coll.check_keytar {
                let arm_k = if side == -1 { l_arm_k } else { r_arm_k };
                let p_sp = coll.kt_to_local(mid);
                let (mut p_out, h1) = push_obb_arm_consistent(p_sp, coll.kt_body_c, coll.kt_body_h, arm_k, side);
                let (p_out2, h2) = push_obb_arm_consistent(p_out, coll.kt_neck_c, coll.kt_neck_h, arm_k, side);
                p_out = p_out2;
                if h1 || h2 {
                    mid = coll.kt_to_world(p_out);
                }
            }
            let corr = mid.sub(mid0);
            if corr.length_squared() > 1e-12 {
                let fa = corr.mul((2.0 * wa) / wsum);
                let fb = corr.mul((2.0 * wb) / wsum);
                if wa > 0.0 {
                    self.pos[ia] = self.pos[ia].add(fa);
                }
                if wb > 0.0 {
                    self.pos[ib] = self.pos[ib].add(fb);
                }
            }
        }

        if do_tris && coll.check_keytar {
            for ti in 0..self.all_tris.len() {
                let tri = self.all_tris[ti];
                let i0 = tri[0] as usize;
                let i1 = tri[1] as usize;
                let i2 = tri[2] as usize;
                let w0 = self.inv_mass[i0];
                let w1 = self.inv_mass[i1];
                let w2 = self.inv_mass[i2];
                let wsum = w0 + w1 + w2;
                if wsum < 1e-6 {
                    continue;
                }
                let cent0 = self.pos[i0].add(self.pos[i1]).add(self.pos[i2]).mul(1.0 / 3.0);
                let side = self.arm_side[i0];
                let arm_k = if side == -1 { l_arm_k } else { r_arm_k };
                let p_sp = coll.kt_to_local(cent0);
                let (mut p_out, h1) = push_obb_arm_consistent(p_sp, coll.kt_body_c, coll.kt_body_h, arm_k, side);
                let (p_out2, h2) = push_obb_arm_consistent(p_out, coll.kt_neck_c, coll.kt_neck_h, arm_k, side);
                p_out = p_out2;
                if h1 || h2 {
                    let cent = coll.kt_to_world(p_out);
                    let corr = cent.sub(cent0);
                    let scale = 3.0 / wsum;
                    if w0 > 0.0 {
                        self.pos[i0] = self.pos[i0].add(corr.mul(w0 * scale));
                    }
                    if w1 > 0.0 {
                        self.pos[i1] = self.pos[i1].add(corr.mul(w1 * scale));
                    }
                    if w2 > 0.0 {
                        self.pos[i2] = self.pos[i2].add(corr.mul(w2 * scale));
                    }
                }
            }
        }
    }

    fn resolve_self_collision(&mut self) {
        let cell = 0.014_f32;
        let inv_cell = cell.recip();
        let thickness = 0.008_f32;
        let thick2 = thickness * thickness;
        let stiff = 0.45_f32;

        self.buckets.fill(u32::MAX);
        for p in 0..self.n_part {
            let pt = self.pos[p];
            let gx = (pt.x * inv_cell).floor() as i32;
            let gy = (pt.y * inv_cell).floor() as i32;
            let gz = (pt.z * inv_cell).floor() as i32;
            let h = ((gx.wrapping_mul(73856093))
                ^ (gy.wrapping_mul(19349663))
                ^ (gz.wrapping_mul(83492791))) as usize
                & (HASH_BUCKETS - 1);
            self.next_in_bucket[p] = self.buckets[h];
            self.buckets[h] = p as u32;
        }

        for p in 0..self.n_part {
            if self.inv_mass[p] <= 0.0 {
                continue;
            }
            let pt = self.pos[p];
            let gx = (pt.x * inv_cell).floor() as i32;
            let gy = (pt.y * inv_cell).floor() as i32;
            let gz = (pt.z * inv_cell).floor() as i32;
            let pu = p as u32;

            for dx in -1..=1 {
                for dy in -1..=1 {
                    for dz in -1..=1 {
                        let h = (((gx + dx).wrapping_mul(73856093))
                            ^ ((gy + dy).wrapping_mul(19349663))
                            ^ ((gz + dz).wrapping_mul(83492791))) as usize
                            & (HASH_BUCKETS - 1);
                        let mut q_idx = self.buckets[h];
                        while q_idx != u32::MAX {
                            if q_idx > pu && !self.skip_self_pairs.contains(&pair_key(pu, q_idx)) {
                                let qu = q_idx as usize;
                                let wp = self.inv_mass[p];
                                let wq = self.inv_mass[qu];
                                let wsum = wp + wq;
                                if wsum > 1e-6 {
                                    let d = self.pos[p].sub(self.pos[qu]);
                                    let dist2 = d.length_squared();
                                    if dist2 < thick2 && dist2 > 1e-12 {
                                        let dist = dist2.sqrt();
                                        let corr = d.mul(((thickness - dist) / dist) * stiff / wsum);
                                        self.pos[p] = self.pos[p].add(corr.mul(wp));
                                        if wq > 0.0 {
                                            self.pos[qu] = self.pos[qu].sub(corr.mul(wq));
                                        }
                                    }
                                }
                            }
                            q_idx = self.next_in_bucket[q_idx as usize];
                        }
                    }
                }
            }
        }
    }

    pub fn step(
        &mut self,
        delta: f32,
        g_skel: Vec3,
        bone_mats: &[Mat3x4],
        coll: &FrameColliders,
        reset_pose: bool,
        upload_mesh: bool,
        n_substeps_override: Option<usize>,
    ) {
        if self.n_part == 0 {
            return;
        }
        self.eval_skin_positions(bone_mats);

        if reset_pose || !self.has_prev_coll {
            self.pos.copy_from_slice(&self.skin_pos);
            self.prev_pos.copy_from_slice(&self.skin_pos);
            self.prev_skin_pos.copy_from_slice(&self.skin_pos);
            self.prev_coll = *coll;
            self.has_prev_coll = true;
        }

        let n_sub = n_substeps_override.unwrap_or(match self.zone {
            ClothZone::Sleeves => 10,
            ClothZone::Skirt => 8,
        });
        let dt_sub = delta.clamp(0.001, 0.033) / (n_sub as f32);
        let dt2 = dt_sub * dt_sub;
        let g_step = g_skel.mul(dt2);
        let damping = 0.985_f32;
        let carry_frac = 0.72_f32;
        let alpha_stretch = 2e-6_f32 / dt2;
        let alpha_bend = (if self.zone == ClothZone::Sleeves { 4e-4_f32 } else { 2e-4_f32 }) / dt2;
        let friction_keep = 0.78_f32; // mu ~ 0.22

        for sub in 0..n_sub {
            let alpha = ((sub + 1) as f32) / (n_sub as f32);
            let prev_alpha = (sub as f32) / (n_sub as f32);
            let coll_sub = self.prev_coll.lerp(coll, alpha);

            let mut l_arm_k = Vec3::ZERO;
            let mut r_arm_k = Vec3::ZERO;
            if coll_sub.check_keytar {
                let l_ref = if coll_sub.has_lh { coll_sub.lla.lerp(coll_sub.lha, 0.45) } else { coll_sub.lla };
                let r_ref = if coll_sub.has_rh { coll_sub.rla.lerp(coll_sub.rha, 0.45) } else { coll_sub.rla };
                l_arm_k = r_tilt_t(coll_sub.kt_to_local(l_ref));
                r_arm_k = r_tilt_t(coll_sub.kt_to_local(r_ref));
            }

            // Integrate + swept skinning carry
            for p in 0..self.n_part {
                let pin = self.pin[p];
                let sp = self.prev_skin_pos[p].lerp(self.skin_pos[p], alpha);
                self.skin_sub[p] = sp;
                if pin >= 0.999 {
                    self.prev_pos[p] = sp;
                    self.pos[p] = sp;
                } else {
                    let sp_prev = self.prev_skin_pos[p].lerp(self.skin_pos[p], prev_alpha);
                    let mut d_skin = sp.sub(sp_prev);
                    if d_skin.length_squared() > 0.06 * 0.06 {
                        d_skin = d_skin.normalized_or(Vec3::ZERO).mul(0.06);
                    }
                    let cur = self.pos[p].add(d_skin.mul(carry_frac));
                    let vel = self.pos[p].sub(self.prev_pos[p]).mul(damping);
                    self.prev_pos[p] = cur;
                    let nxt = cur.add(vel).add(g_step);
                    let blend = 0.003 * (1.0 - pin) + pin * 0.85;
                    self.pos[p] = nxt.lerp(sp, blend);
                }
            }

            // Aerodynamic normal drag on every 2nd substep
            if sub % 2 == 0 {
                let k_drag = 0.012_f32;
                for ti in 0..self.all_tris.len() {
                    let [i0, i1, i2] = self.all_tris[ti];
                    let p0 = self.pos[i0 as usize];
                    let p1 = self.pos[i1 as usize];
                    let p2 = self.pos[i2 as usize];
                    let n = p1.sub(p0).cross(p2.sub(p0)).normalized_or(Vec3::ZERO);
                    let v0 = self.pos[i0 as usize].sub(self.prev_pos[i0 as usize]);
                    let v1 = self.pos[i1 as usize].sub(self.prev_pos[i1 as usize]);
                    let v2 = self.pos[i2 as usize].sub(self.prev_pos[i2 as usize]);
                    let v_avg = v0.add(v1).add(v2).mul(1.0 / 3.0);
                    let vn = v_avg.dot(n);
                    let drag = n.mul(-vn * k_drag);
                    if self.inv_mass[i0 as usize] > 0.0 {
                        self.pos[i0 as usize] = self.pos[i0 as usize].add(drag.mul(self.inv_mass[i0 as usize]));
                    }
                    if self.inv_mass[i1 as usize] > 0.0 {
                        self.pos[i1 as usize] = self.pos[i1 as usize].add(drag.mul(self.inv_mass[i1 as usize]));
                    }
                    if self.inv_mass[i2 as usize] > 0.0 {
                        self.pos[i2 as usize] = self.pos[i2 as usize].add(drag.mul(self.inv_mass[i2 as usize]));
                    }
                }
            }

            // XPBD Stretch (2 GS passes)
            self.lambda_stretch.fill(0.0);
            for _gs in 0..2 {
                for ei in 0..self.edges.len() {
                    let (a, b, rest_l) = self.edges[ei];
                    let ia = a as usize;
                    let ib = b as usize;
                    let wa = self.inv_mass[ia];
                    let wb = self.inv_mass[ib];
                    let wsum = wa + wb;
                    if wsum < 1e-6 {
                        continue;
                    }
                    let d = self.pos[ib].sub(self.pos[ia]);
                    let dist = d.length();
                    if dist < 1e-6 {
                        continue;
                    }
                    let c = dist - rest_l;
                    let dl = (-c - alpha_stretch * self.lambda_stretch[ei]) / (wsum + alpha_stretch);
                    self.lambda_stretch[ei] += dl;
                    let corr = d.mul(dl / dist);
                    if wa > 0.0 {
                        self.pos[ia] = self.pos[ia].sub(corr.mul(wa));
                    }
                    if wb > 0.0 {
                        self.pos[ib] = self.pos[ib].add(corr.mul(wb));
                    }
                }
            }

            // XPBD Bend (1 GS pass)
            self.lambda_bend.fill(0.0);
            for bi in 0..self.bends.len() {
                let (a, b, rest_l) = self.bends[bi];
                let ia = a as usize;
                let ib = b as usize;
                let wa = self.inv_mass[ia];
                let wb = self.inv_mass[ib];
                let wsum = wa + wb;
                if wsum < 1e-6 {
                    continue;
                }
                let d = self.pos[ib].sub(self.pos[ia]);
                let dist = d.length();
                if dist < 1e-6 {
                    continue;
                }
                let c = dist - rest_l;
                let dl = (-c - alpha_bend * self.lambda_bend[bi]) / (wsum + alpha_bend);
                self.lambda_bend[bi] += dl;
                let corr = d.mul(dl / dist);
                if wa > 0.0 {
                    self.pos[ia] = self.pos[ia].sub(corr.mul(wa));
                }
                if wb > 0.0 {
                    self.pos[ib] = self.pos[ib].add(corr.mul(wb));
                }
            }

            // Spatial-hash self-collision (sleeves, odd substeps)
            if self.zone == ClothZone::Sleeves && sub % 2 == 1 {
                self.resolve_self_collision();
            }

            // Tether cap + vertex obstacle collision + tangential friction
            for p in 0..self.n_part {
                if self.pin[p] >= 0.999 {
                    continue;
                }
                let mut pt = self.pos[p];
                let sp = self.skin_sub[p];
                let diff = pt.sub(sp);
                let max_d = self.max_tether[p];
                if diff.length_squared() > max_d * max_d {
                    pt = sp.add(diff.normalized_or(Vec3::ZERO).mul(max_d));
                }

                let (pt_proj, hit) = match self.zone {
                    ClothZone::Sleeves => Self::resolve_sleeve_obstacles_vertex(
                        pt,
                        self.arm_side[p],
                        &coll_sub,
                        l_arm_k,
                        r_arm_k,
                    ),
                    ClothZone::Skirt => Self::resolve_skirt_vertex(pt, &coll_sub),
                };

                if hit {
                    let n = pt_proj.sub(pt).normalized_or(Vec3::UP);
                    let disp = pt_proj.sub(self.prev_pos[p]);
                    let vn = disp.dot(n);
                    let vt = disp.sub(n.mul(vn));
                    self.prev_pos[p] = pt_proj.sub(n.mul(vn)).sub(vt.mul(friction_keep));
                    pt = pt_proj;
                }
                self.pos[p] = pt;
            }

            self.resolve_edge_and_tri_collisions(&coll_sub, l_arm_k, r_arm_k, sub >= n_sub - 2);
        }

        // Final post-substep clearance pass at target colliders
        let mut l_arm_k = Vec3::ZERO;
        let mut r_arm_k = Vec3::ZERO;
        if coll.check_keytar {
            let l_ref = if coll.has_lh { coll.lla.lerp(coll.lha, 0.45) } else { coll.lla };
            let r_ref = if coll.has_rh { coll.rla.lerp(coll.rha, 0.45) } else { coll.rla };
            l_arm_k = r_tilt_t(coll.kt_to_local(l_ref));
            r_arm_k = r_tilt_t(coll.kt_to_local(r_ref));
        }

        for p in 0..self.n_part {
            if self.pin[p] >= 0.999 {
                continue;
            }
            let (pt_proj, _) = match self.zone {
                ClothZone::Sleeves => Self::resolve_sleeve_obstacles_vertex(
                    self.pos[p],
                    self.arm_side[p],
                    coll,
                    l_arm_k,
                    r_arm_k,
                ),
                ClothZone::Skirt => Self::resolve_skirt_vertex(self.pos[p], coll),
            };
            self.pos[p] = pt_proj;
        }
        self.resolve_edge_and_tri_collisions(coll, l_arm_k, r_arm_k, true);

        self.prev_skin_pos.copy_from_slice(&self.skin_pos);
        self.prev_coll = *coll;

        if upload_mesh {
            self.update_normals_and_scatter();
        }
    }

    pub fn update_normals_and_scatter(&mut self) {
        self.normals.fill(Vec3::ZERO);
        for ti in 0..self.norm_tris.len() {
            let [p0, p1, p2] = self.norm_tris[ti];
            let a = p0 as usize;
            let b = p1 as usize;
            let c = p2 as usize;
            let e1 = self.pos[b].sub(self.pos[a]);
            let e2 = self.pos[c].sub(self.pos[a]);
            let fn_v = e2.cross(e1);
            self.normals[a] = self.normals[a].add(fn_v);
            self.normals[b] = self.normals[b].add(fn_v);
            self.normals[c] = self.normals[c].add(fn_v);
        }
        for p in 0..self.n_part {
            self.normals[p] = self.normals[p].normalized_or(Vec3::UP);
        }
        for si in 0..self.surf_v2p.len() {
            let v2p = &self.surf_v2p[si];
            let ov = &mut self.out_vs[si];
            let on = &mut self.out_ns[si];
            let off = if self.zone == ClothZone::Sleeves {
                if si == 0 { 0.0010_f32 } else { -0.0010_f32 }
            } else {
                0.0_f32
            };
            for (vi, &p) in v2p.iter().enumerate() {
                let pu = p as usize;
                let n = self.normals[pu];
                ov[vi] = self.pos[pu].add(n.mul(off));
                on[vi] = n;
            }
        }
    }

    pub fn measure_max_penetration(&self, coll: &FrameColliders) -> [f32; 5] {
        let mut max_arm = 0.0_f32;
        let mut max_torso = 0.0_f32;
        let mut max_keytar = 0.0_f32;
        let mut max_leg = 0.0_f32;
        let mut max_edge_keytar = 0.0_f32;

        for p in 0..self.n_part {
            if self.pin[p] >= 0.999 {
                continue;
            }
            let pt = self.pos[p];
            match self.zone {
                ClothZone::Sleeves => {
                    let side = self.arm_side[p];
                    if side == -1 {
                        if (coll.has_ru || coll.has_rh) && pt.sub(coll.rla).length_squared() < 0.34 * 0.34 {
                            if coll.has_ru {
                                max_arm = max_arm.max(capsule_pen(pt, coll.rua, coll.rla, 0.040));
                            }
                            if coll.has_rh {
                                max_arm = max_arm.max(capsule_pen(pt, coll.rla, coll.rha, 0.038));
                            }
                        }
                        if coll.has_lu {
                            max_arm = max_arm.max(capsule_pen(pt, coll.lua, coll.lla, 0.052));
                            max_arm = max_arm.max((0.054 - pt.distance_to(coll.lla)).max(0.0));
                        }
                        if coll.has_lh {
                            max_arm = max_arm.max(capsule_pen(pt, coll.lla, coll.lha, 0.050));
                            max_arm = max_arm.max((0.044 - pt.distance_to(coll.lha)).max(0.0));
                        }
                    } else {
                        if (coll.has_lu || coll.has_lh) && pt.sub(coll.lla).length_squared() < 0.34 * 0.34 {
                            if coll.has_lu {
                                max_arm = max_arm.max(capsule_pen(pt, coll.lua, coll.lla, 0.040));
                            }
                            if coll.has_lh {
                                max_arm = max_arm.max(capsule_pen(pt, coll.lla, coll.lha, 0.038));
                            }
                        }
                        if coll.has_ru {
                            max_arm = max_arm.max(capsule_pen(pt, coll.rua, coll.rla, 0.052));
                            max_arm = max_arm.max((0.054 - pt.distance_to(coll.rla)).max(0.0));
                        }
                        if coll.has_rh {
                            max_arm = max_arm.max(capsule_pen(pt, coll.rla, coll.rha, 0.050));
                            max_arm = max_arm.max((0.044 - pt.distance_to(coll.rha)).max(0.0));
                        }
                    }
                    if coll.has_torso {
                        max_torso = max_torso.max(capsule_pen(pt, coll.torso_a, coll.torso_b, 0.082));
                    }
                    if coll.has_head && pt.y > coll.head_c.y - 0.14 {
                        max_torso = max_torso.max((0.125 - pt.distance_to(coll.head_c)).max(0.0));
                    }
                    if coll.has_ll && pt.y < coll.lla_leg.y + 0.08 {
                        max_torso = max_torso.max(capsule_pen(pt, coll.lla_leg, coll.llb_leg, 0.074));
                    }
                    if coll.has_rl && pt.y < coll.rla_leg.y + 0.08 {
                        max_torso = max_torso.max(capsule_pen(pt, coll.rla_leg, coll.rlb_leg, 0.074));
                    }
                    if coll.check_keytar {
                        let p_sp = coll.kt_to_local(pt);
                        max_keytar = max_keytar.max(obb_pen(p_sp, coll.kt_body_c, coll.kt_body_h));
                        max_keytar = max_keytar.max(obb_pen(p_sp, coll.kt_neck_c, coll.kt_neck_h));
                    }
                }
                ClothZone::Skirt => {
                    if coll.has_pelvis {
                        max_leg = max_leg.max(capsule_pen(pt, coll.hips_p, coll.spine_p, 0.104));
                    }
                    if coll.has_ll {
                        max_leg = max_leg.max((0.078 - pt.distance_to(coll.lla_leg)).max(0.0));
                        max_leg = max_leg.max(capsule_pen(pt, coll.lla_leg, coll.llb_leg, 0.074));
                    }
                    if coll.has_rl {
                        max_leg = max_leg.max((0.078 - pt.distance_to(coll.rla_leg)).max(0.0));
                        max_leg = max_leg.max(capsule_pen(pt, coll.rla_leg, coll.rlb_leg, 0.074));
                    }
                }
            }
        }

        if self.zone == ClothZone::Sleeves && coll.check_keytar {
            for ei in 0..self.edges.len() {
                let (a, b, _) = self.edges[ei];
                let ia = a as usize;
                let ib = b as usize;
                if self.pin[ia] >= 0.999 && self.pin[ib] >= 0.999 {
                    continue;
                }
                let mid = self.pos[ia].add(self.pos[ib]).mul(0.5);
                let p_sp = coll.kt_to_local(mid);
                max_edge_keytar = max_edge_keytar.max(obb_pen(p_sp, coll.kt_body_c, coll.kt_body_h));
                max_edge_keytar = max_edge_keytar.max(obb_pen(p_sp, coll.kt_neck_c, coll.kt_neck_h));
            }
        }

        [max_arm, max_torso, max_keytar, max_leg, max_edge_keytar]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn identity_mat() -> Mat3x4 {
        Mat3x4 {
            m: [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        }
    }

    fn make_strip(n: usize, len_step: f32, y0: f32, z0: f32, side: i32) -> ClothSim {
        let mut rest = Vec::new();
        let mut pin = Vec::new();
        let mut tether = Vec::new();
        let mut sides = Vec::new();
        let mut bones = Vec::new();
        let mut weights = Vec::new();
        let mut edges = Vec::new();
        let mut bends = Vec::new();
        for i in 0..n {
            rest.push(Vec3::new((i as f32) * len_step, y0, z0));
            pin.push(if i == 0 { 1.0 } else { 0.0 });
            tether.push(1.0);
            sides.push(side);
            bones.push([0, 0, 0, 0]);
            weights.push([1.0, 0.0, 0.0, 0.0]);
            if i + 1 < n {
                edges.push((i as u32, (i + 1) as u32, len_step));
            }
            if i + 2 < n {
                bends.push((i as u32, (i + 2) as u32, 2.0 * len_step));
            }
        }
        ClothSim::new(
            ClothZone::Sleeves,
            rest,
            pin,
            tether,
            sides,
            bones,
            weights,
            edges,
            bends,
            vec![],
            vec![],
            vec![],
        )
    }

    #[test]
    fn test_inextensible_stretch_convergence() {
        let mut sim = make_strip(6, 0.05, 1.0, 0.0, 1);
        let coll = FrameColliders::default();
        let mats = [identity_mat()];
        for _ in 0..60 {
            sim.step(1.0 / 60.0, Vec3::new(0.0, -9.8, 0.0), &mats, &coll, false, false, None);
        }
        for &(a, b, rest_l) in &sim.edges {
            let d = sim.pos[a as usize].distance_to(sim.pos[b as usize]);
            assert!((d - rest_l).abs() < 0.002, "edge stretched too far: {} vs {}", d, rest_l);
        }
    }

    #[test]
    fn test_swept_fast_arm_anti_tunneling() {
        let mut sim = make_strip(8, 0.04, 1.0, 0.0, 1);
        let mats = [identity_mat()];
        let mut coll = FrameColliders::default();
        coll.has_ru = true;
        coll.rua = Vec3::new(0.14, 1.25, 0.0);
        coll.rla = Vec3::new(0.14, 1.15, 0.0);
        sim.step(1.0 / 60.0, Vec3::new(0.0, -9.8, 0.0), &mats, &coll, true, false, None);

        // Sweep arm 0.25 m straight down through the cloth in a single frame
        coll.rua = Vec3::new(0.14, 0.90, 0.0);
        coll.rla = Vec3::new(0.14, 0.80, 0.0);
        sim.step(1.0 / 60.0, Vec3::new(0.0, -9.8, 0.0), &mats, &coll, false, false, None);
        let pen = sim.measure_max_penetration(&coll);
        assert!(pen[0] <= 0.001, "arm tunneling penetration {}", pen[0]);
    }

    #[test]
    fn test_arm_side_consistent_obb() {
        let center = Vec3::new(0.05, -0.015, -0.176);
        let half = Vec3::new(0.28, 0.12, 0.042);

        // Arm above keytar: even a particle below center.y must exit +Y (or -Z), never -Y!
        let arm_above = Vec3::new(0.05, 0.14, -0.176);
        let pt_low = r_tilt(Vec3::new(0.05, -0.10, -0.176));
        let (out_sp, hit) = push_obb_arm_consistent(pt_low, center, half, arm_above, 1);
        assert!(hit);
        let out_k = r_tilt_t(out_sp);
        assert!(out_k.y > center.y - half.y + 0.01, "split below -Y: {:?}", out_k);

        // Arm behind keytar (+Z): particle inside must exit +Z (never jump to -Z front)
        let arm_behind = Vec3::new(0.05, -0.015, -0.08);
        let pt_mid = r_tilt(Vec3::new(0.05, -0.015, -0.19));
        let (out_sp2, hit2) = push_obb_arm_consistent(pt_mid, center, half, arm_behind, 1);
        assert!(hit2);
        let out_k2 = r_tilt_t(out_sp2);
        assert!(out_k2.z >= center.z + half.z - 1e-4, "jumped to front -Z: {:?}", out_k2);
    }

    #[test]
    fn test_edge_midpoint_anti_chord_cutting() {
        // Long single edge spanning across the keytar OBB
        let rest = vec![Vec3::new(0.05, 0.12, -0.176), Vec3::new(0.05, -0.15, -0.176)];
        let mut sim = ClothSim::new(
            ClothZone::Sleeves,
            rest,
            vec![0.0, 0.0],
            vec![1.0, 1.0],
            vec![1, 1],
            vec![[0, 0, 0, 0]; 2],
            vec![[1.0, 0.0, 0.0, 0.0]; 2],
            vec![(0, 1, 0.27)],
            vec![],
            vec![],
            vec![],
            vec![],
        );
        let mut coll = FrameColliders::default();
        coll.check_keytar = true;
        coll.kt_body_c = Vec3::new(0.05, -0.015, -0.176);
        coll.kt_body_h = Vec3::new(0.28, 0.12, 0.042);
        coll.kt_neck_c = Vec3::new(-0.405, 0.002, -0.175);
        coll.kt_neck_h = Vec3::new(0.226, 0.048, 0.032);
        coll.has_ru = true;
        coll.rua = Vec3::new(0.05, 0.20, -0.10);
        coll.rla = Vec3::new(0.05, 0.12, -0.10);

        sim.step(1.0 / 60.0, Vec3::ZERO, &[identity_mat()], &coll, true, false, None);
        let pen = sim.measure_max_penetration(&coll);
        assert!(pen[4] <= 0.001, "edge midpoint chord-cut keytar: {}", pen[4]);
    }

    #[test]
    fn test_spatial_hash_self_collision() {
        // Two unlinked particles placed 0.003 m apart should separate toward >= 0.0075 m
        let rest = vec![Vec3::new(0.0, 0.0, 0.0), Vec3::new(0.003, 0.0, 0.0)];
        let mut sim = ClothSim::new(
            ClothZone::Sleeves,
            rest,
            vec![0.0, 0.0],
            vec![1.0, 1.0],
            vec![1, 1],
            vec![[0, 0, 0, 0]; 2],
            vec![[1.0, 0.0, 0.0, 0.0]; 2],
            vec![],
            vec![],
            vec![],
            vec![],
            vec![],
        );
        let coll = FrameColliders::default();
        for _ in 0..8 {
            sim.step(1.0 / 60.0, Vec3::ZERO, &[identity_mat()], &coll, false, false, Some(4));
        }
        let d = sim.pos[0].distance_to(sim.pos[1]);
        assert!(d >= 0.0075, "self-collision failed to separate particles: d={}", d);
    }
}
