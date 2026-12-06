use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3};
use std::collections::{HashMap, HashSet};

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct Vertex {
    pub pos: [f32; 3],
    pub normal: [f32; 3],
    pub uv: [f32; 2],
}

#[derive(Clone, Copy, Debug, Default)]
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
            out.kt_bx = self.kt_bx.lerp(other.kt_bx, t).normalize_or(other.kt_bx);
            out.kt_by = self.kt_by.lerp(other.kt_by, t).normalize_or(other.kt_by);
            out.kt_bz = self.kt_bz.lerp(other.kt_bz, t).normalize_or(other.kt_bz);
            out.kt_orig = self.kt_orig.lerp(other.kt_orig, t);
        }
        out
    }

    #[inline(always)]
    pub fn kt_to_local(&self, p: Vec3) -> Vec3 {
        let d = p - self.kt_orig;
        Vec3::new(d.dot(self.kt_bx), d.dot(self.kt_by), d.dot(self.kt_bz))
    }

    #[inline(always)]
    pub fn kt_to_world(&self, p_sp: Vec3) -> Vec3 {
        self.kt_orig + self.kt_bx * p_sp.x + self.kt_by * p_sp.y + self.kt_bz * p_sp.z
    }
}

const COS_M11: f32 = 0.9816272;
const SIN_M11: f32 = -0.1908090;

#[inline(always)]
fn r_tilt_t(v: Vec3) -> Vec3 {
    Vec3::new(COS_M11 * v.x + SIN_M11 * v.y, -SIN_M11 * v.x + COS_M11 * v.y, v.z)
}

#[inline(always)]
fn r_tilt(v: Vec3) -> Vec3 {
    Vec3::new(COS_M11 * v.x - SIN_M11 * v.y, SIN_M11 * v.x + COS_M11 * v.y, v.z)
}

#[inline(always)]
fn closest_point_on_segment(pt: Vec3, a: Vec3, b: Vec3) -> Vec3 {
    let ab = b - a;
    let ab2 = ab.length_squared();
    if ab2 < 1e-8 {
        return a;
    }
    let t = ((pt - a).dot(ab) / ab2).clamp(0.0, 1.0);
    a + ab * t
}

#[inline(always)]
fn push_capsule(pt: Vec3, a: Vec3, b: Vec3, radius: f32) -> (Vec3, bool) {
    let cp = closest_point_on_segment(pt, a, b);
    let d = pt - cp;
    let dist2 = d.length_squared();
    if dist2 < radius * radius {
        let dist = dist2.sqrt();
        if dist < 1e-5 {
            return (cp + Vec3::new(0.0, radius, 0.0), true);
        }
        return (cp + d * (radius / dist), true);
    }
    (pt, false)
}

#[inline(always)]
fn push_tapered_capsule(pt: Vec3, a: Vec3, b: Vec3, ra: f32, rb: f32) -> (Vec3, bool) {
    let ab = b - a;
    let l2 = ab.length_squared();
    let t = if l2 < 1e-8 {
        0.0
    } else {
        ((pt - a).dot(ab) / l2).clamp(0.0, 1.0)
    };
    let cp = a + ab * t;
    let radius = ra + (rb - ra) * t;
    let d = pt - cp;
    let dist2 = d.length_squared();
    if dist2 < radius * radius {
        let dist = dist2.sqrt();
        if dist < 1e-5 {
            return (cp + Vec3::new(0.0, radius, 0.0), true);
        }
        return (cp + d * (radius / dist), true);
    }
    (pt, false)
}

#[allow(dead_code)]
#[inline(always)]
fn push_tapered_capsule_guided(
    pt: Vec3,
    a: Vec3,
    b: Vec3,
    ra: f32,
    rb: f32,
    skin_pt: Vec3,
) -> (Vec3, bool) {
    let ab = b - a;
    let l2 = ab.length_squared();
    let t = if l2 < 1e-8 {
        0.0
    } else {
        ((pt - a).dot(ab) / l2).clamp(0.0, 1.0)
    };
    let cp = a + ab * t;
    let radius = ra + (rb - ra) * t;

    let cp_skin = if l2 < 1e-8 {
        a
    } else {
        a + ab * ((skin_pt - a).dot(ab) / l2).clamp(0.0, 1.0)
    };
    let out_ref = (skin_pt - cp_skin).normalize_or_zero();
    let d = pt - cp;
    let dist = d.length();
    let wrong_side = out_ref.length_squared() > 0.25 && dist < radius * 1.45 && d.dot(out_ref) < 0.0;
    if dist < radius || wrong_side {
        let dir = if out_ref.length_squared() > 0.25 && (dist < 1e-4 || d.dot(out_ref) < 0.20 * dist)
        {
            if dist < 1e-4 || d.dot(out_ref) < 0.0 {
                out_ref
            } else {
                (d / dist + out_ref * 1.2).normalize_or(out_ref)
            }
        } else if dist < 1e-5 {
            Vec3::Y
        } else {
            d / dist
        };
        return (cp + dir * radius, true);
    }
    (pt, false)
}

const SKIN_HASH_BUCKETS: usize = 2048;
#[allow(dead_code)]
const SKIN_CELL_SIZE: f32 = 0.036;

/// Spatial-hashed world-space body skin surface samples + outward normals for fine cloth collision.
#[allow(dead_code)]
#[derive(Clone, Debug)]
pub struct SkinSurfaceColliders {
    pub positions: Vec<Vec3>,
    pub normals: Vec<Vec3>,
    buckets: Vec<u32>,
    next_in_bucket: Vec<u32>,
}

impl Default for SkinSurfaceColliders {
    fn default() -> Self {
        Self {
            positions: Vec::new(),
            normals: Vec::new(),
            buckets: vec![u32::MAX; SKIN_HASH_BUCKETS],
            next_in_bucket: Vec::new(),
        }
    }
}

#[allow(dead_code)]
impl SkinSurfaceColliders {
    pub fn clear(&mut self) {
        self.positions.clear();
        self.normals.clear();
        self.next_in_bucket.clear();
    }

    pub fn push_sample(&mut self, pos: Vec3, normal: Vec3) {
        let n = normal.normalize_or_zero();
        if n.length_squared() < 0.25 {
            return;
        }
        self.positions.push(pos);
        self.normals.push(n);
    }

    pub fn build_index(&mut self) {
        self.buckets.fill(u32::MAX);
        self.next_in_bucket.resize(self.positions.len(), u32::MAX);
        let inv_cell = SKIN_CELL_SIZE.recip();
        for i in 0..self.positions.len() {
            let pt = self.positions[i];
            let gx = (pt.x * inv_cell).floor() as i32;
            let gy = (pt.y * inv_cell).floor() as i32;
            let gz = (pt.z * inv_cell).floor() as i32;
            let h = ((gx.wrapping_mul(73856093))
                ^ (gy.wrapping_mul(19349663))
                ^ (gz.wrapping_mul(83492791))) as usize
                & (SKIN_HASH_BUCKETS - 1);
            self.next_in_bucket[i] = self.buckets[h];
            self.buckets[h] = i as u32;
        }
    }

    #[inline]
    pub fn push_out(&self, pt: Vec3, margin: f32) -> (Vec3, bool) {
        if self.positions.is_empty() {
            return (pt, false);
        }
        let inv_cell = SKIN_CELL_SIZE.recip();
        let gx = (pt.x * inv_cell).floor() as i32;
        let gy = (pt.y * inv_cell).floor() as i32;
        let gz = (pt.z * inv_cell).floor() as i32;

        let max_r2 = 0.036_f32 * 0.036_f32;
        let mut best_d2 = max_r2;
        let mut best_idx: Option<usize> = None;

        for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    let h = (((gx + dx).wrapping_mul(73856093))
                        ^ ((gy + dy).wrapping_mul(19349663))
                        ^ ((gz + dz).wrapping_mul(83492791))) as usize
                        & (SKIN_HASH_BUCKETS - 1);
                    let mut idx = self.buckets[h];
                    while idx != u32::MAX {
                        let iu = idx as usize;
                        let d2 = pt.distance_squared(self.positions[iu]);
                        if d2 < best_d2 {
                            best_d2 = d2;
                            best_idx = Some(iu);
                        }
                        idx = self.next_in_bucket[iu];
                    }
                }
            }
        }

        if let Some(iu) = best_idx {
            let v = self.positions[iu];
            let n = self.normals[iu];
            let signed_d = (pt - v).dot(n);
            if signed_d < margin && signed_d > -0.045 {
                let target = pt + n * (margin - signed_d);
                return (target, true);
            }
        }
        (pt, false)
    }
}

#[inline(always)]
fn push_sphere(pt: Vec3, c: Vec3, radius: f32) -> (Vec3, bool) {
    let d = pt - c;
    let dist2 = d.length_squared();
    if dist2 < radius * radius {
        let dist = dist2.sqrt();
        if dist < 1e-5 {
            return (c + Vec3::new(0.0, radius, 0.0), true);
        }
        return (c + d * (radius / dist), true);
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
    let d = p_k - center_k;
    if d.x.abs() >= half_k.x || d.y.abs() >= half_k.y || d.z.abs() >= half_k.z {
        return (pt_sp, false);
    }

    let ad = arm_k - center_k;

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
    (radius - pt.distance(cp)).max(0.0)
}

#[inline(always)]
fn obb_pen(pt_sp: Vec3, center_k: Vec3, half_k: Vec3) -> f32 {
    let p_k = r_tilt_t(pt_sp);
    let d = p_k - center_k;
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

#[derive(Clone, Copy, Debug)]
pub struct DihedralBend {
    pub p0: u32,
    pub p1: u32,
    pub p2: u32,
    pub p3: u32,
    pub rest_angle: f32,
}

const HASH_BUCKETS: usize = 4096;

#[inline(always)]
fn pair_key(a: u32, b: u32) -> u64 {
    let lo = a.min(b) as u64;
    let hi = a.max(b) as u64;
    (lo << 32) | hi
}

pub struct ClothSim {
    pub zone: ClothZone,
    pub n_part: usize,
    pub rest_pos: Vec<Vec3>,
    pub pos: Vec<Vec3>,
    pub prev_pos: Vec<Vec3>,
    pub render_pos: Vec<Vec3>,
    pub skin_pos: Vec<Vec3>,
    pub prev_skin_pos: Vec<Vec3>,
    pub normals: Vec<Vec3>,
    pub pin: Vec<f32>,
    pub inv_mass: Vec<f32>,
    pub max_tether: Vec<f32>,
    pub arm_side: Vec<i32>,
    pub rest_ax: Vec<f32>,

    pub part_bones: Vec<[u32; 4]>,
    pub part_weights: Vec<[f32; 4]>,

    pub edges: Vec<(u32, u32, f32)>,
    pub dihedral_bends: Vec<DihedralBend>,
    pub norm_tris: Vec<[u32; 3]>,
    pub all_tris: Vec<[u32; 3]>,
    pub surf_v2p: Vec<Vec<u32>>,

    adj: Vec<Vec<u32>>,
    skip_self_pairs: HashSet<u64>,
    lambda_stretch: Vec<f32>,
    lambda_dihedral: Vec<f32>,
    skin_sub: Vec<Vec3>,
    pre_edge_pos: Vec<Vec3>,
    end_vel: Vec<Vec3>,
    buckets: Vec<u32>,
    next_in_bucket: Vec<u32>,

    prev_coll: FrameColliders,
    has_prev_coll: bool,
    prev_dt_sub: f32,
    sim_time: f32,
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
        norm_tris: Vec<[u32; 3]>,
        all_tris: Vec<[u32; 3]>,
        surf_v2p: Vec<Vec<u32>>,
    ) -> Self {
        let n_part = rest_pos.len();
        let rest_ax: Vec<f32> = rest_pos.iter().map(|p| p.x.abs()).collect();
        let inv_mass: Vec<f32> = pin
            .iter()
            .map(|&p| if p >= 0.999 { 0.0 } else { (1.0 - p).max(0.0) })
            .collect();

        let mut adj: Vec<Vec<u32>> = vec![Vec::new(); n_part];
        let mut skip_self_pairs = HashSet::with_capacity(edges.len() * 4);
        for &(a, b, _) in &edges {
            adj[a as usize].push(b);
            adj[b as usize].push(a);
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

        let mut edge_to_opp: HashMap<u64, u32> = HashMap::with_capacity(all_tris.len() * 2);
        let mut dihedral_bends = Vec::with_capacity(all_tris.len());
        for &[a, b, c] in &all_tris {
            for &(u, v, opp) in &[(a, b, c), (b, c, a), (c, a, b)] {
                if u == v || u == opp || v == opp {
                    continue;
                }
                let key = pair_key(u, v);
                if let Some(&other_opp) = edge_to_opp.get(&key) {
                    if other_opp != opp {
                        let p0 = rest_pos[u as usize];
                        let p1 = rest_pos[v as usize];
                        let p2 = rest_pos[opp as usize];
                        let p3 = rest_pos[other_opp as usize];
                        let e = p1 - p0;
                        let n1 = e.cross(p2 - p0);
                        let n2 = e.cross(p3 - p0);
                        let l1 = n1.length();
                        let l2 = n2.length();
                        if l1 > 1e-7 && l2 > 1e-7 {
                            let d = (n1.dot(n2) / (l1 * l2)).clamp(-0.99999, 0.99999);
                            let raw_angle = d.acos();
                            dihedral_bends.push(DihedralBend {
                                p0: u,
                                p1: v,
                                p2: opp,
                                p3: other_opp,
                                rest_angle: raw_angle,
                            });
                        }
                    }
                } else {
                    edge_to_opp.insert(key, opp);
                }
            }
        }

        Self {
            zone,
            n_part,
            pos: rest_pos.clone(),
            prev_pos: rest_pos.clone(),
            render_pos: rest_pos.clone(),
            skin_pos: rest_pos.clone(),
            prev_skin_pos: rest_pos.clone(),
            rest_pos,
            normals: vec![Vec3::ZERO; n_part],
            pin,
            inv_mass,
            max_tether,
            arm_side,
            rest_ax,
            part_bones,
            part_weights,
            lambda_stretch: vec![0.0; edges.len()],
            lambda_dihedral: vec![0.0; dihedral_bends.len()],
            edges,
            dihedral_bends,
            norm_tris,
            all_tris,
            surf_v2p,
            adj,
            skip_self_pairs,
            skin_sub: vec![Vec3::ZERO; n_part],
            pre_edge_pos: vec![Vec3::ZERO; n_part],
            end_vel: vec![Vec3::ZERO; n_part],
            buckets: vec![u32::MAX; HASH_BUCKETS],
            next_in_bucket: vec![u32::MAX; n_part],
            prev_coll: FrameColliders::default(),
            has_prev_coll: false,
            prev_dt_sub: 0.0,
            sim_time: 0.0,
        }
    }

    fn eval_skin_positions(&mut self, bone_mats: &[Mat4]) {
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
                        acc += bone_mats[b].transform_point3(rp) * w;
                        wsum += w;
                    }
                }
            }
            self.skin_pos[p] = if wsum > 0.001 { acc } else { rp };
        }
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn push_arm_chain(
        pt_in: Vec3,
        ua: Vec3,
        la: Vec3,
        ha: Vec3,
        has_u: bool,
        has_h: bool,
        r_ua: f32,
        r_la: f32,
        r_ha: f32,
    ) -> (Vec3, bool) {
        let mut pt = pt_in;
        let mut hit = false;
        if has_u {
            let (p2, h) = push_tapered_capsule(pt, ua, la, r_ua, r_la);
            pt = p2;
            hit |= h;
            let (p3, h2) = push_sphere(pt, la, r_la + 0.001);
            pt = p3;
            hit |= h2;
        }
        if has_h {
            let (p2, h) = push_tapered_capsule(pt, la, ha, r_la, r_ha);
            pt = p2;
            hit |= h;
            let (p3, h2) = push_sphere(pt, ha, (r_ha - 0.001).max(0.050));
            pt = p3;
            hit |= h2;
        }
        (pt, hit)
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
            if (coll.has_ru || coll.has_rh)
                && ((pt - coll.rla).length_squared() < 0.36 * 0.36
                    || (pt - coll.rha).length_squared() < 0.36 * 0.36)
            {
                let (p2, h) = Self::push_arm_chain(
                    pt,
                    coll.rua,
                    coll.rla,
                    coll.rha,
                    coll.has_ru,
                    coll.has_rh,
                    0.038,
                    0.036,
                    0.030,
                );
                pt = p2;
                hit |= h;
                if coll.has_rh {
                    let r_tip = coll.rha + (coll.rha - coll.rla).normalize_or_zero() * 0.085;
                    let (p3, h_palm) = push_capsule(pt, coll.rha, r_tip, 0.028);
                    pt = p3;
                    hit |= h_palm;
                }
            }
            let (p2, h) = Self::push_arm_chain(
                pt,
                coll.lua,
                coll.lla,
                coll.lha,
                coll.has_lu,
                coll.has_lh,
                0.054,
                0.057,
                0.056,
            );
            pt = p2;
            hit |= h;
        } else {
            if (coll.has_lu || coll.has_lh)
                && ((pt - coll.lla).length_squared() < 0.36 * 0.36
                    || (pt - coll.lha).length_squared() < 0.36 * 0.36)
            {
                let (p2, h) = Self::push_arm_chain(
                    pt,
                    coll.lua,
                    coll.lla,
                    coll.lha,
                    coll.has_lu,
                    coll.has_lh,
                    0.038,
                    0.036,
                    0.030,
                );
                pt = p2;
                hit |= h;
                if coll.has_lh {
                    let l_tip = coll.lha + (coll.lha - coll.lla).normalize_or_zero() * 0.085;
                    let (p3, h_palm) = push_capsule(pt, coll.lha, l_tip, 0.028);
                    pt = p3;
                    hit |= h_palm;
                }
            }
            let (p2, h) = Self::push_arm_chain(
                pt,
                coll.rua,
                coll.rla,
                coll.rha,
                coll.has_ru,
                coll.has_rh,
                0.054,
                0.057,
                0.056,
            );
            pt = p2;
            hit |= h;
        }
        (pt, hit)
    }

    #[inline]
    fn resolve_sleeve_obstacles_vertex(
        pt_in: Vec3,
        side: i32,
        rest_ax: f32,
        coll: &FrameColliders,
        l_arm_k: Vec3,
        r_arm_k: Vec3,
    ) -> (Vec3, bool) {
        let mut pt = pt_in;
        let mut hit = false;
        let check_torso_head = rest_ax >= 0.195;
        if check_torso_head {
            if coll.has_torso {
                let cp = closest_point_on_segment(pt, coll.torso_a, coll.torso_b);
                let dx = pt.x - cp.x;
                let dz = pt.z - cp.z;
                let r_req = 0.088_f32;
                let d2 = dx * dx + dz * dz;
                if d2 < r_req * r_req {
                    let dz_sign = if dz >= 0.0 { 1.0_f32 } else { -1.0_f32 };
                    let z_need = (r_req * r_req - dx * dx).max(0.0).sqrt();
                    pt.z = cp.z + dz_sign * z_need;
                    hit = true;
                }
            }
            if coll.has_head && pt.y > coll.head_c.y - 0.14 {
                let (p2, h) = push_sphere(pt, coll.head_c, 0.125);
                pt = p2;
                hit |= h;
            }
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
        if coll.check_keytar {
            let arm_k = if side == -1 { l_arm_k } else { r_arm_k };
            let p_sp = coll.kt_to_local(pt);
            let (p_out1, h1) = push_obb_arm_consistent(p_sp, coll.kt_body_c, coll.kt_body_h, arm_k, side);
            let (p_out2, h2) = push_obb_arm_consistent(p_out1, coll.kt_neck_c, coll.kt_neck_h, arm_k, side);
            if h1 || h2 {
                pt = coll.kt_to_world(p_out2);
                hit = true;
            }
        }
        if check_torso_head {
            let (p_arm, h_arm) = Self::resolve_arm_vertex(pt, side, coll);
            pt = p_arm;
            hit |= h_arm;
        } else {
            // Sewn shoulder-cap transition ring (rest_ax < 0.195): clear real inner sleeve (0.0455 m)
            // without fighting inextensible pin=1.0 shoulder seam edges.
            if side == -1 && coll.has_lu {
                let (p_arm, h_arm) = push_tapered_capsule(pt, coll.lua, coll.lla, 0.040, 0.042);
                pt = p_arm;
                hit |= h_arm;
            } else if side != -1 && coll.has_ru {
                let (p_arm, h_arm) = push_tapered_capsule(pt, coll.rua, coll.rla, 0.040, 0.042);
                pt = p_arm;
                hit |= h_arm;
            }
        }
        if check_torso_head {
            if coll.has_torso {
                let cp = closest_point_on_segment(pt, coll.torso_a, coll.torso_b);
                let dx = pt.x - cp.x;
                let dz = pt.z - cp.z;
                let r_req = 0.088_f32;
                let d2 = dx * dx + dz * dz;
                if d2 < r_req * r_req {
                    let dz_sign = if dz >= 0.0 { 1.0_f32 } else { -1.0_f32 };
                    let z_need = (r_req * r_req - dx * dx).max(0.0).sqrt();
                    pt.z = cp.z + dz_sign * z_need;
                    hit = true;
                }
            }
            if coll.has_head && pt.y > coll.head_c.y - 0.15 {
                let (p2, h) = push_sphere(pt, coll.head_c, 0.102);
                pt = p2;
                hit |= h;
            }
        }
        (pt, hit)
    }

    #[inline]
    fn resolve_skirt_vertex(pt_in: Vec3, coll: &FrameColliders) -> (Vec3, bool) {
        let mut pt = pt_in;
        let mut hit = false;
        if coll.has_lu || coll.has_lh {
            let (p2, h) = Self::push_arm_chain(
                pt, coll.lua, coll.lla, coll.lha, coll.has_lu, coll.has_lh, 0.044, 0.046, 0.046,
            );
            pt = p2;
            hit |= h;
        }
        if coll.has_ru || coll.has_rh {
            let (p2, h) = Self::push_arm_chain(
                pt, coll.rua, coll.rla, coll.rha, coll.has_ru, coll.has_rh, 0.044, 0.046, 0.046,
            );
            pt = p2;
            hit |= h;
        }
        if coll.check_keytar {
            let p_k = coll.kt_to_local(pt);
            let he = coll.kt_body_h + Vec3::splat(0.008);
            let d = p_k - coll.kt_body_c;
            if d.x.abs() < he.x && d.y.abs() < he.y && d.z.abs() < he.z {
                let px = he.x - d.x.abs();
                let py = he.y - d.y.abs();
                let pz = he.z - d.z.abs();
                let p_out = if pz <= px && pz <= py {
                    Vec3::new(p_k.x, p_k.y, coll.kt_body_c.z + if d.z >= 0.0 { he.z } else { -he.z })
                } else if py <= px {
                    Vec3::new(p_k.x, coll.kt_body_c.y + if d.y >= 0.0 { he.y } else { -he.y }, p_k.z)
                } else {
                    Vec3::new(coll.kt_body_c.x + if d.x >= 0.0 { he.x } else { -he.x }, p_k.y, p_k.z)
                };
                pt = coll.kt_to_world(p_out);
                hit = true;
            }
        }
        // Run pelvis & leg capsules LAST so arm/keytar pushout never pushes skirt into legs
        if coll.has_pelvis {
            let (p2, h) = push_capsule(pt, coll.hips_p, coll.spine_p, 0.106);
            pt = p2;
            hit |= h;
        }
        if coll.has_ll {
            let (p2, h1) = push_sphere(pt, coll.lla_leg, 0.082);
            let (p3, h2) = push_tapered_capsule(p2, coll.lla_leg, coll.llb_leg, 0.090, 0.068);
            pt = p3;
            hit |= h1 || h2;
        }
        if coll.has_rl {
            let (p2, h1) = push_sphere(pt, coll.rla_leg, 0.082);
            let (p3, h2) = push_tapered_capsule(p2, coll.rla_leg, coll.rlb_leg, 0.090, 0.068);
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
        if self.zone == ClothZone::Skirt {
            for ei in 0..self.edges.len() {
                let (a, b, _) = self.edges[ei];
                let (ia, ib) = (a as usize, b as usize);
                let (wa, wb) = (self.inv_mass[ia], self.inv_mass[ib]);
                let wsum = wa + wb;
                if wsum < 1e-6 {
                    continue;
                }
                let mid0 = (self.pos[ia] + self.pos[ib]) * 0.5;
                let (mid, hit) = Self::resolve_skirt_vertex(mid0, coll);
                if hit {
                    let corr = (mid - mid0).clamp_length_max(0.025);
                    let scale = (2.0 / wsum).min(1.25);
                    if wa > 0.0 {
                        self.pos[ia] += corr * (wa * scale);
                    }
                    if wb > 0.0 {
                        self.pos[ib] += corr * (wb * scale);
                    }
                }
            }
            return;
        }
        for ei in 0..self.edges.len() {
            let (a, b, _) = self.edges[ei];
            let ia = a as usize;
            let ib = b as usize;
            if self.rest_ax[ia] < 0.195 || self.rest_ax[ib] < 0.195 || self.pin[ia] >= 0.85 || self.pin[ib] >= 0.85 {
                continue;
            }
            let wa = self.inv_mass[ia];
            let wb = self.inv_mass[ib];
            let wsum = wa + wb;
            if wsum < 1e-6 {
                continue;
            }
            let mid0 = (self.pos[ia] + self.pos[ib]) * 0.5;
            let mut mid = mid0;
            let side = self.arm_side[ia];
            if coll.check_keytar {
                let arm_k = if side == -1 { l_arm_k } else { r_arm_k };
                let p_sp = coll.kt_to_local(mid);
                let (p_out1, h1) = push_obb_arm_consistent(p_sp, coll.kt_body_c, coll.kt_body_h, arm_k, side);
                let (p_out2, h2) = push_obb_arm_consistent(p_out1, coll.kt_neck_c, coll.kt_neck_h, arm_k, side);
                if h1 || h2 {
                    mid = coll.kt_to_world(p_out2);
                }
            }
            if side == -1 {
                if (coll.has_ru || coll.has_rh)
                    && ((mid - coll.rla).length_squared() < 0.36 * 0.36
                        || (mid - coll.rha).length_squared() < 0.36 * 0.36)
                {
                    mid = Self::push_arm_chain(
                        mid, coll.rua, coll.rla, coll.rha, coll.has_ru, coll.has_rh, 0.036, 0.034, 0.028,
                    )
                    .0;
                }
                mid = Self::push_arm_chain(
                    mid, coll.lua, coll.lla, coll.lha, coll.has_lu, coll.has_lh, 0.053, 0.056, 0.055,
                )
                .0;
            } else {
                if (coll.has_lu || coll.has_lh)
                    && ((mid - coll.lla).length_squared() < 0.36 * 0.36
                        || (mid - coll.lha).length_squared() < 0.36 * 0.36)
                {
                    mid = Self::push_arm_chain(
                        mid, coll.lua, coll.lla, coll.lha, coll.has_lu, coll.has_lh, 0.036, 0.034, 0.028,
                    )
                    .0;
                }
                mid = Self::push_arm_chain(
                    mid, coll.rua, coll.rla, coll.rha, coll.has_ru, coll.has_rh, 0.053, 0.056, 0.055,
                )
                .0;
            }
            let corr = (mid - mid0).clamp_length_max(0.008);
            if corr.length_squared() > 1e-12 {
                let scale = (2.0 / wsum).min(0.60);
                if wa > 0.0 {
                    self.pos[ia] += corr * (wa * scale);
                }
                if wb > 0.0 {
                    self.pos[ib] += corr * (wb * scale);
                }
            }
        }

        if do_tris {
            for ti in 0..self.all_tris.len() {
                let [i0, i1, i2] = self.all_tris[ti];
                let (i0, i1, i2) = (i0 as usize, i1 as usize, i2 as usize);
                if self.rest_ax[i0] < 0.195
                    || self.rest_ax[i1] < 0.195
                    || self.rest_ax[i2] < 0.195
                    || self.pin[i0] >= 0.85
                    || self.pin[i1] >= 0.85
                    || self.pin[i2] >= 0.85
                {
                    continue;
                }
                let (w0, w1, w2) = (self.inv_mass[i0], self.inv_mass[i1], self.inv_mass[i2]);
                let wsum = w0 + w1 + w2;
                if wsum < 1e-6 {
                    continue;
                }
                let cent0 = (self.pos[i0] + self.pos[i1] + self.pos[i2]) * (1.0 / 3.0);
                let mut cent = cent0;
                let side = self.arm_side[i0];
                if coll.check_keytar {
                    let arm_k = if side == -1 { l_arm_k } else { r_arm_k };
                    let p_sp = coll.kt_to_local(cent);
                    let (p_out1, h1) = push_obb_arm_consistent(p_sp, coll.kt_body_c, coll.kt_body_h, arm_k, side);
                    let (p_out2, h2) = push_obb_arm_consistent(p_out1, coll.kt_neck_c, coll.kt_neck_h, arm_k, side);
                    if h1 || h2 {
                        cent = coll.kt_to_world(p_out2);
                    }
                }
                if side == -1 {
                    if (coll.has_ru || coll.has_rh)
                        && ((cent - coll.rla).length_squared() < 0.36 * 0.36
                            || (cent - coll.rha).length_squared() < 0.36 * 0.36)
                    {
                        cent = Self::push_arm_chain(
                            cent, coll.rua, coll.rla, coll.rha, coll.has_ru, coll.has_rh, 0.035, 0.033, 0.027,
                        )
                        .0;
                    }
                    cent = Self::push_arm_chain(
                        cent, coll.lua, coll.lla, coll.lha, coll.has_lu, coll.has_lh, 0.050, 0.054, 0.053,
                    )
                    .0;
                } else {
                    if (coll.has_lu || coll.has_lh)
                        && ((cent - coll.lla).length_squared() < 0.36 * 0.36
                            || (cent - coll.lha).length_squared() < 0.36 * 0.36)
                    {
                        cent = Self::push_arm_chain(
                            cent, coll.lua, coll.lla, coll.lha, coll.has_lu, coll.has_lh, 0.035, 0.033, 0.027,
                        )
                        .0;
                    }
                    cent = Self::push_arm_chain(
                        cent, coll.rua, coll.rla, coll.rha, coll.has_ru, coll.has_rh, 0.050, 0.054, 0.053,
                    )
                    .0;
                }
                let corr = (cent - cent0).clamp_length_max(0.008);
                if corr.length_squared() > 1e-12 {
                    let scale = (3.0 / wsum).min(0.60);
                    if w0 > 0.0 {
                        self.pos[i0] += corr * (w0 * scale);
                    }
                    if w1 > 0.0 {
                        self.pos[i1] += corr * (w1 * scale);
                    }
                    if w2 > 0.0 {
                        self.pos[i2] += corr * (w2 * scale);
                    }
                }
            }
        }
    }

    fn resolve_self_collision(&mut self) {
        let cell = 0.010_f32;
        let inv_cell = cell.recip();
        let (thickness, stiff, min_rest2) = if self.zone == ClothZone::Skirt {
            (0.0045_f32, 0.08_f32, 0.0025_f32 * 0.0025_f32)
        } else {
            (0.0032_f32, 0.06_f32, 0.0020_f32 * 0.0020_f32)
        };
        let thick2 = thickness * thickness;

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
                                if self.pin[p] >= 0.85 && self.pin[qu] >= 0.85 {
                                    q_idx = self.next_in_bucket[qu];
                                    continue;
                                }
                                if (self.rest_pos[p] - self.rest_pos[qu]).length_squared() < min_rest2 {
                                    q_idx = self.next_in_bucket[qu];
                                    continue;
                                }
                                let wp = self.inv_mass[p];
                                let wq = self.inv_mass[qu];
                                let wsum = wp + wq;
                                if wsum > 1e-6 {
                                    let d = self.pos[p] - self.pos[qu];
                                    let dist2 = d.length_squared();
                                    if dist2 < thick2 && dist2 > 1e-12 {
                                        let dist = dist2.sqrt();
                                        let corr = d * (((thickness - dist) / dist) * stiff / wsum);
                                        self.pos[p] += corr * wp;
                                        if wq > 0.0 {
                                            self.pos[qu] -= corr * wq;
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

    #[allow(dead_code)]
    pub fn step(
        &mut self,
        delta: f32,
        g_skel: Vec3,
        bone_mats: &[Mat4],
        coll: &FrameColliders,
        reset_pose: bool,
        n_substeps_override: Option<usize>,
    ) {
        self.step_with_skin(delta, g_skel, bone_mats, coll, reset_pose, n_substeps_override, None);
    }

    pub fn step_with_skin(
        &mut self,
        delta: f32,
        g_skel: Vec3,
        bone_mats: &[Mat4],
        coll: &FrameColliders,
        reset_pose: bool,
        n_substeps_override: Option<usize>,
        _skin_colliders: Option<&SkinSurfaceColliders>,
    ) {
        if self.n_part == 0 {
            return;
        }
        self.eval_skin_positions(bone_mats);

        if reset_pose || !self.has_prev_coll {
            self.pos.copy_from_slice(&self.skin_pos);
            self.prev_pos.copy_from_slice(&self.skin_pos);
            self.render_pos.copy_from_slice(&self.skin_pos);
            self.prev_skin_pos.copy_from_slice(&self.skin_pos);
            self.prev_coll = *coll;
            self.has_prev_coll = true;
        }

        let n_sub = n_substeps_override.unwrap_or(8);
        let dt_sub = delta.clamp(0.001, 0.033) / (n_sub as f32);
        let dt2 = dt_sub * dt_sub;
        let g_step = g_skel * dt2 * if self.zone == ClothZone::Sleeves { 0.90 } else { 1.0 };
        if reset_pose || !self.has_prev_coll {
            self.prev_dt_sub = dt_sub;
        }
        let dt_scale = if self.prev_dt_sub > 1e-6 {
            (dt_sub / self.prev_dt_sub).clamp(0.25, 2.0)
        } else {
            1.0
        };
        let damping = (if self.zone == ClothZone::Sleeves {
            -7.2_f32
        } else {
            -1.8_f32
        } * dt_sub)
            .exp();
        let max_sub_disp = (if self.zone == ClothZone::Sleeves {
            1.8_f32
        } else {
            2.2_f32
        }) * dt_sub;
        let alpha_stretch = (if self.zone == ClothZone::Sleeves { 1.0e-8_f32 } else { 1.5e-7_f32 }) / dt2;
        let alpha_dihedral =
            (if self.zone == ClothZone::Sleeves { 0.055_f32 } else { 0.025_f32 }) / dt2;
        let k_drag_n = if self.zone == ClothZone::Sleeves { 1.25_f32 } else { 1.10_f32 };
        let friction_keep = if self.zone == ClothZone::Sleeves { 0.45_f32 } else { 0.78_f32 };

        for sub in 0..n_sub {
            self.sim_time += dt_sub;
            let alpha = ((sub + 1) as f32) / (n_sub as f32);
            let prev_alpha = (sub as f32) / (n_sub as f32);
            let coll_sub = self.prev_coll.lerp(coll, alpha);

            let mut l_arm_k = Vec3::ZERO;
            let mut r_arm_k = Vec3::ZERO;
            if coll_sub.check_keytar {
                let l_ref = if coll_sub.has_lh {
                    coll_sub.lla.lerp(coll_sub.lha, 0.45)
                } else {
                    coll_sub.lla
                };
                let r_ref = if coll_sub.has_rh {
                    coll_sub.rla.lerp(coll_sub.rha, 0.45)
                } else {
                    coll_sub.rla
                };
                l_arm_k = r_tilt_t(coll_sub.kt_to_local(l_ref));
                r_arm_k = r_tilt_t(coll_sub.kt_to_local(r_ref));
            }

            for p in 0..self.n_part {
                let pin = self.pin[p];
                let sp = self.prev_skin_pos[p].lerp(self.skin_pos[p], alpha);
                self.skin_sub[p] = sp;
                if pin >= 0.999 {
                    self.prev_pos[p] = sp;
                    self.pos[p] = sp;
                } else {
                    let sp_prev = self.prev_skin_pos[p].lerp(self.skin_pos[p], prev_alpha);
                    let d_skin = sp - sp_prev;
                    let carry_fac = if self.zone == ClothZone::Sleeves {
                        if pin > 0.001 {
                            (pin * 0.85).min(0.85)
                        } else {
                            0.0
                        }
                    } else {
                        pin * 0.65
                    };
                    let mut carry = d_skin * carry_fac;
                    if d_skin.length_squared() > 0.08 * 0.08 {
                        carry = d_skin * (0.18 + pin * 0.65).min(0.92);
                    }
                    let cur = self.pos[p] + carry;
                    let sub_dt_scale = if sub == 0 { dt_scale } else { 1.0 };
                    let mut vel = ((self.pos[p] - self.prev_pos[p]) * (sub_dt_scale * damping))
                        .clamp_length_max(max_sub_disp);
                    if self.zone == ClothZone::Sleeves
                        && d_skin.length_squared() < 0.0004 * 0.0004
                        && vel.length_squared() < 0.0006 * 0.0006
                    {
                        vel *= 0.45;
                    }
                    self.prev_pos[p] = cur;
                    self.pos[p] = cur + vel + g_step;
                }
            }

            {
                let v_wind = if self.zone == ClothZone::Sleeves {
                    Vec3::new(
                        0.002 * (self.sim_time * 1.1).sin(),
                        0.0005 * (self.sim_time * 0.8).cos(),
                        0.0015 * (self.sim_time * 0.9 + 0.8).cos(),
                    )
                } else {
                    Vec3::new(
                        0.14 * (self.sim_time * 1.7).sin(),
                        0.04 * (self.sim_time * 1.1).cos(),
                        0.12 * (self.sim_time * 1.3 + 0.8).cos(),
                    )
                };
                let inv_dt_sub = dt_sub.recip();
                for ti in 0..self.all_tris.len() {
                    let [i0, i1, i2] = self.all_tris[ti];
                    let (i0, i1, i2) = (i0 as usize, i1 as usize, i2 as usize);
                    let (p0, p1, p2) = (self.pos[i0], self.pos[i1], self.pos[i2]);
                    let cross_v = (p1 - p0).cross(p2 - p0);
                    let cross_len = cross_v.length();
                    if cross_len < 1e-8 {
                        continue;
                    }
                    let area = 0.5 * cross_len;
                    let n = cross_v * cross_len.recip();
                    let v_tri =
                        ((p0 - self.prev_pos[i0]) + (p1 - self.prev_pos[i1]) + (p2 - self.prev_pos[i2]))
                            * (inv_dt_sub / 3.0);
                    let v_rel = v_tri - v_wind;
                    let vn = v_rel.dot(n);
                    let f_n = n * (-vn * area * k_drag_n);
                    let f_t = (v_rel - n * vn) * (-area * 0.20);
                    let mut dv = (f_n + f_t) * dt2;
                    let dv2 = dv.length_squared();
                    if dv2 > 0.004 * 0.004 {
                        dv *= 0.004 / dv2.sqrt();
                    }
                    let (w0, w1, w2) = (self.inv_mass[i0], self.inv_mass[i1], self.inv_mass[i2]);
                    if w0 > 0.0 {
                        self.pos[i0] += dv * w0;
                    }
                    if w1 > 0.0 {
                        self.pos[i1] += dv * w1;
                    }
                    if w2 > 0.0 {
                        self.pos[i2] += dv * w2;
                    }
                }
            }

            let att_base = if self.zone == ClothZone::Sleeves { 3.5e-5_f32 } else { 8.0e-6_f32 };
            for p in 0..self.n_part {
                let pin = self.pin[p];
                if pin > 0.001 && pin < 0.999 {
                    let inv_m = self.inv_mass[p];
                    let alpha_att = (att_base / (pin * pin)) / dt2;
                    let w = inv_m / (inv_m + alpha_att);
                    let d = (self.skin_sub[p] - self.pos[p]) * w;
                    self.pos[p] += d;
                }
            }

            self.lambda_stretch.fill(0.0);
            let stretch_iters = if self.zone == ClothZone::Sleeves { 4 } else { 2 };
            for _gs in 0..stretch_iters {
                for ei in 0..self.edges.len() {
                    let (a, b, rest_l) = self.edges[ei];
                    let (ia, ib) = (a as usize, b as usize);
                    let (wa, wb) = (self.inv_mass[ia], self.inv_mass[ib]);
                    let wsum = wa + wb;
                    if wsum < 1e-6 {
                        continue;
                    }
                    let d = self.pos[ib] - self.pos[ia];
                    let dist = d.length();
                    if dist < 1e-6 {
                        continue;
                    }
                    let c = dist - rest_l;
                    let dl = (-c - alpha_stretch * self.lambda_stretch[ei]) / (wsum + alpha_stretch);
                    self.lambda_stretch[ei] += dl;
                    let corr = d * (dl / dist);
                    if wa > 0.0 {
                        self.pos[ia] -= corr * wa;
                    }
                    if wb > 0.0 {
                        self.pos[ib] += corr * wb;
                    }
                }
            }

            self.lambda_dihedral.fill(0.0);
            for bi in 0..self.dihedral_bends.len() {
                let db = self.dihedral_bends[bi];
                let (i0, i1, i2, i3) = (db.p0 as usize, db.p1 as usize, db.p2 as usize, db.p3 as usize);
                let (w0, w1, w2, w3) = (self.inv_mass[i0], self.inv_mass[i1], self.inv_mass[i2], self.inv_mass[i3]);
                if w0 + w1 + w2 + w3 < 1e-6 {
                    continue;
                }
                let (p0, p1, p2, p3) = (self.pos[i0], self.pos[i1], self.pos[i2], self.pos[i3]);
                let e = p1 - p0;
                let e2 = p2 - p0;
                let e3 = p3 - p0;
                let u = e.cross(e2);
                let v = e.cross(e3);
                let u_len = u.length();
                let v_len = v.length();
                if u_len < 1e-7 || v_len < 1e-7 {
                    continue;
                }
                let n1 = u * u_len.recip();
                let n2 = v * v_len.recip();
                let d = n1.dot(n2).clamp(-0.99999, 0.99999);
                let sin_phi = (1.0 - d * d).sqrt();
                if sin_phi < 1e-2 {
                    continue;
                }
                let phi = d.acos();
                let inv_sin = -sin_phi.recip();

                let n2_dn1 = n2 - n1 * d;
                let n1_dn2 = n1 - n2 * d;
                let g2 = n2_dn1.cross(e) * u_len.recip();
                let g3 = n1_dn2.cross(e) * v_len.recip();
                let g1 = -(n2_dn1.cross(e2) * u_len.recip()) - (n1_dn2.cross(e3) * v_len.recip());
                let g0 = -(g1 + g2 + g3);

                let (q0, q1, q2, q3) = (g0 * inv_sin, g1 * inv_sin, g2 * inv_sin, g3 * inv_sin);
                let denom = w0 * q0.length_squared()
                    + w1 * q1.length_squared()
                    + w2 * q2.length_squared()
                    + w3 * q3.length_squared()
                    + alpha_dihedral;
                if denom < 1e-10 {
                    continue;
                }
                let c = phi - db.rest_angle;
                let dl = (-c - alpha_dihedral * self.lambda_dihedral[bi]) / denom;
                self.lambda_dihedral[bi] += dl;
                if w0 > 0.0 {
                    self.pos[i0] += (q0 * (w0 * dl)).clamp_length_max(0.004);
                }
                if w1 > 0.0 {
                    self.pos[i1] += (q1 * (w1 * dl)).clamp_length_max(0.004);
                }
                if w2 > 0.0 {
                    self.pos[i2] += (q2 * (w2 * dl)).clamp_length_max(0.004);
                }
                if w3 > 0.0 {
                    self.pos[i3] += (q3 * (w3 * dl)).clamp_length_max(0.004);
                }
            }

            self.resolve_self_collision();

            for p in 0..self.n_part {
                if self.pin[p] >= 0.999 {
                    continue;
                }
                let mut pt = self.pos[p];
                let sp = self.skin_sub[p];
                let diff = pt - sp;
                let max_d = self.max_tether[p];
                if diff.length_squared() > max_d * max_d {
                    pt = sp + diff.normalize_or_zero() * max_d;
                }
                let (pt_proj, hit) = match self.zone {
                    ClothZone::Sleeves => Self::resolve_sleeve_obstacles_vertex(
                        pt,
                        self.arm_side[p],
                        self.rest_ax[p],
                        &coll_sub,
                        l_arm_k,
                        r_arm_k,
                    ),
                    ClothZone::Skirt => Self::resolve_skirt_vertex(pt, &coll_sub),
                };
                if hit {
                    let n = (pt_proj - pt).normalize_or(Vec3::Y);
                    let disp = pt_proj - self.prev_pos[p];
                    let vn = disp.dot(n);
                    let vt = disp - n * vn;
                    // Zero normal bounce velocity so collision push-out never catapults cloth
                    self.prev_pos[p] = pt_proj - vt * friction_keep;
                    pt = pt_proj;
                }
                self.pos[p] = pt;
            }

            self.pre_edge_pos.copy_from_slice(&self.pos);
            self.resolve_edge_and_tri_collisions(
                &coll_sub,
                l_arm_k,
                r_arm_k,
                sub >= n_sub - 2,
            );
            for p in 0..self.n_part {
                if self.pin[p] < 0.999 {
                    let corr = self.pos[p] - self.pre_edge_pos[p];
                    if corr.length_squared() > 1e-12 {
                        self.prev_pos[p] += corr;
                    }
                }
            }
        }

        for p in 0..self.n_part {
            self.end_vel[p] = (self.pos[p] - self.prev_pos[p]).clamp_length_max(max_sub_disp);
        }

        let mut l_arm_k = Vec3::ZERO;
        let mut r_arm_k = Vec3::ZERO;
        if coll.check_keytar {
            let l_ref = if coll.has_lh { coll.lla.lerp(coll.lha, 0.45) } else { coll.lla };
            let r_ref = if coll.has_rh { coll.rla.lerp(coll.rha, 0.45) } else { coll.rla };
            l_arm_k = r_tilt_t(coll.kt_to_local(l_ref));
            r_arm_k = r_tilt_t(coll.kt_to_local(r_ref));
        }

        if self.zone == ClothZone::Skirt {
            for p in 0..self.n_part {
                if self.pin[p] >= 0.999 {
                    continue;
                }
                let (pt_proj, _) = Self::resolve_skirt_vertex(self.pos[p], coll);
                self.pos[p] = pt_proj;
            }
            self.resolve_edge_and_tri_collisions(coll, l_arm_k, r_arm_k, true);

            // Post-collision stretch projection + final vertex obstacle projection
            for _ in 0..2 {
                for ei in 0..self.edges.len() {
                    let (a, b, rest_l) = self.edges[ei];
                    let (ia, ib) = (a as usize, b as usize);
                    let (wa, wb) = (self.inv_mass[ia], self.inv_mass[ib]);
                    let wsum = wa + wb;
                    if wsum < 1e-6 {
                        continue;
                    }
                    let d = self.pos[ib] - self.pos[ia];
                    let dist = d.length();
                    if dist < 1e-6 {
                        continue;
                    }
                    let c = dist - rest_l;
                    let dl = -c / (wsum + alpha_stretch);
                    let corr = d * (dl / dist);
                    if wa > 0.0 {
                        self.pos[ia] -= corr * wa;
                    }
                    if wb > 0.0 {
                        self.pos[ib] += corr * wb;
                    }
                }
            }
            for p in 0..self.n_part {
                if self.pin[p] >= 0.999 {
                    continue;
                }
                let (pt_proj, _) = Self::resolve_skirt_vertex(self.pos[p], coll);
                self.pos[p] = pt_proj;
            }
            for p in 0..self.n_part {
                if self.pin[p] >= 0.999 {
                    self.prev_pos[p] = self.pos[p];
                } else {
                    self.prev_pos[p] = self.pos[p] - self.end_vel[p];
                }
            }
        }
        self.prev_dt_sub = dt_sub;

        // Non-destructive render_pos: apply light visual fairing ONLY to render_pos, never feeding back into pos/prev_pos
        self.render_pos.copy_from_slice(&self.pos);
        if self.zone == ClothZone::Sleeves {
            for factor in [0.14_f32, -0.14_f32] {
                self.pre_edge_pos.copy_from_slice(&self.render_pos);
                for p in 0..self.n_part {
                    if self.pin[p] >= 0.999 || self.adj[p].is_empty() {
                        continue;
                    }
                    let mut avg = Vec3::ZERO;
                    for &nb in &self.adj[p] {
                        avg += self.pre_edge_pos[nb as usize];
                    }
                    avg /= self.adj[p].len() as f32;
                    let w_sm = 1.0 - self.pin[p] * 0.5;
                    self.render_pos[p] = self.pre_edge_pos[p] + (avg - self.pre_edge_pos[p]) * (factor * w_sm);
                }
            }
            for p in 0..self.n_part {
                if self.pin[p] >= 0.999 {
                    continue;
                }
                let (pt_proj, _) = Self::resolve_sleeve_obstacles_vertex(
                    self.render_pos[p],
                    self.arm_side[p],
                    self.rest_ax[p],
                    coll,
                    l_arm_k,
                    r_arm_k,
                );
                self.render_pos[p] = pt_proj;
            }
        }

        self.prev_skin_pos.copy_from_slice(&self.skin_pos);
        self.prev_coll = *coll;
        self.compute_normals();
    }

    pub fn compute_normals(&mut self) {
        self.normals.fill(Vec3::ZERO);
        for ti in 0..self.norm_tris.len() {
            let [p0, p1, p2] = self.norm_tris[ti];
            let (a, b, c) = (p0 as usize, p1 as usize, p2 as usize);
            let e1 = self.render_pos[b] - self.render_pos[a];
            let e2 = self.render_pos[c] - self.render_pos[a];
            let fn_v = e1.cross(e2);
            self.normals[a] += fn_v;
            self.normals[b] += fn_v;
            self.normals[c] += fn_v;
        }
        for p in 0..self.n_part {
            self.normals[p] = self.normals[p].normalize_or(Vec3::Y);
        }
    }

    /// Zero-copy direct write into a GPU-mapped or upload-ready vertex slice for surface `si`.
    pub fn write_vertex_slice(&self, si: usize, dst: &mut [Vertex]) {
        let v2p = &self.surf_v2p[si];
        let (off, flip_norm) = if self.zone == ClothZone::Sleeves {
            if si == 0 { (0.0018_f32, false) } else { (-0.0010_f32, true) }
        } else {
            (0.0_f32, false)
        };
        for (vi, &p) in v2p.iter().enumerate() {
            let pu = p as usize;
            let n = self.normals[pu];
            let pos = self.render_pos[pu] + n * off;
            let out_n = if flip_norm { -n } else { n };
            dst[vi].pos = pos.to_array();
            dst[vi].normal = out_n.to_array();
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
                        if (coll.has_ru || coll.has_rh)
                            && ((pt - coll.rla).length_squared() < 0.36 * 0.36
                                || (pt - coll.rha).length_squared() < 0.36 * 0.36)
                        {
                            if coll.has_ru {
                                max_arm = max_arm.max(capsule_pen(pt, coll.rua, coll.rla, 0.052));
                            }
                            if coll.has_rh {
                                max_arm = max_arm.max(capsule_pen(pt, coll.rla, coll.rha, 0.052));
                            }
                        }
                        if coll.has_lu {
                            max_arm = max_arm.max(capsule_pen(pt, coll.lua, coll.lla, 0.053));
                            max_arm = max_arm.max((0.056 - pt.distance(coll.lla)).max(0.0));
                        }
                        if coll.has_lh {
                            max_arm = max_arm.max(capsule_pen(pt, coll.lla, coll.lha, 0.055));
                            max_arm = max_arm.max((0.055 - pt.distance(coll.lha)).max(0.0));
                        }
                    } else {
                        if (coll.has_lu || coll.has_lh)
                            && ((pt - coll.lla).length_squared() < 0.36 * 0.36
                                || (pt - coll.lha).length_squared() < 0.36 * 0.36)
                        {
                            if coll.has_lu {
                                max_arm = max_arm.max(capsule_pen(pt, coll.lua, coll.lla, 0.052));
                            }
                            if coll.has_lh {
                                max_arm = max_arm.max(capsule_pen(pt, coll.lla, coll.lha, 0.052));
                            }
                        }
                        if coll.has_ru {
                            max_arm = max_arm.max(capsule_pen(pt, coll.rua, coll.rla, 0.053));
                            max_arm = max_arm.max((0.056 - pt.distance(coll.rla)).max(0.0));
                        }
                        if coll.has_rh {
                            max_arm = max_arm.max(capsule_pen(pt, coll.rla, coll.rha, 0.055));
                            max_arm = max_arm.max((0.055 - pt.distance(coll.rha)).max(0.0));
                        }
                    }
                    if coll.has_torso {
                        max_torso = max_torso.max(capsule_pen(pt, coll.torso_a, coll.torso_b, 0.094));
                    }
                    if coll.has_head && pt.y > coll.head_c.y - 0.14 {
                        max_torso = max_torso.max((0.125 - pt.distance(coll.head_c)).max(0.0));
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
                        max_leg = max_leg.max((0.078 - pt.distance(coll.lla_leg)).max(0.0));
                        max_leg = max_leg.max(capsule_pen(pt, coll.lla_leg, coll.llb_leg, 0.074));
                    }
                    if coll.has_rl {
                        max_leg = max_leg.max((0.078 - pt.distance(coll.rla_leg)).max(0.0));
                        max_leg = max_leg.max(capsule_pen(pt, coll.rla_leg, coll.rlb_leg, 0.074));
                    }
                }
            }
        }

        if self.zone == ClothZone::Sleeves && coll.check_keytar {
            for &(a, b, _) in &self.edges {
                let (ia, ib) = (a as usize, b as usize);
                if self.pin[ia] >= 0.999 && self.pin[ib] >= 0.999 {
                    continue;
                }
                let mid = (self.pos[ia] + self.pos[ib]) * 0.5;
                let p_sp = coll.kt_to_local(mid);
                max_edge_keytar = max_edge_keytar.max(obb_pen(p_sp, coll.kt_body_c, coll.kt_body_h));
                max_edge_keytar = max_edge_keytar.max(obb_pen(p_sp, coll.kt_neck_c, coll.kt_neck_h));
            }
        }

        [max_arm, max_torso, max_keytar, max_leg, max_edge_keytar]
    }

    pub fn measure_softness(&self) -> [f32; 3] {
        let mut sum_drape = 0.0_f32;
        let mut max_drape = 0.0_f32;
        let mut count_free = 0usize;
        for p in 0..self.n_part {
            if self.pin[p] < 0.05 {
                let d = self.pos[p].distance(self.skin_pos[p]);
                sum_drape += d;
                max_drape = max_drape.max(d);
                count_free += 1;
            }
        }
        let mean_drape = if count_free > 0 { sum_drape / (count_free as f32) } else { 0.0 };

        let mut max_stretch_err = 0.0_f32;
        for &(a, b, rest_l) in &self.edges {
            if rest_l > 0.005 {
                let d = self.pos[a as usize].distance(self.pos[b as usize]);
                max_stretch_err = max_stretch_err.max((d - rest_l).abs() / rest_l);
            }
        }
        [mean_drape, max_drape, max_stretch_err]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_strip(n: usize, len_step: f32, y0: f32, z0: f32, side: i32) -> ClothSim {
        let mut rest = Vec::new();
        let mut pin = Vec::new();
        let mut tether = Vec::new();
        let mut sides = Vec::new();
        let mut edges = Vec::new();
        for i in 0..n {
            rest.push(Vec3::new((i as f32) * len_step, y0, z0));
            pin.push(if i == 0 { 1.0 } else { 0.0 });
            tether.push(1.0);
            sides.push(side);
            if i + 1 < n {
                edges.push((i as u32, (i + 1) as u32, len_step));
            }
        }
        ClothSim::new(
            ClothZone::Sleeves,
            rest,
            pin,
            tether,
            sides,
            vec![[0, 0, 0, 0]; n],
            vec![[1.0, 0.0, 0.0, 0.0]; n],
            edges,
            vec![],
            vec![],
            vec![],
        )
    }

    #[test]
    fn test_soft_cloth_inertia_and_drape() {
        let mut sim = make_strip(8, 0.05, 1.0, 0.0, 1);
        let coll = FrameColliders::default();
        let mut mat = Mat4::IDENTITY;
        for _ in 0..45 {
            sim.step(1.0 / 60.0, Vec3::new(0.0, -9.8, 0.0), &[mat], &coll, false, None);
        }
        for _ in 0..10 {
            mat.w_axis.x += 0.015;
            sim.step(1.0 / 60.0, Vec3::new(0.0, -9.8, 0.0), &[mat], &coll, false, None);
        }
        let soft = sim.measure_softness();
        assert!(soft[1] > 0.03, "cloth too stiff: max_drape={}", soft[1]);
        assert!(soft[2] < 0.02, "cloth over-stretched: stretch_err={}", soft[2]);
    }

    #[test]
    fn test_dihedral_bending_restores_rest_angle() {
        let rest = vec![
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(0.1, 0.0, 0.0),
            Vec3::new(0.05, 0.0, 0.1),
            Vec3::new(0.05, 0.0, -0.1),
        ];
        let tris = vec![[0, 1, 2], [0, 3, 1]];
        let edges = vec![
            (0, 1, 0.1),
            (1, 2, 0.1118),
            (2, 0, 0.1118),
            (0, 3, 0.1118),
            (3, 1, 0.1118),
        ];
        let mut sim = ClothSim::new(
            ClothZone::Skirt,
            rest,
            vec![1.0, 1.0, 1.0, 0.0],
            vec![1.0; 4],
            vec![0; 4],
            vec![[0, 0, 0, 0]; 4],
            vec![[1.0, 0.0, 0.0, 0.0]; 4],
            edges,
            tris.clone(),
            tris,
            vec![],
        );
        let angle = 60.0_f32.to_radians();
        sim.pos[3] = Vec3::new(0.05, 0.1 * angle.sin(), -0.1 * angle.cos());
        sim.prev_pos[3] = sim.pos[3];
        let coll = FrameColliders::default();
        for _ in 0..30 {
            sim.step(1.0 / 60.0, Vec3::ZERO, &[Mat4::IDENTITY], &coll, false, None);
        }
        assert!(sim.pos[3].y.abs() < 0.025, "dihedral did not restore flat: y={}", sim.pos[3].y);
    }

    #[test]
    fn test_compute_normals_ccw_outward() {
        let rest = vec![
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
        ];
        let tris = vec![[0, 1, 2]];
        let mut sim = ClothSim::new(
            ClothZone::Sleeves,
            rest,
            vec![1.0; 3],
            vec![1.0; 3],
            vec![1; 3],
            vec![[0, 0, 0, 0]; 3],
            vec![[1.0, 0.0, 0.0, 0.0]; 3],
            vec![],
            tris.clone(),
            tris,
            vec![],
        );
        sim.compute_normals();
        for n in &sim.normals {
            assert!(n.z > 0.99, "expected +Z outward normal, got {:?}", n);
        }
    }

    #[test]
    fn test_tapered_capsule_interpolates_radius() {
        let a = Vec3::new(0.0, 0.0, 0.0);
        let b = Vec3::new(1.0, 0.0, 0.0);
        // At t=0, radius is 0.10 -> pt at y=0.08 must be pushed to 0.10
        let (p0, h0) = push_tapered_capsule(Vec3::new(0.0, 0.08, 0.0), a, b, 0.10, 0.04);
        assert!(h0);
        assert!((p0.y - 0.10).abs() < 1e-4);
        // At t=1, radius is 0.04 -> pt at y=0.08 is outside and untouched
        let (p1, h1) = push_tapered_capsule(Vec3::new(1.0, 0.08, 0.0), a, b, 0.10, 0.04);
        assert!(!h1);
        assert!((p1.y - 0.08).abs() < 1e-5);
    }

    #[test]
    fn test_skin_surface_collider_pushes_penetrating_particle_outward() {
        let mut sc = SkinSurfaceColliders::default();
        sc.push_sample(Vec3::new(0.0, 1.0, 0.0), Vec3::new(0.0, 0.0, 1.0));
        sc.build_index();
        let (p_out, hit) = sc.push_out(Vec3::new(0.0, 1.0, -0.004), 0.008);
        assert!(hit);
        assert!(p_out.z >= 0.0079);
    }

    #[test]
    fn test_symmetric_arm_and_anti_inversion_clearance() {
        let mut coll = FrameColliders::default();
        coll.has_lu = true;
        coll.has_lh = true;
        coll.lua = Vec3::new(-0.10, 1.30, 0.0);
        coll.lla = Vec3::new(-0.30, 1.30, 0.0);
        coll.lha = Vec3::new(-0.50, 1.30, 0.0);
        coll.has_ru = true;
        coll.has_rh = true;
        coll.rua = Vec3::new(0.10, 1.30, 0.0);
        coll.rla = Vec3::new(-0.10, 1.30, 0.08);
        coll.rha = Vec3::new(-0.28, 1.30, 0.12);

        // Same-arm left forearm clearance (>= 0.055)
        let (pl, hl) = ClothSim::resolve_arm_vertex(Vec3::new(-0.40, 1.32, 0.0), -1, &coll);
        assert!(hl);
        assert!(pl.distance(Vec3::new(-0.40, 1.30, 0.0)) >= 0.0549);

        // Cross-arm clearance
        let (px, hx) = ClothSim::resolve_arm_vertex(Vec3::new(-0.20, 1.31, 0.10), -1, &coll);
        assert!(hx);
        assert!(px.y >= 1.30 || px.z >= 0.10);

        // Anti-inversion helper still works as tested
        let (p_anti, h_anti) = push_tapered_capsule_guided(
            Vec3::new(-0.40, 1.30, 0.025),
            coll.lla,
            coll.lha,
            0.057,
            0.056,
            Vec3::new(-0.40, 1.30, -0.060),
        );
        assert!(h_anti);
        assert!(p_anti.z < -0.050);
    }

    #[test]
    fn test_arm_motion_does_not_launch_sleeve_upward() {
        let mut sim = make_strip(8, 0.04, 1.30, 0.0, 1);
        let mut coll = FrameColliders::default();
        coll.has_ru = true;
        coll.has_rh = true;
        coll.rua = Vec3::new(0.0, 1.30, 0.0);
        coll.rla = Vec3::new(0.20, 1.30, 0.0);
        coll.rha = Vec3::new(0.40, 1.30, 0.0);
        let mat = Mat4::IDENTITY;

        // Settle at 24 FPS first
        for i in 0..15 {
            sim.step(1.0 / 24.0, Vec3::new(0.0, -9.8, 0.0), &[mat], &coll, i == 0, None);
        }
        // Switch abruptly to 60 FPS while swinging the arm capsule upward into the sleeve
        for f in 0..30 {
            let lift = (f as f32) * 0.008;
            coll.rla.y = 1.30 + lift;
            coll.rha.y = 1.30 + lift * 1.4;
            sim.step(1.0 / 60.0, Vec3::new(0.0, -9.8, 0.0), &[mat], &coll, false, None);
            for p in 0..sim.n_part {
                assert!(
                    sim.pos[p].y <= 1.30 + lift * 1.4 + 0.08,
                    "sleeve particle {p} flew upward at frame {f}: y={}",
                    sim.pos[p].y
                );
            }
        }
    }
}
