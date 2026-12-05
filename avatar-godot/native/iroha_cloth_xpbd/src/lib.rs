mod xpbd;

use godot::prelude::*;
use xpbd::{ClothSim, ClothZone, FrameColliders, Mat3x4, Vec3};

struct IrohaClothExtension;

#[gdextension]
unsafe impl ExtensionLibrary for IrohaClothExtension {}

#[inline(always)]
fn to_vec3(v: Vector3) -> Vec3 {
    Vec3::new(v.x, v.y, v.z)
}

#[inline(always)]
fn from_vec3(v: Vec3) -> Vector3 {
    Vector3::new(v.x, v.y, v.z)
}

fn parse_colliders(coll_pts: &[Vector3], coll_flags: i32) -> FrameColliders {
    if coll_pts.len() < 23 {
        return FrameColliders::default();
    }
    FrameColliders {
        has_torso: (coll_flags & (1 << 0)) != 0,
        torso_a: to_vec3(coll_pts[0]),
        torso_b: to_vec3(coll_pts[1]),
        has_head: (coll_flags & (1 << 1)) != 0,
        head_c: to_vec3(coll_pts[2]),
        has_lu: (coll_flags & (1 << 2)) != 0,
        lua: to_vec3(coll_pts[3]),
        lla: to_vec3(coll_pts[4]),
        has_lh: (coll_flags & (1 << 3)) != 0,
        lha: to_vec3(coll_pts[5]),
        has_ru: (coll_flags & (1 << 4)) != 0,
        rua: to_vec3(coll_pts[6]),
        rla: to_vec3(coll_pts[7]),
        has_rh: (coll_flags & (1 << 5)) != 0,
        rha: to_vec3(coll_pts[8]),
        has_ll: (coll_flags & (1 << 6)) != 0,
        lla_leg: to_vec3(coll_pts[9]),
        llb_leg: to_vec3(coll_pts[10]),
        has_rl: (coll_flags & (1 << 7)) != 0,
        rla_leg: to_vec3(coll_pts[11]),
        rlb_leg: to_vec3(coll_pts[12]),
        has_pelvis: (coll_flags & (1 << 8)) != 0,
        hips_p: to_vec3(coll_pts[13]),
        spine_p: to_vec3(coll_pts[14]),
        check_keytar: (coll_flags & (1 << 9)) != 0,
        kt_bx: to_vec3(coll_pts[15]),
        kt_by: to_vec3(coll_pts[16]),
        kt_bz: to_vec3(coll_pts[17]),
        kt_orig: to_vec3(coll_pts[18]),
        kt_body_c: to_vec3(coll_pts[19]),
        kt_body_h: to_vec3(coll_pts[20]),
        kt_neck_c: to_vec3(coll_pts[21]),
        kt_neck_h: to_vec3(coll_pts[22]),
    }
}

#[derive(GodotClass)]
#[class(init, base=RefCounted)]
pub struct IrohaClothSolver {
    base: Base<RefCounted>,
    zone: Option<ClothZone>,
    rest_pos: Vec<Vec3>,
    pin: Vec<f32>,
    max_tether: Vec<f32>,
    arm_side: Vec<i32>,
    part_bones: Vec<[u32; 4]>,
    part_weights: Vec<[f32; 4]>,
    sim: Option<ClothSim>,
    bone_mats_buf: Vec<Mat3x4>,
}

#[godot_api]
impl IrohaClothSolver {
    #[func]
    pub fn configure_particles(
        &mut self,
        zone: GString,
        rest_pos: PackedVector3Array,
        pin: PackedFloat32Array,
        max_tether: PackedFloat32Array,
        arm_side: PackedInt32Array,
        part_bones_local: PackedInt32Array,
        part_weights: PackedFloat32Array,
    ) -> bool {
        let n_part = rest_pos.len();
        if n_part == 0
            || pin.len() != n_part
            || max_tether.len() != n_part
            || arm_side.len() != n_part
            || part_bones_local.len() != n_part * 4
            || part_weights.len() != n_part * 4
        {
            return false;
        }
        self.zone = Some(if zone.to_string() == "sleeves" {
            ClothZone::Sleeves
        } else {
            ClothZone::Skirt
        });
        self.rest_pos = rest_pos.as_slice().iter().map(|&v| to_vec3(v)).collect();
        self.pin = pin.as_slice().to_vec();
        self.max_tether = max_tether.as_slice().to_vec();
        self.arm_side = arm_side.as_slice().to_vec();

        let pb_s = part_bones_local.as_slice();
        let pw_s = part_weights.as_slice();
        self.part_bones = Vec::with_capacity(n_part);
        self.part_weights = Vec::with_capacity(n_part);
        for i in 0..n_part {
            let off = i * 4;
            self.part_bones.push([
                pb_s[off].max(0) as u32,
                pb_s[off + 1].max(0) as u32,
                pb_s[off + 2].max(0) as u32,
                pb_s[off + 3].max(0) as u32,
            ]);
            self.part_weights.push([pw_s[off], pw_s[off + 1], pw_s[off + 2], pw_s[off + 3]]);
        }
        true
    }

    #[allow(clippy::too_many_arguments)]
    #[func]
    pub fn configure_topology(
        &mut self,
        edge_a: PackedInt32Array,
        edge_b: PackedInt32Array,
        edge_len: PackedFloat32Array,
        bend_a: PackedInt32Array,
        bend_b: PackedInt32Array,
        bend_len: PackedFloat32Array,
        norm_tris: PackedInt32Array,
        all_tris: PackedInt32Array,
        surf_v2p_flat: PackedInt32Array,
        surf_counts: PackedInt32Array,
    ) -> bool {
        let Some(z) = self.zone else {
            return false;
        };
        if self.rest_pos.is_empty() {
            return false;
        }

        let ea = edge_a.as_slice();
        let eb = edge_b.as_slice();
        let el = edge_len.as_slice();
        let mut edges = Vec::with_capacity(ea.len().min(eb.len()).min(el.len()));
        for i in 0..edges.capacity() {
            edges.push((ea[i] as u32, eb[i] as u32, el[i]));
        }

        let ba = bend_a.as_slice();
        let bb = bend_b.as_slice();
        let bl = bend_len.as_slice();
        let mut bends = Vec::with_capacity(ba.len().min(bb.len()).min(bl.len()));
        for i in 0..bends.capacity() {
            bends.push((ba[i] as u32, bb[i] as u32, bl[i]));
        }

        let nt_s = norm_tris.as_slice();
        let mut n_tris = Vec::with_capacity(nt_s.len() / 3);
        for chunk in nt_s.chunks_exact(3) {
            n_tris.push([chunk[0] as u32, chunk[1] as u32, chunk[2] as u32]);
        }

        let at_s = all_tris.as_slice();
        let mut a_tris = Vec::with_capacity(at_s.len() / 3);
        for chunk in at_s.chunks_exact(3) {
            a_tris.push([chunk[0] as u32, chunk[1] as u32, chunk[2] as u32]);
        }

        let flat_s = surf_v2p_flat.as_slice();
        let mut surf_v2p = Vec::with_capacity(surf_counts.len());
        let mut cursor = 0usize;
        for &cnt in surf_counts.as_slice() {
            let c = cnt.max(0) as usize;
            let end = (cursor + c).min(flat_s.len());
            surf_v2p.push(flat_s[cursor..end].iter().map(|&x| x.max(0) as u32).collect());
            cursor = end;
        }

        self.sim = Some(ClothSim::new(
            z,
            std::mem::take(&mut self.rest_pos),
            std::mem::take(&mut self.pin),
            std::mem::take(&mut self.max_tether),
            std::mem::take(&mut self.arm_side),
            std::mem::take(&mut self.part_bones),
            std::mem::take(&mut self.part_weights),
            edges,
            bends,
            n_tris,
            a_tris,
            surf_v2p,
        ));
        true
    }

    #[func]
    pub fn step_sim(
        &mut self,
        dt: f32,
        g_skel: Vector3,
        bone_mats_flat: PackedFloat32Array,
        coll_pts: PackedVector3Array,
        coll_flags: i32,
        reset_pose: bool,
        upload_mesh: bool,
    ) {
        let Some(sim) = self.sim.as_mut() else {
            return;
        };
        let bm_s = bone_mats_flat.as_slice();
        let n_b = bm_s.len() / 12;
        self.bone_mats_buf.clear();
        self.bone_mats_buf.reserve(n_b);
        for i in 0..n_b {
            let off = i * 12;
            let mut m = [0.0_f32; 12];
            m.copy_from_slice(&bm_s[off..off + 12]);
            self.bone_mats_buf.push(Mat3x4 { m });
        }
        let coll = parse_colliders(coll_pts.as_slice(), coll_flags);
        sim.step(dt, to_vec3(g_skel), &self.bone_mats_buf, &coll, reset_pose, upload_mesh, None);
    }

    #[func]
    pub fn get_surface_vertices(&self, surf_idx: i32) -> PackedVector3Array {
        let Some(sim) = self.sim.as_ref() else {
            return PackedVector3Array::new();
        };
        let idx = surf_idx.max(0) as usize;
        if idx >= sim.out_vs.len() {
            return PackedVector3Array::new();
        }
        sim.out_vs[idx].iter().map(|&v| from_vec3(v)).collect()
    }

    #[func]
    pub fn get_surface_normals(&self, surf_idx: i32) -> PackedVector3Array {
        let Some(sim) = self.sim.as_ref() else {
            return PackedVector3Array::new();
        };
        let idx = surf_idx.max(0) as usize;
        if idx >= sim.out_ns.len() {
            return PackedVector3Array::new();
        }
        sim.out_ns[idx].iter().map(|&v| from_vec3(v)).collect()
    }

    #[func]
    pub fn measure_max_penetration(
        &self,
        coll_pts: PackedVector3Array,
        coll_flags: i32,
    ) -> PackedFloat32Array {
        let Some(sim) = self.sim.as_ref() else {
            return PackedFloat32Array::from(&[0.0, 0.0, 0.0, 0.0, 0.0][..]);
        };
        let coll = parse_colliders(coll_pts.as_slice(), coll_flags);
        let res = sim.measure_max_penetration(&coll);
        PackedFloat32Array::from(&res[..])
    }

    #[func]
    pub fn measure_softness(&self) -> PackedFloat32Array {
        let Some(sim) = self.sim.as_ref() else {
            return PackedFloat32Array::from(&[0.0, 0.0, 0.0][..]);
        };
        let res = sim.measure_softness();
        PackedFloat32Array::from(&res[..])
    }
}
