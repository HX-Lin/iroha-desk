use glam::{Mat3, Quat, Vec3};
use serde_json::Value;

use crate::vrm::{KeytarMode, VrmAvatar};

#[derive(Clone, Debug)]
pub struct SpringCollider {
    pub node: usize,
    pub offset: Vec3,
    pub radius: f32,
    pub is_capsule: bool,
    pub tail: Vec3,
}

#[derive(Clone, Debug)]
struct SpringChain {
    bone_node: usize,
    child_node: Option<usize>,
    local_dir: Vec3,
    bone_len: f32,
    rest_local_rot: Quat,
    prev_tail: Vec3,
    curr_tail: Vec3,
}

#[derive(Clone, Debug)]
struct SpringGroup {
    #[allow(dead_code)]
    comment: String,
    stiffness: f32,
    drag_force: f32,
    gravity_power: f32,
    gravity_dir: Vec3,
    hit_radius: f32,
    max_angle_rad: Option<f32>,
    chains: Vec<SpringChain>,
    collider_group_indices: Vec<usize>,
}

pub struct SpringBoneSim {
    collider_groups: Vec<Vec<SpringCollider>>,
    keytar_group_idx: Option<usize>,
    groups: Vec<SpringGroup>,
    using_forma_keytar: bool,
    keytar_snug_z: f32,
}

fn parse_vec3_obj(v: Option<&Value>, default: Vec3) -> Vec3 {
    let Some(obj) = v.and_then(|x| x.as_object()) else {
        return default;
    };
    Vec3::new(
        obj.get("x").and_then(|n| n.as_f64()).unwrap_or(default.x as f64) as f32,
        obj.get("y").and_then(|n| n.as_f64()).unwrap_or(default.y as f64) as f32,
        obj.get("z").and_then(|n| n.as_f64()).unwrap_or(default.z as f64) as f32,
    )
}

fn closest_point_on_segment(p: Vec3, a: Vec3, b: Vec3) -> Vec3 {
    let ab = b - a;
    let len_sq = ab.length_squared();
    if len_sq < 1e-10 {
        return a;
    }
    let t = ((p - a).dot(ab) / len_sq).clamp(0.0, 1.0);
    a + ab * t
}

impl SpringBoneSim {
    pub fn from_vrm(avatar: &VrmAvatar) -> Self {
        let sa = &avatar.secondary_anim_json;
        let mut collider_groups: Vec<Vec<SpringCollider>> = Vec::new();

        if let Some(cgs) = sa.get("colliderGroups").and_then(|v| v.as_array()) {
            for cg in cgs {
                let node = cg.get("node").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
                let mut cols = Vec::new();
                if node < avatar.global_pose.len() {
                    if let Some(arr) = cg.get("colliders").and_then(|v| v.as_array()) {
                        for c in arr {
                            let offset = parse_vec3_obj(c.get("offset"), Vec3::ZERO);
                            let radius = c.get("radius").and_then(|v| v.as_f64()).unwrap_or(0.03) as f32;
                            cols.push(SpringCollider {
                                node,
                                offset,
                                radius,
                                is_capsule: false,
                                tail: Vec3::ZERO,
                            });
                        }
                    }
                }
                collider_groups.push(cols);
            }
        }

        // Torso shield colliders (ported from IrohaController.gd _patch_vrm_spring_colliders)
        let mut torso_shield = Vec::new();
        let make_col = |bkey: &str, offset: Vec3, radius: f32, is_capsule: bool, tail: Vec3| -> Option<SpringCollider> {
            avatar.bone_idx.get(bkey).copied().map(|node| SpringCollider {
                node,
                offset,
                radius,
                is_capsule,
                tail,
            })
        };
        for spec in [
            ("Hips", Vec3::new(0.0, 0.01, 0.005), 0.108),
            ("Spine", Vec3::new(0.0, 0.04, -0.010), 0.104),
            ("Chest", Vec3::new(0.0, 0.04, -0.015), 0.104),
            ("UpperChest", Vec3::new(0.0, 0.03, -0.005), 0.096),
        ] {
            if let Some(c) = make_col(spec.0, spec.1, spec.2, false, Vec3::ZERO) {
                torso_shield.push(c);
            }
        }
        let torso_idx = if !torso_shield.is_empty() {
            let idx = collider_groups.len();
            collider_groups.push(torso_shield);
            Some(idx)
        } else {
            None
        };

        // Dedicated rear skirt/pelvis shield for FoxTail so tail drapes cleanly behind skirt
        let mut tail_skirt_shield = Vec::new();
        for spec in [
            ("Hips", Vec3::new(0.0, -0.12, 0.03), 0.118),
            ("Hips", Vec3::new(0.0, -0.24, 0.03), 0.125),
            ("Spine", Vec3::new(0.0, 0.03, 0.01), 0.106),
        ] {
            if let Some(c) = make_col(spec.0, spec.1, spec.2, false, Vec3::ZERO) {
                tail_skirt_shield.push(c);
            }
        }
        let tail_skirt_idx = if !tail_skirt_shield.is_empty() {
            let idx = collider_groups.len();
            collider_groups.push(tail_skirt_shield);
            Some(idx)
        } else {
            None
        };

        // Snug neck/collar shield for Hair & HoodString without any oversized Head sphere
        let mut neck_collar_shield = Vec::new();
        for spec in [
            ("Neck", Vec3::new(0.0, 0.015, 0.005), 0.052),
            ("UpperChest", Vec3::new(0.0, 0.07, -0.01), 0.088),
        ] {
            if let Some(c) = make_col(spec.0, spec.1, spec.2, false, Vec3::ZERO) {
                neck_collar_shield.push(c);
            }
        }
        let neck_collar_idx = if !neck_collar_shield.is_empty() {
            let idx = collider_groups.len();
            collider_groups.push(neck_collar_shield);
            Some(idx)
        } else {
            None
        };

        // Leg shield capsules
        let mut leg_shield = Vec::new();
        for bkey in ["LeftUpperLeg", "RightUpperLeg"] {
            if let Some(c) = make_col(bkey, Vec3::new(0.0, -0.04, 0.0), 0.085, true, Vec3::new(0.0, -0.34, 0.0)) {
                leg_shield.push(c);
            }
        }
        let leg_idx = if !leg_shield.is_empty() {
            let idx = collider_groups.len();
            collider_groups.push(leg_shield);
            Some(idx)
        } else {
            None
        };

        // Arm shield capsules so WideSleeves drape cleanly around arms without clipping
        let mut arm_shield = Vec::new();
        for (parent_key, child_key, r) in [
            ("LeftUpperArm", "LeftLowerArm", 0.048_f32),
            ("LeftLowerArm", "LeftHand", 0.044_f32),
            ("RightUpperArm", "RightLowerArm", 0.048_f32),
            ("RightLowerArm", "RightHand", 0.044_f32),
        ] {
            if let (Some(&pn), Some(&cn)) = (avatar.bone_idx.get(parent_key), avatar.bone_idx.get(child_key)) {
                arm_shield.push(SpringCollider {
                    node: pn,
                    offset: Vec3::ZERO,
                    radius: r,
                    is_capsule: true,
                    tail: avatar.node_t[cn],
                });
            }
        }
        let arm_idx = if !arm_shield.is_empty() {
            let idx = collider_groups.len();
            collider_groups.push(arm_shield);
            Some(idx)
        } else {
            None
        };

        // Dynamic Keytar shield colliders on Spine
        let keytar_group_idx = if (!avatar.keytar_prims.is_empty() || avatar.using_forma_keytar)
            && avatar.bone_idx.contains_key("Spine")
        {
            let sp = avatar.bone_idx["Spine"];
            let kz = if avatar.using_forma_keytar { -0.172 } else { -0.23 + avatar.keytar_snug_z };
            let kt_cols = vec![
                SpringCollider {
                    node: sp,
                    offset: Vec3::new(-0.46, if avatar.using_forma_keytar { 0.12 } else { 0.14 }, kz),
                    radius: if avatar.using_forma_keytar { 0.046 } else { 0.058 },
                    is_capsule: false,
                    tail: Vec3::ZERO,
                },
                SpringCollider {
                    node: sp,
                    offset: Vec3::new(-0.22, 0.06, kz),
                    radius: if avatar.using_forma_keytar { 0.068 } else { 0.092 },
                    is_capsule: false,
                    tail: Vec3::ZERO,
                },
                SpringCollider {
                    node: sp,
                    offset: Vec3::new(0.03, -0.01, kz),
                    radius: if avatar.using_forma_keytar { 0.088 } else { 0.115 },
                    is_capsule: false,
                    tail: Vec3::ZERO,
                },
                SpringCollider {
                    node: sp,
                    offset: Vec3::new(0.24, -0.05, kz),
                    radius: if avatar.using_forma_keytar { 0.080 } else { 0.105 },
                    is_capsule: false,
                    tail: Vec3::ZERO,
                },
            ];
            let idx = collider_groups.len();
            collider_groups.push(kt_cols);
            Some(idx)
        } else {
            None
        };

        let mut groups = Vec::new();
        if let Some(bgs) = sa.get("boneGroups").and_then(|v| v.as_array()) {
            for bg in bgs {
                let comment = bg.get("comment").and_then(|v| v.as_str()).unwrap_or("").to_string();
                let tag = comment.to_lowercase();
                // Skip SoftSkirt when driven by XPBD cloth sim
                if tag.contains("skirt") && avatar.skirt_sim.is_some() && !tag.contains("coat") {
                    continue;
                }

                let mut stiffness = bg
                    .get("stiffiness")
                    .or_else(|| bg.get("stiffness"))
                    .and_then(|v| v.as_f64())
                    .unwrap_or(0.6) as f32;
                let mut drag_force = bg.get("dragForce").and_then(|v| v.as_f64()).unwrap_or(0.4) as f32;
                let mut gravity_power = bg.get("gravityPower").and_then(|v| v.as_f64()).unwrap_or(0.0) as f32;
                let mut gravity_dir = parse_vec3_obj(bg.get("gravityDir"), Vec3::NEG_Y).normalize_or(Vec3::NEG_Y);
                let mut hit_radius = bg.get("hitRadius").and_then(|v| v.as_f64()).unwrap_or(0.02) as f32;

                let mut max_angle_rad = None;
                if tag.contains("tail") {
                    stiffness = stiffness.max(1.8);
                    drag_force = drag_force.max(0.75).min(0.95);
                    gravity_power = gravity_power.max(0.18);
                    gravity_dir = Vec3::new(0.0, -0.22, 0.975).normalize();
                    hit_radius = hit_radius.max(0.045);
                } else if tag.contains("widesleeve") {
                    // Soft kimono drape: preserve JSON stiffness/gravityPower so sleeves hang naturally
                    drag_force = drag_force.clamp(0.35, 0.70);
                    max_angle_rad = Some(65.0_f32.to_radians());
                } else if tag.contains("upperarm") || tag.contains("sleeve") {
                    stiffness = stiffness.max(1.35);
                    drag_force = drag_force.max(0.65);
                }

                let mut cg_indices: Vec<usize> = bg
                    .get("colliderGroups")
                    .and_then(|v| v.as_array())
                    .map(|arr| {
                        arr.iter()
                            .filter_map(|x| x.as_u64().map(|u| u as usize))
                            .filter(|&i| i < collider_groups.len())
                            .collect()
                    })
                    .unwrap_or_default();

                if tag.contains("hair") || tag.contains("hoodstring") {
                    if let Some(ni) = neck_collar_idx {
                        if !cg_indices.contains(&ni) {
                            cg_indices.push(ni);
                        }
                    }
                } else if tag.contains("tail") {
                    if let Some(tsi) = tail_skirt_idx {
                        if !cg_indices.contains(&tsi) {
                            cg_indices.push(tsi);
                        }
                    }
                } else if !tag.contains("ear") && !tag.contains("hood") {
                    if let Some(ti) = torso_idx {
                        if !cg_indices.contains(&ti) {
                            cg_indices.push(ti);
                        }
                    }
                }
                if !tag.contains("hood") && !tag.contains("ear") && !tag.contains("hair") {
                    if let Some(ki) = keytar_group_idx {
                        if !cg_indices.contains(&ki) {
                            cg_indices.push(ki);
                        }
                    }
                }
                if (tag.contains("tail") || tag.contains("upperarm") || tag.contains("sleeve") || tag.contains("coat"))
                    && leg_idx.is_some()
                {
                    let li = leg_idx.unwrap();
                    if !cg_indices.contains(&li) {
                        cg_indices.push(li);
                    }
                }
                if tag.contains("widesleeve")
                    || tag.contains("hair")
                    || tag.contains("tail")
                    || tag.contains("upperarm")
                    || tag.contains("coat")
                {
                    if let Some(ai) = arm_idx {
                        if !cg_indices.contains(&ai) {
                            cg_indices.push(ai);
                        }
                    }
                }

                let root_bones: Vec<usize> = bg
                    .get("bones")
                    .and_then(|v| v.as_array())
                    .map(|arr| {
                        arr.iter()
                            .filter_map(|x| x.as_u64().map(|u| u as usize))
                            .filter(|&n| n < avatar.global_pose.len())
                            .collect()
                    })
                    .unwrap_or_default();

                let mut chains = Vec::new();
                for root_n in root_bones {
                    Self::collect_chain(avatar, root_n, &mut chains);
                }
                if !chains.is_empty() {
                    groups.push(SpringGroup {
                        comment,
                        stiffness,
                        drag_force: drag_force.clamp(0.0, 0.95),
                        gravity_power,
                        gravity_dir,
                        hit_radius,
                        max_angle_rad,
                        chains,
                        collider_group_indices: cg_indices,
                    });
                }
            }
        }

        let mut sim = Self {
            collider_groups,
            keytar_group_idx,
            groups,
            using_forma_keytar: avatar.using_forma_keytar,
            keytar_snug_z: avatar.keytar_snug_z,
        };
        sim.update_keytar_colliders(avatar.keytar_mode);
        sim
    }

    fn collect_chain(avatar: &VrmAvatar, node: usize, out: &mut Vec<SpringChain>) {
        let children = &avatar.node_children[node];
        let pos = avatar.global_rest[node].w_axis.truncate();
        if children.is_empty() {
            // Leaf spring bone: extrapolate virtual tail along bone's local -Y or parent->node vector
            let parent_dir = if let Some(pi) = avatar.node_parent[node] {
                let ppos = avatar.global_rest[pi].w_axis.truncate();
                (pos - ppos).normalize_or(Vec3::NEG_Y)
            } else {
                Vec3::NEG_Y
            };
            let bone_len = 0.07_f32;
            let parent_rot = Mat3::from_mat4(avatar.global_rest[node]);
            let local_dir = (parent_rot.transpose() * parent_dir).normalize_or(Vec3::NEG_Y);
            let tail_world = pos + parent_dir * bone_len;
            out.push(SpringChain {
                bone_node: node,
                child_node: None,
                local_dir,
                bone_len,
                rest_local_rot: avatar.node_rest_r[node],
                prev_tail: tail_world,
                curr_tail: tail_world,
            });
            return;
        }

        for &ch in children {
            let ch_pos = avatar.global_rest[ch].w_axis.truncate();
            let diff = ch_pos - pos;
            let bone_len = diff.length().max(0.005);
            let node_rot = Mat3::from_mat4(avatar.global_rest[node]);
            let local_dir = (node_rot.transpose() * diff.normalize_or(Vec3::NEG_Y)).normalize_or(Vec3::NEG_Y);
            out.push(SpringChain {
                bone_node: node,
                child_node: Some(ch),
                local_dir,
                bone_len,
                rest_local_rot: avatar.node_rest_r[node],
                prev_tail: ch_pos,
                curr_tail: ch_pos,
            });
            Self::collect_chain(avatar, ch, out);
        }
    }

    pub fn update_keytar_colliders(&mut self, mode: KeytarMode) {
        let Some(kidx) = self.keytar_group_idx else {
            return;
        };
        let kz = if self.using_forma_keytar { -0.172 } else { -0.23 + self.keytar_snug_z };
        let front_defs = [
            (Vec3::new(-0.46, if self.using_forma_keytar { 0.12 } else { 0.14 }, kz), if self.using_forma_keytar { 0.046 } else { 0.058 }),
            (Vec3::new(-0.22, 0.06, kz), if self.using_forma_keytar { 0.068 } else { 0.092 }),
            (Vec3::new(0.03, -0.01, kz), if self.using_forma_keytar { 0.088 } else { 0.115 }),
            (Vec3::new(0.24, -0.05, kz), if self.using_forma_keytar { 0.080 } else { 0.105 }),
        ];
        if let Some(cols) = self.collider_groups.get_mut(kidx) {
            for (c, (p, r)) in cols.iter_mut().zip(front_defs.iter()) {
                match mode {
                    KeytarMode::Front => {
                        c.offset = *p;
                        c.radius = *r;
                    }
                    KeytarMode::Back => {
                        c.offset = if self.using_forma_keytar {
                            Vec3::new(-p.x, p.y + 0.06, -p.z + 0.03)
                        } else {
                            Vec3::new(-p.x, p.y - 0.06, -p.z + 0.06)
                        };
                        c.radius = *r;
                    }
                    KeytarMode::Stand | KeytarMode::Hidden => {
                        c.offset = Vec3::new(0.0, -5.0, 0.0);
                        c.radius = 0.001;
                    }
                }
            }
        }
    }

    pub fn reset(&mut self, avatar: &VrmAvatar) {
        for g in &mut self.groups {
            for ch in &mut g.chains {
                let head = avatar.global_pose[ch.bone_node].w_axis.truncate();
                let tail = if let Some(cn) = ch.child_node {
                    avatar.global_pose[cn].w_axis.truncate()
                } else {
                    let r = Mat3::from_mat4(avatar.global_pose[ch.bone_node]);
                    head + (r * ch.local_dir) * ch.bone_len
                };
                ch.curr_tail = tail;
                ch.prev_tail = tail;
            }
        }
    }

    pub fn step(&mut self, avatar: &mut VrmAvatar, dt: f32, keytar_mode: KeytarMode) {
        if self.groups.is_empty() {
            return;
        }
        self.update_keytar_colliders(keytar_mode);
        let dt_clamped = dt.clamp(1e-4, 1.0 / 30.0);
        let substeps = if dt_clamped > 1.0 / 60.0 { 2 } else { 1 };
        let sub_dt = dt_clamped / (substeps as f32);

        // Precompute world-space collider positions for this frame
        let mut world_cols: Vec<Vec<(Vec3, Vec3, f32, bool)>> = Vec::with_capacity(self.collider_groups.len());
        for cg in &self.collider_groups {
            let mut list = Vec::with_capacity(cg.len());
            for c in cg {
                let m = avatar.global_pose[c.node];
                let a = m.transform_point3(c.offset);
                let b = if c.is_capsule { m.transform_point3(c.tail) } else { a };
                list.push((a, b, c.radius, c.is_capsule));
            }
            world_cols.push(list);
        }

        let kt_obb_frame = avatar.keytar_tilted_frame_skel();
        let kt_obb_inv = kt_obb_frame.map(|m| m.inverse());
        let kt_obbs = avatar.keytar_obb_defs();

        for _ in 0..substeps {
            for g in &mut self.groups {
                let drag = g.drag_force.clamp(0.0, 0.95);
                let stiffness = g.stiffness * sub_dt * 12.0;
                let external = g.gravity_dir * (g.gravity_power * sub_dt * sub_dt * 9.8);
                let tag_l = g.comment.to_lowercase();
                let check_kt_obb = !tag_l.contains("hood")
                    && (tag_l.contains("widesleeve")
                        || self
                            .keytar_group_idx
                            .map(|ki| g.collider_group_indices.contains(&ki))
                            .unwrap_or(false));

                let is_tail = tag_l.contains("tail");
                for (ci, ch) in g.chains.iter_mut().enumerate() {
                    let parent_mat = if let Some(pi) = avatar.node_parent[ch.bone_node] {
                        avatar.global_pose[pi]
                    } else {
                        glam::Mat4::IDENTITY
                    };
                    let head_pos = parent_mat.transform_point3(avatar.node_t[ch.bone_node]);
                    let parent_rot = Quat::from_mat4(&parent_mat).normalize();
                    let rest_world_rot = (parent_rot * ch.rest_local_rot).normalize();
                    let rest_dir = (rest_world_rot * ch.local_dir).normalize_or(Vec3::NEG_Y);

                    let vel = (ch.curr_tail - ch.prev_tail) * (1.0 - drag);
                    let mut next_tail = ch.curr_tail + vel + rest_dir * (stiffness * ch.bone_len) + external;

                    // Length constraint
                    let dir = (next_tail - head_pos).normalize_or(rest_dir);
                    next_tail = head_pos + dir * ch.bone_len;

                    // Collider pushout (skip tail root inside Hips so child segments drape cleanly behind skirt)
                    if !(is_tail && ci == 0) {
                        for &cgi in &g.collider_group_indices {
                            if let Some(cols) = world_cols.get(cgi) {
                                for &(ca, cb, crad, is_cap) in cols {
                                    let r_sum = crad + g.hit_radius;
                                    let c_pt = if is_cap { closest_point_on_segment(next_tail, ca, cb) } else { ca };
                                    let diff = next_tail - c_pt;
                                    let d2 = diff.length_squared();
                                    if d2 < r_sum * r_sum {
                                        let push_dir = if d2 > 1e-10 { diff / d2.sqrt() } else { Vec3::Y };
                                        next_tail = c_pt + push_dir * r_sum;
                                        next_tail = head_pos + (next_tail - head_pos).normalize_or(rest_dir) * ch.bone_len;
                                    }
                                }
                            }
                        }
                    }

                    // Exact tilted Keytar OBB pushout for WideSleeves & SpringBone chains
                    if check_kt_obb {
                        if let (Some(kt_m), Some(kt_inv)) = (kt_obb_frame, kt_obb_inv) {
                            let head_k = kt_inv.transform_point3(head_pos);
                            let tail_k = kt_inv.transform_point3(next_tail);
                            let margin = g.hit_radius + 0.018;
                            let prefer_front = head_k.z < kt_obbs[0].0.z;
                            let pushed_k = crate::vrm::push_out_of_keytar_pair(
                                tail_k,
                                kt_obbs,
                                margin,
                                prefer_front,
                            );
                            if pushed_k != tail_k {
                                let mut cand = kt_m.transform_point3(pushed_k);
                                if g.comment.to_lowercase().contains("widesleeve")
                                    && cand.y > head_pos.y + 0.025
                                {
                                    // Never flip a hanging kimono sleeve upward above its root
                                    cand.y = head_pos.y - 0.01;
                                }
                                next_tail = head_pos + (cand - head_pos).normalize_or(rest_dir) * ch.bone_len;
                            }
                        }
                    }

                    if !next_tail.is_finite() {
                        next_tail = head_pos + rest_dir * ch.bone_len;
                    }

                    if let Some(max_ang) = g.max_angle_rad {
                        let cur_dir = (next_tail - head_pos).normalize_or(rest_dir);
                        let cos_a = rest_dir.dot(cur_dir).clamp(-1.0, 1.0);
                        let ang = cos_a.acos();
                        if ang > max_ang {
                            let axis = rest_dir.cross(cur_dir);
                            let clamped_dir = if axis.length_squared() > 1e-10 {
                                (Quat::from_axis_angle(axis.normalize(), max_ang) * rest_dir).normalize()
                            } else {
                                rest_dir
                            };
                            next_tail = head_pos + clamped_dir * ch.bone_len;
                        }
                    }
                    if g.comment.to_lowercase().contains("widesleeve") && next_tail.y > head_pos.y + 0.03 {
                        next_tail.y = head_pos.y - 0.01;
                        next_tail = head_pos + (next_tail - head_pos).normalize_or(rest_dir) * ch.bone_len;
                    }

                    ch.prev_tail = ch.curr_tail;
                    ch.curr_tail = next_tail;

                    // Apply rotation back to avatar node_r & propagate global_pose down this bone
                    let target_dir = (next_tail - head_pos).normalize_or(rest_dir);
                    let delta_world = Quat::from_rotation_arc(rest_dir, target_dir);
                    let world_rot = (delta_world * rest_world_rot).normalize();
                    let local_rot = (parent_rot.inverse() * world_rot).normalize();
                    avatar.node_r[ch.bone_node] = local_rot;

                    let local_m = glam::Mat4::from_scale_rotation_translation(
                        avatar.node_s[ch.bone_node],
                        local_rot,
                        avatar.node_t[ch.bone_node],
                    );
                    avatar.global_pose[ch.bone_node] = parent_mat * local_m;
                    if let Some(cn) = ch.child_node {
                        let c_local = glam::Mat4::from_scale_rotation_translation(
                            avatar.node_s[cn],
                            avatar.node_r[cn],
                            avatar.node_t[cn],
                        );
                        avatar.global_pose[cn] = avatar.global_pose[ch.bone_node] * c_local;
                    }
                }

                // Pairwise Left-sleeve <-> Right-sleeve repulsion for WideSleeves
                if g.comment.to_lowercase().contains("widesleeve") && g.chains.len() >= 2 {
                    let half = g.chains.len() / 2;
                    let r_sep = 0.095_f32;
                    let r_sep2 = r_sep * r_sep;
                    for il in 0..half {
                        for ir in half..g.chains.len() {
                            let dl = g.chains[il].curr_tail - g.chains[ir].curr_tail;
                            let d2 = dl.length_squared();
                            if d2 < r_sep2 {
                                let d = d2.sqrt();
                                let dir = if d > 1e-5 { dl / d } else { Vec3::NEG_X };
                                let push = dir * (0.5 * (r_sep - d));
                                g.chains[il].curr_tail += push;
                                g.chains[ir].curr_tail -= push;
                            }
                        }
                    }
                    for ch in &mut g.chains {
                        let parent_mat = if let Some(pi) = avatar.node_parent[ch.bone_node] {
                            avatar.global_pose[pi]
                        } else {
                            glam::Mat4::IDENTITY
                        };
                        let head_pos = parent_mat.transform_point3(avatar.node_t[ch.bone_node]);
                        let parent_rot = Quat::from_mat4(&parent_mat).normalize();
                        let rest_world_rot = (parent_rot * ch.rest_local_rot).normalize();
                        let rest_dir = (rest_world_rot * ch.local_dir).normalize_or(Vec3::NEG_Y);
                        let target_dir = (ch.curr_tail - head_pos).normalize_or(rest_dir);
                        ch.curr_tail = head_pos + target_dir * ch.bone_len;
                        let delta_world = Quat::from_rotation_arc(rest_dir, target_dir);
                        let world_rot = (delta_world * rest_world_rot).normalize();
                        let local_rot = (parent_rot.inverse() * world_rot).normalize();
                        avatar.node_r[ch.bone_node] = local_rot;
                        let local_m = glam::Mat4::from_scale_rotation_translation(
                            avatar.node_s[ch.bone_node],
                            local_rot,
                            avatar.node_t[ch.bone_node],
                        );
                        avatar.global_pose[ch.bone_node] = parent_mat * local_m;
                        if let Some(cn) = ch.child_node {
                            let c_local = glam::Mat4::from_scale_rotation_translation(
                                avatar.node_s[cn],
                                avatar.node_r[cn],
                                avatar.node_t[cn],
                            );
                            avatar.global_pose[cn] = avatar.global_pose[ch.bone_node] * c_local;
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Mat4;

    #[test]
    fn spring_bone_gravity_and_collider_pushout() {
        // Build a minimal 2-node SpringGroup directly and verify collider pushout + gravity stability
        let mut group = SpringGroup {
            comment: "test_hair".into(),
            stiffness: 0.4,
            drag_force: 0.3,
            gravity_power: 1.0,
            gravity_dir: Vec3::NEG_Y,
            hit_radius: 0.02,
            max_angle_rad: None,
            chains: vec![SpringChain {
                bone_node: 0,
                child_node: None,
                local_dir: Vec3::X,
                bone_len: 0.2,
                rest_local_rot: Quat::IDENTITY,
                prev_tail: Vec3::new(0.2, 0.0, 0.0),
                curr_tail: Vec3::new(0.2, 0.0, 0.0),
            }],
            collider_group_indices: vec![0],
        };

        let parent_mat = Mat4::IDENTITY;
        let collider = (Vec3::new(0.15, -0.05, 0.0), Vec3::ZERO, 0.12_f32, false);

        for _ in 0..30 {
            let sub_dt = 1.0 / 60.0;
            let ch = &mut group.chains[0];
            let head_pos = parent_mat.w_axis.truncate();
            let rest_dir = ch.local_dir;
            let vel = (ch.curr_tail - ch.prev_tail) * (1.0 - group.drag_force);
            let mut next_tail = ch.curr_tail
                + vel
                + rest_dir * (group.stiffness * sub_dt * 12.0 * ch.bone_len)
                + group.gravity_dir * (group.gravity_power * sub_dt * sub_dt * 9.8);
            next_tail = head_pos + (next_tail - head_pos).normalize_or(rest_dir) * ch.bone_len;

            let r_sum = collider.2 + group.hit_radius;
            let diff = next_tail - collider.0;
            if diff.length() < r_sum {
                next_tail = collider.0 + diff.normalize_or(Vec3::Y) * r_sum;
                next_tail = head_pos + (next_tail - head_pos).normalize_or(rest_dir) * ch.bone_len;
            }
            ch.prev_tail = ch.curr_tail;
            ch.curr_tail = next_tail;
        }

        let tail = group.chains[0].curr_tail;
        assert!(tail.is_finite());
        assert!(tail.distance(collider.0) >= collider.2 + group.hit_radius - 0.015);
    }

    #[test]
    fn wide_sleeve_gravity_drape_and_angle_clamp() {
        let max_ang = 78.0_f32.to_radians();
        let rest_dir = Vec3::new(0.0, -0.35, 0.94).normalize();
        let mut group = SpringGroup {
            comment: "WideSleeves".into(),
            stiffness: 0.26,
            drag_force: 0.48,
            gravity_power: 1.45,
            gravity_dir: Vec3::NEG_Y,
            hit_radius: 0.024,
            max_angle_rad: Some(max_ang),
            chains: vec![SpringChain {
                bone_node: 0,
                child_node: None,
                local_dir: rest_dir,
                bone_len: 0.10,
                rest_local_rot: Quat::IDENTITY,
                prev_tail: rest_dir * 0.10,
                curr_tail: rest_dir * 0.10,
            }],
            collider_group_indices: Vec::new(),
        };

        for _ in 0..60 {
            let sub_dt = 1.0 / 60.0;
            let ch = &mut group.chains[0];
            let vel = (ch.curr_tail - ch.prev_tail) * (1.0 - group.drag_force);
            let mut next_tail = ch.curr_tail
                + vel
                + rest_dir * (group.stiffness * sub_dt * 12.0 * ch.bone_len)
                + group.gravity_dir * (group.gravity_power * sub_dt * sub_dt * 9.8);
            let cur_dir = next_tail.normalize_or(rest_dir);
            let ang = rest_dir.dot(cur_dir).clamp(-1.0, 1.0).acos();
            let clamped_dir = if ang > max_ang {
                let axis = rest_dir.cross(cur_dir).normalize();
                (Quat::from_axis_angle(axis, max_ang) * rest_dir).normalize()
            } else {
                cur_dir
            };
            next_tail = clamped_dir * ch.bone_len;
            ch.prev_tail = ch.curr_tail;
            ch.curr_tail = next_tail;
        }

        let tail = group.chains[0].curr_tail;
        assert!(tail.is_finite());
        assert!(tail.y < rest_dir.y * 0.10 - 0.02, "Sleeve should drape downward under gravity: tail={:?}", tail);
        let final_ang = rest_dir.dot(tail.normalize()).clamp(-1.0, 1.0).acos();
        assert!(final_ang <= max_ang + 1e-4, "Angle {} exceeded clamp {}", final_ang, max_ang);
    }
}
