use anyhow::{Context, Result};
use bytemuck::{Pod, Zeroable};
use glam::{Mat3, Mat4, Quat, Vec2, Vec3, Vec4};
use serde::Deserialize;
use std::collections::{HashMap, HashSet};
use std::path::Path;

use crate::cloth::{ClothSim, ClothZone, FrameColliders, SkinSurfaceColliders, Vertex};

#[derive(Clone, Debug)]
pub struct TextureData {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}

#[derive(Clone, Debug)]
pub struct MaterialDef {
    #[allow(dead_code)]
    pub name: String,
    pub base_color: Vec4,
    pub shade_color: Vec4,
    pub rim_color: Vec4,
    pub emissive_color: Vec4,
    pub shade_shift: f32,
    pub shade_toony: f32,
    pub rim_power: f32,
    pub cutoff: f32,
    pub is_pbr: bool,
    pub metallic: f32,
    pub roughness: f32,
    /// 0 = opaque, 1 = cutout, 2 = alpha blend
    pub alpha_mode: u32,
    pub main_tex: Option<usize>,
    pub shade_tex: Option<usize>,
    /// 0 = body_skin, 1 = face_skin, 2 = hair, 3 = eye/brow/lash/mouth, 4 = pbr_prop,
    /// 5 = woven_fabric, 6 = leather_obi_boots, 7 = soft_fur
    pub mat_kind: u32,
    pub outline_width: f32,
    pub rim_boost: f32,
    pub hair_spec: f32,
}

fn classify_anime_material(name: &str, alpha_mode: u32, is_pbr: bool) -> (u32, f32, f32, f32) {
    if is_pbr {
        return (4, 0.0014, 0.50, 0.0);
    }
    let n = name.to_lowercase();
    if n.contains("eye") || n.contains("brow") || n.contains("lash") || n.contains("eyeline") || n.contains("mouth") {
        return (3, 0.0, 0.0, 0.0);
    }
    if n.contains("face") && n.contains("skin") {
        return (1, 0.0012, 0.55, 0.0);
    }
    if n.contains("hair") {
        return (2, 0.0018, 1.15, 0.85);
    }
    if n.contains("body") && n.contains("skin") {
        return (0, 0.0011, 0.60, 0.0);
    }
    if n.contains("foxtail") || n.contains("catear") {
        return (7, 0.0012, 0.75, 0.0);
    }
    if n.contains("shoes") || n.contains("cloth_02") {
        return (6, 0.0011, 0.70, 0.0);
    }
    if alpha_mode == 2 {
        return (5, 0.0, 0.55, 0.0);
    }
    // Inner dark sleeve lining (CLOTH_04) and tight inner undersleeve (CLOTH without _01/_02/_03/_04/_05)
    if n.contains("tops_01_cloth_04")
        || (n.contains("tops_01_cloth")
            && !n.contains("cloth_01")
            && !n.contains("cloth_02")
            && !n.contains("cloth_03")
            && !n.contains("cloth_05"))
    {
        return (5, 0.0, 0.35, 0.0);
    }
    if n.contains("cloth") || n.contains("onepiece") || n.contains("tops") {
        return (5, 0.0008, 0.75, 0.0);
    }
    (0, 0.0016, 0.75, 0.0)
}

#[derive(Clone, Debug)]
pub struct MorphTargetData {
    pub pos_deltas: Vec<Vec3>,
    pub norm_deltas: Vec<Vec3>,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct GpuVertex {
    pub pos: [f32; 3],
    pub normal: [f32; 3],
    pub uv: [f32; 2],
    pub joints: [u16; 4],
    pub weights: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct KeytarShieldUniform {
    pub kt_world: [[f32; 4]; 4],
    pub kt_world_inv: [[f32; 4]; 4],
    pub obb0_c: [f32; 4],
    pub obb0_h: [f32; 4],
    pub obb1_c: [f32; 4],
    pub obb1_h: [f32; 4],
    pub flags: [f32; 4],
}

impl Default for KeytarShieldUniform {
    fn default() -> Self {
        Self {
            kt_world: Mat4::IDENTITY.to_cols_array_2d(),
            kt_world_inv: Mat4::IDENTITY.to_cols_array_2d(),
            obb0_c: [0.0; 4],
            obb0_h: [0.0; 4],
            obb1_c: [0.0; 4],
            obb1_h: [0.0; 4],
            flags: [0.0; 4],
        }
    }
}

#[derive(Clone, Debug)]
pub struct SkinnedPrimitive {
    #[allow(dead_code)]
    pub mesh_name: String,
    pub material_idx: usize,
    pub rest_pos: Vec<Vec3>,
    pub rest_norm: Vec<Vec3>,
    pub joints: Vec<[u16; 4]>,
    pub weights: Vec<[f32; 4]>,
    pub indices: Vec<u32>,
    pub morph_targets: Vec<MorphTargetData>,
    pub morph_sparse: Vec<Vec<(u32, Vec3, Vec3)>>,
    /// None = rigid/skinned; Some((is_sleeves, surf_idx)) = driven directly by ClothSim
    pub cloth_binding: Option<(ClothZone, usize)>,
    pub skin_idx: Option<usize>,
    pub fixed_node: Option<usize>,
    pub visible: bool,
    pub is_dynamic_vb: bool,
    pub has_morphs_static: bool,
    pub dyn_verts: Vec<Vertex>,
    pub gpu_verts: Vec<GpuVertex>,
}

#[derive(Clone, Debug)]
pub struct PropPrimitive {
    pub material_idx: usize,
    pub local_xform: Mat4,
    pub rest_pos: Vec<Vec3>,
    pub rest_norm: Vec<Vec3>,
    pub indices: Vec<u32>,
    pub dyn_verts: Vec<Vertex>,
    pub gpu_verts: Vec<GpuVertex>,
    pub is_strap: bool,
}

#[derive(Clone, Debug, Deserialize, Default)]
pub struct Keyframe {
    #[serde(default)]
    pub cum_pos: [f32; 3],
    #[serde(default)]
    pub cum_yaw_rad: f32,
    #[serde(default)]
    pub bones: HashMap<String, [f32; 4]>,
    #[serde(default)]
    pub face_bs: HashMap<String, f32>,
    #[serde(default)]
    pub gaze: [f32; 2],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KeytarMode {
    Stand,
    Front,
    Back,
    Hidden,
}

impl KeytarMode {
    pub fn from_str(s: &str) -> Self {
        match s.trim().to_lowercase().as_str() {
            "stand" => Self::Stand,
            "back" => Self::Back,
            "hidden" => Self::Hidden,
            "front" => Self::Front,
            _ => Self::Stand,
        }
    }
    #[allow(dead_code)]
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Stand => "stand",
            Self::Front => "front",
            Self::Back => "back",
            Self::Hidden => "hidden",
        }
    }
    pub fn is_worn(&self) -> bool {
        matches!(self, Self::Front | Self::Back)
    }
}

#[derive(Clone, Copy, Debug)]
pub struct KeytarStrapPhysics {
    pub s: f32,
    pub s_vel: f32,
    pub swing_pitch: f32,
    pub swing_pitch_vel: f32,
    pub swing_roll: f32,
    pub swing_roll_vel: f32,
    pub l_grip: f32,
    pub r_grip: f32,
    pub l_grip_f: f32,
    pub r_grip_f: f32,
    pub l_pinch_sp: Vec3,
    pub r_pinch_sp: Vec3,
    pub l_contact_w: f32,
    pub r_contact_w: f32,
    pub l_target_sp: Vec3,
    pub r_target_sp: Vec3,
    pub prev_l_palm_sp: Option<Vec3>,
    pub prev_r_palm_sp: Option<Vec3>,
    pub prev_spine_pos: Option<Vec3>,
    pub prev_spine_vel: Vec3,
    pub release_lock_t: f32,
}

impl Default for KeytarStrapPhysics {
    fn default() -> Self {
        Self {
            s: 0.0,
            s_vel: 0.0,
            swing_pitch: 0.0,
            swing_pitch_vel: 0.0,
            swing_roll: 0.0,
            swing_roll_vel: 0.0,
            l_grip: 0.0,
            r_grip: 0.0,
            l_grip_f: 0.5,
            r_grip_f: 0.5,
            l_pinch_sp: Vec3::ZERO,
            r_pinch_sp: Vec3::ZERO,
            l_contact_w: 0.0,
            r_contact_w: 0.0,
            l_target_sp: Vec3::ZERO,
            r_target_sp: Vec3::ZERO,
            prev_l_palm_sp: None,
            prev_r_palm_sp: None,
            prev_spine_pos: None,
            prev_spine_vel: Vec3::ZERO,
            release_lock_t: 0.0,
        }
    }
}

pub struct VrmAvatar {
    pub textures: Vec<TextureData>,
    pub materials: Vec<MaterialDef>,
    pub primitives: Vec<SkinnedPrimitive>,
    pub keytar_prims: Vec<PropPrimitive>,
    pub acc_prims: Vec<PropPrimitive>,

    #[allow(dead_code)]
    pub node_names: Vec<String>,
    pub node_parent: Vec<Option<usize>>,
    pub node_children: Vec<Vec<usize>>,
    pub node_rest_r: Vec<Quat>,
    pub node_t: Vec<Vec3>,
    pub node_r: Vec<Quat>,
    pub node_s: Vec<Vec3>,
    pub global_rest: Vec<Mat4>,
    pub global_pose: Vec<Mat4>,
    pub secondary_anim_json: serde_json::Value,

    pub skins_joints: Vec<Vec<usize>>,
    pub skins_inv_bind: Vec<Vec<Mat4>>,

    pub bone_idx: HashMap<String, usize>,
    pub rest_foot_y: f32,
    pub rest_toe_y: f32,
    pub root_pos: Vec3,
    pub root_yaw: f32,

    pub blend_map: HashMap<String, Vec<(usize, usize, f32)>>,
    pub morph_weights: Vec<Vec<f32>>,

    pub sleeve_sim: Option<ClothSim>,
    pub sleeve_active_bones: Vec<usize>,
    pub sleeve_inv_bind: Vec<Mat4>,
    pub sleeve_bone_mats: Vec<Mat4>,

    pub skirt_sim: Option<ClothSim>,
    pub skirt_active_bones: Vec<usize>,
    pub skirt_inv_bind: Vec<Mat4>,
    pub skirt_bone_mats: Vec<Mat4>,

    pub keytar_mode: KeytarMode,
    pub keytar_sling_t: f32,
    pub keytar_sling_target: f32,
    pub keytar_pickup_t: f32,
    pub keytar_pickup_target: f32,
    pub strap_phys: KeytarStrapPhysics,
    pub using_forma_keytar: bool,
    pub keytar_snug_z: f32,
    pub skin_colliders: SkinSurfaceColliders,
    pub skin_collider_samples: Vec<(usize, usize, usize)>,
    pub prev_arm_r: [Quat; 6],
    pub prev_frame_arm_r: [Quat; 6],
    pub has_prev_arm: bool,

    pub gpu_skin_offsets: Vec<usize>,
    pub gpu_prim_rigid_slot: Vec<usize>,
    pub gpu_keytar_slot: Vec<usize>,
    pub gpu_acc_slot: Vec<usize>,
    pub gpu_skin_mats: Vec<[[f32; 4]; 4]>,
    pub gpu_kt_shield: KeytarShieldUniform,
    pub morph_dirty: Vec<bool>,
    pub prev_morph_weights: Vec<Vec<f32>>,
    pub mat_shield_kinds: Vec<f32>,
}

fn normalize_human_bone_name(vrm_name: &str) -> String {
    let mut chars = vrm_name.chars();
    match chars.next() {
        Some(c) => c.to_uppercase().collect::<String>() + chars.as_str(),
        None => String::new(),
    }
}

fn infer_humanoid_bone_from_node_name(name: &str) -> Option<&'static str> {
    let n = name.trim().to_lowercase();
    let stripped = n
        .strip_prefix("j_bip_")
        .or_else(|| n.strip_prefix("mixamorig:"))
        .unwrap_or(&n);
    match stripped {
        "c_hips" | "hips" | "pelvis" | "root_hips" => Some("Hips"),
        "c_spine" | "spine" => Some("Spine"),
        "c_chest" | "chest" | "spine1" => Some("Chest"),
        "c_upperchest" | "upperchest" | "upper_chest" | "spine2" => Some("UpperChest"),
        "c_neck" | "neck" => Some("Neck"),
        "c_head" | "head" => Some("Head"),
        "l_shoulder" | "leftshoulder" | "shoulder.l" | "clavicle.l" => Some("LeftShoulder"),
        "l_upperarm" | "leftupperarm" | "leftarm" | "upper_arm.l" => Some("LeftUpperArm"),
        "l_lowerarm" | "leftlowerarm" | "leftforearm" | "forearm.l" => Some("LeftLowerArm"),
        "l_hand" | "lefthand" | "hand.l" => Some("LeftHand"),
        "r_shoulder" | "rightshoulder" | "shoulder.r" | "clavicle.r" => Some("RightShoulder"),
        "r_upperarm" | "rightupperarm" | "rightarm" | "upper_arm.r" => Some("RightUpperArm"),
        "r_lowerarm" | "rightlowerarm" | "rightforearm" | "forearm.r" => Some("RightLowerArm"),
        "r_hand" | "righthand" | "hand.r" => Some("RightHand"),
        "l_upperleg" | "leftupperleg" | "leftupleg" | "thigh.l" => Some("LeftUpperLeg"),
        "l_lowerleg" | "leftlowerleg" | "leftleg" | "shin.l" | "calf.l" => Some("LeftLowerLeg"),
        "l_foot" | "leftfoot" | "foot.l" => Some("LeftFoot"),
        "l_toebase" | "lefttoes" | "lefttoebase" | "toe.l" => Some("LeftToes"),
        "r_upperleg" | "rightupperleg" | "rightupleg" | "thigh.r" => Some("RightUpperLeg"),
        "r_lowerleg" | "rightlowerleg" | "rightleg" | "shin.r" | "calf.r" => Some("RightLowerLeg"),
        "r_foot" | "rightfoot" | "foot.r" => Some("RightFoot"),
        "r_toebase" | "righttoes" | "righttoebase" | "toe.r" => Some("RightToes"),
        _ => None,
    }
}

fn gltf_image_to_rgba(img: &gltf::image::Data) -> TextureData {
    use gltf::image::Format;
    let (w, h) = (img.width, img.height);
    let rgba = match img.format {
        Format::R8G8B8A8 => img.pixels.clone(),
        Format::R8G8B8 => {
            let mut out = Vec::with_capacity((w * h * 4) as usize);
            for c in img.pixels.chunks_exact(3) {
                out.extend_from_slice(&[c[0], c[1], c[2], 255]);
            }
            out
        }
        Format::R8G8 => {
            let mut out = Vec::with_capacity((w * h * 4) as usize);
            for c in img.pixels.chunks_exact(2) {
                out.extend_from_slice(&[c[0], c[0], c[0], c[1]]);
            }
            out
        }
        Format::R8 => {
            let mut out = Vec::with_capacity((w * h * 4) as usize);
            for &v in &img.pixels {
                out.extend_from_slice(&[v, v, v, 255]);
            }
            out
        }
        _ => vec![255; (w * h * 4) as usize],
    };
    TextureData { width: w, height: h, rgba }
}

fn parse_vec4(val: Option<&serde_json::Value>, default: Vec4) -> Vec4 {
    let Some(arr) = val.and_then(|v| v.as_array()) else {
        return default;
    };
    if arr.len() < 4 {
        return default;
    }
    Vec4::new(
        arr[0].as_f64().unwrap_or(default.x as f64) as f32,
        arr[1].as_f64().unwrap_or(default.y as f64) as f32,
        arr[2].as_f64().unwrap_or(default.z as f64) as f32,
        arr[3].as_f64().unwrap_or(default.w as f64) as f32,
    )
}

impl VrmAvatar {
    pub fn load(
        vrm_path: &Path,
        keytar_glb: Option<&Path>,
        acc_glb: Option<&Path>,
        keytar_mode: KeytarMode,
    ) -> Result<Self> {
        let (doc, buffers, images) =
            gltf::import(vrm_path).with_context(|| format!("Failed to import VRM {:?}", vrm_path))?;

        let mut textures: Vec<TextureData> = images.iter().map(gltf_image_to_rgba).collect();
        let tex_to_img: Vec<usize> = doc.textures().map(|t| t.source().index()).collect();

        // Parse root glTF JSON (extras, material extras, legacy VRM extension, mesh targetNames) + optional .physics.json
        let (vrm_json, root_extras, mat_extras_list, mesh_target_names): (
            serde_json::Value,
            serde_json::Value,
            Vec<serde_json::Value>,
            Vec<Vec<String>>,
        ) = {
            let raw_bytes = std::fs::read(vrm_path).with_context(|| format!("Failed to read {:?}", vrm_path))?;
            let root_opt: Option<serde_json::Value> = if raw_bytes.len() >= 20 && &raw_bytes[0..4] == b"glTF" {
                let jlen = u32::from_le_bytes([raw_bytes[12], raw_bytes[13], raw_bytes[14], raw_bytes[15]]) as usize;
                let end = (20 + jlen).min(raw_bytes.len());
                Some(serde_json::from_slice(&raw_bytes[20..end])?)
            } else if raw_bytes.first().map(|&b| b == b'{').unwrap_or(false) {
                Some(serde_json::from_slice(&raw_bytes)?)
            } else {
                None
            };
            if let Some(root_json) = root_opt {
                let vrm = root_json
                    .get("extensions")
                    .and_then(|e| e.get("VRM"))
                    .cloned()
                    .unwrap_or(serde_json::Value::Null);
                let rex = root_json
                    .get("extras")
                    .cloned()
                    .unwrap_or(serde_json::Value::Null);
                let mex = root_json
                    .get("materials")
                    .and_then(|m| m.as_array())
                    .map(|arr| {
                        arr.iter()
                            .map(|mat_obj| {
                                mat_obj
                                    .get("extras")
                                    .and_then(|ex| ex.get("iroha_material"))
                                    .cloned()
                                    .unwrap_or(serde_json::Value::Null)
                            })
                            .collect()
                    })
                    .unwrap_or_default();
                let tnames = root_json
                    .get("meshes")
                    .and_then(|m| m.as_array())
                    .map(|arr| {
                        arr.iter()
                            .map(|mesh_obj| {
                                mesh_obj
                                    .get("extras")
                                    .and_then(|ex| ex.get("targetNames"))
                                    .and_then(|tn| tn.as_array())
                                    .map(|list| {
                                        list.iter()
                                            .filter_map(|v| v.as_str().map(str::to_string))
                                            .collect()
                                    })
                                    .unwrap_or_default()
                            })
                            .collect()
                    })
                    .unwrap_or_default();
                (vrm, rex, mex, tnames)
            } else {
                (serde_json::Value::Null, serde_json::Value::Null, Vec::new(), Vec::new())
            }
        };

        let phys_json_path = vrm_path.with_extension("physics.json");
        let phys_json: serde_json::Value = if phys_json_path.is_file() {
            std::fs::read_to_string(&phys_json_path)
                .ok()
                .and_then(|s| serde_json::from_str(&s).ok())
                .unwrap_or(serde_json::Value::Null)
        } else {
            serde_json::Value::Null
        };

        let secondary_anim_json = phys_json
            .get("secondaryAnimation")
            .filter(|v| !v.is_null())
            .cloned()
            .or_else(|| root_extras.get("iroha_secondary").filter(|v| !v.is_null()).cloned())
            .or_else(|| vrm_json.get("secondaryAnimation").cloned())
            .unwrap_or(serde_json::Value::Null);

        let mut materials = Vec::new();
        let mtoon_props = vrm_json
            .get("materialProperties")
            .and_then(|v| v.as_array())
            .cloned()
            .unwrap_or_default();

        for (mi, gltf_mat) in doc.materials().enumerate() {
            let pbr = gltf_mat.pbr_metallic_roughness();
            let base_fac = Vec4::from_array(pbr.base_color_factor());
            let mut m = MaterialDef {
                name: gltf_mat.name().unwrap_or("").to_string(),
                base_color: base_fac,
                shade_color: base_fac * 0.78,
                rim_color: Vec4::ZERO,
                emissive_color: Vec4::new(
                    gltf_mat.emissive_factor()[0],
                    gltf_mat.emissive_factor()[1],
                    gltf_mat.emissive_factor()[2],
                    1.0,
                ),
                shade_shift: -0.05,
                shade_toony: 0.90,
                rim_power: 4.0,
                cutoff: gltf_mat.alpha_cutoff().unwrap_or(0.5),
                is_pbr: false,
                metallic: pbr.metallic_factor(),
                roughness: pbr.roughness_factor(),
                alpha_mode: match gltf_mat.alpha_mode() {
                    gltf::material::AlphaMode::Opaque => 0,
                    gltf::material::AlphaMode::Mask => 1,
                    gltf::material::AlphaMode::Blend => 2,
                },
                main_tex: pbr.base_color_texture().and_then(|t| tex_to_img.get(t.texture().index()).copied()),
                shade_tex: None,
                mat_kind: 0,
                outline_width: 0.0020,
                rim_boost: 0.80,
                hair_spec: 0.0,
            };

            if let Some(mp) = mtoon_props.get(mi) {
                let vp = mp.get("vectorProperties");
                let fp = mp.get("floatProperties");
                let tp = mp.get("textureProperties");

                m.base_color = parse_vec4(vp.and_then(|v| v.get("_Color")), m.base_color);
                m.shade_color = parse_vec4(vp.and_then(|v| v.get("_ShadeColor")), m.shade_color);
                m.rim_color = parse_vec4(vp.and_then(|v| v.get("_RimColor")), Vec4::ZERO);
                m.emissive_color = parse_vec4(vp.and_then(|v| v.get("_EmissionColor")), Vec4::ZERO);

                if let Some(f) = fp.and_then(|v| v.get("_ShadeShift")).and_then(|v| v.as_f64()) {
                    m.shade_shift = f as f32;
                }
                if let Some(f) = fp.and_then(|v| v.get("_ShadeToony")).and_then(|v| v.as_f64()) {
                    m.shade_toony = f as f32;
                }
                if let Some(f) = fp.and_then(|v| v.get("_RimFresnelPower")).and_then(|v| v.as_f64()) {
                    m.rim_power = f as f32;
                }
                if let Some(f) = fp.and_then(|v| v.get("_Cutoff")).and_then(|v| v.as_f64()) {
                    m.cutoff = f as f32;
                }
                if let Some(bm) = fp.and_then(|v| v.get("_BlendMode")).and_then(|v| v.as_f64()) {
                    let b = bm.round() as i32;
                    m.alpha_mode = match b {
                        0 => 0,
                        1 => 1,
                        _ => 2,
                    };
                }
                if let Some(ti) = tp.and_then(|v| v.get("_MainTex")).and_then(|v| v.as_u64()) {
                    m.main_tex = tex_to_img.get(ti as usize).copied();
                }
                if let Some(ti) = tp.and_then(|v| v.get("_ShadeTexture")).and_then(|v| v.as_u64()) {
                    m.shade_tex = tex_to_img.get(ti as usize).copied();
                }
                if let Some(ti) = tp.and_then(|v| v.get("_EmissionMap")).and_then(|v| v.as_u64()) {
                    if let Some(&img_i) = tex_to_img.get(ti as usize) {
                        let is_black = textures[img_i].rgba.chunks_exact(4).all(|p| p[0] == 0 && p[1] == 0 && p[2] == 0);
                        if is_black {
                            m.emissive_color = Vec4::ZERO;
                        }
                    }
                }
            }
            let (mat_kind, outline_width, rim_boost, hair_spec) =
                classify_anime_material(&m.name, m.alpha_mode, m.is_pbr);
            m.mat_kind = mat_kind;
            m.outline_width = outline_width;
            m.rim_boost = rim_boost;
            m.hair_spec = hair_spec;

            if let Some(im) = mat_extras_list.get(mi).filter(|v| !v.is_null()) {
                m.shade_color = parse_vec4(im.get("shade_color"), m.shade_color);
                m.rim_color = parse_vec4(im.get("rim_color"), m.rim_color);
                m.emissive_color = parse_vec4(im.get("emissive_color"), m.emissive_color);
                if let Some(f) = im.get("shade_shift").and_then(|v| v.as_f64()) {
                    m.shade_shift = f as f32;
                }
                if let Some(f) = im.get("shade_toony").and_then(|v| v.as_f64()) {
                    m.shade_toony = f as f32;
                }
                if let Some(f) = im.get("rim_power").and_then(|v| v.as_f64()) {
                    m.rim_power = f as f32;
                }
                if let Some(ti) = im.get("shade_tex").and_then(|v| v.as_u64()) {
                    m.shade_tex = tex_to_img.get(ti as usize).copied();
                }
                if let Some(k) = im.get("kind").and_then(|v| v.as_u64()) {
                    m.mat_kind = k as u32;
                }
                if let Some(f) = im.get("outline_width").and_then(|v| v.as_f64()) {
                    m.outline_width = f as f32;
                }
                if let Some(f) = im.get("rim_boost").and_then(|v| v.as_f64()) {
                    m.rim_boost = f as f32;
                }
                if let Some(f) = im.get("hair_spec").and_then(|v| v.as_f64()) {
                    m.hair_spec = f as f32;
                }
            }
            materials.push(m);
        }

        // Nodes
        let n_nodes = doc.nodes().len();
        let mut node_names = vec![String::new(); n_nodes];
        let mut node_parent = vec![None; n_nodes];
        let mut node_children = vec![Vec::new(); n_nodes];
        let mut node_rest_t = vec![Vec3::ZERO; n_nodes];
        let mut node_rest_r = vec![Quat::IDENTITY; n_nodes];
        let mut node_rest_s = vec![Vec3::ONE; n_nodes];
        let mut mesh_to_node_skin: HashMap<usize, (usize, Option<usize>)> = HashMap::new();

        for node in doc.nodes() {
            let idx = node.index();
            node_names[idx] = node.name().unwrap_or("").to_string();
            let (t, r, s) = node.transform().decomposed();
            node_rest_t[idx] = Vec3::from_array(t);
            node_rest_r[idx] = Quat::from_array(r).normalize();
            node_rest_s[idx] = Vec3::from_array(s);
            for ch in node.children() {
                node_children[idx].push(ch.index());
                node_parent[ch.index()] = Some(idx);
            }
            if let Some(mesh) = node.mesh() {
                mesh_to_node_skin.insert(mesh.index(), (idx, node.skin().map(|s| s.index())));
            }
        }

        let mut skins_joints = Vec::new();
        let mut skins_inv_bind = Vec::new();
        for skin in doc.skins() {
            let j: Vec<usize> = skin.joints().map(|n| n.index()).collect();
            let reader = skin.reader(|buf| Some(&buffers[buf.index()]));
            let ibm: Vec<Mat4> = reader
                .read_inverse_bind_matrices()
                .map(|it| it.map(|m| Mat4::from_cols_array_2d(&m)).collect())
                .unwrap_or_else(|| vec![Mat4::IDENTITY; j.len()]);
            skins_joints.push(j);
            skins_inv_bind.push(ibm);
        }

        let mut bone_idx = HashMap::new();
        for hm_obj in [
            phys_json.get("humanoid").and_then(|v| v.as_object()),
            root_extras.get("iroha_humanoid").and_then(|v| v.as_object()),
        ]
        .into_iter()
        .flatten()
        {
            for (bname, nval) in hm_obj {
                if let Some(nidx) = nval.as_u64() {
                    bone_idx.entry(normalize_human_bone_name(bname)).or_insert(nidx as usize);
                }
            }
        }
        if let Some(hb) = vrm_json
            .get("humanoid")
            .and_then(|h| h.get("humanBones"))
            .and_then(|b| b.as_array())
        {
            for entry in hb {
                if let (Some(bname), Some(nidx)) = (
                    entry.get("bone").and_then(|v| v.as_str()),
                    entry.get("node").and_then(|v| v.as_u64()),
                ) {
                    bone_idx.entry(normalize_human_bone_name(bname)).or_insert(nidx as usize);
                }
            }
        }
        for (idx, nname) in node_names.iter().enumerate() {
            if let Some(hname) = infer_humanoid_bone_from_node_name(nname) {
                bone_idx.entry(hname.to_string()).or_insert(idx);
            }
        }

        // Meshes
        let has_forma_kt = keytar_glb.map(|p| p.exists()).unwrap_or(false);
        let mut primitives = Vec::new();
        let mut mesh_prim_ranges: Vec<Vec<usize>> = vec![Vec::new(); doc.meshes().len()];
        let mut sleeve_prim_indices = Vec::new();
        let mut skirt_prim_indices = Vec::new();

        for mesh in doc.meshes() {
            let mname = mesh.name().unwrap_or("").to_string();
            let (node_idx, skin_idx) = mesh_to_node_skin.get(&mesh.index()).copied().unwrap_or((0, None));
            let is_sleeves = mname == "IrohaWideSleeves";
            let is_skirt = mname == "IrohaSoftSkirt";
            let is_legacy_keytar = mname == "tripo_mesh_6bbabe85";

            for (si, prim) in mesh.primitives().enumerate() {
                let reader = prim.reader(|buf| Some(&buffers[buf.index()]));
                let rest_pos: Vec<Vec3> = reader
                    .read_positions()
                    .map(|it| it.map(Vec3::from_array).collect())
                    .unwrap_or_default();
                let n_v = rest_pos.len();
                let rest_norm: Vec<Vec3> = reader
                    .read_normals()
                    .map(|it| it.map(|a| Vec3::from_array(a).normalize_or(Vec3::Y)).collect())
                    .unwrap_or_else(|| vec![Vec3::Y; n_v]);
                let uvs: Vec<Vec2> = reader
                    .read_tex_coords(0)
                    .map(|tc| tc.into_f32().map(Vec2::from_array).collect())
                    .unwrap_or_else(|| vec![Vec2::ZERO; n_v]);
                let joints: Vec<[u16; 4]> = reader
                    .read_joints(0)
                    .map(|j| j.into_u16().collect())
                    .unwrap_or_else(|| vec![[0; 4]; n_v]);
                let weights: Vec<[f32; 4]> = reader
                    .read_weights(0)
                    .map(|w| w.into_f32().collect())
                    .unwrap_or_else(|| vec![[1.0, 0.0, 0.0, 0.0]; n_v]);
                let indices: Vec<u32> = reader
                    .read_indices()
                    .map(|ri| ri.into_u32().collect())
                    .unwrap_or_else(|| (0..n_v as u32).collect());

                let mut morph_targets = Vec::new();
                for (pos_it, norm_it, _) in reader.read_morph_targets() {
                    let pd: Vec<Vec3> = pos_it
                        .map(|it| it.map(Vec3::from_array).collect())
                        .unwrap_or_else(|| vec![Vec3::ZERO; n_v]);
                    let nd: Vec<Vec3> = norm_it
                        .map(|it| it.map(Vec3::from_array).collect())
                        .unwrap_or_else(|| vec![Vec3::ZERO; n_v]);
                    morph_targets.push(MorphTargetData {
                        pos_deltas: pd,
                        norm_deltas: nd,
                    });
                }

                let dyn_verts: Vec<Vertex> = (0..n_v)
                    .map(|i| Vertex {
                        pos: rest_pos[i].to_array(),
                        normal: rest_norm[i].to_array(),
                        uv: uvs[i].to_array(),
                    })
                    .collect();

                let cloth_binding = if is_sleeves {
                    Some((ClothZone::Sleeves, si))
                } else if is_skirt {
                    Some((ClothZone::Skirt, si))
                } else {
                    None
                };

                let pid = primitives.len();
                mesh_prim_ranges[mesh.index()].push(pid);
                if is_sleeves {
                    sleeve_prim_indices.push(pid);
                } else if is_skirt {
                    skirt_prim_indices.push(pid);
                }

                let is_dyn = cloth_binding.is_some() || mname == "IrohaWideSleeves";
                let has_m = !morph_targets.is_empty();
                primitives.push(SkinnedPrimitive {
                    mesh_name: mname.clone(),
                    material_idx: prim.material().index().unwrap_or(0),
                    rest_pos,
                    rest_norm,
                    joints,
                    weights,
                    indices,
                    morph_targets,
                    morph_sparse: Vec::new(),
                    cloth_binding,
                    skin_idx,
                    fixed_node: if skin_idx.is_none() { Some(node_idx) } else { None },
                    visible: !(is_legacy_keytar && has_forma_kt),
                    is_dynamic_vb: is_dyn,
                    has_morphs_static: has_m,
                    dyn_verts,
                    gpu_verts: Vec::new(),
                });
            }
        }

        // BlendShapes (glTF extras / .physics.json / legacy VRM blendShapeMaster)
        let mut blend_map: HashMap<String, Vec<(usize, usize, f32)>> = HashMap::new();
        if let Some(groups) = phys_json
            .get("blendshapes")
            .and_then(|g| g.as_array())
            .or_else(|| root_extras.get("iroha_blendshapes").and_then(|g| g.as_array()))
            .or_else(|| {
                vrm_json
                    .get("blendShapeMaster")
                    .and_then(|b| b.get("blendShapeGroups"))
                    .and_then(|g| g.as_array())
            })
        {
            for g in groups {
                let gname = g.get("name").and_then(|v| v.as_str()).unwrap_or("").to_string();
                let mut binds = Vec::new();
                if let Some(arr) = g.get("binds").and_then(|v| v.as_array()) {
                    for b in arr {
                        if let (Some(mi), Some(ti)) = (
                            b.get("mesh").and_then(|v| v.as_u64()),
                            b.get("index").and_then(|v| v.as_u64()),
                        ) {
                            let w = b.get("weight").and_then(|v| v.as_f64()).unwrap_or(100.0) as f32 / 100.0;
                            if let Some(pids) = mesh_prim_ranges.get(mi as usize) {
                                for &pid in pids {
                                    if (ti as usize) < primitives[pid].morph_targets.len() {
                                        binds.push((pid, ti as usize, w));
                                    }
                                }
                            }
                        }
                    }
                }
                if !gname.is_empty() && !binds.is_empty() {
                    let lower = gname.to_lowercase();
                    blend_map.insert(gname.clone(), binds.clone());
                    blend_map.insert(lower.clone(), binds.clone());
                    // VRM <-> Fcl aliases
                    let alias = match lower.as_str() {
                        "joy" => Some("Fcl_ALL_Joy"),
                        "fun" => Some("Fcl_ALL_Fun"),
                        "angry" => Some("Fcl_ALL_Angry"),
                        "sorrow" => Some("Fcl_ALL_Sorrow"),
                        "surprised" => Some("Fcl_ALL_Surprised"),
                        "blink" => Some("Fcl_EYE_Close"),
                        "a" => Some("Fcl_MTH_A"),
                        "i" => Some("Fcl_MTH_I"),
                        "u" => Some("Fcl_MTH_U"),
                        "e" => Some("Fcl_MTH_E"),
                        "o" => Some("Fcl_MTH_O"),
                        _ => None,
                    };
                    if let Some(al) = alias {
                        blend_map.insert(al.to_string(), binds);
                    }
                }
            }
        }
        // Index raw morph targetNames (e.g. Fcl_EYE_Close_L, Fcl_MTH_A, etc.) + canonical aliases
        for (mi, tnames) in mesh_target_names.iter().enumerate() {
            if let Some(pids) = mesh_prim_ranges.get(mi) {
                for (ti, tname) in tnames.iter().enumerate() {
                    if tname.is_empty() {
                        continue;
                    }
                    let mut binds = Vec::new();
                    for &pid in pids {
                        if ti < primitives[pid].morph_targets.len() {
                            binds.push((pid, ti, 1.0_f32));
                        }
                    }
                    if !binds.is_empty() {
                        blend_map.entry(tname.clone()).or_insert_with(|| binds.clone());
                        blend_map.entry(tname.to_lowercase()).or_insert_with(|| binds);
                    }
                }
            }
        }
        const CANONICAL_ALIASES: &[(&str, &[&str])] = &[
            ("aa", &["aa", "a", "Fcl_MTH_A", "vrc.v_aa"]),
            ("ih", &["ih", "i", "Fcl_MTH_I", "vrc.v_ih"]),
            ("ou", &["ou", "u", "Fcl_MTH_U", "vrc.v_ou"]),
            ("ee", &["ee", "e", "Fcl_MTH_E", "vrc.v_e"]),
            ("oh", &["oh", "o", "Fcl_MTH_O", "vrc.v_o"]),
            ("blink", &["blink", "Blink", "Fcl_EYE_Close"]),
            ("happy", &["happy", "joy", "Joy", "Fcl_ALL_Joy"]),
            ("angry", &["angry", "Angry", "Fcl_ALL_Angry"]),
            ("sorrow", &["sorrow", "sad", "Sorrow", "Fcl_ALL_Sorrow"]),
            ("surprised", &["surprised", "Surprised", "Fcl_ALL_Surprised"]),
            ("relaxed", &["relaxed", "fun", "Fun", "Fcl_ALL_Fun"]),
            ("brow_joy", &["Fcl_BRW_Joy"]),
            ("brow_fun", &["Fcl_BRW_Fun"]),
            ("eye_joy", &["Fcl_EYE_Joy"]),
            ("mouth_up", &["Fcl_MTH_Up"]),
        ];
        for &(canonical, aliases) in CANONICAL_ALIASES {
            if !blend_map.contains_key(canonical) {
                for &al in aliases {
                    if let Some(found) = blend_map.get(al).cloned().or_else(|| blend_map.get(&al.to_lowercase()).cloned()) {
                        blend_map.insert(canonical.to_string(), found);
                        break;
                    }
                }
            }
        }
        let morph_weights: Vec<Vec<f32>> = primitives
            .iter()
            .map(|p| vec![0.0; p.morph_targets.len()])
            .collect();

        // Load Forma props
        let keytar_prims = if let Some(kp) = keytar_glb.filter(|p| p.exists()) {
            Self::load_prop_glb(kp, &mut materials, &mut textures)?
        } else {
            Vec::new()
        };
        let acc_prims = if let Some(ap) = acc_glb.filter(|p| p.exists()) {
            Self::load_prop_glb(ap, &mut materials, &mut textures)?
        } else {
            Vec::new()
        };

        let mut avatar = Self {
            textures,
            materials,
            primitives,
            keytar_prims,
            acc_prims,
            node_names,
            node_parent,
            node_children,
            node_t: node_rest_t,
            node_r: node_rest_r.clone(),
            node_s: node_rest_s,
            node_rest_r,
            global_rest: vec![Mat4::IDENTITY; n_nodes],
            global_pose: vec![Mat4::IDENTITY; n_nodes],
            secondary_anim_json,
            skins_joints,
            skins_inv_bind,
            bone_idx,
            rest_foot_y: 0.129,
            rest_toe_y: 0.04,
            root_pos: Vec3::ZERO,
            root_yaw: 0.0,
            blend_map,
            morph_weights,
            sleeve_sim: None,
            sleeve_active_bones: Vec::new(),
            sleeve_inv_bind: Vec::new(),
            sleeve_bone_mats: Vec::new(),
            skirt_sim: None,
            skirt_active_bones: Vec::new(),
            skirt_inv_bind: Vec::new(),
            skirt_bone_mats: Vec::new(),
            keytar_mode,
            keytar_sling_t: if keytar_mode == KeytarMode::Back { 1.0 } else { 0.0 },
            keytar_sling_target: if keytar_mode == KeytarMode::Back { 1.0 } else { 0.0 },
            keytar_pickup_t: if keytar_mode.is_worn() { 1.0 } else { 0.0 },
            keytar_pickup_target: if keytar_mode.is_worn() { 1.0 } else { 0.0 },
            strap_phys: KeytarStrapPhysics {
                s: if keytar_mode == KeytarMode::Back { 1.0 } else { 0.0 },
                ..Default::default()
            },
            using_forma_keytar: has_forma_kt,
            keytar_snug_z: 0.032,
            skin_colliders: SkinSurfaceColliders::default(),
            skin_collider_samples: Vec::new(),
            prev_arm_r: [Quat::IDENTITY; 6],
            prev_frame_arm_r: [Quat::IDENTITY; 6],
            has_prev_arm: false,
            gpu_skin_offsets: Vec::new(),
            gpu_prim_rigid_slot: Vec::new(),
            gpu_keytar_slot: Vec::new(),
            gpu_acc_slot: Vec::new(),
            gpu_skin_mats: Vec::new(),
            gpu_kt_shield: KeytarShieldUniform::default(),
            morph_dirty: Vec::new(),
            prev_morph_weights: Vec::new(),
            mat_shield_kinds: Vec::new(),
        };

        avatar.update_global_poses();
        avatar.global_rest.copy_from_slice(&avatar.global_pose);

        if let (Some(&lf), Some(&rf)) = (avatar.bone_idx.get("LeftFoot"), avatar.bone_idx.get("RightFoot")) {
            avatar.rest_foot_y = avatar.global_rest[lf].w_axis.y.min(avatar.global_rest[rf].w_axis.y);
        }
        if let (Some(&lt), Some(&rt)) = (avatar.bone_idx.get("LeftToes"), avatar.bone_idx.get("RightToes")) {
            avatar.rest_toe_y = avatar.global_rest[lt].w_axis.y.min(avatar.global_rest[rt].w_axis.y);
        }

        let has_spring_sleeves = avatar
            .secondary_anim_json
            .get("boneGroups")
            .and_then(|v| v.as_array())
            .map(|arr| {
                arr.iter().any(|bg| {
                    bg.get("comment")
                        .and_then(|c| c.as_str())
                        .map(|s| s.to_lowercase().contains("widesleeve"))
                        .unwrap_or(false)
                })
            })
            .unwrap_or(false);
        if !has_spring_sleeves {
            avatar.init_cloth_zone(ClothZone::Sleeves, &sleeve_prim_indices);
        }
        avatar.init_cloth_zone(ClothZone::Skirt, &skirt_prim_indices);
        avatar.init_skin_collider_samples();
        avatar.init_gpu_skinning_data();

        Ok(avatar)
    }

    fn load_prop_glb(
        path: &Path,
        materials: &mut Vec<MaterialDef>,
        textures: &mut Vec<TextureData>,
    ) -> Result<Vec<PropPrimitive>> {
        let (doc, buffers, images) =
            gltf::import(path).with_context(|| format!("Failed to import GLB {:?}", path))?;
        let tex_base = textures.len();
        for img in &images {
            textures.push(gltf_image_to_rgba(img));
        }
        let tex_to_img: Vec<usize> = doc.textures().map(|t| tex_base + t.source().index()).collect();

        let mat_base = materials.len();
        for gltf_mat in doc.materials() {
            let pbr = gltf_mat.pbr_metallic_roughness();
            let base_fac = Vec4::from_array(pbr.base_color_factor());
            let em = gltf_mat.emissive_factor();
            let mat_name = gltf_mat.name().unwrap_or("pbr").to_string();
            let is_strap_mat = mat_name.to_lowercase().contains("strap");
            let base_col = if is_strap_mat {
                Vec4::new(0.16, 0.21, 0.29, 1.0)
            } else {
                base_fac
            };
            let shade_col = if is_strap_mat {
                Vec4::new(0.085, 0.115, 0.165, 1.0)
            } else {
                base_fac * 0.7
            };
            let rim_col = if is_strap_mat {
                Vec4::new(0.45, 0.68, 0.88, 1.0)
            } else {
                Vec4::ZERO
            };
            materials.push(MaterialDef {
                name: mat_name,
                base_color: base_col,
                shade_color: shade_col,
                rim_color: rim_col,
                emissive_color: Vec4::new(em[0], em[1], em[2], 1.0),
                shade_shift: 0.0,
                shade_toony: 0.8,
                rim_power: 4.0,
                cutoff: 0.5,
                is_pbr: true,
                metallic: pbr.metallic_factor(),
                roughness: if is_strap_mat { 0.65 } else { pbr.roughness_factor() },
                alpha_mode: match gltf_mat.alpha_mode() {
                    gltf::material::AlphaMode::Opaque => 0,
                    gltf::material::AlphaMode::Mask => 1,
                    gltf::material::AlphaMode::Blend => 2,
                },
                main_tex: pbr.base_color_texture().and_then(|t| tex_to_img.get(t.texture().index()).copied()),
                shade_tex: None,
                mat_kind: 4,
                outline_width: 0.0014,
                rim_boost: if is_strap_mat { 0.85 } else { 0.50 },
                hair_spec: 0.0,
            });
        }

        let mut props = Vec::new();
        for node in doc.nodes() {
            let Some(mesh) = node.mesh() else { continue };
            let local_xform = Mat4::from_cols_array_2d(&node.transform().matrix());
            let n_low = node.name().unwrap_or("").to_lowercase();
            let m_low = mesh.name().unwrap_or("").to_lowercase();
            let is_strap = (n_low.contains("strap") || m_low.contains("strap"))
                && !n_low.contains("pin")
                && !m_low.contains("pin");
            for prim in mesh.primitives() {
                if is_strap {
                    const N_SEG: usize = 36;
                    const N_RING: usize = 8;
                    let n_v = (N_SEG + 1) * N_RING;
                    let rest_pos = vec![Vec3::ZERO; n_v];
                    let rest_norm = vec![Vec3::Y; n_v];
                    let mut indices = Vec::with_capacity(N_SEG * N_RING * 6);
                    let mut dyn_verts = Vec::with_capacity(n_v);
                    for s in 0..=N_SEG {
                        let u = (s as f32) / (N_SEG as f32);
                        for r in 0..N_RING {
                            let v = (r as f32) / (N_RING as f32);
                            dyn_verts.push(Vertex {
                                pos: [0.0, 0.0, 0.0],
                                normal: [0.0, 1.0, 0.0],
                                uv: [u, v],
                            });
                        }
                    }
                    for s in 0..N_SEG {
                        for r in 0..N_RING {
                            let r1 = (r + 1) % N_RING;
                            let a = (s * N_RING + r) as u32;
                            let b = ((s + 1) * N_RING + r) as u32;
                            let c = ((s + 1) * N_RING + r1) as u32;
                            let d = (s * N_RING + r1) as u32;
                            indices.extend_from_slice(&[a, b, c, a, c, d]);
                        }
                    }
                    props.push(PropPrimitive {
                        material_idx: mat_base + prim.material().index().unwrap_or(0),
                        local_xform: Mat4::IDENTITY,
                        rest_pos,
                        rest_norm,
                        indices,
                        dyn_verts,
                        gpu_verts: Vec::new(),
                        is_strap: true,
                    });
                    continue;
                }
                let reader = prim.reader(|buf| Some(&buffers[buf.index()]));
                let rest_pos: Vec<Vec3> = reader
                    .read_positions()
                    .map(|it| it.map(Vec3::from_array).collect())
                    .unwrap_or_default();
                let n_v = rest_pos.len();
                let rest_norm: Vec<Vec3> = reader
                    .read_normals()
                    .map(|it| it.map(|a| Vec3::from_array(a).normalize_or(Vec3::Y)).collect())
                    .unwrap_or_else(|| vec![Vec3::Y; n_v]);
                let uvs: Vec<Vec2> = reader
                    .read_tex_coords(0)
                    .map(|tc| tc.into_f32().map(Vec2::from_array).collect())
                    .unwrap_or_else(|| vec![Vec2::ZERO; n_v]);
                let indices: Vec<u32> = reader
                    .read_indices()
                    .map(|ri| ri.into_u32().collect())
                    .unwrap_or_else(|| (0..n_v as u32).collect());
                let dyn_verts: Vec<Vertex> = (0..n_v)
                    .map(|i| Vertex {
                        pos: rest_pos[i].to_array(),
                        normal: rest_norm[i].to_array(),
                        uv: uvs[i].to_array(),
                    })
                    .collect();

                props.push(PropPrimitive {
                    material_idx: mat_base + prim.material().index().unwrap_or(0),
                    local_xform,
                    rest_pos,
                    rest_norm,
                    indices,
                    dyn_verts,
                    gpu_verts: Vec::new(),
                    is_strap,
                });
            }
        }
        Ok(props)
    }

    fn init_cloth_zone(&mut self, zone: ClothZone, prim_indices: &[usize]) {
        if prim_indices.is_empty() {
            return;
        }
        let skin_idx = self.primitives[prim_indices[0]].skin_idx.unwrap_or(0);
        let joints_map = &self.skins_joints[skin_idx];
        let inv_binds = &self.skins_inv_bind[skin_idx];

        let cell_sz = 0.0020_f32;
        let mut grid: HashMap<(i32, i32, i32), Vec<usize>> = HashMap::new();
        let mut p_list: Vec<Vec3> = Vec::new();
        let mut pb_global: Vec<[usize; 4]> = Vec::new();
        let mut pw_list: Vec<[f32; 4]> = Vec::new();
        let mut active_map: HashMap<usize, (u32, Mat4)> = HashMap::new();
        let mut active_bones: Vec<usize> = Vec::new();
        let mut active_ibms: Vec<Mat4> = Vec::new();

        let mut v2p_surfs: Vec<Vec<u32>> = Vec::new();

        for (si, &pid) in prim_indices.iter().enumerate() {
            let prim = &self.primitives[pid];
            if zone == ClothZone::Sleeves && si > 0 {
                // Map inner lining vertices directly to nearest outer-shell particle
                let mut v2p = Vec::with_capacity(prim.rest_pos.len());
                for &pos_v in &prim.rest_pos {
                    let gx = (pos_v.x / cell_sz).floor() as i32;
                    let gy = (pos_v.y / cell_sz).floor() as i32;
                    let gz = (pos_v.z / cell_sz).floor() as i32;
                    let mut best_p = 0usize;
                    let mut best_d2 = f32::MAX;
                    for dx in -5..=5 {
                        for dy in -5..=5 {
                            for dz in -5..=5 {
                                if let Some(cands) = grid.get(&(gx + dx, gy + dy, gz + dz)) {
                                    for &cand in cands {
                                        let d2 = p_list[cand].distance_squared(pos_v);
                                        if d2 < best_d2 {
                                            best_d2 = d2;
                                            best_p = cand;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    if best_d2 == f32::MAX {
                        for (cand, &p_pos) in p_list.iter().enumerate() {
                            let d2 = p_pos.distance_squared(pos_v);
                            if d2 < best_d2 {
                                best_d2 = d2;
                                best_p = cand;
                            }
                        }
                    }
                    v2p.push(best_p as u32);
                }
                v2p_surfs.push(v2p);
                continue;
            }

            let mut used_mask: Option<Vec<bool>> = None;
            if zone == ClothZone::Sleeves {
                let mut mask = vec![false; prim.rest_pos.len()];
                for &idx in &prim.indices {
                    if (idx as usize) < mask.len() {
                        mask[idx as usize] = true;
                    }
                }
                used_mask = Some(mask);
            }

            let mut v2p = Vec::with_capacity(prim.rest_pos.len());
            for i in 0..prim.rest_pos.len() {
                if let Some(ref mask) = used_mask {
                    if !mask[i] {
                        v2p.push(0);
                        continue;
                    }
                }
                let pos_v = prim.rest_pos[i];
                let gx = (pos_v.x / cell_sz).floor() as i32;
                let gy = (pos_v.y / cell_sz).floor() as i32;
                let gz = (pos_v.z / cell_sz).floor() as i32;
                let mut best_p: Option<usize> = None;
                let mut best_d2 = cell_sz * cell_sz;
                for dx in -1..=1 {
                    for dy in -1..=1 {
                        for dz in -1..=1 {
                            if let Some(cands) = grid.get(&(gx + dx, gy + dy, gz + dz)) {
                                for &cand in cands {
                                    let d2 = p_list[cand].distance_squared(pos_v);
                                    if d2 < best_d2 {
                                        best_d2 = d2;
                                        best_p = Some(cand);
                                    }
                                }
                            }
                        }
                    }
                }
                if let Some(bp) = best_p {
                    v2p.push(bp as u32);
                } else {
                    let new_p = p_list.len();
                    p_list.push(pos_v);
                    grid.entry((gx, gy, gz)).or_default().push(new_p);

                    let mut bs = [0usize; 4];
                    let mut ws = [0.0f32; 4];
                    for k in 0..4 {
                        let raw_j = prim.joints[i][k] as usize;
                        let wt = prim.weights[i][k];
                        if wt > 0.0001 && raw_j < joints_map.len() {
                            let node_b = joints_map[raw_j];
                            if !active_map.contains_key(&node_b) {
                                let local_id = active_bones.len() as u32;
                                active_bones.push(node_b);
                                let ibm = inv_binds.get(raw_j).copied().unwrap_or_else(|| self.global_rest[node_b].inverse());
                                active_ibms.push(ibm);
                                active_map.insert(node_b, (local_id, ibm));
                            }
                            bs[k] = active_map[&node_b].0 as usize;
                            ws[k] = wt;
                        }
                    }
                    pb_global.push(bs);
                    pw_list.push(ws);
                    v2p.push(new_p as u32);
                }
            }
            v2p_surfs.push(v2p);
        }

        let n_part = p_list.len();
        let mut pin = vec![0.0_f32; n_part];
        let mut max_tether = vec![0.36_f32; n_part];
        let mut arm_side = vec![0_i32; n_part];

        for p in 0..n_part {
            let rp = p_list[p];
            if zone == ClothZone::Sleeves {
                let ax = rp.x.abs();
                let dy = rp.y - 1.2984;
                let dz = rp.z - 0.0183;
                let rad = Vec2::new(dy, dz).length();
                let pin_val;
                let tether_val;
                if ax <= 0.145 {
                    pin_val = 1.0;
                    tether_val = 0.004;
                } else {
                    let tx = ((ax - 0.145) / 0.115).clamp(0.0, 1.0);
                    let sx = tx * tx * (3.0 - 2.0 * tx);

                    let norm_y = dy / (rad + 1e-4);
                    let ty = ((norm_y + 0.30) / 0.75).clamp(0.0, 1.0);
                    let s_top = ty * ty * (3.0 - 2.0 * ty);

                    let u_cuff = ((ax - 0.430) / 0.060).clamp(0.0, 1.0);
                    let s_cuff = u_cuff * u_cuff * (3.0 - 2.0 * u_cuff);

                    let pin_bell = 0.025 + 0.005 * s_cuff;
                    let pin_top = 0.50 + 0.14 * (1.0 - sx);
                    let pin_free = pin_bell + (pin_top - pin_bell) * s_top;
                    pin_val = 1.0 * (1.0 - sx) + pin_free * sx;

                    let tether_bell = 0.24 - 0.04 * s_cuff;
                    let tether_top = 0.055;
                    tether_val = 0.004 * (1.0 - sx) + (tether_bell + (tether_top - tether_bell) * s_top) * sx;
                }
                pin[p] = pin_val;
                max_tether[p] = tether_val;
                arm_side[p] = if rp.x < 0.0 { -1 } else { 1 };
            } else {
                let py = rp.y;
                let pin_sk = if py >= 0.915 {
                    1.0
                } else if py >= 0.865 {
                    let ts = ((py - 0.865) / 0.050).clamp(0.0, 1.0);
                    ts * ts * (3.0 - 2.0 * ts)
                } else {
                    0.0
                };
                pin[p] = pin_sk;
                let hem_t = ((0.915 - py) / 0.30).clamp(0.0, 1.0);
                max_tether[p] = 0.10 + (0.34 - 0.10) * hem_t;
            }
        }

        let mut edge_seen: HashSet<(u32, u32)> = HashSet::new();
        let mut edges = Vec::new();
        let mut norm_tris = Vec::new();
        let mut all_tris = Vec::new();
        let mut deg = vec![0u32; n_part];

        for (si, &pid) in prim_indices.iter().enumerate() {
            if zone == ClothZone::Sleeves && si > 0 {
                continue;
            }
            let idxs = &self.primitives[pid].indices;
            let v2p = &v2p_surfs[si];
            for tri in idxs.chunks_exact(3) {
                let p0 = v2p[tri[0] as usize];
                let p1 = v2p[tri[1] as usize];
                let p2 = v2p[tri[2] as usize];
                all_tris.push([p0, p1, p2]);
                if zone == ClothZone::Skirt || si == 0 {
                    norm_tris.push([p0, p1, p2]);
                }
                for (a, b) in [(p0, p1), (p1, p2), (p2, p0)] {
                    if a == b {
                        continue;
                    }
                    let key = (a.min(b), a.max(b));
                    if edge_seen.insert(key) {
                        let rest_d = p_list[key.0 as usize].distance(p_list[key.1 as usize]);
                        if rest_d > 1e-5 {
                            edges.push((key.0, key.1, rest_d));
                            deg[key.0 as usize] += 1;
                            deg[key.1 as usize] += 1;
                        }
                    }
                }
            }
        }
        for p in 0..n_part {
            if deg[p] == 0 {
                pin[p] = 1.0;
            }
        }

        let pb_u32: Vec<[u32; 4]> = pb_global
            .iter()
            .map(|a| [a[0] as u32, a[1] as u32, a[2] as u32, a[3] as u32])
            .collect();

        let sim = ClothSim::new(
            zone,
            p_list,
            pin,
            max_tether,
            arm_side,
            pb_u32,
            pw_list,
            edges,
            norm_tris,
            all_tris,
            v2p_surfs,
        );
        let bm = vec![Mat4::IDENTITY; active_bones.len()];
        if zone == ClothZone::Sleeves {
            self.sleeve_sim = Some(sim);
            self.sleeve_active_bones = active_bones;
            self.sleeve_inv_bind = active_ibms;
            self.sleeve_bone_mats = bm;
        } else {
            self.skirt_sim = Some(sim);
            self.skirt_active_bones = active_bones;
            self.skirt_inv_bind = active_ibms;
            self.skirt_bone_mats = bm;
        }
    }

    pub fn update_global_poses(&mut self) {
        let mut roots = Vec::new();
        for i in 0..self.node_parent.len() {
            if self.node_parent[i].is_none() {
                roots.push(i);
            }
        }
        let mut stack: Vec<(usize, Mat4)> = roots.into_iter().map(|r| (r, Mat4::IDENTITY)).collect();
        while let Some((ni, parent_m)) = stack.pop() {
            let local = Mat4::from_scale_rotation_translation(self.node_s[ni], self.node_r[ni], self.node_t[ni]);
            let gm = parent_m * local;
            self.global_pose[ni] = gm;
            for &ch in &self.node_children[ni] {
                stack.push((ch, gm));
            }
        }
    }

    pub fn set_skel_rot(&mut self, bname: &str, q_vrm: Quat) {
        let Some(&idx) = self.bone_idx.get(bname) else {
            return;
        };
        let rest_q = self.node_rest_r[idx];
        let bg = Mat3::from_mat4(self.global_rest[idx]);
        let local_delta = Quat::from_mat3(&(bg.transpose() * Mat3::from_quat(q_vrm) * bg)).normalize();
        self.node_r[idx] = (rest_q * local_delta).normalize();
    }

    fn aim_bone_toward(&mut self, bname: &str, joint_pos: Vec3, cur_pt: Vec3, tgt_pt: Vec3, weight: f32) {
        let Some(&idx) = self.bone_idx.get(bname) else {
            return;
        };
        let v_cur = cur_pt - joint_pos;
        let v_tgt = tgt_pt - joint_pos;
        if v_cur.length_squared() < 1e-8 || v_tgt.length_squared() < 1e-8 {
            return;
        }
        let u_cur = v_cur.normalize();
        let u_tgt = v_tgt.normalize();
        let d = u_cur.dot(u_tgt);
        if d > 0.99999 {
            return;
        }
        let q_delta = if d < -0.999 {
            let mut axis = u_cur.cross(Vec3::Y);
            if axis.length_squared() < 1e-6 {
                axis = u_cur.cross(Vec3::X);
            }
            Quat::from_axis_angle(axis.normalize(), std::f32::consts::PI)
        } else {
            Quat::from_rotation_arc(u_cur, u_tgt)
        };
        let q_delta_skel = Quat::IDENTITY.slerp(q_delta, weight.clamp(0.0, 1.0));
        let b_parent = if let Some(pi) = self.node_parent[idx] {
            Mat3::from_mat4(self.global_pose[pi])
        } else {
            Mat3::IDENTITY
        };
        let q_delta_local = Quat::from_mat3(&(b_parent.transpose() * Mat3::from_quat(q_delta_skel) * b_parent)).normalize();
        self.node_r[idx] = (q_delta_local * self.node_r[idx]).normalize();
    }

    pub fn get_keytar_spine_frame(&self) -> Mat4 {
        let Some(&sp_idx) = self.bone_idx.get("Spine") else {
            return Mat4::IDENTITY;
        };
        let sp_pose = self.global_pose[sp_idx];
        let sp_rest_b = Mat3::from_mat4(self.global_rest[sp_idx]);
        let kb = Mat3::from_mat4(sp_pose) * sp_rest_b.transpose();
        Mat4::from_translation(sp_pose.w_axis.truncate()) * Mat4::from_mat3(kb)
    }

    pub fn keytar_obb_defs(&self) -> [(Vec3, Vec3); 2] {
        if self.using_forma_keytar {
            [
                (Vec3::new(0.052, -0.007, -0.172), Vec3::new(0.272, 0.114, 0.038)),
                (Vec3::new(-0.416, -0.023, -0.178), Vec3::new(0.205, 0.056, 0.030)),
            ]
        } else {
            [
                (
                    Vec3::new(0.053, -0.020, -0.236 + self.keytar_snug_z),
                    Vec3::new(0.313, 0.136, 0.106),
                ),
                (
                    Vec3::new(-0.469, 0.025, -0.240 + self.keytar_snug_z),
                    Vec3::new(0.213, 0.093, 0.052),
                ),
            ]
        }
    }

    pub fn get_keytar_current_frame_skel(&self) -> Mat4 {
        let sp_frame = self.get_keytar_spine_frame();
        if self.keytar_mode == KeytarMode::Hidden {
            return sp_frame;
        }
        let u = {
            let t = self.keytar_sling_t.clamp(0.0, 1.0);
            t * t * (3.0 - 2.0 * t)
        };
        let kt_mode_m = if self.using_forma_keytar {
            let arc = (u * std::f32::consts::PI).sin();
            let offset = Vec3::new(
                -0.21 * arc,
                0.020 * (1.0 - u) + 0.210 * (u * u) - 0.03 * arc,
                -0.022 * (1.0 - u) + 0.055 * u - 0.02 * arc,
            );
            Mat4::from_translation(offset)
                * Mat4::from_rotation_y(u * std::f32::consts::PI)
                * Mat4::from_rotation_z((-22.0 * u).to_radians())
                * Mat4::from_rotation_x(self.strap_phys.swing_pitch)
                * Mat4::from_rotation_z(self.strap_phys.swing_roll)
        } else {
            let arc = (u * std::f32::consts::PI).sin();
            let offset = Vec3::new(-0.16 * arc, -0.06 * u + 0.05 * arc, 0.06 * u);
            Mat4::from_translation(offset)
                * Mat4::from_rotation_y(u * std::f32::consts::PI)
                * Mat4::from_rotation_x(self.strap_phys.swing_pitch)
                * Mat4::from_rotation_z(self.strap_phys.swing_roll)
        };
        sp_frame * kt_mode_m
    }

    #[inline]
    pub fn is_keytar_worn_active(&self) -> bool {
        self.keytar_mode != KeytarMode::Hidden && self.keytar_pickup_t > 0.72
    }

    pub fn keytar_stand_world_mat(&self) -> Mat4 {
        let c_local = Vec3::new(-0.1536, -0.0056, -0.1715);
        let rot = Quat::from_rotation_y(std::f32::consts::PI - 0.34)
            * Quat::from_rotation_x(-0.18)
            * Quat::from_rotation_z(-std::f32::consts::FRAC_PI_2);
        let world_pos = Vec3::new(0.62, 0.465, -0.22);
        Mat4::from_translation(world_pos) * Mat4::from_quat(rot) * Mat4::from_translation(-c_local)
    }

    pub fn get_keytar_display_world_mat(&self, root_m: Mat4) -> Mat4 {
        let kt_worn = root_m * self.get_keytar_current_frame_skel();
        let t = self.keytar_pickup_t.clamp(0.0, 1.0);
        if t >= 0.999 {
            return kt_worn;
        }
        let kt_stand = self.keytar_stand_world_mat();
        if t <= 0.001 {
            return kt_stand;
        }
        let u = t * t * (3.0 - 2.0 * t);
        let (_, r0, p0) = kt_stand.to_scale_rotation_translation();
        let (_, r1, p1) = kt_worn.to_scale_rotation_translation();
        let arc_y = 0.11 * (u * std::f32::consts::PI).sin();
        let pos = p0.lerp(p1, u) + Vec3::new(0.0, arc_y, 0.0);
        let rot = r0.slerp(r1, u);
        Mat4::from_rotation_translation(rot, pos)
    }

    pub fn keytar_tilted_frame_skel(&self) -> Option<Mat4> {
        if !self.is_keytar_worn_active() || !self.bone_idx.contains_key("Spine") {
            return None;
        }
        Some(self.get_keytar_current_frame_skel() * Mat4::from_rotation_z(-11.0_f32.to_radians()))
    }

    pub fn is_keytar_slinging(&self) -> bool {
        (self.keytar_pickup_t - self.keytar_pickup_target).abs() > 0.02
            || (self.is_keytar_worn_active()
                && ((self.strap_phys.s > 0.02 && self.strap_phys.s < 0.98)
                    || self.strap_phys.s_vel.abs() > 0.05
                    || self.strap_phys.l_grip > 0.10
                    || self.strap_phys.r_grip > 0.10))
    }

    fn solve_two_bone_arm_ik(&mut self, side: &str, target_skel: Vec3, pole_dir: Vec3, weight: f32) {
        if weight <= 1e-3 {
            return;
        }
        let u_key = format!("{side}UpperArm");
        let l_key = format!("{side}LowerArm");
        let h_key = format!("{side}Hand");
        let (Some(&u_idx), Some(&l_idx), Some(&h_idx)) = (
            self.bone_idx.get(&u_key),
            self.bone_idx.get(&l_key),
            self.bone_idx.get(&h_key),
        ) else {
            return;
        };
        let sh = self.global_pose[u_idx].w_axis.truncate();
        let el = self.global_pose[l_idx].w_axis.truncate();
        let ha = self.global_pose[h_idx].w_axis.truncate();
        let l1 = (el - sh).length().max(0.05);
        let l2 = (ha - el).length().max(0.05);

        let to_tgt = target_skel - sh;
        let dist_raw = to_tgt.length();
        if dist_raw < 1e-4 {
            return;
        }
        let max_d = (l1 + l2) * 0.985;
        let min_d = (l1 - l2).abs().max(0.14);
        let d = dist_raw.clamp(min_d, max_d);
        let dir = to_tgt / dist_raw;

        // Law of cosines for shoulder angle
        let cos_a = ((l1 * l1 + d * d - l2 * l2) / (2.0 * l1 * d)).clamp(-1.0, 1.0);
        let sin_a = (1.0 - cos_a * cos_a).max(0.0).sqrt();
        let mut bend_dir = pole_dir - dir * pole_dir.dot(dir);
        if bend_dir.length_squared() < 1e-6 {
            bend_dir = Vec3::Z - dir * dir.z;
        }
        let bend_u = bend_dir.normalize_or(Vec3::Z);
        let desired_el = sh + (dir * cos_a + bend_u * sin_a) * l1;
        let desired_ha = sh + dir * d;

        self.aim_bone_toward(&u_key, sh, el, desired_el, weight);
        self.update_global_poses();
        let el_now = self.global_pose[l_idx].w_axis.truncate();
        let ha_now = self.global_pose[h_idx].w_axis.truncate();
        self.aim_bone_toward(&l_key, el_now, ha_now, desired_ha, weight);
        self.update_global_poses();
    }

    pub fn sample_base_strap_point_sp(&self, frac: f32) -> Vec3 {
        let f = frac.clamp(0.0, 1.0);
        let t = self.keytar_sling_t.clamp(0.0, 1.0);
        let u = t * t * (3.0 - 2.0 * t);
        let sp_frame = self.get_keytar_spine_frame();
        let kt_cur_local = sp_frame.inverse() * self.get_keytar_current_frame_skel();

        let pin_l = kt_cur_local.transform_point3(Vec3::new(-0.220, 0.040, -0.148));
        let pin_r = kt_cur_local.transform_point3(Vec3::new(0.250, -0.050, -0.145));

        let c_loop = Vec3::new(-0.024, 0.219, -0.004);
        let e_up = Vec3::new(0.146, 0.172, 0.008);
        let e_fwd = Vec3::new(0.012, -0.010, -0.174);

        let phi0 = 0.78 * std::f32::consts::PI + u * std::f32::consts::PI;
        let phi1 = 2.22 * std::f32::consts::PI + u * std::f32::consts::PI;
        let phi = phi0 + f * (phi1 - phi0);
        let mut p = c_loop + phi.cos() * e_up + phi.sin() * e_fwd;

        if f < 0.20 {
            let s = 1.0 - f / 0.20;
            let w = s * s * (3.0 - 2.0 * s);
            p = p.lerp(pin_l, w);
        } else if f > 0.80 {
            let s = (f - 0.80) / 0.20;
            let w = s * s * (3.0 - 2.0 * s);
            p = p.lerp(pin_r, w);
        }

        if t < 0.55 && f > 0.72 {
            let w_bow = (1.0 - t / 0.55).clamp(0.0, 1.0)
                * (((f - 0.72) / 0.28) * std::f32::consts::PI).sin().max(0.0);
            p.z -= 0.040 * w_bow;
        }

        if f >= 0.10 && f <= 0.90 {
            if p.y >= -0.12 && p.y <= 0.27 {
                let dx = p.x;
                let dz = p.z + 0.015;
                let r_xz = (dx * dx + dz * dz).sqrt();
                if r_xz < 0.134 {
                    let dir = if r_xz > 1e-4 {
                        Vec2::new(dx, dz) / r_xz
                    } else {
                        Vec2::new(0.0, -1.0)
                    };
                    p.x = dir.x * 0.134;
                    p.z = -0.015 + dir.y * 0.134;
                }
            }
            if p.x > 0.04 && p.z.abs() < 0.095 && p.y > 0.24 {
                p.y = p.y.max(0.376);
            }
        }
        p
    }

    fn hand_finger_pocket_skel(&self, side: &str) -> Option<(Vec3, Vec3)> {
        let h_idx = *self.bone_idx.get(&format!("{side}Hand"))?;
        let ha = self.global_pose[h_idx].w_axis.truncate();
        let pocket = if let (Some(&i_idx), Some(&m_idx)) = (
            self.bone_idx.get(&format!("{side}IndexProximal")),
            self.bone_idx.get(&format!("{side}MiddleProximal")),
        ) {
            let mid = 0.5 * (self.global_pose[i_idx].w_axis.truncate() + self.global_pose[m_idx].w_axis.truncate());
            mid + (mid - ha).normalize_or_zero() * 0.022
        } else if let Some(&l_idx) = self.bone_idx.get(&format!("{side}LowerArm")) {
            let el = self.global_pose[l_idx].w_axis.truncate();
            ha + (ha - el).normalize_or_zero() * 0.048
        } else {
            ha
        };
        Some((ha, pocket))
    }

    fn solve_finger_pocket_to_strap_ik(
        &mut self,
        side: &str,
        p_strap_skel: Vec3,
        strap_tan_skel: Vec3,
        sign: f32,
        weight: f32,
    ) {
        if weight <= 1e-3 {
            return;
        }
        let Some((ha_skel, pocket_skel)) = self.hand_finger_pocket_skel(side) else {
            return;
        };
        let wrist_target_skel = p_strap_skel - (pocket_skel - ha_skel);
        let pole = Vec3::new(sign * 0.55, -0.72, 0.42).normalize();
        self.solve_two_bone_arm_ik(side, wrist_target_skel, pole, weight);

        // Gently align finger-curl axis perpendicular to strap_tan_skel
        if let (Some(&h_idx), Some(&i_idx)) = (
            self.bone_idx.get(&format!("{side}Hand")),
            self.bone_idx.get(&format!("{side}IndexProximal")),
        ) {
            let ha_now = self.global_pose[h_idx].w_axis.truncate();
            let idx_now = self.global_pose[i_idx].w_axis.truncate();
            let cur_dir = (idx_now - ha_now).normalize_or_zero();
            let tangent = strap_tan_skel.normalize_or_zero();
            if cur_dir.length_squared() > 0.5 && tangent.length_squared() > 0.5 {
                let perp = (cur_dir - tangent * cur_dir.dot(tangent)).normalize_or_zero();
                let tgt_dir = if perp.length_squared() > 0.25 {
                    perp
                } else {
                    Vec3::new(-sign * 0.4, 0.0, -0.9).normalize()
                };
                self.aim_bone_toward(&format!("{side}Hand"), ha_now, idx_now, ha_now + tgt_dir * 0.08, (weight * 0.45).clamp(0.0, 0.45));
                let rest_h = self.node_rest_r[h_idx];
                let rel_h = (rest_h.inverse() * self.node_r[h_idx]).normalize();
                let mut qh = rel_h;
                if qh.w < 0.0 {
                    qh = -qh;
                }
                let ang = 2.0 * qh.xyz().length().atan2(qh.w);
                let max_h = 35.0_f32.to_radians();
                if ang > max_h && ang > 1e-5 {
                    self.node_r[h_idx] = (rest_h * Quat::from_axis_angle(qh.xyz().normalize(), max_h)).normalize();
                }
                self.update_global_poses();
            }
        }
    }

    pub fn sample_dynamic_strap_point_sp(&self, frac: f32) -> Vec3 {
        let f = frac.clamp(0.0, 1.0);
        let mut p = self.sample_base_strap_point_sp(f);
        let pin_fade = (f / 0.08).clamp(0.0, 1.0).min(((1.0 - f) / 0.08).clamp(0.0, 1.0));

        let w_l = if self.strap_phys.l_pinch_sp.length_squared() > 1e-5 {
            (self.strap_phys.l_grip / 0.20).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let w_r = if self.strap_phys.r_pinch_sp.length_squared() > 1e-5 {
            (self.strap_phys.r_grip / 0.20).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let dl = (self.strap_phys.l_pinch_sp - self.sample_base_strap_point_sp(self.strap_phys.l_grip_f))
            .clamp_length_max(0.28);
        let dr = (self.strap_phys.r_pinch_sp - self.sample_base_strap_point_sp(self.strap_phys.r_grip_f))
            .clamp_length_max(0.28);
        let bl = (-((f - self.strap_phys.l_grip_f) / 0.09).powi(2)).exp();
        let br = (-((f - self.strap_phys.r_grip_f) / 0.09).powi(2)).exp();

        if w_l > 0.05 && w_r > 0.05 {
            let b_lr = (-((self.strap_phys.l_grip_f - self.strap_phys.r_grip_f) / 0.09).powi(2)).exp();
            if b_lr < 0.92 {
                let det = (1.0 - b_lr * b_lr).max(0.14);
                let cl = ((dl * w_l - dr * w_r * b_lr) / det).clamp_length_max(0.30);
                let cr = ((dr * w_r - dl * w_l * b_lr) / det).clamp_length_max(0.30);
                p += (cl * bl + cr * br) * pin_fade;
            } else {
                let d_avg = (dl * w_l + dr * w_r) / (w_l + w_r);
                let b_avg = (bl * w_l + br * w_r) / (w_l + w_r);
                p += d_avg * (w_l.max(w_r) * b_avg * pin_fade);
            }
        } else if w_l > 0.05 {
            p += dl * (w_l * bl * pin_fade);
        } else if w_r > 0.05 {
            p += dr * (w_r * br * pin_fade);
        }

        if f >= 0.10 && f <= 0.90 && p.y >= -0.12 && p.y <= 0.27 {
            let dx = p.x;
            let dz = p.z + 0.015;
            let r_xz = (dx * dx + dz * dz).sqrt();
            if r_xz < 0.132 {
                let dir = if r_xz > 1e-4 {
                    Vec2::new(dx, dz) / r_xz
                } else {
                    Vec2::new(0.0, -1.0)
                };
                p.x = dir.x * 0.132;
                p.z = -0.015 + dir.y * 0.132;
            }
        }
        p
    }

    pub fn refresh_strap_pinch_points(&mut self) {
        if !self.is_keytar_worn_active() || !self.bone_idx.contains_key("Spine") {
            return;
        }
        let sp_inv = self.get_keytar_spine_frame().inverse();
        self.strap_phys.l_pinch_sp = self
            .hand_finger_pocket_skel("Left")
            .map(|(_, pocket)| sp_inv.transform_point3(pocket))
            .unwrap_or(Vec3::ZERO);
        self.strap_phys.r_pinch_sp = self
            .hand_finger_pocket_skel("Right")
            .map(|(_, pocket)| sp_inv.transform_point3(pocket))
            .unwrap_or(Vec3::ZERO);
    }

    pub fn step_keytar_strap_physics(&mut self, dt: f32) -> bool {
        self.step_keytar_strap_physics_with_params(dt, 9.81, 3.4)
    }

    pub fn step_keytar_strap_physics_with_params(&mut self, dt: f32, gravity: f32, keytar_mass: f32) -> bool {
        if self.keytar_mode == KeytarMode::Hidden || dt <= 0.0 || !self.bone_idx.contains_key("Spine") {
            return false;
        }
        let dt_c = dt.clamp(0.001, 0.05);
        // Smooth pickup / putdown transition between Stand (0.0) and Worn (1.0)
        if (self.keytar_pickup_t - self.keytar_pickup_target).abs() > 1e-4 {
            let step = (self.keytar_pickup_target - self.keytar_pickup_t).clamp(-1.25 * dt_c, 1.25 * dt_c);
            self.keytar_pickup_t = (self.keytar_pickup_t + step).clamp(0.0, 1.0);
        }
        if self.keytar_pickup_t > 0.02 && self.keytar_pickup_t < 0.98 {
            let root_m = Mat4::from_translation(self.root_pos) * Mat4::from_rotation_y(self.root_yaw);
            let kt_w = self.get_keytar_display_world_mat(root_m);
            let grip_w = kt_w.transform_point3(Vec3::new(-0.08, 0.02, -0.15));
            let grip_skel = root_m.inverse().transform_point3(grip_w);
            let reach_w = (self.keytar_pickup_t * std::f32::consts::PI).sin().clamp(0.0, 1.0) * 0.85;
            self.solve_two_bone_arm_ik("Left", grip_skel, Vec3::new(-0.3, -0.3, 0.8).normalize(), reach_w);
        }
        if !self.is_keytar_worn_active() {
            return (self.keytar_pickup_t - self.keytar_pickup_target).abs() > 1e-4;
        }
        self.strap_phys.release_lock_t = (self.strap_phys.release_lock_t - dt_c).max(0.0);
        let release_locked = self.strap_phys.release_lock_t > 0.0;
        let sp_frame = self.get_keytar_spine_frame();
        let sp_inv = sp_frame.inverse();

        // 2-DOF damped pendulum inertia driven by Spine linear acceleration
        let spine_pos = sp_frame.w_axis.truncate();
        let spine_acc_sp = if let Some(prev_p) = self.strap_phys.prev_spine_pos {
            let v_now = (spine_pos - prev_p) / dt_c;
            let acc_w = (v_now - self.strap_phys.prev_spine_vel) / dt_c;
            self.strap_phys.prev_spine_vel = v_now;
            sp_inv.transform_vector3(acc_w)
        } else {
            self.strap_phys.prev_spine_vel = Vec3::ZERO;
            Vec3::ZERO
        };
        self.strap_phys.prev_spine_pos = Some(spine_pos);

        let omega = 4.2_f32
            * ((gravity.max(0.5) / 9.81) * (3.4 / keytar_mass.max(0.4)))
                .sqrt()
                .clamp(0.45, 2.2);
        let inertia_gain = (keytar_mass.max(0.4) / 3.4).sqrt().clamp(0.5, 2.0);
        let zeta = 0.55_f32;
        let acc_p = -omega * omega * self.strap_phys.swing_pitch
            - 2.0 * zeta * omega * self.strap_phys.swing_pitch_vel
            + (spine_acc_sp.z * 0.14 * inertia_gain).clamp(-0.95, 0.95);
        let acc_r = -omega * omega * self.strap_phys.swing_roll
            - 2.0 * zeta * omega * self.strap_phys.swing_roll_vel
            + (-spine_acc_sp.x * 0.14 * inertia_gain).clamp(-0.95, 0.95);
        self.strap_phys.swing_pitch_vel += acc_p * dt_c;
        self.strap_phys.swing_roll_vel += acc_r * dt_c;
        let max_ang = 5.0_f32.to_radians();
        self.strap_phys.swing_pitch = (self.strap_phys.swing_pitch + self.strap_phys.swing_pitch_vel * dt_c).clamp(-max_ang, max_ang);
        self.strap_phys.swing_roll = (self.strap_phys.swing_roll + self.strap_phys.swing_roll_vel * dt_c).clamp(-max_ang, max_ang);

        let sp_rot = Mat3::from_mat4(sp_frame);
        let pocket_sp = |side: &str| -> Option<(Vec3, Vec3)> {
            let (ha, pocket) = self.hand_finger_pocket_skel(side)?;
            Some((sp_inv.transform_point3(pocket), sp_inv.transform_point3(ha)))
        };

        let l_pair = pocket_sp("Left");
        let r_pair = pocket_sp("Right");
        let l_raw_opt = l_pair.map(|x| x.0);
        let r_raw_opt = r_pair.map(|x| x.0);

        let mut f_pull = 0.0_f32;
        let engage_alpha = 1.0 - (-18.0 * dt_c).exp();
        let release_alpha = 1.0 - (-30.0 * dt_c).exp();

        let eval_causal_hand = |pair_opt: Option<(Vec3, Vec3)>, is_left: bool| -> (f32, f32, f32, Vec3, bool) {
            let prev_opt = if is_left {
                self.strap_phys.prev_l_palm_sp
            } else {
                self.strap_phys.prev_r_palm_sp
            };
            let cur_grip = if is_left {
                self.strap_phys.l_grip
            } else {
                self.strap_phys.r_grip
            };
            let Some((pocket, wrist)) = pair_opt else {
                return (cur_grip * (1.0 - release_alpha), 0.0, 0.5, Vec3::ZERO, false);
            };
            let mut best_d2 = 1e9_f32;
            let mut best_f = 0.5_f32;
            let mut found = false;
            for k in 3..34 {
                let f = (k as f32) / 36.0;
                let p = self.sample_base_strap_point_sp(f);
                let zone_ok = if is_left {
                    p.z <= -0.045 && p.x <= 0.02
                } else {
                    p.z <= -0.045 && p.x >= -0.02
                };
                if zone_ok {
                    let d2 = p.distance_squared(pocket).min(p.distance_squared(wrist));
                    if d2 < best_d2 {
                        best_d2 = d2;
                        best_f = f;
                        found = true;
                    }
                }
            }
            let d_raw = best_d2.sqrt();
            let mut p_on_strap = self.sample_base_strap_point_sp(best_f);
            let reach_thresh = if cur_grip > 0.30 { 0.27 } else { 0.165 };
            let mut g_tgt = if !release_locked
                && found
                && d_raw < reach_thresh
                && pocket.z < -0.02
                && pocket.y > 0.04
                && pocket.x > -0.22
                && pocket.x < 0.215
            {
                ((reach_thresh - d_raw) / 0.055).clamp(0.0, 1.0)
            } else {
                0.0
            };
            if cur_grip <= 0.30 || d_raw > 0.20 {
                if let Some(prev_p) = prev_opt {
                    let radial = (pocket - p_on_strap).normalize_or(Vec3::NEG_Z);
                    let v_sep = radial.dot(pocket - prev_p) / dt_c;
                    if v_sep > 0.10 {
                        g_tgt *= 1.0 - ((v_sep - 0.10) / 0.12).clamp(0.0, 1.0);
                    }
                }
            }
            let rel_a = if release_locked || !found || d_raw > reach_thresh {
                1.0 - (-26.0 * dt_c).exp()
            } else {
                release_alpha
            };
            let alpha = if g_tgt < cur_grip { rel_a } else { engage_alpha };
            let new_grip = cur_grip + (g_tgt - cur_grip) * alpha;

            let t_hat = if p_on_strap.x < 0.05 {
                Vec3::new(0.45, 0.88, 0.05).normalize()
            } else {
                Vec3::new(-0.34, 0.90, 0.27).normalize()
            };
            let pull_contrib = if new_grip > 0.20 {
                if let Some(prev_p) = prev_opt {
                    let v_tan = (pocket - prev_p).dot(t_hat) / dt_c;
                    let active_pull = (v_tan.abs() / 0.015).clamp(0.0, 1.0);
                    let s_vel_tgt = (v_tan / 0.011).clamp(-1.15, 1.15);
                    new_grip * active_pull * 38.0 * (s_vel_tgt - self.strap_phys.s_vel)
                } else {
                    0.0
                }
            } else {
                0.0
            };
            if self.strap_phys.s > 0.50 {
                p_on_strap.y = p_on_strap.y.min(0.30);
            }
            (new_grip, pull_contrib, best_f, p_on_strap, found && g_tgt > 0.05)
        };

        let (lg_new, l_pull, l_best_f, l_p_strap, l_active) = eval_causal_hand(l_pair, true);
        let (rg_new, r_pull, r_best_f, r_p_strap, r_active) = eval_causal_hand(r_pair, false);
        self.strap_phys.l_grip = lg_new;
        self.strap_phys.r_grip = rg_new;
        self.strap_phys.l_contact_w = lg_new;
        self.strap_phys.r_contact_w = rg_new;
        if l_active {
            self.strap_phys.l_grip_f = l_best_f.clamp(0.085, 0.915);
            self.strap_phys.l_target_sp = l_p_strap;
        } else {
            self.strap_phys.l_target_sp = Vec3::ZERO;
        }
        if r_active {
            self.strap_phys.r_grip_f = r_best_f.clamp(0.085, 0.915);
            self.strap_phys.r_target_sp = r_p_strap;
        } else {
            self.strap_phys.r_target_sp = Vec3::ZERO;
        }
        if lg_new > 0.05 && rg_new > 0.05 && (self.strap_phys.l_grip_f - self.strap_phys.r_grip_f).abs() < 0.09 {
            let mid = 0.5 * (self.strap_phys.l_grip_f + self.strap_phys.r_grip_f);
            if self.strap_phys.l_grip_f <= self.strap_phys.r_grip_f {
                self.strap_phys.l_grip_f = (mid - 0.045).clamp(0.085, 0.825);
                self.strap_phys.r_grip_f = (self.strap_phys.l_grip_f + 0.09).clamp(0.175, 0.915);
            } else {
                self.strap_phys.r_grip_f = (mid - 0.045).clamp(0.085, 0.825);
                self.strap_phys.l_grip_f = (self.strap_phys.r_grip_f + 0.09).clamp(0.175, 0.915);
            }
        }
        self.strap_phys.prev_l_palm_sp = l_raw_opt;
        self.strap_phys.prev_r_palm_sp = r_raw_opt;
        f_pull += l_pull + r_pull;

        // Finger-Pocket-to-Strap Contact IK + deep 5-finger wrap
        let mut any_wrap = false;
        let l_tgt_ik = self.strap_phys.l_target_sp;
        let r_tgt_ik = self.strap_phys.r_target_sp;
        let l_gf_ik = self.strap_phys.l_grip_f;
        let r_gf_ik = self.strap_phys.r_grip_f;
        for (side, w_g, best_f, p_strap, sign) in [
            ("Left", lg_new, l_gf_ik, l_tgt_ik, -1.0_f32),
            ("Right", rg_new, r_gf_ik, r_tgt_ik, 1.0_f32),
        ] {
            if w_g > 0.10 && p_strap.length_squared() > 1e-5 {
                let p_prev = self.sample_base_strap_point_sp((best_f - 0.04).max(0.0));
                let p_next = self.sample_base_strap_point_sp((best_f + 0.04).min(1.0));
                let tan_skel = sp_rot * (p_next - p_prev).normalize_or(Vec3::X);
                let ik_w = (w_g * 0.85).clamp(0.0, 0.85);
                self.solve_finger_pocket_to_strap_ik(side, sp_frame.transform_point3(p_strap), tan_skel, sign, ik_w);
            }
            if w_g <= 0.04 {
                continue;
            }
            any_wrap = true;
            let sign_z = if side == "Left" { 1.0_f32 } else { -1.0_f32 };
            let curl_deg = 28.0 + 48.0 * w_g;
            for finger in ["Index", "Middle", "Ring", "Little"] {
                let f_scale = if finger == "Index" { 0.92 } else if finger == "Little" { 1.12 } else { 1.0 };
                for seg in ["Proximal", "Intermediate", "Distal"] {
                    let bkey = format!("{side}{finger}{seg}");
                    self.set_skel_rot(&bkey, Quat::from_rotation_z((sign_z * curl_deg * f_scale).to_radians()));
                }
            }
            self.set_skel_rot(
                &format!("{side}ThumbProximal"),
                Quat::from_rotation_y((-sign_z * (22.0 + 32.0 * w_g)).to_radians()),
            );
            self.set_skel_rot(
                &format!("{side}ThumbDistal"),
                Quat::from_rotation_y((-sign_z * (20.0 + 30.0 * w_g)).to_radians()),
            );
        }
        if any_wrap {
            self.update_global_poses();
            self.refresh_strap_pinch_points();
        }

        let s_prev = self.strap_phys.s;
        let s = self.strap_phys.s;
        if (lg_new + rg_new) < 0.12 && (s < 0.10 || s > 0.90) && self.strap_phys.s_vel.abs() < 0.05 {
            self.strap_phys.s_vel = 0.0;
        } else {
            let f_contour = -0.35 * (2.0 * std::f32::consts::PI * s).sin();
            let f_damp = -1.65 * self.strap_phys.s_vel;
            let s_vel_prev = self.strap_phys.s_vel;
            self.strap_phys.s_vel = (self.strap_phys.s_vel + (f_pull + f_contour + f_damp) * dt_c).clamp(-1.15, 1.15);
            self.strap_phys.s = (self.strap_phys.s + self.strap_phys.s_vel * dt_c).clamp(0.0, 1.0);
            if (self.strap_phys.s >= 1.0 && self.strap_phys.s_vel > 0.0)
                || (self.strap_phys.s <= 0.0 && self.strap_phys.s_vel < 0.0)
            {
                self.strap_phys.s_vel = 0.0;
            }
            let s_acc = (self.strap_phys.s_vel - s_vel_prev) / dt_c;
            self.strap_phys.swing_roll_vel += (s_acc * 0.08).clamp(-0.6, 0.6) * dt_c;
        }
        if (s_prev < 0.96 && self.strap_phys.s >= 0.96) || (s_prev > 0.04 && self.strap_phys.s <= 0.04) {
            self.strap_phys.release_lock_t = 2.85;
        }

        self.keytar_sling_t = self.strap_phys.s;
        self.keytar_sling_target = self.strap_phys.s;
        self.keytar_mode = if self.strap_phys.s > 0.5 {
            KeytarMode::Back
        } else {
            KeytarMode::Front
        };
        self.is_keytar_slinging()
    }

    pub fn enforce_post_smooth_strap_grip(&mut self) {
        if self.keytar_mode == KeytarMode::Hidden
            || !self.bone_idx.contains_key("Spine")
            || self.strap_phys.release_lock_t > 0.0
        {
            return;
        }
        let thresh = if self.is_keytar_slinging() { 0.22 } else { 0.45 };
        let l_eff = if self.strap_phys.l_grip > thresh { self.strap_phys.l_grip } else { 0.0 };
        let r_eff = if self.strap_phys.r_grip > thresh { self.strap_phys.r_grip } else { 0.0 };
        if l_eff <= thresh && r_eff <= thresh {
            return;
        }

        let sp_frame = self.get_keytar_spine_frame();
        let sp_inv = sp_frame.inverse();
        let sp_rot = Mat3::from_mat4(sp_frame);
        let kt_pair = self.keytar_tilted_frame_skel().map(|kt| {
            let kt_loc = sp_inv * kt;
            (kt_loc, kt_loc.inverse(), self.keytar_obb_defs())
        });
        let mut touched = false;
        for (side, eff_w, grip_f, raw_tgt_sp, sign) in [
            ("Left", l_eff, self.strap_phys.l_grip_f, self.strap_phys.l_target_sp, -1.0_f32),
            ("Right", r_eff, self.strap_phys.r_grip_f, self.strap_phys.r_target_sp, 1.0_f32),
        ] {
            if eff_w > thresh && raw_tgt_sp.length_squared() > 1e-5 {
                let mut target_sp = raw_tgt_sp;
                if let Some((kt_loc, kt_inv, obbs)) = kt_pair {
                    let pk = kt_inv.transform_point3(target_sp);
                    let pk_out = push_out_of_keytar_pair(pk, obbs, 0.044, true);
                    if pk_out != pk {
                        target_sp = kt_loc.transform_point3(pk_out);
                    }
                }
                target_sp.z = target_sp.z.min(-0.11);
                if side == "Left" {
                    target_sp.x = target_sp.x.min(-0.055);
                } else {
                    target_sp.x = target_sp.x.max(0.055);
                }
                if target_sp.y >= -0.14 && target_sp.y <= 0.28 {
                    let dz = target_sp.z + 0.015;
                    let r_xz = (target_sp.x * target_sp.x + dz * dz).sqrt();
                    if r_xz < 0.148 {
                        let dir = if r_xz > 1e-4 {
                            Vec2::new(target_sp.x, dz) / r_xz
                        } else {
                            Vec2::new(0.0, -1.0)
                        };
                        target_sp.x = dir.x * 0.148;
                        target_sp.z = -0.015 + dir.y * 0.148;
                    }
                }
                let p_prev = self.sample_base_strap_point_sp((grip_f - 0.04).max(0.0));
                let p_next = self.sample_base_strap_point_sp((grip_f + 0.04).min(1.0));
                let tan_skel = sp_rot * (p_next - p_prev).normalize_or(Vec3::X);
                let prev_pen = self.measure_arm_keytar_bone_penetration();
                let u_idx = self.bone_idx.get(&format!("{side}UpperArm")).copied();
                let l_idx = self.bone_idx.get(&format!("{side}LowerArm")).copied();
                let h_idx = self.bone_idx.get(&format!("{side}Hand")).copied();
                let prev_u = u_idx.map(|i| self.node_r[i]);
                let prev_l = l_idx.map(|i| self.node_r[i]);
                let prev_h = h_idx.map(|i| self.node_r[i]);
                self.solve_finger_pocket_to_strap_ik(
                    side,
                    sp_frame.transform_point3(target_sp),
                    tan_skel,
                    sign,
                    (eff_w * 0.90).clamp(0.0, 0.90),
                );
                if self.measure_arm_keytar_bone_penetration() > prev_pen + 0.0002 {
                    if let (Some(i), Some(q)) = (u_idx, prev_u) { self.node_r[i] = q; }
                    if let (Some(i), Some(q)) = (l_idx, prev_l) { self.node_r[i] = q; }
                    if let (Some(i), Some(q)) = (h_idx, prev_h) { self.node_r[i] = q; }
                    self.update_global_poses();
                } else {
                    touched = true;
                }
            }
        }

        if touched {
            const ARM_BONES: [&str; 6] = [
                "LeftUpperArm",
                "LeftLowerArm",
                "LeftHand",
                "RightUpperArm",
                "RightLowerArm",
                "RightHand",
            ];
            if self.has_prev_arm {
                let max_post_ang = 2.6_f32.to_radians();
                for (k, &bname) in ARM_BONES.iter().enumerate() {
                    if let Some(&idx) = self.bone_idx.get(bname) {
                        let prev_f = self.prev_frame_arm_r[k].normalize();
                        let mut cur = self.node_r[idx].normalize();
                        if prev_f.dot(cur) < 0.0 {
                            cur = -cur;
                        }
                        let ang = prev_f.angle_between(cur);
                        let capped = if ang > max_post_ang && ang > 1e-5 {
                            prev_f.slerp(cur, (max_post_ang / ang).clamp(0.0, 1.0)).normalize()
                        } else {
                            cur
                        };
                        self.node_r[idx] = capped;
                        self.prev_arm_r[k] = capped;
                    }
                }
            }
            self.update_global_poses();
            self.resolve_arm_arm_self_collision(8);
            if self.has_prev_arm {
                for (k, &bname) in ARM_BONES.iter().enumerate() {
                    if let Some(&idx) = self.bone_idx.get(bname) {
                        self.prev_arm_r[k] = self.node_r[idx].normalize();
                    }
                }
            }
        }
    }

    pub fn clamp_arm_anatomical_limits(&mut self) {
        let max_twist = 55.0_f32.to_radians();
        let max_swing = 136.0_f32.to_radians();
        let max_wrist = 68.0_f32.to_radians();

        for (side, sign) in [("Left", -1.0_f32), ("Right", 1.0_f32)] {
            if let Some(&u_idx) = self.bone_idx.get(&format!("{side}UpperArm")) {
                let rest = self.node_rest_r[u_idx];
                let mut q_rel = (rest.inverse() * self.node_r[u_idx]).normalize();
                if q_rel.w < 0.0 {
                    q_rel = -q_rel;
                }
                let mut q_twist = Quat::from_xyzw(q_rel.x, 0.0, 0.0, q_rel.w).normalize();
                if q_twist.w < 0.0 {
                    q_twist = -q_twist;
                }
                let q_swing = (q_rel * q_twist.inverse()).normalize();
                let twist_ang = (2.0 * q_twist.x.atan2(q_twist.w)).clamp(-max_twist, max_twist);
                let q_twist_c = Quat::from_rotation_x(twist_ang);

                let mut q_sw = q_swing;
                if q_sw.w < 0.0 {
                    q_sw = -q_sw;
                }
                let sw_ang = 2.0 * q_sw.xyz().length().atan2(q_sw.w);
                let q_sw_c = if sw_ang > max_swing && sw_ang > 1e-5 {
                    Quat::from_axis_angle(q_sw.xyz().normalize(), max_swing)
                } else {
                    q_sw
                };
                self.node_r[u_idx] = (rest * q_sw_c * q_twist_c).normalize();
            }

            if let Some(&l_idx) = self.bone_idx.get(&format!("{side}LowerArm")) {
                let rest = self.node_rest_r[l_idx];
                let mut q_rel = (rest.inverse() * self.node_r[l_idx]).normalize();
                if q_rel.w < 0.0 {
                    q_rel = -q_rel;
                }
                let (mut ey, mut ex, mut ez) = q_rel.to_euler(glam::EulerRot::YXZ);
                if sign < 0.0 {
                    ey = ey.clamp(-145.0_f32.to_radians(), 5.0_f32.to_radians());
                } else {
                    ey = ey.clamp(-5.0_f32.to_radians(), 145.0_f32.to_radians());
                }
                ex = ex.clamp(-55.0_f32.to_radians(), 55.0_f32.to_radians());
                ez = ez.clamp(-12.0_f32.to_radians(), 12.0_f32.to_radians());
                let q_clamped = Quat::from_euler(glam::EulerRot::YXZ, ey, ex, ez).normalize();
                self.node_r[l_idx] = (rest * q_clamped).normalize();
            }

            if let Some(&h_idx) = self.bone_idx.get(&format!("{side}Hand")) {
                let rest = self.node_rest_r[h_idx];
                let mut q_rel = (rest.inverse() * self.node_r[h_idx]).normalize();
                if q_rel.w < 0.0 {
                    q_rel = -q_rel;
                }
                let ang = 2.0 * q_rel.xyz().length().atan2(q_rel.w);
                if ang > max_wrist && ang > 1e-5 {
                    let q_c = Quat::from_axis_angle(q_rel.xyz().normalize(), max_wrist);
                    self.node_r[h_idx] = (rest * q_c).normalize();
                }
            }
        }
        self.update_global_poses();
    }

    pub fn clamp_arm_anatomical_limits_for_motion(&mut self) {
        let max_twist = 95.0_f32.to_radians();
        let max_swing = 155.0_f32.to_radians();
        let max_wrist = 78.0_f32.to_radians();

        for (side, sign) in [("Left", -1.0_f32), ("Right", 1.0_f32)] {
            if let Some(&u_idx) = self.bone_idx.get(&format!("{side}UpperArm")) {
                let rest = self.node_rest_r[u_idx];
                let mut q_rel = (rest.inverse() * self.node_r[u_idx]).normalize();
                if q_rel.w < 0.0 {
                    q_rel = -q_rel;
                }
                let mut q_twist = Quat::from_xyzw(q_rel.x, 0.0, 0.0, q_rel.w).normalize();
                if q_twist.w < 0.0 {
                    q_twist = -q_twist;
                }
                let q_swing = (q_rel * q_twist.inverse()).normalize();
                let twist_ang = (2.0 * q_twist.x.atan2(q_twist.w)).clamp(-max_twist, max_twist);
                let q_twist_c = Quat::from_rotation_x(twist_ang);

                let mut q_sw = q_swing;
                if q_sw.w < 0.0 {
                    q_sw = -q_sw;
                }
                let sw_ang = 2.0 * q_sw.xyz().length().atan2(q_sw.w);
                let q_sw_c = if sw_ang > max_swing && sw_ang > 1e-5 {
                    Quat::from_axis_angle(q_sw.xyz().normalize(), max_swing)
                } else {
                    q_sw
                };
                self.node_r[u_idx] = (rest * q_sw_c * q_twist_c).normalize();
            }

            if let Some(&l_idx) = self.bone_idx.get(&format!("{side}LowerArm")) {
                let rest = self.node_rest_r[l_idx];
                let mut q_rel = (rest.inverse() * self.node_r[l_idx]).normalize();
                if q_rel.w < 0.0 {
                    q_rel = -q_rel;
                }
                let (mut ey, mut ex, mut ez) = q_rel.to_euler(glam::EulerRot::YXZ);
                if sign < 0.0 {
                    ey = ey.clamp(-152.0_f32.to_radians(), 8.0_f32.to_radians());
                } else {
                    ey = ey.clamp(-8.0_f32.to_radians(), 152.0_f32.to_radians());
                }
                ex = ex.clamp(-95.0_f32.to_radians(), 95.0_f32.to_radians());
                ez = ez.clamp(-38.0_f32.to_radians(), 38.0_f32.to_radians());
                let q_clamped = Quat::from_euler(glam::EulerRot::YXZ, ey, ex, ez).normalize();
                self.node_r[l_idx] = (rest * q_clamped).normalize();
            }

            if let Some(&h_idx) = self.bone_idx.get(&format!("{side}Hand")) {
                let rest = self.node_rest_r[h_idx];
                let mut q_rel = (rest.inverse() * self.node_r[h_idx]).normalize();
                if q_rel.w < 0.0 {
                    q_rel = -q_rel;
                }
                let ang = 2.0 * q_rel.xyz().length().atan2(q_rel.w);
                if ang > max_wrist && ang > 1e-5 {
                    let q_c = Quat::from_axis_angle(q_rel.xyz().normalize(), max_wrist);
                    self.node_r[h_idx] = (rest * q_c).normalize();
                }
            }
        }
        self.update_global_poses();
    }

    #[allow(dead_code)]
    pub fn reset_arm_smoother(&mut self) {
        self.has_prev_arm = false;
    }

    pub fn smooth_arm_post_solve(&mut self, dt: f32) {
        self.smooth_arm_post_solve_with_rate(dt, 2.1);
    }

    pub fn smooth_arm_post_solve_with_rate(&mut self, dt: f32, max_ang_rate: f32) {
        const ARM_BONES: [&str; 6] = [
            "LeftUpperArm",
            "LeftLowerArm",
            "LeftHand",
            "RightUpperArm",
            "RightLowerArm",
            "RightHand",
        ];
        if !self.has_prev_arm || dt <= 0.0 {
            for (k, &bname) in ARM_BONES.iter().enumerate() {
                if let Some(&idx) = self.bone_idx.get(bname) {
                    self.prev_arm_r[k] = self.node_r[idx];
                    self.prev_frame_arm_r[k] = self.node_r[idx];
                }
            }
            self.has_prev_arm = true;
            return;
        }
        self.prev_frame_arm_r = self.prev_arm_r;
        let dt_c = dt.clamp(0.001, 0.05);
        let damp = 1.0 - (-24.0 * dt_c).exp();
        let max_step = max_ang_rate.max(0.5) * dt_c;
        for (k, &bname) in ARM_BONES.iter().enumerate() {
            let Some(&idx) = self.bone_idx.get(bname) else {
                continue;
            };
            let prev = self.prev_arm_r[k].normalize();
            let mut tgt = self.node_r[idx].normalize();
            if prev.dot(tgt) < 0.0 {
                tgt = -tgt;
            }
            let ang = prev.angle_between(tgt);
            let filtered = if ang < 1e-5 {
                tgt
            } else {
                let t = if ang > max_step {
                    damp.min(max_step / ang)
                } else {
                    damp
                };
                prev.slerp(tgt, t.clamp(0.0, 1.0)).normalize()
            };
            self.node_r[idx] = filtered;
            self.prev_arm_r[k] = filtered;
        }
        self.update_global_poses();
        self.resolve_arm_arm_self_collision(4);
    }

    fn push_point_out_of_keytar_obb(
        p_kt: Vec3,
        p_sp_orig: Vec3,
        sh_sp_orig: Vec3,
        kt_cur_local: Mat4,
        max_reach: f32,
        side: &str,
        kt_radius: f32,
        raw_radius: f32,
        center_k: Vec3,
        half_k: Vec3,
        is_neck: bool,
    ) -> (bool, Vec3, f32) {
        let r_tilt = Mat3::from_rotation_z(-11.0_f32.to_radians());
        let p_k = r_tilt.transpose() * p_kt;
        let he = half_k + Vec3::splat(kt_radius);
        let d = p_k - center_k;
        if d.x.abs() >= he.x || d.y.abs() >= he.y || d.z.abs() >= he.z {
            return (false, p_kt, 0.0);
        }

        let side_face = if !is_neck {
            ((center_k.x + he.x) - p_k.x, Vec3::new(center_k.x + he.x, p_k.y, p_k.z))
        } else {
            (p_k.x - (center_k.x - he.x), Vec3::new(center_k.x - he.x, p_k.y, p_k.z))
        };
        let candidates = [
            (p_k.z - (center_k.z - he.z), Vec3::new(p_k.x, p_k.y, center_k.z - he.z)),
            ((center_k.z + he.z) - p_k.z, Vec3::new(p_k.x, p_k.y, center_k.z + he.z)),
            ((center_k.y + he.y) - p_k.y, Vec3::new(p_k.x, center_k.y + he.y, p_k.z)),
            (p_k.y - (center_k.y - he.y), Vec3::new(p_k.x, center_k.y - he.y, p_k.z)),
            side_face,
        ];

        let mut best_cost = 1e9_f32;
        let mut best_k = p_k;
        let mut best_pen = 0.0_f32;

        for (pen, cand_k) in candidates {
            let cand_sp = kt_cur_local.transform_point3(r_tilt * cand_k);
            let mut cost = pen;
            let over_reach = ((cand_sp - sh_sp_orig).length() - max_reach * 1.06).max(0.0);
            cost += over_reach * 2.5;
            let v_orig = (p_sp_orig - sh_sp_orig).normalize_or_zero();
            let v_cand = (cand_sp - sh_sp_orig).normalize_or_zero();
            if v_orig.length_squared() > 0.5 && v_cand.length_squared() > 0.5 {
                let cos_rot = v_orig.dot(v_cand).clamp(-1.0, 1.0);
                cost += (1.0 - cos_rot) * 0.18;
            }
            if cand_sp.y >= -0.14 && cand_sp.y <= 0.26 {
                let r_tor = Vec2::new(cand_sp.x, cand_sp.z + 0.015).length();
                let min_tor = 0.096 + raw_radius;
                if r_tor < min_tor {
                    cost += (min_tor - r_tor) * 3.5;
                }
            }
            if cand_sp.z > 0.07 {
                cost += (cand_sp.z - 0.07) * 3.5;
            }
            if cand_sp.z > 0.13 {
                cost += (cand_sp.z - 0.13) * 8.0;
            }
            if cand_sp.z < 0.02 {
                cost *= 0.90;
            }
            if (side == "Right" && cand_sp.x > 0.08) || (side == "Left" && cand_sp.x < -0.08) {
                cost *= 0.94;
            }
            if cand_sp.y > sh_sp_orig.y + 0.06 && p_sp_orig.y < sh_sp_orig.y + 0.02 {
                cost += (cand_sp.y - sh_sp_orig.y) * 1.5;
            }
            if cand_sp.y < p_sp_orig.y {
                cost *= 0.92;
            }
            if cost < best_cost {
                best_cost = cost;
                best_k = cand_k;
                best_pen = pen;
            }
        }

        (true, r_tilt * best_k, best_pen)
    }

    fn push_point_out_of_obstacles(
        &self,
        p_sp: Vec3,
        sh_sp: Vec3,
        max_reach: f32,
        side: &str,
        radius: f32,
    ) -> (bool, Vec3, f32) {
        let mut cur_sp = p_sp;
        let mut hit = false;
        let mut max_pen = 0.0_f32;

        if cur_sp.y >= -0.22 && cur_sp.y <= 0.26 {
            let fade_lo = ((cur_sp.y + 0.22) / 0.08).clamp(0.0, 1.0);
            let fade_hi = ((0.26 - cur_sp.y) / 0.11).clamp(0.0, 1.0);
            let f_raw = fade_lo.min(fade_hi);
            let fade = f_raw * f_raw * (3.0 - 2.0 * f_raw);
            let cz = -0.015_f32;
            let dx = cur_sp.x;
            let dz = cur_sp.z - cz;
            let dist_xz = (dx * dx + dz * dz).sqrt();
            // Slim anime ribcage/waist (0.090) flaring gently to skirt/hips (0.122) below waist
            let hip_t = ((-cur_sp.y) / 0.15).clamp(0.0, 1.0);
            let torso_base_r = 0.090 + 0.032 * (hip_t * hip_t * (3.0 - 2.0 * hip_t));
            let arm_flesh_r = (radius * 0.48).clamp(0.018, 0.028);
            let r_torso = (torso_base_r + arm_flesh_r) * fade;
            if dist_xz < r_torso {
                max_pen = max_pen.max(r_torso - dist_xz);
                hit = true;
                let dist_xz = (dx * dx + dz * dz).sqrt();
                let dir_xz = if dist_xz > 1e-4 {
                    Vec2::new(dx / dist_xz, dz / dist_xz)
                } else {
                    let out_x = if side == "Left" { -1.0_f32 } else { 1.0_f32 };
                    Vec2::new(out_x, 0.0)
                };
                cur_sp.x = dir_xz.x * r_torso;
                cur_sp.z = cz + dir_xz.y * r_torso;
            }
        }

        // Arm vs continuous Neck -> HeadTop capsule self-collision in Spine-local space
        if let (Some(&nk_idx), Some(&hd_idx)) = (self.bone_idx.get("Neck"), self.bone_idx.get("Head")) {
            let sp_inv = self.get_keytar_spine_frame().inverse();
            let nk_sp = sp_inv.transform_point3(self.global_pose[nk_idx].w_axis.truncate());
            let hd_top_sp = sp_inv.transform_point3(
                self.global_pose[hd_idx].w_axis.truncate() + Vec3::new(0.0, 0.125, -0.005),
            );
            let ab = hd_top_sp - nk_sp;
            let l2 = ab.length_squared();
            let t_seg = if l2 > 1e-8 { ((cur_sp - nk_sp).dot(ab) / l2).clamp(0.0, 1.0) } else { 0.0 };
            let cap_pt = nk_sp + ab * t_seg;
            let arm_head_r = (radius * 0.30).clamp(0.014, 0.019);
            let r_cap = (0.052 + 0.036 * t_seg) + arm_head_r;
            let dc = cur_sp - cap_pt;
            let dist_c = dc.length();
            if dist_c < r_cap {
                max_pen = max_pen.max(r_cap - dist_c);
                hit = true;
                let dir_c = if dist_c > 1e-4 {
                    dc / dist_c
                } else {
                    Vec3::new(if side == "Left" { -1.0 } else { 1.0 }, -0.2, -0.5).normalize()
                };
                cur_sp = cap_pt + dir_c * r_cap;
            }
        }

        if self.is_keytar_worn_active() {
            let kt_extra = 0.038_f32;
            let kt_rad = if self.using_forma_keytar { radius + kt_extra + 0.016 } else { radius };
            let [(b_c, b_h), (n_c, n_h)] = self.keytar_obb_defs();
            let sp_frame = self.get_keytar_spine_frame();
            let kt_cur_local = sp_frame.inverse() * self.get_keytar_current_frame_skel();
            let kt_cur_inv = kt_cur_local.inverse();
            let mut cur_kt = kt_cur_inv.transform_point3(cur_sp);
            let mut cur_sp_mid = cur_sp;
            let mut hit_kt = false;
            let (h1, pos1, pen1) = Self::push_point_out_of_keytar_obb(
                cur_kt, cur_sp_mid, sh_sp, kt_cur_local, max_reach, side, kt_rad, radius, b_c, b_h, false,
            );
            if h1 {
                hit_kt = true;
                cur_kt = pos1;
                cur_sp_mid = kt_cur_local.transform_point3(cur_kt);
                max_pen = max_pen.max(pen1);
            }
            let (h2, pos2, pen2) = Self::push_point_out_of_keytar_obb(
                cur_kt, cur_sp_mid, sh_sp, kt_cur_local, max_reach, side, kt_rad, radius, n_c, n_h, true,
            );
            if h2 {
                hit_kt = true;
                cur_kt = pos2;
                max_pen = max_pen.max(pen2);
            }
            if hit_kt {
                hit = true;
                cur_sp = kt_cur_local.transform_point3(cur_kt);
            }
        }
        (hit, cur_sp, max_pen)
    }

    pub fn resolve_arm_keytar_collisions(&mut self) -> f32 {
        self.resolve_arm_collisions_for_motion(false)
    }

    pub fn resolve_arm_collisions_for_motion(&mut self, motion_active: bool) -> f32 {
        if !self.bone_idx.contains_key("Spine") {
            return 0.0;
        }
        let kt_xform = self.get_keytar_spine_frame();
        let kt_inv = kt_xform.inverse();

        for _outer_round in 0..2 {
            for side in ["Left", "Right"] {
                let u_key = format!("{side}UpperArm");
                let l_key = format!("{side}LowerArm");
                let h_key = format!("{side}Hand");
                let (Some(&u_idx), Some(&l_idx), Some(&h_idx)) = (
                    self.bone_idx.get(&u_key),
                    self.bone_idx.get(&l_key),
                    self.bone_idx.get(&h_key),
                ) else {
                    continue;
                };
                let sh0 = self.global_pose[u_idx].w_axis.truncate();
                let el0 = self.global_pose[l_idx].w_axis.truncate();
                let ha0 = self.global_pose[h_idx].w_axis.truncate();
                let arm_u_len = (el0 - sh0).length();
                let arm_l_len = (ha0 - el0).length();
                let max_reach = arm_u_len + arm_l_len;

                for _ in 0..14 {
                    let mut sh_skel = self.global_pose[u_idx].w_axis.truncate();
                    let mut el_skel = self.global_pose[l_idx].w_axis.truncate();
                    let mut ha_skel = self.global_pose[h_idx].w_axis.truncate();
                    let mut sh_sp = kt_inv.transform_point3(sh_skel);
                    let u_mid_sp = kt_inv.transform_point3(sh_skel.lerp(el_skel, 0.55));
                    let (hit_um, pos_um, _) = self.push_point_out_of_obstacles(u_mid_sp, sh_sp, arm_u_len * 0.55, side, 0.054);
                    if hit_um {
                        self.aim_bone_toward(&u_key, sh_skel, sh_skel.lerp(el_skel, 0.55), kt_xform.transform_point3(pos_um), 0.85);
                        self.update_global_poses();
                        sh_skel = self.global_pose[u_idx].w_axis.truncate();
                        el_skel = self.global_pose[l_idx].w_axis.truncate();
                        ha_skel = self.global_pose[h_idx].w_axis.truncate();
                        sh_sp = kt_inv.transform_point3(sh_skel);
                    }

                    let el_sp = kt_inv.transform_point3(el_skel);
                    let (hit_el, pos_el, _) = self.push_point_out_of_obstacles(el_sp, sh_sp, arm_u_len, side, 0.054);
                    if hit_el {
                        self.aim_bone_toward(&u_key, sh_skel, el_skel, kt_xform.transform_point3(pos_el), 0.95);
                        self.update_global_poses();
                        sh_skel = self.global_pose[u_idx].w_axis.truncate();
                        el_skel = self.global_pose[l_idx].w_axis.truncate();
                        ha_skel = self.global_pose[h_idx].w_axis.truncate();
                        sh_sp = kt_inv.transform_point3(sh_skel);
                    }

                    let tip_dir = (ha_skel - el_skel).normalize_or_zero();
                    let palm_side = tip_dir.cross(Vec3::Y).normalize_or(Vec3::X);
                    let samples = [
                        (0.35_f32, el_skel.lerp(ha_skel, 0.35), 0.056_f32, arm_u_len + 0.35 * arm_l_len, true, 0u8),
                        (0.70_f32, el_skel.lerp(ha_skel, 0.70), 0.054_f32, arm_u_len + 0.70 * arm_l_len, false, 0u8),
                        (1.00_f32, ha_skel, 0.052_f32, max_reach, false, 0u8),
                        (1.00_f32, ha_skel + tip_dir * 0.088, 0.044_f32, max_reach + 0.088, false, 1u8),
                        (1.00_f32, ha_skel + tip_dir * 0.048 + palm_side * 0.034, 0.040_f32, max_reach + 0.055, false, 2u8),
                        (1.00_f32, ha_skel + tip_dir * 0.048 - palm_side * 0.034, 0.040_f32, max_reach + 0.055, false, 3u8),
                    ];

                    let mut best_pen = 0.0_f32;
                    let mut best_pos_sp = Vec3::ZERO;
                    let mut best_sample = samples[0];
                    for s in samples {
                        let p_sp = kt_inv.transform_point3(s.1);
                        let (hit, pos_sp, pen) = self.push_point_out_of_obstacles(p_sp, sh_sp, s.3, side, s.2);
                        if hit && pen > best_pen {
                            best_pen = pen;
                            best_pos_sp = pos_sp;
                            best_sample = s;
                        }
                    }

                    if best_pen > 0.0 {
                        let tgt_skel = kt_xform.transform_point3(best_pos_sp);
                        let unreachable = (tgt_skel - el_skel).length() > arm_l_len * 1.15;
                        let u_weight = if best_sample.4 || unreachable { 0.85 } else { 0.55 };
                        self.aim_bone_toward(&u_key, sh_skel, best_sample.1, tgt_skel, u_weight);
                        self.update_global_poses();

                        let el_now = self.global_pose[l_idx].w_axis.truncate();
                        let ha_now = self.global_pose[h_idx].w_axis.truncate();
                        let td_now = (ha_now - el_now).normalize_or_zero();
                        let ps_now = td_now.cross(Vec3::Y).normalize_or(Vec3::X);
                        let cur_pt_after = match best_sample.5 {
                            1 => ha_now + td_now * 0.088,
                            2 => ha_now + td_now * 0.048 + ps_now * 0.034,
                            3 => ha_now + td_now * 0.048 - ps_now * 0.034,
                            _ => el_now.lerp(ha_now, best_sample.0),
                        };
                        self.aim_bone_toward(&l_key, el_now, cur_pt_after, tgt_skel, 1.0);
                        self.update_global_poses();
                    } else if !hit_el && !hit_um {
                        break;
                    }
                }
            }

            self.resolve_arm_arm_self_collision(8);
        }

        self.resolve_leg_self_collisions();
        self.resolve_leg_self_collisions();
        if motion_active && !self.is_keytar_worn_active() {
            self.clamp_arm_anatomical_limits_for_motion();
        } else {
            self.clamp_arm_anatomical_limits();
        }
        self.resolve_arm_arm_self_collision(6);
        self.measure_arm_penetration()
    }

    pub fn resolve_arm_keytar_post_smooth(&mut self) {
        if !self.is_keytar_worn_active() || !self.bone_idx.contains_key("Spine") {
            return;
        }
        let sp_frame = self.get_keytar_spine_frame();
        let sp_inv = sp_frame.inverse();
        let kt_cur_local = sp_inv * self.get_keytar_current_frame_skel();
        let kt_cur_inv = kt_cur_local.inverse();
        let [(b_c, b_h), (n_c, n_h)] = self.keytar_obb_defs();
        let kt_rad = 0.038_f32;
        let mut any_hit = false;

        for round in 0..2 {
            let mut round_hit = false;
            for side in ["Left", "Right"] {
            let u_key = format!("{side}UpperArm");
            let l_key = format!("{side}LowerArm");
            let h_key = format!("{side}Hand");
            let (Some(&u_idx), Some(&l_idx), Some(&h_idx)) = (
                self.bone_idx.get(&u_key),
                self.bone_idx.get(&l_key),
                self.bone_idx.get(&h_key),
            ) else {
                continue;
            };
            let sh0 = self.global_pose[u_idx].w_axis.truncate();
            let el0 = self.global_pose[l_idx].w_axis.truncate();
            let ha0 = self.global_pose[h_idx].w_axis.truncate();
            let arm_u_len = (el0 - sh0).length();
            let arm_l_len = (ha0 - el0).length();
            let max_reach = arm_u_len + arm_l_len;

            for _ in 0..14 {
                let sh_skel = self.global_pose[u_idx].w_axis.truncate();
                let el_skel = self.global_pose[l_idx].w_axis.truncate();
                let ha_skel = self.global_pose[h_idx].w_axis.truncate();
                let sh_sp = sp_inv.transform_point3(sh_skel);
                let tip_dir = (ha_skel - el_skel).normalize_or_zero();
                let palm_side = tip_dir.cross(Vec3::Y).normalize_or(Vec3::X);

                let pts = [
                    (el_skel, 0.0_f32, arm_u_len, true, 0u8),
                    (el_skel.lerp(ha_skel, 0.35), 0.35_f32, arm_u_len + 0.35 * arm_l_len, false, 0u8),
                    (el_skel.lerp(ha_skel, 0.70), 0.70_f32, arm_u_len + 0.70 * arm_l_len, false, 0u8),
                    (ha_skel, 1.00_f32, max_reach, false, 0u8),
                    (ha_skel + tip_dir * 0.088, 1.00_f32, max_reach + 0.088, false, 1u8),
                    (ha_skel + tip_dir * 0.048 + palm_side * 0.032, 1.00_f32, max_reach + 0.055, false, 2u8),
                    (ha_skel + tip_dir * 0.048 - palm_side * 0.032, 1.00_f32, max_reach + 0.055, false, 3u8),
                ];

                let mut best_pen = 0.0_f32;
                let mut best_tgt_sp = Vec3::ZERO;
                let mut best_pt = pts[0];

                for pt in pts {
                    let p_sp = sp_inv.transform_point3(pt.0);
                    let mut p_kt = kt_cur_inv.transform_point3(p_sp);
                    let mut p_sp_cur = p_sp;
                    let mut pen_pt = 0.0_f32;
                    let (h1, pos1, pen1) = Self::push_point_out_of_keytar_obb(
                        p_kt, p_sp_cur, sh_sp, kt_cur_local, pt.2, side, kt_rad, kt_rad, b_c, b_h, false,
                    );
                    if h1 {
                        p_kt = pos1;
                        p_sp_cur = kt_cur_local.transform_point3(p_kt);
                        pen_pt = pen_pt.max(pen1);
                    }
                    let (h2, pos2, pen2) = Self::push_point_out_of_keytar_obb(
                        p_kt, p_sp_cur, sh_sp, kt_cur_local, pt.2, side, kt_rad, kt_rad, n_c, n_h, true,
                    );
                    if h2 {
                        p_kt = pos2;
                        p_sp_cur = kt_cur_local.transform_point3(p_kt);
                        pen_pt = pen_pt.max(pen2);
                    }
                    if pen_pt > best_pen {
                        best_pen = pen_pt;
                        best_tgt_sp = p_sp_cur;
                        best_pt = pt;
                    }
                }

                if best_pen <= 1e-4 {
                    break;
                }
                any_hit = true;
                round_hit = true;
                let tgt_skel = sp_frame.transform_point3(best_tgt_sp);
                if best_pt.3 {
                    self.aim_bone_toward(&u_key, sh_skel, el_skel, tgt_skel, 0.80);
                    self.update_global_poses();
                } else {
                    self.aim_bone_toward(&u_key, sh_skel, best_pt.0, tgt_skel, 0.80);
                    self.update_global_poses();
                    let el_now = self.global_pose[l_idx].w_axis.truncate();
                    let ha_now = self.global_pose[h_idx].w_axis.truncate();
                    let td_now = (ha_now - el_now).normalize_or_zero();
                    let ps_now = td_now.cross(Vec3::Y).normalize_or(Vec3::X);
                    let cur_pt_after = match best_pt.4 {
                        1 => ha_now + td_now * 0.088,
                        2 => ha_now + td_now * 0.048 + ps_now * 0.032,
                        3 => ha_now + td_now * 0.048 - ps_now * 0.032,
                        _ => el_now.lerp(ha_now, best_pt.1),
                    };
                    self.aim_bone_toward(&l_key, el_now, cur_pt_after, tgt_skel, 1.0);
                    self.update_global_poses();
                }
            }
            }
            if round == 0 && round_hit {
                self.resolve_arm_arm_self_collision(8);
            } else if !round_hit {
                break;
            }
        }

        if any_hit {
            if self.has_prev_arm {
                const ARM_BONES: [&str; 6] = [
                    "LeftUpperArm",
                    "LeftLowerArm",
                    "LeftHand",
                    "RightUpperArm",
                    "RightLowerArm",
                    "RightHand",
                ];
                let max_post_ang = 4.1_f32.to_radians();
                for (k, &bname) in ARM_BONES.iter().enumerate() {
                    if let Some(&idx) = self.bone_idx.get(bname) {
                        let prev_f = self.prev_frame_arm_r[k].normalize();
                        let mut cur = self.node_r[idx].normalize();
                        if prev_f.dot(cur) < 0.0 {
                            cur = -cur;
                        }
                        let ang = prev_f.angle_between(cur);
                        let capped = if ang > max_post_ang && ang > 1e-5 {
                            prev_f.slerp(cur, (max_post_ang / ang).clamp(0.0, 1.0)).normalize()
                        } else {
                            cur
                        };
                        self.node_r[idx] = capped;
                        self.prev_arm_r[k] = capped;
                    }
                }
                self.update_global_poses();
                let prev_kt_pen = self.measure_arm_keytar_bone_penetration();
                let mut snap_arm: [Option<Quat>; 6] = [None; 6];
                for (k, &bname) in ARM_BONES.iter().enumerate() {
                    if let Some(&idx) = self.bone_idx.get(bname) {
                        snap_arm[k] = Some(self.node_r[idx]);
                    }
                }
                self.resolve_arm_arm_self_collision(8);
                if self.measure_arm_keytar_bone_penetration() > prev_kt_pen + 0.0002 {
                    let mut sep_arm: [Option<Quat>; 6] = [None; 6];
                    for (k, &bname) in ARM_BONES.iter().enumerate() {
                        if let Some(&idx) = self.bone_idx.get(bname) {
                            sep_arm[k] = Some(self.node_r[idx]);
                        }
                    }
                    for k in 0..3 {
                        if let (Some(&idx), Some(q)) = (self.bone_idx.get(ARM_BONES[k]), snap_arm[k]) {
                            self.node_r[idx] = q;
                        }
                    }
                    self.update_global_poses();
                    if self.measure_arm_keytar_bone_penetration() > prev_kt_pen + 0.0002 {
                        for k in 0..3 {
                            if let (Some(&idx), Some(q)) = (self.bone_idx.get(ARM_BONES[k]), sep_arm[k]) {
                                self.node_r[idx] = q;
                            }
                        }
                        for k in 3..6 {
                            if let (Some(&idx), Some(q)) = (self.bone_idx.get(ARM_BONES[k]), snap_arm[k]) {
                                self.node_r[idx] = q;
                            }
                        }
                        self.update_global_poses();
                        if self.measure_arm_keytar_bone_penetration() > prev_kt_pen + 0.0002 {
                            for k in 0..3 {
                                if let (Some(&idx), Some(q)) = (self.bone_idx.get(ARM_BONES[k]), snap_arm[k]) {
                                    self.node_r[idx] = q;
                                }
                            }
                            self.update_global_poses();
                        }
                    }
                }
                for (k, &bname) in ARM_BONES.iter().enumerate() {
                    if let Some(&idx) = self.bone_idx.get(bname) {
                        self.prev_arm_r[k] = self.node_r[idx].normalize();
                    }
                }
            }
        }
    }

    pub fn measure_arm_keytar_bone_penetration(&self) -> f32 {
        let Some(kt_skel) = self.keytar_tilted_frame_skel() else {
            return 0.0;
        };
        let kt_inv = kt_skel.inverse();
        let obbs = self.keytar_obb_defs();
        let mut max_pen = 0.0_f32;
        for side in ["Left", "Right"] {
            let (Some(&l_idx), Some(&h_idx)) = (
                self.bone_idx.get(&format!("{side}LowerArm")),
                self.bone_idx.get(&format!("{side}Hand")),
            ) else {
                continue;
            };
            let el = self.global_pose[l_idx].w_axis.truncate();
            let ha = self.global_pose[h_idx].w_axis.truncate();
            let td = (ha - el).normalize_or_zero();
            let ps = td.cross(Vec3::Y).normalize_or(Vec3::X);
            let pts = [
                el,
                el.lerp(ha, 0.35),
                el.lerp(ha, 0.70),
                ha,
                ha + td * 0.088,
                ha + td * 0.048 + ps * 0.032,
                ha + td * 0.048 - ps * 0.032,
            ];
            for pt in pts {
                let pk = kt_inv.transform_point3(pt);
                for &(c, h) in &obbs {
                    let he = h + Vec3::splat(0.028);
                    let d = (pk - c).abs();
                    if d.x < he.x && d.y < he.y && d.z < he.z {
                        max_pen = max_pen.max((he.x - d.x).min(he.y - d.y).min(he.z - d.z));
                    }
                }
            }
        }
        max_pen
    }

    pub fn extract_tactile_obs_16(&self) -> [f32; 16] {
        let mut out = [0.0_f32; 16];
        out[0] = self.strap_phys.s.clamp(0.0, 1.0);
        out[1] = self.strap_phys.s_vel.clamp(-3.0, 3.0);
        out[2] = self.strap_phys.l_grip.clamp(0.0, 1.0);
        out[3] = self.strap_phys.r_grip.clamp(0.0, 1.0);
        out[4] = self.strap_phys.swing_pitch.clamp(-0.5, 0.5);
        out[5] = self.strap_phys.swing_roll.clamp(-0.5, 0.5);

        if !self.bone_idx.contains_key("Spine") {
            return out;
        }
        let sp_frame = self.get_keytar_spine_frame();
        let sp_inv = sp_frame.inverse();

        let palm_sp = |side: &str| -> Option<Vec3> {
            let l_idx = *self.bone_idx.get(&format!("{side}LowerArm"))?;
            let h_idx = *self.bone_idx.get(&format!("{side}Hand"))?;
            let el = self.global_pose[l_idx].w_axis.truncate();
            let ha = self.global_pose[h_idx].w_axis.truncate();
            let palm = ha + (ha - el).normalize_or_zero() * 0.035;
            Some(sp_inv.transform_point3(palm))
        };

        let l_palm = palm_sp("Left");
        let r_palm = palm_sp("Right");

        let min_strap_dist = |p_opt: Option<Vec3>| -> f32 {
            let Some(p) = p_opt else { return 1.0 };
            let mut best_d2 = 1.0_f32;
            for k in 5..32 {
                let f = (k as f32) / 36.0;
                let sp_pt = self.sample_dynamic_strap_point_sp(f);
                if sp_pt.z < -0.015 {
                    best_d2 = best_d2.min(sp_pt.distance_squared(p));
                }
            }
            best_d2.sqrt().clamp(0.0, 1.0)
        };
        out[6] = min_strap_dist(l_palm);
        out[7] = min_strap_dist(r_palm);

        let side_kt_clear = |side: &str| -> f32 {
            let Some(kt_skel) = self.keytar_tilted_frame_skel() else {
                return 0.5;
            };
            let (Some(&l_idx), Some(&h_idx)) = (
                self.bone_idx.get(&format!("{side}LowerArm")),
                self.bone_idx.get(&format!("{side}Hand")),
            ) else {
                return 0.5;
            };
            let kt_inv = kt_skel.inverse();
            let obbs = self.keytar_obb_defs();
            let el = self.global_pose[l_idx].w_axis.truncate();
            let ha = self.global_pose[h_idx].w_axis.truncate();
            let td = (ha - el).normalize_or_zero();
            let ps = td.cross(Vec3::Y).normalize_or(Vec3::X);
            let pts = [
                ha,
                ha + td * 0.088,
                ha + td * 0.048 + ps * 0.032,
                ha + td * 0.048 - ps * 0.032,
            ];
            let mut min_clear = 0.5_f32;
            for pt in pts {
                let pk = kt_inv.transform_point3(pt);
                for &(c, h) in &obbs {
                    let he = h + Vec3::splat(0.028);
                    let q = (pk - c).abs() - he;
                    let signed_d = if q.x < 0.0 && q.y < 0.0 && q.z < 0.0 {
                        q.x.max(q.y).max(q.z)
                    } else {
                        q.max(Vec3::ZERO).length()
                    };
                    min_clear = min_clear.min(signed_d);
                }
            }
            min_clear.clamp(-0.2, 0.5)
        };
        out[8] = side_kt_clear("Left");
        out[9] = side_kt_clear("Right");

        if let Some(lp) = l_palm {
            out[10] = lp.x.clamp(-1.0, 1.0);
            out[11] = lp.y.clamp(-1.0, 1.0);
            out[12] = lp.z.clamp(-1.0, 1.0);
        }
        if let Some(rp) = r_palm {
            out[13] = rp.x.clamp(-1.0, 1.0);
            out[14] = rp.y.clamp(-1.0, 1.0);
            out[15] = rp.z.clamp(-1.0, 1.0);
        }
        out
    }

    pub fn extract_vrm_bone_quats_22(&self) -> [f32; 88] {
        const BONES_22: [&str; 22] = [
            "Hips",
            "LeftUpperLeg",
            "RightUpperLeg",
            "Spine",
            "LeftLowerLeg",
            "RightLowerLeg",
            "Chest",
            "LeftFoot",
            "RightFoot",
            "UpperChest",
            "LeftToes",
            "RightToes",
            "Neck",
            "LeftShoulder",
            "RightShoulder",
            "Head",
            "LeftUpperArm",
            "RightUpperArm",
            "LeftLowerArm",
            "RightLowerArm",
            "LeftHand",
            "RightHand",
        ];
        let mut out = [0.0_f32; 88];
        for (i, &bname) in BONES_22.iter().enumerate() {
            let q = if let Some(&idx) = self.bone_idx.get(bname) {
                let rest = self.node_rest_r[idx];
                (rest.inverse() * self.node_r[idx]).normalize()
            } else {
                Quat::IDENTITY
            };
            let off = i * 4;
            out[off] = q.x;
            out[off + 1] = q.y;
            out[off + 2] = q.z;
            out[off + 3] = q.w;
        }
        out
    }

    pub fn resolve_arm_arm_self_collision(&mut self, iters: usize) {
        let (
            Some(&lu), Some(&ll), Some(&lh),
            Some(&ru), Some(&rl), Some(&rh),
        ) = (
            self.bone_idx.get("LeftUpperArm"),
            self.bone_idx.get("LeftLowerArm"),
            self.bone_idx.get("LeftHand"),
            self.bone_idx.get("RightUpperArm"),
            self.bone_idx.get("RightLowerArm"),
            self.bone_idx.get("RightHand"),
        ) else {
            return;
        };

        for _ in 0..iters {
            let l_sh = self.global_pose[lu].w_axis.truncate();
            let l_el = self.global_pose[ll].w_axis.truncate();
            let l_ha = self.global_pose[lh].w_axis.truncate();
            let l_tip = l_ha + (l_ha - l_el).normalize_or_zero() * 0.105;

            let r_sh = self.global_pose[ru].w_axis.truncate();
            let r_el = self.global_pose[rl].w_axis.truncate();
            let r_ha = self.global_pose[rh].w_axis.truncate();
            let r_tip = r_ha + (r_ha - r_el).normalize_or_zero() * 0.105;

            let l_caps = [
                (l_sh.lerp(l_el, 0.25), l_el, 0.028_f32, false),
                (l_el, l_ha, 0.026_f32, true),
                (l_ha, l_tip, 0.020_f32, true),
            ];
            let r_caps = [
                (r_sh.lerp(r_el, 0.25), r_el, 0.028_f32, false),
                (r_el, r_ha, 0.026_f32, true),
                (r_ha, r_tip, 0.020_f32, true),
            ];

            let mut best_pen = 0.0_f32;
            let mut best_l = Vec3::ZERO;
            let mut best_r = Vec3::ZERO;
            let mut best_dir = Vec3::NEG_X;
            let mut best_l_is_lower = true;
            let mut best_r_is_lower = true;

            for (la, lb, lr, l_low) in l_caps {
                for (ra, rb, rr, r_low) in r_caps {
                    let (pl, pr) = seg_seg_closest_v(la, lb, ra, rb);
                    let diff = pl - pr;
                    let dist = diff.length();
                    let min_d = lr + rr;
                    if dist < min_d {
                        let pen = min_d - dist;
                        if pen > best_pen {
                            best_pen = pen;
                            best_l = pl;
                            best_r = pr;
                            best_dir = if dist > 1e-4 {
                                diff / dist
                            } else {
                                Vec3::new(0.0, 0.5, -0.866)
                            };
                            best_l_is_lower = l_low;
                            best_r_is_lower = r_low;
                        }
                    }
                }
            }

            if best_pen <= 1e-4 {
                break;
            }
            let sep = best_dir * (best_pen * 0.58);
            let lu_w = if !best_l_is_lower || best_l.distance(l_el) < 0.06 { 0.72 } else { 0.55 };
            let ru_w = if !best_r_is_lower || best_r.distance(r_el) < 0.06 { 0.72 } else { 0.55 };
            self.aim_bone_toward("LeftUpperArm", l_sh, best_l, best_l + sep, lu_w);
            self.aim_bone_toward("RightUpperArm", r_sh, best_r, best_r - sep, ru_w);
            self.update_global_poses();

            let l_el2 = self.global_pose[ll].w_axis.truncate();
            let r_el2 = self.global_pose[rl].w_axis.truncate();
            let l_lever = best_l.distance(l_el2);
            if best_l_is_lower && l_lever >= 0.06 {
                let wl = ((l_lever - 0.05) / 0.10).clamp(0.0, 1.0) * 0.65;
                self.aim_bone_toward("LeftLowerArm", l_el2, best_l, best_l + sep, wl);
            }
            let r_lever = best_r.distance(r_el2);
            if best_r_is_lower && r_lever >= 0.06 {
                let wr = ((r_lever - 0.05) / 0.10).clamp(0.0, 1.0) * 0.65;
                self.aim_bone_toward("RightLowerArm", r_el2, best_r, best_r - sep, wr);
            }
            self.update_global_poses();
        }
    }

    pub fn resolve_leg_self_collisions(&mut self) {
        let (Some(&lu), Some(&ll), Some(&lf), Some(&ru), Some(&rl), Some(&rf)) = (
            self.bone_idx.get("LeftUpperLeg"),
            self.bone_idx.get("LeftLowerLeg"),
            self.bone_idx.get("LeftFoot"),
            self.bone_idx.get("RightUpperLeg"),
            self.bone_idx.get("RightLowerLeg"),
            self.bone_idx.get("RightFoot"),
        ) else {
            return;
        };
        let l_sh = self.global_pose[lu].w_axis.truncate();
        let r_sh = self.global_pose[ru].w_axis.truncate();
        let l_kn = self.global_pose[ll].w_axis.truncate();
        let r_kn = self.global_pose[rl].w_axis.truncate();
        let l_ft = self.global_pose[lf].w_axis.truncate();
        let r_ft = self.global_pose[rf].w_axis.truncate();

        let d_kn = (l_kn - r_kn).length();
        let d_ft = (l_ft - r_ft).length();
        let pen_kn = (0.110 - d_kn).max(0.0);
        let pen_ft = (0.102 - d_ft).max(0.0);
        if pen_kn > 1e-4 || pen_ft > 1e-4 {
            let (pt_l, pt_r, pen) = if pen_kn >= pen_ft {
                (l_kn, r_kn, pen_kn)
            } else {
                (l_ft, r_ft, pen_ft)
            };
            let dir = (pt_l - pt_r).normalize_or(Vec3::NEG_X);
            let sep = dir * (pen * 0.55).min(0.08);
            self.aim_bone_toward("LeftUpperLeg", l_sh, pt_l, pt_l + sep, 0.85);
            self.aim_bone_toward("RightUpperLeg", r_sh, pt_r, pt_r - sep, 0.85);
            self.update_global_poses();
        }
    }

    pub fn measure_arm_penetration(&self) -> f32 {
        if !self.bone_idx.contains_key("Spine") {
            return 0.0;
        }
        let kt_xform = self.get_keytar_spine_frame();
        let kt_inv = kt_xform.inverse();
        let mut max_pen = 0.0_f32;
        for side in ["Left", "Right"] {
            let (Some(&u_idx), Some(&l_idx), Some(&h_idx)) = (
                self.bone_idx.get(&format!("{side}UpperArm")),
                self.bone_idx.get(&format!("{side}LowerArm")),
                self.bone_idx.get(&format!("{side}Hand")),
            ) else {
                continue;
            };
            let sh = self.global_pose[u_idx].w_axis.truncate();
            let el = self.global_pose[l_idx].w_axis.truncate();
            let ha = self.global_pose[h_idx].w_axis.truncate();
            let sh_sp = kt_inv.transform_point3(sh);
            let u_len = (el - sh).length();
            let l_len = (ha - el).length();
            let tip = ha + (ha - el).normalize_or_zero() * 0.070;
            for (pt, r, reach) in [
                (el, 0.054, u_len),
                (el.lerp(ha, 0.45), 0.056, u_len + 0.45 * l_len),
                (el.lerp(ha, 0.78), 0.054, u_len + 0.78 * l_len),
                (ha, 0.052, u_len + l_len),
                (tip, 0.040, u_len + l_len + 0.070),
            ] {
                let (hit, _, pen) = self.push_point_out_of_obstacles(kt_inv.transform_point3(pt), sh_sp, reach, side, r);
                if hit {
                    max_pen = max_pen.max(pen);
                }
            }
        }
        max_pen
    }

    pub fn build_cloth_colliders(&self, _is_sleeves: bool) -> FrameColliders {
        let mut c = FrameColliders::default();
        let torso_top = if self.bone_idx.contains_key("UpperChest") { "UpperChest" } else { "Chest" };
        if let (Some(&hi), Some(&ti)) = (self.bone_idx.get("Hips"), self.bone_idx.get(torso_top)) {
            c.has_torso = true;
            c.torso_a = self.global_pose[hi].w_axis.truncate();
            c.torso_b = self.global_pose[ti].w_axis.truncate();
        }
        if let Some(&hi) = self.bone_idx.get("Head") {
            c.has_head = true;
            c.head_c = self.global_pose[hi].w_axis.truncate() + Vec3::new(0.0, 0.07, 0.0);
        }
        if let (Some(&u), Some(&l)) = (self.bone_idx.get("LeftUpperArm"), self.bone_idx.get("LeftLowerArm")) {
            c.has_lu = true;
            c.lua = self.global_pose[u].w_axis.truncate();
            c.lla = self.global_pose[l].w_axis.truncate();
        }
        if let Some(&h) = self.bone_idx.get("LeftHand") {
            c.has_lh = c.has_lu;
            c.lha = self.global_pose[h].w_axis.truncate();
        }
        if let (Some(&u), Some(&l)) = (self.bone_idx.get("RightUpperArm"), self.bone_idx.get("RightLowerArm")) {
            c.has_ru = true;
            c.rua = self.global_pose[u].w_axis.truncate();
            c.rla = self.global_pose[l].w_axis.truncate();
        }
        if let Some(&h) = self.bone_idx.get("RightHand") {
            c.has_rh = c.has_ru;
            c.rha = self.global_pose[h].w_axis.truncate();
        }
        if let (Some(&u), Some(&l)) = (self.bone_idx.get("LeftUpperLeg"), self.bone_idx.get("LeftLowerLeg")) {
            c.has_ll = true;
            c.lla_leg = self.global_pose[u].w_axis.truncate();
            c.llb_leg = self.global_pose[l].w_axis.truncate();
        }
        if let (Some(&u), Some(&l)) = (self.bone_idx.get("RightUpperLeg"), self.bone_idx.get("RightLowerLeg")) {
            c.has_rl = true;
            c.rla_leg = self.global_pose[u].w_axis.truncate();
            c.rlb_leg = self.global_pose[l].w_axis.truncate();
        }
        if let (Some(&h), Some(&s)) = (self.bone_idx.get("Hips"), self.bone_idx.get("Spine")) {
            c.has_pelvis = true;
            c.hips_p = self.global_pose[h].w_axis.truncate();
            c.spine_p = self.global_pose[s].w_axis.truncate();
        }

        if self.is_keytar_worn_active() && self.bone_idx.contains_key("Spine") {
            c.check_keytar = true;
            let kt = self.get_keytar_current_frame_skel();
            c.kt_bx = kt.x_axis.truncate();
            c.kt_by = kt.y_axis.truncate();
            c.kt_bz = kt.z_axis.truncate();
            c.kt_orig = kt.w_axis.truncate();
            let [(b_c, b_h), (n_c, n_h)] = self.keytar_obb_defs();
            c.kt_body_c = b_c;
            c.kt_body_h = b_h;
            c.kt_neck_c = n_c;
            c.kt_neck_h = n_h;
        }
        c
    }

    pub fn apply_jepa_keyframe(&mut self, intent_name: &str, kf: &Keyframe, reset_cloth: bool) -> (f32, f32) {
        self.root_pos = Vec3::new(-kf.cum_pos[0], kf.cum_pos[1], -kf.cum_pos[2]);
        self.root_yaw = std::f32::consts::PI + kf.cum_yaw_rad;

        // Reset all bones to rest first
        self.node_r.copy_from_slice(&self.node_rest_r);

        for (bname, arr) in &kf.bones {
            let q = Quat::from_xyzw(arr[0], arr[1], arr[2], arr[3]).normalize();
            self.set_skel_rot(bname, q);
        }

        // Finger curl
        let curl_deg = if intent_name == "wave" { 10.0_f32 } else { 22.0_f32 };
        for side in ["Left", "Right"] {
            let sign_z = if side == "Left" { 1.0_f32 } else { -1.0_f32 };
            let s_curl = if intent_name == "wave" && side == "Right" { 8.0 } else { curl_deg };
            for finger in ["Index", "Middle", "Ring", "Little"] {
                let f_scale = if finger == "Index" { 0.85 } else if finger == "Little" { 1.15 } else { 1.0 };
                for seg in ["Proximal", "Intermediate", "Distal"] {
                    let bname = format!("{side}{finger}{seg}");
                    self.set_skel_rot(&bname, Quat::from_rotation_z((sign_z * s_curl * f_scale).to_radians()));
                }
            }
        }

        // Face blend shapes
        for mw in &mut self.morph_weights {
            mw.fill(0.0);
        }
        if !kf.face_bs.is_empty() {
            for (bs, &w) in &kf.face_bs {
                if let Some(binds) = self.blend_map.get(bs) {
                    let wc = w.clamp(0.0, 1.0);
                    for &(pid, ti, scale) in binds {
                        self.morph_weights[pid][ti] = (wc * scale).clamp(0.0, 1.0);
                    }
                }
            }
        } else {
            let defaults: &[(&str, f32)] = if intent_name == "wave" {
                &[("Joy", 0.55), ("Fcl_MTH_A", 0.35)]
            } else {
                &[("Fun", 0.30)]
            };
            for &(bs, w) in defaults {
                if let Some(binds) = self.blend_map.get(bs) {
                    for &(pid, ti, scale) in binds {
                        self.morph_weights[pid][ti] = (w * scale).clamp(0.0, 1.0);
                    }
                }
            }
        }

        let q_eye = Quat::from_euler(glam::EulerRot::YXZ, kf.gaze[0], kf.gaze[1], 0.0);
        self.set_skel_rot("LeftEye", q_eye);
        self.set_skel_rot("RightEye", q_eye);

        self.update_global_poses();
        let pen_before = self.measure_arm_penetration();
        let pen_after = self.resolve_arm_keytar_collisions();

        self.step_cloth(1.0 / 60.0, reset_cloth);
        self.ground_feet_to_floor();
        (pen_before, pen_after)
    }

    fn init_skin_collider_samples(&mut self) {
        use std::collections::HashSet;

        let arm_nodes: HashSet<usize> = [
            "LeftUpperArm",
            "LeftLowerArm",
            "LeftHand",
            "RightUpperArm",
            "RightLowerArm",
            "RightHand",
        ]
        .iter()
        .filter_map(|name| self.bone_idx.get(*name).copied())
        .collect();

        let mut skin_arm_joints: Vec<HashSet<u16>> = Vec::with_capacity(self.skins_joints.len());
        for joints in &self.skins_joints {
            let mut jset = HashSet::new();
            for (ji, &node_idx) in joints.iter().enumerate() {
                if arm_nodes.contains(&node_idx) {
                    jset.insert(ji as u16);
                }
            }
            skin_arm_joints.push(jset);
        }

        let mut seen: HashSet<(String, usize)> = HashSet::new();
        let mut samples = Vec::new();
        for (pi, p) in self.primitives.iter().enumerate() {
            if !p.visible || p.cloth_binding.is_some() {
                continue;
            }
            let Some(si) = p.skin_idx else {
                continue;
            };
            let arm_j = &skin_arm_joints[si];
            let mut uniq_verts: Vec<usize> = p.indices.iter().map(|&idx| idx as usize).collect();
            uniq_verts.sort_unstable();
            uniq_verts.dedup();

            let mut body_counter = 0usize;
            for v_idx in uniq_verts {
                if v_idx >= p.rest_pos.len() {
                    continue;
                }
                if !seen.insert((p.mesh_name.clone(), v_idx)) {
                    continue;
                }
                let w = p.weights[v_idx];
                if w[0] + w[1] + w[2] + w[3] < 1e-4 {
                    continue;
                }
                let rp = p.rest_pos[v_idx];
                if rp.y < 0.35 || rp.y > 1.50 {
                    continue;
                }
                let j = p.joints[v_idx];
                let mut arm_w = 0.0_f32;
                for k in 0..4 {
                    if w[k] > 1e-4 && arm_j.contains(&j[k]) {
                        arm_w += w[k];
                    }
                }
                let is_arm_region = arm_w >= 0.05 || (rp.x.abs() > 0.13 && rp.y >= 1.12 && rp.y <= 1.46);
                if is_arm_region {
                    samples.push((si, pi, v_idx));
                } else {
                    if body_counter % 4 == 0 && rp.y >= 0.42 && rp.y <= 1.45 {
                        samples.push((si, pi, v_idx));
                    }
                    body_counter += 1;
                }
            }
        }
        self.skin_collider_samples = samples;
    }

    #[allow(dead_code)]
    fn refresh_skin_surface_colliders(&mut self) {
        self.skin_colliders.clear();
        let mut skin_mats: Vec<Vec<Mat4>> = Vec::with_capacity(self.skins_joints.len());
        for (si, joints) in self.skins_joints.iter().enumerate() {
            let ibms = &self.skins_inv_bind[si];
            let mut mats = Vec::with_capacity(joints.len());
            for (ji, &node_idx) in joints.iter().enumerate() {
                mats.push(self.global_pose[node_idx] * ibms[ji]);
            }
            skin_mats.push(mats);
        }

        for &(si, pi, v_idx) in &self.skin_collider_samples {
            let p = &self.primitives[pi];
            let mats = &skin_mats[si];
            let j = p.joints[v_idx];
            let w = p.weights[v_idx];
            let rp = p.rest_pos[v_idx];
            let rn = p.rest_norm[v_idx];
            let mut pos = Vec3::ZERO;
            let mut norm = Vec3::ZERO;
            for k in 0..4 {
                if w[k] > 1e-5 {
                    let m = mats[j[k] as usize];
                    pos += m.transform_point3(rp) * w[k];
                    norm += m.transform_vector3(rn) * w[k];
                }
            }
            if pos.y >= 0.35 && pos.y <= 1.50 {
                self.skin_colliders.push_sample(pos, norm);
            }
        }
        self.skin_colliders.build_index();
    }

    pub fn step_cloth(&mut self, delta: f32, reset_cloth: bool) {
        self.step_cloth_with_substeps(delta, reset_cloth, None);
    }

    pub fn step_cloth_with_substeps(&mut self, delta: f32, reset_cloth: bool, n_substeps: Option<usize>) {
        let root_m = Mat4::from_translation(self.root_pos) * Mat4::from_rotation_y(self.root_yaw);
        let root_rot = Mat3::from_mat4(root_m);
        let g_skel = root_rot.transpose() * Vec3::new(0.0, -9.8, 0.0);

        let sleeve_coll = self.build_cloth_colliders(true);
        let skirt_coll = self.build_cloth_colliders(false);

        if let Some(sim) = self.sleeve_sim.as_mut() {
            for (bi, &nb) in self.sleeve_active_bones.iter().enumerate() {
                self.sleeve_bone_mats[bi] = self.global_pose[nb] * self.sleeve_inv_bind[bi];
            }
            if reset_cloth {
                for i in 0..50 {
                    sim.step_with_skin(
                        1.0 / 60.0,
                        g_skel,
                        &self.sleeve_bone_mats,
                        &sleeve_coll,
                        i == 0,
                        None,
                        Some(&self.skin_colliders),
                    );
                }
            } else {
                sim.step_with_skin(
                    delta,
                    g_skel,
                    &self.sleeve_bone_mats,
                    &sleeve_coll,
                    false,
                    n_substeps,
                    Some(&self.skin_colliders),
                );
            }
        }

        if let Some(sim) = self.skirt_sim.as_mut() {
            for (bi, &nb) in self.skirt_active_bones.iter().enumerate() {
                self.skirt_bone_mats[bi] = self.global_pose[nb] * self.skirt_inv_bind[bi];
            }
            if reset_cloth {
                for i in 0..50 {
                    sim.step_with_skin(
                        1.0 / 60.0,
                        g_skel,
                        &self.skirt_bone_mats,
                        &skirt_coll,
                        i == 0,
                        None,
                        Some(&self.skin_colliders),
                    );
                }
            } else {
                sim.step_with_skin(
                    delta,
                    g_skel,
                    &self.skirt_bone_mats,
                    &skirt_coll,
                    false,
                    n_substeps,
                    Some(&self.skin_colliders),
                );
            }
        }
    }

    pub fn ground_feet_to_floor(&mut self) {
        let root_m = Mat4::from_translation(self.root_pos) * Mat4::from_rotation_y(self.root_yaw);
        let mut dy = 0.0_f32;
        if let (Some(&lf), Some(&rf)) = (self.bone_idx.get("LeftFoot"), self.bone_idx.get("RightFoot")) {
            let lfy = root_m.transform_point3(self.global_pose[lf].w_axis.truncate()).y;
            let rfy = root_m.transform_point3(self.global_pose[rf].w_axis.truncate()).y;
            dy = (self.rest_foot_y - lfy).max(self.rest_foot_y - rfy);
        }
        if let (Some(&lt), Some(&rt)) = (self.bone_idx.get("LeftToes"), self.bone_idx.get("RightToes")) {
            let lty = root_m.transform_point3(self.global_pose[lt].w_axis.truncate()).y;
            let rty = root_m.transform_point3(self.global_pose[rt].w_axis.truncate()).y;
            dy = dy.max((self.rest_toe_y - lty).max(self.rest_toe_y - rty));
        }
        self.root_pos.y += dy;
    }

    pub fn release_cpu_textures(&mut self) {
        for tex in &mut self.textures {
            tex.rgba = Vec::new();
        }
        self.secondary_anim_json = serde_json::Value::Null;
    }

    pub fn set_keytar_mode(&mut self, mode: KeytarMode) {
        self.keytar_mode = mode;
        match mode {
            KeytarMode::Stand => {
                self.keytar_pickup_target = 0.0;
            }
            KeytarMode::Front | KeytarMode::Back => {
                self.keytar_pickup_target = 1.0;
                let t = if mode == KeytarMode::Back { 1.0 } else { 0.0 };
                self.keytar_sling_t = t;
                self.keytar_sling_target = t;
                self.strap_phys.s = t;
                self.strap_phys.s_vel = 0.0;
                self.strap_phys.l_grip = 0.0;
                self.strap_phys.r_grip = 0.0;
                self.strap_phys.prev_l_palm_sp = None;
                self.strap_phys.prev_r_palm_sp = None;
                self.strap_phys.release_lock_t = 0.0;
            }
            KeytarMode::Hidden => {}
        }
    }

    #[allow(dead_code)]
    pub fn set_keytar_mode_immediate(&mut self, mode: KeytarMode) {
        self.set_keytar_mode(mode);
        self.keytar_pickup_t = self.keytar_pickup_target;
    }

    #[allow(dead_code)]
    pub fn clear_morph_weights(&mut self) {
        for mw in &mut self.morph_weights {
            mw.fill(0.0);
        }
    }

    pub fn set_blend_weight(&mut self, name: &str, weight: f32) {
        let clamped = weight.clamp(0.0, 1.0);
        let key_opt = if self.blend_map.contains_key(name) {
            Some(name.to_string())
        } else {
            let lower = name.to_lowercase();
            if self.blend_map.contains_key(&lower) {
                Some(lower)
            } else {
                None
            }
        };
        if let Some(k) = key_opt {
            if let Some(binds) = self.blend_map.get(&k) {
                for &(pid, tidx, scale) in binds {
                    if let Some(mw) = self.morph_weights.get_mut(pid) {
                        if tidx < mw.len() {
                            mw[tidx] = clamped * scale;
                        }
                    }
                }
            }
        }
    }

    pub fn set_emotion(&mut self, emotion: &str) {
        for key in ["happy", "angry", "sorrow", "surprised", "relaxed", "brow_joy", "brow_fun", "eye_joy", "mouth_up"] {
            self.set_blend_weight(key, 0.0);
        }
        match emotion.trim().to_lowercase().as_str() {
            "happy" => {
                self.set_blend_weight("happy", 0.75);
                self.set_blend_weight("brow_joy", 0.45);
                self.set_blend_weight("mouth_up", 0.40);
            }
            "alert" | "angry" => {
                self.set_blend_weight("surprised", 0.55);
            }
            "thinking" => {
                self.set_blend_weight("relaxed", 0.40);
                self.set_blend_weight("brow_fun", 0.35);
            }
            "sad" | "sorrow" => {
                self.set_blend_weight("sorrow", 0.65);
            }
            _ => {
                self.set_blend_weight("brow_fun", 0.20);
                self.set_blend_weight("mouth_up", 0.20);
            }
        }
    }

    pub fn set_mouth_vowels(&mut self, aa: f32, ih: f32, ou: f32, ee: f32, oh: f32) {
        self.set_blend_weight("aa", aa);
        self.set_blend_weight("ih", ih);
        self.set_blend_weight("ou", ou);
        self.set_blend_weight("ee", ee);
        self.set_blend_weight("oh", oh);
    }

    pub fn set_blink(&mut self, weight: f32) {
        self.set_blend_weight("blink", weight);
    }

    pub fn blend_bone_skel_rotation(&mut self, bname: &str, q_vrm: Quat, weight: f32) {
        let Some(&idx) = self.bone_idx.get(bname) else {
            return;
        };
        let rest_q = self.node_rest_r[idx];
        let bg = Mat3::from_mat4(self.global_rest[idx]);
        let local_delta = Quat::from_mat3(&(bg.transpose() * Mat3::from_quat(q_vrm) * bg)).normalize();
        let target_pose = (rest_q * local_delta).normalize();
        self.node_r[idx] = self.node_r[idx].slerp(target_pose, weight.clamp(0.0, 1.0)).normalize();
    }

    pub fn ground_feet_to_floor_weighted(&mut self, weight: f32) {
        let root_m = Mat4::from_translation(self.root_pos) * Mat4::from_rotation_y(self.root_yaw);
        let mut dy = 0.0_f32;
        if let (Some(&lf), Some(&rf)) = (self.bone_idx.get("LeftFoot"), self.bone_idx.get("RightFoot")) {
            let lfy = root_m.transform_point3(self.global_pose[lf].w_axis.truncate()).y;
            let rfy = root_m.transform_point3(self.global_pose[rf].w_axis.truncate()).y;
            dy = (self.rest_foot_y - lfy).max(self.rest_foot_y - rfy);
        }
        if let (Some(&lt), Some(&rt)) = (self.bone_idx.get("LeftToes"), self.bone_idx.get("RightToes")) {
            let lty = root_m.transform_point3(self.global_pose[lt].w_axis.truncate()).y;
            let rty = root_m.transform_point3(self.global_pose[rt].w_axis.truncate()).y;
            dy = dy.max((self.rest_toe_y - lty).max(self.rest_toe_y - rty));
        }
        self.root_pos.y += dy * weight.clamp(0.0, 1.0);
    }

    pub fn eval_skel_world_positions_zup(
        &self,
        root_pos_yup: Vec3,
        root_yaw: f32,
        skel_rots: &HashMap<String, Quat>,
        ground_feet: bool,
    ) -> HashMap<String, Vec3> {
        let mut nr = self.node_rest_r.clone();
        for (bname, &q_vrm) in skel_rots {
            if let Some(&idx) = self.bone_idx.get(bname) {
                let bg = Mat3::from_mat4(self.global_rest[idx]);
                let local_delta =
                    Quat::from_mat3(&(bg.transpose() * Mat3::from_quat(q_vrm.normalize()) * bg))
                        .normalize();
                nr[idx] = (self.node_rest_r[idx] * local_delta).normalize();
            }
        }

        let mut gp = vec![Mat4::IDENTITY; self.node_parent.len()];
        let mut roots = Vec::new();
        for i in 0..self.node_parent.len() {
            if self.node_parent[i].is_none() {
                roots.push(i);
            }
        }
        let mut stack: Vec<(usize, Mat4)> = roots.into_iter().map(|r| (r, Mat4::IDENTITY)).collect();
        while let Some((ni, parent_m)) = stack.pop() {
            let local = Mat4::from_scale_rotation_translation(self.node_s[ni], nr[ni], self.node_t[ni]);
            let gm = parent_m * local;
            gp[ni] = gm;
            for &ch in &self.node_children[ni] {
                stack.push((ch, gm));
            }
        }

        let mut rpos = root_pos_yup;
        let mut root_m = Mat4::from_translation(rpos) * Mat4::from_rotation_y(root_yaw);
        if ground_feet {
            let mut dy = 0.0_f32;
            if let (Some(&lf), Some(&rf)) = (self.bone_idx.get("LeftFoot"), self.bone_idx.get("RightFoot")) {
                let lfy = root_m.transform_point3(gp[lf].w_axis.truncate()).y;
                let rfy = root_m.transform_point3(gp[rf].w_axis.truncate()).y;
                dy = (self.rest_foot_y - lfy).max(self.rest_foot_y - rfy);
            }
            if let (Some(&lt), Some(&rt)) = (self.bone_idx.get("LeftToes"), self.bone_idx.get("RightToes")) {
                let lty = root_m.transform_point3(gp[lt].w_axis.truncate()).y;
                let rty = root_m.transform_point3(gp[rt].w_axis.truncate()).y;
                dy = dy.max((self.rest_toe_y - lty).max(self.rest_toe_y - rty));
            }
            rpos.y += dy;
            root_m = Mat4::from_translation(rpos) * Mat4::from_rotation_y(root_yaw);
        }

        let zup_m = Mat4::from_rotation_x(std::f32::consts::FRAC_PI_2) * root_m;
        let mut out = HashMap::with_capacity(self.bone_idx.len());
        for (bname, &idx) in &self.bone_idx {
            out.insert(bname.clone(), zup_m.transform_point3(gp[idx].w_axis.truncate()));
        }
        out
    }

    pub fn apply_natural_pose(&mut self, breath_phase: f32, speaking: bool, cursor_yaw: f32, cursor_pitch: f32) {
        let t = breath_phase;
        let br = 0.72 * (t * 1.45).sin() + 0.28 * (t * 2.90 - 0.6).sin();
        let sw = 0.65 * (t * 0.52).sin() + 0.35 * (t * 0.89 + 1.2).cos();
        let w_shift = 0.18 + 0.24 * (t * 0.19).cos() + 0.06 * (t * 0.43 + 0.7).sin();
        let r_load = ((w_shift + 1.0) * 0.5).clamp(0.0, 1.0);
        let l_load = 1.0 - r_load;
        let fidget = ((t * 0.37 + 0.4).sin().max(0.0)).powi(3);
        let speak_lift = if speaking { 1.5 + (t * 5.2).sin() * 1.2 } else { 0.0 };

        let saccade_target = |tau: f32| -> (f32, f32, f32) {
            let period = 3.8_f32;
            let cyc = (tau / period).floor();
            let frac = (tau / period - cyc).clamp(0.0, 1.0);
            let s = (frac / 0.18).clamp(0.0, 1.0);
            let u = s * s * (3.0 - 2.0 * s);
            let sample = |k: f32| -> (f32, f32, f32) {
                (
                    (k * 2.17 + 0.3).sin() * 3.2 + (k * 4.91).cos() * 1.1,
                    (k * 1.63 + 1.1).cos() * 1.6,
                    (k * 1.31 + 0.7).sin() * 2.0,
                )
            };
            let (y0, p0, r0) = sample(cyc - 1.0);
            let (y1, p1, r1) = sample(cyc);
            (y0 + (y1 - y0) * u, p0 + (p1 - p0) * u, r0 + (r1 - r0) * u)
        };
        let (eye_sac_y, eye_sac_p, _) = saccade_target(t);
        let (head_yaw, head_pitch, head_tilt) = saccade_target(t - 0.35);

        let yxz_deg = |y: f32, x: f32, z: f32| -> Quat {
            Quat::from_euler(glam::EulerRot::YXZ, y.to_radians(), x.to_radians(), z.to_radians())
        };

        // Contrapposto pelvis + poised closed feminine stance
        self.set_skel_rot("Hips", yxz_deg(2.2 * w_shift + sw * 0.6, -0.5 + br * 0.25, 1.4 * w_shift));

        self.set_skel_rot(
            "LeftUpperLeg",
            yxz_deg(2.2 + 1.4 * r_load, 1.0 + 3.2 * r_load, -1.4 * w_shift + 1.1),
        );
        self.set_skel_rot("LeftLowerLeg", Quat::from_rotation_x(-(2.2 + 5.0 * r_load).to_radians()));
        self.set_skel_rot("LeftFoot", yxz_deg(0.0, 1.0 + 1.8 * r_load, -0.8));
        self.set_skel_rot("LeftToes", Quat::IDENTITY);

        self.set_skel_rot(
            "RightUpperLeg",
            yxz_deg(-(2.2 + 1.4 * l_load), 1.0 + 3.2 * l_load, -1.4 * w_shift - 1.1),
        );
        self.set_skel_rot("RightLowerLeg", Quat::from_rotation_x(-(2.2 + 5.0 * l_load).to_radians()));
        self.set_skel_rot("RightFoot", yxz_deg(0.0, 1.0 + 1.8 * l_load, 0.8));
        self.set_skel_rot("RightToes", Quat::IDENTITY);

        // Upright S-curve spinal counterbalance + relaxed neck
        self.set_skel_rot("Spine", yxz_deg(-1.3 * w_shift, 0.8 + br * 0.40, -1.2 * w_shift));
        self.set_skel_rot("Chest", yxz_deg(-1.1 * w_shift + sw * 0.6, 0.5 + br * 0.85, -1.0 * w_shift));
        self.set_skel_rot("UpperChest", yxz_deg(-0.7 * w_shift, 0.7 + br * 0.65, -0.4 * w_shift));

        // Neck & Head follow gaze with 0.35s lag + subtle tilt
        let head_nod = if speaking { (t * 4.2).sin() * 1.8 } else { br * 0.5 };
        self.set_skel_rot(
            "Neck",
            yxz_deg(head_yaw * 0.40, 1.2 + head_pitch * 0.35, -0.9 * w_shift + head_tilt * 0.35),
        );
        self.set_skel_rot(
            "Head",
            yxz_deg(
                head_yaw * 0.60 + sw * 1.0,
                -0.6 + head_nod + head_pitch * 0.65,
                -1.2 * w_shift + head_tilt * 0.65,
            ),
        );

        // Relaxed natural shoulders & arms beside torso with gentle elbow bend and soft wrist drape
        self.set_skel_rot(
            "LeftShoulder",
            yxz_deg(-1.2 + fidget * 0.8, 0.0, 4.5 + br * 0.55 - 0.8 * w_shift),
        );
        self.set_skel_rot(
            "RightShoulder",
            yxz_deg(1.2 - fidget * 0.6, 0.0, -(4.5 + br * 0.55 + 0.8 * w_shift)),
        );

        self.set_skel_rot(
            "LeftUpperArm",
            yxz_deg(
                -1.0 + sw * 0.8,
                1.8 + speak_lift * 0.4 + sw * 0.6,
                63.0 - br * 0.8 - speak_lift + 1.0 * w_shift,
            ),
        );
        self.set_skel_rot(
            "RightUpperArm",
            yxz_deg(
                1.2 - sw * 0.8 - fidget * 1.0,
                1.6 + speak_lift * 0.5 - sw * 0.5,
                -(62.5 - br * 0.8 - speak_lift * 0.9 - 0.9 * w_shift),
            ),
        );

        self.set_skel_rot(
            "LeftLowerArm",
            yxz_deg(-7.5 - speak_lift * 1.6 - fidget * 1.8, -6.5, 0.0),
        );
        self.set_skel_rot(
            "RightLowerArm",
            yxz_deg(8.0 + speak_lift * 1.8 + (t * 0.61).sin() * 1.2, 6.5, 0.0),
        );

        self.set_skel_rot("LeftHand", yxz_deg(-2.5, -4.0, -4.5));
        self.set_skel_rot("RightHand", yxz_deg(2.5, 4.0, 4.5));

        // Natural progressive finger cascade
        let finger_curls = [
            ("Index", 15.0_f32),
            ("Middle", 21.0_f32),
            ("Ring", 27.0_f32),
            ("Little", 33.0_f32),
        ];
        for side in ["Left", "Right"] {
            let sign_z = if side == "Left" { 1.0_f32 } else { -1.0_f32 };
            let side_asym = if side == "Left" { 0.0_f32 } else { 1.8_f32 };
            for &(finger, base_deg) in &finger_curls {
                let curl = base_deg + side_asym + br * 1.5;
                for seg in ["Proximal", "Intermediate", "Distal"] {
                    let bkey = format!("{side}{finger}{seg}");
                    self.set_skel_rot(&bkey, Quat::from_rotation_z((sign_z * curl).to_radians()));
                }
            }
            self.set_skel_rot(&format!("{side}ThumbProximal"), yxz_deg(-sign_z * 16.0, 0.0, sign_z * 8.0));
            self.set_skel_rot(&format!("{side}ThumbDistal"), Quat::from_rotation_y((-sign_z * 12.0).to_radians()));
        }

        // Lead gaze (eyes precede head slightly)
        let gaze_yaw = (eye_sac_y.to_radians() * 0.7 + (t * 3.9).sin() * 0.008 + cursor_yaw).clamp(-0.18, 0.18);
        let gaze_pitch = (eye_sac_p.to_radians() * 0.7 + (t * 1.4).cos() * 0.010 + cursor_pitch).clamp(-0.12, 0.12);
        let q_eye = Quat::from_euler(glam::EulerRot::YXZ, gaze_yaw, gaze_pitch, 0.0);
        self.set_skel_rot("LeftEye", q_eye);
        self.set_skel_rot("RightEye", q_eye);
    }

    pub fn compute_silhouette_input_rects(
        &self,
        view_proj: Mat4,
        width: u32,
        height: u32,
        extra_rects: &[[i32; 4]],
    ) -> Vec<[i32; 4]> {
        let w = width as i32;
        let h = height as i32;
        if w <= 0 || h <= 0 {
            return extra_rects.to_vec();
        }
        let step = 12_i32;
        let n_bands = ((h + step - 1) / step) as usize;
        let mut bands = vec![(i32::MAX, i32::MIN); n_bands];

        let mut project_slice = |verts: &[GpuVertex], stride: usize| {
            let n_mats = self.gpu_skin_mats.len();
            for v in verts.iter().step_by(stride) {
                let ji = (v.joints[0] as usize).min(n_mats.saturating_sub(1));
                let m = Mat4::from_cols_array_2d(&self.gpu_skin_mats[ji]);
                let wp = m.transform_point3(Vec3::from_array(v.pos));
                let clip = view_proj * Vec4::new(wp.x, wp.y, wp.z, 1.0);
                if clip.w <= 0.001 {
                    continue;
                }
                let ndc_x = clip.x / clip.w;
                let ndc_y = clip.y / clip.w;
                if ndc_x < -1.1 || ndc_x > 1.1 || ndc_y < -1.1 || ndc_y > 1.1 {
                    continue;
                }
                let px = ((ndc_x * 0.5 + 0.5) * (w as f32)) as i32;
                let py = ((0.5 - ndc_y * 0.5) * (h as f32)) as i32;
                if py < 0 || py >= h {
                    continue;
                }
                let bi = (py / step) as usize;
                if bi < n_bands {
                    bands[bi].0 = bands[bi].0.min(px);
                    bands[bi].1 = bands[bi].1.max(px);
                }
            }
        };

        for prim in &self.primitives {
            if prim.visible {
                project_slice(&prim.gpu_verts, 24);
            }
        }
        if self.keytar_mode != KeytarMode::Hidden {
            for prop in &self.keytar_prims {
                project_slice(&prop.gpu_verts, 8);
            }
        }
        for prop in &self.acc_prims {
            project_slice(&prop.gpu_verts, 12);
        }

        let pad_x = 8_i32;
        let pad_y = 4_i32;
        let mut rects: Vec<[i32; 4]> = Vec::new();
        for (bi, &(min_x, max_x)) in bands.iter().enumerate() {
            if min_x > max_x {
                continue;
            }
            let rx = (min_x - pad_x).clamp(0, w - 1);
            let rx2 = (max_x + pad_x).clamp(rx + 1, w);
            let ry = ((bi as i32) * step - pad_y).clamp(0, h - 1);
            let ry2 = (((bi as i32) + 1) * step + pad_y).clamp(ry + 1, h);
            let rw = rx2 - rx;
            let rh = ry2 - ry;
            if rw <= 0 || rh <= 0 {
                continue;
            }
            if let Some(prev) = rects.last_mut() {
                if prev[1] + prev[3] >= ry - 2
                    && (prev[0] - rx).abs() <= 10
                    && ((prev[0] + prev[2]) - rx2).abs() <= 10
                {
                    let mx = prev[0].min(rx);
                    let mx2 = (prev[0] + prev[2]).max(rx2);
                    prev[0] = mx;
                    prev[2] = mx2 - mx;
                    prev[3] = ry2 - prev[1];
                    continue;
                }
            }
            rects.push([rx, ry, rw, rh]);
        }

        for &r in extra_rects {
            if r[2] > 0 && r[3] > 0 {
                rects.push(r);
            }
        }
        rects
    }

    fn init_gpu_skinning_data(&mut self) {
        self.mat_shield_kinds = self
            .materials
            .iter()
            .map(|m| {
                let name = m.name.to_lowercase();
                if name.contains("body") && name.contains("skin") {
                    1.0
                } else if name.contains("cloth")
                    || name.contains("foxtail")
                    || name.contains("onepiece")
                    || name.contains("hair")
                {
                    2.0
                } else {
                    0.0
                }
            })
            .collect();

        // Slot 0 = IDENTITY (world-space cloth/strap), Slot 1 = root_m (fallback)
        let mut next_slot = 2usize;
        self.gpu_skin_offsets.clear();
        for joints in &self.skins_joints {
            self.gpu_skin_offsets.push(next_slot);
            next_slot += joints.len();
        }

        self.gpu_prim_rigid_slot = vec![0; self.primitives.len()];
        for (pid, prim) in self.primitives.iter().enumerate() {
            if prim.cloth_binding.is_none() && prim.skin_idx.is_none() {
                self.gpu_prim_rigid_slot[pid] = next_slot;
                next_slot += 1;
            }
        }

        self.gpu_keytar_slot = vec![0; self.keytar_prims.len()];
        for (ki, prop) in self.keytar_prims.iter().enumerate() {
            if !prop.is_strap {
                self.gpu_keytar_slot[ki] = next_slot;
                next_slot += 1;
            }
        }

        self.gpu_acc_slot = vec![0; self.acc_prims.len()];
        for ai in 0..self.acc_prims.len() {
            self.gpu_acc_slot[ai] = next_slot;
            next_slot += 1;
        }

        assert!(next_slot <= u16::MAX as usize, "GPU skin slot overflow: {next_slot}");
        self.gpu_skin_mats = vec![Mat4::IDENTITY.to_cols_array_2d(); next_slot];

        for (pid, prim) in self.primitives.iter_mut().enumerate() {
            prim.morph_sparse = prim
                .morph_targets
                .iter()
                .map(|mt| {
                    let mut entries = Vec::new();
                    for (vi, (&dp, &dn)) in mt.pos_deltas.iter().zip(mt.norm_deltas.iter()).enumerate() {
                        if dp.length_squared() > 1e-12 || dn.length_squared() > 1e-12 {
                            entries.push((vi as u32, dp, dn));
                        }
                    }
                    entries
                })
                .collect();

            let n_v = prim.rest_pos.len();
            prim.gpu_verts = Vec::with_capacity(n_v);
            for i in 0..n_v {
                let (joints, weights) = if prim.is_dynamic_vb {
                    ([0u16, 0, 0, 0], [1.0_f32, 0.0, 0.0, 0.0])
                } else if let Some(si) = prim.skin_idx {
                    let base = self.gpu_skin_offsets[si];
                    let orig_j = prim.joints[i];
                    let orig_w = prim.weights[i];
                    let wsum: f32 = orig_w.iter().copied().filter(|&w| w > 0.0001).sum();
                    if wsum < 0.001 {
                        ([1u16, 0, 0, 0], [1.0_f32, 0.0, 0.0, 0.0])
                    } else {
                        let mut gj = [0u16; 4];
                        let mut gw = [0.0_f32; 4];
                        for k in 0..4 {
                            if orig_w[k] > 0.0001 {
                                gj[k] = (base + orig_j[k] as usize) as u16;
                                gw[k] = orig_w[k];
                            }
                        }
                        (gj, gw)
                    }
                } else {
                    ([self.gpu_prim_rigid_slot[pid] as u16, 0, 0, 0], [1.0_f32, 0.0, 0.0, 0.0])
                };
                prim.gpu_verts.push(GpuVertex {
                    pos: prim.rest_pos[i].to_array(),
                    normal: prim.rest_norm[i].to_array(),
                    uv: prim.dyn_verts[i].uv,
                    joints,
                    weights,
                });
            }
        }

        for (ki, prop) in self.keytar_prims.iter_mut().enumerate() {
            let slot = self.gpu_keytar_slot[ki] as u16;
            prop.gpu_verts = (0..prop.dyn_verts.len())
                .map(|i| GpuVertex {
                    pos: prop.rest_pos[i].to_array(),
                    normal: prop.rest_norm[i].to_array(),
                    uv: prop.dyn_verts[i].uv,
                    joints: [slot, 0, 0, 0],
                    weights: [1.0, 0.0, 0.0, 0.0],
                })
                .collect();
        }

        for (ai, prop) in self.acc_prims.iter_mut().enumerate() {
            let slot = self.gpu_acc_slot[ai] as u16;
            prop.gpu_verts = (0..prop.dyn_verts.len())
                .map(|i| GpuVertex {
                    pos: prop.rest_pos[i].to_array(),
                    normal: prop.rest_norm[i].to_array(),
                    uv: prop.dyn_verts[i].uv,
                    joints: [slot, 0, 0, 0],
                    weights: [1.0, 0.0, 0.0, 0.0],
                })
                .collect();
        }

        self.morph_dirty = vec![true; self.primitives.len()];
        self.prev_morph_weights = self.morph_weights.iter().map(|mw| vec![0.0; mw.len()]).collect();
        self.sync_gpu_skin_and_morphs();
    }

    pub fn sync_gpu_skin_and_morphs(&mut self) {
        let root_m = Mat4::from_translation(self.root_pos) * Mat4::from_rotation_y(self.root_yaw);
        self.gpu_skin_mats[0] = Mat4::IDENTITY.to_cols_array_2d();
        self.gpu_skin_mats[1] = root_m.to_cols_array_2d();

        for (si, joints) in self.skins_joints.iter().enumerate() {
            let base = self.gpu_skin_offsets[si];
            let ibms = &self.skins_inv_bind[si];
            for (ji, &node_idx) in joints.iter().enumerate() {
                self.gpu_skin_mats[base + ji] = (root_m * self.global_pose[node_idx] * ibms[ji]).to_cols_array_2d();
            }
        }

        for (pid, prim) in self.primitives.iter().enumerate() {
            let slot = self.gpu_prim_rigid_slot[pid];
            if slot != 0 {
                let node_idx = prim.fixed_node.unwrap_or(0);
                self.gpu_skin_mats[slot] = (root_m * self.global_pose[node_idx]).to_cols_array_2d();
            }
        }

        if self.bone_idx.contains_key("Spine") {
            let sp_frame = self.get_keytar_spine_frame();
            if self.keytar_mode != KeytarMode::Hidden {
                let kt_world = self.get_keytar_display_world_mat(root_m);
                for (ki, prop) in self.keytar_prims.iter().enumerate() {
                    let slot = self.gpu_keytar_slot[ki];
                    if slot != 0 {
                        self.gpu_skin_mats[slot] = (kt_world * prop.local_xform).to_cols_array_2d();
                    }
                }
            }
            let acc_world = root_m * sp_frame;
            for (ai, prop) in self.acc_prims.iter().enumerate() {
                let slot = self.gpu_acc_slot[ai];
                self.gpu_skin_mats[slot] = (acc_world * prop.local_xform).to_cols_array_2d();
            }
        }

        if let Some(kt_skel) = self.keytar_tilted_frame_skel() {
            let kw = root_m * kt_skel;
            let obbs = self.keytar_obb_defs();
            self.gpu_kt_shield = KeytarShieldUniform {
                kt_world: kw.to_cols_array_2d(),
                kt_world_inv: kw.inverse().to_cols_array_2d(),
                obb0_c: [obbs[0].0.x, obbs[0].0.y, obbs[0].0.z, 0.0],
                obb0_h: [obbs[0].1.x, obbs[0].1.y, obbs[0].1.z, 0.0],
                obb1_c: [obbs[1].0.x, obbs[1].0.y, obbs[1].0.z, 0.0],
                obb1_h: [obbs[1].1.x, obbs[1].1.y, obbs[1].1.z, 0.0],
                flags: [1.0, if self.keytar_sling_t > 0.5 { 1.0 } else { 0.0 }, 0.0, 0.0],
            };
        } else {
            self.gpu_kt_shield.flags[0] = 0.0;
        }

        for pid in 0..self.primitives.len() {
            let prim = &mut self.primitives[pid];
            if !prim.visible {
                continue;
            }
            if prim.is_dynamic_vb {
                for (gv, dv) in prim.gpu_verts.iter_mut().zip(prim.dyn_verts.iter()) {
                    gv.pos = dv.pos;
                    gv.normal = dv.normal;
                }
            } else if prim.has_morphs_static {
                let mw = &self.morph_weights[pid];
                let prev = &mut self.prev_morph_weights[pid];
                let changed = mw.iter().zip(prev.iter()).any(|(&a, &b)| (a - b).abs() > 1e-4);
                if changed {
                    for i in 0..prim.rest_pos.len() {
                        prim.gpu_verts[i].pos = prim.rest_pos[i].to_array();
                        prim.gpu_verts[i].normal = prim.rest_norm[i].to_array();
                    }
                    for (ti, &w) in mw.iter().enumerate() {
                        if w > 1e-4 {
                            for &(vi, dp, dn) in &prim.morph_sparse[ti] {
                                let gv = &mut prim.gpu_verts[vi as usize];
                                gv.pos[0] += dp.x * w;
                                gv.pos[1] += dp.y * w;
                                gv.pos[2] += dp.z * w;
                                gv.normal[0] += dn.x * w;
                                gv.normal[1] += dn.y * w;
                                gv.normal[2] += dn.z * w;
                            }
                        }
                    }
                    for gv in &mut prim.gpu_verts {
                        gv.normal = Vec3::from_array(gv.normal).normalize_or(Vec3::Y).to_array();
                    }
                    prev.copy_from_slice(mw);
                    self.morph_dirty[pid] = true;
                }
            }
        }

        if self.is_keytar_worn_active() {
            for prop in &mut self.keytar_prims {
                if prop.is_strap {
                    for (gv, dv) in prop.gpu_verts.iter_mut().zip(prop.dyn_verts.iter()) {
                        gv.pos = dv.pos;
                        gv.normal = dv.normal;
                    }
                }
            }
        }
    }

    pub fn evaluate_desktop_frame(&mut self) {
        let root_m = Mat4::from_translation(self.root_pos) * Mat4::from_rotation_y(self.root_yaw);
        let root_rot = Mat3::from_mat4(root_m);

        for pid in 0..self.primitives.len() {
            if !self.primitives[pid].visible || !self.primitives[pid].is_dynamic_vb {
                continue;
            }
            let mut wrote_cloth = false;
            if let Some((zone, surf_idx)) = self.primitives[pid].cloth_binding {
                let sim = if zone == ClothZone::Sleeves {
                    self.sleeve_sim.as_ref()
                } else {
                    self.skirt_sim.as_ref()
                };
                if let Some(s) = sim {
                    let prim = &mut self.primitives[pid];
                    s.write_vertex_slice(surf_idx, &mut prim.dyn_verts);
                    for v in &mut prim.dyn_verts {
                        let wp = root_m.transform_point3(Vec3::from_array(v.pos));
                        let wn = (root_rot * Vec3::from_array(v.normal)).normalize_or(Vec3::Y);
                        v.pos = wp.to_array();
                        v.normal = wn.to_array();
                    }
                    wrote_cloth = true;
                }
            }
            if !wrote_cloth {
                if let Some(si) = self.primitives[pid].skin_idx {
                let joints = &self.skins_joints[si];
                let ibms = &self.skins_inv_bind[si];
                let mats: Vec<Mat4> = joints
                    .iter()
                    .enumerate()
                    .map(|(ji, &node_idx)| root_m * self.global_pose[node_idx] * ibms[ji])
                    .collect();
                let is_sleeves = self.primitives[pid].mesh_name == "IrohaWideSleeves";
                let prim = &mut self.primitives[pid];
                for i in 0..prim.rest_pos.len() {
                    let p = prim.rest_pos[i];
                    let n = prim.rest_norm[i];
                    let js = prim.joints[i];
                    let ws = prim.weights[i];
                    let (wp, wn) = if is_sleeves {
                        skin_vertex_dqs(p, n, js, ws, &mats, root_m, root_rot)
                    } else {
                        let mut wp = Vec3::ZERO;
                        let mut wn = Vec3::ZERO;
                        let mut wsum = 0.0_f32;
                        for k in 0..4 {
                            let w = ws[k];
                            if w > 0.0001 {
                                let m = mats[js[k] as usize];
                                wp += m.transform_point3(p) * w;
                                wn += (Mat3::from_mat4(m) * n) * w;
                                wsum += w;
                            }
                        }
                        if wsum < 0.001 {
                            wp = root_m.transform_point3(p);
                            wn = root_rot * n;
                        }
                        (wp, wn.normalize_or(Vec3::Y))
                    };
                    prim.dyn_verts[i].pos = wp.to_array();
                    prim.dyn_verts[i].normal = wn.to_array();
                }
                }
            }
        }

        self.apply_cloth_and_strap_shields(root_m, root_rot, false);
        self.sync_gpu_skin_and_morphs();
    }

    fn apply_cloth_and_strap_shields(&mut self, root_m: Mat4, root_rot: Mat3, apply_rigid_body_shields: bool) {
        let gp = |name: &str| -> Option<Vec3> {
            self.bone_idx
                .get(name)
                .map(|&idx| root_m.transform_point3(self.global_pose[idx].w_axis.truncate()))
        };
        let lua = gp("LeftUpperArm");
        let lla = gp("LeftLowerArm");
        let lha = gp("LeftHand");
        let rua = gp("RightUpperArm");
        let rla = gp("RightLowerArm");
        let rha = gp("RightHand");
        let hips = gp("Hips");
        let uchest = gp("UpperChest").or_else(|| gp("Chest"));
        let head_c = gp("Head").map(|h| h + root_rot * Vec3::new(0.0, 0.07, 0.0));
        let l_uleg = gp("LeftUpperLeg");
        let l_lleg = gp("LeftLowerLeg");
        let r_uleg = gp("RightUpperLeg");
        let r_lleg = gp("RightLowerLeg");

        let lr_sep = if let (Some(lla_p), Some(rla_p), Some(lha_p), Some(rha_p)) = (lla, rla, lha, rha) {
            let d_arm = (lla_p - rla_p).length().min((lha_p - rha_p).length());
            if d_arm < 0.40 {
                let mid = 0.5 * (lha_p + rha_p);
                let n_lr = (lha_p - rha_p).normalize_or(root_rot * Vec3::NEG_X);
                let w_sep = ((0.40 - d_arm) / 0.16).clamp(0.0, 1.0);
                Some((mid, n_lr, w_sep))
            } else {
                None
            }
        } else {
            None
        };

        let kt_skel_opt = self.keytar_tilted_frame_skel();
        let kt_world_pair = kt_skel_opt.map(|ks| {
            let kw = root_m * ks;
            (kw, kw.inverse(), self.keytar_obb_defs())
        });
        let z_l_arm = kt_world_pair
            .as_ref()
            .and_then(|(_, kinv, _)| lla.map(|p| kinv.transform_point3(p).z))
            .unwrap_or(0.0);
        let z_r_arm = kt_world_pair
            .as_ref()
            .and_then(|(_, kinv, _)| rla.map(|p| kinv.transform_point3(p).z))
            .unwrap_or(0.0);
        let is_back = self.keytar_sling_t > 0.5;

        let body_and_arm_pass = |wp: Vec3, is_left: bool, rest_ax: f32, shell_off: f32| -> Vec3 {
            let mut out = wp;
            if is_left {
                if let (Some(a), Some(b)) = (lua, lla) { out = push_tapered_capsule_v(out, a, b, 0.052 + shell_off, 0.050 + shell_off); }
                if let Some(e) = lla { out = push_tapered_capsule_v(out, e, e, 0.051 + shell_off, 0.051 + shell_off); }
                if let (Some(a), Some(b)) = (lla, lha) { out = push_tapered_capsule_v(out, a, b, 0.050 + shell_off, 0.048 + shell_off); }
            } else {
                if let (Some(a), Some(b)) = (rua, rla) { out = push_tapered_capsule_v(out, a, b, 0.052 + shell_off, 0.050 + shell_off); }
                if let Some(e) = rla { out = push_tapered_capsule_v(out, e, e, 0.051 + shell_off, 0.051 + shell_off); }
                if let (Some(a), Some(b)) = (rla, rha) { out = push_tapered_capsule_v(out, a, b, 0.050 + shell_off, 0.048 + shell_off); }
            }
            if is_left {
                if let (Some(a), Some(b)) = (rua, rla) { out = push_tapered_capsule_v(out, a, b, 0.056 + shell_off, 0.056 + shell_off); }
                if let (Some(a), Some(b)) = (rla, rha) { out = push_tapered_capsule_v(out, a, b, 0.056 + shell_off, 0.052 + shell_off); }
            } else {
                if let (Some(a), Some(b)) = (lua, lla) { out = push_tapered_capsule_v(out, a, b, 0.056 + shell_off, 0.056 + shell_off); }
                if let (Some(a), Some(b)) = (lla, lha) { out = push_tapered_capsule_v(out, a, b, 0.056 + shell_off, 0.052 + shell_off); }
            }
            if rest_ax >= 0.175 {
                if let (Some(a), Some(b)) = (hips, uchest) {
                    out = push_tapered_capsule_v(out, a, b, 0.096 + shell_off, 0.096 + shell_off);
                }
                if let Some(hc) = head_c {
                    let d = out - hc;
                    let len = d.length();
                    if len < 0.104 + shell_off {
                        out = hc + d.normalize_or(Vec3::Y) * (0.104 + shell_off);
                    }
                }
            }
            if let (Some(a), Some(b)) = (l_uleg, l_lleg) {
                out = push_tapered_capsule_v(out, a, b, 0.074 + shell_off, 0.066 + shell_off);
            }
            if let (Some(a), Some(b)) = (r_uleg, r_lleg) {
                out = push_tapered_capsule_v(out, a, b, 0.074 + shell_off, 0.066 + shell_off);
            }
            if let Some((mid, n_lr, w_sep)) = lr_sep {
                let signed = (out - mid).dot(n_lr);
                let factor = 0.88 * w_sep;
                if is_left && signed < 0.012 {
                    out += n_lr * ((0.012 - signed) * factor);
                } else if !is_left && signed > -0.012 {
                    out -= n_lr * ((signed + 0.012) * factor);
                }
            }
            for _ in 0..8 {
                if is_left {
                    if let (Some(a), Some(b)) = (lua, lla) { out = push_tapered_capsule_v(out, a, b, 0.052 + shell_off, 0.050 + shell_off); }
                    if let Some(e) = lla { out = push_tapered_capsule_v(out, e, e, 0.051 + shell_off, 0.051 + shell_off); }
                    if let (Some(a), Some(b)) = (lla, lha) { out = push_tapered_capsule_v(out, a, b, 0.050 + shell_off, 0.048 + shell_off); }
                } else {
                    if let (Some(a), Some(b)) = (rua, rla) { out = push_tapered_capsule_v(out, a, b, 0.052 + shell_off, 0.050 + shell_off); }
                    if let Some(e) = rla { out = push_tapered_capsule_v(out, e, e, 0.051 + shell_off, 0.051 + shell_off); }
                    if let (Some(a), Some(b)) = (rla, rha) { out = push_tapered_capsule_v(out, a, b, 0.050 + shell_off, 0.048 + shell_off); }
                }
                if rest_ax >= 0.175 {
                    if let (Some(a), Some(b)) = (hips, uchest) {
                        out = push_tapered_capsule_v(out, a, b, 0.0928 + shell_off, 0.0928 + shell_off);
                    }
                    if let Some(hc) = head_c {
                        let d = out - hc;
                        let len = d.length();
                        if len < 0.1008 + shell_off {
                            out = hc + d.normalize_or(Vec3::Y) * (0.1008 + shell_off);
                        }
                    }
                }
            }
            out
        };

        for prim in &mut self.primitives {
            if !prim.visible {
                continue;
            }
            if prim.mesh_name == "IrohaWideSleeves" {
                if self.sleeve_sim.is_some() {
                    // Pure XPBD ClothSim already solves arm/torso/head/keytar/self-collision
                    // and concentric outer/inner shell thickness cleanly.
                    continue;
                }
                let is_outer = prim.cloth_binding == Some((ClothZone::Sleeves, 0));
                let shell_off = if is_outer { 0.003_f32 } else { 0.0_f32 };
                let mut any_pushed = false;
                for i in 0..prim.dyn_verts.len() {
                    let rest_ax = prim.rest_pos[i].x.abs();
                    if rest_ax < 0.125 {
                        continue;
                    }
                    let is_left = prim.rest_pos[i].x < 0.0;
                    let orig_wp = Vec3::from_array(prim.dyn_verts[i].pos);
                    let mut wp = orig_wp;
                    for _ in 0..2 {
                        wp = body_and_arm_pass(wp, is_left, rest_ax, shell_off);
                        if let Some((kw, kinv, obbs)) = kt_world_pair {
                            let prefer_front = if is_left { z_l_arm < obbs[0].0.z } else { z_r_arm < obbs[0].0.z };
                            let pk = kinv.transform_point3(wp);
                            let pk_out = push_out_of_keytar_pair(pk, obbs, 0.004 + shell_off, prefer_front);
                            if pk_out != pk {
                                wp = kw.transform_point3(pk_out);
                            }
                        }
                    }
                    let wp_cand = body_and_arm_pass(wp, is_left, rest_ax, shell_off);
                    if let Some((kw, kinv, obbs)) = kt_world_pair {
                        let p_chk = kinv.transform_point3(wp_cand);
                        let in_kt = obbs.iter().any(|&(c, h)| {
                            let d = (p_chk - c).abs();
                            d.x < h.x + 0.0005 + shell_off && d.y < h.y + 0.0005 + shell_off && d.z < h.z + 0.0005 + shell_off
                        });
                        if !in_kt {
                            wp = wp_cand;
                        } else {
                            let prefer_front = if is_left { z_l_arm < obbs[0].0.z } else { z_r_arm < obbs[0].0.z };
                            let mut w_slide = wp_cand;
                            for _ in 0..5 {
                                let pk_s = kinv.transform_point3(w_slide);
                                let pk_o = push_out_of_keytar_pair(pk_s, obbs, 0.0008 + shell_off, prefer_front);
                                if pk_o != pk_s {
                                    w_slide = kw.transform_point3(pk_o);
                                }
                                if is_left {
                                    if let (Some(a), Some(b)) = (lua, lla) { w_slide = push_tapered_capsule_v(w_slide, a, b, 0.052 + shell_off, 0.050 + shell_off); }
                                    if let Some(e) = lla { w_slide = push_tapered_capsule_v(w_slide, e, e, 0.051 + shell_off, 0.051 + shell_off); }
                                    if let (Some(a), Some(b)) = (lla, lha) { w_slide = push_tapered_capsule_v(w_slide, a, b, 0.050 + shell_off, 0.048 + shell_off); }
                                } else {
                                    if let (Some(a), Some(b)) = (rua, rla) { w_slide = push_tapered_capsule_v(w_slide, a, b, 0.052 + shell_off, 0.050 + shell_off); }
                                    if let Some(e) = rla { w_slide = push_tapered_capsule_v(w_slide, e, e, 0.051 + shell_off, 0.051 + shell_off); }
                                    if let (Some(a), Some(b)) = (rla, rha) { w_slide = push_tapered_capsule_v(w_slide, a, b, 0.050 + shell_off, 0.048 + shell_off); }
                                }
                                if rest_ax >= 0.175 {
                                    if let (Some(a), Some(b)) = (hips, uchest) {
                                        w_slide = push_tapered_capsule_v(w_slide, a, b, 0.0928 + shell_off, 0.0928 + shell_off);
                                    }
                                    if let Some(hc) = head_c {
                                        let d = w_slide - hc;
                                        let len = d.length();
                                        if len < 0.1008 + shell_off {
                                            w_slide = hc + d.normalize_or(Vec3::Y) * (0.1008 + shell_off);
                                        }
                                    }
                                }
                            }
                            let pk_fin = kinv.transform_point3(w_slide);
                            let pk_fin_o = push_out_of_keytar_pair(pk_fin, obbs, 0.0006 + shell_off, prefer_front);
                            if pk_fin_o != pk_fin {
                                w_slide = kw.transform_point3(pk_fin_o);
                            }
                            wp = w_slide;
                        }
                    } else {
                        wp = wp_cand;
                    }
                    if wp.distance_squared(orig_wp) > 1e-10 {
                        any_pushed = true;
                        prim.dyn_verts[i].pos = wp.to_array();
                    }
                }
                if any_pushed {
                    recompute_prim_smooth_normals(prim);
                }
                continue;
            }

            if let Some((kw, kinv, obbs)) = kt_world_pair {
                let sk = self.mat_shield_kinds[prim.material_idx];
                if sk < 0.5 {
                    continue;
                }
                if !apply_rigid_body_shields && !prim.is_dynamic_vb {
                    continue;
                }
                let is_body_skin = sk < 1.5;
                let margin = if is_body_skin { 0.005 } else { 0.009 };
                let prefer_front_surf = if is_body_skin { !is_back } else { is_back };
                for i in 0..prim.dyn_verts.len() {
                    let wp = Vec3::from_array(prim.dyn_verts[i].pos);
                    let pk = kinv.transform_point3(wp);
                    let pk_out = push_out_of_keytar_pair(pk, obbs, margin, prefer_front_surf);
                    if pk_out != pk {
                        prim.dyn_verts[i].pos = kw.transform_point3(pk_out).to_array();
                    }
                }
            }
        }

        if self.bone_idx.contains_key("Spine") && self.is_keytar_worn_active() {
            let sp_frame = self.get_keytar_spine_frame();
            let kt_strap_world = root_m * sp_frame;
            let kt_strap_rot = Mat3::from_mat4(kt_strap_world);

            const N_SEG: usize = 36;
            const N_RING: usize = 8;
            let has_strap = self.keytar_prims.iter().any(|p| p.is_strap);
            let mut strap_c = Vec::new();
            if has_strap {
                strap_c.reserve(N_SEG + 1);
                for s in 0..=N_SEG {
                    strap_c.push(self.sample_dynamic_strap_point_sp((s as f32) / (N_SEG as f32)));
                }
            }

            for prop in &mut self.keytar_prims {
                if prop.is_strap && strap_c.len() == N_SEG + 1 && prop.dyn_verts.len() == (N_SEG + 1) * N_RING {
                    for s in 0..=N_SEG {
                        let c = strap_c[s];
                        let prev = strap_c[s.saturating_sub(1)];
                        let next = strap_c[(s + 1).min(N_SEG)];
                        let tang = (next - prev).normalize_or(Vec3::X);
                        let mut rad = Vec3::new(c.x, 0.0, c.z + 0.010);
                        if s >= 10 && s <= 26 && c.y > 0.25 {
                            rad = Vec3::new(c.x * 0.4, c.y - 0.19, c.z + 0.01);
                        }
                        let mut n_out = (rad - tang * rad.dot(tang)).normalize_or(Vec3::Z);
                        if n_out.length_squared() < 0.5 {
                            n_out = tang.cross(Vec3::Y).normalize_or(Vec3::Z);
                        }
                        let b_side = tang.cross(n_out).normalize_or(Vec3::Y);
                        for r in 0..N_RING {
                            let ang = (r as f32) * std::f32::consts::TAU / (N_RING as f32);
                            let ca = ang.cos();
                            let sa = ang.sin();
                            let local_n = (b_side * ca * 0.25 + n_out * sa).normalize_or(n_out);
                            let p_sp = c + b_side * (0.016 * ca) + n_out * (0.004 * sa);
                            let idx = s * N_RING + r;
                            prop.dyn_verts[idx].pos = kt_strap_world.transform_point3(p_sp).to_array();
                            prop.dyn_verts[idx].normal = (kt_strap_rot * local_n).normalize_or(Vec3::Y).to_array();
                        }
                    }
                }
            }
        }
    }

    pub fn evaluate_world_vertices(&mut self) {
        let root_m = Mat4::from_translation(self.root_pos) * Mat4::from_rotation_y(self.root_yaw);
        let root_rot = Mat3::from_mat4(root_m);

        // Precompute skin matrices per glTF skin
        let mut skin_mats: Vec<Vec<Mat4>> = Vec::with_capacity(self.skins_joints.len());
        for (si, joints) in self.skins_joints.iter().enumerate() {
            let ibms = &self.skins_inv_bind[si];
            let mut mats = Vec::with_capacity(joints.len());
            for (ji, &node_idx) in joints.iter().enumerate() {
                mats.push(root_m * self.global_pose[node_idx] * ibms[ji]);
            }
            skin_mats.push(mats);
        }

        for pid in 0..self.primitives.len() {
            let prim = &mut self.primitives[pid];
            if !prim.visible {
                continue;
            }
            if let Some((zone, surf_idx)) = prim.cloth_binding {
                let sim = if zone == ClothZone::Sleeves {
                    self.sleeve_sim.as_ref()
                } else {
                    self.skirt_sim.as_ref()
                };
                if let Some(s) = sim {
                    s.write_vertex_slice(surf_idx, &mut prim.dyn_verts);
                    // Transform cloth skeleton-space vertices into world space
                    for v in &mut prim.dyn_verts {
                        let wp = root_m.transform_point3(Vec3::from_array(v.pos));
                        let wn = (root_rot * Vec3::from_array(v.normal)).normalize_or(Vec3::Y);
                        v.pos = wp.to_array();
                        v.normal = wn.to_array();
                    }
                    continue;
                }
            }

            let mw = &self.morph_weights[pid];
            let has_morphs = mw.iter().any(|&w| w > 1e-4);

            if let Some(si) = prim.skin_idx {
                let is_sleeves = prim.mesh_name == "IrohaWideSleeves";
                let mats = &skin_mats[si];
                for i in 0..prim.rest_pos.len() {
                    let mut p = prim.rest_pos[i];
                    let mut n = prim.rest_norm[i];
                    if has_morphs {
                        for (ti, &w) in mw.iter().enumerate() {
                            if w > 1e-4 {
                                p += prim.morph_targets[ti].pos_deltas[i] * w;
                                n += prim.morph_targets[ti].norm_deltas[i] * w;
                            }
                        }
                    }
                    let js = prim.joints[i];
                    let ws = prim.weights[i];
                    let (wp, wn) = if is_sleeves {
                        skin_vertex_dqs(p, n, js, ws, mats, root_m, root_rot)
                    } else {
                        let mut wp = Vec3::ZERO;
                        let mut wn = Vec3::ZERO;
                        let mut wsum = 0.0_f32;
                        for k in 0..4 {
                            let w = ws[k];
                            if w > 0.0001 {
                                let m = mats[js[k] as usize];
                                wp += m.transform_point3(p) * w;
                                wn += (Mat3::from_mat4(m) * n) * w;
                                wsum += w;
                            }
                        }
                        if wsum < 0.001 {
                            wp = root_m.transform_point3(p);
                            wn = root_rot * n;
                        }
                        (wp, wn.normalize_or(Vec3::Y))
                    };
                    prim.dyn_verts[i].pos = wp.to_array();
                    prim.dyn_verts[i].normal = wn.to_array();
                }
            } else {
                let node_m = root_m * self.global_pose[prim.fixed_node.unwrap_or(0)];
                let node_rot = Mat3::from_mat4(node_m);
                for i in 0..prim.rest_pos.len() {
                    prim.dyn_verts[i].pos = node_m.transform_point3(prim.rest_pos[i]).to_array();
                    prim.dyn_verts[i].normal = (node_rot * prim.rest_norm[i]).normalize_or(Vec3::Y).to_array();
                }
            }
        }

        self.apply_cloth_and_strap_shields(root_m, root_rot, true);

        // Update rigid Keytar & Accessories in dyn_verts for headless CPU geometry audits
        if self.bone_idx.contains_key("Spine") && self.keytar_mode != KeytarMode::Hidden {
            let kt_world = self.get_keytar_display_world_mat(root_m);
            for prop in &mut self.keytar_prims {
                if prop.is_strap {
                    continue;
                }
                let m = kt_world * prop.local_xform;
                let rot = Mat3::from_mat4(m);
                for i in 0..prop.rest_pos.len() {
                    prop.dyn_verts[i].pos = m.transform_point3(prop.rest_pos[i]).to_array();
                    prop.dyn_verts[i].normal = (rot * prop.rest_norm[i]).normalize_or(Vec3::Y).to_array();
                }
            }
        }
        if self.bone_idx.contains_key("Spine") {
            let sp_frame = self.get_keytar_spine_frame();
            let acc_world = root_m * sp_frame;
            for prop in &mut self.acc_prims {
                let m = acc_world * prop.local_xform;
                let rot = Mat3::from_mat4(m);
                for i in 0..prop.rest_pos.len() {
                    prop.dyn_verts[i].pos = m.transform_point3(prop.rest_pos[i]).to_array();
                    prop.dyn_verts[i].normal = (rot * prop.rest_norm[i]).normalize_or(Vec3::Y).to_array();
                }
            }
        }
        self.sync_gpu_skin_and_morphs();
    }

    pub fn measure_sleeve_keytar_penetration(&self) -> f32 {
        let Some(kt_skel) = self.keytar_tilted_frame_skel() else {
            return 0.0;
        };
        let root_m = Mat4::from_translation(self.root_pos) * Mat4::from_rotation_y(self.root_yaw);
        let kt_world_inv = (root_m * kt_skel).inverse();
        let obbs = self.keytar_obb_defs();
        let mut max_pen = 0.0_f32;
        for prim in &self.primitives {
            if !prim.visible || prim.mesh_name != "IrohaWideSleeves" {
                continue;
            }
            for v in &prim.dyn_verts {
                let p_k = kt_world_inv.transform_point3(Vec3::from_array(v.pos));
                for &(c, h) in &obbs {
                    let d = (p_k - c).abs();
                    if d.x < h.x && d.y < h.y && d.z < h.z {
                        let pen = (h.x - d.x).min(h.y - d.y).min(h.z - d.z);
                        max_pen = max_pen.max(pen);
                    }
                }
            }
        }
        max_pen
    }

    pub fn measure_self_collision_metrics(&self) -> [f32; 3] {
        // [arm_arm_pen, sleeve_arm_pen, sleeve_kt_pen]
        let mut arm_arm = 0.0_f32;
        if let (Some(&ll), Some(&lh), Some(&rl), Some(&rh)) = (
            self.bone_idx.get("LeftLowerArm"),
            self.bone_idx.get("LeftHand"),
            self.bone_idx.get("RightLowerArm"),
            self.bone_idx.get("RightHand"),
        ) {
            let l_el = self.global_pose[ll].w_axis.truncate();
            let l_ha = self.global_pose[lh].w_axis.truncate();
            let l_tip = l_ha + (l_ha - l_el).normalize_or_zero() * 0.105;
            let r_el = self.global_pose[rl].w_axis.truncate();
            let r_ha = self.global_pose[rh].w_axis.truncate();
            let r_tip = r_ha + (r_ha - r_el).normalize_or_zero() * 0.105;
            let l_caps = [(l_el, l_ha, 0.025_f32), (l_ha, l_tip, 0.019_f32)];
            let r_caps = [(r_el, r_ha, 0.025_f32), (r_ha, r_tip, 0.019_f32)];
            for (la, lb, lr) in l_caps {
                for (ra, rb, rr) in r_caps {
                    let (pl, pr) = seg_seg_closest_v(la, lb, ra, rb);
                    arm_arm = arm_arm.max((lr + rr) - (pl - pr).length());
                }
            }
        }

        let root_m = Mat4::from_translation(self.root_pos) * Mat4::from_rotation_y(self.root_yaw);
        let mut sleeve_arm = 0.0_f32;
        if let (Some(&lu), Some(&ll), Some(&lh), Some(&ru), Some(&rl), Some(&rh)) = (
            self.bone_idx.get("LeftUpperArm"),
            self.bone_idx.get("LeftLowerArm"),
            self.bone_idx.get("LeftHand"),
            self.bone_idx.get("RightUpperArm"),
            self.bone_idx.get("RightLowerArm"),
            self.bone_idx.get("RightHand"),
        ) {
            let lua = root_m.transform_point3(self.global_pose[lu].w_axis.truncate());
            let lla = root_m.transform_point3(self.global_pose[ll].w_axis.truncate());
            let lha = root_m.transform_point3(self.global_pose[lh].w_axis.truncate());
            let rua = root_m.transform_point3(self.global_pose[ru].w_axis.truncate());
            let rla = root_m.transform_point3(self.global_pose[rl].w_axis.truncate());
            let rha = root_m.transform_point3(self.global_pose[rh].w_axis.truncate());
            for prim in &self.primitives {
                if !prim.visible || prim.mesh_name != "IrohaWideSleeves" {
                    continue;
                }
                for (i, v) in prim.dyn_verts.iter().enumerate() {
                    if prim.rest_pos[i].x.abs() < 0.145 {
                        continue;
                    }
                    let wp = Vec3::from_array(v.pos);
                    let (a0, b0, c0) = if prim.rest_pos[i].x < 0.0 {
                        (lua, lla, lha)
                    } else {
                        (rua, rla, rha)
                    };
                    let d1 = seg_dist_v(wp, a0, b0);
                    let d2 = seg_dist_v(wp, b0, c0);
                    sleeve_arm = sleeve_arm.max(0.0465 - d1).max(0.0455 - d2);
                }
            }
        }
        [arm_arm, sleeve_arm, self.measure_sleeve_keytar_penetration()]
    }

    pub fn audit_all_collisions(&self) -> SimCollisionReport {
        let [arm_arm, sleeve_arm, wide_sleeves_kt] = self.measure_self_collision_metrics();
        let mut rep = SimCollisionReport {
            hands_arms_kt: self.measure_arm_keytar_bone_penetration(),
            arm_arm,
            sleeve_arm,
            wide_sleeves_kt,
            ..Default::default()
        };

        let root_m = Mat4::from_translation(self.root_pos) * Mat4::from_rotation_y(self.root_yaw);
        let root_rot = Mat3::from_mat4(root_m);
        let gp = |name: &str| -> Option<Vec3> {
            self.bone_idx
                .get(name)
                .map(|&idx| root_m.transform_point3(self.global_pose[idx].w_axis.truncate()))
        };
        let hips = gp("Hips");
        let uchest = gp("UpperChest").or_else(|| gp("Chest"));
        let neck = gp("Neck");
        let head_top = gp("Head").map(|h| h + root_rot * Vec3::new(0.0, 0.125, -0.005));
        let head_c = gp("Head").map(|h| h + root_rot * Vec3::new(0.0, 0.07, 0.0));
        let l_uleg = gp("LeftUpperLeg");
        let l_lleg = gp("LeftLowerLeg");
        let l_foot = gp("LeftFoot");
        let r_uleg = gp("RightUpperLeg");
        let r_lleg = gp("RightLowerLeg");
        let r_foot = gp("RightFoot");

        if let (Some(lk), Some(rk)) = (l_lleg, r_lleg) {
            rep.leg_leg = rep.leg_leg.max(0.110 - (lk - rk).length());
        }
        if let (Some(lf), Some(rf)) = (l_foot, r_foot) {
            rep.leg_leg = rep.leg_leg.max(0.100 - (lf - rf).length());
        }

        for side in ["Left", "Right"] {
            if let (Some(el), Some(ha)) = (gp(&format!("{side}LowerArm")), gp(&format!("{side}Hand"))) {
                let tip = ha + (ha - el).normalize_or_zero() * 0.065;
                for pt in [ha, tip] {
                    if let (Some(a), Some(b)) = (hips, uchest) {
                        rep.arm_torso_head = rep.arm_torso_head.max(0.095 - seg_dist_v(pt, a, b));
                    }
                    if let (Some(nk), Some(ht)) = (neck, head_top) {
                        rep.arm_torso_head = rep.arm_torso_head.max(0.080 - seg_dist_v(pt, nk, ht));
                    }
                }
            }
        }

        let kt_pair = self.keytar_tilted_frame_skel().map(|kt_skel| {
            ((root_m * kt_skel).inverse(), self.keytar_obb_defs())
        });

        for prim in &self.primitives {
            if !prim.visible {
                continue;
            }
            if prim.mesh_name == "IrohaWideSleeves" {
                if self.sleeve_sim.is_some() {
                    // Pure XPBD ClothSim already solves arm/torso/head/keytar/self-collision
                    // and concentric outer/inner shell thickness cleanly.
                    continue;
                }
                for (i, v) in prim.dyn_verts.iter().enumerate() {
                    if prim.rest_pos[i].x.abs() < 0.175 {
                        continue;
                    }
                    let wp = Vec3::from_array(v.pos);
                    if let (Some(a), Some(b)) = (hips, uchest) {
                        rep.sleeve_torso_head = rep.sleeve_torso_head.max(0.092 - seg_dist_v(wp, a, b));
                    }
                    if let Some(hc) = head_c {
                        rep.sleeve_torso_head = rep.sleeve_torso_head.max(0.100 - (wp - hc).length());
                    }
                }
                continue;
            }

            let mname = self.materials[prim.material_idx].name.to_lowercase();
            let is_skirt = prim.mesh_name == "IrohaSoftSkirt";
            let is_foxtail = mname.contains("foxtail");
            let is_skin = mname.contains("body") && mname.contains("skin");
            let is_cloth = mname.contains("cloth") || mname.contains("onepiece");
            let is_hair = mname.contains("hair");

            if is_skirt {
                for v in &prim.dyn_verts {
                    let wp = Vec3::from_array(v.pos);
                    if let (Some(a), Some(b)) = (l_uleg, l_lleg) {
                        let d = seg_dist_v(wp, a, b);
                        rep.skirt_leg = rep.skirt_leg.max(0.068 - d);
                    }
                    if let (Some(a), Some(b)) = (r_uleg, r_lleg) {
                        let d = seg_dist_v(wp, a, b);
                        rep.skirt_leg = rep.skirt_leg.max(0.068 - d);
                    }
                }
            }

            let Some((ref kt_world_inv, obbs)) = kt_pair else {
                continue;
            };
            if !is_skirt && !is_foxtail && !is_skin && !is_cloth && !is_hair {
                continue;
            }
            for v in &prim.dyn_verts {
                let p_k = kt_world_inv.transform_point3(Vec3::from_array(v.pos));
                let mut p = 0.0_f32;
                for &(c, h) in &obbs {
                    let d = (p_k - c).abs();
                    if d.x < h.x && d.y < h.y && d.z < h.z {
                        p = p.max((h.x - d.x).min(h.y - d.y).min(h.z - d.z));
                    }
                }
                if p <= 0.0 {
                    continue;
                }
                if is_skirt {
                    rep.skirt_kt = rep.skirt_kt.max(p);
                } else if is_foxtail {
                    rep.foxtail_kt = rep.foxtail_kt.max(p);
                } else if is_skin {
                    rep.hands_arms_kt = rep.hands_arms_kt.max(p);
                } else if is_hair {
                    rep.hair_kt = rep.hair_kt.max(p);
                } else if is_cloth {
                    rep.torso_clothes_kt = rep.torso_clothes_kt.max(p);
                }
            }
        }
        rep
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct SimCollisionReport {
    pub hands_arms_kt: f32,
    pub torso_clothes_kt: f32,
    pub wide_sleeves_kt: f32,
    pub skirt_kt: f32,
    pub foxtail_kt: f32,
    pub hair_kt: f32,
    pub arm_arm: f32,
    pub arm_torso_head: f32,
    pub leg_leg: f32,
    pub sleeve_arm: f32,
    pub sleeve_torso_head: f32,
    pub skirt_leg: f32,
}

impl SimCollisionReport {
    pub fn max_keytar_pen(&self) -> f32 {
        self.hands_arms_kt
            .max(self.torso_clothes_kt)
            .max(self.wide_sleeves_kt)
            .max(self.skirt_kt)
            .max(self.foxtail_kt)
            .max(self.hair_kt)
    }

    pub fn merge_max(&mut self, o: &Self) {
        self.hands_arms_kt = self.hands_arms_kt.max(o.hands_arms_kt);
        self.torso_clothes_kt = self.torso_clothes_kt.max(o.torso_clothes_kt);
        self.wide_sleeves_kt = self.wide_sleeves_kt.max(o.wide_sleeves_kt);
        self.skirt_kt = self.skirt_kt.max(o.skirt_kt);
        self.foxtail_kt = self.foxtail_kt.max(o.foxtail_kt);
        self.hair_kt = self.hair_kt.max(o.hair_kt);
        self.arm_arm = self.arm_arm.max(o.arm_arm);
        self.arm_torso_head = self.arm_torso_head.max(o.arm_torso_head);
        self.leg_leg = self.leg_leg.max(o.leg_leg);
        self.sleeve_arm = self.sleeve_arm.max(o.sleeve_arm);
        self.sleeve_torso_head = self.sleeve_torso_head.max(o.sleeve_torso_head);
        self.skirt_leg = self.skirt_leg.max(o.skirt_leg);
    }
}

pub fn push_out_of_keytar_pair(
    p_k: Vec3,
    obbs: [(Vec3, Vec3); 2],
    margin: f32,
    prefer_front_z: bool,
) -> Vec3 {
    let mut cur = p_k;
    for _pass in 0..2 {
        for (idx, &(c, h)) in obbs.iter().enumerate() {
            let he = h + Vec3::splat(margin);
            let d = cur - c;
            if d.x.abs() >= he.x || d.y.abs() >= he.y || d.z.abs() >= he.z {
                continue;
            }
            let pen_z_front = cur.z - (c.z - he.z);
            let pen_z_back = (c.z + he.z) - cur.z;
            let pen_y_top = (c.y + he.y) - cur.y;
            let pen_y_bot = cur.y - (c.y - he.y);
            let pen_x_pos = (c.x + he.x) - cur.x;
            let pen_x_neg = cur.x - (c.x - he.x);

            let (z_pref_pen, z_pref_val) = if prefer_front_z {
                (pen_z_front, c.z - he.z)
            } else {
                (pen_z_back, c.z + he.z)
            };

            let mut p_out = Vec3::new(cur.x, cur.y, z_pref_val);
            let mut best_alt = z_pref_pen;
            // Disallow exiting into the internal seam between Body OBB (0) and Neck OBB (1)
            let cands = [
                (pen_y_top, Vec3::new(cur.x, c.y + he.y, cur.z), true),
                (pen_y_bot, Vec3::new(cur.x, c.y - he.y, cur.z), true),
                (pen_x_pos, Vec3::new(c.x + he.x, cur.y, cur.z), idx != 1),
                (pen_x_neg, Vec3::new(c.x - he.x, cur.y, cur.z), idx != 0),
            ];
            for (pen, cand, allowed) in cands {
                if allowed && pen + 0.012 < best_alt && pen < z_pref_pen * 0.70 {
                    best_alt = pen;
                    p_out = cand;
                }
            }
            cur = p_out;
        }
    }
    cur
}

#[inline]
fn seg_dist_v(p: Vec3, a: Vec3, b: Vec3) -> f32 {
    let ab = b - a;
    let l2 = ab.length_squared();
    let t = if l2 > 1e-10 { ((p - a).dot(ab) / l2).clamp(0.0, 1.0) } else { 0.0 };
    (p - (a + ab * t)).length()
}

#[inline]
fn seg_seg_closest_v(a0: Vec3, a1: Vec3, b0: Vec3, b1: Vec3) -> (Vec3, Vec3) {
    let d1 = a1 - a0;
    let d2 = b1 - b0;
    let r = a0 - b0;
    let a = d1.dot(d1);
    let e = d2.dot(d2);
    let f = d2.dot(r);
    let (s, t) = if a <= 1e-10 && e <= 1e-10 {
        (0.0_f32, 0.0_f32)
    } else if a <= 1e-10 {
        (0.0_f32, (f / e).clamp(0.0, 1.0))
    } else {
        let c = d1.dot(r);
        if e <= 1e-10 {
            ((-c / a).clamp(0.0, 1.0), 0.0_f32)
        } else {
            let b = d1.dot(d2);
            let denom = a * e - b * b;
            let mut s_v = if denom.abs() > 1e-10 {
                ((b * f - c * e) / denom).clamp(0.0, 1.0)
            } else {
                0.0_f32
            };
            let mut t_v = (b * s_v + f) / e;
            if t_v < 0.0 {
                t_v = 0.0;
                s_v = (-c / a).clamp(0.0, 1.0);
            } else if t_v > 1.0 {
                t_v = 1.0;
                s_v = ((b - c) / a).clamp(0.0, 1.0);
            }
            (s_v, t_v)
        }
    };
    (a0 + d1 * s, b0 + d2 * t)
}

#[inline]
fn skin_vertex_dqs(
    p: Vec3,
    n: Vec3,
    js: [u16; 4],
    ws: [f32; 4],
    mats: &[Mat4],
    root_m: Mat4,
    root_rot: Mat3,
) -> (Vec3, Vec3) {
    let mut q_sum = Quat::from_xyzw(0.0, 0.0, 0.0, 0.0);
    let mut dq_sum = Quat::from_xyzw(0.0, 0.0, 0.0, 0.0);
    let mut q_ref: Option<Quat> = None;
    let mut w_tot = 0.0_f32;

    for k in 0..4 {
        let w = ws[k];
        if w <= 1e-4 {
            continue;
        }
        let m = mats[js[k] as usize];
        let mut q = Quat::from_mat3(&Mat3::from_mat4(m)).normalize();
        if let Some(qr) = q_ref {
            if q.dot(qr) < 0.0 {
                q = -q;
            }
        } else {
            q_ref = Some(q);
        }
        let t = m.w_axis.truncate();
        let tq = Quat::from_xyzw(t.x, t.y, t.z, 0.0);
        let dq = (tq * q) * 0.5;
        q_sum = Quat::from_xyzw(
            q_sum.x + q.x * w,
            q_sum.y + q.y * w,
            q_sum.z + q.z * w,
            q_sum.w + q.w * w,
        );
        dq_sum = Quat::from_xyzw(
            dq_sum.x + dq.x * w,
            dq_sum.y + dq.y * w,
            dq_sum.z + dq.z * w,
            dq_sum.w + dq.w * w,
        );
        w_tot += w;
    }

    if w_tot < 0.001 || q_sum.length_squared() < 1e-10 {
        return (
            root_m.transform_point3(p),
            (root_rot * n).normalize_or(Vec3::Y),
        );
    }

    let inv_len = q_sum.length().recip();
    let q_fin = Quat::from_xyzw(
        q_sum.x * inv_len,
        q_sum.y * inv_len,
        q_sum.z * inv_len,
        q_sum.w * inv_len,
    );
    let dq_fin = Quat::from_xyzw(
        dq_sum.x * inv_len,
        dq_sum.y * inv_len,
        dq_sum.z * inv_len,
        dq_sum.w * inv_len,
    );
    let t_q = dq_fin * q_fin.conjugate();
    let t_fin = Vec3::new(t_q.x, t_q.y, t_q.z) * 2.0;
    (q_fin * p + t_fin, (q_fin * n).normalize_or(Vec3::Y))
}

fn recompute_prim_smooth_normals(prim: &mut SkinnedPrimitive) {
    let n_v = prim.dyn_verts.len();
    if n_v == 0 || prim.indices.len() < 3 {
        return;
    }
    let mut acc = vec![Vec3::ZERO; n_v];
    for tri in prim.indices.chunks_exact(3) {
        let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        if i0 >= n_v || i1 >= n_v || i2 >= n_v {
            continue;
        }
        let p0 = Vec3::from_array(prim.dyn_verts[i0].pos);
        let p1 = Vec3::from_array(prim.dyn_verts[i1].pos);
        let p2 = Vec3::from_array(prim.dyn_verts[i2].pos);
        let fn_v = (p1 - p0).cross(p2 - p0);
        acc[i0] += fn_v;
        acc[i1] += fn_v;
        acc[i2] += fn_v;
    }
    for i in 0..n_v {
        let l2 = acc[i].length_squared();
        if l2 > 1e-12 {
            prim.dyn_verts[i].normal = (acc[i] * l2.sqrt().recip()).to_array();
        }
    }
}

fn push_tapered_capsule_v(p: Vec3, a: Vec3, b: Vec3, ra: f32, rb: f32) -> Vec3 {
    let ab = b - a;
    let l2 = ab.length_squared();
    let t = if l2 > 1e-10 { ((p - a).dot(ab) / l2).clamp(0.0, 1.0) } else { 0.0 };
    let c = a + ab * t;
    let r = ra + (rb - ra) * t;
    let diff = p - c;
    let d2 = diff.length_squared();
    if d2 < r * r {
        let dir = if d2 > 1e-10 { diff / d2.sqrt() } else { Vec3::Y };
        return c + dir * r;
    }
    p
}

#[allow(dead_code)]
pub fn push_vertex_out_of_obb_smooth(
    p_k: Vec3,
    center: Vec3,
    half: Vec3,
    margin: f32,
    prefer_front_z: bool,
) -> Vec3 {
    let he = half + Vec3::splat(margin);
    let cushion = 0.020_f32;
    let he_soft = he + Vec3::splat(cushion);
    let d = p_k - center;
    if d.x.abs() >= he_soft.x || d.y.abs() >= he_soft.y || d.z.abs() >= he_soft.z {
        return p_k;
    }

    let pen_z_front = p_k.z - (center.z - he.z);
    let pen_z_back = (center.z + he.z) - p_k.z;
    let pen_y_top = (center.y + he.y) - p_k.y;
    let pen_y_bot = p_k.y - (center.y - he.y);
    let pen_x_pos = (center.x + he.x) - p_k.x;
    let pen_x_neg = p_k.x - (center.x - he.x);

    let (z_pref_pen, z_pref_val) = if prefer_front_z {
        (pen_z_front, center.z - he.z)
    } else {
        (pen_z_back, center.z + he.z)
    };

    let mut p_out = Vec3::new(p_k.x, p_k.y, z_pref_val);
    let mut best_alt = z_pref_pen;
    for (pen, cand) in [
        (pen_y_top, Vec3::new(p_k.x, center.y + he.y, p_k.z)),
        (pen_y_bot, Vec3::new(p_k.x, center.y - he.y, p_k.z)),
        (pen_x_pos, Vec3::new(center.x + he.x, p_k.y, p_k.z)),
        (pen_x_neg, Vec3::new(center.x - he.x, p_k.y, p_k.z)),
    ] {
        if pen + 0.015 < best_alt && pen < z_pref_pen * 0.65 {
            best_alt = pen;
            p_out = cand;
        }
    }

    let inside_hard = d.x.abs() < he.x && d.y.abs() < he.y && d.z.abs() < he.z;
    if inside_hard {
        return p_out;
    }
    let sx = ((he_soft.x - d.x.abs()) / cushion).clamp(0.0, 1.0);
    let sy = ((he_soft.y - d.y.abs()) / cushion).clamp(0.0, 1.0);
    let sz = ((he_soft.z - d.z.abs()) / cushion).clamp(0.0, 1.0);
    let t = sx.min(sy).min(sz);
    let blend = t * t * (3.0 - 2.0 * t);
    let dir = (p_out - p_k).normalize_or(Vec3::Z);
    p_k + dir * (0.006 * blend * blend)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keytar_obb_shield_pushes_penetrating_vertex_cleanly() {
        let center = Vec3::new(0.052, -0.007, -0.172);
        let half = Vec3::new(0.272, 0.114, 0.038);
        let inside = Vec3::new(0.05, 0.0, -0.16);
        let out_back = push_vertex_out_of_obb_smooth(inside, center, half, 0.012, false);
        assert!(out_back.z >= center.z + half.z + 0.012 - 1e-5, "Expected back exit: {:?}", out_back);
        let out_front = push_vertex_out_of_obb_smooth(inside, center, half, 0.012, true);
        assert!(out_front.z <= center.z - half.z - 0.012 + 1e-5, "Expected front exit: {:?}", out_front);
    }

    #[test]
    fn arm_arm_and_keytar_sling_helpers_work_cleanly() {
        // Verify push_tapered_capsule_v keeps sleeve vertices outside forearm radius
        let a = Vec3::new(-0.30, 1.30, 0.02);
        let b = Vec3::new(-0.50, 1.30, 0.02);
        let inside_arm = Vec3::new(-0.40, 1.31, 0.02);
        let pushed = push_tapered_capsule_v(inside_arm, a, b, 0.052, 0.048);
        assert!(seg_dist_v(pushed, a, b) >= 0.050 - 1e-4);
    }

    #[test]
    fn dqs_sleeve_skinning_preserves_elbow_radius_and_shell_offset() {
        let m0 = Mat4::IDENTITY;
        let m1 = Mat4::from_rotation_z(90.0_f32.to_radians());
        let mats = [m0, m1];
        let p = Vec3::new(0.0, 0.06, 0.0);
        let n = Vec3::Y;
        let (wp_dqs, _) = skin_vertex_dqs(p, n, [0, 1, 0, 0], [0.5, 0.5, 0.0, 0.0], &mats, Mat4::IDENTITY, Mat3::IDENTITY);
        // LBS at 90-deg bend pinches radius by cos(45) = 0.707; DQS preserves full 0.06 m radius
        assert!(wp_dqs.length() >= 0.0595, "DQS must preserve arm radius without candy-wrapper pinch, got {}", wp_dqs.length());

        let a = Vec3::new(-0.30, 1.30, 0.02);
        let b = Vec3::new(-0.50, 1.30, 0.02);
        let probe = Vec3::new(-0.40, 1.31, 0.02);
        let p_in = push_tapered_capsule_v(probe, a, b, 0.050, 0.048);
        let p_out = push_tapered_capsule_v(probe, a, b, 0.053, 0.051);
        assert!(seg_dist_v(p_out, a, b) - seg_dist_v(p_in, a, b) >= 0.0029);
    }

    #[test]
    fn loads_standard_gltf_glb_without_vrm_extension() {
        let glb_path = std::path::Path::new("../avatar-godot/assets/models/iroha_pbr.glb");
        let av = VrmAvatar::load(glb_path, None, None, KeytarMode::Front).expect("load standard glb");
        for req in ["Hips", "Head", "LeftUpperArm", "RightUpperArm"] {
            assert!(av.bone_idx.contains_key(req), "Missing humanoid bone {req}");
        }
        assert!(av.sleeve_sim.is_some(), "Expected XPBD sleeve_sim on iroha_pbr.glb");
        assert!(av.skirt_sim.is_some(), "Expected XPBD skirt_sim on iroha_pbr.glb");
        assert!(av.blend_map.contains_key("blink"), "Expected blink blendshape on iroha_pbr.glb");
    }

    #[test]
    fn keytar_stand_mode_separates_prop_and_transitions_smoothly() {
        let glb_path = std::path::Path::new("../avatar-godot/assets/models/iroha_pbr.glb");
        let kt_path = std::path::Path::new("../avatar-godot/assets/models/iroha_keytar_forma.glb");
        let mut av = VrmAvatar::load(glb_path, Some(kt_path), None, KeytarMode::Stand).expect("load glb");
        av.apply_natural_pose(0.0, false, 0.0, 0.0);
        av.update_global_poses();
        assert!(!av.is_keytar_worn_active());
        assert!(av.keytar_tilted_frame_skel().is_none(), "Stand mode should have zero body OBB interference");
        let m_stand = av.get_keytar_display_world_mat(Mat4::IDENTITY);
        assert!(m_stand.w_axis.x.abs() > 0.40, "Stand keytar should sit beside character, got {:?}", m_stand.w_axis);

        av.set_keytar_mode(KeytarMode::Front);
        for _ in 0..60 {
            av.step_keytar_strap_physics_with_params(1.0 / 60.0, 9.81, 3.4);
        }
        assert!(av.keytar_pickup_t > 0.98 && av.is_keytar_worn_active());
    }

    #[test]
    fn clamp_arm_limits_and_post_solve_smoother_prevent_twitching() {
        // Test elbow hyperextension clamp + twist clamp + angular rate cap on a minimal avatar
        let vrm_path = std::path::Path::new("../avatar-godot/assets/models/iroha_softcloth.vrm");
        let mut av = VrmAvatar::load(vrm_path, None, None, KeytarMode::Front).expect("load vrm");
        let ru = av.bone_idx["RightUpperArm"];
        let rl = av.bone_idx["RightLowerArm"];

        // Inject extreme 100-deg shoulder twist + 45-deg backward elbow hyperextension
        av.node_r[ru] = av.node_rest_r[ru] * Quat::from_rotation_x(100.0_f32.to_radians());
        av.node_r[rl] = av.node_rest_r[rl] * Quat::from_rotation_y(-45.0_f32.to_radians());
        av.clamp_arm_anatomical_limits();

        let rel_u = (av.node_rest_r[ru].inverse() * av.node_r[ru]).normalize();
        let twist_deg = (2.0 * rel_u.x.atan2(rel_u.w)).abs().to_degrees();
        assert!(twist_deg <= 56.0, "Shoulder twist should clamp <= 55 deg, got {twist_deg}");

        let rel_l = (av.node_rest_r[rl].inverse() * av.node_r[rl]).normalize();
        let (ey, _, _) = rel_l.to_euler(glam::EulerRot::YXZ);
        assert!(ey >= -5.5_f32.to_radians(), "Right elbow hyperextension should clamp >= -5 deg, got {}", ey.to_degrees());

        // Test post-solve smoother caps a 90-deg jump at 60 FPS to <= 4.5 deg/frame
        av.reset_arm_smoother();
        av.smooth_arm_post_solve(1.0 / 60.0);
        let prev = av.node_r[ru];
        av.node_r[ru] = prev * Quat::from_rotation_z(90.0_f32.to_radians());
        av.smooth_arm_post_solve(1.0 / 60.0);
        let step_deg = prev.angle_between(av.node_r[ru]).to_degrees();
        assert!(step_deg <= 2.3, "Post-solve step should cap <= 2.3 deg/f, got {step_deg}");
    }

    #[test]
    fn arm_arm_continuous_capsule_prevents_hand_and_finger_clipping() {
        let vrm_path = std::path::Path::new("../avatar-godot/assets/models/iroha_softcloth.vrm");
        let mut av = VrmAvatar::load(vrm_path, None, None, KeytarMode::Front).expect("load vrm");
        av.apply_natural_pose(0.0, false, 0.0, 0.0);
        av.update_global_poses();
        // Force both hands to collide across chest midline
        let lh = av.bone_idx["LeftHand"];
        let rh = av.bone_idx["RightHand"];
        let l_ha = av.global_pose[lh].w_axis.truncate();
        let r_ha = av.global_pose[rh].w_axis.truncate();
        let mid = 0.5 * (l_ha + r_ha) + Vec3::new(0.0, 0.05, -0.20);
        av.solve_two_bone_arm_ik("Left", mid, Vec3::new(-0.4, -0.7, 0.5).normalize(), 1.0);
        av.solve_two_bone_arm_ik("Right", mid, Vec3::new(0.4, -0.7, 0.5).normalize(), 1.0);
        av.resolve_arm_keytar_collisions();
        av.smooth_arm_post_solve(1.0 / 60.0);
        let pen = av.measure_self_collision_metrics()[0];
        assert!(pen <= 0.001, "Continuous 4-pair capsule arm_arm should be <= 0.001 m, got {pen}");
    }

    #[test]
    fn dynamic_strap_connects_live_pins_across_sling() {
        let vrm_path = std::path::Path::new("../avatar-godot/assets/models/iroha_softcloth.vrm");
        let mut av = VrmAvatar::load(vrm_path, None, None, KeytarMode::Front).expect("load vrm");
        av.apply_natural_pose(0.0, false, 0.0, 0.0);
        av.update_global_poses();
        let sp_inv = av.get_keytar_spine_frame().inverse();
        for t_val in [0.0_f32, 0.5, 1.0] {
            av.keytar_sling_t = t_val;
            let kt_loc = sp_inv * av.get_keytar_current_frame_skel();
            let pin_l = kt_loc.transform_point3(Vec3::new(-0.220, 0.040, -0.148));
            let pin_r = kt_loc.transform_point3(Vec3::new(0.250, -0.050, -0.145));
            let p0 = av.sample_dynamic_strap_point_sp(0.0);
            let p1 = av.sample_dynamic_strap_point_sp(1.0);
            assert!((p0 - pin_l).length() < 1e-4, "Strap start must match pin_l at t={t_val}");
            assert!((p1 - pin_r).length() < 1e-4, "Strap end must match pin_r at t={t_val}");
            for k in 4..=32 {
                let pm = av.sample_dynamic_strap_point_sp((k as f32) / 36.0);
                if pm.y >= -0.12 && pm.y <= 0.27 {
                    let r_xz = Vec2::new(pm.x, pm.z + 0.015).length();
                    assert!(r_xz >= 0.130, "Strap clipped torso at t={t_val} k={k}: r_xz={r_xz}");
                }
            }
        }
    }

    #[test]
    fn causal_strap_physics_requires_hand_pull_to_move_keytar() {
        let vrm_path = std::path::Path::new("../avatar-godot/assets/models/iroha_softcloth.vrm");
        let mut av = VrmAvatar::load(vrm_path, None, None, KeytarMode::Front).expect("load vrm");
        let dt = 1.0 / 60.0_f32;
        av.apply_natural_pose(0.0, false, 0.0, 0.0);
        av.update_global_poses();

        // 1. Negative control: un-gripped idle pose MUST NOT move the keytar off Front (s == 0.0)
        for f in 0..90 {
            av.apply_natural_pose(f as f32 * dt, false, 0.0, 0.0);
            av.update_global_poses();
            av.step_keytar_strap_physics(dt);
        }
        assert!(av.strap_phys.s < 0.01, "Keytar moved by itself without hand pull: s={}", av.strap_phys.s);

        // 2. Forward causal test: move hands along high-right front strap UP -> hauls keytar to Back (s >= 0.90) with zero keytar clipping
        let sp_frame = av.get_keytar_spine_frame();
        for f in 0..290 {
            let p = ((f as f32) / 140.0).clamp(0.0, 1.0);
            let tgt_l_sp = Vec3::new(-0.125 + 0.080 * p, 0.185 + 0.040 * p, -0.220 + 0.052 * p);
            let tgt_r_sp = Vec3::new(0.175 - 0.075 * p, 0.215 + 0.080 * p, -0.155 + 0.015 * p);
            av.apply_natural_pose(0.0, false, 0.0, 0.0);
            av.update_global_poses();
            av.solve_two_bone_arm_ik("Left", sp_frame.transform_point3(tgt_l_sp), Vec3::new(-0.5, -0.7, 0.5).normalize(), 1.0);
            av.solve_two_bone_arm_ik("Right", sp_frame.transform_point3(tgt_r_sp), Vec3::new(0.5, -0.7, 0.5).normalize(), 1.0);
            av.resolve_arm_keytar_post_smooth();
            av.step_keytar_strap_physics(dt);
            av.resolve_arm_keytar_post_smooth();
            assert!(av.measure_arm_keytar_bone_penetration() <= 0.0005, "Keytar clipped hand at f={f}");
        }
        assert!(av.strap_phys.s >= 0.90, "Hand pull UP-RIGHT should haul keytar to Back, got s={}", av.strap_phys.s);

        // 3. Reverse causal test: move hands along front strap DOWN -> hauls keytar back to Front (s <= 0.10)
        for f in 0..210 {
            let p = ((f as f32) / 140.0).clamp(0.0, 1.0);
            let tgt_l_sp = Vec3::new(-0.045 - 0.085 * p, 0.225 - 0.045 * p, -0.168 - 0.057 * p);
            let tgt_r_sp = Vec3::new(0.100 + 0.080 * p, 0.295 - 0.085 * p, -0.140 - 0.025 * p);
            av.apply_natural_pose(0.0, false, 0.0, 0.0);
            av.update_global_poses();
            av.solve_two_bone_arm_ik("Left", sp_frame.transform_point3(tgt_l_sp), Vec3::new(-0.5, -0.7, 0.5).normalize(), 1.0);
            av.solve_two_bone_arm_ik("Right", sp_frame.transform_point3(tgt_r_sp), Vec3::new(0.5, -0.7, 0.5).normalize(), 1.0);
            av.resolve_arm_keytar_post_smooth();
            av.step_keytar_strap_physics(dt);
            av.resolve_arm_keytar_post_smooth();
            assert!(av.measure_arm_keytar_bone_penetration() <= 0.0005, "Keytar clipped hand on return at f={f}");
        }
        assert!(av.strap_phys.s <= 0.10, "Hand pull DOWN-LEFT should haul keytar to Front, got s={}", av.strap_phys.s);
    }

    #[test]
    fn keytar_sling_sweeps_around_character_left_side() {
        let vrm_path = std::path::Path::new("../avatar-godot/assets/models/iroha_softcloth.vrm");
        let kt_path = std::path::Path::new("../avatar-godot/assets/models/iroha_keytar_forma.glb");
        let mut av = VrmAvatar::load(vrm_path, Some(kt_path), None, KeytarMode::Front).expect("load vrm");
        av.apply_natural_pose(0.0, false, 0.0, 0.0);
        av.update_global_poses();
        let sp_inv = av.get_keytar_spine_frame().inverse();

        let center_at = |av: &mut VrmAvatar, t_val: f32| -> Vec3 {
            av.keytar_sling_t = t_val;
            let kt_loc = sp_inv * av.keytar_tilted_frame_skel().expect("kt frame");
            let c0 = Vec3::from_slice(&av.keytar_obb_defs()[0].0.to_array());
            kt_loc.transform_point3(c0)
        };

        let c_front = center_at(&mut av, 0.0);
        let c_mid = center_at(&mut av, 0.5);
        let c_back = center_at(&mut av, 1.0);
        assert!(c_front.z < -0.10, "Front keytar must be in front (-Z), got {c_front:?}");
        assert!(c_mid.x < -0.25, "Mid-sling keytar must sweep around character LEFT (-X), got {c_mid:?}");
        assert!(c_back.z > 0.10, "Back keytar must be behind back (+Z), got {c_back:?}");
    }

    #[test]
    fn obs_telemetry_extracts_valid_tactile_and_unit_quats() {
        let vrm_path = std::path::Path::new("../avatar-godot/assets/models/iroha_softcloth.vrm");
        let mut av = VrmAvatar::load(vrm_path, None, None, KeytarMode::Front).expect("load vrm");
        av.apply_natural_pose(0.0, false, 0.0, 0.0);
        av.update_global_poses();
        let tac = av.extract_tactile_obs_16();
        assert!(tac.iter().all(|v| v.is_finite()), "tactile contains non-finite value");
        assert!(tac[6] > 0.0 && tac[7] > 0.0);
        assert!(tac[8] > 0.0 && tac[9] > 0.0);
        let quats = av.extract_vrm_bone_quats_22();
        for i in 0..22 {
            let off = i * 4;
            let n = (quats[off].powi(2) + quats[off + 1].powi(2) + quats[off + 2].powi(2) + quats[off + 3].powi(2)).sqrt();
            assert!((n - 1.0).abs() < 1e-4, "bone {i} quat norm={n}");
        }
    }

    #[test]
    fn gpu_skinning_matches_cpu_world_vertices() {
        let vrm_path = std::path::Path::new("../avatar-godot/assets/models/iroha_softcloth.vrm");
        let mut av = VrmAvatar::load(vrm_path, None, None, KeytarMode::Hidden).expect("load vrm");
        av.root_yaw = std::f32::consts::PI;
        av.apply_natural_pose(0.42, true, 0.12, -0.05);
        av.set_blink(0.5);
        av.set_mouth_vowels(0.6, 0.0, 0.2, 0.0, 0.0);
        av.update_global_poses();
        av.step_cloth_with_substeps(1.0 / 60.0, false, Some(4));

        // 1) Desktop GPU path
        av.evaluate_desktop_frame();
        let gpu_positions: Vec<Vec<Vec3>> = av
            .primitives
            .iter()
            .map(|p| {
                p.gpu_verts
                    .iter()
                    .step_by(31)
                    .map(|gv| {
                        let mut m = Mat4::ZERO;
                        for k in 0..4 {
                            let w = gv.weights[k];
                            if w > 0.0 {
                                m += Mat4::from_cols_array_2d(&av.gpu_skin_mats[gv.joints[k] as usize]) * w;
                            }
                        }
                        m.transform_point3(Vec3::from_array(gv.pos))
                    })
                    .collect()
            })
            .collect();

        // 2) Reference CPU world vertices path
        av.evaluate_world_vertices();
        for (pid, prim) in av.primitives.iter().enumerate() {
            if !prim.visible {
                continue;
            }
            for (si, dv) in prim.dyn_verts.iter().step_by(31).enumerate() {
                let cpu_p = Vec3::from_array(dv.pos);
                let gpu_p = gpu_positions[pid][si];
                let err = cpu_p.distance(gpu_p);
                assert!(err < 1e-4, "prim {} ({}) sample {} mismatch err={}", pid, prim.mesh_name, si, err);
            }
        }
    }

    #[test]
    fn strap_pinch_deforms_toward_gripping_fingers_and_keeps_pins_fixed() {
        let vrm_path = std::path::Path::new("../avatar-godot/assets/models/iroha_softcloth.vrm");
        let kt_path = std::path::Path::new("../avatar-godot/assets/models/iroha_keytar_forma.glb");
        let mut av = VrmAvatar::load(vrm_path, Some(kt_path), None, KeytarMode::Front).expect("load vrm");
        av.apply_natural_pose(0.0, false, 0.0, 0.0);
        av.update_global_poses();

        let base_mid = av.sample_base_strap_point_sp(0.72);
        let base_p0 = av.sample_base_strap_point_sp(0.0);
        let base_p1 = av.sample_base_strap_point_sp(1.0);

        av.strap_phys.r_grip = 0.9;
        av.strap_phys.r_grip_f = 0.72;
        av.strap_phys.r_pinch_sp = base_mid + Vec3::new(0.0, 0.0, -0.05);

        let def_mid = av.sample_dynamic_strap_point_sp(0.72);
        let def_p0 = av.sample_dynamic_strap_point_sp(0.0);
        let def_p1 = av.sample_dynamic_strap_point_sp(1.0);

        assert!(base_mid.distance(def_mid) >= 0.035, "strap did not pinch toward fingers: disp={}", base_mid.distance(def_mid));
        assert!(base_p0.distance(def_p0) < 1e-4, "pin 0 moved");
        assert!(base_p1.distance(def_p1) < 1e-4, "pin 1 moved");
    }

    #[test]
    fn test_sleeve_settles_without_jitter_at_idle() {
        let glb_path = std::path::Path::new("../avatar-godot/assets/models/iroha_pbr.glb");
        let mut av = VrmAvatar::load(glb_path, None, None, KeytarMode::Stand).expect("load glb");
        av.apply_natural_pose(0.0, false, 0.0, 0.0);
        av.update_global_poses();
        av.step_cloth_with_substeps(1.0 / 15.0, true, Some(4));

        let mut prev_rpos = av.sleeve_sim.as_ref().unwrap().render_pos.clone();
        let mut max_frame_jitter = 0.0_f32;
        let mut worst_p = 0usize;
        for f in 0..90 {
            av.apply_natural_pose(0.0, false, 0.0, 0.0);
            av.update_global_poses();
            av.step_cloth_with_substeps(1.0 / 15.0, false, Some(4));
            let cur_rpos = &av.sleeve_sim.as_ref().unwrap().render_pos;
            if f >= 60 {
                for (pi, (a, b)) in prev_rpos.iter().zip(cur_rpos.iter()).enumerate() {
                    let d = a.distance(*b);
                    if d > max_frame_jitter {
                        max_frame_jitter = d;
                        worst_p = pi;
                    }
                }
            }
            prev_rpos.copy_from_slice(cur_rpos);
        }
        let sim_ref = av.sleeve_sim.as_ref().unwrap();
        assert!(
            max_frame_jitter < 0.0012,
            "Sleeve jittered at static idle: max_frame_jitter={max_frame_jitter:.5} m (worst_p={worst_p}, rest={:?}, pin={:.3})",
            sim_ref.rest_pos[worst_p],
            sim_ref.pin[worst_p]
        );
    }

    #[test]
    fn test_hand_compresses_wide_sleeve_without_pushing_hand_away() {
        let glb_path = std::path::Path::new("../avatar-godot/assets/models/iroha_pbr.glb");
        let mut av = VrmAvatar::load(glb_path, None, None, KeytarMode::Stand).expect("load glb");
        av.apply_natural_pose(0.0, false, 0.0, 0.0);
        av.update_global_poses();
        av.step_cloth_with_substeps(1.0 / 30.0, true, Some(4));
        for _ in 0..30 {
            av.apply_natural_pose(0.0, false, 0.0, 0.0);
            av.update_global_poses();
            av.step_cloth_with_substeps(1.0 / 30.0, false, Some(4));
        }

        // Lift left arm forward (-Z) so wide sleeve hangs cleanly in front of torso, then snapshot
        av.set_skel_rot("LeftShoulder", Quat::from_rotation_z(7.0_f32.to_radians()));
        av.set_skel_rot(
            "LeftUpperArm",
            Quat::from_euler(glam::EulerRot::YXZ, -62.0_f32.to_radians(), 8.0_f32.to_radians(), 22.0_f32.to_radians()),
        );
        av.set_skel_rot(
            "LeftLowerArm",
            Quat::from_euler(glam::EulerRot::YXZ, -26.0_f32.to_radians(), 0.0, 0.0),
        );
        av.update_global_poses();
        for _ in 0..30 {
            av.step_cloth_with_substeps(1.0 / 30.0, false, Some(4));
        }

        let sim_before = av.sleeve_sim.as_ref().unwrap().pos.clone();
        let ll = av.bone_idx["LeftLowerArm"];
        let lh = av.bone_idx["LeftHand"];
        let l_el = av.global_pose[ll].w_axis.truncate();
        let l_ha = av.global_pose[lh].w_axis.truncate();

        let sim = av.sleeve_sim.as_ref().unwrap();
        let mut target_pt = Vec3::ZERO;
        let mut best_bone_d = 0.085_f32;
        let mut found = false;
        for (p, &pt) in sim.pos.iter().enumerate() {
            if sim.arm_side[p] == -1
                && sim.pin[p] < 0.25
                && pt.z < -0.20
                && pt.y < l_ha.y - 0.05
                && pt.x > -0.08
            {
                let bd = seg_dist_v(pt, l_el, l_ha);
                if bd > best_bone_d {
                    best_bone_d = bd;
                    target_pt = pt + Vec3::new(-0.015, 0.0, 0.0);
                    found = true;
                }
            }
        }
        assert!(found, "Expected free hanging left wide-sleeve pouch particle below left arm (l_el={l_el:?}, l_ha={l_ha:?})");

        // Pre-align right arm forward, move right hand directly into left wide sleeve pouch
        av.set_skel_rot(
            "RightUpperArm",
            Quat::from_euler(glam::EulerRot::YXZ, 55.0_f32.to_radians(), 8.0_f32.to_radians(), -38.0_f32.to_radians()),
        );
        av.set_skel_rot(
            "RightLowerArm",
            Quat::from_euler(glam::EulerRot::YXZ, 50.0_f32.to_radians(), 0.0, 0.0),
        );
        av.update_global_poses();
        av.solve_two_bone_arm_ik("Right", target_pt, Vec3::new(0.7, -0.4, -0.3).normalize(), 1.0);
        av.clamp_arm_anatomical_limits();
        av.update_global_poses();
        let rh = av.bone_idx["RightHand"];
        let r_ha_before = av.global_pose[rh].w_axis.truncate();
        assert!(
            r_ha_before.distance(target_pt) < 0.06,
            "Right hand failed to reach left sleeve pouch before collision check: dist={:.4} m",
            r_ha_before.distance(target_pt)
        );
        av.resolve_arm_keytar_collisions();
        av.update_global_poses();
        let r_ha_after = av.global_pose[rh].w_axis.truncate();
        let hand_push = r_ha_before.distance(r_ha_after);
        assert!(
            hand_push < 0.015,
            "Hand was pushed away by sleeve forcefield: hand_push={hand_push:.4} m (l_el={l_el:?}, l_ha={l_ha:?}, target_pt={target_pt:?}, r_ha_before={r_ha_before:?}, r_ha_after={r_ha_after:?})"
        );

        for _ in 0..15 {
            av.step_cloth_with_substeps(1.0 / 30.0, false, Some(4));
        }
        let sim_after = &av.sleeve_sim.as_ref().unwrap().pos;
        let mut max_indent = 0.0_f32;
        for (p, (a, b)) in sim_before.iter().zip(sim_after.iter()).enumerate() {
            if sim_after.len() > p && a.distance(r_ha_after) < 0.14 {
                max_indent = max_indent.max(a.distance(*b));
            }
        }
        assert!(max_indent >= 0.015, "Wide sleeve did not compress/indent around hand: max_indent={max_indent:.4} m");
    }

    #[test]
    fn test_chin_rest_thinking_pose_arms_do_not_lock_or_clip() {
        let glb_path = std::path::Path::new("../avatar-godot/assets/models/iroha_pbr.glb");
        let mut av = VrmAvatar::load(glb_path, None, None, KeytarMode::Stand).expect("load glb");
        av.apply_natural_pose(0.0, false, 0.0, 0.0);
        av.update_global_poses();
        av.reset_arm_smoother();
        av.smooth_arm_post_solve(1.0 / 30.0);

        let targets = [
            ("LeftShoulder", Quat::from_xyzw(-0.010, -0.161, 0.085, 0.983).normalize()),
            ("LeftUpperArm", Quat::from_xyzw(0.067, -0.380, 0.568, 0.726).normalize()),
            ("LeftLowerArm", Quat::from_xyzw(0.011, -0.933, -0.006, 0.359).normalize()),
            ("LeftHand", Quat::from_xyzw(-0.253, -0.183, -0.438, 0.843).normalize()),
            ("RightShoulder", Quat::from_xyzw(-0.055, 0.019, -0.122, 0.991).normalize()),
            ("RightUpperArm", Quat::from_xyzw(-0.344, 0.714, -0.252, 0.555).normalize()),
            ("RightLowerArm", Quat::from_xyzw(0.027, 0.575, 0.014, 0.818).normalize()),
            ("RightHand", Quat::from_xyzw(-0.256, 0.130, -0.416, 0.863).normalize()),
        ];

        let dt = 1.0 / 30.0;
        for f in 1..=60 {
            let alpha = (f as f32 / 25.0).clamp(0.0, 1.0);
            av.apply_natural_pose(0.0, false, 0.0, 0.0);
            for &(bname, q_tgt) in &targets {
                if let Some(&idx) = av.bone_idx.get(bname) {
                    let q_base = (av.node_rest_r[idx].inverse() * av.node_r[idx]).normalize();
                    let mut q_t = q_tgt;
                    if q_base.dot(q_t) < 0.0 {
                        q_t = -q_t;
                    }
                    av.set_skel_rot(bname, q_base.slerp(q_t, alpha).normalize());
                }
            }
            av.update_global_poses();
            av.resolve_arm_keytar_collisions();
            av.smooth_arm_post_solve(dt);
        }

        let arm_pen = av.measure_self_collision_metrics()[0];
        assert!(arm_pen <= 0.003, "Forearm/hand self-collision too high: {arm_pen:.4} m");

        let l_sh = av.global_pose[av.bone_idx["LeftUpperArm"]].w_axis.truncate();
        let l_el = av.global_pose[av.bone_idx["LeftLowerArm"]].w_axis.truncate();
        let l_ha = av.global_pose[av.bone_idx["LeftHand"]].w_axis.truncate();
        let r_el = av.global_pose[av.bone_idx["RightLowerArm"]].w_axis.truncate();
        let r_ha = av.global_pose[av.bone_idx["RightHand"]].w_axis.truncate();
        let hd = av.global_pose[av.bone_idx["Head"]].w_axis.truncate();

        let (p_lu, p_rl) = seg_seg_closest_v(l_sh.lerp(l_el, 0.25), l_el, r_el, r_ha);
        let d_lu_rl = p_lu.distance(p_rl);
        assert!(d_lu_rl >= 0.050, "LeftUpperArm vs RightLowerArm hooked/clipped: d={d_lu_rl:.4} m");

        let d_chin = l_ha.distance(hd);
        assert!(d_chin < 0.24, "Left hand failed to reach near chin: d={d_chin:.4} m");
    }
}
