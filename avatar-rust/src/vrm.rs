use anyhow::{Context, Result};
use glam::{Mat3, Mat4, Quat, Vec2, Vec3, Vec4};
use serde::Deserialize;
use std::collections::{HashMap, HashSet};
use std::path::Path;

use crate::cloth::{ClothSim, ClothZone, FrameColliders, Vertex};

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
}

#[derive(Clone, Debug)]
pub struct MorphTargetData {
    pub pos_deltas: Vec<Vec3>,
    pub norm_deltas: Vec<Vec3>,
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
    /// None = rigid/skinned; Some((is_sleeves, surf_idx)) = driven directly by ClothSim
    pub cloth_binding: Option<(ClothZone, usize)>,
    pub skin_idx: Option<usize>,
    pub fixed_node: Option<usize>,
    pub visible: bool,
    pub dyn_verts: Vec<Vertex>,
}

#[derive(Clone, Debug)]
pub struct PropPrimitive {
    pub material_idx: usize,
    pub local_xform: Mat4,
    pub rest_pos: Vec<Vec3>,
    pub rest_norm: Vec<Vec3>,
    pub indices: Vec<u32>,
    pub dyn_verts: Vec<Vertex>,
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
    Front,
    Back,
    Hidden,
}

impl KeytarMode {
    pub fn from_str(s: &str) -> Self {
        match s.trim().to_lowercase().as_str() {
            "back" => Self::Back,
            "hidden" => Self::Hidden,
            _ => Self::Front,
        }
    }
    #[allow(dead_code)]
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Front => "front",
            Self::Back => "back",
            Self::Hidden => "hidden",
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
    pub using_forma_keytar: bool,
    pub keytar_snug_z: f32,
}

fn normalize_human_bone_name(vrm_name: &str) -> String {
    let mut chars = vrm_name.chars();
    match chars.next() {
        Some(c) => c.to_uppercase().collect::<String>() + chars.as_str(),
        None => String::new(),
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

        // Parse VRM extension JSON + mesh targetNames directly from GLB JSON chunk, then drop raw_bytes
        let (vrm_json, mesh_target_names): (serde_json::Value, Vec<Vec<String>>) = {
            let raw_bytes = std::fs::read(vrm_path).with_context(|| format!("Failed to read {:?}", vrm_path))?;
            if raw_bytes.len() >= 20 && &raw_bytes[0..4] == b"glTF" {
                let jlen = u32::from_le_bytes([raw_bytes[12], raw_bytes[13], raw_bytes[14], raw_bytes[15]]) as usize;
                let end = (20 + jlen).min(raw_bytes.len());
                let root_json: serde_json::Value = serde_json::from_slice(&raw_bytes[20..end])?;
                let vrm = root_json
                    .get("extensions")
                    .and_then(|e| e.get("VRM"))
                    .cloned()
                    .unwrap_or(serde_json::Value::Null);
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
                (vrm, tnames)
            } else {
                (serde_json::Value::Null, Vec::new())
            }
        };
        let secondary_anim_json = vrm_json
            .get("secondaryAnimation")
            .cloned()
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
                    bone_idx.insert(normalize_human_bone_name(bname), nidx as usize);
                }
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

                primitives.push(SkinnedPrimitive {
                    mesh_name: mname.clone(),
                    material_idx: prim.material().index().unwrap_or(0),
                    rest_pos,
                    rest_norm,
                    joints,
                    weights,
                    indices,
                    morph_targets,
                    cloth_binding,
                    skin_idx,
                    fixed_node: if skin_idx.is_none() { Some(node_idx) } else { None },
                    visible: !(is_legacy_keytar && has_forma_kt),
                    dyn_verts,
                });
            }
        }

        // BlendShapes
        let mut blend_map: HashMap<String, Vec<(usize, usize, f32)>> = HashMap::new();
        if let Some(groups) = vrm_json
            .get("blendShapeMaster")
            .and_then(|b| b.get("blendShapeGroups"))
            .and_then(|g| g.as_array())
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
            using_forma_keytar: has_forma_kt,
            keytar_snug_z: 0.032,
        };

        avatar.update_global_poses();
        avatar.global_rest.copy_from_slice(&avatar.global_pose);

        if let (Some(&lf), Some(&rf)) = (avatar.bone_idx.get("LeftFoot"), avatar.bone_idx.get("RightFoot")) {
            avatar.rest_foot_y = avatar.global_rest[lf].w_axis.y.min(avatar.global_rest[rf].w_axis.y);
        }
        if let (Some(&lt), Some(&rt)) = (avatar.bone_idx.get("LeftToes"), avatar.bone_idx.get("RightToes")) {
            avatar.rest_toe_y = avatar.global_rest[lt].w_axis.y.min(avatar.global_rest[rt].w_axis.y);
        }

        avatar.init_cloth_zone(ClothZone::Sleeves, &sleeve_prim_indices);
        avatar.init_cloth_zone(ClothZone::Skirt, &skirt_prim_indices);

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
            materials.push(MaterialDef {
                name: gltf_mat.name().unwrap_or("pbr").to_string(),
                base_color: base_fac,
                shade_color: base_fac * 0.7,
                rim_color: Vec4::ZERO,
                emissive_color: Vec4::new(em[0], em[1], em[2], 1.0),
                shade_shift: 0.0,
                shade_toony: 0.8,
                rim_power: 4.0,
                cutoff: 0.5,
                is_pbr: true,
                metallic: pbr.metallic_factor(),
                roughness: pbr.roughness_factor(),
                alpha_mode: match gltf_mat.alpha_mode() {
                    gltf::material::AlphaMode::Opaque => 0,
                    gltf::material::AlphaMode::Mask => 1,
                    gltf::material::AlphaMode::Blend => 2,
                },
                main_tex: pbr.base_color_texture().and_then(|t| tex_to_img.get(t.texture().index()).copied()),
                shade_tex: None,
            });
        }

        let mut props = Vec::new();
        for node in doc.nodes() {
            let Some(mesh) = node.mesh() else { continue };
            let local_xform = Mat4::from_cols_array_2d(&node.transform().matrix());
            let is_strap = node.name().unwrap_or("").to_lowercase().contains("strap")
                || mesh.name().unwrap_or("").to_lowercase().contains("strap");
            for prim in mesh.primitives() {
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

        let cell_sz = if zone == ClothZone::Sleeves { 0.0065_f32 } else { 0.0040_f32 };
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
                    for dx in -2..=2 {
                        for dy in -2..=2 {
                            for dz in -2..=2 {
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
                if ax < 0.145 {
                    pin_val = 1.0;
                    tether_val = 0.01;
                } else if ax < 0.200 {
                    if dy > -0.020 && dz < 0.065 {
                        let t = ((0.200 - ax) / 0.055).clamp(0.0, 1.0);
                        pin_val = 0.65 + 0.35 * (t * t * (3.0 - 2.0 * t));
                        tether_val = 0.045 - 0.035 * t;
                    } else {
                        pin_val = 0.0;
                        tether_val = 0.28;
                    }
                } else {
                    let ty = ((dy + 0.005) / 0.055).clamp(0.0, 1.0);
                    let tz = ((0.075 - dz) / 0.065).clamp(0.0, 1.0);
                    let top_w = if dy > -0.005 && dz < 0.075 && rad < 0.115 { ty * tz } else { 0.0 };
                    if top_w > 0.02 {
                        pin_val = (0.78 * top_w).clamp(0.0, 0.78);
                        tether_val = 0.030 + (0.30 - 0.030) * (1.0 - top_w);
                    } else {
                        let bell_t = ((ax - 0.200) / 0.34).clamp(0.0, 1.0);
                        pin_val = 0.0;
                        tether_val = 0.36 + (0.50 - 0.36) * bell_t;
                    }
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

    fn set_skel_rot(&mut self, bname: &str, q_vrm: Quat) {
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

    fn get_keytar_spine_frame(&self) -> Mat4 {
        let Some(&sp_idx) = self.bone_idx.get("Spine") else {
            return Mat4::IDENTITY;
        };
        let sp_pose = self.global_pose[sp_idx];
        let sp_rest_b = Mat3::from_mat4(self.global_rest[sp_idx]);
        let kb = Mat3::from_mat4(sp_pose) * sp_rest_b.transpose();
        Mat4::from_translation(sp_pose.w_axis.truncate()) * Mat4::from_mat3(kb)
    }

    fn push_point_out_of_keytar_obb(
        p_sp: Vec3,
        sh_sp: Vec3,
        max_reach: f32,
        side: &str,
        radius: f32,
        center_k: Vec3,
        half_k: Vec3,
        is_neck: bool,
    ) -> (bool, Vec3, f32) {
        let r_tilt = Mat3::from_rotation_z(-11.0_f32.to_radians());
        let p_k = r_tilt.transpose() * p_sp;
        let he = half_k + Vec3::splat(radius);
        let d = p_k - center_k;
        if d.x.abs() >= he.x || d.y.abs() >= he.y || d.z.abs() >= he.z {
            return (false, p_sp, 0.0);
        }

        let mut best_cost = 1e9_f32;
        let mut best_k = p_k;
        let mut best_pen = 0.0_f32;
        let reach_lim = max_reach * 0.985;

        if p_k.z > (center_k.z + he.z * 0.35) && p_k.x.abs() > 0.135 {
            let p_back = Vec3::new(p_k.x, p_k.y, center_k.z + he.z);
            let pen_back = (center_k.z + he.z) - p_k.z;
            if pen_back < best_cost {
                best_cost = pen_back;
                best_k = p_back;
                best_pen = pen_back;
            }
        }

        let p_front = Vec3::new(p_k.x, p_k.y, center_k.z - he.z);
        if (r_tilt * p_front - sh_sp).length() <= reach_lim {
            let pen_front = p_k.z - (center_k.z - he.z);
            let cost_front = pen_front * 0.85;
            if cost_front < best_cost {
                best_cost = cost_front;
                best_k = p_front;
                best_pen = pen_front;
            }
        }

        let p_up = Vec3::new(p_k.x, center_k.y + he.y, p_k.z);
        let pen_up = (center_k.y + he.y) - p_k.y;
        if (r_tilt * p_up - sh_sp).length() <= reach_lim && pen_up < best_cost {
            best_cost = pen_up;
            best_k = p_up;
            best_pen = pen_up;
        }

        if p_k.y < center_k.y - 0.03 {
            let p_down = Vec3::new(p_k.x, center_k.y - he.y, p_k.z);
            if (r_tilt * p_down - sh_sp).length() <= reach_lim {
                let pen_down = p_k.y - (center_k.y - he.y);
                let cost_down = pen_down * 1.05;
                if cost_down < best_cost {
                    best_cost = cost_down;
                    best_k = p_down;
                    best_pen = pen_down;
                }
            }
        }

        if !is_neck && side == "Right" && p_k.x > 0.10 {
            let p_side = Vec3::new(center_k.x + he.x, p_k.y, p_k.z);
            if (r_tilt * p_side - sh_sp).length() <= reach_lim {
                let pen_side = he.x - d.x.abs();
                if pen_side < best_cost {
                    best_cost = pen_side;
                    best_k = p_side;
                    best_pen = pen_side;
                }
            }
        } else if is_neck && side == "Left" && p_k.x < -0.52 {
            let p_side_l = Vec3::new(center_k.x - he.x, p_k.y, p_k.z);
            if (r_tilt * p_side_l - sh_sp).length() <= reach_lim {
                let pen_side_l = he.x - d.x.abs();
                if pen_side_l < best_cost {
                    best_cost = pen_side_l;
                    best_k = p_side_l;
                    best_pen = pen_side_l;
                }
            }
        }

        if best_cost >= 1e8 {
            best_k = p_up;
            best_pen = pen_up;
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

        if cur_sp.y >= -0.14 && cur_sp.y <= 0.26 {
            let cz = -0.015_f32;
            let dx = cur_sp.x;
            let dz = cur_sp.z - cz;
            let dist_xz = (dx * dx + dz * dz).sqrt();
            let r_torso = 0.096 + radius;
            if dist_xz < r_torso {
                max_pen = max_pen.max(r_torso - dist_xz);
                hit = true;
                let dir_xz = if dx.abs() < 0.04 || dist_xz < 1e-4 {
                    let out_x = if side == "Left" { -1.0 } else { 1.0 };
                    Vec2::new(out_x * 0.85, -0.52).normalize()
                } else {
                    Vec2::new(dx, dz).normalize()
                };
                cur_sp.x = dir_xz.x * r_torso;
                cur_sp.z = cz + dir_xz.y * r_torso;
            }
        }

        if self.keytar_mode == KeytarMode::Front {
            let kt_rad = if self.using_forma_keytar { radius + 0.012 } else { radius };
            let b_c = if self.using_forma_keytar {
                Vec3::new(0.050, -0.015, -0.176)
            } else {
                Vec3::new(0.053, -0.020, -0.236 + self.keytar_snug_z)
            };
            let b_h = if self.using_forma_keytar {
                Vec3::new(0.275, 0.114, 0.034)
            } else {
                Vec3::new(0.305, 0.128, 0.098)
            };
            let (h1, pos1, pen1) = Self::push_point_out_of_keytar_obb(cur_sp, sh_sp, max_reach, side, kt_rad, b_c, b_h, false);
            if h1 {
                hit = true;
                cur_sp = pos1;
                max_pen = max_pen.max(pen1);
            }

            let n_c = if self.using_forma_keytar {
                Vec3::new(-0.405, 0.002, -0.175)
            } else {
                Vec3::new(-0.469, 0.025, -0.240 + self.keytar_snug_z)
            };
            let n_h = if self.using_forma_keytar {
                Vec3::new(0.220, 0.042, 0.026)
            } else {
                Vec3::new(0.205, 0.085, 0.044)
            };
            let (h2, pos2, pen2) = Self::push_point_out_of_keytar_obb(cur_sp, sh_sp, max_reach, side, kt_rad, n_c, n_h, true);
            if h2 {
                hit = true;
                cur_sp = pos2;
                max_pen = max_pen.max(pen2);
            }
        }
        (hit, cur_sp, max_pen)
    }

    pub fn resolve_arm_keytar_collisions(&mut self) -> f32 {
        if !self.bone_idx.contains_key("Spine") {
            return 0.0;
        }
        let kt_xform = self.get_keytar_spine_frame();
        let kt_inv = kt_xform.inverse();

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

            for _ in 0..12 {
                let mut sh_skel = self.global_pose[u_idx].w_axis.truncate();
                let mut el_skel = self.global_pose[l_idx].w_axis.truncate();
                let mut ha_skel = self.global_pose[h_idx].w_axis.truncate();
                let mut sh_sp = kt_inv.transform_point3(sh_skel);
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
                let samples = [
                    (0.45_f32, el_skel.lerp(ha_skel, 0.45), 0.056_f32, arm_u_len + 0.45 * arm_l_len, true, false),
                    (0.78_f32, el_skel.lerp(ha_skel, 0.78), 0.054_f32, arm_u_len + 0.78 * arm_l_len, false, false),
                    (1.00_f32, ha_skel, 0.052_f32, max_reach, false, false),
                    (1.00_f32, ha_skel + tip_dir * 0.070, 0.040_f32, max_reach + 0.070, false, true),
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
                    let cur_pt_after = if best_sample.5 {
                        ha_now + (ha_now - el_now).normalize_or_zero() * 0.070
                    } else {
                        el_now.lerp(ha_now, best_sample.0)
                    };
                    self.aim_bone_toward(&l_key, el_now, cur_pt_after, tgt_skel, 1.0);
                    self.update_global_poses();
                } else if !hit_el {
                    break;
                }
            }
        }

        self.measure_arm_penetration()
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

    pub fn build_cloth_colliders(&self, is_sleeves: bool) -> FrameColliders {
        let mut c = FrameColliders::default();
        let torso_top = if self.bone_idx.contains_key("Chest") { "Chest" } else { "UpperChest" };
        if let (Some(&hi), Some(&ti)) = (self.bone_idx.get("Hips"), self.bone_idx.get(torso_top)) {
            c.has_torso = true;
            c.torso_a = self.global_pose[hi].w_axis.truncate() + Vec3::new(0.0, 0.0, -0.015);
            c.torso_b = self.global_pose[ti].w_axis.truncate() + Vec3::new(0.0, 0.0, -0.015);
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

        if is_sleeves && self.keytar_mode != KeytarMode::Hidden && self.bone_idx.contains_key("Spine") {
            c.check_keytar = true;
            let mut kt = self.get_keytar_spine_frame();
            if self.keytar_mode == KeytarMode::Back {
                let off = if self.using_forma_keytar {
                    Mat4::from_rotation_y(std::f32::consts::PI)
                        * Mat4::from_translation(Vec3::new(0.0, 0.06, 0.03))
                } else {
                    Mat4::from_rotation_y(std::f32::consts::PI)
                        * Mat4::from_translation(Vec3::new(0.0, -0.06, 0.06))
                };
                // Match Godot Transform3D(Basis(UP, PI), offset)
                let back_t = if self.using_forma_keytar {
                    Mat4::from_translation(Vec3::new(0.0, 0.06, 0.03)) * Mat4::from_rotation_y(std::f32::consts::PI)
                } else {
                    Mat4::from_translation(Vec3::new(0.0, -0.06, 0.06)) * Mat4::from_rotation_y(std::f32::consts::PI)
                };
                let _ = off;
                kt = kt * back_t;
            }
            c.kt_bx = kt.x_axis.truncate();
            c.kt_by = kt.y_axis.truncate();
            c.kt_bz = kt.z_axis.truncate();
            c.kt_orig = kt.w_axis.truncate();
            c.kt_body_c = if self.using_forma_keytar {
                Vec3::new(0.050, -0.015, -0.176)
            } else {
                Vec3::new(0.053, -0.020, -0.236 + self.keytar_snug_z)
            };
            c.kt_body_h = if self.using_forma_keytar {
                Vec3::new(0.282, 0.122, 0.042)
            } else {
                Vec3::new(0.313, 0.136, 0.106)
            };
            c.kt_neck_c = if self.using_forma_keytar {
                Vec3::new(-0.405, 0.002, -0.175)
            } else {
                Vec3::new(-0.469, 0.025, -0.240 + self.keytar_snug_z)
            };
            c.kt_neck_h = if self.using_forma_keytar {
                Vec3::new(0.226, 0.048, 0.032)
            } else {
                Vec3::new(0.213, 0.093, 0.052)
            };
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

    pub fn step_cloth(&mut self, delta: f32, reset_cloth: bool) {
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
                for i in 0..40 {
                    sim.step(1.0 / 60.0, g_skel, &self.sleeve_bone_mats, &sleeve_coll, i == 0, None);
                }
            } else {
                sim.step(delta, g_skel, &self.sleeve_bone_mats, &sleeve_coll, false, None);
            }
        }

        if let Some(sim) = self.skirt_sim.as_mut() {
            for (bi, &nb) in self.skirt_active_bones.iter().enumerate() {
                self.skirt_bone_mats[bi] = self.global_pose[nb] * self.skirt_inv_bind[bi];
            }
            if reset_cloth {
                for i in 0..40 {
                    sim.step(1.0 / 60.0, g_skel, &self.skirt_bone_mats, &skirt_coll, i == 0, None);
                }
            } else {
                sim.step(delta, g_skel, &self.skirt_bone_mats, &skirt_coll, false, None);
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

    pub fn apply_natural_pose(&mut self, breath_phase: f32, speaking: bool, cursor_yaw: f32, cursor_pitch: f32) {
        let br = (breath_phase * 1.8).sin();
        let sw = (breath_phase * 0.75).sin();
        let speak_lift = if speaking { 1.5 + (breath_phase * 5.2).sin() * 1.2 } else { 0.0 };

        for b in [
            "Hips", "Spine", "Neck",
            "LeftUpperLeg", "RightUpperLeg", "LeftLowerLeg", "RightLowerLeg",
            "LeftFoot", "RightFoot", "LeftToes", "RightToes",
        ] {
            self.set_skel_rot(b, Quat::IDENTITY);
        }

        self.set_skel_rot("LeftShoulder", Quat::from_rotation_z((6.0 + br * 0.8_f32).to_radians()));
        self.set_skel_rot("RightShoulder", Quat::from_rotation_z(-(6.0 + br * 0.8_f32).to_radians()));

        self.set_skel_rot(
            "LeftUpperArm",
            Quat::from_rotation_x((8.0 + speak_lift * 0.6).to_radians())
                * Quat::from_rotation_z((68.0 - br * 1.4 - speak_lift).to_radians()),
        );
        self.set_skel_rot(
            "RightUpperArm",
            Quat::from_rotation_x((8.0 + speak_lift * 0.6).to_radians())
                * Quat::from_rotation_z(-(68.0 - br * 1.4 - speak_lift).to_radians()),
        );

        self.set_skel_rot("LeftLowerArm", Quat::from_rotation_y((-16.0 - speak_lift * 1.5).to_radians()));
        self.set_skel_rot("RightLowerArm", Quat::from_rotation_y((16.0 + speak_lift * 1.5).to_radians()));

        self.set_skel_rot("LeftHand", Quat::from_rotation_z(8.0_f32.to_radians()));
        self.set_skel_rot("RightHand", Quat::from_rotation_z(-8.0_f32.to_radians()));

        self.set_skel_rot("Chest", Quat::from_rotation_x((br * 1.2).to_radians()));
        self.set_skel_rot("UpperChest", Quat::from_rotation_x((br * 0.8).to_radians()));

        let head_nod = if speaking { (breath_phase * 4.2).sin() * 1.8 } else { br * 0.6 };
        self.set_skel_rot(
            "Head",
            Quat::from_rotation_y((sw * 2.5).to_radians())
                * Quat::from_rotation_z(((breath_phase * 0.55).sin() * 1.8).to_radians())
                * Quat::from_rotation_x(head_nod.to_radians()),
        );

        for side in ["Left", "Right"] {
            let sign_z = if side == "Left" { 1.0_f32 } else { -1.0_f32 };
            for finger in ["Index", "Middle", "Ring", "Little"] {
                let f_scale = if finger == "Index" { 0.85 } else if finger == "Little" { 1.15 } else { 1.0 };
                for seg in ["Proximal", "Intermediate", "Distal"] {
                    let bkey = format!("{side}{finger}{seg}");
                    self.set_skel_rot(&bkey, Quat::from_rotation_z((sign_z * 20.0 * f_scale).to_radians()));
                }
            }
            self.set_skel_rot(&format!("{side}ThumbProximal"), Quat::from_rotation_y((-sign_z * 14.0).to_radians()));
            self.set_skel_rot(&format!("{side}ThumbDistal"), Quat::from_rotation_y((-sign_z * 12.0).to_radians()));
        }

        let gaze_yaw = (breath_phase * 1.9).sin() * 0.035 + (breath_phase * 4.7).sin() * 0.012 + cursor_yaw;
        let gaze_pitch = (breath_phase * 1.4).cos() * 0.025 + cursor_pitch;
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

        let mut project_slice = |verts: &[Vertex], stride: usize| {
            for v in verts.iter().step_by(stride) {
                let clip = view_proj * Vec4::new(v.pos[0], v.pos[1], v.pos[2], 1.0);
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
                project_slice(&prim.dyn_verts, 3);
            }
        }
        if self.keytar_mode != KeytarMode::Hidden {
            for prop in &self.keytar_prims {
                if prop.is_strap && self.keytar_mode == KeytarMode::Back {
                    continue;
                }
                project_slice(&prop.dyn_verts, 3);
            }
        }
        for prop in &self.acc_prims {
            project_slice(&prop.dyn_verts, 4);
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
                    prim.dyn_verts[i].pos = wp.to_array();
                    prim.dyn_verts[i].normal = wn.normalize_or(Vec3::Y).to_array();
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

        // Update Forma Keytar & Accessories attached to Spine
        if self.bone_idx.contains_key("Spine") {
            let sp_frame = self.get_keytar_spine_frame();
            let kt_mode_m = match self.keytar_mode {
                KeytarMode::Front => Mat4::IDENTITY,
                KeytarMode::Back => {
                    Mat4::from_translation(Vec3::new(0.0, 0.06, 0.03))
                        * Mat4::from_rotation_y(std::f32::consts::PI)
                }
                KeytarMode::Hidden => Mat4::IDENTITY,
            };
            let kt_world = root_m * sp_frame * kt_mode_m;
            for prop in &mut self.keytar_prims {
                if self.keytar_mode == KeytarMode::Hidden || (prop.is_strap && self.keytar_mode == KeytarMode::Back) {
                    continue;
                }
                let m = kt_world * prop.local_xform;
                let rot = Mat3::from_mat4(m);
                for i in 0..prop.rest_pos.len() {
                    prop.dyn_verts[i].pos = m.transform_point3(prop.rest_pos[i]).to_array();
                    prop.dyn_verts[i].normal = (rot * prop.rest_norm[i]).normalize_or(Vec3::Y).to_array();
                }
            }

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
    }
}
