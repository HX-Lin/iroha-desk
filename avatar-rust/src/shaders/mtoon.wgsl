struct CameraUniform {
    view_proj: mat4x4<f32>,
    cam_pos: vec4<f32>,
    key_light_dir: vec4<f32>,
    rim_light_dir: vec4<f32>,
};

struct MaterialUniform {
    base_color: vec4<f32>,
    shade_color: vec4<f32>,
    rim_color: vec4<f32>,
    emissive_color: vec4<f32>,
    // [shade_shift, shade_toony, rim_power, cutoff]
    params0: vec4<f32>,
    // [is_pbr, metallic, roughness, alpha_mode] (0=opaque, 1=cutout, 2=blend)
    params1: vec4<f32>,
    // [mat_kind, outline_width, rim_boost, hair_spec]
    params2: vec4<f32>,
    // [shield_kind, 0, 0, 0]
    params3: vec4<f32>,
};

struct KeytarShieldUniform {
    kt_world: mat4x4<f32>,
    kt_world_inv: mat4x4<f32>,
    obb0_c: vec4<f32>,
    obb0_h: vec4<f32>,
    obb1_c: vec4<f32>,
    obb1_h: vec4<f32>,
    // [active, is_back, 0, 0]
    flags: vec4<f32>,
};

@group(0) @binding(0)
var<uniform> cam: CameraUniform;

@group(1) @binding(0)
var<uniform> mat: MaterialUniform;
@group(1) @binding(1)
var main_tex: texture_2d<f32>;
@group(1) @binding(2)
var shade_tex: texture_2d<f32>;
@group(1) @binding(3)
var mat_sampler: sampler;

@group(2) @binding(0)
var<storage, read> skin_mats: array<mat4x4<f32>>;
@group(2) @binding(1)
var<uniform> kt_shield: KeytarShieldUniform;

struct VertexIn {
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) joints: vec4<u32>,
    @location(4) weights: vec4<f32>,
};

struct SkinnedVert {
    pos: vec3<f32>,
    normal: vec3<f32>,
};

fn push_out_of_keytar_pair_wgsl(p_k_in: vec3<f32>, margin: f32, prefer_front_z: bool) -> vec3<f32> {
    var cur = p_k_in;
    for (var pass_i = 0; pass_i < 2; pass_i = pass_i + 1) {
        for (var idx = 0; idx < 2; idx = idx + 1) {
            let c = select(kt_shield.obb1_c.xyz, kt_shield.obb0_c.xyz, idx == 0);
            let h = select(kt_shield.obb1_h.xyz, kt_shield.obb0_h.xyz, idx == 0);
            let he = h + vec3<f32>(margin);
            let d = cur - c;
            if abs(d.x) >= he.x || abs(d.y) >= he.y || abs(d.z) >= he.z {
                continue;
            }
            let pen_z_front = cur.z - (c.z - he.z);
            let pen_z_back = (c.z + he.z) - cur.z;
            let pen_y_top = (c.y + he.y) - cur.y;
            let pen_y_bot = cur.y - (c.y - he.y);
            let pen_x_pos = (c.x + he.x) - cur.x;
            let pen_x_neg = cur.x - (c.x - he.x);

            let z_pref_pen = select(pen_z_back, pen_z_front, prefer_front_z);
            let z_pref_val = select(c.z + he.z, c.z - he.z, prefer_front_z);

            var p_out = vec3<f32>(cur.x, cur.y, z_pref_val);
            var best_alt = z_pref_pen;
            if pen_y_top + 0.012 < best_alt && pen_y_top < z_pref_pen * 0.70 {
                best_alt = pen_y_top;
                p_out = vec3<f32>(cur.x, c.y + he.y, cur.z);
            }
            if pen_y_bot + 0.012 < best_alt && pen_y_bot < z_pref_pen * 0.70 {
                best_alt = pen_y_bot;
                p_out = vec3<f32>(cur.x, c.y - he.y, cur.z);
            }
            if idx != 1 && pen_x_pos + 0.012 < best_alt && pen_x_pos < z_pref_pen * 0.70 {
                best_alt = pen_x_pos;
                p_out = vec3<f32>(c.x + he.x, cur.y, cur.z);
            }
            if idx != 0 && pen_x_neg + 0.012 < best_alt && pen_x_neg < z_pref_pen * 0.70 {
                p_out = vec3<f32>(c.x - he.x, cur.y, cur.z);
            }
            cur = p_out;
        }
    }
    return cur;
}

fn skin_vertex(in: VertexIn) -> SkinnedVert {
    var m = skin_mats[in.joints.x] * in.weights.x;
    if in.weights.y > 0.0 {
        m = m + skin_mats[in.joints.y] * in.weights.y;
    }
    if in.weights.z > 0.0 {
        m = m + skin_mats[in.joints.z] * in.weights.z;
    }
    if in.weights.w > 0.0 {
        m = m + skin_mats[in.joints.w] * in.weights.w;
    }
    var wp = (m * vec4<f32>(in.pos, 1.0)).xyz;
    let rot_m = mat3x3<f32>(m[0].xyz, m[1].xyz, m[2].xyz);
    let wn = normalize(rot_m * in.normal);

    if in.joints.x != 0u && kt_shield.flags.x > 0.5 && mat.params3.x > 0.5 {
        let is_body_skin = mat.params3.x < 1.5;
        let margin = select(0.009, 0.005, is_body_skin);
        let is_back = kt_shield.flags.y > 0.5;
        let prefer_front = select(is_back, !is_back, is_body_skin);
        let pk = (kt_shield.kt_world_inv * vec4<f32>(wp, 1.0)).xyz;
        let pk_out = push_out_of_keytar_pair_wgsl(pk, margin, prefer_front);
        if any(pk_out != pk) {
            wp = (kt_shield.kt_world * vec4<f32>(pk_out, 1.0)).xyz;
        }
    }
    return SkinnedVert(wp, wn);
}

struct VertexOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
};

@vertex
fn vs_main(in: VertexIn) -> VertexOut {
    let sv = skin_vertex(in);
    var out: VertexOut;
    out.clip_pos = cam.view_proj * vec4<f32>(sv.pos, 1.0);
    out.world_pos = sv.pos;
    out.world_normal = sv.normal;
    out.uv = in.uv;
    return out;
}

@vertex
fn vs_outline(in: VertexIn) -> VertexOut {
    let sv = skin_vertex(in);
    var out: VertexOut;
    let n = sv.normal;
    let dist = length(cam.cam_pos.xyz - sv.pos);
    let extrude_w = mat.params2.y * clamp(dist * 0.42, 0.38, 1.35);
    let world_p = sv.pos + n * extrude_w;
    var clip = cam.view_proj * vec4<f32>(world_p, 1.0);
    // Tiny depth push avoids interior seam specks on thin cloth/hair bangs
    clip.z = clip.z + 0.00018 * clip.w;
    out.clip_pos = clip;
    out.world_pos = world_p;
    out.world_normal = n;
    out.uv = in.uv;
    return out;
}

@fragment
fn fs_outline(in: VertexOut) -> @location(0) vec4<f32> {
    let main_sample = textureSample(main_tex, mat_sampler, in.uv);
    let alpha_mode = mat.params1.w;
    if alpha_mode > 0.5 && alpha_mode < 1.5 {
        if main_sample.a * mat.base_color.a < mat.params0.w {
            discard;
        }
    }
    let mat_kind = u32(mat.params2.x + 0.5);
    let base_col = main_sample.rgb * mat.base_color.rgb;
    // Warm chestnut-rose ink on face/skin, deep plum-navy ink on hair/clothes/props
    let ink_tint = select(vec3<f32>(0.24, 0.21, 0.30), vec3<f32>(0.44, 0.26, 0.24), mat_kind == 1u);
    let ink_lin = clamp(base_col * ink_tint * 1.15, vec3<f32>(0.032, 0.028, 0.052), vec3<f32>(0.42, 0.30, 0.28));
    let mapped = agx_neutral_tonemap(ink_lin);
    return vec4<f32>(mapped, 1.0);
}

fn agx_neutral_tonemap(x: vec3<f32>) -> vec3<f32> {
    // Smooth AgX-inspired neutral filmic roll-off preserving cyan/pastel hues
    let m = max(x, vec3<f32>(0.0));
    let a = m * (m + 0.0245786) - 0.000090537;
    let b = m * (0.983729 * m + 0.4329510) + 0.238081;
    return clamp(a / b, vec3<f32>(0.0), vec3<f32>(1.0));
}

fn studio_ibl(dir: vec3<f32>, roughness: f32) -> vec3<f32> {
    let sky = vec3<f32>(0.76, 0.86, 1.00);
    let horizon = vec3<f32>(0.96, 0.94, 0.92);
    let ground = vec3<f32>(0.28, 0.26, 0.30);
    let y = clamp(dir.y, -1.0, 1.0);
    let up_mix = smoothstep(0.0, 0.65, y);
    let dn_mix = smoothstep(0.0, -0.55, y);
    var env = mix(horizon, sky, up_mix);
    env = mix(env, ground, dn_mix);
    // Soft studio key-panel reflection highlight
    let key_dir = normalize(cam.key_light_dir.xyz);
    let panel = pow(max(dot(dir, key_dir), 0.0), mix(42.0, 4.0, roughness));
    return env * 0.42 + vec3<f32>(1.0, 0.98, 0.95) * (panel * (1.0 - roughness * 0.65));
}

fn distribution_ggx(ndh: f32, alpha: f32) -> f32 {
    let a2 = alpha * alpha;
    let d = ndh * ndh * (a2 - 1.0) + 1.0;
    return a2 / max(3.14159265 * d * d, 1e-5);
}

fn geometry_schlick(ndv: f32, k: f32) -> f32 {
    return ndv / max(ndv * (1.0 - k) + k, 1e-5);
}

@fragment
fn fs_main(in: VertexOut, @builtin(front_facing) front_facing: bool) -> @location(0) vec4<f32> {
    let main_sample = textureSample(main_tex, mat_sampler, in.uv);
    let shade_sample = textureSample(shade_tex, mat_sampler, in.uv);

    let alpha = main_sample.a * mat.base_color.a;
    let alpha_mode = mat.params1.w;
    if alpha_mode > 0.5 && alpha_mode < 1.5 {
        if alpha < mat.params0.w {
            discard;
        }
    }

    var n = normalize(in.world_normal);
    if !front_facing {
        n = -n;
    }
    let v = normalize(cam.cam_pos.xyz - in.world_pos);
    let l_key = normalize(cam.key_light_dir.xyz);
    let l_rim = normalize(cam.rim_light_dir.xyz);
    let ndv = max(dot(n, v), 1e-4);

    var color = vec3<f32>(0.0);
    let mat_kind = u32(mat.params2.x + 0.5);
    if mat.params1.x < 0.5 {
        let lit_col = main_sample.rgb * mat.base_color.rgb;
        let shd_col = shade_sample.rgb * mat.shade_color.rgb;
        let ndl = dot(n, l_key); // [-1, 1]
        let back_rim = max(dot(n, l_rim), 0.0);
        let rim_pow = max(1.2, mat.params0.z);
        let fresnel = pow(clamp(1.0 - ndv, 0.0, 1.0), rim_pow);

        if mat_kind == 1u {
            // Genshin/HSR clean anime face cel-shading: bright front, soft warm peach shadow
            let ndl_face = ndl * 0.5 + 0.5;
            let face_lit_fac = smoothstep(0.36, 0.52, ndl_face);
            let warm_shd = mix(shd_col, lit_col * vec3<f32>(0.92, 0.77, 0.76), 0.60);
            var base_face = mix(warm_shd, lit_col, face_lit_fac);
            let face_hemi = mix(0.95, 1.04, 0.5 + 0.5 * n.y);
            base_face *= face_hemi;
            let term_face = exp(-pow((ndl_face - 0.44) * 9.0, 2.0));
            base_face += lit_col * vec3<f32>(0.095, 0.028, 0.038) * term_face;
            let rim_face = pow(clamp(1.0 - ndv, 0.0, 1.0), 3.6) * (0.25 + 0.75 * back_rim) * mat.params2.z * 0.16;
            color = base_face + vec3<f32>(1.0, 0.94, 0.92) * rim_face + mat.emissive_color.rgb;
        } else if mat_kind == 3u {
            // Luminous anime eyes / iris / highlights / lashes / mouth
            let eye_fac = smoothstep(-0.35, 0.25, ndl);
            let base_eye = mix(mix(shd_col, lit_col, 0.55), lit_col, eye_fac) * 1.04;
            color = base_eye + mat.emissive_color.rgb;
        } else {
            // Cloth (mat_kind == 0) & Anime Hair (mat_kind == 2)
            let shift = mat.params0.x;
            let toony = clamp(max(mat.params0.y, 0.84), 0.0, 0.99);
            let feather = max(0.02, 1.0 - toony);
            let light_fac = smoothstep(shift - feather, shift + feather, ndl);

            let hemi = mix(vec3<f32>(0.92, 0.89, 0.95), vec3<f32>(0.96, 0.98, 1.04), 0.5 + 0.5 * n.y);
            var base_lit = mix(shd_col, lit_col, light_fac) * hemi;
            base_lit = base_lit * (0.88 + 0.22 * max(ndl, 0.0));

            let term_dist = (ndl - shift) / 0.20;
            let term_band = exp(-term_dist * term_dist);
            base_lit += lit_col * vec3<f32>(0.080, 0.032, 0.030) * term_band;

            var spec_term = vec3<f32>(0.0);
            let h_k = normalize(l_key + v);
            if mat_kind == 2u {
                // 2-band cel-shaded lavender Angel-Ring anisotropic hair specular
                let t_raw = vec3<f32>(0.0, 1.0, 0.0) - n * n.y;
                let t_len = length(t_raw);
                let t_hair = select(vec3<f32>(0.0, 1.0, 0.0), t_raw / t_len, t_len > 1e-4);
                let strand = sin(in.uv.x * 160.0) * 0.055 + sin(in.uv.x * 72.0) * 0.035;
                let t_shift = normalize(t_hair + n * (0.28 + strand));
                let t_dot_h = dot(t_shift, h_k);
                let sin_th = sqrt(max(1.0 - t_dot_h * t_dot_h, 0.0));
                let ndl_gate = smoothstep(0.08, 0.48, ndl);
                let ring1 = smoothstep(0.925, 0.962, sin_th) * ndl_gate;
                let ring2 = smoothstep(0.845, 0.895, sin_th) * 0.26 * ndl_gate;
                spec_term = vec3<f32>(0.96, 0.88, 1.0) * (ring1 * 0.40 + ring2 * 0.20) * mat.params2.w;
            } else {
                let sheen = pow(clamp(1.0 - abs(dot(h_k, vec3<f32>(0.0, 1.0, 0.0))), 0.0, 1.0), 18.0)
                    * max(ndl, 0.0)
                    * (1.0 - ndv)
                    * 0.12;
                spec_term = vec3<f32>(sheen);
            }

            let rim_col_base = select(
                mat.rim_color.rgb,
                max(mat.rim_color.rgb, vec3<f32>(0.42, 0.56, 0.88)),
                mat_kind == 2u || mat.params2.z > 0.75,
            );
            let rim_term = fresnel * rim_col_base * (0.32 + 0.68 * back_rim) * mat.params2.z * 0.45;
            color = base_lit + spec_term + rim_term + mat.emissive_color.rgb;
        }
    } else {
        // Upgraded Forma Cyber-Keytar & accessories: Cook-Torrance GGX + Procedural Studio IBL
        let albedo = main_sample.rgb * mat.base_color.rgb;
        let metallic = clamp(mat.params1.y, 0.0, 1.0);
        let roughness = clamp(mat.params1.z, 0.08, 1.0);
        let alpha_r = roughness * roughness;

        let f0 = mix(vec3<f32>(0.04), albedo, metallic);
        let h_k = normalize(l_key + v);
        let ndl_k = max(dot(n, l_key), 1e-4);
        let ndh_k = max(dot(n, h_k), 0.0);
        let vdh_k = max(dot(v, h_k), 0.0);

        let d_term = distribution_ggx(ndh_k, alpha_r);
        let k_dir = ((roughness + 1.0) * (roughness + 1.0)) / 8.0;
        let g_term = geometry_schlick(ndv, k_dir) * geometry_schlick(ndl_k, k_dir);
        let fres_k = f0 + (vec3<f32>(1.0) - f0) * pow(1.0 - vdh_k, 5.0);
        let spec_direct = (d_term * g_term * fres_k) / max(4.0 * ndv * ndl_k, 1e-4);

        let kd = (vec3<f32>(1.0) - fres_k) * (1.0 - metallic);
        let diffuse = kd * albedo * (0.35 + 0.78 * ndl_k + 0.25 * max(dot(n, l_rim), 0.0));

        let refl = reflect(-v, n);
        let fres_ibl = f0 + (max(vec3<f32>(1.0 - roughness), f0) - f0) * pow(1.0 - ndv, 5.0);
        let ibl_spec = studio_ibl(refl, roughness) * fres_ibl * (0.85 - 0.50 * roughness);

        color = diffuse + spec_direct * ndl_k * 0.90 + ibl_spec + mat.emissive_color.rgb;
    }

    let mapped = agx_neutral_tonemap(color);
    let out_a = select(1.0, alpha, alpha_mode >= 1.5);
    let rgb = select(mapped, mapped * out_a, cam.cam_pos.w > 1.5);
    return vec4<f32>(rgb, out_a);
}
