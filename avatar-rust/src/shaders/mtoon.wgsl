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

struct VertexIn {
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
};

struct VertexOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
};

@vertex
fn vs_main(in: VertexIn) -> VertexOut {
    var out: VertexOut;
    out.clip_pos = cam.view_proj * vec4<f32>(in.pos, 1.0);
    out.world_pos = in.pos;
    out.world_normal = normalize(in.normal);
    out.uv = in.uv;
    return out;
}

fn aces_tonemap(x: vec3<f32>) -> vec3<f32> {
    let a = 2.51;
    let b = 0.03;
    let c = 2.43;
    let d = 0.59;
    let e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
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

    var color = vec3<f32>(0.0);
    if mat.params1.x < 0.5 {
        // VRM MToon anime shading
        let lit_col = main_sample.rgb * mat.base_color.rgb;
        let shd_col = shade_sample.rgb * mat.shade_color.rgb;
        let ndl = dot(n, l_key); // [-1, 1]
        let shift = mat.params0.x;
        let toony = clamp(mat.params0.y, 0.0, 0.99);
        let feather = max(0.015, 1.0 - toony);
        let light_fac = smoothstep(shift - feather, shift + feather, ndl);

        var base_lit = mix(shd_col, lit_col, light_fac);
        // Subtle ambient sky lift + key intensity
        base_lit = base_lit * (0.88 + 0.22 * max(ndl, 0.0));

        // Fresnel rim light
        let rim_pow = max(1.0, mat.params0.z);
        let fresnel = pow(clamp(1.0 - max(dot(n, v), 0.0), 0.0, 1.0), rim_pow);
        let rim_term = fresnel * mat.rim_color.rgb * (0.35 + 0.65 * max(dot(n, l_rim), 0.0));

        color = base_lit + rim_term + mat.emissive_color.rgb;
    } else {
        // Forma Cyber-Keytar & accessories PBR-lite + emissive bloom
        let albedo = main_sample.rgb * mat.base_color.rgb;
        let metallic = clamp(mat.params1.y, 0.0, 1.0);
        let roughness = clamp(mat.params1.z, 0.08, 1.0);

        let ndl_k = max(dot(n, l_key), 0.0);
        let ndl_r = max(dot(n, l_rim), 0.0);
        let h_k = normalize(l_key + v);
        let spec_pow = mix(96.0, 8.0, roughness);
        let spec_k = pow(max(dot(n, h_k), 0.0), spec_pow) * (0.25 + 0.75 * metallic);

        let diffuse = albedo * (1.0 - 0.55 * metallic) * (0.36 + 0.72 * ndl_k + 0.28 * ndl_r);
        let spec_col = mix(vec3<f32>(1.0), albedo, metallic) * spec_k;
        color = diffuse + spec_col + mat.emissive_color.rgb;
    }

    let mapped = aces_tonemap(color);
    let out_a = select(1.0, alpha, alpha_mode >= 1.5);
    let rgb = select(mapped, mapped * out_a, cam.cam_pos.w > 1.5);
    return vec4<f32>(rgb, out_a);
}
