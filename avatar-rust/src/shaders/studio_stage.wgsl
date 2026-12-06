struct CameraUniform {
    view_proj: mat4x4<f32>,
    cam_pos: vec4<f32>,
    key_light_dir: vec4<f32>,
    rim_light_dir: vec4<f32>,
};

struct StageUniform {
    shadow_casters: array<vec4<f32>, 4>,
    stage_params: vec4<f32>, // x=show_floor, y=tile_size, z=fade_radius, w=unused
    bg_color: vec4<f32>,
};

@group(0) @binding(0) var<uniform> cam: CameraUniform;
@group(1) @binding(0) var<uniform> stage: StageUniform;

struct FloorOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
};

@vertex
fn vs_floor(@builtin(vertex_index) vid: u32) -> FloorOut {
    var xy = vec2<f32>(0.0, 0.0);
    let r = 9.0;
    if vid == 0u { xy = vec2<f32>(-r, -r); }
    else if vid == 1u { xy = vec2<f32>(r, -r); }
    else if vid == 2u { xy = vec2<f32>(r, r); }
    else if vid == 3u { xy = vec2<f32>(-r, -r); }
    else if vid == 4u { xy = vec2<f32>(r, r); }
    else { xy = vec2<f32>(-r, r); }

    let wp = vec3<f32>(xy.x, xy.y, 0.0);
    var out: FloorOut;
    out.world_pos = wp;
    out.clip_pos = cam.view_proj * vec4<f32>(wp, 1.0);
    return out;
}

fn srgb_to_linear(c: vec3<f32>) -> vec3<f32> {
    return pow(max(c, vec3<f32>(0.0)), vec3<f32>(2.2));
}

fn grid_factor(coord: vec2<f32>, scale: f32, width: f32) -> f32 {
    let p = coord / scale;
    let d = abs(fract(p - 0.5) - 0.5) / max(fwidth(p), vec2<f32>(1e-4));
    let line = min(d.x, d.y);
    return 1.0 - clamp(line / width, 0.0, 1.0);
}

@fragment
fn fs_floor(in: FloorOut) -> @location(0) vec4<f32> {
    if stage.stage_params.x < 0.5 {
        discard;
    }

    let xy = in.world_pos.xy;
    let tile = max(stage.stage_params.y, 0.1);
    let fade_r = max(stage.stage_params.z, 1.5);

    // Anti-aliased MuJoCo checkerboard tiles on z=0 plane (AetherLab alabaster-mint)
    let cell = floor(xy / tile);
    let checker = ((i32(cell.x) + i32(cell.y)) & 1);
    let col_a = srgb_to_linear(vec3<f32>(0.937, 0.961, 0.950)); // #EFF5F2
    let col_b = srgb_to_linear(vec3<f32>(0.875, 0.918, 0.898)); // #DFEAE5
    var col = select(col_a, col_b, checker == 0);

    // 0.25m subtle sub-grid & 1.0m metric grid
    let sub_g = grid_factor(xy, 0.25, 1.05);
    let maj_g = grid_factor(xy, 1.0, 1.45);
    let grid_col = srgb_to_linear(vec3<f32>(0.73, 0.79, 0.77));
    col = mix(col, grid_col, sub_g * 0.22);
    col = mix(col, grid_col, maj_g * 0.55);

    // Subtle origin metric axes (+X amber, +Y cobalt teal) within 1.35m
    let dist_origin = length(xy);
    if dist_origin < 1.35 {
        let axis_fade = 1.0 - smoothstep(0.85, 1.35, dist_origin);
        let fw = max(fwidth(xy), vec2<f32>(1e-4));
        let ax_x = (1.0 - clamp(abs(xy.y) / (fw.y * 1.8), 0.0, 1.0)) * step(0.0, xy.x);
        let ax_y = (1.0 - clamp(abs(xy.x) / (fw.x * 1.8), 0.0, 1.0)) * step(0.0, xy.y);
        col = mix(col, srgb_to_linear(vec3<f32>(0.851, 0.467, 0.027)), ax_x * 0.75 * axis_fade);
        col = mix(col, srgb_to_linear(vec3<f32>(0.0, 0.408, 0.373)), ax_y * 0.75 * axis_fade);
    }

    // Soft analytical contact shadows from feet, CoM, and keytar
    var shadow = 1.0;
    for (var i: i32 = 0; i < 4; i = i + 1) {
        let caster = stage.shadow_casters[i];
        if caster.w > 0.001 {
            let d = length(xy - caster.xy) / max(caster.z, 0.02);
            shadow *= (1.0 - caster.w * exp(-d * d * 2.2));
        }
    }
    col *= shadow;

    // Smooth radial fade into studio backdrop
    let alpha = 1.0 - smoothstep(fade_r * 0.42, fade_r, dist_origin);
    if alpha < 0.004 {
        discard;
    }
    return vec4<f32>(col, alpha);
}

struct DebugIn {
    @location(0) pos: vec3<f32>,
    @location(1) color: vec4<f32>,
};

struct DebugOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) color: vec4<f32>,
};

@vertex
fn vs_debug(in: DebugIn) -> DebugOut {
    var out: DebugOut;
    out.clip_pos = cam.view_proj * vec4<f32>(in.pos, 1.0);
    out.color = in.color;
    return out;
}

@fragment
fn fs_debug(in: DebugOut) -> @location(0) vec4<f32> {
    return vec4<f32>(srgb_to_linear(in.color.rgb), in.color.a);
}
