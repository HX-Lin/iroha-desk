mod app;
mod audio;
mod cloth;
mod daemon_client;
mod micro_dyn;
mod motion;
mod obs_stream;
mod physics;
mod renderer;
mod spring_bone;
mod ui;
mod vrm;
mod wayland;

use anyhow::Result;
use clap::Parser;
use glam::{Vec3, Vec4};
use image::{RgbaImage, imageops};
use std::collections::HashMap;
use std::path::PathBuf;
use std::time::Instant;

use renderer::WgpuRenderer;
use vrm::{Keyframe, KeytarMode, VrmAvatar};

#[derive(Parser, Debug)]
#[command(name = "iroha-avatar", about = "Standalone pure-Rust wgpu VRM + Soft XPBD renderer")]
struct Args {
    #[arg(long, alias = "vrm", default_value = "../avatar-godot/assets/models/iroha_pbr.glb")]
    model: PathBuf,
    #[arg(long, default_value = "../avatar-godot/assets/models/iroha_keytar_forma.glb")]
    keytar: PathBuf,
    #[arg(long, default_value = "../avatar-godot/assets/models/iroha_accessories_forma.glb")]
    accessories: PathBuf,
    #[arg(long, default_value = "stand")]
    keytar_mode: String,
    #[arg(long, default_value = "desktop")]
    mode: String,
    #[arg(long, default_value_t = 440)]
    width: u32,
    #[arg(long, default_value_t = 580)]
    height: u32,
    #[arg(long, default_value_t = 12)]
    margin_left: i32,
    #[arg(long, default_value_t = 12)]
    margin_top: i32,
    #[arg(long, default_value = "ws://127.0.0.1:9090/ws")]
    ws_url: String,
    #[arg(long, default_value = "http://127.0.0.1:9090")]
    api_base_url: String,
    #[arg(long, default_value_t = 0)]
    smoke_frames: u32,
    #[arg(long, default_value = "/tmp/jepa_vrm_preview.json")]
    preview_json: PathBuf,
    #[arg(long, default_value = "/tmp/avatar_rust_out.png")]
    out: PathBuf,
    #[arg(long)]
    clips: Option<PathBuf>,
    #[arg(long)]
    out_dir: Option<PathBuf>,
}

fn read_peak_rss_mb() -> f64 {
    if let Ok(txt) = std::fs::read_to_string("/proc/self/status") {
        for line in txt.lines() {
            if let Some(rest) = line.strip_prefix("VmHWM:") {
                let kb: f64 = rest
                    .split_whitespace()
                    .next()
                    .and_then(|s| s.parse().ok())
                    .unwrap_or(0.0);
                return kb / 1024.0;
            }
        }
    }
    0.0
}

fn main() -> Result<()> {
    let args = Args::parse();
    let kt_mode = KeytarMode::from_str(&args.keytar_mode);

    if args.mode == "studio-stream" {
        return run_studio_stream(&args, kt_mode);
    }

    if args.mode == "desktop" {
        return app::run_desktop(app::DesktopConfig {
            vrm_path: args.model,
            keytar_path: if args.keytar.as_os_str().is_empty() { None } else { Some(args.keytar) },
            acc_path: if args.accessories.as_os_str().is_empty() { None } else { Some(args.accessories) },
            keytar_mode: kt_mode,
            width: args.width,
            height: args.height,
            margin_left: args.margin_left,
            margin_top: args.margin_top,
            ws_url: args.ws_url,
            api_base_url: args.api_base_url,
            smoke_frames: args.smoke_frames,
        });
    }

    let mut avatar = VrmAvatar::load(
        &args.model,
        Some(args.keytar.as_path()),
        Some(args.accessories.as_path()),
        kt_mode,
    )?;

    let (cell_w, cell_h) = if args.mode == "sheet" {
        (240u32, 320u32)
    } else if args.mode == "lift-test" || args.mode == "sling-test" || args.mode == "sim-audit" || args.mode == "stress-sim" || args.mode == "sling-inspect" {
        (300u32, 400u32)
    } else if args.mode == "turntable" {
        (440u32, 580u32)
    } else if args.mode == "face-closeup" {
        (720u32, 720u32)
    } else {
        (880u32, 1160u32)
    };
    let renderer = WgpuRenderer::new(&avatar, cell_w, cell_h)?;
    if args.mode == "face-closeup" {
        renderer.set_camera(Vec3::new(0.0, 1.465, 0.72), Vec3::new(0.0, 1.465, 0.0), 28.0);
    } else {
        renderer.set_camera(Vec3::new(0.0, 0.92, 2.75), Vec3::new(0.0, 0.85, 0.0), 34.0);
    }
    let bg = Vec4::new(0.10, 0.13, 0.18, 1.0);

    if args.mode == "portrait" || args.mode == "face-closeup" {
        let mut spring_bones = spring_bone::SpringBoneSim::from_vrm(&avatar);
        let t0 = Instant::now();
        avatar.root_yaw = std::f32::consts::PI;
        avatar.apply_natural_pose(0.0, false, 0.0, 0.0);
        avatar.update_global_poses();
        avatar.resolve_arm_keytar_collisions();
        spring_bones.reset(&avatar);
        for _ in 0..45 {
            spring_bones.step(&mut avatar, 1.0 / 60.0, kt_mode);
        }
        avatar.step_cloth(1.0 / 60.0, true);
        avatar.ground_feet_to_floor();
        let cloth_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let t1 = Instant::now();
        avatar.evaluate_world_vertices();
        let [arm_arm_pen, sleeve_arm_pen, sleeve_kt_pen] = avatar.measure_self_collision_metrics();
        let rgba = renderer.render_rgba8(&mut avatar, bg);
        let render_ms = t1.elapsed().as_secs_f64() * 1000.0;
        let img = RgbaImage::from_raw(cell_w, cell_h, rgba).unwrap();
        img.save(&args.out)?;
        println!(
            "Adapter: {} | mode={} ({}x{}) | settle_cloth={:.2} ms | skin+render={:.2} ms | arm_arm={:.4} | sleeve_arm={:.4} | max_sleeve_kt={:.4} m | Peak RSS={:.1} MB | saved -> {}",
            renderer.adapter_name,
            args.mode,
            cell_w,
            cell_h,
            cloth_ms,
            render_ms,
            arm_arm_pen,
            sleeve_arm_pen,
            sleeve_kt_pen,
            read_peak_rss_mb(),
            args.out.display()
        );
        return Ok(());
    }

    if args.mode == "sling-test" {
        let mut spring_bones = spring_bone::SpringBoneSim::from_vrm(&avatar);
        let sling_ts = [0.0_f32, 0.25, 0.50, 0.75, 1.0];
        let mut strip = RgbaImage::new(5 * cell_w, cell_h);
        let mut max_arm_arm = 0.0_f32;
        let mut max_sleeve_arm = 0.0_f32;
        let mut max_sleeve_kt = 0.0_f32;
        for (slot, &t_val) in sling_ts.iter().enumerate() {
            avatar.root_yaw = std::f32::consts::PI;
            avatar.set_keytar_mode(KeytarMode::Back);
            avatar.keytar_sling_t = t_val;
            avatar.strap_phys.s = t_val;
            avatar.apply_natural_pose(t_val, false, 0.0, 0.0);
            avatar.update_global_poses();
            avatar.resolve_arm_keytar_collisions();
            spring_bones.reset(&avatar);
            for _ in 0..25 {
                spring_bones.step(&mut avatar, 1.0 / 60.0, KeytarMode::Back);
            }
            avatar.step_cloth(1.0 / 60.0, true);
            avatar.ground_feet_to_floor();
            avatar.evaluate_world_vertices();
            let [aa, sa, sk] = avatar.measure_self_collision_metrics();
            max_arm_arm = max_arm_arm.max(aa);
            max_sleeve_arm = max_sleeve_arm.max(sa);
            max_sleeve_kt = max_sleeve_kt.max(sk);
            let rgba = renderer.render_rgba8(&mut avatar, bg);
            let cell = RgbaImage::from_raw(cell_w, cell_h, rgba).unwrap();
            imageops::overlay(&mut strip, &cell, (slot as u32 * cell_w) as i64, 0);
        }
        strip.save(&args.out)?;
        println!(
            "sling-test (5 frames): max_arm_arm={:.4} | max_sleeve_arm={:.4} | max_sleeve_kt={:.4} | saved -> {}",
            max_arm_arm,
            max_sleeve_arm,
            max_sleeve_kt,
            args.out.display()
        );
        return Ok(());
    }

    if args.mode == "turntable" {
        let mut spring_bones = spring_bone::SpringBoneSim::from_vrm(&avatar);
        let yaws = [
            std::f32::consts::PI,
            std::f32::consts::PI + std::f32::consts::FRAC_PI_2,
            0.0,
            std::f32::consts::PI - std::f32::consts::FRAC_PI_2,
        ];
        let mut strip = RgbaImage::new(4 * cell_w, cell_h);
        for (slot, &yaw) in yaws.iter().enumerate() {
            avatar.root_yaw = yaw;
            avatar.apply_natural_pose(0.0, false, 0.0, 0.0);
            avatar.update_global_poses();
            avatar.resolve_arm_keytar_collisions();
            spring_bones.reset(&avatar);
            for _ in 0..45 {
                spring_bones.step(&mut avatar, 1.0 / 60.0, kt_mode);
            }
            avatar.step_cloth(1.0 / 60.0, true);
            avatar.ground_feet_to_floor();
            avatar.evaluate_world_vertices();
            let rgba = renderer.render_rgba8(&mut avatar, bg);
            let cell = RgbaImage::from_raw(cell_w, cell_h, rgba).unwrap();
            imageops::overlay(&mut strip, &cell, (slot as u32 * cell_w) as i64, 0);
        }
        strip.save(&args.out)?;
        println!(
            "Adapter: {} | mode=turntable ({}x{}) | Peak RSS={:.1} MB | saved -> {}",
            renderer.adapter_name,
            strip.width(),
            strip.height(),
            read_peak_rss_mb(),
            args.out.display()
        );
        return Ok(());
    }

    if args.mode == "stress-sim" {
        use glam::Quat;
        let raw_json = std::fs::read_to_string(&args.preview_json)?;
        let clips_map: HashMap<String, serde_json::Value> = serde_json::from_str(&raw_json)?;
        let mut all_intents: Vec<String> = clips_map.keys().cloned().collect();
        all_intents.sort();

        let mut spring_bones = spring_bone::SpringBoneSim::from_vrm(&avatar);
        let mut motion_player = motion::MotionPlayer::new();

        avatar.root_yaw = std::f32::consts::PI;
        avatar.apply_natural_pose(0.0, false, 0.0, 0.0);
        avatar.update_global_poses();
        avatar.resolve_arm_keytar_collisions();
        spring_bones.reset(&avatar);
        avatar.step_cloth(1.0 / 60.0, true);

        let snap_frames = [140usize, 365, 680, 960, 1140];
        let mut strip = RgbaImage::new(5 * cell_w, cell_h);
        let mut peak = vrm::SimCollisionReport::default();
        let dt = 1.0 / 60.0_f32;
        let mut cur_intent_idx = 0usize;

        for f in 0..1200usize {
            let t_sec = f as f32 * dt;
            avatar.root_pos = Vec3::ZERO;
            avatar.root_yaw = std::f32::consts::PI;
            avatar.apply_natural_pose(t_sec, false, 0.0, 0.0);

            if f < 900 {
                // Adversarial multi-frequency continuous random motion across all major joints
                if f == 320 || f == 530 {
                    avatar.set_keytar_mode(KeytarMode::Back);
                } else if f == 440 {
                    avatar.set_keytar_mode(KeytarMode::Front);
                }
                let p1 = t_sec * 2.7;
                let p2 = t_sec * 4.1 + 1.3;
                let p3 = t_sec * 5.3 + 2.4;

                let l_arm_z = (20.0 + 75.0 * p1.sin() - 25.0 * p2.cos()).clamp(-65.0, 85.0);
                let l_arm_x = (38.0 * p2.sin() + 18.0 * p3.cos()).clamp(-55.0, 55.0);
                let r_arm_z = -(20.0 + 75.0 * (p1 + 0.8).sin() - 25.0 * (p2 + 0.5).cos()).clamp(-85.0, 65.0);
                let r_arm_x = (38.0 * (p2 + 1.1).sin() + 18.0 * (p3 + 0.7).cos()).clamp(-55.0, 55.0);
                let l_elb = (-65.0 + 55.0 * p3.sin()).clamp(-125.0, -5.0);
                let r_elb = (65.0 - 55.0 * (p3 + 0.9).sin()).clamp(5.0, 125.0);

                avatar.blend_bone_skel_rotation(
                    "LeftUpperArm",
                    Quat::from_rotation_x(l_arm_x.to_radians()) * Quat::from_rotation_z(l_arm_z.to_radians()),
                    1.0,
                );
                avatar.blend_bone_skel_rotation(
                    "RightUpperArm",
                    Quat::from_rotation_x(r_arm_x.to_radians()) * Quat::from_rotation_z(r_arm_z.to_radians()),
                    1.0,
                );
                avatar.blend_bone_skel_rotation("LeftLowerArm", Quat::from_rotation_y(l_elb.to_radians()), 1.0);
                avatar.blend_bone_skel_rotation("RightLowerArm", Quat::from_rotation_y(r_elb.to_radians()), 1.0);

                let torso_y = (22.0 * (t_sec * 1.9).sin()).to_radians();
                let torso_x = (10.0 * (t_sec * 2.3).cos()).to_radians();
                avatar.blend_bone_skel_rotation("Spine", Quat::from_rotation_y(torso_y * 0.5) * Quat::from_rotation_x(torso_x * 0.5), 1.0);
                avatar.blend_bone_skel_rotation("Chest", Quat::from_rotation_y(torso_y * 0.5) * Quat::from_rotation_x(torso_x * 0.5), 1.0);
                avatar.blend_bone_skel_rotation(
                    "Head",
                    Quat::from_rotation_y((28.0 * (t_sec * 3.1).sin()).to_radians())
                        * Quat::from_rotation_x((14.0 * (t_sec * 2.2).cos()).to_radians()),
                    1.0,
                );
                // Narrow-stance + squat leg stress
                let leg_x = (14.0 * (t_sec * 2.4).sin()).clamp(-10.0, 22.0).to_radians();
                let leg_z = (4.0 * (t_sec * 1.7).cos()).to_radians();
                let knee = (22.0 * (0.5 + 0.5 * (t_sec * 2.4).sin())).to_radians();
                avatar.blend_bone_skel_rotation("LeftUpperLeg", Quat::from_rotation_x(leg_x) * Quat::from_rotation_z(leg_z), 1.0);
                avatar.blend_bone_skel_rotation("RightUpperLeg", Quat::from_rotation_x(leg_x) * Quat::from_rotation_z(-leg_z), 1.0);
                avatar.blend_bone_skel_rotation("LeftLowerLeg", Quat::from_rotation_x(-knee), 1.0);
                avatar.blend_bone_skel_rotation("RightLowerLeg", Quat::from_rotation_x(-knee), 1.0);
            } else {
                // Replay all real ONNX Motion-JEPA intents (18 frames each)
                let local_f = f - 900;
                if local_f % 18 == 0 && !all_intents.is_empty() {
                    avatar.reset_arm_smoother();
                    let intent = &all_intents[cur_intent_idx % all_intents.len()];
                    cur_intent_idx += 1;
                    if intent.contains("dance") || intent.contains("twirl") || intent.contains("clap") || intent == "sling_keytar_back" {
                        avatar.set_keytar_mode(KeytarMode::Back);
                    } else {
                        avatar.set_keytar_mode(KeytarMode::Front);
                    }
                    if let Some(c) = clips_map.get(intent).and_then(motion::MotionClip::from_json_value) {
                        motion_player.start_clip(c);
                    }
                }
                motion_player.update(&mut avatar, dt, false, false);
            }

            avatar.update_global_poses();
            avatar.step_keytar_strap_physics(dt);
            avatar.resolve_arm_keytar_collisions();
            avatar.smooth_arm_post_solve(dt);
            avatar.enforce_post_smooth_strap_grip();
            avatar.resolve_arm_keytar_post_smooth();
            avatar.refresh_strap_pinch_points();
            let kt_m = avatar.keytar_mode;
            spring_bones.step(&mut avatar, dt, kt_m);
            avatar.step_cloth(dt, false);
            avatar.ground_feet_to_floor();
            avatar.evaluate_world_vertices();

            let rep = avatar.audit_all_collisions();
            peak.merge_max(&rep);

            if let Some(slot) = snap_frames.iter().position(|&sf| sf == f) {
                let rgba = renderer.render_rgba8(&mut avatar, bg);
                let cell = RgbaImage::from_raw(cell_w, cell_h, rgba).unwrap();
                imageops::overlay(&mut strip, &cell, (slot as u32 * cell_w) as i64, 0);
            }
        }
        strip.save(&args.out)?;
        println!(
            "stress-sim (1200 frames, random+all-17-ONNX): hands_arms_kt={:.4} | torso_clothes_kt={:.4} | wide_sleeves_kt={:.4} | skirt_kt={:.4} | foxtail_kt={:.4} | hair_kt={:.4} | arm_arm={:.4} | arm_torso_head={:.4} | leg_leg={:.4} | sleeve_arm={:.4} | sleeve_torso_head={:.4} | skirt_leg={:.4} | saved -> {}",
            peak.hands_arms_kt,
            peak.torso_clothes_kt,
            peak.wide_sleeves_kt,
            peak.skirt_kt,
            peak.foxtail_kt,
            peak.hair_kt,
            peak.arm_arm,
            peak.arm_torso_head,
            peak.leg_leg,
            peak.sleeve_arm,
            peak.sleeve_torso_head,
            peak.skirt_leg,
            args.out.display()
        );
        if peak.max_keytar_pen() > 0.0005
            || peak.arm_arm > 0.0020
            || peak.arm_torso_head > 0.0020
            || peak.leg_leg > 0.0020
            || peak.sleeve_arm > 0.0020
            || peak.sleeve_torso_head > 0.0020
            || peak.skirt_leg > 0.0030
        {
            anyhow::bail!("stress-sim failed collision gate: {:?}", peak);
        }
        return Ok(());
    }

    if args.mode == "sling-inspect" {
        use glam::Quat;
        let raw_json = std::fs::read_to_string(&args.preview_json)?;
        let clips_map: HashMap<String, serde_json::Value> = serde_json::from_str(&raw_json)?;
        let mut spring_bones = spring_bone::SpringBoneSim::from_vrm(&avatar);
        let mut motion_player = motion::MotionPlayer::new();

        avatar.root_yaw = std::f32::consts::PI;
        avatar.apply_natural_pose(0.0, false, 0.0, 0.0);
        avatar.update_global_poses();
        avatar.resolve_arm_keytar_collisions();
        avatar.smooth_arm_post_solve(0.0);
        spring_bones.reset(&avatar);
        avatar.step_cloth(1.0 / 60.0, true);

        let dt = 1.0 / 60.0_f32;
        // Negative control: 60 frames of `wave` MUST NOT move the keytar off Front (s == 0.0)
        if let Some(wc) = clips_map.get("wave").and_then(motion::MotionClip::from_json_value) {
            motion_player.start_clip(wc);
        }
        for nf in 0..60usize {
            avatar.root_pos = Vec3::ZERO;
            avatar.root_yaw = std::f32::consts::PI;
            avatar.apply_natural_pose(nf as f32 * dt, false, 0.0, 0.0);
            motion_player.update(&mut avatar, dt, false, false);
            avatar.update_global_poses();
            avatar.step_keytar_strap_physics(dt);
            avatar.resolve_arm_keytar_collisions();
            avatar.smooth_arm_post_solve(dt);
            avatar.enforce_post_smooth_strap_grip();
            avatar.resolve_arm_keytar_post_smooth();
            avatar.refresh_strap_pinch_points();
        }
        if avatar.strap_phys.s >= 0.05 {
            anyhow::bail!("Negative control failed: wave moved keytar to s={:.3}", avatar.strap_phys.s);
        }
        motion_player.stop(&mut avatar);
        avatar.apply_natural_pose(0.0, false, 0.0, 0.0);
        avatar.update_global_poses();
        avatar.resolve_arm_keytar_collisions();
        avatar.reset_arm_smoother();
        avatar.smooth_arm_post_solve(0.0);
        spring_bones.reset(&avatar);
        avatar.step_cloth(1.0 / 60.0, true);

        let front_frames = [0usize, 48, 96, 144, 210, 270, 318, 366, 414, 480];
        let side_frames = [0usize, 72, 144, 216, 390];
        let mut sheet_front = RgbaImage::new(5 * cell_w, 2 * cell_h);
        let mut strip_side = RgbaImage::new(5 * cell_w, cell_h);

        let arm_keys = ["RightUpperArm", "RightLowerArm", "RightHand", "LeftUpperArm", "LeftLowerArm"];
        let mut prev_q: [Option<Quat>; 5] = [None; 5];
        let mut max_step = [0.0_f32; 5];
        let mut min_r_elbow = 999.0_f32;
        let mut max_r_elbow = -999.0_f32;
        let mut max_r_twist = 0.0_f32;
        let mut prev_raw_ru: Option<Quat> = None;
        let mut raw_max_ru_step = 0.0_f32;
        let mut max_r_hand_z_sp = -999.0_f32;
        let mut max_grip_back = 0.0_f32;
        let mut max_grip_front = 0.0_f32;
        let mut max_finger_strap_gap_mm = 0.0_f32;
        let mut transit_back_frames = 0_u32;
        let mut transit_front_frames = 0_u32;
        let mut s_mid_back = 0.0_f32;
        let mut peak = vrm::SimCollisionReport::default();

        for f in 0..540usize {
            if f == 0 {
                // PURELY model-driven ONNX clip — NO set_keytar_mode(Back)!
                if let Some(c) = clips_map.get("sling_keytar_back").and_then(motion::MotionClip::from_json_value) {
                    motion_player.start_clip(c);
                }
            } else if f == 270 {
                s_mid_back = avatar.strap_phys.s;
                // PURELY model-driven ONNX clip — NO set_keytar_mode(Front)!
                if let Some(c) = clips_map.get("sling_keytar_front").and_then(motion::MotionClip::from_json_value) {
                    motion_player.start_clip(c);
                }
            }

            let t_sec = f as f32 * dt;
            avatar.root_pos = Vec3::ZERO;
            avatar.root_yaw = std::f32::consts::PI;
            avatar.apply_natural_pose(t_sec, false, 0.0, 0.0);
            motion_player.update(&mut avatar, dt, false, false);
            avatar.update_global_poses();
            avatar.step_keytar_strap_physics(dt);
            avatar.resolve_arm_keytar_collisions();
            if let Some(&ru) = avatar.bone_idx.get("RightUpperArm") {
                let q_raw = avatar.node_r[ru].normalize();
                if let Some(pq) = prev_raw_ru {
                    raw_max_ru_step = raw_max_ru_step.max(pq.angle_between(q_raw).to_degrees());
                }
                prev_raw_ru = Some(q_raw);
            }
            avatar.smooth_arm_post_solve(dt);
            avatar.enforce_post_smooth_strap_grip();
            avatar.resolve_arm_keytar_post_smooth();
            avatar.refresh_strap_pinch_points();
            if f < 270 {
                max_grip_back = max_grip_back.max(avatar.strap_phys.l_grip.max(avatar.strap_phys.r_grip));
                if avatar.strap_phys.s > 0.05 && avatar.strap_phys.s < 0.95 {
                    transit_back_frames += 1;
                }
            } else {
                max_grip_front = max_grip_front.max(avatar.strap_phys.l_grip.max(avatar.strap_phys.r_grip));
                if avatar.strap_phys.s > 0.05 && avatar.strap_phys.s < 0.95 {
                    transit_front_frames += 1;
                }
            }
            if avatar.strap_phys.s_vel.abs() > 0.15 {
                let mut best_gap = f32::MAX;
                if avatar.strap_phys.l_grip > 0.20 {
                    let p_s = avatar.sample_dynamic_strap_point_sp(avatar.strap_phys.l_grip_f);
                    best_gap = best_gap.min(avatar.strap_phys.l_pinch_sp.distance(p_s));
                }
                if avatar.strap_phys.r_grip > 0.20 {
                    let p_s = avatar.sample_dynamic_strap_point_sp(avatar.strap_phys.r_grip_f);
                    best_gap = best_gap.min(avatar.strap_phys.r_pinch_sp.distance(p_s));
                }
                if best_gap < f32::MAX {
                    max_finger_strap_gap_mm = max_finger_strap_gap_mm.max(best_gap * 1000.0);
                }
            }
            let kt_m = avatar.keytar_mode;
            spring_bones.step(&mut avatar, dt, kt_m);
            avatar.step_cloth(dt, false);
            avatar.ground_feet_to_floor();

            let mut cur_step = [0.0_f32; 5];
            for (k, bname) in arm_keys.iter().enumerate() {
                if let Some(&bi) = avatar.bone_idx.get(*bname) {
                    let q = avatar.node_r[bi].normalize();
                    if let Some(pq) = prev_q[k] {
                        let d_deg = pq.angle_between(q).to_degrees();
                        cur_step[k] = d_deg;
                        max_step[k] = max_step[k].max(d_deg);
                    }
                    prev_q[k] = Some(q);
                }
            }
            if let Some(&rl) = avatar.bone_idx.get("RightLowerArm") {
                let rel_l = (avatar.node_rest_r[rl].inverse() * avatar.node_r[rl]).normalize();
                let (ey, _, _) = rel_l.to_euler(glam::EulerRot::YXZ);
                let ey_deg = ey.to_degrees();
                min_r_elbow = min_r_elbow.min(ey_deg);
                max_r_elbow = max_r_elbow.max(ey_deg);
            }
            if let Some(&ru) = avatar.bone_idx.get("RightUpperArm") {
                let mut rel_u = (avatar.node_rest_r[ru].inverse() * avatar.node_r[ru]).normalize();
                if rel_u.w < 0.0 { rel_u = -rel_u; }
                let tw = (2.0 * rel_u.x.atan2(rel_u.w)).abs().to_degrees();
                max_r_twist = max_r_twist.max(tw);
            }
            if let Some(&rh) = avatar.bone_idx.get("RightHand") {
                let sp_inv = avatar.get_keytar_spine_frame().inverse();
                let rh_sp = sp_inv.transform_point3(avatar.global_pose[rh].w_axis.truncate());
                max_r_hand_z_sp = max_r_hand_z_sp.max(rh_sp.z);
            }

            avatar.evaluate_world_vertices();
            let rep = avatar.audit_all_collisions();
            peak.merge_max(&rep);

            if f % 16 == 0 {
                println!(
                    "  [f={:3} t={:.2}] step_deg(RU={:.2}, RL={:.2}, RH={:.2}, LU={:.2}, LL={:.2}) kt_pen={:.4}",
                    f, avatar.keytar_sling_t, cur_step[0], cur_step[1], cur_step[2], cur_step[3], cur_step[4], rep.max_keytar_pen()
                );
            }

            if let Some(slot) = front_frames.iter().position(|&sf| sf == f) {
                let rgba = renderer.render_rgba8(&mut avatar, bg);
                let cell = RgbaImage::from_raw(cell_w, cell_h, rgba).unwrap();
                let row = (slot / 5) as i64;
                let col = (slot % 5) as i64;
                imageops::overlay(&mut sheet_front, &cell, col * cell_w as i64, row * cell_h as i64);
            }
            if let Some(slot) = side_frames.iter().position(|&sf| sf == f) {
                // Render right-side view to inspect elbow/shoulder from the side
                avatar.root_yaw = std::f32::consts::PI + std::f32::consts::FRAC_PI_2;
                avatar.evaluate_world_vertices();
                let rgba = renderer.render_rgba8(&mut avatar, bg);
                let cell = RgbaImage::from_raw(cell_w, cell_h, rgba).unwrap();
                imageops::overlay(&mut strip_side, &cell, (slot as u32 * cell_w) as i64, 0);
            }
        }

        sheet_front.save(&args.out)?;
        let side_out = args.out.with_file_name(format!(
            "{}_side.png",
            args.out.file_stem().and_then(|s| s.to_str()).unwrap_or("sling_inspect")
        ));
        strip_side.save(&side_out)?;

        let transit_back_sec = transit_back_frames as f32 / 60.0;
        let transit_front_sec = transit_front_frames as f32 / 60.0;
        println!(
            "sling-inspect (540 causal 60FPS frames): s_back={:.3} (grip={:.2}, transit={:.2}s) -> s_front={:.3} (grip={:.2}, transit={:.2}s) | max_finger_strap_gap_mm={:.1} | max_step_deg(RU={:.2}, RL={:.2}, RH={:.2}, LU={:.2}, LL={:.2}) | raw_max_ru_step={:.2}deg | max_r_hand_z_sp={:.3}m | R_elbow=[{:.1}, {:.1}]deg | R_twist_max={:.1}deg | kt_pen={:.4} | arm_arm={:.4} | sleeve_arm={:.4} | sleeve_torso={:.4} | skirt_leg={:.4}",
            s_mid_back, max_grip_back, transit_back_sec, avatar.strap_phys.s, max_grip_front, transit_front_sec, max_finger_strap_gap_mm,
            max_step[0], max_step[1], max_step[2], max_step[3], max_step[4],
            raw_max_ru_step, max_r_hand_z_sp,
            min_r_elbow, max_r_elbow, max_r_twist,
            peak.max_keytar_pen(), peak.arm_arm, peak.sleeve_arm, peak.sleeve_torso_head, peak.skirt_leg
        );
        println!("Saved front storyboard -> {} | side -> {}", args.out.display(), side_out.display());

        if s_mid_back < 0.95 || max_grip_back < 0.40 || transit_back_sec < 0.80 {
            anyhow::bail!("sling-inspect causal Back failed: s_mid_back={s_mid_back:.3}, max_grip_back={max_grip_back:.2}, transit={transit_back_sec:.2}s");
        }
        if avatar.strap_phys.s > 0.05 || max_grip_front < 0.40 || transit_front_sec < 0.80 {
            anyhow::bail!("sling-inspect causal Front failed: s_end={:.3}, max_grip_front={max_grip_front:.2}, transit={transit_front_sec:.2}s", avatar.strap_phys.s);
        }
        if max_finger_strap_gap_mm > 30.0 {
            anyhow::bail!("sling-inspect finger-to-strap gap too large: {max_finger_strap_gap_mm:.1}mm > 30.0mm");
        }
        if max_step[0] > 5.0 || max_step[1] > 5.0 || max_step[3] > 5.0 || max_step[4] > 5.0 {
            anyhow::bail!("sling-inspect failed smoothness gate: max_step={:?}", max_step);
        }
        if peak.max_keytar_pen() > 0.0005 || peak.arm_arm > 0.0020 || peak.sleeve_arm > 0.0020 || peak.sleeve_torso_head > 0.0020 || peak.skirt_leg > 0.0030 {
            anyhow::bail!("sling-inspect failed collision gate: {:?}", peak);
        }
        return Ok(());
    }

    if args.mode == "sim-audit" {
        let raw_json = std::fs::read_to_string(&args.preview_json)?;
        let clips_map: HashMap<String, serde_json::Value> = serde_json::from_str(&raw_json)?;
        let mut spring_bones = spring_bone::SpringBoneSim::from_vrm(&avatar);
        let mut motion_player = motion::MotionPlayer::new();

        avatar.root_yaw = std::f32::consts::PI;
        avatar.apply_natural_pose(0.0, false, 0.0, 0.0);
        avatar.update_global_poses();
        avatar.resolve_arm_keytar_collisions();
        spring_bones.reset(&avatar);
        avatar.step_cloth(1.0 / 60.0, true);

        let snap_frames = [55usize, 148, 250, 325, 425];
        let mut strip = RgbaImage::new(5 * cell_w, cell_h);
        let mut peak = vrm::SimCollisionReport::default();
        let dt = 1.0 / 60.0_f32;

        for f in 0..480usize {
            match f {
                30 => {
                    if let Some(c) = clips_map.get("wave").and_then(motion::MotionClip::from_json_value) {
                        motion_player.start_clip(c);
                    }
                }
                75 => {
                    if let Some(c) = clips_map.get("happy").and_then(motion::MotionClip::from_json_value) {
                        motion_player.start_clip(c);
                    }
                }
                120 => {
                    avatar.set_keytar_mode(KeytarMode::Back);
                    if let Some(c) = clips_map.get("sling_keytar_back").and_then(motion::MotionClip::from_json_value) {
                        motion_player.start_clip(c);
                    }
                }
                210 => {
                    if let Some(c) = clips_map.get("dance_groove").and_then(motion::MotionClip::from_json_value) {
                        motion_player.start_clip(c);
                    }
                }
                270 => {
                    if let Some(c) = clips_map.get("clap_sway").and_then(motion::MotionClip::from_json_value) {
                        motion_player.start_clip(c);
                    }
                }
                330 => {
                    if let Some(c) = clips_map.get("dance_salsa").and_then(motion::MotionClip::from_json_value) {
                        motion_player.start_clip(c);
                    }
                }
                390 => {
                    avatar.set_keytar_mode(KeytarMode::Front);
                    if let Some(c) = clips_map.get("sling_keytar_front").and_then(motion::MotionClip::from_json_value) {
                        motion_player.start_clip(c);
                    }
                }
                _ => {}
            }

            let t_sec = f as f32 * dt;
            avatar.root_pos = Vec3::ZERO;
            avatar.root_yaw = std::f32::consts::PI;
            avatar.apply_natural_pose(t_sec, false, 0.0, 0.0);
            motion_player.update(&mut avatar, dt, false, false);
            avatar.update_global_poses();
            avatar.step_keytar_strap_physics(dt);
            avatar.resolve_arm_keytar_collisions();
            avatar.smooth_arm_post_solve(dt);
            avatar.enforce_post_smooth_strap_grip();
            avatar.resolve_arm_keytar_post_smooth();
            avatar.refresh_strap_pinch_points();
            let kt_m = avatar.keytar_mode;
            spring_bones.step(&mut avatar, dt, kt_m);
            avatar.step_cloth(dt, false);
            avatar.ground_feet_to_floor();
            avatar.evaluate_world_vertices();

            let rep = avatar.audit_all_collisions();
            peak.merge_max(&rep);

            if let Some(slot) = snap_frames.iter().position(|&sf| sf == f) {
                let rgba = renderer.render_rgba8(&mut avatar, bg);
                let cell = RgbaImage::from_raw(cell_w, cell_h, rgba).unwrap();
                imageops::overlay(&mut strip, &cell, (slot as u32 * cell_w) as i64, 0);
            }
        }
        strip.save(&args.out)?;
        println!(
            "sim-audit (480 live 60FPS frames): hands_arms_kt={:.4} m | torso_clothes_kt={:.4} m | wide_sleeves_kt={:.4} m | skirt_kt={:.4} m | foxtail_kt={:.4} m | arm_arm={:.4} m | sleeve_arm={:.4} m | saved -> {}",
            peak.hands_arms_kt,
            peak.torso_clothes_kt,
            peak.wide_sleeves_kt,
            peak.skirt_kt,
            peak.foxtail_kt,
            peak.arm_arm,
            peak.sleeve_arm,
            args.out.display()
        );
        if peak.max_keytar_pen() > 0.002 || peak.arm_arm > 0.002 || peak.sleeve_arm > 0.002 {
            anyhow::bail!("sim-audit failed collision gate: {:?}", peak);
        }
        return Ok(());
    }

    if args.mode == "capture-v5-obs" {
        use std::io::Write;
        let clips_path = args.clips.as_ref().unwrap_or(&args.preview_json);
        let out_dir = args
            .out_dir
            .clone()
            .unwrap_or_else(|| PathBuf::from("../motion-jepa/data/v5_obs"));
        std::fs::create_dir_all(&out_dir)?;

        #[derive(serde::Deserialize)]
        struct CaptureEp {
            id: String,
            intent: String,
            #[serde(default)]
            init_s: f32,
            clip: serde_json::Value,
        }

        let raw = std::fs::read_to_string(clips_path)?;
        let eps: Vec<CaptureEp> = serde_json::from_str(&raw)?;
        let mut spring_bones = spring_bone::SpringBoneSim::from_vrm(&avatar);
        let mut motion_player = motion::MotionPlayer::new();
        let mut meta_list = Vec::with_capacity(eps.len());

        for ep in &eps {
            motion_player.stop(&mut avatar);
            let s0 = ep.init_s.clamp(0.0, 1.0);
            avatar.set_keytar_mode(if s0 > 0.5 {
                KeytarMode::Back
            } else {
                KeytarMode::Front
            });
            avatar.strap_phys = vrm::KeytarStrapPhysics {
                s: s0,
                ..Default::default()
            };
            avatar.keytar_sling_t = s0;
            avatar.keytar_sling_target = s0;
            avatar.root_pos = Vec3::ZERO;
            avatar.root_yaw = std::f32::consts::PI;
            avatar.apply_natural_pose(0.0, false, 0.0, 0.0);
            avatar.update_global_poses();
            avatar.resolve_arm_keytar_collisions();
            avatar.reset_arm_smoother();
            avatar.smooth_arm_post_solve(0.0);
            spring_bones.reset(&avatar);
            avatar.step_cloth(1.0 / 60.0, true);

            let Some(clip) = motion::MotionClip::from_json_value(&ep.clip) else {
                continue;
            };
            let n_30fps = ((clip.frames.len() as f32) * (30.0 / clip.fps.max(1.0))).round() as usize;
            let n_30fps = n_30fps.clamp(16, 180);
            motion_player.start_clip(clip);

            let out_bin = out_dir.join(format!("{}.obs.bin", ep.id));
            let mut f_out = std::io::BufWriter::new(std::fs::File::create(&out_bin)?);
            f_out.write_all(&(n_30fps as u32).to_le_bytes())?;

            let mut tactile_all = Vec::with_capacity(n_30fps * obs_stream::OBS_TACTILE_DIM * 4);
            let mut front_all = Vec::with_capacity(n_30fps * obs_stream::OBS_RGB_BYTES);
            let mut side_all = Vec::with_capacity(n_30fps * obs_stream::OBS_RGB_BYTES);

            let dt60 = 1.0 / 60.0_f32;
            for step30 in 0..n_30fps {
                for sub in 0..2 {
                    let t_sec = (step30 * 2 + sub) as f32 * dt60;
                    avatar.root_pos = Vec3::ZERO;
                    avatar.root_yaw = std::f32::consts::PI;
                    avatar.apply_natural_pose(t_sec, false, 0.0, 0.0);
                    motion_player.update(&mut avatar, dt60, false, false);
                    avatar.update_global_poses();
                    avatar.step_keytar_strap_physics(dt60);
                    avatar.resolve_arm_keytar_collisions();
                    avatar.smooth_arm_post_solve(dt60);
                    avatar.enforce_post_smooth_strap_grip();
            avatar.resolve_arm_keytar_post_smooth();
            avatar.refresh_strap_pinch_points();
                    let kt_m = avatar.keytar_mode;
                    spring_bones.step(&mut avatar, dt60, kt_m);
                    avatar.step_cloth(dt60, false);
                    avatar.ground_feet_to_floor();
                }
                avatar.evaluate_world_vertices();
                let tac = avatar.extract_tactile_obs_16();
                let (fr, sd) = renderer.render_dual_view_rgb128(&mut avatar);
                for &v in &tac {
                    tactile_all.extend_from_slice(&v.to_le_bytes());
                }
                front_all.extend_from_slice(&fr);
                side_all.extend_from_slice(&sd);
            }
            f_out.write_all(&tactile_all)?;
            f_out.write_all(&front_all)?;
            f_out.write_all(&side_all)?;
            f_out.flush()?;

            meta_list.push(serde_json::json!({
                "id": ep.id,
                "intent": ep.intent,
                "init_s": s0,
                "end_s": avatar.strap_phys.s,
                "n_frames": n_30fps,
                "obs_file": format!("{}.obs.bin", ep.id),
            }));
        }

        let meta_path = out_dir.join("meta.json");
        std::fs::write(&meta_path, serde_json::to_string_pretty(&meta_list)?)?;
        println!(
            "capture-v5-obs: captured {} episodes -> {}",
            meta_list.len(),
            out_dir.display()
        );
        return Ok(());
    }

    if args.mode == "closed-loop-sim" {
        use glam::Quat;
        use std::io::{BufRead, Write};

        let mut spring_bones = spring_bone::SpringBoneSim::from_vrm(&avatar);
        let mut motion_player = motion::MotionPlayer::new();
        let mut obs_seq = 1u64;
        let mut sim_time_sec = 0.0_f32;
        let mut prev_arm_q: [Option<Quat>; 5] = [None; 5];
        let arm_keys = ["RightUpperArm", "RightLowerArm", "RightHand", "LeftUpperArm", "LeftLowerArm"];
        let dt = 1.0 / 60.0_f32;

        let write_shm = |av: &mut VrmAvatar, seq: &mut u64| -> Result<[f32; obs_stream::OBS_TACTILE_DIM]> {
            av.evaluate_world_vertices();
            let tac = av.extract_tactile_obs_16();
            let quats = av.extract_vrm_bone_quats_22();
            let (fr, sd) = renderer.render_dual_view_rgb128(av);
            let km = match av.keytar_mode {
                KeytarMode::Front => 0,
                KeytarMode::Back => 1,
                KeytarMode::Hidden => 2,
                KeytarMode::Stand => 3,
            };
            obs_stream::write_obs_packet(
                std::path::Path::new(obs_stream::OBS_SHM_PATH),
                *seq,
                km,
                &tac,
                &quats,
                &fr,
                &sd,
            )?;
            *seq += 1;
            Ok(tac)
        };

        let stdin = std::io::stdin();
        let mut stdout = std::io::stdout();
        for line_res in stdin.lock().lines() {
            let line = line_res?;
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let cmd_val: serde_json::Value = serde_json::from_str(trimmed)?;
            let cmd = cmd_val.get("cmd").and_then(|v| v.as_str()).unwrap_or("");
            match cmd {
                "quit" => {
                    writeln!(stdout, "{{\"ok\":true}}")?;
                    stdout.flush()?;
                    break;
                }
                "reset" => {
                    let s0 = cmd_val.get("s").and_then(|v| v.as_f64()).unwrap_or(0.0) as f32;
                    let s0 = s0.clamp(0.0, 1.0);
                    motion_player.stop(&mut avatar);
                    avatar.set_keytar_mode(if s0 > 0.5 { KeytarMode::Back } else { KeytarMode::Front });
                    avatar.strap_phys = vrm::KeytarStrapPhysics { s: s0, ..Default::default() };
                    avatar.keytar_sling_t = s0;
                    avatar.keytar_sling_target = s0;
                    sim_time_sec = 0.0;
                    prev_arm_q = [None; 5];
                    avatar.root_pos = Vec3::ZERO;
                    avatar.root_yaw = std::f32::consts::PI;
                    avatar.apply_natural_pose(0.0, false, 0.0, 0.0);
                    avatar.update_global_poses();
                    avatar.resolve_arm_keytar_collisions();
                    avatar.reset_arm_smoother();
                    avatar.smooth_arm_post_solve(0.0);
                    spring_bones.reset(&avatar);
                    avatar.step_cloth(dt, true);
                    let tac = write_shm(&mut avatar, &mut obs_seq)?;
                    let resp = serde_json::json!({
                        "ok": true,
                        "s": avatar.strap_phys.s,
                        "tactile": tac.to_vec(),
                    });
                    writeln!(stdout, "{resp}")?;
                    stdout.flush()?;
                }
                "perturb" => {
                    let s_new = cmd_val.get("s").and_then(|v| v.as_f64()).unwrap_or(0.2) as f32;
                    let s_new = s_new.clamp(0.0, 1.0);
                    avatar.strap_phys.s = s_new;
                    avatar.strap_phys.s_vel = 0.0;
                    avatar.strap_phys.release_lock_t = 0.0;
                    avatar.keytar_sling_t = s_new;
                    avatar.keytar_sling_target = s_new;
                    avatar.keytar_mode = if s_new > 0.5 { KeytarMode::Back } else { KeytarMode::Front };
                    avatar.update_global_poses();
                    let tac = write_shm(&mut avatar, &mut obs_seq)?;
                    let resp = serde_json::json!({
                        "ok": true,
                        "s": avatar.strap_phys.s,
                        "tactile": tac.to_vec(),
                    });
                    writeln!(stdout, "{resp}")?;
                    stdout.flush()?;
                }
                "step_chunk" => {
                    let sim_frames = cmd_val.get("sim_frames").and_then(|v| v.as_u64()).unwrap_or(24) as usize;
                    if let Some(clip_v) = cmd_val.get("clip") {
                        if let Some(clip) = motion::MotionClip::from_json_value(clip_v) {
                            if clip.closed_loop && motion_player.is_active() {
                                motion_player.push_closed_loop_chunk(clip);
                            } else {
                                motion_player.start_clip(clip);
                            }
                        }
                    }
                    let mut peak = vrm::SimCollisionReport::default();
                    let mut max_step_deg = 0.0_f32;
                    for _ in 0..sim_frames {
                        sim_time_sec += dt;
                        avatar.root_pos = Vec3::ZERO;
                        avatar.root_yaw = std::f32::consts::PI;
                        avatar.apply_natural_pose(sim_time_sec, false, 0.0, 0.0);
                        motion_player.update(&mut avatar, dt, false, false);
                        avatar.update_global_poses();
                        avatar.step_keytar_strap_physics(dt);
                        avatar.resolve_arm_keytar_collisions();
                        avatar.smooth_arm_post_solve(dt);
                        avatar.enforce_post_smooth_strap_grip();
            avatar.resolve_arm_keytar_post_smooth();
            avatar.refresh_strap_pinch_points();
                        let kt_m = avatar.keytar_mode;
                        spring_bones.step(&mut avatar, dt, kt_m);
                        avatar.step_cloth(dt, false);
                        avatar.ground_feet_to_floor();
                        avatar.evaluate_world_vertices();
                        let rep = avatar.audit_all_collisions();
                        peak.merge_max(&rep);
                        for (k, bname) in arm_keys.iter().enumerate() {
                            if let Some(&idx) = avatar.bone_idx.get(*bname) {
                                let q = avatar.node_r[idx].normalize();
                                if let Some(pq) = prev_arm_q[k] {
                                    max_step_deg = max_step_deg.max(pq.angle_between(q).to_degrees());
                                }
                                prev_arm_q[k] = Some(q);
                            }
                        }
                    }
                    let tac = write_shm(&mut avatar, &mut obs_seq)?;
                    if let Some(png_path) = cmd_val.get("out_frame_png").and_then(|v| v.as_str()) {
                        if !png_path.is_empty() {
                            let rgba = renderer.render_rgba8(&mut avatar, bg);
                            if let Some(img) = RgbaImage::from_raw(cell_w, cell_h, rgba) {
                                let _ = img.save(png_path);
                            }
                        }
                    }
                    let resp = serde_json::json!({
                        "ok": true,
                        "s": avatar.strap_phys.s,
                        "tactile": tac.to_vec(),
                        "max_step_deg": max_step_deg,
                        "max_audit": {
                            "hands_arms_kt": peak.hands_arms_kt,
                            "arm_arm": peak.arm_arm,
                            "sleeve_arm": peak.sleeve_arm,
                            "sleeve_torso_head": peak.sleeve_torso_head,
                            "skirt_leg": peak.skirt_leg,
                        }
                    });
                    writeln!(stdout, "{resp}")?;
                    stdout.flush()?;
                }
                _ => {
                    writeln!(stdout, "{{\"ok\":false,\"error\":\"unknown cmd\"}}")?;
                    stdout.flush()?;
                }
            }
        }
        return Ok(());
    }

    if args.mode == "lift-test" {
        use glam::Quat;
        let mut spring_bones = spring_bone::SpringBoneSim::from_vrm(&avatar);
        avatar.root_yaw = std::f32::consts::PI;
        avatar.apply_natural_pose(0.0, false, 0.0, 0.0);
        avatar.update_global_poses();
        avatar.resolve_arm_keytar_collisions();
        spring_bones.reset(&avatar);
        avatar.step_cloth(1.0 / 60.0, true);

        let snap_frames = [0usize, 20, 40, 60, 85];
        let mut strip = RgbaImage::new(5 * cell_w, cell_h);
        let mut y_frame0 = 0.0_f32;
        let mut y_frame45 = 0.0_f32;
        let mut max_arm = 0.0_f32;
        let mut max_kt = 0.0_f32;
        let mut max_edge_kt = 0.0_f32;
        let mut mean_drape_sum = 0.0_f32;
        let mut max_drape_peak = 0.0_f32;

        for f in 0..90usize {
            let phase = (f as f32 / 45.0).min(2.0);
            let lift = if phase <= 1.0 {
                let t = phase;
                t * t * (3.0 - 2.0 * t)
            } else {
                let t = 2.0 - phase;
                t * t * (3.0 - 2.0 * t)
            };
            avatar.apply_natural_pose(f as f32 / 60.0, false, 0.0, 0.0);
            let arm_z = 68.0 - 118.0 * lift; // 68 deg down -> -50 deg raised!
            let elbow_y = -16.0 - 54.0 * lift;
            avatar.blend_bone_skel_rotation(
                "LeftUpperArm",
                Quat::from_rotation_x((8.0 + 18.0 * lift).to_radians())
                    * Quat::from_rotation_z(arm_z.to_radians()),
                1.0,
            );
            avatar.blend_bone_skel_rotation(
                "RightUpperArm",
                Quat::from_rotation_x((8.0 + 18.0 * lift).to_radians())
                    * Quat::from_rotation_z((-arm_z).to_radians()),
                1.0,
            );
            avatar.blend_bone_skel_rotation("LeftLowerArm", Quat::from_rotation_y(elbow_y.to_radians()), 1.0);
            avatar.blend_bone_skel_rotation("RightLowerArm", Quat::from_rotation_y((-elbow_y).to_radians()), 1.0);

            avatar.update_global_poses();
            avatar.resolve_arm_keytar_collisions();
            spring_bones.step(&mut avatar, 1.0 / 60.0, kt_mode);
            avatar.step_cloth(1.0 / 60.0, false); // Continuous live physics (no reset!)

            let snap_slot = snap_frames.iter().position(|&sf| sf == f);
            let need_eval = snap_slot.is_some() || avatar.sleeve_sim.is_none();
            if need_eval {
                avatar.evaluate_world_vertices();
            }

            if let Some(sim) = avatar.sleeve_sim.as_ref() {
                let mut sum_y = 0.0_f32;
                let mut cnt = 0usize;
                for p in 0..sim.n_part {
                    if sim.rest_pos[p].x.abs() > 0.30 {
                        sum_y += sim.pos[p].y;
                        cnt += 1;
                    }
                }
                let avg_y = if cnt > 0 { sum_y / cnt as f32 } else { 0.0 };
                if f == 0 {
                    y_frame0 = avg_y;
                } else if f == 45 {
                    y_frame45 = avg_y;
                }
                let sc = avatar.build_cloth_colliders(true);
                let pen = sim.measure_max_penetration(&sc);
                max_arm = max_arm.max(pen[0]);
                max_kt = max_kt.max(pen[2]);
                max_edge_kt = max_edge_kt.max(pen[4]);
                let soft = sim.measure_softness();
                mean_drape_sum += soft[0];
                max_drape_peak = max_drape_peak.max(soft[1]);
            } else if let Some(sl_prim) = avatar.primitives.iter().find(|p| p.mesh_name == "IrohaWideSleeves") {
                max_kt = max_kt.max(avatar.measure_sleeve_keytar_penetration());
                let mut sum_y = 0.0_f32;
                let mut cnt = 0usize;
                for (i, rp) in sl_prim.rest_pos.iter().enumerate() {
                    if rp.x.abs() > 0.30 {
                        sum_y += sl_prim.dyn_verts[i].pos[1];
                        cnt += 1;
                    }
                }
                let avg_y = if cnt > 0 { sum_y / cnt as f32 } else { 0.0 };
                if f == 0 {
                    y_frame0 = avg_y;
                } else if f == 45 {
                    y_frame45 = avg_y;
                }
            }

            if let Some(slot) = snap_slot {
                let rgba = renderer.render_rgba8(&mut avatar, bg);
                let cell = RgbaImage::from_raw(cell_w, cell_h, rgba).unwrap();
                imageops::overlay(&mut strip, &cell, (slot as u32 * cell_w) as i64, 0);
            }
        }
        strip.save(&args.out)?;
        println!(
            "lift-test (90 live frames, reset_cloth=false): sleeve_y_lift={:.4} m (f0={:.3} -> f45={:.3}) | max_arm_pen={:.4} | max_kt={:.4} | max_edge_kt={:.4} | mean_drape={:.4} | max_drape={:.4} | saved -> {}",
            y_frame45 - y_frame0,
            y_frame0,
            y_frame45,
            max_arm,
            max_kt,
            max_edge_kt,
            mean_drape_sum / 90.0,
            max_drape_peak,
            args.out.display()
        );
        return Ok(());
    }

    // 4x5 Contact Sheet mode
    let raw_json = std::fs::read_to_string(&args.preview_json)?;
    let data: HashMap<String, Vec<Keyframe>> = serde_json::from_str(&raw_json)?;
    let order = ["dance_groove", "wave", "walk", "clap_sway"];
    let mut sheet = RgbaImage::new(5 * cell_w, 4 * cell_h);

    let mut cloth_us = 0.0_f64;
    let mut render_us = 0.0_f64;
    let mut frames = 0usize;
    let mut max_pen_before = 0.0_f32;
    let mut max_pen_after = 0.0_f32;
    let mut max_arm = 0.0_f32;
    let mut max_torso = 0.0_f32;
    let mut max_kt = 0.0_f32;
    let mut max_edge_kt = 0.0_f32;
    let mut max_leg = 0.0_f32;
    let mut mean_drape_sum = 0.0_f32;
    let mut max_drape_peak = 0.0_f32;
    let mut max_stretch_err = 0.0_f32;

    let mut spring_bones = spring_bone::SpringBoneSim::from_vrm(&avatar);

    for (row_i, intent) in order.iter().enumerate() {
        let Some(kfs) = data.get(*intent) else { continue };
        for col_i in 0..5.min(kfs.len()) {
            let (pb, pa) = avatar.apply_jepa_keyframe(intent, &kfs[col_i], true);
            max_pen_before = max_pen_before.max(pb);
            max_pen_after = max_pen_after.max(pa);

            spring_bones.reset(&avatar);
            for _ in 0..30 {
                spring_bones.step(&mut avatar, 1.0 / 60.0, kt_mode);
            }

            let tc0 = Instant::now();
            avatar.step_cloth(1.0 / 60.0, false);
            cloth_us += tc0.elapsed().as_secs_f64() * 1e6;

            if let Some(sim) = avatar.sleeve_sim.as_ref() {
                let sc = avatar.build_cloth_colliders(true);
                let pen = sim.measure_max_penetration(&sc);
                max_arm = max_arm.max(pen[0]);
                max_torso = max_torso.max(pen[1]);
                max_kt = max_kt.max(pen[2]);
                max_edge_kt = max_edge_kt.max(pen[4]);
                let soft = sim.measure_softness();
                mean_drape_sum += soft[0];
                max_drape_peak = max_drape_peak.max(soft[1]);
                max_stretch_err = max_stretch_err.max(soft[2]);
            }
            if let Some(sim) = avatar.skirt_sim.as_ref() {
                let kc = avatar.build_cloth_colliders(false);
                let pen = sim.measure_max_penetration(&kc);
                max_leg = max_leg.max(pen[3]);
            }

            let tr0 = Instant::now();
            avatar.evaluate_world_vertices();
            max_kt = max_kt.max(avatar.measure_sleeve_keytar_penetration());
            let rgba = renderer.render_rgba8(&mut avatar, bg);
            render_us += tr0.elapsed().as_secs_f64() * 1e6;
            frames += 1;

            let cell_img = RgbaImage::from_raw(cell_w, cell_h, rgba).unwrap();
            imageops::replace(&mut sheet, &cell_img, (col_i as u32 * cell_w) as i64, (row_i as u32 * cell_h) as i64);
        }
    }

    sheet.save(&args.out)?;
    let n = frames.max(1) as f64;
    println!("Adapter: {}", renderer.adapter_name);
    println!("Keytar arm clearance: max_pen_before={:.4}, max_pen_after={:.4}", max_pen_before, max_pen_after);
    println!(
        "Cloth pen: arm={:.4}, torso={:.4}, keytar={:.4}, edge_keytar={:.4}, skirt_leg={:.4}",
        max_arm, max_torso, max_kt, max_edge_kt, max_leg
    );
    println!(
        "Cloth softness: mean_drape={:.4}, max_drape={:.4}, stretch_err={:.4}",
        mean_drape_sum / frames.max(1) as f32,
        max_drape_peak,
        max_stretch_err
    );
    println!(
        "avatar-rust avg: cloth={:.2} ms/frame | skin+wgpu_render={:.2} ms/frame | Peak RSS={:.1} MB",
        (cloth_us / n) / 1000.0,
        (render_us / n) / 1000.0,
        read_peak_rss_mb()
    );
    println!("Saved -> {} ({}x{})", args.out.display(), sheet.width(), sheet.height());
    Ok(())
}

fn run_studio_stream(args: &Args, kt_mode: KeytarMode) -> Result<()> {
    let mut avatar = VrmAvatar::load(
        &args.model,
        if args.keytar.as_os_str().is_empty() { None } else { Some(&args.keytar) },
        if args.accessories.as_os_str().is_empty() { None } else { Some(&args.accessories) },
        kt_mode,
    )?;
    let w = if args.width >= 320 { args.width } else { 1280 };
    let h = if args.height >= 240 { args.height } else { 860 };
    let renderer = WgpuRenderer::new(&avatar, w, h)?;
    let mut spring_bones = spring_bone::SpringBoneSim::from_vrm(&avatar);
    let mut motion_player = motion::MotionPlayer::new();
    let mut phys_params = physics::PhysicsParams::default();
    let mut body_sim = physics::ArticulatedBodySim::new(&avatar);
    let daemon = daemon_client::DaemonClient::connect(args.ws_url.clone(), args.api_base_url.clone());

    let frame_path = PathBuf::from("/dev/shm/iroha_studio_frame.jpg");
    let frame_tmp = PathBuf::from("/dev/shm/iroha_studio_frame.jpg.tmp");
    let state_path = PathBuf::from("/dev/shm/iroha_studio_state.json");
    let state_tmp = PathBuf::from("/dev/shm/iroha_studio_state.json.tmp");
    let obs_path = PathBuf::from(obs_stream::OBS_SHM_PATH);

    let bg = Vec4::new(0.941, 0.961, 0.949, 1.0); // #F0F5F2 AetherLab stage
    let target = Vec3::new(0.0, 0.0, 0.84);
    let mut cam_yaw: f32 = 0.0;
    let mut cam_pitch: f32 = 0.14;
    let mut cam_dist: f32 = 2.75;
    let mut cam_follow_xy = glam::Vec2::ZERO;
    let mut breath_time: f32 = 0.0;
    let mut last_frame = Instant::now();
    let mut obs_seq: u64 = 0;
    let mut frame_idx: u64 = 0;
    let mut last_intent = String::from("idle");
    let mut is_blinking = false;
    let mut blink_progress: f32 = 0.0;
    let mut blink_cooldown: f32 = 2.6;
    let mut blink_count: u32 = 0;

    avatar.root_yaw = std::f32::consts::PI;
    avatar.set_emotion("neutral");
    avatar.apply_natural_pose(0.0, false, 0.0, 0.0);
    avatar.update_global_poses();
    spring_bones.reset(&avatar);
    avatar.step_cloth(1.0 / 60.0, true);

    loop {
        let now = Instant::now();
        let dt = (now - last_frame).as_secs_f32().clamp(0.004, 0.08);
        last_frame = now;
        breath_time += dt;

        let mut cam_dirty = false;
        while let Some(ev) = daemon.try_recv() {
            match ev {
                daemon_client::DaemonEvent::KeytarMode(mode) => {
                    avatar.set_keytar_mode(mode);
                }
                daemon_client::DaemonEvent::StudioCamera { yaw, pitch, dist } => {
                    cam_yaw = yaw;
                    cam_pitch = pitch.clamp(-0.65, 0.85);
                    cam_dist = dist.clamp(1.1, 4.0);
                    cam_dirty = true;
                }
                daemon_client::DaemonEvent::StudioPhysics(p) => {
                    phys_params = p.sanitized();
                    cam_dirty = true;
                }
                daemon_client::DaemonEvent::StudioImpulse { kind, magnitude } => {
                    match kind.as_str() {
                        "drop" => body_sim.apply_drop_test(0.35 * magnitude.clamp(0.3, 2.0)),
                        "push_x" => body_sim.apply_push_impulse(Vec3::new(38.0 * magnitude.clamp(-2.0, 2.0), 0.0, 0.0)),
                        "push_y" | "push_z" => body_sim.apply_push_impulse(Vec3::new(0.0, 38.0 * magnitude.clamp(-2.0, 2.0), 0.0)),
                        "reset" => body_sim.reset(&avatar),
                        _ => {}
                    }
                    cam_dirty = true;
                }
                daemon_client::DaemonEvent::Motion(clip) => {
                    last_intent = clip.intent.clone();
                    if clip.closed_loop {
                        motion_player.push_closed_loop_chunk(clip);
                    } else {
                        motion_player.start_clip(clip);
                    }
                }
                daemon_client::DaemonEvent::Speak { emotion, .. } => {
                    avatar.set_emotion(&emotion);
                }
                _ => {}
            }
        }

        avatar.root_pos = Vec3::ZERO;
        avatar.root_yaw = std::f32::consts::PI;
        avatar.apply_natural_pose(breath_time, false, 0.0, 0.0);
        if is_blinking {
            blink_progress += dt * 9.5;
            let bw = blink_progress.min(std::f32::consts::PI).sin();
            avatar.set_blink(bw);
            if blink_progress >= std::f32::consts::PI {
                is_blinking = false;
                avatar.set_blink(0.0);
                blink_count = blink_count.wrapping_add(1);
                blink_cooldown = if blink_count % 4 == 0 {
                    0.22
                } else {
                    2.5 + (breath_time * 7.3).sin().abs() * 2.8
                };
            }
        } else {
            blink_cooldown -= dt;
            if blink_cooldown <= 0.0 {
                is_blinking = true;
                blink_progress = 0.0;
            }
        }
        let motion_running = motion_player.update(&mut avatar, dt, false, false);
        body_sim.step(&mut avatar, dt, &phys_params);
        avatar.step_keytar_strap_physics_with_params(dt, phys_params.gravity, phys_params.keytar_mass);
        avatar.resolve_arm_collisions_for_motion(motion_running);
        avatar.smooth_arm_post_solve_with_rate(dt, if motion_running { 8.0 } else { 2.1 });
        avatar.enforce_post_smooth_strap_grip();
        avatar.resolve_arm_keytar_post_smooth();
        avatar.refresh_strap_pinch_points();
        let kt_m = avatar.keytar_mode;
        spring_bones.step(&mut avatar, dt, kt_m);
        let active = motion_running || avatar.is_keytar_slinging() || cam_dirty || body_sim.is_active();
        avatar.step_cloth_with_substeps(dt, false, if active { Some(6) } else { Some(4) });
        if !phys_params.enabled {
            avatar.ground_feet_to_floor();
        }
        avatar.evaluate_world_vertices();

        let av_xy_zup = glam::Vec2::new(avatar.root_pos.x, -avatar.root_pos.z);
        cam_follow_xy = cam_follow_xy.lerp(av_xy_zup, 1.0 - (-8.0_f32 * dt).exp());
        let follow_target = Vec3::new(cam_follow_xy.x, cam_follow_xy.y, target.z);
        let cam_pos = follow_target
            + Vec3::new(
                cam_dist * cam_yaw.sin() * cam_pitch.cos(),
                -cam_dist * cam_yaw.cos() * cam_pitch.cos(),
                cam_dist * cam_pitch.sin(),
            );
        renderer.set_camera_zup(cam_pos, follow_target, 34.0);

        let (stage_u, depth_lines, xray_lines) =
            body_sim.build_stage_and_overlays(&avatar, &phys_params, bg, motion_player.reference_pose());
        let rgba = renderer.render_rgba8_studio(&mut avatar, bg, &stage_u, &depth_lines, &xray_lines);
        let mut rgb = Vec::with_capacity((w * h * 3) as usize);
        for px in rgba.chunks_exact(4) {
            rgb.extend_from_slice(&px[..3]);
        }
        let mut jpg_buf = Vec::with_capacity(256 * 1024);
        {
            let mut enc = image::codecs::jpeg::JpegEncoder::new_with_quality(&mut jpg_buf, 95);
            enc.encode(&rgb, w, h, image::ExtendedColorType::Rgb8)?;
        }
        std::fs::write(&frame_tmp, &jpg_buf)?;
        std::fs::rename(&frame_tmp, &frame_path)?;

        let tac = avatar.extract_tactile_obs_16();
        if frame_idx % 3 == 0 || active {
            let (front_rgb, side_rgb) = renderer.render_dual_view_rgb128(&mut avatar);
            let bone_quats = [0.0_f32; obs_stream::OBS_BONE_QUATS_DIM];
            let mode_u32 = match avatar.keytar_mode {
                KeytarMode::Front => 0,
                KeytarMode::Back => 1,
                KeytarMode::Hidden => 2,
                KeytarMode::Stand => 3,
            };
            obs_seq = obs_seq.wrapping_add(1);
            let _ = obs_stream::write_obs_packet(&obs_path, obs_seq, mode_u32, &tac, &bone_quats, &front_rgb, &side_rgb);
        }

        let target_fps = if active { 24.0_f64 } else { 15.0_f64 };
        let tel = body_sim.telemetry;
        let round3 = |x: f32| (x * 1000.0).round() / 1000.0;
        let round1 = |x: f32| (x * 10.0).round() / 10.0;
        let ref_err = motion::compute_ref_tracking_error(&avatar, motion_player.reference_pose());
        let ref_compare_json = serde_json::json!({
            "active": ref_err.active,
            "mean_err_cm": round1(ref_err.mean_err_cm),
            "max_err_cm": round1(ref_err.max_err_cm),
            "max_joint": ref_err.max_joint,
            "hips_err_cm": round1(ref_err.hips_err_cm),
            "head_err_cm": round1(ref_err.head_err_cm),
            "hands_err_cm": round1(ref_err.hands_err_cm),
            "feet_err_cm": round1(ref_err.feet_err_cm),
            "root_xz_err_cm": round1(ref_err.root_xz_err_cm),
        });
        let physics_json = serde_json::json!({
            "engine": "Iroha MicroDyn Z-Up (RNEA+CRBA+IMPLICITFAST+PGS)",
            "enabled": phys_params.enabled,
            "hz": round1(tel.physics_hz),
            "total_mass_kg": round1(tel.total_mass_kg),
            "step_us": round1(tel.step_us),
            "memory_kb": round1(tel.memory_kb),
            "pgs_iters": tel.pgs_iters,
            "pgs_residual": round3(tel.pgs_residual),
            "active_contacts": tel.active_contacts,
            "sliding_contacts": tel.sliding_contacts,
            "com": [round3(tel.com.x), round3(tel.com.y), round3(tel.com.z)],
            "grf_left_n": [round1(tel.grf_left.x), round1(tel.grf_left.y), round1(tel.grf_left.z)],
            "grf_right_n": [round1(tel.grf_right.x), round1(tel.grf_right.y), round1(tel.grf_right.z)],
            "grf_left_mag": round1(tel.grf_left.length()),
            "grf_right_mag": round1(tel.grf_right.length()),
            "foot_contact_l": tel.foot_contact_l,
            "foot_contact_r": tel.foot_contact_r,
            "kinetic_energy_j": round3(tel.kinetic_energy_j),
            "peak_torque_nm": round1(tel.peak_torque_nm),
            "com_support_offset_m": round3(tel.com_support_offset_m),
            "kp": phys_params.kp,
            "kd": phys_params.kd,
            "torque_limit": phys_params.torque_limit,
            "gravity": phys_params.gravity,
            "body_mass": phys_params.body_mass,
            "keytar_mass": phys_params.keytar_mass,
            "floor_friction": phys_params.floor_friction,
            "solref_tc": phys_params.solref_tc,
            "show_floor": phys_params.show_floor,
            "show_com": phys_params.show_com,
            "show_forces": phys_params.show_forces,
            "show_skeleton": phys_params.show_skeleton,
            "show_colliders": phys_params.show_colliders,
        });
        let state_json = serde_json::json!({
            "running": true,
            "intent": last_intent,
            "motion_active": motion_running,
            "keytar_mode": avatar.keytar_mode.as_str(),
            "s_param": round3(tac[1]),
            "clearance_l": round3(tac[11]),
            "clearance_r": round3(tac[12]),
            "tension": round3(tac[3]),
            "fps": target_fps,
            "yaw": cam_yaw,
            "pitch": cam_pitch,
            "dist": cam_dist,
            "obs_seq": obs_seq,
            "physics": physics_json,
            "ref_compare": ref_compare_json,
        });
        std::fs::write(&state_tmp, state_json.to_string())?;
        std::fs::rename(&state_tmp, &state_path)?;

        frame_idx = frame_idx.wrapping_add(1);
        let budget = std::time::Duration::from_secs_f64(1.0 / target_fps);
        let elapsed = now.elapsed();
        if elapsed < budget {
            std::thread::sleep(budget - elapsed);
        }
    }
}
