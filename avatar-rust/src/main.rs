mod app;
mod audio;
mod cloth;
mod daemon_client;
mod motion;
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
    #[arg(long, default_value = "../avatar-godot/assets/models/iroha_softcloth.vrm")]
    vrm: PathBuf,
    #[arg(long, default_value = "../avatar-godot/assets/models/iroha_keytar_forma.glb")]
    keytar: PathBuf,
    #[arg(long, default_value = "../avatar-godot/assets/models/iroha_accessories_forma.glb")]
    accessories: PathBuf,
    #[arg(long, default_value = "front")]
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

    if args.mode == "desktop" {
        return app::run_desktop(app::DesktopConfig {
            vrm_path: args.vrm,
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
        &args.vrm,
        Some(args.keytar.as_path()),
        Some(args.accessories.as_path()),
        kt_mode,
    )?;

    let (cell_w, cell_h) = if args.mode == "sheet" {
        (240u32, 320u32)
    } else if args.mode == "lift-test" {
        (300u32, 400u32)
    } else {
        (880u32, 1160u32)
    };
    let renderer = WgpuRenderer::new(&avatar, cell_w, cell_h)?;
    renderer.set_camera(Vec3::new(0.0, 0.92, 2.75), Vec3::new(0.0, 0.85, 0.0), 34.0);
    let bg = Vec4::new(0.10, 0.13, 0.18, 1.0);

    if args.mode == "portrait" {
        let mut spring_bones = spring_bone::SpringBoneSim::from_vrm(&avatar);
        let t0 = Instant::now();
        avatar.root_yaw = std::f32::consts::PI;
        avatar.apply_natural_pose(0.0, false, 0.0, 0.0);
        avatar.update_global_poses();
        avatar.resolve_arm_keytar_collisions();
        spring_bones.reset(&avatar);
        spring_bones.step(&mut avatar, 1.0 / 60.0, kt_mode);
        avatar.step_cloth(1.0 / 60.0, true);
        avatar.ground_feet_to_floor();
        let cloth_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let t1 = Instant::now();
        avatar.evaluate_world_vertices();
        let rgba = renderer.render_rgba8(&avatar, bg);
        let render_ms = t1.elapsed().as_secs_f64() * 1000.0;
        let img = RgbaImage::from_raw(cell_w, cell_h, rgba).unwrap();
        img.save(&args.out)?;
        println!(
            "Adapter: {} | mode=portrait ({}x{}) | settle_cloth={:.2} ms | skin+render={:.2} ms | Peak RSS={:.1} MB | saved -> {}",
            renderer.adapter_name,
            cell_w,
            cell_h,
            cloth_ms,
            render_ms,
            read_peak_rss_mb(),
            args.out.display()
        );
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
            }

            if let Some(slot) = snap_frames.iter().position(|&sf| sf == f) {
                avatar.evaluate_world_vertices();
                let rgba = renderer.render_rgba8(&avatar, bg);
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

    for (row_i, intent) in order.iter().enumerate() {
        let Some(kfs) = data.get(*intent) else { continue };
        for col_i in 0..5.min(kfs.len()) {
            let (pb, pa) = avatar.apply_jepa_keyframe(intent, &kfs[col_i], true);
            max_pen_before = max_pen_before.max(pb);
            max_pen_after = max_pen_after.max(pa);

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
            let rgba = renderer.render_rgba8(&avatar, bg);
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
