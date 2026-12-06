use anyhow::Result;
use glam::Vec3;
use std::path::PathBuf;
use std::time::{Duration, Instant};

use crate::audio::AudioLipSync;
use crate::daemon_client::{AvatarStateCmd, DaemonClient, DaemonEvent};
use crate::motion::MotionPlayer;
use crate::renderer::WgpuRenderer;
use crate::spring_bone::SpringBoneSim;
use crate::ui::OverlayUi;
use crate::vrm::{KeytarMode, VrmAvatar};
use crate::wayland::{WaylandWindow, WindowEvent};

pub struct DesktopConfig {
    pub vrm_path: PathBuf,
    pub keytar_path: Option<PathBuf>,
    pub acc_path: Option<PathBuf>,
    pub keytar_mode: KeytarMode,
    pub width: u32,
    pub height: u32,
    pub margin_left: i32,
    pub margin_top: i32,
    pub ws_url: String,
    pub api_base_url: String,
    pub smoke_frames: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AvatarState {
    Full,
    Docked,
    Speaking,
    Sleep,
}

pub fn read_proc_rss_mb() -> f32 {
    if let Ok(txt) = std::fs::read_to_string("/proc/self/status") {
        for line in txt.lines() {
            if let Some(rest) = line.strip_prefix("VmRSS:") {
                if let Some(kb_str) = rest.split_whitespace().next() {
                    if let Ok(kb) = kb_str.parse::<f32>() {
                        return kb / 1024.0;
                    }
                }
            }
        }
    }
    0.0
}

pub fn run_desktop(cfg: DesktopConfig) -> Result<()> {
    let mut avatar = VrmAvatar::load(
        &cfg.vrm_path,
        cfg.keytar_path.as_deref(),
        cfg.acc_path.as_deref(),
        cfg.keytar_mode,
    )?;

    let mut spring_bones = SpringBoneSim::from_vrm(&avatar);

    let mut window = WaylandWindow::connect(cfg.width, cfg.height, cfg.margin_left, cfg.margin_top)?;
    let (rdh, rwh) = window.raw_handles();
    let (init_w, init_h) = window.size();
    let mut renderer = WgpuRenderer::new_windowed(&mut avatar, rdh, rwh, init_w, init_h)?;

    let mut motion_player = MotionPlayer::new();
    let mut audio_lip_sync = AudioLipSync::new();
    let mut ui = OverlayUi::new();
    let daemon = DaemonClient::connect(cfg.ws_url, cfg.api_base_url);

    // Initial pose + physics settle
    avatar.root_yaw = std::f32::consts::PI;
    avatar.apply_natural_pose(0.0, false, 0.0, 0.0);
    avatar.update_global_poses();
    avatar.resolve_arm_keytar_collisions();
    spring_bones.reset(&avatar);
    avatar.step_cloth(1.0 / 60.0, true);
    avatar.evaluate_desktop_frame();

    let cam_pos = Vec3::new(0.0, 0.91, 2.96);
    let cam_target = Vec3::new(0.0, 0.91, 0.0);
    let cam_fov = 34.0_f32;
    renderer.set_camera(cam_pos, cam_target, cam_fov);

    let mut state = AvatarState::Full;
    let mut workspace_busy = false;
    let mut current_emotion = "neutral".to_string();
    let mut breath_time = 0.0_f32;
    let mut blink_cooldown = 2.5_f32;
    let mut blink_progress = 0.0_f32;
    let mut is_blinking = false;
    let mut post_speak_timer = -1.0_f32;

    let mut slide_x = 0.0_f32;
    let mut slide_from = 0.0_f32;
    let mut slide_target = 0.0_f32;
    let mut slide_t = 1.0_f32;
    let dock_offset_x = -0.58_f32;
    let slide_duration = 0.35_f32;

    let mut cursor_yaw = 0.0_f32;
    let mut cursor_pitch = 0.0_f32;
    let mut is_dragging = false;
    let mut last_region_update = Instant::now() - Duration::from_secs(1);
    let mut last_obs_capture = Instant::now() - Duration::from_secs(2);
    let mut last_frame = Instant::now();

    let mut frame_count = 0_u32;
    let mut total_frame_ms = 0.0_f64;
    let mut wants_keyboard_prev = false;
    let mut pointer_over_ui_prev = false;
    let mut user_yaw_offset = 0.0_f32;
    let mut is_rotating_prev = false;
    let mut chat_grace_until = Instant::now();
    let mut pending_auto_dock = false;

    let apply_state = |next: AvatarState,
                       state: &mut AvatarState,
                       slide_x: f32,
                       slide_from: &mut f32,
                       slide_target: &mut f32,
                       slide_t: &mut f32,
                       motion_player: &mut MotionPlayer,
                       avatar: &mut VrmAvatar,
                       ui: &mut OverlayUi,
                       last_region_update: &mut Instant| {
        *state = next;
        let tgt = match next {
            AvatarState::Full | AvatarState::Speaking => 0.0,
            AvatarState::Docked | AvatarState::Sleep => dock_offset_x,
        };
        if (tgt - *slide_target).abs() > 1e-4 {
            *slide_from = slide_x;
            *slide_target = tgt;
            *slide_t = 0.0;
        }
        if next == AvatarState::Docked || next == AvatarState::Sleep {
            ui.hide_subtitle();
        }
        if next == AvatarState::Sleep {
            motion_player.stop(avatar);
        }
        *last_region_update = Instant::now() - Duration::from_secs(1);
    };

    loop {
        let now = Instant::now();
        let dt = (now - last_frame).as_secs_f32().clamp(0.001, 0.1);
        last_frame = now;

        let target_fps: u32 = if state == AvatarState::Sleep {
            2
        } else if state == AvatarState::Speaking
            || motion_player.is_active()
            || avatar.is_keytar_slinging()
            || is_dragging
            || is_rotating_prev
            || wants_keyboard_prev
            || ui.is_subtitle_scrolling()
        {
            60
        } else if state == AvatarState::Docked {
            8
        } else {
            24
        };
        let frame_budget = Duration::from_secs_f64(1.0 / target_fps as f64);

        // 1. Poll Wayland events (wait up to 2ms when idle to avoid spinning)
        let poll_ms = if cfg.smoke_frames > 0 { 0 } else { 1 };
        let win_events = window.poll_events(poll_ms)?;
        for ev in win_events {
            match ev {
                WindowEvent::Egui(eg) => ui.push_event(eg),
                WindowEvent::PointerMovedNorm(nx, ny) => {
                    if state == AvatarState::Full || state == AvatarState::Speaking {
                        cursor_yaw = ((nx - 0.5) * 0.25).clamp(-0.18, 0.18);
                        cursor_pitch = ((0.3 - ny) * 0.18).clamp(-0.14, 0.14);
                    }
                }
                WindowEvent::DragStart => {
                    is_dragging = true;
                }
                WindowEvent::DragDelta(dx, dy) => {
                    if state == AvatarState::Full || state == AvatarState::Speaking {
                        window.apply_drag_delta(dx, dy);
                    }
                }
                WindowEvent::DragEnd { was_drag } => {
                    is_dragging = false;
                    if !was_drag {
                        if state == AvatarState::Docked {
                            chat_grace_until = Instant::now() + Duration::from_secs(8);
                            pending_auto_dock = false;
                            apply_state(
                                AvatarState::Full,
                                &mut state,
                                slide_x,
                                &mut slide_from,
                                &mut slide_target,
                                &mut slide_t,
                                &mut motion_player,
                                &mut avatar,
                                &mut ui,
                                &mut last_region_update,
                            );
                        } else if state == AvatarState::Full
                            && workspace_busy
                            && !wants_keyboard_prev
                            && !ui.has_draft_text()
                            && !ui.chat_busy
                            && !ui.is_recording
                        {
                            pending_auto_dock = false;
                            apply_state(
                                AvatarState::Docked,
                                &mut state,
                                slide_x,
                                &mut slide_from,
                                &mut slide_target,
                                &mut slide_t,
                                &mut motion_player,
                                &mut avatar,
                                &mut ui,
                                &mut last_region_update,
                            );
                        }
                    }
                }
                WindowEvent::ToggleKeytar => {
                    let next = match avatar.keytar_mode {
                        KeytarMode::Stand => KeytarMode::Front,
                        KeytarMode::Front => KeytarMode::Back,
                        KeytarMode::Back => KeytarMode::Hidden,
                        KeytarMode::Hidden => KeytarMode::Stand,
                    };
                    avatar.set_keytar_mode(next);
                    eprintln!("[iroha-avatar] Keytar mode -> {:?}", next);
                }
                WindowEvent::Escape => {
                    ui.clear_focus();
                    chat_grace_until = Instant::now();
                }
                WindowEvent::CloseRequested => {
                    break;
                }
                WindowEvent::Resized(rw, rh) => {
                    renderer.resize(rw, rh);
                    renderer.set_camera(cam_pos, cam_target, cam_fov);
                }
            }
        }
        if window.is_closed() {
            break;
        }

        let chat_protected = wants_keyboard_prev
            || ui.has_draft_text()
            || ui.has_open_reply_card()
            || ui.chat_busy
            || ui.is_recording
            || ui.is_ime_active()
            || pointer_over_ui_prev
            || Instant::now() < chat_grace_until;

        // 2. Drain daemon WebSocket & HTTP events
        for dev in daemon.drain_events() {
            match dev {
                DaemonEvent::WsConnected(ok) => {
                    eprintln!("[iroha-avatar] daemon ws connected={ok}");
                }
                DaemonEvent::WorkspaceBusy(busy) => {
                    workspace_busy = busy;
                    if !busy {
                        pending_auto_dock = false;
                    }
                    if state == AvatarState::Full || state == AvatarState::Docked {
                        if busy && chat_protected {
                            pending_auto_dock = true;
                        } else {
                            let next = if busy { AvatarState::Docked } else { AvatarState::Full };
                            apply_state(
                                next,
                                &mut state,
                                slide_x,
                                &mut slide_from,
                                &mut slide_target,
                                &mut slide_t,
                                &mut motion_player,
                                &mut avatar,
                                &mut ui,
                                &mut last_region_update,
                            );
                        }
                    }
                }
                DaemonEvent::SetState(cmd) => {
                    let next = match cmd {
                        AvatarStateCmd::Full => AvatarState::Full,
                        AvatarStateCmd::Docked => AvatarState::Docked,
                        AvatarStateCmd::Sleep => AvatarState::Sleep,
                    };
                    apply_state(
                        next,
                        &mut state,
                        slide_x,
                        &mut slide_from,
                        &mut slide_target,
                        &mut slide_t,
                        &mut motion_player,
                        &mut avatar,
                        &mut ui,
                        &mut last_region_update,
                    );
                }
                DaemonEvent::Speak {
                    display_text,
                    emotion,
                    audio_path,
                    duration_hint,
                } => {
                    post_speak_timer = -1.0;
                    current_emotion = emotion;
                    avatar.set_emotion(&current_emotion);
                    apply_state(
                        AvatarState::Speaking,
                        &mut state,
                        slide_x,
                        &mut slide_from,
                        &mut slide_target,
                        &mut slide_t,
                        &mut motion_player,
                        &mut avatar,
                        &mut ui,
                        &mut last_region_update,
                    );
                    ui.show_subtitle(&display_text);
                    audio_lip_sync.speak(&audio_path, duration_hint);
                }
                DaemonEvent::Listening(active) => {
                    ui.is_recording = active;
                }
                DaemonEvent::KeytarMode(mode) => {
                    avatar.set_keytar_mode(mode);
                }
                DaemonEvent::StudioCamera { .. } => {}
                DaemonEvent::Motion(clip) => {
                    if state != AvatarState::Sleep {
                        if clip.closed_loop {
                            motion_player.push_closed_loop_chunk(clip);
                        } else {
                            motion_player.start_clip(clip);
                        }
                    }
                }
                DaemonEvent::ChatReplyDone { ok, error } => {
                    ui.chat_busy = false;
                    if !ok {
                        if let Some(err) = error {
                            ui.show_subtitle(&format!("对话请求失败: {err}"));
                        }
                    }
                }
                DaemonEvent::VoiceActionDone { active, ok, .. } => {
                    if ok {
                        ui.is_recording = active;
                    }
                }
                DaemonEvent::StudioPhysics(_) | DaemonEvent::StudioImpulse { .. } => {}
            }
        }

        // 3. Slide tween
        if slide_t < 1.0 {
            slide_t = (slide_t + dt / slide_duration).min(1.0);
            let inv = 1.0 - slide_t;
            let ease = 1.0 - inv * inv * inv;
            slide_x = slide_from + (slide_target - slide_from) * ease;
        } else {
            slide_x = slide_target;
        }

        // 4. Avatar animation, physics, lip-sync
        let draw_avatar = state != AvatarState::Sleep;
        if draw_avatar {
            breath_time += dt;
            avatar.root_pos = Vec3::new(slide_x, 0.0, 0.0);
            avatar.root_yaw = std::f32::consts::PI;

            avatar.apply_natural_pose(breath_time, state == AvatarState::Speaking, cursor_yaw, cursor_pitch);
            let was_motion = motion_player.is_active();
            let motion_running = motion_player.update(
                &mut avatar,
                dt,
                state == AvatarState::Docked,
                state == AvatarState::Speaking,
            );
            if motion_running {
                // Re-apply horizontal slide offset on top of motion root_pos
                avatar.root_pos.x += slide_x;
            } else if was_motion {
                avatar.set_emotion(&current_emotion);
            }
            avatar.root_yaw += user_yaw_offset;

            avatar.update_global_poses();
            avatar.step_keytar_strap_physics(dt);
            avatar.resolve_arm_keytar_collisions();
            avatar.smooth_arm_post_solve(dt);
            avatar.enforce_post_smooth_strap_grip();
            avatar.resolve_arm_keytar_post_smooth();
            avatar.refresh_strap_pinch_points();
            let kt_mode = avatar.keytar_mode;
            spring_bones.step(&mut avatar, dt, kt_mode);
            let active_phys = motion_running
                || avatar.is_keytar_slinging()
                || is_dragging
                || is_rotating_prev
                || state == AvatarState::Speaking;
            avatar.step_cloth_with_substeps(dt, false, if active_phys { Some(8) } else { Some(4) });

            // Blink
            if is_blinking {
                blink_progress += dt * 9.0;
                let bw = blink_progress.min(std::f32::consts::PI).sin();
                avatar.set_blink(bw);
                if blink_progress >= std::f32::consts::PI {
                    is_blinking = false;
                    avatar.set_blink(0.0);
                    blink_cooldown = 2.4 + ((breath_time * 7.3).sin().abs()) * 2.6;
                }
            } else {
                blink_cooldown -= dt;
                if blink_cooldown <= 0.0 {
                    is_blinking = true;
                    blink_progress = 0.0;
                }
            }

            // Speaking lip-sync
            let (speaking_active, vowels) = audio_lip_sync.update(dt, breath_time, state == AvatarState::Speaking);
            avatar.set_mouth_vowels(vowels[0], vowels[1], vowels[2], vowels[3], vowels[4]);
            if state == AvatarState::Speaking && !speaking_active {
                if post_speak_timer < 0.0 {
                    post_speak_timer = 2.5;
                } else {
                    post_speak_timer -= dt;
                    if post_speak_timer <= 0.0 {
                        post_speak_timer = -1.0;
                        current_emotion = "neutral".to_string();
                        avatar.set_emotion("neutral");
                        ui.hide_subtitle_if_unpinned();
                        let next = if workspace_busy && !chat_protected {
                            pending_auto_dock = false;
                            AvatarState::Docked
                        } else {
                            if workspace_busy {
                                pending_auto_dock = true;
                            }
                            AvatarState::Full
                        };
                        apply_state(
                            next,
                            &mut state,
                            slide_x,
                            &mut slide_from,
                            &mut slide_target,
                            &mut slide_t,
                            &mut motion_player,
                            &mut avatar,
                            &mut ui,
                            &mut last_region_update,
                        );
                    }
                }
            }

            avatar.evaluate_desktop_frame();
        }

        // 5. UI frame
        let (win_w, win_h) = window.size();
        let show_chat_bar = state == AvatarState::Full || state == AvatarState::Speaking;
        let ui_res = ui.run_frame(win_w, win_h, dt, show_chat_bar);
        wants_keyboard_prev = ui_res.wants_keyboard;
        pointer_over_ui_prev = ui_res.pointer_over_ui;
        user_yaw_offset = ui_res.yaw_offset_rad;
        is_rotating_prev = ui_res.is_rotating;
        if ui_res.wants_keyboard || ui.has_draft_text() || ui.is_ime_active() || ui_res.pointer_over_ui {
            chat_grace_until = Instant::now() + Duration::from_secs(3);
        } else if pending_auto_dock && state == AvatarState::Full && workspace_busy && Instant::now() >= chat_grace_until {
            pending_auto_dock = false;
            apply_state(
                AvatarState::Docked,
                &mut state,
                slide_x,
                &mut slide_from,
                &mut slide_target,
                &mut slide_t,
                &mut motion_player,
                &mut avatar,
                &mut ui,
                &mut last_region_update,
            );
        }
        let mut ui_rects = Vec::new();
        if let Some(bar_rect) = ui_res.chat_bar_rect {
            ui_rects.push(bar_rect);
        }
        if let Some(card_rect) = ui_res.reply_card_rect {
            ui_rects.push(card_rect);
        }
        if let Some(rot_rect) = ui_res.rot_bar_rect {
            ui_rects.push(rot_rect);
        }
        window.set_ui_state(
            ui_res.pointer_over_ui,
            ui_res.wants_keyboard,
            ui_res.ime_cursor_rect,
            &ui_rects,
        );

        if let Some(msg) = ui_res.chat_submit {
            ui.chat_busy = true;
            ui.show_subtitle("思考中...");
            daemon.send_chat(msg);
        }
        if ui_res.toggle_voice {
            if ui.is_recording {
                daemon.stop_voice();
            } else {
                daemon.start_voice();
            }
        }

        // 6. Render & present (on-demand 10 Hz during closed-loop/sling, ~0.83 Hz idle heartbeat)
        let obs_interval = if motion_player.is_closed_loop_active() || avatar.is_keytar_slinging() {
            Duration::from_millis(100)
        } else {
            Duration::from_millis(1200)
        };
        let capture_obs = if cfg.smoke_frames > 0 {
            frame_count % 4 == 0
        } else if draw_avatar && last_obs_capture.elapsed() >= obs_interval {
            last_obs_capture = Instant::now();
            true
        } else {
            false
        };
        renderer.render_windowed(&mut avatar, &ui.ctx, ui_res.full_output, draw_avatar, capture_obs)?;

        if ui_res.reply_card_closed {
            last_region_update = Instant::now() - Duration::from_secs(1);
        }

        // 7. Update Wayland click-through input region periodically
        if last_region_update.elapsed() >= Duration::from_millis(320) {
            last_region_update = Instant::now();
            if state == AvatarState::Sleep {
                window.set_input_rects(&[]);
            } else {
                let vp = renderer.view_proj_matrix(cam_pos, cam_target, cam_fov);
                let rects = avatar.compute_silhouette_input_rects(vp, win_w, win_h, &ui_rects);
                window.set_input_rects(&rects);
            }
        }

        let frame_elapsed = now.elapsed();
        frame_count += 1;
        total_frame_ms += frame_elapsed.as_secs_f64() * 1000.0;

        if cfg.smoke_frames > 0 && frame_count >= cfg.smoke_frames {
            let avg_ms = total_frame_ms / frame_count as f64;
            let rss_mb = read_proc_rss_mb();
            println!(
                "[iroha-avatar] smoke_ok frames={} avg_frame_ms={:.2} rss_mb={:.1} adapter={:?} alpha_mode={}",
                frame_count,
                avg_ms,
                rss_mb,
                renderer.adapter_name,
                renderer.alpha_mode_name()
            );
            break;
        }

        if frame_elapsed < frame_budget && cfg.smoke_frames == 0 {
            std::thread::sleep(frame_budget - frame_elapsed);
        }
    }

    Ok(())
}
