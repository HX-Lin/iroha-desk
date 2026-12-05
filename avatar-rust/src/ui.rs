use egui::{Color32, CornerRadius, FontData, FontDefinitions, FontFamily, Stroke, Vec2};
use std::path::Path;

pub struct UiFrameResult {
    pub full_output: egui::FullOutput,
    pub chat_submit: Option<String>,
    pub toggle_voice: bool,
    pub pointer_over_ui: bool,
    pub wants_keyboard: bool,
    pub ime_cursor_rect: Option<[i32; 4]>,
    pub chat_bar_rect: Option<[i32; 4]>,
    pub reply_card_rect: Option<[i32; 4]>,
    pub rot_bar_rect: Option<[i32; 4]>,
    pub reply_card_closed: bool,
    pub yaw_offset_rad: f32,
    pub is_rotating: bool,
}

pub struct OverlayUi {
    pub ctx: egui::Context,
    input_text: String,
    subtitle_text: String,
    subtitle_target_alpha: f32,
    subtitle_alpha: f32,
    subtitle_scroll_t: f32,
    subtitle_scrolling: bool,
    subtitle_is_card: bool,
    reply_card_pinned: bool,
    pub is_recording: bool,
    pub chat_busy: bool,
    ime_active: bool,
    ime_preedit: String,
    user_yaw_deg: f32,
    target_yaw_deg: f32,
    events_queue: Vec<egui::Event>,
    pointer_pos: Option<egui::Pos2>,
}

impl OverlayUi {
    pub fn new() -> Self {
        let ctx = egui::Context::default();
        Self::install_cjk_fonts(&ctx);

        let mut visuals = egui::Visuals::dark();
        visuals.window_fill = Color32::TRANSPARENT;
        visuals.panel_fill = Color32::TRANSPARENT;
        visuals.extreme_bg_color = Color32::from_rgba_unmultiplied(15, 22, 34, 210);
        visuals.widgets.inactive.bg_fill = Color32::from_rgba_unmultiplied(28, 38, 56, 220);
        visuals.widgets.hovered.bg_fill = Color32::from_rgba_unmultiplied(40, 56, 82, 235);
        visuals.widgets.active.bg_fill = Color32::from_rgba_unmultiplied(52, 74, 108, 245);
        visuals.selection.bg_fill = Color32::from_rgba_unmultiplied(70, 145, 235, 160);
        ctx.set_visuals(visuals);

        Self {
            ctx,
            input_text: String::new(),
            subtitle_text: String::new(),
            subtitle_target_alpha: 0.0,
            subtitle_alpha: 0.0,
            subtitle_scroll_t: 0.0,
            subtitle_scrolling: false,
            subtitle_is_card: false,
            reply_card_pinned: false,
            is_recording: false,
            chat_busy: false,
            ime_active: false,
            ime_preedit: String::new(),
            user_yaw_deg: 0.0,
            target_yaw_deg: 0.0,
            events_queue: Vec::new(),
            pointer_pos: None,
        }
    }

    fn install_cjk_fonts(ctx: &egui::Context) {
        let candidates = [
            "/usr/share/fonts/adobe-source-han-sans/SourceHanSansCN-Normal.otf",
            "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
            "/usr/share/fonts/noto-cjk/NotoSansCJK-Light.ttc",
            "/usr/share/fonts/adobe-source-han-sans/SourceHanSansCN-Bold.otf",
        ];
        for path_str in candidates {
            let p = Path::new(path_str);
            if p.exists() {
                if let Ok(bytes) = std::fs::read(p) {
                    let mut fonts = FontDefinitions::default();
                    fonts
                        .font_data
                        .insert("cjk".to_owned(), FontData::from_owned(bytes).into());
                    fonts
                        .families
                        .entry(FontFamily::Proportional)
                        .or_default()
                        .insert(0, "cjk".to_owned());
                    fonts
                        .families
                        .entry(FontFamily::Monospace)
                        .or_default()
                        .push("cjk".to_owned());
                    ctx.set_fonts(fonts);
                    eprintln!("[iroha-avatar] Loaded CJK UI font: {path_str}");
                    return;
                }
            }
        }
        eprintln!("[iroha-avatar] WARNING: No system CJK font found; falling back to egui default font");
    }

    pub fn push_event(&mut self, ev: egui::Event) {
        match &ev {
            egui::Event::PointerMoved(p) => self.pointer_pos = Some(*p),
            egui::Event::PointerGone => self.pointer_pos = None,
            egui::Event::Ime(egui::ImeEvent::Enabled) => self.ime_active = true,
            egui::Event::Ime(egui::ImeEvent::Preedit(s)) => {
                self.ime_preedit = s.clone();
                self.ime_active = !s.is_empty();
            }
            egui::Event::Ime(egui::ImeEvent::Commit(_))
            | egui::Event::Ime(egui::ImeEvent::Disabled) => {
                self.ime_preedit.clear();
                self.ime_active = false;
            }
            _ => {}
        }
        self.events_queue.push(ev);
    }

    pub fn has_draft_text(&self) -> bool {
        !self.input_text.trim().is_empty()
    }

    pub fn is_ime_active(&self) -> bool {
        self.ime_active
    }

    pub fn show_subtitle(&mut self, text: &str) {
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return;
        }
        if is_long_reply(trimmed) {
            let formatted = trimmed.replace("\r\n", "\n").replace("**", "");
            if self.subtitle_text != formatted {
                self.subtitle_text = formatted;
                self.subtitle_scroll_t = 0.0;
            }
            self.subtitle_is_card = true;
            self.reply_card_pinned = true;
        } else {
            let normalized = trimmed.split_whitespace().collect::<Vec<_>>().join(" ");
            if self.subtitle_text != normalized {
                self.subtitle_text = normalized;
                self.subtitle_scroll_t = 0.0;
            }
            self.subtitle_is_card = false;
            self.reply_card_pinned = false;
        }
        self.subtitle_target_alpha = 1.0;
    }

    pub fn hide_subtitle(&mut self) {
        self.subtitle_target_alpha = 0.0;
        self.subtitle_scrolling = false;
        self.reply_card_pinned = false;
    }

    pub fn hide_subtitle_if_unpinned(&mut self) {
        if !self.reply_card_pinned {
            self.hide_subtitle();
        }
    }

    pub fn has_open_reply_card(&self) -> bool {
        self.reply_card_pinned && self.subtitle_alpha > 0.01 && !self.subtitle_text.is_empty()
    }

    pub fn is_subtitle_scrolling(&self) -> bool {
        self.subtitle_scrolling && self.subtitle_alpha > 0.01
    }

    pub fn clear_focus(&mut self) {
        self.ctx.memory_mut(|m| m.surrender_focus(egui::Id::new("iroha_chat_input")));
    }

    pub fn run_frame(
        &mut self,
        width: u32,
        height: u32,
        dt: f32,
        show_chat_bar: bool,
    ) -> UiFrameResult {
        if self.subtitle_alpha < self.subtitle_target_alpha {
            self.subtitle_alpha = (self.subtitle_alpha + dt / 0.20).min(1.0);
        } else if self.subtitle_alpha > self.subtitle_target_alpha {
            self.subtitle_alpha = (self.subtitle_alpha - dt / 0.30).max(0.0);
        }
        if self.subtitle_alpha > 0.01 && !self.subtitle_text.is_empty() {
            self.subtitle_scroll_t += dt;
        } else {
            self.subtitle_scrolling = false;
        }

        let mut raw_input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                Vec2::new(width as f32, height as f32),
            )),
            events: std::mem::take(&mut self.events_queue),
            ..Default::default()
        };
        raw_input.focused = true;

        let mut chat_submit: Option<String> = None;
        let mut toggle_voice = false;
        let mut ime_cursor_rect: Option<[i32; 4]> = None;
        let mut chat_bar_rect: Option<[i32; 4]> = None;
        let mut reply_card_rect: Option<[i32; 4]> = None;
        let mut rot_bar_rect: Option<[i32; 4]> = None;
        let mut close_card_clicked = false;
        let mut is_rotating = false;

        let full_output = self.ctx.run(raw_input, |ctx| {
            // Top floating subtitle pill OR expandable multi-line reply card
            if self.subtitle_alpha > 0.01 && !self.subtitle_text.is_empty() {
                let a = self.subtitle_alpha;
                let bg = Color32::from_rgba_unmultiplied(20, 28, 41, (224.0 * a) as u8);
                let border = Color32::from_rgba_unmultiplied(115, 199, 255, (145.0 * a) as u8);
                let text_col = Color32::from_rgba_unmultiplied(242, 250, 255, (255.0 * a) as u8);

                if self.subtitle_is_card {
                    self.subtitle_scrolling = false;
                    let card_w = (width as f32 - 20.0).max(180.0);
                    let card_max_h = (height as f32 * 0.44).clamp(110.0, 240.0);
                    let card_x = 10.0_f32;
                    let card_y = 10.0_f32;

                    let area_resp = egui::Area::new(egui::Id::new("iroha_reply_card_area"))
                        .fixed_pos(egui::pos2(card_x, card_y))
                        .show(ctx, |ui| {
                            ui.set_width(card_w);
                            ui.set_max_height(card_max_h);
                            egui::Frame::NONE
                                .fill(bg)
                                .stroke(Stroke::new(1.0_f32, border))
                                .corner_radius(CornerRadius::same(12))
                                .inner_margin(egui::Margin::symmetric(10, 8))
                                .show(ui, |ui| {
                                    ui.horizontal(|ui| {
                                        ui.label(
                                            egui::RichText::new("彩叶回复")
                                                .size(12.0)
                                                .color(Color32::from_rgba_unmultiplied(145, 205, 255, (230.0 * a) as u8)),
                                        );
                                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                            if ui
                                                .add(
                                                    egui::Button::new(
                                                        egui::RichText::new("收起 ✕").size(12.0),
                                                    )
                                                    .fill(Color32::from_rgba_unmultiplied(45, 62, 92, (220.0 * a) as u8))
                                                    .corner_radius(CornerRadius::same(6)),
                                                )
                                                .clicked()
                                            {
                                                close_card_clicked = true;
                                            }
                                        });
                                    });
                                    ui.add_space(4.0);
                                    egui::ScrollArea::vertical()
                                        .max_height((card_max_h - 46.0).max(50.0))
                                        .auto_shrink([false, true])
                                        .show(ui, |ui| {
                                            ui.add(
                                                egui::Label::new(
                                                    egui::RichText::new(&self.subtitle_text)
                                                        .size(13.5)
                                                        .color(text_col),
                                                )
                                                .wrap(),
                                            );
                                        });
                                });
                        });
                    let r = area_resp.response.rect;
                    reply_card_rect = Some([r.min.x as i32, r.min.y as i32, r.width() as i32, r.height() as i32]);
                } else {
                    let max_pill_w = (width as f32 - 36.0).max(120.0);
                    let pill_h = 32.0_f32;
                    let pad_x = 12.0_f32;
                    let galley = ctx.fonts(|f| {
                        f.layout_no_wrap(
                            self.subtitle_text.clone(),
                            egui::FontId::proportional(14.0),
                            text_col,
                        )
                    });
                    let text_w = galley.size().x;
                    let text_h = galley.size().y;
                    let pill_w = (text_w + pad_x * 2.0).clamp(88.0, max_pill_w);
                    let pill_x = ((width as f32 - pill_w) * 0.5).max(8.0);
                    let pill_y = 10.0_f32;

                    egui::Area::new(egui::Id::new("iroha_subtitle_area"))
                        .fixed_pos(egui::pos2(pill_x, pill_y))
                        .interactable(false)
                        .show(ctx, |ui| {
                            let (rect, _) = ui.allocate_exact_size(
                                Vec2::new(pill_w, pill_h),
                                egui::Sense::hover(),
                            );
                            let painter = ui.painter();
                            painter.rect(
                                rect,
                                CornerRadius::same(16),
                                bg,
                                Stroke::new(1.0_f32, border),
                                egui::StrokeKind::Middle,
                            );

                            let inner_rect = rect.shrink2(Vec2::new(pad_x, 2.0));
                            let inner_w = inner_rect.width();
                            let clipped = painter.with_clip_rect(inner_rect);
                            let ty = inner_rect.center().y - text_h * 0.5;

                            if text_w <= inner_w + 1.0 {
                                self.subtitle_scrolling = false;
                                let tx = inner_rect.center().x - text_w * 0.5;
                                clipped.galley(egui::pos2(tx, ty), galley, text_col);
                            } else {
                                self.subtitle_scrolling = true;
                                let gap = 48.0_f32;
                                let offset = compute_marquee_offset(
                                    self.subtitle_scroll_t,
                                    text_w,
                                    gap,
                                    48.0,
                                    0.65,
                                );
                                let x0 = inner_rect.left() - offset;
                                clipped.galley(
                                    egui::pos2(x0, ty),
                                    std::sync::Arc::clone(&galley),
                                    text_col,
                                );
                                clipped.galley(
                                    egui::pos2(x0 + text_w + gap, ty),
                                    galley,
                                    text_col,
                                );
                            }
                        });
                }
            }

            // Bottom compact chat bar
            if show_chat_bar {
                let bar_w = (width as f32 - 20.0).max(160.0);
                let bar_h = 42.0_f32;
                let bar_x = 10.0_f32;
                let bar_y = (height as f32 - 50.0).max(10.0);
                chat_bar_rect = Some([bar_x as i32, bar_y as i32, bar_w as i32, bar_h as i32]);

                if !self.ime_preedit.is_empty() {
                    let preedit_text = format!("拼音: {}", self.ime_preedit);
                    egui::Area::new(egui::Id::new("iroha_ime_preedit_area"))
                        .fixed_pos(egui::pos2(bar_x + 4.0, (bar_y - 30.0).max(8.0)))
                        .interactable(false)
                        .show(ctx, |ui| {
                            egui::Frame::NONE
                                .fill(Color32::from_rgba_unmultiplied(24, 34, 52, 238))
                                .stroke(Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(125, 208, 255, 190)))
                                .corner_radius(CornerRadius::same(8))
                                .inner_margin(egui::Margin::symmetric(8, 4))
                                .show(ui, |ui| {
                                    ui.label(
                                        egui::RichText::new(preedit_text)
                                            .size(13.0)
                                            .color(Color32::from_rgb(255, 236, 150)),
                                    );
                                });
                        });
                }

                egui::Area::new(egui::Id::new("iroha_chat_bar_area"))
                    .fixed_pos(egui::pos2(bar_x, bar_y))
                    .show(ctx, |ui| {
                        ui.set_min_size(Vec2::new(bar_w, bar_h));
                        ui.set_max_size(Vec2::new(bar_w, bar_h));
                        egui::Frame::NONE
                            .fill(Color32::from_rgba_unmultiplied(18, 24, 36, 218))
                            .stroke(Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(115, 199, 255, 130)))
                            .corner_radius(CornerRadius::same(14))
                            .inner_margin(egui::Margin::symmetric(8, 6))
                            .show(ui, |ui| {
                                ui.horizontal_centered(|ui| {
                                    let btn_w = 50.0;
                                    let input_w = (bar_w - 16.0 - btn_w * 2.0 - 16.0).max(80.0);
                                    let output = egui::TextEdit::singleline(&mut self.input_text)
                                        .id(egui::Id::new("iroha_chat_input"))
                                        .hint_text("和彩叶说点什么...")
                                        .desired_width(input_w)
                                        .min_size(Vec2::new(input_w, 28.0))
                                        .show(ui);
                                    let resp = &output.response;
                                    if resp.has_focus() {
                                        let r = resp.rect;
                                        let caret = output
                                            .cursor_range
                                            .map(|cr| {
                                                let c = output.galley.pos_from_cursor(&cr.primary);
                                                [
                                                    (output.galley_pos.x + c.min.x).round() as i32,
                                                    (output.galley_pos.y + c.min.y).round() as i32,
                                                    2,
                                                    c.height().max(18.0).round() as i32,
                                                ]
                                            })
                                            .unwrap_or([
                                                (r.min.x + 6.0).round() as i32,
                                                r.min.y.round() as i32,
                                                2,
                                                r.height().max(18.0).round() as i32,
                                            ]);
                                        ime_cursor_rect = Some(caret);
                                    }
                                    let enter_pressed = !self.ime_active
                                        && resp.lost_focus()
                                        && ui.input(|i| i.key_pressed(egui::Key::Enter));

                                    let mic_fill = if self.is_recording {
                                        Color32::from_rgba_unmultiplied(195, 58, 72, 235)
                                    } else {
                                        Color32::from_rgba_unmultiplied(36, 48, 70, 225)
                                    };
                                    let mic_label = if self.is_recording { "停止" } else { "语音" };
                                    if ui
                                        .add_sized(
                                            [btn_w, 28.0],
                                            egui::Button::new(egui::RichText::new(mic_label).size(13.0))
                                                .fill(mic_fill)
                                                .corner_radius(CornerRadius::same(8)),
                                        )
                                        .clicked()
                                    {
                                        toggle_voice = true;
                                    }

                                    let send_btn = ui.add_enabled_ui(!self.chat_busy, |ui| {
                                        ui.add_sized(
                                            [btn_w, 28.0],
                                            egui::Button::new(egui::RichText::new("发送").size(13.0))
                                                .fill(Color32::from_rgba_unmultiplied(46, 98, 165, 235))
                                                .corner_radius(CornerRadius::same(8)),
                                        )
                                    });
                                    let send_clicked = send_btn.inner.clicked();

                                    if (enter_pressed || send_clicked) && !self.chat_busy {
                                        let trimmed = self.input_text.trim().to_string();
                                        if !trimmed.is_empty() {
                                            chat_submit = Some(trimmed);
                                            self.input_text.clear();
                                        }
                                    }
                                });
                            });
                    });

                // Compact floating 3D rotation control bar (bottom-right above chat bar)
                let rot_x = (width as f32 - 178.0).max(10.0);
                let rot_y = (bar_y - 34.0).max(10.0);
                let rot_resp = egui::Area::new(egui::Id::new("iroha_rot_bar_area"))
                    .fixed_pos(egui::pos2(rot_x, rot_y))
                    .show(ctx, |ui| {
                        egui::Frame::NONE
                            .fill(Color32::from_rgba_unmultiplied(18, 24, 36, 212))
                            .stroke(Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(115, 199, 255, 130)))
                            .corner_radius(CornerRadius::same(10))
                            .inner_margin(egui::Margin::symmetric(5, 3))
                            .show(ui, |ui| {
                                ui.horizontal(|ui| {
                                    ui.spacing_mut().item_spacing.x = 4.0;
                                    let btn_fill = Color32::from_rgba_unmultiplied(36, 48, 70, 230);
                                    let left_btn = ui.add_sized(
                                        [34.0, 22.0],
                                        egui::Button::new(egui::RichText::new("⟲").size(13.0))
                                            .fill(btn_fill)
                                            .corner_radius(CornerRadius::same(6)),
                                    );
                                    if left_btn.is_pointer_button_down_on() {
                                        self.target_yaw_deg -= 110.0 * dt;
                                        is_rotating = true;
                                    } else if left_btn.clicked() {
                                        self.target_yaw_deg -= 30.0;
                                        is_rotating = true;
                                    }

                                    let disp_deg = (self.user_yaw_deg.rem_euclid(360.0)).round() as i32 % 360;
                                    let center_lbl = if disp_deg == 0 {
                                        "0° 正面".to_string()
                                    } else {
                                        format!("{disp_deg}° 重置")
                                    };
                                    let center_btn = ui.add_sized(
                                        [78.0, 22.0],
                                        egui::Button::new(egui::RichText::new(center_lbl).size(11.5))
                                            .sense(egui::Sense::click_and_drag())
                                            .fill(Color32::from_rgba_unmultiplied(28, 38, 56, 230))
                                            .corner_radius(CornerRadius::same(6)),
                                    );
                                    if center_btn.dragged() {
                                        self.target_yaw_deg += center_btn.drag_delta().x * 1.2;
                                        is_rotating = true;
                                    } else if center_btn.clicked() {
                                        self.target_yaw_deg = 0.0;
                                        is_rotating = true;
                                    }

                                    let right_btn = ui.add_sized(
                                        [34.0, 22.0],
                                        egui::Button::new(egui::RichText::new("⟳").size(13.0))
                                            .fill(btn_fill)
                                            .corner_radius(CornerRadius::same(6)),
                                    );
                                    if right_btn.is_pointer_button_down_on() {
                                        self.target_yaw_deg += 110.0 * dt;
                                        is_rotating = true;
                                    } else if right_btn.clicked() {
                                        self.target_yaw_deg += 30.0;
                                        is_rotating = true;
                                    }
                                });
                            });
                    });
                let rr = rot_resp.response.rect;
                rot_bar_rect = Some([rr.min.x as i32, rr.min.y as i32, rr.width() as i32, rr.height() as i32]);
            }
        });

        let yaw_damp = 1.0 - (-14.0_f32 * dt).exp();
        self.user_yaw_deg += (self.target_yaw_deg - self.user_yaw_deg) * yaw_damp;
        if (self.target_yaw_deg - self.user_yaw_deg).abs() > 0.25 {
            is_rotating = true;
        } else {
            self.user_yaw_deg = self.target_yaw_deg;
        }

        if close_card_clicked {
            self.hide_subtitle();
            reply_card_rect = None;
        }

        let in_rect = |rect: Option<[i32; 4]>, p: egui::Pos2| -> bool {
            match rect {
                Some([bx, by, bw, bh]) => {
                    p.x >= bx as f32
                        && p.x <= (bx + bw) as f32
                        && p.y >= by as f32
                        && p.y <= (by + bh) as f32
                }
                None => false,
            }
        };
        let pointer_over_ui = match self.pointer_pos {
            Some(p) => {
                in_rect(chat_bar_rect, p)
                    || in_rect(reply_card_rect, p)
                    || in_rect(rot_bar_rect, p)
            }
            None => false,
        };
        let wants_keyboard = self.ctx.wants_keyboard_input();

        UiFrameResult {
            full_output,
            chat_submit,
            toggle_voice,
            pointer_over_ui,
            wants_keyboard,
            ime_cursor_rect,
            chat_bar_rect,
            reply_card_rect,
            rot_bar_rect,
            reply_card_closed: close_card_clicked,
            yaw_offset_rad: self.user_yaw_deg.to_radians(),
            is_rotating,
        }
    }
}

pub fn is_long_reply(text: &str) -> bool {
    text.contains('\n') || text.chars().count() > 36
}

pub fn compute_marquee_offset(
    scroll_t: f32,
    text_w: f32,
    gap: f32,
    speed_px_per_sec: f32,
    lead_pause_sec: f32,
) -> f32 {
    if scroll_t <= lead_pause_sec {
        return 0.0;
    }
    let cycle = (text_w + gap).max(1.0);
    ((scroll_t - lead_pause_sec) * speed_px_per_sec).rem_euclid(cycle)
}

#[cfg(test)]
mod tests {
    use super::{OverlayUi, compute_marquee_offset, is_long_reply};

    #[test]
    fn marquee_pauses_then_scrolls_and_wraps() {
        assert_eq!(compute_marquee_offset(0.0, 200.0, 48.0, 48.0, 0.65), 0.0);
        assert_eq!(compute_marquee_offset(0.65, 200.0, 48.0, 48.0, 0.65), 0.0);
        let mid = compute_marquee_offset(1.65, 200.0, 48.0, 48.0, 0.65);
        assert!((mid - 48.0).abs() < 1e-4);
        let cycle_sec = 248.0 / 48.0;
        let wrapped = compute_marquee_offset(0.65 + cycle_sec + 0.5, 200.0, 48.0, 48.0, 0.65);
        assert!((wrapped - 24.0).abs() < 1e-3);
    }

    #[test]
    fn long_reply_pins_card_and_preserves_newlines() {
        assert!(!is_long_reply("思考中..."));
        assert!(is_long_reply("1. Chrome\n2. Terminal"));
        let mut ui = OverlayUi::new();
        ui.show_subtitle("1. **Chrome**\n2. **Terminal**");
        assert!(ui.subtitle_is_card);
        assert!(ui.reply_card_pinned);
        assert!(ui.subtitle_text.contains('\n'));
        ui.hide_subtitle_if_unpinned();
        assert!(ui.reply_card_pinned);
        assert!(ui.subtitle_target_alpha > 0.5);
        ui.hide_subtitle();
        assert!(!ui.reply_card_pinned);
        assert_eq!(ui.subtitle_target_alpha, 0.0);
    }

    #[test]
    fn ime_preedit_tracks_and_clears_on_commit() {
        let mut ui = OverlayUi::new();
        ui.push_event(egui::Event::Ime(egui::ImeEvent::Preedit("nihao".to_string())));
        assert_eq!(ui.ime_preedit, "nihao");
        assert!(ui.is_ime_active());
        ui.push_event(egui::Event::Ime(egui::ImeEvent::Commit("你好".to_string())));
        assert!(ui.ime_preedit.is_empty());
        assert!(!ui.is_ime_active());
    }

    #[test]
    fn rotation_controls_step_and_converge_smoothly() {
        let mut ui = OverlayUi::new();
        ui.target_yaw_deg = 90.0;
        let mut res = ui.run_frame(440, 580, 1.0 / 60.0, true);
        assert!(res.rot_bar_rect.is_some());
        assert!(res.is_rotating);
        assert!(res.yaw_offset_rad > 0.0 && res.yaw_offset_rad < 90.0_f32.to_radians());
        for _ in 0..90 {
            res = ui.run_frame(440, 580, 1.0 / 60.0, true);
        }
        assert!((res.yaw_offset_rad - 90.0_f32.to_radians()).abs() < 0.01);
        assert!(!res.is_rotating);
    }
}
