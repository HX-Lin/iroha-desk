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
}

pub struct OverlayUi {
    pub ctx: egui::Context,
    input_text: String,
    subtitle_text: String,
    subtitle_target_alpha: f32,
    subtitle_alpha: f32,
    subtitle_scroll_t: f32,
    subtitle_scrolling: bool,
    pub is_recording: bool,
    pub chat_busy: bool,
    ime_active: bool,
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
            is_recording: false,
            chat_busy: false,
            ime_active: false,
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
            egui::Event::Ime(egui::ImeEvent::Preedit(s)) if !s.is_empty() => self.ime_active = true,
            egui::Event::Ime(egui::ImeEvent::Disabled) => self.ime_active = false,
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
        let normalized = text.split_whitespace().collect::<Vec<_>>().join(" ");
        if normalized.is_empty() {
            return;
        }
        if self.subtitle_text != normalized {
            self.subtitle_text = normalized;
            self.subtitle_scroll_t = 0.0;
        }
        self.subtitle_target_alpha = 1.0;
    }

    pub fn hide_subtitle(&mut self) {
        self.subtitle_target_alpha = 0.0;
        self.subtitle_scrolling = false;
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

        let full_output = self.ctx.run(raw_input, |ctx| {
            // Top compact floating subtitle pill (single-line with flowing marquee for long text)
            if self.subtitle_alpha > 0.01 && !self.subtitle_text.is_empty() {
                let a = self.subtitle_alpha;
                let bg = Color32::from_rgba_unmultiplied(20, 28, 41, (212.0 * a) as u8);
                let border = Color32::from_rgba_unmultiplied(115, 199, 255, (145.0 * a) as u8);
                let text_col = Color32::from_rgba_unmultiplied(242, 250, 255, (255.0 * a) as u8);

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

            // Bottom compact chat bar
            if show_chat_bar {
                let bar_w = (width as f32 - 20.0).max(160.0);
                let bar_h = 42.0_f32;
                let bar_x = 10.0_f32;
                let bar_y = (height as f32 - 50.0).max(10.0);
                chat_bar_rect = Some([bar_x as i32, bar_y as i32, bar_w as i32, bar_h as i32]);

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
                                    let te = egui::TextEdit::singleline(&mut self.input_text)
                                        .id(egui::Id::new("iroha_chat_input"))
                                        .hint_text("和彩叶说点什么...")
                                        .desired_width(input_w);
                                    let resp = ui.add_sized([input_w, 28.0], te);
                                    if resp.has_focus() {
                                        let r = resp.rect;
                                        ime_cursor_rect = Some([
                                            r.min.x as i32,
                                            r.min.y as i32,
                                            r.width() as i32,
                                            r.height() as i32,
                                        ]);
                                    }
                                    let enter_pressed = resp.lost_focus()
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
            }
        });

        let pointer_over_ui = match (chat_bar_rect, self.pointer_pos) {
            (Some([bx, by, bw, bh]), Some(p)) => {
                p.x >= bx as f32
                    && p.x <= (bx + bw) as f32
                    && p.y >= by as f32
                    && p.y <= (by + bh) as f32
            }
            _ => false,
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
        }
    }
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
    use super::compute_marquee_offset;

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
}
