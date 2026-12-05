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
    pub is_recording: bool,
    pub chat_busy: bool,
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
            is_recording: false,
            chat_busy: false,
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
        if let egui::Event::PointerMoved(p) = ev {
            self.pointer_pos = Some(p);
        } else if let egui::Event::PointerGone = ev {
            self.pointer_pos = None;
        }
        self.events_queue.push(ev);
    }

    pub fn show_subtitle(&mut self, text: &str) {
        let clean = text.trim();
        if clean.is_empty() {
            return;
        }
        self.subtitle_text = clean.to_string();
        self.subtitle_target_alpha = 1.0;
    }

    pub fn hide_subtitle(&mut self) {
        self.subtitle_target_alpha = 0.0;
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
            // Top floating subtitle bubble
            if self.subtitle_alpha > 0.01 && !self.subtitle_text.is_empty() {
                let a = self.subtitle_alpha;
                let bg = Color32::from_rgba_unmultiplied(20, 28, 41, (212.0 * a) as u8);
                let border = Color32::from_rgba_unmultiplied(115, 199, 255, (145.0 * a) as u8);
                let text_col = Color32::from_rgba_unmultiplied(242, 250, 255, (255.0 * a) as u8);

                egui::Area::new(egui::Id::new("iroha_subtitle_area"))
                    .fixed_pos(egui::pos2(12.0, 12.0))
                    .interactable(false)
                    .show(ctx, |ui| {
                        ui.set_width((width as f32 - 24.0).max(100.0));
                        egui::Frame::NONE
                            .fill(bg)
                            .stroke(Stroke::new(1.0_f32, border))
                            .corner_radius(CornerRadius::same(12))
                            .inner_margin(egui::Margin::symmetric(12, 8))
                            .show(ui, |ui| {
                                ui.centered_and_justified(|ui| {
                                    ui.label(
                                        egui::RichText::new(&self.subtitle_text)
                                            .size(15.5)
                                            .color(text_col),
                                    );
                                });
                            });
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
