use std::fs::OpenOptions;
use std::io::{Seek, SeekFrom, Write};
use std::os::fd::AsFd;
use std::path::PathBuf;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use clap::{Parser, Subcommand};
use image::codecs::jpeg::JpegEncoder;
use image::{ImageFormat, Rgb, RgbImage};
use serde_json::json;
use wayland_client::protocol::{wl_keyboard, wl_pointer, wl_registry, wl_seat};
use wayland_client::{Connection, Dispatch, QueueHandle};
use wayland_protocols_misc::zwp_virtual_keyboard_v1::client::{
    zwp_virtual_keyboard_manager_v1, zwp_virtual_keyboard_v1,
};
use wayland_protocols_wlr::virtual_pointer::v1::client::{
    zwlr_virtual_pointer_manager_v1, zwlr_virtual_pointer_v1,
};
use xkbcommon::xkb;

const EXTENT: u32 = 1000;

#[derive(Parser)]
#[command(name = "iroha-cu", about = "Native Wayland Computer Use helper")]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Check Wayland virtual pointer & virtual keyboard globals without sending input.
    Probe,
    /// Move pointer to normalized coordinates (0..1000).
    Move {
        #[arg(long)]
        x: u32,
        #[arg(long)]
        y: u32,
    },
    /// Click mouse button at normalized coordinates (0..1000).
    Click {
        #[arg(long)]
        x: u32,
        #[arg(long)]
        y: u32,
        #[arg(long, default_value = "left")]
        button: String,
        #[arg(long, default_value_t = 1)]
        clicks: u32,
    },
    /// Drag mouse from (x1, y1) to (x2, y2) in normalized coordinates (0..1000).
    Drag {
        #[arg(long)]
        x1: u32,
        #[arg(long)]
        y1: u32,
        #[arg(long)]
        x2: u32,
        #[arg(long)]
        y2: u32,
        #[arg(long, default_value_t = 12)]
        steps: u32,
        #[arg(long, default_value = "left")]
        button: String,
    },
    /// Scroll wheel at normalized coordinates (0..1000).
    Scroll {
        #[arg(long)]
        x: u32,
        #[arg(long)]
        y: u32,
        #[arg(long)]
        dy: i32,
        #[arg(long, default_value_t = 0)]
        dx: i32,
    },
    /// Send keyboard combo (e.g. "Ctrl+v", "Ctrl+Shift+v", "Return", "Alt+Tab").
    Keys {
        #[arg(long)]
        combo: String,
    },
    /// Crop/resize screenshot and optionally draw 0..1000 coordinate grid, saving JPEG.
    AnnotateScreen {
        #[arg(long)]
        input: PathBuf,
        #[arg(long)]
        output: PathBuf,
        #[arg(long, default_value_t = false)]
        grid: bool,
        #[arg(long)]
        crop: Option<String>,
        #[arg(long, default_value_t = 1280)]
        max_dim: u32,
    },
}

struct WaylandState {
    seat: Option<wl_seat::WlSeat>,
    vp_mgr: Option<zwlr_virtual_pointer_manager_v1::ZwlrVirtualPointerManagerV1>,
    vk_mgr: Option<zwp_virtual_keyboard_manager_v1::ZwpVirtualKeyboardManagerV1>,
    start: Instant,
}

impl WaylandState {
    fn new() -> Self {
        Self {
            seat: None,
            vp_mgr: None,
            vk_mgr: None,
            start: Instant::now(),
        }
    }

    fn ts_ms(&self) -> u32 {
        self.start.elapsed().as_millis() as u32
    }
}

impl Dispatch<wl_registry::WlRegistry, ()> for WaylandState {
    fn event(
        state: &mut Self,
        registry: &wl_registry::WlRegistry,
        event: wl_registry::Event,
        _: &(),
        _: &Connection,
        qh: &QueueHandle<Self>,
    ) {
        if let wl_registry::Event::Global {
            name,
            interface,
            version,
        } = event
        {
            match interface.as_str() {
                "wl_seat" if state.seat.is_none() => {
                    state.seat = Some(registry.bind::<wl_seat::WlSeat, _, _>(name, version.min(5), qh, ()));
                }
                "zwlr_virtual_pointer_manager_v1" if state.vp_mgr.is_none() => {
                    state.vp_mgr = Some(registry.bind::<zwlr_virtual_pointer_manager_v1::ZwlrVirtualPointerManagerV1, _, _>(
                        name,
                        version.min(2),
                        qh,
                        (),
                    ));
                }
                "zwp_virtual_keyboard_manager_v1" if state.vk_mgr.is_none() => {
                    state.vk_mgr = Some(registry.bind::<zwp_virtual_keyboard_manager_v1::ZwpVirtualKeyboardManagerV1, _, _>(
                        name,
                        version.min(1),
                        qh,
                        (),
                    ));
                }
                _ => {}
            }
        }
    }
}

impl Dispatch<wl_seat::WlSeat, ()> for WaylandState {
    fn event(
        _: &mut Self,
        _: &wl_seat::WlSeat,
        _: wl_seat::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<zwlr_virtual_pointer_manager_v1::ZwlrVirtualPointerManagerV1, ()> for WaylandState {
    fn event(
        _: &mut Self,
        _: &zwlr_virtual_pointer_manager_v1::ZwlrVirtualPointerManagerV1,
        _: zwlr_virtual_pointer_manager_v1::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<zwlr_virtual_pointer_v1::ZwlrVirtualPointerV1, ()> for WaylandState {
    fn event(
        _: &mut Self,
        _: &zwlr_virtual_pointer_v1::ZwlrVirtualPointerV1,
        _: zwlr_virtual_pointer_v1::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<zwp_virtual_keyboard_manager_v1::ZwpVirtualKeyboardManagerV1, ()> for WaylandState {
    fn event(
        _: &mut Self,
        _: &zwp_virtual_keyboard_manager_v1::ZwpVirtualKeyboardManagerV1,
        _: zwp_virtual_keyboard_manager_v1::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<zwp_virtual_keyboard_v1::ZwpVirtualKeyboardV1, ()> for WaylandState {
    fn event(
        _: &mut Self,
        _: &zwp_virtual_keyboard_v1::ZwpVirtualKeyboardV1,
        _: zwp_virtual_keyboard_v1::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
    }
}

fn connect_wayland() -> Result<(
    Connection,
    wayland_client::EventQueue<WaylandState>,
    WaylandState,
)> {
    let conn = Connection::connect_to_env().context("failed to connect to WAYLAND_DISPLAY")?;
    let mut eq = conn.new_event_queue();
    let qh = eq.handle();
    let mut state = WaylandState::new();
    let _registry = conn.display().get_registry(&qh, ());
    eq.roundtrip(&mut state)?;
    Ok((conn, eq, state))
}

fn button_code(name: &str) -> Result<u32> {
    match name.trim().to_ascii_lowercase().as_str() {
        "left" | "l" => Ok(0x110),   // BTN_LEFT
        "right" | "r" => Ok(0x111),  // BTN_RIGHT
        "middle" | "m" => Ok(0x112), // BTN_MIDDLE
        other => bail!("unsupported mouse button: {other}"),
    }
}

fn clamp_norm(v: u32) -> u32 {
    v.min(EXTENT)
}

#[derive(Debug, PartialEq, Eq)]
struct KeyCombo {
    modifiers: Vec<(u32, u32)>, // (evdev_keycode, xkb_mod_bit)
    key: u32,                   // evdev_keycode
}

fn evdev_key(token: &str) -> Option<u32> {
    match token {
        "escape" | "esc" => Some(1),
        "1" => Some(2),
        "2" => Some(3),
        "3" => Some(4),
        "4" => Some(5),
        "5" => Some(6),
        "6" => Some(7),
        "7" => Some(8),
        "8" => Some(9),
        "9" => Some(10),
        "0" => Some(11),
        "-" | "minus" => Some(12),
        "=" | "equal" => Some(13),
        "backspace" => Some(14),
        "tab" => Some(15),
        "q" => Some(16),
        "w" => Some(17),
        "e" => Some(18),
        "r" => Some(19),
        "t" => Some(20),
        "y" => Some(21),
        "u" => Some(22),
        "i" => Some(23),
        "o" => Some(24),
        "p" => Some(25),
        "[" => Some(26),
        "]" => Some(27),
        "return" | "enter" => Some(28),
        "a" => Some(30),
        "s" => Some(31),
        "d" => Some(32),
        "f" => Some(33),
        "g" => Some(34),
        "h" => Some(35),
        "j" => Some(36),
        "k" => Some(37),
        "l" => Some(38),
        ";" => Some(39),
        "'" => Some(40),
        "`" => Some(41),
        "\\" => Some(43),
        "z" => Some(44),
        "x" => Some(45),
        "c" => Some(46),
        "v" => Some(47),
        "b" => Some(48),
        "n" => Some(49),
        "m" => Some(50),
        "," => Some(51),
        "." => Some(52),
        "/" => Some(53),
        "space" => Some(57),
        "f1" => Some(59),
        "f2" => Some(60),
        "f3" => Some(61),
        "f4" => Some(62),
        "f5" => Some(63),
        "f6" => Some(64),
        "f7" => Some(65),
        "f8" => Some(66),
        "f9" => Some(67),
        "f10" => Some(68),
        "f11" => Some(87),
        "f12" => Some(88),
        "home" => Some(102),
        "up" => Some(103),
        "pageup" | "pgup" => Some(104),
        "left" => Some(105),
        "right" => Some(106),
        "end" => Some(107),
        "down" => Some(108),
        "pagedown" | "pgdn" => Some(109),
        "delete" | "del" => Some(111),
        _ => None,
    }
}

fn modifier_spec(token: &str) -> Option<(u32, u32)> {
    match token {
        "shift" | "lshift" => Some((42, 1)),      // KEY_LEFTSHIFT, Shift mask
        "ctrl" | "control" | "lctrl" => Some((29, 4)), // KEY_LEFTCTRL, Control mask
        "alt" | "lalt" => Some((56, 8)),          // KEY_LEFTALT, Mod1 mask
        "super" | "meta" | "win" => Some((125, 64)), // KEY_LEFTMETA, Mod4 mask
        _ => None,
    }
}

fn parse_key_combo(combo: &str) -> Result<KeyCombo> {
    let parts: Vec<String> = combo
        .split('+')
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty())
        .collect();
    if parts.is_empty() {
        bail!("empty key combo");
    }
    let mut modifiers = Vec::new();
    let mut main_key = None;
    for (idx, part) in parts.iter().enumerate() {
        if idx < parts.len() - 1 {
            if let Some(m) = modifier_spec(part) {
                modifiers.push(m);
            } else {
                bail!("unknown modifier in key combo: {part}");
            }
        } else if let Some(k) = evdev_key(part) {
            main_key = Some(k);
        } else if let Some((k, _)) = modifier_spec(part) {
            main_key = Some(k);
        } else {
            bail!("unsupported key in combo: {part}");
        }
    }
    Ok(KeyCombo {
        modifiers,
        key: main_key.context("missing key")?,
    })
}

fn parse_crop_box(spec: &str) -> Result<[u32; 4]> {
    let nums: Vec<u32> = spec
        .split(',')
        .map(|s| s.trim().parse::<u32>())
        .collect::<std::result::Result<Vec<_>, _>>()
        .context("crop must be 4 comma-separated integers: x1,y1,x2,y2")?;
    if nums.len() != 4 {
        bail!("crop must have exactly 4 values: x1,y1,x2,y2");
    }
    let [x1, y1, x2, y2] = [nums[0], nums[1], nums[2], nums[3]];
    if x1 >= x2 || y1 >= y2 || x2 > EXTENT || y2 > EXTENT {
        bail!("invalid crop bounds (expected 0 <= x1 < x2 <= 1000, 0 <= y1 < y2 <= 1000)");
    }
    Ok([x1, y1, x2, y2])
}

const FONT_DIGITS: [[u8; 7]; 10] = [
    [0b01110, 0b10001, 0b10011, 0b10101, 0b11001, 0b10001, 0b01110], // 0
    [0b00100, 0b01100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110], // 1
    [0b01110, 0b10001, 0b00001, 0b00110, 0b01000, 0b10000, 0b11111], // 2
    [0b11110, 0b00001, 0b00001, 0b01110, 0b00001, 0b00001, 0b11110], // 3
    [0b00010, 0b00110, 0b01010, 0b10010, 0b11111, 0b00010, 0b00010], // 4
    [0b11111, 0b10000, 0b10000, 0b11110, 0b00001, 0b00001, 0b11110], // 5
    [0b01110, 0b10000, 0b10000, 0b11110, 0b10001, 0b10001, 0b01110], // 6
    [0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b01000, 0b01000], // 7
    [0b01110, 0b10001, 0b10001, 0b01110, 0b10001, 0b10001, 0b01110], // 8
    [0b01110, 0b10001, 0b10001, 0b01111, 0b00001, 0b00001, 0b01110], // 9
];

fn draw_label(img: &mut RgbImage, x0: u32, y0: u32, text: &str) {
    let w = img.width();
    let h = img.height();
    let box_w = (text.len() as u32) * 6 + 4;
    let box_h = 11;
    let x_start = x0.min(w.saturating_sub(box_w));
    let y_start = y0.min(h.saturating_sub(box_h));
    for dy in 0..box_h {
        for dx in 0..box_w {
            if x_start + dx < w && y_start + dy < h {
                img.put_pixel(x_start + dx, y_start + dy, Rgb([18, 22, 30]));
            }
        }
    }
    for (ci, ch) in text.chars().enumerate() {
        if let Some(d) = ch.to_digit(10) {
            let glyph = FONT_DIGITS[d as usize];
            let gx = x_start + 2 + (ci as u32) * 6;
            let gy = y_start + 2;
            for (row, bits) in glyph.iter().enumerate() {
                for col in 0..5u32 {
                    if (bits >> (4 - col)) & 1 == 1 {
                        let px = gx + col;
                        let py = gy + row as u32;
                        if px < w && py < h {
                            img.put_pixel(px, py, Rgb([255, 235, 90]));
                        }
                    }
                }
            }
        }
    }
}

fn draw_grid_overlay(img: &mut RgbImage, crop_box: [u32; 4]) {
    let w = img.width();
    let h = img.height();
    if w < 40 || h < 40 {
        return;
    }
    let [cx1, cy1, cx2, cy2] = crop_box;
    let span_x = (cx2 - cx1).max(1) as f32;
    let span_y = (cy2 - cy1).max(1) as f32;

    let blend = |p: Rgb<u8>| -> Rgb<u8> {
        Rgb([
            ((p[0] as u16 * 3 + 70) / 4) as u8,
            ((p[1] as u16 * 3 + 220) / 4) as u8,
            ((p[2] as u16 * 3 + 255) / 4) as u8,
        ])
    };

    for step in (100..=900).step_by(100) {
        if step > cx1 && step < cx2 {
            let px = (((step - cx1) as f32 / span_x) * (w as f32 - 1.0)).round() as u32;
            if px < w {
                for y in 0..h {
                    let p = *img.get_pixel(px, y);
                    img.put_pixel(px, y, blend(p));
                }
                draw_label(img, px.saturating_add(2), 4, &step.to_string());
            }
        }
        if step > cy1 && step < cy2 {
            let py = (((step - cy1) as f32 / span_y) * (h as f32 - 1.0)).round() as u32;
            if py < h {
                for x in 0..w {
                    let p = *img.get_pixel(x, py);
                    img.put_pixel(x, py, blend(p));
                }
                draw_label(img, 4, py.saturating_add(2), &step.to_string());
            }
        }
    }
}

fn cmd_annotate_screen(
    input: &PathBuf,
    output: &PathBuf,
    grid: bool,
    crop: Option<&str>,
    max_dim: u32,
) -> Result<serde_json::Value> {
    let mut img = image::open(input).with_context(|| format!("failed to open {}", input.display()))?;
    let orig_w = img.width();
    let orig_h = img.height();

    let crop_box = match crop {
        Some(spec) if !spec.trim().is_empty() => parse_crop_box(spec)?,
        _ => [0, 0, EXTENT, EXTENT],
    };

    if crop_box != [0, 0, EXTENT, EXTENT] {
        let x1 = ((crop_box[0] as f64 / EXTENT as f64) * orig_w as f64).floor() as u32;
        let y1 = ((crop_box[1] as f64 / EXTENT as f64) * orig_h as f64).floor() as u32;
        let x2 = ((crop_box[2] as f64 / EXTENT as f64) * orig_w as f64).ceil() as u32;
        let y2 = ((crop_box[3] as f64 / EXTENT as f64) * orig_h as f64).ceil() as u32;
        let cw = x2.saturating_sub(x1).max(1).min(orig_w.saturating_sub(x1));
        let ch = y2.saturating_sub(y1).max(1).min(orig_h.saturating_sub(y1));
        img = img.crop_imm(x1, y1, cw, ch);
    }

    let md = max_dim.clamp(256, 2560);
    if img.width() > md || img.height() > md {
        img = img.resize(md, md, image::imageops::FilterType::Triangle);
    }

    let mut rgb = img.to_rgb8();
    if grid {
        draw_grid_overlay(&mut rgb, crop_box);
    }

    let mut buf = Vec::new();
    let mut enc = JpegEncoder::new_with_quality(&mut buf, 82);
    enc.encode_image(&rgb).context("JPEG encode failed")?;
    std::fs::write(output, &buf).with_context(|| format!("failed to write {}", output.display()))?;

    Ok(json!({
        "ok": true,
        "width": rgb.width(),
        "height": rgb.height(),
        "orig_width": orig_w,
        "orig_height": orig_h,
        "grid": grid,
        "crop": crop_box,
        "bytes": buf.len(),
        "format": ImageFormat::Jpeg.extensions_str()[0],
    }))
}

fn cmd_probe() -> Result<serde_json::Value> {
    let (_conn, _eq, state) = connect_wayland()?;
    Ok(json!({
        "ok": true,
        "seat": state.seat.is_some(),
        "virtual_pointer": state.vp_mgr.is_some(),
        "virtual_keyboard": state.vk_mgr.is_some(),
    }))
}

fn cmd_move(x: u32, y: u32) -> Result<serde_json::Value> {
    let (_conn, mut eq, mut state) = connect_wayland()?;
    let qh = eq.handle();
    let mgr = state.vp_mgr.as_ref().context("zwlr_virtual_pointer_manager_v1 unavailable")?;
    let vp = mgr.create_virtual_pointer(state.seat.as_ref(), &qh, ());
    let nx = clamp_norm(x);
    let ny = clamp_norm(y);
    vp.motion_absolute(state.ts_ms(), nx, ny, EXTENT, EXTENT);
    vp.frame();
    eq.roundtrip(&mut state)?;
    vp.destroy();
    eq.roundtrip(&mut state)?;
    Ok(json!({"ok": true, "action": "move", "x": nx, "y": ny}))
}

fn cmd_click(x: u32, y: u32, button: &str, clicks: u32) -> Result<serde_json::Value> {
    let btn = button_code(button)?;
    let (_conn, mut eq, mut state) = connect_wayland()?;
    let qh = eq.handle();
    let mgr = state.vp_mgr.as_ref().context("zwlr_virtual_pointer_manager_v1 unavailable")?;
    let vp = mgr.create_virtual_pointer(state.seat.as_ref(), &qh, ());
    let nx = clamp_norm(x);
    let ny = clamp_norm(y);
    vp.motion_absolute(state.ts_ms(), nx, ny, EXTENT, EXTENT);
    vp.frame();
    eq.roundtrip(&mut state)?;
    std::thread::sleep(Duration::from_millis(25));

    let count = clicks.clamp(1, 3);
    for i in 0..count {
        vp.button(state.ts_ms(), btn, wl_pointer::ButtonState::Pressed);
        vp.frame();
        eq.roundtrip(&mut state)?;
        std::thread::sleep(Duration::from_millis(30));
        vp.button(state.ts_ms(), btn, wl_pointer::ButtonState::Released);
        vp.frame();
        eq.roundtrip(&mut state)?;
        if i + 1 < count {
            std::thread::sleep(Duration::from_millis(50));
        }
    }
    vp.destroy();
    eq.roundtrip(&mut state)?;
    Ok(json!({"ok": true, "action": "click", "x": nx, "y": ny, "button": button, "clicks": count}))
}

fn cmd_drag(x1: u32, y1: u32, x2: u32, y2: u32, steps: u32, button: &str) -> Result<serde_json::Value> {
    let btn = button_code(button)?;
    let (_conn, mut eq, mut state) = connect_wayland()?;
    let qh = eq.handle();
    let mgr = state.vp_mgr.as_ref().context("zwlr_virtual_pointer_manager_v1 unavailable")?;
    let vp = mgr.create_virtual_pointer(state.seat.as_ref(), &qh, ());
    let sx = clamp_norm(x1);
    let sy = clamp_norm(y1);
    let ex = clamp_norm(x2);
    let ey = clamp_norm(y2);

    vp.motion_absolute(state.ts_ms(), sx, sy, EXTENT, EXTENT);
    vp.frame();
    eq.roundtrip(&mut state)?;
    std::thread::sleep(Duration::from_millis(25));

    vp.button(state.ts_ms(), btn, wl_pointer::ButtonState::Pressed);
    vp.frame();
    eq.roundtrip(&mut state)?;

    let n = steps.clamp(2, 40);
    for i in 1..=n {
        let t = i as f32 / n as f32;
        let px = (sx as f32 + (ex as f32 - sx as f32) * t).round() as u32;
        let py = (sy as f32 + (ey as f32 - sy as f32) * t).round() as u32;
        vp.motion_absolute(state.ts_ms(), px, py, EXTENT, EXTENT);
        vp.frame();
        eq.roundtrip(&mut state)?;
        std::thread::sleep(Duration::from_millis(15));
    }

    vp.button(state.ts_ms(), btn, wl_pointer::ButtonState::Released);
    vp.frame();
    eq.roundtrip(&mut state)?;
    vp.destroy();
    eq.roundtrip(&mut state)?;
    Ok(json!({"ok": true, "action": "drag", "from": [sx, sy], "to": [ex, ey], "steps": n}))
}

fn cmd_scroll(x: u32, y: u32, dy: i32, dx: i32) -> Result<serde_json::Value> {
    let (_conn, mut eq, mut state) = connect_wayland()?;
    let qh = eq.handle();
    let mgr = state.vp_mgr.as_ref().context("zwlr_virtual_pointer_manager_v1 unavailable")?;
    let vp = mgr.create_virtual_pointer(state.seat.as_ref(), &qh, ());
    let nx = clamp_norm(x);
    let ny = clamp_norm(y);
    vp.motion_absolute(state.ts_ms(), nx, ny, EXTENT, EXTENT);
    vp.frame();
    eq.roundtrip(&mut state)?;
    std::thread::sleep(Duration::from_millis(20));

    vp.axis_source(wl_pointer::AxisSource::Wheel);
    if dy != 0 {
        let d = dy.clamp(-20, 20);
        vp.axis_discrete(state.ts_ms(), wl_pointer::Axis::VerticalScroll, 15.0 * d as f64, d);
    }
    if dx != 0 {
        let d = dx.clamp(-20, 20);
        vp.axis_discrete(state.ts_ms(), wl_pointer::Axis::HorizontalScroll, 15.0 * d as f64, d);
    }
    vp.frame();
    eq.roundtrip(&mut state)?;
    vp.destroy();
    eq.roundtrip(&mut state)?;
    Ok(json!({"ok": true, "action": "scroll", "x": nx, "y": ny, "dy": dy, "dx": dx}))
}

fn cmd_keys(combo: &str) -> Result<serde_json::Value> {
    let parsed = parse_key_combo(combo)?;
    let (_conn, mut eq, mut state) = connect_wayland()?;
    let qh = eq.handle();
    let seat = state.seat.as_ref().context("wl_seat unavailable")?;
    let mgr = state.vk_mgr.as_ref().context("zwp_virtual_keyboard_manager_v1 unavailable")?;
    let vk = mgr.create_virtual_keyboard(seat, &qh, ());

    let ctx = xkb::Context::new(xkb::CONTEXT_NO_FLAGS);
    let keymap = xkb::Keymap::new_from_names(&ctx, "", "", "us", "", None, xkb::KEYMAP_COMPILE_NO_FLAGS)
        .context("failed to build US XKB keymap")?;
    let mut keymap_str = keymap.get_as_string(xkb::KEYMAP_FORMAT_TEXT_V1).into_bytes();
    keymap_str.push(0);

    let tmp_path = std::env::temp_dir().join(format!("iroha_cu_keymap_{}.xkb", std::process::id()));
    let mut file = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(true)
        .open(&tmp_path)
        .context("failed to create temp keymap file")?;
    let _ = std::fs::remove_file(&tmp_path);
    file.write_all(&keymap_str)?;
    file.seek(SeekFrom::Start(0))?;

    vk.keymap(
        wl_keyboard::KeymapFormat::XkbV1 as u32,
        file.as_fd(),
        keymap_str.len() as u32,
    );
    eq.roundtrip(&mut state)?;

    let mut mod_mask: u32 = 0;
    for &(code, bit) in &parsed.modifiers {
        vk.key(state.ts_ms(), code, 1);
        mod_mask |= bit;
        vk.modifiers(mod_mask, 0, 0, 0);
    }
    if !parsed.modifiers.is_empty() {
        eq.roundtrip(&mut state)?;
        std::thread::sleep(Duration::from_millis(15));
    }

    vk.key(state.ts_ms(), parsed.key, 1);
    eq.roundtrip(&mut state)?;
    std::thread::sleep(Duration::from_millis(25));
    vk.key(state.ts_ms(), parsed.key, 0);
    eq.roundtrip(&mut state)?;

    for &(code, _) in parsed.modifiers.iter().rev() {
        vk.key(state.ts_ms(), code, 0);
    }
    if !parsed.modifiers.is_empty() {
        vk.modifiers(0, 0, 0, 0);
        eq.roundtrip(&mut state)?;
    }

    vk.destroy();
    eq.roundtrip(&mut state)?;
    Ok(json!({"ok": true, "action": "keys", "combo": combo}))
}

fn run() -> Result<serde_json::Value> {
    let cli = Cli::parse();
    match cli.command {
        Commands::Probe => cmd_probe(),
        Commands::Move { x, y } => cmd_move(x, y),
        Commands::Click { x, y, button, clicks } => cmd_click(x, y, &button, clicks),
        Commands::Drag { x1, y1, x2, y2, steps, button } => cmd_drag(x1, y1, x2, y2, steps, &button),
        Commands::Scroll { x, y, dy, dx } => cmd_scroll(x, y, dy, dx),
        Commands::Keys { combo } => cmd_keys(&combo),
        Commands::AnnotateScreen { input, output, grid, crop, max_dim } => {
            cmd_annotate_screen(&input, &output, grid, crop.as_deref(), max_dim)
        }
    }
}

fn main() {
    match run() {
        Ok(val) => println!("{val}"),
        Err(err) => {
            println!("{}", json!({"ok": false, "error": format!("{err:#}")}));
            std::process::exit(1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_key_combo_variants() {
        let c1 = parse_key_combo("Ctrl+Shift+v").expect("valid combo");
        assert_eq!(c1.modifiers, vec![(29, 4), (42, 1)]);
        assert_eq!(c1.key, 47);

        let c2 = parse_key_combo("Return").expect("single key");
        assert!(c2.modifiers.is_empty());
        assert_eq!(c2.key, 28);

        assert!(parse_key_combo("InvalidMod+a").is_err());
        assert!(parse_key_combo("").is_err());
    }

    #[test]
    fn test_parse_crop_box_validation() {
        assert_eq!(parse_crop_box("100,200,500,600").unwrap(), [100, 200, 500, 600]);
        assert!(parse_crop_box("500,200,100,600").is_err());
        assert!(parse_crop_box("0,0,1001,500").is_err());
    }

    #[test]
    fn test_annotate_screen_crop_and_grid() {
        let dir = std::env::temp_dir();
        let in_png = dir.join("iroha_cu_test_in.png");
        let out_jpg = dir.join("iroha_cu_test_out.jpg");
        let img = RgbImage::from_fn(400, 300, |x, y| Rgb([(x % 255) as u8, (y % 255) as u8, 80]));
        img.save(&in_png).unwrap();

        let meta = cmd_annotate_screen(&in_png, &out_jpg, true, Some("200,100,800,700"), 1280).unwrap();
        assert_eq!(meta["ok"], true);
        assert_eq!(meta["grid"], true);
        assert!(meta["width"].as_u64().unwrap() > 0);
        assert!(out_jpg.exists());

        let _ = std::fs::remove_file(&in_png);
        let _ = std::fs::remove_file(&out_jpg);
    }
}
