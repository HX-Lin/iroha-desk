use anyhow::{Context, Result};
use raw_window_handle::{RawDisplayHandle, RawWindowHandle, WaylandDisplayHandle, WaylandWindowHandle};
use std::os::unix::io::AsRawFd;
use std::ptr::NonNull;
use wayland_client::protocol::{
    wl_compositor::WlCompositor,
    wl_keyboard::{self, KeyState, KeymapFormat, WlKeyboard},
    wl_pointer::{self, ButtonState, WlPointer},
    wl_registry::{self, WlRegistry},
    wl_seat::{self, Capability, WlSeat},
    wl_surface::WlSurface,
};
use wayland_client::{Connection, Dispatch, EventQueue, Proxy, QueueHandle, WEnum};
use wayland_protocols::wp::text_input::zv3::client::{
    zwp_text_input_manager_v3::ZwpTextInputManagerV3,
    zwp_text_input_v3::{self, ContentHint, ContentPurpose, ZwpTextInputV3},
};
use wayland_protocols::xdg::shell::client::{
    xdg_surface::{self, XdgSurface},
    xdg_toplevel::{self, XdgToplevel},
    xdg_wm_base::{self, XdgWmBase},
};
use wayland_protocols_wlr::layer_shell::v1::client::{
    zwlr_layer_shell_v1::{Layer, ZwlrLayerShellV1},
    zwlr_layer_surface_v1::{self, Anchor, KeyboardInteractivity, ZwlrLayerSurfaceV1},
};
use xkbcommon::xkb;

#[derive(Clone, Debug)]
pub enum WindowEvent {
    Egui(egui::Event),
    PointerMovedNorm(f32, f32),
    DragStart,
    DragDelta(f32, f32),
    DragEnd { was_drag: bool },
    ToggleKeytar,
    Escape,
    CloseRequested,
    Resized(u32, u32),
}

struct WaylandState {
    compositor: Option<WlCompositor>,
    layer_shell: Option<ZwlrLayerShellV1>,
    xdg_wm_base: Option<XdgWmBase>,
    seat: Option<WlSeat>,
    text_input_mgr: Option<ZwpTextInputManagerV3>,

    surface: Option<WlSurface>,
    layer_surface: Option<ZwlrLayerSurfaceV1>,
    xdg_surface: Option<XdgSurface>,
    xdg_toplevel: Option<XdgToplevel>,
    pointer: Option<WlPointer>,
    keyboard: Option<WlKeyboard>,
    text_input: Option<ZwpTextInputV3>,

    configured: bool,
    closed: bool,
    width: u32,
    height: u32,
    margin_left: i32,
    margin_top: i32,

    pointer_pos: (f32, f32),
    last_pointer_serial: u32,
    left_down: bool,
    drag_pressing: bool,
    drag_started: bool,
    drag_press_pos: (f32, f32),
    drag_last_pos: (f32, f32),
    pointer_over_ui: bool,
    ui_wants_keyboard: bool,
    ui_rects: Vec<[i32; 4]>,
    keyboard_focused: bool,
    text_input_entered: bool,
    ime_enabled: bool,
    last_ime_rect: Option<[i32; 4]>,
    preedit_active: bool,
    pending_preedit_seen: bool,

    xkb_ctx: xkb::Context,
    xkb_state: Option<xkb::State>,
    modifiers: egui::Modifiers,

    pending_preedit: Option<String>,
    pending_commit: Option<String>,

    events: Vec<WindowEvent>,
}

impl WaylandState {
    fn new(width: u32, height: u32, margin_left: i32, margin_top: i32) -> Self {
        Self {
            compositor: None,
            layer_shell: None,
            xdg_wm_base: None,
            seat: None,
            text_input_mgr: None,
            surface: None,
            layer_surface: None,
            xdg_surface: None,
            xdg_toplevel: None,
            pointer: None,
            keyboard: None,
            text_input: None,
            configured: false,
            closed: false,
            width,
            height,
            margin_left,
            margin_top,
            pointer_pos: (width as f32 * 0.5, height as f32 * 0.5),
            last_pointer_serial: 0,
            left_down: false,
            drag_pressing: false,
            drag_started: false,
            drag_press_pos: (0.0, 0.0),
            drag_last_pos: (0.0, 0.0),
            pointer_over_ui: false,
            ui_wants_keyboard: false,
            ui_rects: Vec::new(),
            keyboard_focused: false,
            text_input_entered: false,
            ime_enabled: false,
            last_ime_rect: None,
            preedit_active: false,
            pending_preedit_seen: false,
            xkb_ctx: xkb::Context::new(xkb::CONTEXT_NO_FLAGS),
            xkb_state: None,
            modifiers: egui::Modifiers::NONE,
            pending_preedit: None,
            pending_commit: None,
            events: Vec::new(),
        }
    }

    fn is_point_in_ui(&self, x: f32, y: f32) -> bool {
        let pad = 4.0_f32;
        self.ui_rects.iter().any(|&[bx, by, bw, bh]| {
            x >= (bx as f32 - pad)
                && x <= ((bx + bw) as f32 + pad)
                && y >= (by as f32 - pad)
                && y <= ((by + bh) as f32 + pad)
        })
    }
}

impl Dispatch<WlRegistry, ()> for WaylandState {
    fn event(
        state: &mut Self,
        registry: &WlRegistry,
        event: wl_registry::Event,
        _: &(),
        _: &Connection,
        qh: &QueueHandle<Self>,
    ) {
        if let wl_registry::Event::Global { name, interface, version } = event {
            match interface.as_str() {
                "wl_compositor" => {
                    state.compositor = Some(registry.bind::<WlCompositor, _, _>(name, version.min(5), qh, ()));
                }
                "zwlr_layer_shell_v1" => {
                    state.layer_shell = Some(registry.bind::<ZwlrLayerShellV1, _, _>(name, version.min(4), qh, ()));
                }
                "xdg_wm_base" => {
                    state.xdg_wm_base = Some(registry.bind::<XdgWmBase, _, _>(name, version.min(5), qh, ()));
                }
                "wl_seat" => {
                    state.seat = Some(registry.bind::<WlSeat, _, _>(name, version.min(7), qh, ()));
                }
                "zwp_text_input_manager_v3" => {
                    state.text_input_mgr = Some(registry.bind::<ZwpTextInputManagerV3, _, _>(name, version.min(1), qh, ()));
                }
                _ => {}
            }
        }
    }
}

wayland_client::delegate_noop!(WaylandState: ignore WlCompositor);
wayland_client::delegate_noop!(WaylandState: ignore WlSurface);
wayland_client::delegate_noop!(WaylandState: ignore wayland_client::protocol::wl_region::WlRegion);
wayland_client::delegate_noop!(WaylandState: ignore ZwlrLayerShellV1);
wayland_client::delegate_noop!(WaylandState: ignore ZwpTextInputManagerV3);

impl Dispatch<XdgWmBase, ()> for WaylandState {
    fn event(
        _: &mut Self,
        wm: &XdgWmBase,
        event: xdg_wm_base::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        if let xdg_wm_base::Event::Ping { serial } = event {
            wm.pong(serial);
        }
    }
}

impl Dispatch<XdgSurface, ()> for WaylandState {
    fn event(
        state: &mut Self,
        xdg_surf: &XdgSurface,
        event: xdg_surface::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        if let xdg_surface::Event::Configure { serial } = event {
            xdg_surf.ack_configure(serial);
            let was_configured = state.configured;
            state.configured = true;
            if !was_configured {
                if let Some(surf) = &state.surface {
                    surf.commit();
                }
            }
        }
    }
}

impl Dispatch<XdgToplevel, ()> for WaylandState {
    fn event(
        state: &mut Self,
        _: &XdgToplevel,
        event: xdg_toplevel::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        match event {
            xdg_toplevel::Event::Configure { width, height, .. } => {
                if width > 0 && height > 0 && (width as u32 != state.width || height as u32 != state.height) {
                    state.width = width as u32;
                    state.height = height as u32;
                    state.events.push(WindowEvent::Resized(state.width, state.height));
                }
            }
            xdg_toplevel::Event::Close => {
                state.closed = true;
                state.events.push(WindowEvent::CloseRequested);
            }
            _ => {}
        }
    }
}

impl Dispatch<ZwlrLayerSurfaceV1, ()> for WaylandState {
    fn event(
        state: &mut Self,
        ls: &ZwlrLayerSurfaceV1,
        event: zwlr_layer_surface_v1::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        match event {
            zwlr_layer_surface_v1::Event::Configure { serial, width, height } => {
                ls.ack_configure(serial);
                let was_configured = state.configured;
                state.configured = true;
                if width > 0 && height > 0 && (width != state.width || height != state.height) {
                    state.width = width;
                    state.height = height;
                    state.events.push(WindowEvent::Resized(width, height));
                }
                if !was_configured {
                    if let Some(surf) = &state.surface {
                        surf.commit();
                    }
                }
            }
            zwlr_layer_surface_v1::Event::Closed => {
                state.closed = true;
                state.events.push(WindowEvent::CloseRequested);
            }
            _ => {}
        }
    }
}

impl Dispatch<WlSeat, ()> for WaylandState {
    fn event(
        state: &mut Self,
        seat: &WlSeat,
        event: wl_seat::Event,
        _: &(),
        _: &Connection,
        qh: &QueueHandle<Self>,
    ) {
        if let wl_seat::Event::Capabilities { capabilities: WEnum::Value(caps) } = event {
            if caps.contains(Capability::Pointer) && state.pointer.is_none() {
                state.pointer = Some(seat.get_pointer(qh, ()));
            }
            if caps.contains(Capability::Keyboard) && state.keyboard.is_none() {
                state.keyboard = Some(seat.get_keyboard(qh, ()));
            }
        }
    }
}

impl Dispatch<WlPointer, ()> for WaylandState {
    fn event(
        state: &mut Self,
        _: &WlPointer,
        event: wl_pointer::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        match event {
            wl_pointer::Event::Enter { serial, surface_x, surface_y, .. } => {
                state.last_pointer_serial = serial;
                state.pointer_pos = (surface_x as f32, surface_y as f32);
                state.events.push(WindowEvent::Egui(egui::Event::PointerMoved(egui::pos2(
                    surface_x as f32,
                    surface_y as f32,
                ))));
            }
            wl_pointer::Event::Leave { .. } => {
                state.events.push(WindowEvent::Egui(egui::Event::PointerGone));
            }
            wl_pointer::Event::Motion { surface_x, surface_y, .. } => {
                let px = surface_x as f32;
                let py = surface_y as f32;
                state.pointer_pos = (px, py);
                let nx = (px / state.width.max(1) as f32).clamp(0.0, 1.0);
                let ny = (py / state.height.max(1) as f32).clamp(0.0, 1.0);
                state.events.push(WindowEvent::PointerMovedNorm(nx, ny));
                state.events.push(WindowEvent::Egui(egui::Event::PointerMoved(egui::pos2(px, py))));

                if state.drag_pressing {
                    let dx = px - state.drag_press_pos.0;
                    let dy = py - state.drag_press_pos.1;
                    if !state.drag_started && (dx * dx + dy * dy).sqrt() > 6.0 {
                        state.drag_started = true;
                        state.drag_last_pos = (px, py);
                        state.events.push(WindowEvent::DragStart);
                    } else if state.drag_started {
                        let step_x = px - state.drag_last_pos.0;
                        let step_y = py - state.drag_last_pos.1;
                        state.drag_last_pos = (px, py);
                        state.events.push(WindowEvent::DragDelta(step_x, step_y));
                    }
                }
            }
            wl_pointer::Event::Button { serial, button, state: WEnum::Value(bstate), .. } => {
                state.last_pointer_serial = serial;
                let egui_btn = match button {
                    0x110 => Some(egui::PointerButton::Primary),
                    0x111 => Some(egui::PointerButton::Secondary),
                    0x112 => Some(egui::PointerButton::Middle),
                    _ => None,
                };
                let pressed = bstate == ButtonState::Pressed;
                if let Some(btn) = egui_btn {
                    state.events.push(WindowEvent::Egui(egui::Event::PointerButton {
                        pos: egui::pos2(state.pointer_pos.0, state.pointer_pos.1),
                        button: btn,
                        pressed,
                        modifiers: state.modifiers,
                    }));
                }
                if button == 0x110 {
                    state.left_down = pressed;
                    if pressed {
                        if !state.pointer_over_ui && !state.is_point_in_ui(state.pointer_pos.0, state.pointer_pos.1) {
                            state.drag_pressing = true;
                            state.drag_started = false;
                            state.drag_press_pos = state.pointer_pos;
                            state.drag_last_pos = state.pointer_pos;
                        }
                    } else if state.drag_pressing {
                        let was_drag = state.drag_started;
                        state.drag_pressing = false;
                        state.drag_started = false;
                        state.events.push(WindowEvent::DragEnd { was_drag });
                    }
                }
            }
            wl_pointer::Event::Axis { axis: WEnum::Value(ax), value, .. } => {
                let delta = match ax {
                    wl_pointer::Axis::VerticalScroll => egui::vec2(0.0, -(value as f32) * 3.0),
                    wl_pointer::Axis::HorizontalScroll => egui::vec2(-(value as f32) * 3.0, 0.0),
                    _ => egui::Vec2::ZERO,
                };
                if delta != egui::Vec2::ZERO {
                    state.events.push(WindowEvent::Egui(egui::Event::MouseWheel {
                        unit: egui::MouseWheelUnit::Point,
                        delta,
                        modifiers: state.modifiers,
                    }));
                }
            }
            _ => {}
        }
    }
}

impl Dispatch<WlKeyboard, ()> for WaylandState {
    fn event(
        state: &mut Self,
        _: &WlKeyboard,
        event: wl_keyboard::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        match event {
            wl_keyboard::Event::Keymap { format: WEnum::Value(KeymapFormat::XkbV1), fd, size } => {
                if let Ok(keymap) = unsafe {
                    xkb::Keymap::new_from_fd(
                        &state.xkb_ctx,
                        fd,
                        size as usize,
                        xkb::KEYMAP_FORMAT_TEXT_V1,
                        xkb::KEYMAP_COMPILE_NO_FLAGS,
                    )
                } {
                    if let Some(km) = keymap {
                        state.xkb_state = Some(xkb::State::new(&km));
                    }
                }
            }
            wl_keyboard::Event::Modifiers { mods_depressed, mods_latched, mods_locked, group, .. } => {
                if let Some(xs) = &mut state.xkb_state {
                    xs.update_mask(mods_depressed, mods_latched, mods_locked, 0, 0, group);
                    state.modifiers = egui::Modifiers {
                        alt: xs.mod_name_is_active(xkb::MOD_NAME_ALT, xkb::STATE_MODS_EFFECTIVE),
                        ctrl: xs.mod_name_is_active(xkb::MOD_NAME_CTRL, xkb::STATE_MODS_EFFECTIVE),
                        shift: xs.mod_name_is_active(xkb::MOD_NAME_SHIFT, xkb::STATE_MODS_EFFECTIVE),
                        mac_cmd: false,
                        command: xs.mod_name_is_active(xkb::MOD_NAME_CTRL, xkb::STATE_MODS_EFFECTIVE),
                    };
                }
            }
            wl_keyboard::Event::Enter { .. } => {
                state.keyboard_focused = true;
            }
            wl_keyboard::Event::Leave { .. } => {
                state.keyboard_focused = false;
                state.modifiers = egui::Modifiers::NONE;
            }
            wl_keyboard::Event::Key { key, state: WEnum::Value(kstate), .. } => {
                let pressed = kstate == KeyState::Pressed;
                let xkb_code = xkb::Keycode::new(key + 8);
                if let Some(xs) = &state.xkb_state {
                    let sym = xs.key_get_one_sym(xkb_code);
                    if pressed {
                        if sym == xkb::Keysym::Escape && !state.preedit_active {
                            state.events.push(WindowEvent::Escape);
                        } else if (sym == xkb::Keysym::g || sym == xkb::Keysym::G) && !state.ui_wants_keyboard {
                            state.events.push(WindowEvent::ToggleKeytar);
                        }
                    }
                    if let Some(ekey) = map_xkb_to_egui_key(sym) {
                        state.events.push(WindowEvent::Egui(egui::Event::Key {
                            key: ekey,
                            physical_key: Some(ekey),
                            pressed,
                            repeat: false,
                            modifiers: state.modifiers,
                        }));
                    }
                    if pressed && !state.preedit_active && !state.modifiers.ctrl && !state.modifiers.alt {
                        let txt = xs.key_get_utf8(xkb_code);
                        if !txt.is_empty() && txt.chars().all(|c| !c.is_control()) {
                            state.events.push(WindowEvent::Egui(egui::Event::Text(txt)));
                        }
                    }
                }
            }
            _ => {}
        }
    }
}

pub fn apply_text_input_done(
    preedit_active: &mut bool,
    commit: Option<String>,
    preedit: Option<String>,
    _preedit_seen: bool,
) -> Vec<egui::Event> {
    let mut out = Vec::new();
    if let Some(c) = commit {
        if !c.is_empty() {
            if *preedit_active {
                out.push(egui::Event::Ime(egui::ImeEvent::Commit(c)));
                *preedit_active = false;
            } else {
                out.push(egui::Event::Text(c));
            }
        }
    }
    if let Some(p) = preedit {
        if !p.is_empty() {
            if !*preedit_active {
                out.push(egui::Event::Ime(egui::ImeEvent::Enabled));
                *preedit_active = true;
            }
            out.push(egui::Event::Ime(egui::ImeEvent::Preedit(p)));
        } else if *preedit_active {
            out.push(egui::Event::Ime(egui::ImeEvent::Preedit(String::new())));
            out.push(egui::Event::Ime(egui::ImeEvent::Disabled));
            *preedit_active = false;
        }
    } else if *preedit_active {
        out.push(egui::Event::Ime(egui::ImeEvent::Preedit(String::new())));
        out.push(egui::Event::Ime(egui::ImeEvent::Disabled));
        *preedit_active = false;
    }
    out
}

impl Dispatch<ZwpTextInputV3, ()> for WaylandState {
    fn event(
        state: &mut Self,
        _: &ZwpTextInputV3,
        event: zwp_text_input_v3::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        match event {
            zwp_text_input_v3::Event::Enter { .. } => {
                state.text_input_entered = true;
                state.ime_enabled = false;
                state.last_ime_rect = None;
            }
            zwp_text_input_v3::Event::Leave { .. } => {
                state.text_input_entered = false;
                state.ime_enabled = false;
                state.last_ime_rect = None;
                state.pending_preedit = None;
                state.pending_commit = None;
                state.pending_preedit_seen = false;
                if state.preedit_active {
                    state.events.push(WindowEvent::Egui(egui::Event::Ime(egui::ImeEvent::Preedit(String::new()))));
                    state.events.push(WindowEvent::Egui(egui::Event::Ime(egui::ImeEvent::Disabled)));
                    state.preedit_active = false;
                }
            }
            zwp_text_input_v3::Event::PreeditString { text, .. } => {
                state.pending_preedit_seen = true;
                state.pending_preedit = Some(text.unwrap_or_default());
            }
            zwp_text_input_v3::Event::CommitString { text } => {
                if let Some(t) = text {
                    state.pending_commit = Some(t);
                }
            }
            zwp_text_input_v3::Event::Done { .. } => {
                let commit = state.pending_commit.take();
                let preedit = state.pending_preedit.take();
                let seen = std::mem::take(&mut state.pending_preedit_seen);
                for ev in apply_text_input_done(&mut state.preedit_active, commit, preedit, seen) {
                    state.events.push(WindowEvent::Egui(ev));
                }
            }
            _ => {}
        }
    }
}

fn map_xkb_to_egui_key(sym: xkb::Keysym) -> Option<egui::Key> {
    use xkb::Keysym as K;
    Some(match sym {
        K::Return | K::KP_Enter => egui::Key::Enter,
        K::BackSpace => egui::Key::Backspace,
        K::Delete | K::KP_Delete => egui::Key::Delete,
        K::Tab => egui::Key::Tab,
        K::Escape => egui::Key::Escape,
        K::Left | K::KP_Left => egui::Key::ArrowLeft,
        K::Right | K::KP_Right => egui::Key::ArrowRight,
        K::Up | K::KP_Up => egui::Key::ArrowUp,
        K::Down | K::KP_Down => egui::Key::ArrowDown,
        K::Home | K::KP_Home => egui::Key::Home,
        K::End | K::KP_End => egui::Key::End,
        K::space => egui::Key::Space,
        K::a | K::A => egui::Key::A,
        K::c | K::C => egui::Key::C,
        K::v | K::V => egui::Key::V,
        K::x | K::X => egui::Key::X,
        K::z | K::Z => egui::Key::Z,
        _ => return None,
    })
}

pub struct WaylandWindow {
    conn: Connection,
    event_queue: EventQueue<WaylandState>,
    state: WaylandState,
    qh: QueueHandle<WaylandState>,
    using_layer_shell: bool,
    last_rects: Vec<[i32; 4]>,
}

impl WaylandWindow {
    pub fn connect(width: u32, height: u32, margin_left: i32, margin_top: i32) -> Result<Self> {
        let conn = Connection::connect_to_env().context("Failed to connect to WAYLAND_DISPLAY")?;
        let mut event_queue: EventQueue<WaylandState> = conn.new_event_queue();
        let qh = event_queue.handle();
        let display = conn.display();
        let _registry = display.get_registry(&qh, ());

        let mut state = WaylandState::new(width, height, margin_left, margin_top);
        event_queue.roundtrip(&mut state)?;
        // Second roundtrip to receive seat capabilities
        event_queue.roundtrip(&mut state)?;

        let compositor = state.compositor.clone().context("Wayland compositor missing wl_compositor")?;
        let surface = compositor.create_surface(&qh, ());
        surface.set_opaque_region(None);
        state.surface = Some(surface.clone());

        let mut using_layer_shell = false;
        if let Some(ls_mgr) = &state.layer_shell {
            let ls = ls_mgr.get_layer_surface(
                &surface,
                None,
                Layer::Top,
                "iroha-pet".to_string(),
                &qh,
                (),
            );
            ls.set_size(width, height);
            ls.set_anchor(Anchor::Top | Anchor::Left);
            ls.set_exclusive_zone(0);
            ls.set_margin(margin_top, 0, 0, margin_left);
            ls.set_keyboard_interactivity(KeyboardInteractivity::OnDemand);
            surface.commit();
            state.layer_surface = Some(ls);
            using_layer_shell = true;
        } else if let Some(wm) = &state.xdg_wm_base {
            let xs = wm.get_xdg_surface(&surface, &qh, ());
            let tl = xs.get_toplevel(&qh, ());
            tl.set_title("Iroha Desk".to_string());
            tl.set_app_id("iroha-avatar".to_string());
            surface.commit();
            state.xdg_surface = Some(xs);
            state.xdg_toplevel = Some(tl);
        } else {
            anyhow::bail!("Wayland compositor exposes neither zwlr_layer_shell_v1 nor xdg_wm_base");
        }

        if let (Some(tim), Some(seat)) = (&state.text_input_mgr, &state.seat) {
            state.text_input = Some(tim.get_text_input(seat, &qh, ()));
        }

        // Wait for initial configure
        for _ in 0..10 {
            event_queue.roundtrip(&mut state)?;
            if state.configured {
                break;
            }
        }

        eprintln!(
            "[iroha-avatar] Wayland surface ready ({}x{}, layer_shell={}, ime={})",
            state.width,
            state.height,
            using_layer_shell,
            state.text_input.is_some()
        );

        Ok(Self {
            conn,
            event_queue,
            state,
            qh,
            using_layer_shell,
            last_rects: Vec::new(),
        })
    }

    pub fn raw_handles(&self) -> (RawDisplayHandle, RawWindowHandle) {
        let disp_ptr = self.conn.backend().display_ptr() as *mut std::ffi::c_void;
        let surf_ptr = self.state.surface.as_ref().unwrap().id().as_ptr() as *mut std::ffi::c_void;
        let rdh = RawDisplayHandle::Wayland(WaylandDisplayHandle::new(
            NonNull::new(disp_ptr).expect("non-null wl_display"),
        ));
        let rwh = RawWindowHandle::Wayland(WaylandWindowHandle::new(
            NonNull::new(surf_ptr).expect("non-null wl_surface"),
        ));
        (rdh, rwh)
    }

    pub fn size(&self) -> (u32, u32) {
        (self.state.width, self.state.height)
    }

    pub fn is_closed(&self) -> bool {
        self.state.closed
    }

    pub fn set_ui_state(
        &mut self,
        pointer_over_ui: bool,
        wants_keyboard: bool,
        ime_rect: Option<[i32; 4]>,
        ui_rects: &[[i32; 4]],
    ) {
        self.state.pointer_over_ui = pointer_over_ui;
        self.state.ui_wants_keyboard = wants_keyboard;
        self.state.ui_rects.clear();
        self.state.ui_rects.extend_from_slice(ui_rects);

        if let Some(ti) = &self.state.text_input {
            if self.state.text_input_entered {
                if wants_keyboard && !self.state.ime_enabled {
                    ti.enable();
                    ti.set_content_type(ContentHint::None, ContentPurpose::Normal);
                    if let Some([x, y, w, h]) = ime_rect {
                        ti.set_cursor_rectangle(x, y, w.max(1), h.max(1));
                    }
                    ti.commit();
                    let _ = self.conn.flush();
                    self.state.ime_enabled = true;
                    self.state.last_ime_rect = ime_rect;
                } else if !wants_keyboard && self.state.ime_enabled {
                    ti.disable();
                    ti.commit();
                    let _ = self.conn.flush();
                    self.state.ime_enabled = false;
                    self.state.last_ime_rect = None;
                } else if wants_keyboard && self.state.ime_enabled {
                    if ime_rect.is_some() && ime_rect != self.state.last_ime_rect {
                        let [x, y, w, h] = ime_rect.unwrap();
                        ti.set_cursor_rectangle(x, y, w.max(1), h.max(1));
                        ti.commit();
                        let _ = self.conn.flush();
                        self.state.last_ime_rect = ime_rect;
                    }
                }
            }
        }
    }

    pub fn apply_drag_delta(&mut self, dx: f32, dy: f32) {
        if self.using_layer_shell {
            self.state.margin_left = (self.state.margin_left + dx.round() as i32).max(-(self.state.width as i32) / 2);
            self.state.margin_top = (self.state.margin_top + dy.round() as i32).max(0);
            if let Some(ls) = &self.state.layer_surface {
                ls.set_margin(self.state.margin_top, 0, 0, self.state.margin_left);
                let _ = self.conn.flush();
            }
        } else if let (Some(tl), Some(seat)) = (&self.state.xdg_toplevel, &self.state.seat) {
            tl._move(seat, self.state.last_pointer_serial);
        }
    }

    pub fn set_input_rects(&mut self, rects: &[[i32; 4]]) {
        if rects == self.last_rects.as_slice() {
            return;
        }
        self.last_rects = rects.to_vec();
        let (Some(comp), Some(surf)) = (&self.state.compositor, &self.state.surface) else {
            return;
        };
        let region = comp.create_region(&self.qh, ());
        for &[x, y, w, h] in rects {
            if w > 0 && h > 0 {
                region.add(x, y, w, h);
            }
        }
        surf.set_input_region(Some(&region));
        region.destroy();
        let _ = self.conn.flush();
    }

    pub fn poll_events(&mut self, timeout_ms: i32) -> Result<Vec<WindowEvent>> {
        let _ = self.conn.flush();
        self.event_queue.dispatch_pending(&mut self.state)?;

        if let Some(guard) = self.conn.prepare_read() {
            let fd = guard.connection_fd().as_raw_fd();
            let mut pfd = libc_pollfd {
                fd,
                events: 0x0001, // POLLIN
                revents: 0,
            };
            let ret = unsafe { poll(&mut pfd as *mut libc_pollfd, 1, timeout_ms) };
            if ret > 0 {
                let _ = guard.read();
            } else {
                drop(guard);
            }
        }
        self.event_queue.dispatch_pending(&mut self.state)?;
        Ok(std::mem::take(&mut self.state.events))
    }
}

#[repr(C)]
struct libc_pollfd {
    fd: i32,
    events: i16,
    revents: i16,
}

unsafe extern "C" {
    fn poll(fds: *mut libc_pollfd, nfds: usize, timeout: i32) -> i32;
}

#[cfg(test)]
mod tests {
    use super::apply_text_input_done;

    #[test]
    fn text_input_done_handles_consecutive_cjk_commits_and_direct_text() {
        let mut active = false;
        let ev1 = apply_text_input_done(&mut active, None, Some("nihao".to_string()), true);
        assert!(active);
        assert_eq!(
            ev1,
            vec![
                egui::Event::Ime(egui::ImeEvent::Enabled),
                egui::Event::Ime(egui::ImeEvent::Preedit("nihao".to_string())),
            ]
        );

        let ev2 = apply_text_input_done(&mut active, Some("你好".to_string()), None, false);
        assert!(!active);
        assert_eq!(
            ev2,
            vec![egui::Event::Ime(egui::ImeEvent::Commit("你好".to_string()))]
        );

        // Next Chinese word starts a fresh preedit session cleanly
        let ev3 = apply_text_input_done(&mut active, None, Some("shijie".to_string()), true);
        assert!(active);
        assert_eq!(
            ev3,
            vec![
                egui::Event::Ime(egui::ImeEvent::Enabled),
                egui::Event::Ime(egui::ImeEvent::Preedit("shijie".to_string())),
            ]
        );

        // Direct commit without preedit emits Event::Text so egui never drops it
        let mut direct_active = false;
        let ev4 = apply_text_input_done(&mut direct_active, Some("彩叶".to_string()), None, false);
        assert!(!direct_active);
        assert_eq!(ev4, vec![egui::Event::Text("彩叶".to_string())]);
    }
}
