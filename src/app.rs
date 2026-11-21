use std::sync::Arc;
use std::time::Instant;

use egui::{Color32, CornerRadius, FontId, Pos2, Stroke, Vec2};
use glam::DVec2;
use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::{ElementState, MouseButton, MouseScrollDelta, TouchPhase, WindowEvent};
use winit::event_loop::{ActiveEventLoop, EventLoopProxy};
use winit::keyboard::{Key, KeyCode, ModifiersState, NamedKey, PhysicalKey};
use winit::window::{CursorIcon, Window, WindowId};

use crate::camera::Camera;
use crate::document::Document;
use crate::ink::{InkKind, Stroke as InkStroke, StrokeBuilder};
use crate::renderer::{Renderer, Scene};
use crate::win_pen::{self, PenEvent, PenPhase};

/// Dark-canvas pen palette (crisp, high-contrast on #000).
const PEN_COLORS: [[u8; 4]; 7] = [
    [245, 247, 250, 255], // paper white
    [56, 189, 248, 255],  // sky
    [250, 204, 21, 255],  // amber
    [251, 113, 133, 255], // rose
    [74, 222, 128, 255],  // green
    [192, 132, 252, 255], // violet
    [251, 146, 60, 255],  // orange
];

/// Marker palette (rendered at fixed opacity behind ink).
const HIGHLIGHTER_COLORS: [[u8; 4]; 5] = [
    [253, 224, 71, 255],  // yellow
    [134, 239, 172, 255], // green
    [249, 168, 212, 255], // pink
    [125, 211, 252, 255], // blue
    [253, 186, 116, 255], // orange
];

const PEN_WIDTH_RANGE: (f32, f32) = (0.5, 16.0);
const HIGHLIGHTER_WIDTH_RANGE: (f32, f32) = (6.0, 64.0);

/// Command-line options used for automated verification and stress testing.
#[derive(Debug, Default, Clone)]
pub struct StartupOptions {
    pub screenshot_path: Option<std::path::PathBuf>,
    pub demo: bool,
    pub stress: usize,
    pub zoom_percent: Option<f64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DragAction {
    None,
    Pan,
    /// Vertical drag zoom anchored at the screen coordinate where drag started.
    /// Especially handy on a screenless Huion tablet (hold Z or Alt + drag).
    Zoom { anchor: [u64; 2] },
    /// Pen is down and laying ink.
    Ink,
}

impl DragAction {
    fn zoom(anchor: DVec2) -> Self {
        Self::Zoom {
            anchor: [anchor.x.to_bits(), anchor.y.to_bits()],
        }
    }

    fn zoom_anchor(self) -> Option<DVec2> {
        match self {
            Self::Zoom { anchor } => {
                Some(DVec2::new(f64::from_bits(anchor[0]), f64::from_bits(anchor[1])))
            }
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct ToolSettings {
    color: [u8; 4],
    /// Stroke width in logical points at the zoom level where the stroke is drawn.
    width_pt: f32,
}

pub struct EtchApp {
    window: Option<Arc<Window>>,
    renderer: Option<Renderer>,
    egui_ctx: egui::Context,
    egui_state: Option<egui_winit::State>,

    camera: Camera,
    scale_factor: f64,

    // Document & ink tools
    doc: Document,
    tool: InkKind,
    pen: ToolSettings,
    highlighter: ToolSettings,
    smoothing: f32,
    builder: Option<StrokeBuilder>,

    // Navigation & tool state
    pan_mode_toggled: bool,
    space_held: bool,
    space_press_time: Option<Instant>,
    space_press_origin: Option<DVec2>,
    space_panned: bool,
    zoom_key_held: bool,
    modifiers: ModifiersState,
    grid_enabled: bool,
    show_hints: bool,

    // Pointer tracking (physical pixels)
    cursor_pos: Option<DVec2>,
    last_cursor_pos: Option<DVec2>,
    drag_action: DragAction,
    active_touch_id: Option<u64>,
    pen_down_on_ui: bool,
    pointer_over_ui: bool,
    cursor_hidden: bool,
    pen_proxy: EventLoopProxy<PenEvent>,

    // Frame timing for FPS/ms HUD
    last_frame_instant: Instant,
    smoothed_frame_ms: f64,
    active_frame_count: u64,

    startup: StartupOptions,
}

impl EtchApp {
    pub fn new(startup: StartupOptions, pen_proxy: EventLoopProxy<PenEvent>) -> Self {
        let egui_ctx = egui::Context::default();
        configure_egui_theme(&egui_ctx);

        Self {
            window: None,
            renderer: None,
            egui_ctx,
            egui_state: None,
            camera: Camera::new(1440, 900),
            scale_factor: 1.0,
            doc: Document::new(),
            tool: InkKind::Pen,
            pen: ToolSettings {
                color: PEN_COLORS[0],
                width_pt: 2.0,
            },
            highlighter: ToolSettings {
                color: HIGHLIGHTER_COLORS[0],
                width_pt: 20.0,
            },
            smoothing: 0.35,
            builder: None,
            pan_mode_toggled: false,
            space_held: false,
            space_press_time: None,
            space_press_origin: None,
            space_panned: false,
            zoom_key_held: false,
            modifiers: ModifiersState::empty(),
            grid_enabled: true,
            show_hints: true,
            cursor_pos: None,
            last_cursor_pos: None,
            drag_action: DragAction::None,
            active_touch_id: None,
            pen_down_on_ui: false,
            pointer_over_ui: false,
            cursor_hidden: false,
            pen_proxy,
            last_frame_instant: Instant::now(),
            smoothed_frame_ms: 8.3,
            active_frame_count: 0,
            startup,
        }
    }

    fn is_pan_active(&self) -> bool {
        self.pan_mode_toggled || self.space_held
    }

    fn is_zoom_drag_modifier_active(&self) -> bool {
        self.zoom_key_held || self.modifiers.alt_key()
    }

    fn settings(&self) -> &ToolSettings {
        match self.tool {
            InkKind::Pen => &self.pen,
            InkKind::Highlighter => &self.highlighter,
        }
    }

    fn settings_mut(&mut self) -> &mut ToolSettings {
        match self.tool {
            InkKind::Pen => &mut self.pen,
            InkKind::Highlighter => &mut self.highlighter,
        }
    }

    fn width_range(&self) -> (f32, f32) {
        match self.tool {
            InkKind::Pen => PEN_WIDTH_RANGE,
            InkKind::Highlighter => HIGHLIGHTER_WIDTH_RANGE,
        }
    }

    fn select_tool(&mut self, tool: InkKind) {
        self.tool = tool;
        self.pan_mode_toggled = false;
        self.update_cursor_icon();
        self.request_redraw();
    }

    fn scale_width(&mut self, factor: f32) {
        let (lo, hi) = self.width_range();
        let s = self.settings_mut();
        s.width_pt = (s.width_pt * factor).clamp(lo, hi);
        self.request_redraw();
    }

    /// True when the pen hovering the canvas would lay ink (show reticle, hide OS cursor).
    fn ink_hover_active(&self) -> bool {
        self.drag_action == DragAction::Ink
            || (self.drag_action == DragAction::None
                && !self.is_pan_active()
                && !self.is_zoom_drag_modifier_active()
                && !self.pointer_over_ui
                && self.cursor_pos.is_some())
    }

    fn update_cursor_icon(&mut self) {
        let Some(window) = &self.window else { return };
        let icon = match self.drag_action {
            DragAction::Pan => CursorIcon::Grabbing,
            DragAction::Zoom { .. } => CursorIcon::NsResize,
            DragAction::Ink => CursorIcon::Crosshair,
            DragAction::None => {
                if self.space_held && self.space_panned {
                    CursorIcon::Grabbing
                } else if self.is_pan_active() {
                    CursorIcon::Grab
                } else if self.is_zoom_drag_modifier_active() {
                    CursorIcon::ZoomIn
                } else if self.pointer_over_ui {
                    CursorIcon::Default
                } else {
                    CursorIcon::Crosshair
                }
            }
        };
        window.set_cursor(icon);

        // The size/color reticle *is* the cursor while inking on a screenless tablet.
        let hide = self.ink_hover_active();
        if hide != self.cursor_hidden {
            window.set_cursor_visible(!hide);
            self.cursor_hidden = hide;
        }
    }

    fn request_redraw(&self) {
        if let Some(window) = &self.window {
            window.request_redraw();
        }
    }

    fn begin_stroke(&mut self, cursor: DVec2) {
        let world = self.camera.screen_to_world(cursor);
        let settings = *self.settings();
        let width = settings.width_pt as f64 * self.scale_factor / self.camera.zoom;
        self.builder = Some(StrokeBuilder::begin(
            world,
            self.tool,
            settings.color,
            width,
            self.smoothing as f64,
            1.0 / self.camera.zoom,
        ));
        self.drag_action = DragAction::Ink;
    }

    fn finish_stroke(&mut self) {
        if let Some(builder) = self.builder.take() {
            let id = self.doc.alloc_id();
            self.doc.commit_add(vec![builder.finish(id)]);
        }
        if self.drag_action == DragAction::Ink {
            self.drag_action = DragAction::None;
        }
    }

    fn undo(&mut self) {
        if self.builder.is_none() && self.doc.undo() {
            self.request_redraw();
        }
    }

    fn redo(&mut self) {
        if self.builder.is_none() && self.doc.redo() {
            self.request_redraw();
        }
    }

    fn build_hud(&mut self, gpu_label: &str) {
        let ctx = self.egui_ctx.clone();
        let zoom_pct = self.camera.zoom_percent();
        let fps = if self.smoothed_frame_ms > 0.01 {
            1000.0 / self.smoothed_frame_ms
        } else {
            0.0
        };
        let stats = self.renderer.as_ref().map(|r| r.stats()).unwrap_or_default();

        // ── Top-left: tool bar ────────────────────────────────────────────────
        egui::Area::new(egui::Id::unique("etch_top_left_bar"))
            .anchor(egui::Align2::LEFT_TOP, Vec2::new(14.0, 14.0))
            .show(&ctx, |ui| {
                hud_frame().show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing = Vec2::new(6.0, 0.0);
                        ui.label(
                            egui::RichText::new("ETCH")
                                .font(FontId::proportional(12.5))
                                .strong()
                                .color(Color32::from_rgb(225, 232, 240)),
                        );
                        ui.separator();

                        let inking = !self.is_pan_active();
                        let pen = ui
                            .add(pill_button("Pen  P", inking && self.tool == InkKind::Pen))
                            .on_hover_text("Monoline pen (P)");
                        if pen.clicked() {
                            self.select_tool(InkKind::Pen);
                            pen.surrender_focus();
                        }
                        let hl = ui
                            .add(pill_button(
                                "Highlighter  M",
                                inking && self.tool == InkKind::Highlighter,
                            ))
                            .on_hover_text("Highlighter — drawn behind ink (M)");
                        if hl.clicked() {
                            self.select_tool(InkKind::Highlighter);
                            hl.surrender_focus();
                        }
                        let pan = ui
                            .add(pill_button("Pan  H", self.is_pan_active()))
                            .on_hover_text(
                                "Toggle Pan mode (H or tap Space) · Hold Space + move pen to spring-pan",
                            );
                        if pan.clicked() {
                            self.pan_mode_toggled = !self.pan_mode_toggled;
                            self.update_cursor_icon();
                            pan.surrender_focus();
                        }

                        ui.separator();

                        let grid = ui
                            .add(pill_button("Grid  G", self.grid_enabled))
                            .on_hover_text("Toggle dot grid (G)");
                        if grid.clicked() {
                            self.grid_enabled = !self.grid_enabled;
                            grid.surrender_focus();
                        }

                        ui.separator();

                        let can_undo = self.doc.can_undo();
                        let can_redo = self.doc.can_redo();
                        let undo = ui
                            .add_enabled(can_undo, pill_button("Undo", false))
                            .on_hover_text("Undo (Ctrl+Z)");
                        if undo.clicked() {
                            self.undo();
                            undo.surrender_focus();
                        }
                        let redo = ui
                            .add_enabled(can_redo, pill_button("Redo", false))
                            .on_hover_text("Redo (Ctrl+Y / Ctrl+Shift+Z)");
                        if redo.clicked() {
                            self.redo();
                            redo.surrender_focus();
                        }
                    });
                });
            });

        // ── Left: tool properties (colors, size, smoothing) ───────────────────
        egui::Area::new(egui::Id::unique("etch_tool_panel"))
            .anchor(egui::Align2::LEFT_TOP, Vec2::new(14.0, 60.0))
            .show(&ctx, |ui| {
                hud_frame().show(ui, |ui| {
                    ui.set_width(196.0);
                    ui.spacing_mut().item_spacing = Vec2::new(6.0, 8.0);

                    let palette: &[[u8; 4]] = match self.tool {
                        InkKind::Pen => &PEN_COLORS,
                        InkKind::Highlighter => &HIGHLIGHTER_COLORS,
                    };
                    let current = self.settings().color;
                    ui.horizontal_wrapped(|ui| {
                        ui.spacing_mut().item_spacing = Vec2::new(5.0, 5.0);
                        for &c in palette {
                            if color_swatch(ui, c, c == current).clicked() {
                                self.settings_mut().color = c;
                            }
                        }
                    });

                    let (lo, hi) = self.width_range();
                    let mut width = self.settings().width_pt;
                    ui.horizontal(|ui| {
                        ui.label(small_label("Size"));
                        let r = ui.add(
                            egui::Slider::new(&mut width, lo..=hi)
                                .logarithmic(true)
                                .max_decimals(1)
                                .trailing_fill(true),
                        );
                        if r.changed() {
                            self.settings_mut().width_pt = width;
                        }
                        r.on_hover_text("Stroke size in points at the current zoom ( [ / ] )");
                    });

                    let mut smoothing = self.smoothing;
                    ui.horizontal(|ui| {
                        ui.label(small_label("Smooth"));
                        let r = ui.add(
                            egui::Slider::new(&mut smoothing, 0.0..=1.0)
                                .max_decimals(2)
                                .trailing_fill(true),
                        );
                        if r.changed() {
                            self.smoothing = smoothing;
                        }
                        r.on_hover_text("Stroke stabilization: 0 = raw pen, 1 = very smooth");
                    });
                });
            });

        // ── Top-right: zoom %, perf, ink stats ────────────────────────────────
        egui::Area::new(egui::Id::unique("etch_top_right_hud"))
            .anchor(egui::Align2::RIGHT_TOP, Vec2::new(-14.0, 14.0))
            .show(&ctx, |ui| {
                egui::Frame::NONE
                    .fill(Color32::from_rgba_unmultiplied(16, 16, 20, 225))
                    .stroke(Stroke::new(1.0, Color32::from_rgb(42, 42, 52)))
                    .corner_radius(CornerRadius::same(10))
                    .inner_margin(egui::Margin::symmetric(10, 6))
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.spacing_mut().item_spacing = Vec2::new(8.0, 0.0);

                            let zoom_text = if zoom_pct < 10.0 {
                                format!("{zoom_pct:.1}%")
                            } else {
                                format!("{zoom_pct:.0}%")
                            };
                            let zoom_btn = egui::Button::new(
                                egui::RichText::new(zoom_text)
                                    .font(FontId::monospace(12.5))
                                    .strong()
                                    .color(Color32::from_rgb(236, 240, 248)),
                            )
                            .fill(Color32::from_rgb(28, 28, 36))
                            .stroke(Stroke::new(1.0, Color32::from_rgb(52, 52, 64)))
                            .corner_radius(CornerRadius::same(6));
                            let zoom_resp = ui
                                .add(zoom_btn)
                                .on_hover_text("Click or press 0 to reset view to 100% at origin");
                            if zoom_resp.clicked() {
                                self.camera.reset();
                                zoom_resp.surrender_focus();
                            }

                            ui.separator();
                            ui.label(
                                egui::RichText::new(format!(
                                    "{} strokes · {} visible · {} draws",
                                    group_thousands(self.doc.len()),
                                    group_thousands(stats.visible_strokes),
                                    stats.draw_calls
                                ))
                                .font(FontId::monospace(11.5))
                                .color(Color32::from_rgb(138, 150, 168)),
                            )
                            .on_hover_text(format!(
                                "{} GPU ink points · F9 adds 50k stress strokes",
                                group_thousands(stats.gpu_points)
                            ));

                            ui.separator();
                            ui.label(
                                egui::RichText::new(format!(
                                    "{:.0} fps · {:.1} ms",
                                    fps, self.smoothed_frame_ms
                                ))
                                .font(FontId::monospace(11.5))
                                .color(Color32::from_rgb(138, 150, 168)),
                            )
                            .on_hover_text(gpu_label);
                        });
                    });
            });

        // ── Bottom-left: shortcut strip + live world coordinates ──────────────
        if self.show_hints {
            egui::Area::new(egui::Id::unique("etch_bottom_hints"))
                .anchor(egui::Align2::LEFT_BOTTOM, Vec2::new(14.0, -12.0))
                .interactable(false)
                .show(&ctx, |ui| {
                    let coords = if let Some(cp) = self.cursor_pos {
                        let w = self.camera.screen_to_world(cp);
                        format!("({:.0}, {:.0})", w.x, w.y)
                    } else {
                        format!("({:.0}, {:.0})", self.camera.center.x, self.camera.center.y)
                    };
                    ui.add(
                        egui::Label::new(
                            egui::RichText::new(format!(
                                "P Pen · M Highlighter · [ ] Size · Ctrl+Z / Ctrl+Y Undo/Redo · Space/H Pan · Scroll or Z+Drag Zoom · G Grid · 0 Reset · F1 Hints  ·  {coords}"
                            ))
                            .font(FontId::monospace(11.0))
                            .color(Color32::from_rgb(105, 112, 126)),
                        )
                        .extend(),
                    );
                });
        }

        // ── Hover reticle (exact stroke size & color for screenless tablets) ──
        let over_ui = ctx.is_pointer_over_egui() && self.drag_action == DragAction::None;
        if over_ui != self.pointer_over_ui {
            self.pointer_over_ui = over_ui;
            self.update_cursor_icon();
        }

        if !over_ui && let Some(pos_px) = self.cursor_pos {
            let pos_pt = Pos2::new(
                (pos_px.x / self.scale_factor) as f32,
                (pos_px.y / self.scale_factor) as f32,
            );
            let painter = ctx.layer_painter(egui::LayerId::new(
                egui::Order::Foreground,
                egui::Id::unique("etch_hover_reticle"),
            ));

            if self.drag_action == DragAction::Pan
                || (self.drag_action == DragAction::None && self.is_pan_active())
            {
                painter.circle_stroke(
                    pos_pt,
                    7.0,
                    Stroke::new(1.25, Color32::from_rgba_unmultiplied(56, 189, 248, 210)),
                );
            } else if matches!(self.drag_action, DragAction::Zoom { .. })
                || (self.drag_action == DragAction::None && self.is_zoom_drag_modifier_active())
            {
                painter.circle_stroke(
                    pos_pt,
                    9.0,
                    Stroke::new(1.25, Color32::from_rgba_unmultiplied(250, 204, 21, 220)),
                );
            } else {
                let s = *self.settings();
                let [r, g, b, _] = s.color;
                let radius = (s.width_pt * 0.5).max(0.6);
                match self.tool {
                    InkKind::Pen => {
                        painter.circle_filled(pos_pt, radius, Color32::from_rgba_unmultiplied(r, g, b, 235));
                    }
                    InkKind::Highlighter => {
                        painter.circle_filled(pos_pt, radius, Color32::from_rgba_unmultiplied(r, g, b, 96));
                        painter.circle_stroke(
                            pos_pt,
                            radius,
                            Stroke::new(1.0, Color32::from_rgba_unmultiplied(r, g, b, 190)),
                        );
                    }
                }
                if self.drag_action != DragAction::Ink {
                    // Faint locator ring so tiny nibs are easy to find without a screen.
                    painter.circle_stroke(
                        pos_pt,
                        radius + 4.0,
                        Stroke::new(1.0, Color32::from_rgba_unmultiplied(245, 248, 255, 60)),
                    );
                }
            }
        }
    }

    /// Builds the HUD, syncs ink to the GPU, and renders either to the swapchain or a PNG.
    fn draw_frame(&mut self, png_path: Option<&std::path::Path>) {
        let gpu_label = self
            .renderer
            .as_ref()
            .map(|r| r.gpu_label())
            .unwrap_or_default();

        let raw_input = match (&self.window, &mut self.egui_state) {
            (Some(window), Some(egui_state)) => egui_state.take_egui_input(window),
            _ => return,
        };
        let full_output = self.egui_ctx.clone().run_ui(raw_input, |_ui| {
            self.build_hud(&gpu_label);
        });

        if png_path.is_none()
            && let (Some(window), Some(egui_state)) = (&self.window, &mut self.egui_state)
        {
            egui_state.handle_platform_output(window, full_output.platform_output.clone());
        }

        let Some(renderer) = &mut self.renderer else { return };
        renderer.sync_document(&mut self.doc, &self.camera);

        let live: Option<InkStroke> = self.builder.as_ref().map(|b| b.preview());
        let scene = Scene {
            camera: &self.camera,
            scale_factor: self.scale_factor,
            grid_enabled: self.grid_enabled,
            doc: &self.doc,
            live: live.as_ref(),
        };

        if let Some(path) = png_path {
            match renderer.render_to_png(path, &scene, &self.egui_ctx, full_output) {
                Ok(()) => eprintln!("Saved verification screenshot to {}", path.display()),
                Err(err) => eprintln!("Screenshot failed: {err}"),
            }
            return;
        }

        match renderer.render(&scene, &self.egui_ctx, full_output) {
            Ok(()) => {}
            Err(wgpu::CurrentSurfaceTexture::Lost | wgpu::CurrentSurfaceTexture::Outdated) => {
                if let Some(window) = &self.window {
                    let s = window.inner_size();
                    renderer.resize(s.width, s.height);
                }
            }
            Err(wgpu::CurrentSurfaceTexture::Timeout) => {}
            Err(wgpu::CurrentSurfaceTexture::Occluded) => {}
            Err(err) => eprintln!("surface error: {err:?}"),
        }
    }
}

impl ApplicationHandler<PenEvent> for EtchApp {
    fn user_event(&mut self, _event_loop: &ActiveEventLoop, event: PenEvent) {
        let current = DVec2::new(event.x, event.y);
        let pos_pt = Pos2::new(
            (event.x / self.scale_factor) as f32,
            (event.y / self.scale_factor) as f32,
        );
        let egui_mods = egui::Modifiers {
            alt: self.modifiers.alt_key(),
            ctrl: self.modifiers.control_key(),
            shift: self.modifiers.shift_key(),
            mac_cmd: false,
            command: self.modifiers.control_key(),
        };

        // Keep egui informed of pen hover / HUD clicks & slider drags.
        let forward_move_to_egui = |state: &mut Option<egui_winit::State>| {
            if let Some(s) = state {
                s.egui_input_mut()
                    .events
                    .push(egui::Event::PointerMoved(pos_pt));
            }
        };
        let forward_btn_to_egui = |state: &mut Option<egui_winit::State>, pressed: bool| {
            if let Some(s) = state {
                s.egui_input_mut().events.push(egui::Event::PointerButton {
                    pos: pos_pt,
                    button: egui::PointerButton::Primary,
                    pressed,
                    modifiers: egui_mods,
                });
            }
        };

        match event.phase {
            PenPhase::Hover => {
                let prev = self.last_cursor_pos.unwrap_or(current);
                let delta = current - prev;
                let entered = self.cursor_pos.is_none();
                self.cursor_pos = Some(current);
                self.last_cursor_pos = Some(current);
                forward_move_to_egui(&mut self.egui_state);
                if entered {
                    self.update_cursor_icon();
                }

                // Spring-loaded hover-pan while holding Space (or Huion Space barrel button).
                if self.drag_action == DragAction::None && self.space_held {
                    let origin = *self.space_press_origin.get_or_insert(current);
                    let deadzone = 4.0 * self.scale_factor.max(1.0);
                    if self.space_panned {
                        self.camera.pan_by_screen_delta(delta);
                    } else if (current - origin).length() > deadzone {
                        self.space_panned = true;
                        self.camera.pan_by_screen_delta(current - origin);
                        self.update_cursor_icon();
                    }
                }
                self.request_redraw();
            }
            PenPhase::Down => {
                self.cursor_pos = Some(current);
                self.last_cursor_pos = Some(current);

                let over_hud = self.egui_ctx.is_pointer_over_egui();
                if over_hud {
                    self.pen_down_on_ui = true;
                    forward_move_to_egui(&mut self.egui_state);
                    forward_btn_to_egui(&mut self.egui_state, true);
                    self.request_redraw();
                    return;
                }

                self.pen_down_on_ui = false;
                if self.drag_action == DragAction::None {
                    self.active_touch_id = Some(event.id as u64);
                    if event.barrel {
                        self.drag_action = DragAction::Pan;
                    } else if self.is_zoom_drag_modifier_active() {
                        self.drag_action = DragAction::zoom(current);
                    } else if self.is_pan_active() {
                        self.drag_action = DragAction::Pan;
                    } else {
                        self.begin_stroke(current);
                    }
                }
                self.update_cursor_icon();
                self.request_redraw();
            }
            PenPhase::Move => {
                let prev = self.last_cursor_pos.unwrap_or(current);
                let delta = current - prev;
                self.cursor_pos = Some(current);
                self.last_cursor_pos = Some(current);

                if self.pen_down_on_ui {
                    forward_move_to_egui(&mut self.egui_state);
                    self.request_redraw();
                    return;
                }

                if self.active_touch_id == Some(event.id as u64) {
                    match self.drag_action {
                        DragAction::Ink => {
                            let world = self.camera.screen_to_world(current);
                            if let Some(builder) = &mut self.builder {
                                builder.push(world);
                            }
                        }
                        DragAction::Pan => {
                            self.camera.pan_by_screen_delta(delta);
                            if self.space_held {
                                self.space_panned = true;
                            }
                        }
                        DragAction::Zoom { .. } => {
                            if let Some(anchor) = self.drag_action.zoom_anchor() {
                                let zoom_factor =
                                    (-delta.y * 0.006 / self.scale_factor.max(1.0)).exp();
                                self.camera.zoom_at(anchor, zoom_factor);
                            }
                        }
                        DragAction::None => {}
                    }
                }
                self.request_redraw();
            }
            PenPhase::Up | PenPhase::Cancel => {
                self.cursor_pos = Some(current);
                self.last_cursor_pos = Some(current);

                if self.pen_down_on_ui {
                    self.pen_down_on_ui = false;
                    forward_move_to_egui(&mut self.egui_state);
                    forward_btn_to_egui(&mut self.egui_state, false);
                    self.request_redraw();
                    return;
                }

                if self.active_touch_id == Some(event.id as u64) {
                    self.active_touch_id = None;
                    if self.drag_action == DragAction::Ink {
                        if event.phase == PenPhase::Up
                            && let Some(builder) = &mut self.builder
                        {
                            builder.push(self.camera.screen_to_world(current));
                        }
                        self.finish_stroke();
                    } else if self.drag_action != DragAction::None {
                        self.drag_action = DragAction::None;
                    }
                    self.update_cursor_icon();
                    self.request_redraw();
                }
            }
        }
    }

    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_some() {
            return;
        }

        let mut attrs = Window::default_attributes()
            .with_title("Etch")
            .with_inner_size(LogicalSize::new(1440.0, 900.0))
            .with_min_inner_size(LogicalSize::new(640.0, 400.0));
        if self.startup.screenshot_path.is_some() {
            // Keep verification window invisible so automated screenshots never disrupt the desktop.
            attrs = attrs.with_visible(false);
        }

        let window = Arc::new(
            event_loop
                .create_window(attrs)
                .expect("failed to create window"),
        );

        self.scale_factor = window.scale_factor();
        let inner = window.inner_size();
        self.camera.set_viewport(inner.width, inner.height);

        let egui_state = egui_winit::State::new(
            self.egui_ctx.clone(),
            egui::ViewportId::ROOT,
            &window,
            Some(self.scale_factor as f32),
            Some(winit::window::Theme::Dark),
            None,
        );

        let renderer = Renderer::new(window.clone());

        if self.startup.screenshot_path.is_none() {
            win_pen::install(&window, self.pen_proxy.clone());
        }

        self.window = Some(window);
        self.renderer = Some(renderer);
        self.egui_state = Some(egui_state);

        if self.startup.demo {
            add_demo_strokes(&mut self.doc);
        }
        if self.startup.stress > 0 {
            self.doc.generate_stress(DVec2::ZERO, self.startup.stress);
        }
        if let Some(pct) = self.startup.zoom_percent {
            let center = self.camera.viewport * 0.5;
            self.camera.zoom_at(center, pct / 100.0);
        }
        self.update_cursor_icon();

        // `--screenshot <path>`: render two frames offscreen (egui finishes font/layout init on
        // frame 1) and write the exact GPU output to PNG.
        if let Some(path) = self.startup.screenshot_path.clone() {
            for _ in 0..2 {
                self.draw_frame(Some(&path));
            }
            event_loop.exit();
            return;
        }

        self.request_redraw();
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        _window_id: WindowId,
        event: WindowEvent,
    ) {
        // Forward events to egui first so HUD clicks never leak to the canvas.
        let mut egui_consumed = false;
        if let (Some(window), Some(egui_state)) = (&self.window, &mut self.egui_state) {
            let response = egui_state.on_window_event(window, &event);
            egui_consumed = response.consumed;
            if response.repaint {
                window.request_redraw();
            }
        }

        match event {
            WindowEvent::CloseRequested => {
                event_loop.exit();
            }
            WindowEvent::Resized(new_size) => {
                self.camera.set_viewport(new_size.width, new_size.height);
                if let Some(renderer) = &mut self.renderer {
                    renderer.resize(new_size.width, new_size.height);
                }
                self.request_redraw();
            }
            WindowEvent::ScaleFactorChanged { scale_factor, .. } => {
                self.scale_factor = scale_factor;
                self.request_redraw();
            }
            WindowEvent::Focused(false) => {
                // Never leave a half-drawn stroke or a stuck spring-pan when alt-tabbing away.
                self.finish_stroke();
                self.active_touch_id = None;
                self.pen_down_on_ui = false;
                self.space_held = false;
                self.space_panned = false;
                self.zoom_key_held = false;
                self.drag_action = DragAction::None;
                self.update_cursor_icon();
                self.request_redraw();
            }
            WindowEvent::ModifiersChanged(mods) => {
                self.modifiers = mods.state();
                self.update_cursor_icon();
                self.request_redraw();
            }
            WindowEvent::KeyboardInput { event, .. } => {
                let pressed = event.state == ElementState::Pressed;

                // Match Space via BOTH physical_key and logical_key: tablet drivers (like Huion)
                // inject synthetic keys with scancode 0, which winit exposes only via logical_key.
                let is_space = matches!(event.physical_key, PhysicalKey::Code(KeyCode::Space))
                    || matches!(event.logical_key, Key::Named(NamedKey::Space))
                    || matches!(&event.logical_key, Key::Character(s) if s.as_str() == " ");

                if is_space {
                    if pressed && !self.space_held {
                        self.space_held = true;
                        self.space_press_time = Some(Instant::now());
                        self.space_press_origin = self.cursor_pos;
                        self.space_panned = false;
                        self.update_cursor_icon();
                        self.request_redraw();
                    } else if !pressed && self.space_held {
                        let is_quick_tap = !self.space_panned
                            && self
                                .space_press_time
                                .is_some_and(|t| t.elapsed().as_millis() < 260);
                        self.space_held = false;
                        self.space_press_time = None;
                        self.space_press_origin = None;
                        self.space_panned = false;

                        if is_quick_tap {
                            // Quick click of Space (or Huion barrel button) toggles Pan mode!
                            self.pan_mode_toggled = !self.pan_mode_toggled;
                        } else if self.drag_action == DragAction::Pan && !self.pan_mode_toggled {
                            // Spring-loaded hold ended: snap cleanly back to previous tool.
                            self.drag_action = DragAction::None;
                        }
                        self.update_cursor_icon();
                        self.request_redraw();
                    }
                    return;
                }

                let ctrl = self.modifiers.control_key();
                let shift = self.modifiers.shift_key();

                if let PhysicalKey::Code(code) = event.physical_key {
                    match code {
                        // Undo / Redo (key-repeat allowed so holding Ctrl+Z rewinds quickly).
                        KeyCode::KeyZ if ctrl => {
                            if pressed {
                                if shift { self.redo() } else { self.undo() }
                            }
                        }
                        KeyCode::KeyY if ctrl => {
                            if pressed {
                                self.redo();
                            }
                        }
                        KeyCode::KeyZ => {
                            if self.zoom_key_held != pressed {
                                self.zoom_key_held = pressed;
                                self.update_cursor_icon();
                                self.request_redraw();
                            }
                        }
                        KeyCode::KeyP if pressed && !event.repeat => {
                            self.select_tool(InkKind::Pen);
                        }
                        KeyCode::KeyM if pressed && !event.repeat => {
                            self.select_tool(InkKind::Highlighter);
                        }
                        KeyCode::BracketLeft if pressed => self.scale_width(1.0 / 1.15),
                        KeyCode::BracketRight if pressed => self.scale_width(1.15),
                        KeyCode::KeyH if pressed && !event.repeat => {
                            self.pan_mode_toggled = !self.pan_mode_toggled;
                            self.update_cursor_icon();
                            self.request_redraw();
                        }
                        KeyCode::KeyG if pressed && !event.repeat => {
                            self.grid_enabled = !self.grid_enabled;
                            self.request_redraw();
                        }
                        KeyCode::KeyF if pressed && !event.repeat => {
                            self.camera.reset();
                            self.request_redraw();
                        }
                        KeyCode::Digit0 | KeyCode::Numpad0 | KeyCode::Home
                            if pressed && !event.repeat =>
                        {
                            self.camera.reset();
                            self.request_redraw();
                        }
                        KeyCode::Equal | KeyCode::NumpadAdd if pressed => {
                            let anchor = self.cursor_pos.unwrap_or(self.camera.viewport * 0.5);
                            self.camera.zoom_at(anchor, 1.2);
                            self.request_redraw();
                        }
                        KeyCode::Minus | KeyCode::NumpadSubtract if pressed => {
                            let anchor = self.cursor_pos.unwrap_or(self.camera.viewport * 0.5);
                            self.camera.zoom_at(anchor, 1.0 / 1.2);
                            self.request_redraw();
                        }
                        KeyCode::F1 if pressed && !event.repeat => {
                            self.show_hints = !self.show_hints;
                            self.request_redraw();
                        }
                        KeyCode::F9 if pressed && !event.repeat && self.builder.is_none() => {
                            // Stress test: 50k handwriting-like strokes (undoable as one step).
                            let t = Instant::now();
                            self.doc.generate_stress(self.camera.center, 50_000);
                            eprintln!("[etch] generated 50k stress strokes in {:?}", t.elapsed());
                            self.request_redraw();
                        }
                        _ => {}
                    }
                }
            }
            WindowEvent::Touch(touch) => {
                // Windows Ink styluses (e.g. Huion) arrive through WM_POINTER* which winit 0.30
                // translates into WindowEvent::Touch with full sub-pixel 200-300Hz history.
                let current = DVec2::new(touch.location.x, touch.location.y);

                match touch.phase {
                    TouchPhase::Started => {
                        let entered = self.cursor_pos.is_none();
                        self.cursor_pos = Some(current);
                        self.last_cursor_pos = Some(current);

                        if egui_consumed {
                            if entered {
                                self.update_cursor_icon();
                            }
                            self.request_redraw();
                            return;
                        }

                        if self.drag_action == DragAction::None {
                            self.active_touch_id = Some(touch.id);
                            if self.is_zoom_drag_modifier_active() {
                                self.drag_action = DragAction::zoom(current);
                            } else if self.is_pan_active() {
                                self.drag_action = DragAction::Pan;
                            } else {
                                self.begin_stroke(current);
                            }
                        }
                        self.update_cursor_icon();
                        self.request_redraw();
                    }
                    TouchPhase::Moved => {
                        let prev = self.last_cursor_pos.unwrap_or(current);
                        let delta = current - prev;
                        let entered = self.cursor_pos.is_none();
                        self.cursor_pos = Some(current);
                        self.last_cursor_pos = Some(current);
                        if entered {
                            self.update_cursor_icon();
                        }

                        if self.active_touch_id == Some(touch.id) {
                            match self.drag_action {
                                DragAction::Ink => {
                                    let world = self.camera.screen_to_world(current);
                                    if let Some(builder) = &mut self.builder {
                                        builder.push(world);
                                    }
                                }
                                DragAction::Pan => {
                                    self.camera.pan_by_screen_delta(delta);
                                    if self.space_held {
                                        self.space_panned = true;
                                    }
                                }
                                DragAction::Zoom { .. } => {
                                    if let Some(anchor) = self.drag_action.zoom_anchor() {
                                        let zoom_factor =
                                            (-delta.y * 0.006 / self.scale_factor.max(1.0)).exp();
                                        self.camera.zoom_at(anchor, zoom_factor);
                                    }
                                }
                                DragAction::None => {}
                            }
                        } else if self.drag_action == DragAction::None && self.space_held {
                            // Pen hovering while holding Space / barrel button: spring-pan.
                            let origin = *self.space_press_origin.get_or_insert(current);
                            let deadzone = 4.0 * self.scale_factor.max(1.0);
                            if self.space_panned {
                                self.camera.pan_by_screen_delta(delta);
                            } else if (current - origin).length() > deadzone {
                                self.space_panned = true;
                                self.camera.pan_by_screen_delta(current - origin);
                                self.update_cursor_icon();
                            }
                        }

                        self.request_redraw();
                    }
                    TouchPhase::Ended | TouchPhase::Cancelled => {
                        self.cursor_pos = Some(current);
                        self.last_cursor_pos = Some(current);

                        if self.active_touch_id == Some(touch.id) {
                            self.active_touch_id = None;
                            if self.drag_action == DragAction::Ink {
                                if touch.phase == TouchPhase::Ended
                                    && let Some(builder) = &mut self.builder
                                {
                                    builder.push(self.camera.screen_to_world(current));
                                }
                                self.finish_stroke();
                            } else if self.drag_action != DragAction::None {
                                self.drag_action = DragAction::None;
                            }
                            self.update_cursor_icon();
                            self.request_redraw();
                        }
                    }
                }
            }
            WindowEvent::MouseInput { state, button, .. } => {
                if self.active_touch_id.is_some() {
                    return;
                }
                if egui_consumed && state == ElementState::Pressed {
                    return;
                }

                match state {
                    ElementState::Pressed => {
                        if self.drag_action == DragAction::Ink {
                            return; // ignore extra buttons while the pen is down
                        }
                        let cursor = self.cursor_pos.unwrap_or(self.camera.viewport * 0.5);
                        self.last_cursor_pos = Some(cursor);

                        match button {
                            // Middle or Right drag always pans immediately (great for pen barrel button!).
                            MouseButton::Middle | MouseButton::Right => {
                                self.drag_action = DragAction::Pan;
                            }
                            MouseButton::Left => {
                                if self.is_zoom_drag_modifier_active() {
                                    self.drag_action = DragAction::zoom(cursor);
                                } else if self.is_pan_active() {
                                    self.drag_action = DragAction::Pan;
                                } else {
                                    self.begin_stroke(cursor);
                                }
                            }
                            _ => {}
                        }
                        self.update_cursor_icon();
                        self.request_redraw();
                    }
                    ElementState::Released => {
                        if self.drag_action == DragAction::Ink {
                            if button == MouseButton::Left {
                                self.finish_stroke();
                                self.update_cursor_icon();
                                self.request_redraw();
                            }
                        } else if self.drag_action != DragAction::None {
                            self.drag_action = DragAction::None;
                            self.update_cursor_icon();
                            self.request_redraw();
                        }
                    }
                }
            }
            WindowEvent::CursorMoved { position, .. } => {
                if self.active_touch_id.is_some() {
                    return;
                }
                let current = DVec2::new(position.x, position.y);
                let prev = self.last_cursor_pos.unwrap_or(current);
                let delta = current - prev;

                let entered = self.cursor_pos.is_none();
                self.cursor_pos = Some(current);
                self.last_cursor_pos = Some(current);
                if entered {
                    self.update_cursor_icon();
                }

                match self.drag_action {
                    DragAction::Ink => {
                        let world = self.camera.screen_to_world(current);
                        if let Some(builder) = &mut self.builder {
                            builder.push(world);
                        }
                    }
                    DragAction::Pan => {
                        self.camera.pan_by_screen_delta(delta);
                        if self.space_held {
                            self.space_panned = true;
                        }
                    }
                    DragAction::Zoom { .. } => {
                        if let Some(anchor) = self.drag_action.zoom_anchor() {
                            // Dragging up zooms in, dragging down zooms out (smooth exponential).
                            let zoom_factor = (-delta.y * 0.006 / self.scale_factor.max(1.0)).exp();
                            self.camera.zoom_at(anchor, zoom_factor);
                        }
                    }
                    DragAction::None => {
                        // Spring-loaded hover-pan: hold Space (e.g. Huion pen barrel button)
                        // and glide the pen without even touching the tablet surface!
                        if self.space_held {
                            let origin = *self.space_press_origin.get_or_insert(current);
                            let deadzone = 4.0 * self.scale_factor.max(1.0);
                            if self.space_panned {
                                self.camera.pan_by_screen_delta(delta);
                            } else if (current - origin).length() > deadzone {
                                self.space_panned = true;
                                // Apply full delta from press origin so there's zero lost motion.
                                self.camera.pan_by_screen_delta(current - origin);
                                self.update_cursor_icon();
                            }
                        }
                    }
                }

                self.request_redraw();
            }
            WindowEvent::CursorLeft { .. } => {
                self.cursor_pos = None;
                self.update_cursor_icon();
                self.request_redraw();
            }
            WindowEvent::MouseWheel { delta, .. } => {
                if egui_consumed {
                    return;
                }

                let scroll_y = match delta {
                    MouseScrollDelta::LineDelta(_, y) => y as f64 * 40.0,
                    MouseScrollDelta::PixelDelta(pos) => pos.y,
                };

                if scroll_y.abs() > 1e-6 {
                    let anchor = self.cursor_pos.unwrap_or(self.camera.viewport * 0.5);
                    // Smooth exponential zoom anchored exactly at cursor.
                    let factor = (scroll_y * 0.0028).exp();
                    self.camera.zoom_at(anchor, factor);
                    self.request_redraw();
                }
            }
            WindowEvent::RedrawRequested => {
                let now = Instant::now();
                let dt_ms = now.duration_since(self.last_frame_instant).as_secs_f64() * 1000.0;
                self.last_frame_instant = now;
                // Only update EMA during active frames (ignore long idle gaps).
                if dt_ms < 250.0 {
                    self.active_frame_count += 1;
                    let alpha = if self.active_frame_count < 10 { 0.3 } else { 0.1 };
                    self.smoothed_frame_ms =
                        self.smoothed_frame_ms * (1.0 - alpha) + dt_ms * alpha;
                }
                self.draw_frame(None);
            }
            _ => {}
        }
    }
}

fn hud_frame() -> egui::Frame {
    egui::Frame::NONE
        .fill(Color32::from_rgba_unmultiplied(16, 16, 20, 225))
        .stroke(Stroke::new(1.0, Color32::from_rgb(42, 42, 52)))
        .corner_radius(CornerRadius::same(10))
        .inner_margin(egui::Margin::symmetric(8, 6))
}

fn pill_button(text: &str, active: bool) -> egui::Button<'static> {
    egui::Button::new(
        egui::RichText::new(text.to_owned())
            .font(FontId::proportional(12.0))
            .color(if active {
                Color32::from_rgb(8, 18, 28)
            } else {
                Color32::from_rgb(210, 215, 224)
            }),
    )
    .fill(if active {
        Color32::from_rgb(56, 189, 248)
    } else {
        Color32::from_rgb(28, 28, 35)
    })
    .stroke(Stroke::new(
        1.0,
        if active {
            Color32::from_rgb(125, 211, 252)
        } else {
            Color32::from_rgb(52, 52, 64)
        },
    ))
    .corner_radius(CornerRadius::same(7))
}

fn small_label(text: &str) -> egui::RichText {
    egui::RichText::new(text)
        .font(FontId::proportional(11.5))
        .color(Color32::from_rgb(138, 150, 168))
}

fn color_swatch(ui: &mut egui::Ui, c: [u8; 4], selected: bool) -> egui::Response {
    let (rect, resp) = ui.allocate_exact_size(Vec2::splat(22.0), egui::Sense::click());
    let painter = ui.painter();
    let center = rect.center();
    let fill = Color32::from_rgb(c[0], c[1], c[2]);
    if selected {
        painter.circle_stroke(center, 10.0, Stroke::new(1.5, Color32::from_rgb(236, 240, 248)));
    } else if resp.hovered() {
        painter.circle_stroke(center, 10.0, Stroke::new(1.0, Color32::from_rgb(90, 96, 110)));
    }
    painter.circle_filled(center, 7.0, fill);
    resp
}

fn group_thousands(n: usize) -> String {
    let s = n.to_string();
    let mut out = String::with_capacity(s.len() + s.len() / 3);
    for (i, ch) in s.chars().enumerate() {
        if i > 0 && (s.len() - i) % 3 == 0 {
            out.push(',');
        }
        out.push(ch);
    }
    out
}

/// Small handwritten-looking demo scene for `--demo` screenshots: wavy "text" lines in every pen
/// color, overlapping highlighters (to show MAX blending behind ink), dots, and a hairline.
fn add_demo_strokes(doc: &mut Document) {
    let mut strokes = Vec::new();
    let mut add = |doc: &mut Document, kind: InkKind, color: [u8; 4], width: f64, pts: Vec<DVec2>| {
        let id = doc.alloc_id();
        strokes.push(InkStroke::from_positions(id, kind, color, width, &pts));
    };

    // Highlighters first (drawn behind ink regardless of order anyway).
    add(doc, InkKind::Highlighter, HIGHLIGHTER_COLORS[0], 28.0,
        vec![DVec2::new(-520.0, -175.0), DVec2::new(260.0, -175.0)]);
    add(doc, InkKind::Highlighter, HIGHLIGHTER_COLORS[0], 28.0,
        (0..=40).map(|i| {
            let t = i as f64 / 40.0;
            DVec2::new(-480.0 + t * 520.0, -40.0 + ((t * 18.0).sin() * 14.0))
        }).collect());
    add(doc, InkKind::Highlighter, HIGHLIGHTER_COLORS[1], 34.0,
        vec![DVec2::new(-120.0, -260.0), DVec2::new(-60.0, 220.0)]);
    add(doc, InkKind::Highlighter, HIGHLIGHTER_COLORS[2], 24.0,
        vec![DVec2::new(-520.0, 95.0), DVec2::new(120.0, 95.0)]);

    // Wavy handwriting-like lines.
    for (row, &color) in PEN_COLORS.iter().enumerate().take(5) {
        let y = -180.0 + row as f64 * 68.0;
        let freq = 0.045 + row as f64 * 0.012;
        let pts = (0..=260)
            .map(|i| {
                let x = -520.0 + i as f64 * 3.0;
                DVec2::new(x, y + (x * freq).sin() * 14.0 + (x * freq * 2.7).cos() * 5.0)
            })
            .collect();
        add(doc, InkKind::Pen, color, 1.5 + row as f64 * 0.8, pts);
    }

    // Spiral.
    let spiral = (0..=600)
        .map(|i| {
            let a = i as f64 * 0.05;
            DVec2::new(470.0, 120.0) + DVec2::new(a.cos(), a.sin()) * (4.0 + a * 4.6)
        })
        .collect();
    add(doc, InkKind::Pen, PEN_COLORS[1], 1.6, spiral);

    // Dots of increasing size + a hairline (tests min-radius fade).
    for i in 0..6 {
        let p = DVec2::new(-520.0 + i as f64 * 34.0, 260.0);
        add(doc, InkKind::Pen, PEN_COLORS[6], 2.0 + i as f64 * 2.5, vec![p]);
    }
    add(doc, InkKind::Pen, PEN_COLORS[0], 0.4,
        vec![DVec2::new(-520.0, 320.0), DVec2::new(200.0, 300.0)]);

    // Bold arrow (round joins).
    add(doc, InkKind::Pen, PEN_COLORS[3], 5.0,
        vec![DVec2::new(140.0, 230.0), DVec2::new(300.0, 230.0), DVec2::new(270.0, 205.0),
             DVec2::new(300.0, 230.0), DVec2::new(270.0, 255.0)]);

    doc.commit_add(strokes);
}

fn configure_egui_theme(ctx: &egui::Context) {
    let mut visuals = egui::Visuals::dark();
    visuals.panel_fill = Color32::from_rgb(14, 14, 18);
    visuals.window_fill = Color32::from_rgb(16, 16, 20);
    visuals.selection.bg_fill = Color32::from_rgb(56, 189, 248);
    ctx.set_visuals(visuals);
}
