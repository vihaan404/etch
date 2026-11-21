use std::sync::Arc;
use std::time::Instant;

use egui::{Color32, CornerRadius, FontId, Pos2, Stroke, Vec2};
use glam::DVec2;
use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::{ElementState, MouseButton, MouseScrollDelta, WindowEvent};
use winit::event_loop::ActiveEventLoop;
use winit::keyboard::{Key, KeyCode, ModifiersState, NamedKey, PhysicalKey};
use winit::window::{CursorIcon, Window, WindowId};

use crate::camera::Camera;
use crate::renderer::Renderer;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DragAction {
    None,
    Pan,
    /// Vertical drag zoom anchored at the screen coordinate where drag started.
    /// Especially handy on a screenless Huion tablet (hold Z or Alt + drag).
    Zoom { anchor: [u64; 2] },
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

pub struct EtchApp {
    window: Option<Arc<Window>>,
    renderer: Option<Renderer>,
    egui_ctx: egui::Context,
    egui_state: Option<egui_winit::State>,

    camera: Camera,
    scale_factor: f64,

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

    // Frame timing for FPS/ms HUD
    last_frame_instant: Instant,
    smoothed_frame_ms: f64,
    active_frame_count: u64,

    // Optional automated screenshot capture path (--screenshot <path.png>)
    screenshot_path: Option<std::path::PathBuf>,
}

impl EtchApp {
    pub fn new(screenshot_path: Option<std::path::PathBuf>) -> Self {
        let egui_ctx = egui::Context::default();
        configure_egui_theme(&egui_ctx);

        Self {
            window: None,
            renderer: None,
            egui_ctx,
            egui_state: None,
            camera: Camera::new(1440, 900),
            scale_factor: 1.0,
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
            last_frame_instant: Instant::now(),
            smoothed_frame_ms: 8.3,
            active_frame_count: 0,
            screenshot_path,
        }
    }

    fn is_pan_active(&self) -> bool {
        self.pan_mode_toggled || self.space_held
    }

    fn is_zoom_drag_modifier_active(&self) -> bool {
        self.zoom_key_held || self.modifiers.alt_key()
    }

    fn update_cursor_icon(&self) {
        let Some(window) = &self.window else { return };
        let icon = match self.drag_action {
            DragAction::Pan => CursorIcon::Grabbing,
            DragAction::Zoom { .. } => CursorIcon::NsResize,
            DragAction::None => {
                if self.space_held && self.space_panned {
                    CursorIcon::Grabbing
                } else if self.is_pan_active() {
                    CursorIcon::Grab
                } else if self.is_zoom_drag_modifier_active() {
                    CursorIcon::ZoomIn
                } else {
                    CursorIcon::Crosshair
                }
            }
        };
        window.set_cursor(icon);
    }

    fn request_redraw(&self) {
        if let Some(window) = &self.window {
            window.request_redraw();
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

        // Top-left minimal floating pill: Pan Toggle (H), Dot Grid (G), Reset View (0)
        egui::Area::new(egui::Id::unique("etch_top_left_bar"))
            .anchor(egui::Align2::LEFT_TOP, Vec2::new(14.0, 14.0))
            .show(&ctx, |ui| {
                egui::Frame::NONE
                    .fill(Color32::from_rgba_unmultiplied(16, 16, 20, 225))
                    .stroke(Stroke::new(1.0, Color32::from_rgb(42, 42, 52)))
                    .corner_radius(CornerRadius::same(10))
                    .inner_margin(egui::Margin::symmetric(8, 6))
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.spacing_mut().item_spacing = Vec2::new(6.0, 0.0);

                            // Brand mark
                            ui.label(
                                egui::RichText::new("ETCH")
                                    .font(FontId::proportional(12.5))
                                    .strong()
                                    .color(Color32::from_rgb(225, 232, 240)),
                            );

                            ui.separator();

                            // Pan Toggle button (H)
                            let pan_lit = self.is_pan_active();
                            let pan_btn = egui::Button::new(
                                egui::RichText::new(if pan_lit {
                                    "Pan  [H]"
                                } else {
                                    "Ink  [H]"
                                })
                                .font(FontId::proportional(12.0))
                                .color(if pan_lit {
                                    Color32::from_rgb(8, 18, 28)
                                } else {
                                    Color32::from_rgb(210, 215, 224)
                                }),
                            )
                            .fill(if pan_lit {
                                Color32::from_rgb(56, 189, 248) // crisp cyan when Pan active
                            } else {
                                Color32::from_rgb(28, 28, 35)
                            })
                            .stroke(Stroke::new(
                                1.0,
                                if pan_lit {
                                    Color32::from_rgb(125, 211, 252)
                                } else {
                                    Color32::from_rgb(52, 52, 64)
                                },
                            ))
                            .corner_radius(CornerRadius::same(7));

                            let pan_resp = ui
                                .add(pan_btn)
                                .on_hover_text(
                                    "Toggle Pan mode (H or tap Space) · Hold Space + move pen to spring-pan",
                                );
                            if pan_resp.clicked() {
                                self.pan_mode_toggled = !self.pan_mode_toggled;
                                self.update_cursor_icon();
                                pan_resp.surrender_focus();
                            }

                            // Dot Grid Toggle button (G)
                            let grid_btn = egui::Button::new(
                                egui::RichText::new("Grid  [G]")
                                    .font(FontId::proportional(12.0))
                                    .color(if self.grid_enabled {
                                        Color32::from_rgb(235, 240, 248)
                                    } else {
                                        Color32::from_rgb(120, 125, 138)
                                    }),
                            )
                            .fill(if self.grid_enabled {
                                Color32::from_rgb(36, 38, 48)
                            } else {
                                Color32::from_rgb(22, 22, 28)
                            })
                            .stroke(Stroke::new(1.0, Color32::from_rgb(52, 52, 64)))
                            .corner_radius(CornerRadius::same(7));

                            let grid_resp = ui.add(grid_btn).on_hover_text("Toggle dot grid (G)");
                            if grid_resp.clicked() {
                                self.grid_enabled = !self.grid_enabled;
                                grid_resp.surrender_focus();
                            }
                        });
                    });
            });

        // Top-right Zoom % (clickable to reset) + performance readout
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

        // Bottom-left subtle shortcut strip + live world coordinates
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
                                "M0 Canvas  ·  Space: Tap Toggle / Hold+Move Pan  ·  H Pan  ·  Scroll or Z+Drag Zoom  ·  G Grid  ·  0 Reset  ·  {}",
                                coords
                            ))
                            .font(FontId::monospace(11.0))
                            .color(Color32::from_rgb(105, 112, 126)),
                        )
                        .extend(),
                    );
                });
        }

        // Subtle screenless-Huion hover reticle over canvas (when not hovering HUD)
        if !ctx.is_pointer_over_egui()
            && let Some(pos_px) = self.cursor_pos
        {
            let pos_pt = Pos2::new(
                (pos_px.x / self.scale_factor) as f32,
                (pos_px.y / self.scale_factor) as f32,
            );
            let painter = ctx.layer_painter(egui::LayerId::new(
                egui::Order::Foreground,
                egui::Id::unique("etch_hover_reticle"),
            ));

            if self.is_pan_active() || self.drag_action == DragAction::Pan {
                painter.circle_stroke(
                    pos_pt,
                    7.0,
                    Stroke::new(1.25, Color32::from_rgba_unmultiplied(56, 189, 248, 210)),
                );
            } else if self.is_zoom_drag_modifier_active()
                || matches!(self.drag_action, DragAction::Zoom { .. })
            {
                painter.circle_stroke(
                    pos_pt,
                    9.0,
                    Stroke::new(1.25, Color32::from_rgba_unmultiplied(250, 204, 21, 220)),
                );
            } else {
                // Crisp minimal ink preview dot + subtle outer ring for screenless tablets.
                painter.circle_filled(
                    pos_pt,
                    1.6,
                    Color32::from_rgba_unmultiplied(245, 248, 255, 220),
                );
                painter.circle_stroke(
                    pos_pt,
                    5.0,
                    Stroke::new(1.0, Color32::from_rgba_unmultiplied(245, 248, 255, 75)),
                );
            }
        }
    }
}

impl ApplicationHandler for EtchApp {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_some() {
            return;
        }

        let mut attrs = Window::default_attributes()
            .with_title("Etch")
            .with_inner_size(LogicalSize::new(1440.0, 900.0))
            .with_min_inner_size(LogicalSize::new(640.0, 400.0));
        if self.screenshot_path.is_some() {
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

        self.window = Some(window);
        self.renderer = Some(renderer);
        self.egui_state = Some(egui_state);
        self.update_cursor_icon();

        // If invoked with `--screenshot <path>`, render two frames offscreen (so egui finishes
        // font/layout initialization on frame 1) and write the exact GPU output to PNG.
        if let Some(path) = self.screenshot_path.clone() {
            let gpu_label = self
                .renderer
                .as_ref()
                .map(|r| r.gpu_label())
                .unwrap_or_default();

            for frame_idx in 0..2 {
                let raw_input = match (&self.window, &mut self.egui_state) {
                    (Some(w), Some(s)) => s.take_egui_input(w),
                    _ => break,
                };
                let full_output = self.egui_ctx.clone().run_ui(raw_input, |_ui| {
                    self.build_hud(&gpu_label);
                });
                if let Some(renderer) = &mut self.renderer {
                    if frame_idx == 0 {
                        // Upload font atlas on frame 0 without touching swapchain.
                        let _ = renderer.render_to_png(
                            &path,
                            &self.camera,
                            self.scale_factor,
                            self.grid_enabled,
                            &self.egui_ctx,
                            full_output,
                        );
                    } else {
                        match renderer.render_to_png(
                            &path,
                            &self.camera,
                            self.scale_factor,
                            self.grid_enabled,
                            &self.egui_ctx,
                            full_output,
                        ) {
                            Ok(()) => eprintln!("Saved verification screenshot to {}", path.display()),
                            Err(err) => eprintln!("Screenshot failed: {err}"),
                        }
                    }
                }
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

                if let PhysicalKey::Code(code) = event.physical_key {
                    match code {
                        KeyCode::KeyZ if !self.modifiers.control_key() => {
                            if self.zoom_key_held != pressed {
                                self.zoom_key_held = pressed;
                                self.update_cursor_icon();
                                self.request_redraw();
                            }
                        }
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
                        _ => {}
                    }
                }
            }
            WindowEvent::MouseInput { state, button, .. } => {
                if egui_consumed && state == ElementState::Pressed {
                    return;
                }

                match state {
                    ElementState::Pressed => {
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
                                    // M1 will start an ink stroke here!
                                    self.drag_action = DragAction::None;
                                }
                            }
                            _ => {}
                        }
                        self.update_cursor_icon();
                        self.request_redraw();
                    }
                    ElementState::Released => {
                        if self.drag_action != DragAction::None {
                            self.drag_action = DragAction::None;
                            self.update_cursor_icon();
                            self.request_redraw();
                        }
                    }
                }
            }
            WindowEvent::CursorMoved { position, .. } => {
                let current = DVec2::new(position.x, position.y);
                let prev = self.last_cursor_pos.unwrap_or(current);
                let delta = current - prev;

                self.cursor_pos = Some(current);
                self.last_cursor_pos = Some(current);

                match self.drag_action {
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

                if let (Some(window), Some(egui_state)) = (&self.window, &mut self.egui_state) {
                    egui_state.handle_platform_output(window, full_output.platform_output.clone());
                }

                if let Some(renderer) = &mut self.renderer {
                    match renderer.render(
                        &self.camera,
                        self.scale_factor,
                        self.grid_enabled,
                        &self.egui_ctx,
                        full_output,
                    ) {
                        Ok(()) => {}
                        Err(
                            wgpu::CurrentSurfaceTexture::Lost
                            | wgpu::CurrentSurfaceTexture::Outdated,
                        ) => {
                            if let Some(window) = &self.window {
                                let s = window.inner_size();
                                renderer.resize(s.width, s.height);
                            }
                        }
                        Err(wgpu::CurrentSurfaceTexture::Timeout) => {}
                        Err(wgpu::CurrentSurfaceTexture::Occluded) => {}
                        Err(err) => {
                            eprintln!("surface error: {err:?}");
                        }
                    }
                }
            }
            _ => {}
        }
    }
}

fn configure_egui_theme(ctx: &egui::Context) {
    let mut visuals = egui::Visuals::dark();
    visuals.panel_fill = Color32::from_rgb(14, 14, 18);
    visuals.window_fill = Color32::from_rgb(16, 16, 20);
    ctx.set_visuals(visuals);
}
