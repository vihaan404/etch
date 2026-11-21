use std::collections::HashSet;
use std::sync::Arc;
use std::time::Instant;

use egui::{Color32, CornerRadius, FontId, Pos2, Rect, Stroke, Vec2};
use glam::DVec2;
use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::{ElementState, MouseButton, MouseScrollDelta, TouchPhase, WindowEvent};
use winit::event_loop::{ActiveEventLoop, EventLoopProxy};
use winit::keyboard::{Key, KeyCode, ModifiersState, NamedKey, PhysicalKey};
use winit::window::{CursorIcon, Window, WindowId};

use crate::camera::Camera;
use crate::document::Document;
use crate::eraser::{EraserMode, EraserSession};
use crate::images::{
    CanvasImage, ImageData, generate_demo_textbook_card, load_from_clipboard, load_from_path,
};
use crate::ink::{Aabb, InkKind, Stroke as InkStroke, StrokeBuilder};
use crate::renderer::{Renderer, Scene};
use crate::selection::{
    BOX_PAD_PT, LassoDrag, LassoMode, ROTATE_STEM_PT, Selection, TransformHandle, TransformSession,
    delete_selection, duplicate_selection, hit_test_handles, padded_screen_rect, recolor_selection,
    select_at_point, select_by_box, select_by_freeform,
};
use crate::shapes::{ShapeBuilder, ShapeKind, build_shape_points};
use crate::raw_touchpad::RawTouchpad;
use crate::win_pen::{self, PenEvent, PenPhase};
use crate::win_touchpad::TouchpadController;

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
const ERASER_WIDTH_RANGE: (f32, f32) = (4.0, 64.0);

/// Command-line options used for automated verification and stress testing.
#[derive(Debug, Default, Clone)]
pub struct StartupOptions {
    pub screenshot_path: Option<std::path::PathBuf>,
    pub demo: bool,
    pub demo_m2: bool,
    pub demo_m3: bool,
    pub stress: usize,
    pub zoom_percent: Option<f64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ActiveTool {
    Pen,
    Highlighter,
    Shape,
    Lasso,
    Eraser,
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
    /// Dragging a quick geometric shape (Line / Arrow / Box / Diamond / Circle).
    Shape,
    /// Drawing a freeform or box lasso.
    Lasso,
    /// Dragging a transform box handle (move / resize / stretch / rotate).
    Transform,
    /// Swiping stroke or slice eraser.
    Erase,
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

    // Document & tools
    doc: Document,
    tool: ActiveTool,
    pen: ToolSettings,
    highlighter: ToolSettings,
    smoothing: f32,
    builder: Option<StrokeBuilder>,

    // Selection, transform & eraser state (M2)
    lasso_mode: LassoMode,
    lasso_drag: Option<LassoDrag>,
    selection: Selection,
    transform: Option<TransformSession>,
    eraser_mode: EraserMode,
    eraser_width_pt: f32,
    eraser: Option<EraserSession>,
    empty_hidden: HashSet<u64>,

    // Quick shapes & pasted images state (M3)
    shape_kind: ShapeKind,
    shape_builder: Option<ShapeBuilder>,
    hovered_file_drop: bool,
    status_toast: Option<(String, Instant)>,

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
    touchpad: Option<TouchpadController>,
    raw_touchpad: Option<RawTouchpad>,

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
            tool: ActiveTool::Pen,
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
            lasso_mode: LassoMode::Freeform,
            lasso_drag: None,
            selection: Selection::default(),
            transform: None,
            eraser_mode: EraserMode::Stroke,
            eraser_width_pt: 18.0,
            eraser: None,
            empty_hidden: HashSet::new(),
            shape_kind: ShapeKind::Box,
            shape_builder: None,
            hovered_file_drop: false,
            status_toast: None,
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
            touchpad: None,
            raw_touchpad: None,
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

    fn active_ink_kind(&self) -> Option<InkKind> {
        match self.tool {
            ActiveTool::Pen | ActiveTool::Shape => Some(InkKind::Pen),
            ActiveTool::Highlighter => Some(InkKind::Highlighter),
            ActiveTool::Lasso | ActiveTool::Eraser => None,
        }
    }

    fn settings(&self) -> &ToolSettings {
        match self.tool {
            ActiveTool::Highlighter => &self.highlighter,
            _ => &self.pen,
        }
    }

    fn settings_mut(&mut self) -> &mut ToolSettings {
        match self.tool {
            ActiveTool::Highlighter => &mut self.highlighter,
            _ => &mut self.pen,
        }
    }

    fn width_range(&self) -> (f32, f32) {
        match self.tool {
            ActiveTool::Pen | ActiveTool::Shape => PEN_WIDTH_RANGE,
            ActiveTool::Highlighter => HIGHLIGHTER_WIDTH_RANGE,
            ActiveTool::Eraser => ERASER_WIDTH_RANGE,
            ActiveTool::Lasso => PEN_WIDTH_RANGE,
        }
    }

    fn select_tool(&mut self, tool: ActiveTool) {
        if self.tool != tool && tool != ActiveTool::Lasso {
            self.selection.clear();
        }
        self.tool = tool;
        self.pan_mode_toggled = false;
        self.update_cursor_icon();
        self.request_redraw();
    }

    fn scale_width(&mut self, factor: f32) {
        match self.tool {
            ActiveTool::Pen | ActiveTool::Highlighter | ActiveTool::Shape => {
                let (lo, hi) = self.width_range();
                let s = self.settings_mut();
                s.width_pt = (s.width_pt * factor).clamp(lo, hi);
                self.request_redraw();
            }
            ActiveTool::Eraser => {
                let (lo, hi) = ERASER_WIDTH_RANGE;
                self.eraser_width_pt = (self.eraser_width_pt * factor).clamp(lo, hi);
                self.request_redraw();
            }
            ActiveTool::Lasso => {}
        }
    }

    fn hovered_transform_handle(&self) -> Option<TransformHandle> {
        if self.tool != ActiveTool::Lasso
            || self.selection.is_empty()
            || self.is_pan_active()
            || self.is_zoom_drag_modifier_active()
            || self.pointer_over_ui
        {
            return None;
        }
        let cursor = self.cursor_pos?;
        hit_test_handles(self.selection.bounds, &self.camera, self.scale_factor, cursor)
    }

    /// True when our custom reticle replaces the OS cursor (pen, highlighter, eraser over canvas).
    fn reticle_hides_os_cursor(&self) -> bool {
        if matches!(self.drag_action, DragAction::Ink | DragAction::Erase) {
            return true;
        }
        self.drag_action == DragAction::None
            && !self.is_pan_active()
            && !self.is_zoom_drag_modifier_active()
            && !self.pointer_over_ui
            && self.cursor_pos.is_some()
            && matches!(
                self.tool,
                ActiveTool::Pen | ActiveTool::Highlighter | ActiveTool::Eraser
            )
    }

    fn update_cursor_icon(&mut self) {
        let hovered_handle = self.hovered_transform_handle();
        let Some(window) = &self.window else { return };
        let handle_icon = |h: TransformHandle| match h {
            TransformHandle::Interior => CursorIcon::Move,
            TransformHandle::CornerNW | TransformHandle::CornerSE => CursorIcon::NwseResize,
            TransformHandle::CornerNE | TransformHandle::CornerSW => CursorIcon::NeswResize,
            TransformHandle::EdgeN | TransformHandle::EdgeS => CursorIcon::NsResize,
            TransformHandle::EdgeE | TransformHandle::EdgeW => CursorIcon::EwResize,
            TransformHandle::Rotate => CursorIcon::Grab,
        };
        let icon = match self.drag_action {
            DragAction::Pan => CursorIcon::Grabbing,
            DragAction::Zoom { .. } => CursorIcon::NsResize,
            DragAction::Ink | DragAction::Shape | DragAction::Lasso | DragAction::Erase => {
                CursorIcon::Crosshair
            }
            DragAction::Transform => self
                .transform
                .as_ref()
                .map(|t| match t.handle {
                    TransformHandle::Rotate => CursorIcon::Grabbing,
                    other => handle_icon(other),
                })
                .unwrap_or(CursorIcon::Move),
            DragAction::None => {
                if self.space_held && self.space_panned {
                    CursorIcon::Grabbing
                } else if self.is_pan_active() {
                    CursorIcon::Grab
                } else if self.is_zoom_drag_modifier_active() {
                    CursorIcon::ZoomIn
                } else if self.pointer_over_ui {
                    CursorIcon::Default
                } else if let Some(h) = hovered_handle {
                    handle_icon(h)
                } else {
                    CursorIcon::Crosshair
                }
            }
        };
        window.set_cursor(icon);

        // The size/color reticle *is* the cursor while inking/erasing on a screenless tablet.
        let hide = self.reticle_hides_os_cursor();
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
        let Some(kind) = self.active_ink_kind() else {
            return;
        };
        let world = self.camera.screen_to_world(cursor);
        let settings = *self.settings();
        let width = settings.width_pt as f64 * self.scale_factor / self.camera.zoom;
        let mut builder = StrokeBuilder::begin(
            world,
            kind,
            settings.color,
            width,
            self.smoothing as f64,
            1.0 / self.camera.zoom,
        );
        builder.set_straight(self.modifiers.shift_key());
        self.builder = Some(builder);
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

    fn begin_shape(&mut self, cursor: DVec2) {
        let world = self.camera.screen_to_world(cursor);
        let settings = self.pen;
        let width = settings.width_pt as f64 * self.scale_factor / self.camera.zoom;
        let mut builder = ShapeBuilder::begin(
            self.shape_kind,
            world,
            InkKind::Pen,
            settings.color,
            width,
        );
        builder.constrained = self.modifiers.shift_key();
        self.shape_builder = Some(builder);
        self.drag_action = DragAction::Shape;
    }

    fn finish_shape(&mut self) {
        if let Some(builder) = self.shape_builder.take() {
            let id = self.doc.alloc_id();
            self.doc.commit_add(vec![builder.finish(id)]);
        }
        if self.drag_action == DragAction::Shape {
            self.drag_action = DragAction::None;
        }
    }

    fn set_toast(&mut self, msg: impl Into<String>) {
        self.status_toast = Some((msg.into(), Instant::now()));
        self.request_redraw();
    }

    fn place_image_at_cursor(&mut self, data: ImageData, label: &str) {
        let cursor_px = self.cursor_pos.unwrap_or(self.camera.viewport * 0.5);
        let center_world = self.camera.screen_to_world(cursor_px);

        // Paste at native 1:1 pixel scale for small snips; cap giant screenshots to 55% of viewport.
        let max_w_px = (self.camera.viewport.x * 0.55).max(120.0);
        let max_h_px = (self.camera.viewport.y * 0.55).max(120.0);
        let fit = (max_w_px / data.width as f64)
            .min(max_h_px / data.height as f64)
            .min(1.0);
        let world_size = DVec2::new(
            (data.width as f64 * fit) / self.camera.zoom,
            (data.height as f64 * fit) / self.camera.zoom,
        );
        let dims = (data.width, data.height);
        let id = self.doc.alloc_id();
        let img = CanvasImage::from_size(id, Arc::new(data), center_world, world_size);
        self.doc.commit_add_images(vec![img]);

        // Select the newly pasted image right away so the user can move/resize/rotate immediately.
        self.tool = ActiveTool::Lasso;
        self.pan_mode_toggled = false;
        self.selection.set(vec![id], &self.doc);
        self.update_cursor_icon();
        self.set_toast(format!("{label} ({}×{})", dims.0, dims.1));
    }

    fn paste_from_clipboard(&mut self) {
        if self.is_busy_editing() {
            return;
        }
        match load_from_clipboard() {
            Ok(data) => self.place_image_at_cursor(data, "Pasted image"),
            Err(err) => self.set_toast(err),
        }
    }

    fn drop_image_file(&mut self, path: &std::path::Path) {
        if self.is_busy_editing() {
            return;
        }
        let name = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("image");
        match load_from_path(path) {
            Ok(data) => self.place_image_at_cursor(data, &format!("Dropped {name}")),
            Err(err) => self.set_toast(format!("Could not load {name}: {err}")),
        }
    }

    fn begin_primary_action(&mut self, cursor: DVec2) {
        if self.is_zoom_drag_modifier_active() {
            self.drag_action = DragAction::zoom(cursor);
            return;
        }
        if self.is_pan_active() {
            self.drag_action = DragAction::Pan;
            return;
        }
        let world = self.camera.screen_to_world(cursor);
        match self.tool {
            ActiveTool::Pen | ActiveTool::Highlighter => self.begin_stroke(cursor),
            ActiveTool::Shape => self.begin_shape(cursor),
            ActiveTool::Lasso => {
                if !self.selection.is_empty()
                    && let Some(handle) =
                        hit_test_handles(self.selection.bounds, &self.camera, self.scale_factor, cursor)
                    && let Some(session) =
                        TransformSession::begin(&self.selection, &self.doc, handle, world)
                {
                    self.transform = Some(session);
                    self.drag_action = DragAction::Transform;
                    return;
                }
                self.lasso_drag = Some(LassoDrag::begin(self.lasso_mode, world));
                self.drag_action = DragAction::Lasso;
            }
            ActiveTool::Eraser => {
                let radius_world =
                    (self.eraser_width_pt * 0.5) as f64 * self.scale_factor / self.camera.zoom;
                self.eraser = Some(EraserSession::begin(
                    self.eraser_mode,
                    radius_world,
                    world,
                    &self.doc,
                ));
                self.drag_action = DragAction::Erase;
            }
        }
    }

    fn move_primary_action(&mut self, current: DVec2, delta: DVec2) {
        match self.drag_action {
            DragAction::Ink => {
                let world = self.camera.screen_to_world(current);
                let shift = self.modifiers.shift_key();
                if let Some(builder) = &mut self.builder {
                    builder.set_straight(shift);
                    builder.push(world);
                }
            }
            DragAction::Shape => {
                let world = self.camera.screen_to_world(current);
                let shift = self.modifiers.shift_key();
                if let Some(builder) = &mut self.shape_builder {
                    builder.update(world, shift);
                }
            }
            DragAction::Lasso => {
                let world = self.camera.screen_to_world(current);
                let min_step = 3.0 * self.scale_factor / self.camera.zoom;
                if let Some(drag) = &mut self.lasso_drag {
                    drag.push(world, min_step);
                }
            }
            DragAction::Transform => {
                let world = self.camera.screen_to_world(current);
                let shift = self.modifiers.shift_key();
                if let Some(session) = &mut self.transform {
                    session.update(world, shift);
                }
            }
            DragAction::Erase => {
                let world = self.camera.screen_to_world(current);
                if let Some(session) = &mut self.eraser {
                    session.step(world, &self.doc);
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
                    let zoom_factor = (-delta.y * 0.006 / self.scale_factor.max(1.0)).exp();
                    self.camera.zoom_at(anchor, zoom_factor);
                }
            }
            DragAction::None => {}
        }
    }

    fn end_primary_action(&mut self, current: Option<DVec2>, cancelled: bool) {
        match self.drag_action {
            DragAction::Ink => {
                let shift = self.modifiers.shift_key();
                if !cancelled
                    && let Some(pos) = current
                    && let Some(builder) = &mut self.builder
                {
                    builder.set_straight(shift);
                    builder.push(self.camera.screen_to_world(pos));
                }
                if cancelled {
                    self.builder = None;
                    self.drag_action = DragAction::None;
                } else {
                    self.finish_stroke();
                }
            }
            DragAction::Shape => {
                let shift = self.modifiers.shift_key();
                if !cancelled
                    && let Some(pos) = current
                    && let Some(builder) = &mut self.shape_builder
                {
                    builder.update(self.camera.screen_to_world(pos), shift);
                }
                if cancelled {
                    self.shape_builder = None;
                    self.drag_action = DragAction::None;
                } else {
                    self.finish_shape();
                }
            }
            DragAction::Lasso => {
                if let Some(drag) = self.lasso_drag.take()
                    && !cancelled
                {
                    let shift = self.modifiers.shift_key();
                    if drag.is_tap(&self.camera, self.scale_factor) {
                        let hit_r = 10.0 * self.scale_factor / self.camera.zoom;
                        if let Some(id) = select_at_point(&self.doc, drag.anchor_world(), hit_r) {
                            if shift {
                                self.selection.add(vec![id], &self.doc);
                            } else {
                                self.selection.set(vec![id], &self.doc);
                            }
                        } else if !shift {
                            self.selection.clear();
                        }
                    } else {
                        let hits = match drag {
                            LassoDrag::Freeform(pts) => select_by_freeform(&self.doc, &pts),
                            LassoDrag::Box { start, current } => {
                                select_by_box(&self.doc, Aabb::from_corners(start, current))
                            }
                        };
                        if shift {
                            self.selection.add(hits, &self.doc);
                        } else {
                            self.selection.set(hits, &self.doc);
                        }
                    }
                }
                self.drag_action = DragAction::None;
            }
            DragAction::Transform => {
                if let Some(session) = self.transform.take()
                    && !cancelled
                {
                    session.commit(&mut self.doc);
                    self.selection.sync_with_doc(&self.doc);
                }
                self.drag_action = DragAction::None;
            }
            DragAction::Erase => {
                if let Some(session) = self.eraser.take()
                    && !cancelled
                {
                    session.commit(&mut self.doc);
                    self.selection.sync_with_doc(&self.doc);
                }
                self.drag_action = DragAction::None;
            }
            DragAction::Pan | DragAction::Zoom { .. } | DragAction::None => {
                self.drag_action = DragAction::None;
            }
        }
    }

    fn is_busy_editing(&self) -> bool {
        self.builder.is_some()
            || self.shape_builder.is_some()
            || self.lasso_drag.is_some()
            || self.transform.is_some()
            || self.eraser.is_some()
    }

    fn undo(&mut self) {
        if !self.is_busy_editing() && self.doc.undo() {
            self.selection.sync_with_doc(&self.doc);
            self.request_redraw();
        }
    }

    fn redo(&mut self) {
        if !self.is_busy_editing() && self.doc.redo() {
            self.selection.sync_with_doc(&self.doc);
            self.request_redraw();
        }
    }

    fn recolor_selected(&mut self, color: [u8; 4]) {
        if !self.selection.is_empty() && recolor_selection(&mut self.doc, &self.selection.ids, color)
        {
            self.request_redraw();
        }
    }

    fn duplicate_selected(&mut self) {
        if self.selection.is_empty() || self.is_busy_editing() {
            return;
        }
        let offset = DVec2::splat(24.0 * self.scale_factor / self.camera.zoom);
        let new_ids = duplicate_selection(&mut self.doc, &self.selection.ids, offset);
        if !new_ids.is_empty() {
            self.selection.set(new_ids, &self.doc);
            self.request_redraw();
        }
    }

    fn delete_selected(&mut self) {
        if self.selection.is_empty() || self.is_busy_editing() {
            return;
        }
        if delete_selection(&mut self.doc, &self.selection.ids) {
            self.selection.clear();
            self.update_cursor_icon();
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

                        let tool_active = !self.is_pan_active();
                        let pen = ui
                            .add(pill_button("Pen  P", tool_active && self.tool == ActiveTool::Pen))
                            .on_hover_text("Monoline pen (P)");
                        if pen.clicked() {
                            self.select_tool(ActiveTool::Pen);
                            pen.surrender_focus();
                        }
                        let hl = ui
                            .add(pill_button(
                                "Highlighter  M",
                                tool_active && self.tool == ActiveTool::Highlighter,
                            ))
                            .on_hover_text("Highlighter — drawn behind ink (M)");
                        if hl.clicked() {
                            self.select_tool(ActiveTool::Highlighter);
                            hl.surrender_focus();
                        }
                        let shape = ui
                            .add(pill_button(
                                "Shapes  R",
                                tool_active && self.tool == ActiveTool::Shape,
                            ))
                            .on_hover_text("Quick shapes: Line, Arrow, Box, Diamond, Circle (R)");
                        if shape.clicked() {
                            self.select_tool(ActiveTool::Shape);
                            shape.surrender_focus();
                        }
                        let lasso = ui
                            .add(pill_button(
                                "Lasso  L",
                                tool_active && self.tool == ActiveTool::Lasso,
                            ))
                            .on_hover_text("Lasso select & transform (L or S)");
                        if lasso.clicked() {
                            self.select_tool(ActiveTool::Lasso);
                            lasso.surrender_focus();
                        }
                        let eraser = ui
                            .add(pill_button(
                                "Eraser  E",
                                tool_active && self.tool == ActiveTool::Eraser,
                            ))
                            .on_hover_text("Stroke / Slice eraser (E)");
                        if eraser.clicked() {
                            self.select_tool(ActiveTool::Eraser);
                            eraser.surrender_focus();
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

        // ── Left: contextual tool properties ──────────────────────────────────
        egui::Area::new(egui::Id::unique("etch_tool_panel"))
            .anchor(egui::Align2::LEFT_TOP, Vec2::new(14.0, 60.0))
            .show(&ctx, |ui| {
                hud_frame().show(ui, |ui| {
                    ui.set_width(196.0);
                    ui.spacing_mut().item_spacing = Vec2::new(6.0, 8.0);

                    match self.tool {
                        ActiveTool::Pen | ActiveTool::Highlighter => {
                            let palette: &[[u8; 4]] = match self.tool {
                                ActiveTool::Highlighter => &HIGHLIGHTER_COLORS,
                                _ => &PEN_COLORS,
                            };
                            let current = self.settings().color;
                            ui.horizontal_wrapped(|ui| {
                                ui.spacing_mut().item_spacing = Vec2::new(5.0, 5.0);
                                for &c in palette {
                                    let sw = color_swatch(ui, c, c == current);
                                    if sw.clicked() {
                                        self.settings_mut().color = c;
                                        sw.surrender_focus();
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
                                r.on_hover_text(
                                    "Stroke size in points at the current zoom ( [ / ] )",
                                );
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
                                r.on_hover_text(
                                    "Stroke stabilization: 0 = raw pen, 1 = very smooth",
                                );
                            });
                        }
                        ActiveTool::Shape => {
                            let kinds = [
                                ShapeKind::Line,
                                ShapeKind::Arrow,
                                ShapeKind::Box,
                                ShapeKind::Diamond,
                                ShapeKind::Circle,
                            ];
                            ui.horizontal_wrapped(|ui| {
                                ui.spacing_mut().item_spacing = Vec2::new(5.0, 5.0);
                                for kind in kinds {
                                    let btn = ui
                                        .add(pill_button(kind.label(), self.shape_kind == kind))
                                        .on_hover_text("Drag to draw · Hold Shift to constrain");
                                    if btn.clicked() {
                                        self.shape_kind = kind;
                                        btn.surrender_focus();
                                    }
                                }
                            });

                            let current = self.pen.color;
                            ui.horizontal_wrapped(|ui| {
                                ui.spacing_mut().item_spacing = Vec2::new(5.0, 5.0);
                                for &c in &PEN_COLORS {
                                    let sw = color_swatch(ui, c, c == current);
                                    if sw.clicked() {
                                        self.pen.color = c;
                                        sw.surrender_focus();
                                    }
                                }
                            });

                            let (lo, hi) = PEN_WIDTH_RANGE;
                            let mut width = self.pen.width_pt;
                            ui.horizontal(|ui| {
                                ui.label(small_label("Size"));
                                let r = ui.add(
                                    egui::Slider::new(&mut width, lo..=hi)
                                        .logarithmic(true)
                                        .max_decimals(1)
                                        .trailing_fill(true),
                                );
                                if r.changed() {
                                    self.pen.width_pt = width;
                                }
                                r.on_hover_text(
                                    "Shape stroke size in points at the current zoom ( [ / ] )",
                                );
                            });
                        }
                        ActiveTool::Lasso => {
                            ui.horizontal(|ui| {
                                ui.spacing_mut().item_spacing = Vec2::new(6.0, 0.0);
                                let free = ui
                                    .add(pill_button(
                                        "Freeform",
                                        self.lasso_mode == LassoMode::Freeform,
                                    ))
                                    .on_hover_text("Freeform lasso selection");
                                if free.clicked() {
                                    self.lasso_mode = LassoMode::Freeform;
                                    free.surrender_focus();
                                }
                                let bx = ui
                                    .add(pill_button("Box", self.lasso_mode == LassoMode::Box))
                                    .on_hover_text("Rectangular marquee selection");
                                if bx.clicked() {
                                    self.lasso_mode = LassoMode::Box;
                                    bx.surrender_focus();
                                }
                            });
                            let status = if self.selection.is_empty() {
                                "Drag to select · Shift adds".to_owned()
                            } else {
                                let img_n = self
                                    .selection
                                    .ids
                                    .iter()
                                    .filter(|&&id| self.doc.image(id).is_some())
                                    .count();
                                let stroke_n = self.selection.len() - img_n;
                                match (stroke_n, img_n) {
                                    (s, 0) => format!(
                                        "{s} stroke{} selected",
                                        if s == 1 { "" } else { "s" }
                                    ),
                                    (0, i) => format!(
                                        "{i} image{} selected",
                                        if i == 1 { "" } else { "s" }
                                    ),
                                    (s, i) => format!(
                                        "{s} stroke{} + {i} image{}",
                                        if s == 1 { "" } else { "s" },
                                        if i == 1 { "" } else { "s" }
                                    ),
                                }
                            };
                            ui.label(small_label(&status));
                        }
                        ActiveTool::Eraser => {
                            ui.horizontal(|ui| {
                                ui.spacing_mut().item_spacing = Vec2::new(6.0, 0.0);
                                let st = ui
                                    .add(pill_button(
                                        "Stroke",
                                        self.eraser_mode == EraserMode::Stroke,
                                    ))
                                    .on_hover_text("Delete whole touched strokes");
                                if st.clicked() {
                                    self.eraser_mode = EraserMode::Stroke;
                                    st.surrender_focus();
                                }
                                let sl = ui
                                    .add(pill_button(
                                        "Slice",
                                        self.eraser_mode == EraserMode::Slice,
                                    ))
                                    .on_hover_text("Cut / split stroke segments cleanly");
                                if sl.clicked() {
                                    self.eraser_mode = EraserMode::Slice;
                                    sl.surrender_focus();
                                }
                            });

                            let (lo, hi) = ERASER_WIDTH_RANGE;
                            let mut width = self.eraser_width_pt;
                            ui.horizontal(|ui| {
                                ui.label(small_label("Size"));
                                let r = ui.add(
                                    egui::Slider::new(&mut width, lo..=hi)
                                        .logarithmic(true)
                                        .max_decimals(0)
                                        .trailing_fill(true),
                                );
                                if r.changed() {
                                    self.eraser_width_pt = width;
                                }
                                r.on_hover_text("Eraser diameter in points ( [ / ] )");
                            });
                        }
                    }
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
                            let doc_stats_text = if self.doc.image_count() > 0 {
                                format!(
                                    "{} strokes · {} imgs · {} visible · {} draws",
                                    group_thousands(self.doc.len()),
                                    self.doc.image_count(),
                                    group_thousands(stats.visible_strokes + stats.visible_images),
                                    stats.draw_calls
                                )
                            } else {
                                format!(
                                    "{} strokes · {} visible · {} draws",
                                    group_thousands(self.doc.len()),
                                    group_thousands(stats.visible_strokes),
                                    stats.draw_calls
                                )
                            };
                            ui.label(
                                egui::RichText::new(doc_stats_text)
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
                                "P Pen (Shift=Line) · M Highlight · R Shapes · L Lasso · E Eraser · Ctrl+V Paste · Ctrl+D Dup · Ctrl+Z/Y Undo · Space/H Pan · G Grid · 0 Reset · F1 Hints  ·  {coords}"
                            ))
                            .font(FontId::monospace(11.0))
                            .color(Color32::from_rgb(105, 112, 126)),
                        )
                        .extend(),
                    );
                });
        }

        // ── Drag-and-drop overlay & transient status toast ────────────────────
        if self.hovered_file_drop {
            let sf = self.scale_factor.max(1.0) as f32;
            let vp = Rect::from_min_size(
                Pos2::ZERO,
                Vec2::new(self.camera.viewport.x as f32 / sf, self.camera.viewport.y as f32 / sf),
            );
            let painter = ctx.layer_painter(egui::LayerId::new(
                egui::Order::Foreground,
                egui::Id::unique("etch_drop_overlay"),
            ));
            painter.rect_stroke(
                vp.shrink(6.0),
                12.0,
                Stroke::new(2.5, Color32::from_rgb(56, 189, 248)),
                egui::StrokeKind::Inside,
            );
            egui::Area::new(egui::Id::unique("etch_drop_pill"))
                .anchor(egui::Align2::CENTER_TOP, Vec2::new(0.0, 20.0))
                .interactable(false)
                .show(&ctx, |ui| {
                    hud_frame().show(ui, |ui| {
                        ui.label(
                            egui::RichText::new("Drop image to place on canvas")
                                .font(FontId::proportional(13.0))
                                .strong()
                                .color(Color32::from_rgb(125, 211, 252)),
                        );
                    });
                });
        } else if let Some((msg, at)) = &self.status_toast {
            if at.elapsed().as_secs_f32() < 2.6 {
                let text = msg.clone();
                egui::Area::new(egui::Id::unique("etch_status_toast"))
                    .anchor(egui::Align2::CENTER_TOP, Vec2::new(0.0, 16.0))
                    .interactable(false)
                    .show(&ctx, |ui| {
                        hud_frame().show(ui, |ui| {
                            ui.label(
                                egui::RichText::new(text)
                                    .font(FontId::proportional(12.0))
                                    .color(Color32::from_rgb(225, 232, 240)),
                            );
                        });
                    });
            } else {
                self.status_toast = None;
            }
        }

        // ── Canvas overlays: active lasso + transform box + selection action bar ─
        self.draw_canvas_overlays(&ctx);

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
                match self.tool {
                    ActiveTool::Pen | ActiveTool::Highlighter => {
                        let s = *self.settings();
                        let [r, g, b, _] = s.color;
                        let radius = (s.width_pt * 0.5).max(0.6);
                        if self.tool == ActiveTool::Pen {
                            painter.circle_filled(
                                pos_pt,
                                radius,
                                Color32::from_rgba_unmultiplied(r, g, b, 235),
                            );
                        } else {
                            painter.circle_filled(
                                pos_pt,
                                radius,
                                Color32::from_rgba_unmultiplied(r, g, b, 96),
                            );
                            painter.circle_stroke(
                                pos_pt,
                                radius,
                                Stroke::new(1.0, Color32::from_rgba_unmultiplied(r, g, b, 190)),
                            );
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
                    ActiveTool::Eraser => {
                        let radius = (self.eraser_width_pt * 0.5).max(2.0);
                        let active = self.drag_action == DragAction::Erase;
                        let fill_alpha = if active { 42 } else { 20 };
                        let accent = match self.eraser_mode {
                            EraserMode::Stroke => Color32::from_rgba_unmultiplied(251, 113, 133, 220),
                            EraserMode::Slice => Color32::from_rgba_unmultiplied(251, 146, 60, 220),
                        };
                        painter.circle_filled(
                            pos_pt,
                            radius,
                            Color32::from_rgba_unmultiplied(
                                accent.r(),
                                accent.g(),
                                accent.b(),
                                fill_alpha,
                            ),
                        );
                        painter.circle_stroke(pos_pt, radius, Stroke::new(1.4, accent));
                        if self.eraser_mode == EraserMode::Slice {
                            painter.circle_stroke(
                                pos_pt,
                                (radius - 3.5).max(1.0),
                                Stroke::new(0.8, Color32::from_rgba_unmultiplied(251, 146, 60, 120)),
                            );
                        }
                    }
                    ActiveTool::Shape => {
                        let [r, g, b, _] = self.pen.color;
                        painter.circle_filled(
                            pos_pt,
                            2.2,
                            Color32::from_rgba_unmultiplied(r, g, b, 235),
                        );
                    }
                    ActiveTool::Lasso => {
                        if self.drag_action == DragAction::None
                            && self.hovered_transform_handle().is_none()
                        {
                            painter.circle_stroke(
                                pos_pt,
                                5.5,
                                Stroke::new(1.1, Color32::from_rgba_unmultiplied(56, 189, 248, 170)),
                            );
                        }
                    }
                }
            }
        }
    }

    fn draw_canvas_overlays(&mut self, ctx: &egui::Context) {
        let sf = self.scale_factor.max(1.0) as f32;
        let world_to_pt = |w: DVec2| {
            let px = self.camera.world_to_screen(w);
            Pos2::new(px.x as f32 / sf, px.y as f32 / sf)
        };
        let painter = ctx.layer_painter(egui::LayerId::new(
            egui::Order::Background,
            egui::Id::unique("etch_selection_overlay"),
        ));
        let cyan = Color32::from_rgb(56, 189, 248);
        let cyan_soft = Color32::from_rgba_unmultiplied(56, 189, 248, 22);
        let handle_fill = Color32::from_rgb(15, 20, 30);

        // 1. In-progress lasso path / box
        if let Some(drag) = &self.lasso_drag {
            match drag {
                LassoDrag::Freeform(pts) if pts.len() >= 2 => {
                    let screen_pts: Vec<Pos2> = pts.iter().map(|&p| world_to_pt(p)).collect();
                    if screen_pts.len() >= 3 {
                        painter.add(egui::Shape::convex_polygon(
                            screen_pts.clone(),
                            cyan_soft,
                            Stroke::NONE,
                        ));
                        // Subtle closing line back to start
                        painter.line_segment(
                            [*screen_pts.last().unwrap(), screen_pts[0]],
                            Stroke::new(1.0, Color32::from_rgba_unmultiplied(56, 189, 248, 110)),
                        );
                    }
                    painter.add(egui::Shape::line(screen_pts, Stroke::new(1.6, cyan)));
                }
                LassoDrag::Box { start, current } => {
                    let a = world_to_pt(*start);
                    let b = world_to_pt(*current);
                    let rect = Rect::from_two_pos(a, b);
                    painter.rect_filled(rect, 2.0, cyan_soft);
                    painter.rect_stroke(rect, 2.0, Stroke::new(1.5, cyan), egui::StrokeKind::Middle);
                }
                _ => {}
            }
        }

        // 2. Transform box around active selection
        if self.selection.is_empty() || self.selection.bounds.is_empty() {
            return;
        }

        let hovered = self.hovered_transform_handle();

        if let Some(session) = &self.transform {
            // Live transformed quad (supports rotation!)
            let corners_w = session.box_corners_world();
            let mut c: [Pos2; 4] = [
                world_to_pt(corners_w[0]),
                world_to_pt(corners_w[1]),
                world_to_pt(corners_w[2]),
                world_to_pt(corners_w[3]),
            ];
            // Expand slightly outward along local axes so box never hugs ink tightly.
            let pad = BOX_PAD_PT as f32;
            let ex = (c[1] - c[0]).normalized();
            let ey = (c[3] - c[0]).normalized();
            if ex.length_sq() > 0.5 && ey.length_sq() > 0.5 {
                c[0] += (-ex - ey) * pad;
                c[1] += (ex - ey) * pad;
                c[2] += (ex + ey) * pad;
                c[3] += (-ex + ey) * pad;
            }
            painter.add(egui::Shape::closed_line(
                c.to_vec(),
                Stroke::new(1.5, cyan),
            ));
            for pt in c {
                let r = Rect::from_center_size(pt, Vec2::splat(7.5));
                painter.rect_filled(r, 1.5, handle_fill);
                painter.rect_stroke(r, 1.5, Stroke::new(1.5, cyan), egui::StrokeKind::Middle);
            }
            // Rotation stem + knob
            let top_mid = Pos2::new((c[0].x + c[1].x) * 0.5, (c[0].y + c[1].y) * 0.5);
            let up = if ey.length_sq() > 0.5 { -ey } else { Vec2::new(0.0, -1.0) };
            let rot_pos = top_mid + up * ROTATE_STEM_PT as f32;
            painter.line_segment([top_mid, rot_pos], Stroke::new(1.2, cyan));
            painter.circle_filled(rot_pos, 5.0, cyan);

            // Tiny live readout badge
            let badge = match session.handle {
                TransformHandle::Rotate => {
                    let deg = session.transform.angle.to_degrees();
                    format!("{deg:+.0}°")
                }
                TransformHandle::CornerNW
                | TransformHandle::CornerNE
                | TransformHandle::CornerSE
                | TransformHandle::CornerSW => format!("{:.2}×", session.transform.scale.x),
                TransformHandle::EdgeE | TransformHandle::EdgeW => {
                    format!("X {:.2}×", session.transform.scale.x)
                }
                TransformHandle::EdgeN | TransformHandle::EdgeS => {
                    format!("Y {:.2}×", session.transform.scale.y)
                }
                TransformHandle::Interior => format!(
                    "{:+.0}, {:+.0}",
                    session.transform.translation.x, session.transform.translation.y
                ),
            };
            let badge_pos = Pos2::new(
                (c[2].x + c[3].x) * 0.5,
                c[2].y.max(c[3].y) + 18.0,
            );
            let galley = painter.layout_no_wrap(
                badge,
                FontId::monospace(11.0),
                Color32::from_rgb(236, 240, 248),
            );
            let bg = Rect::from_center_size(badge_pos, galley.size() + Vec2::new(12.0, 6.0));
            painter.rect_filled(bg, 5.0, Color32::from_rgba_unmultiplied(16, 16, 20, 235));
            painter.rect_stroke(
                bg,
                5.0,
                Stroke::new(1.0, Color32::from_rgb(56, 189, 248)),
                egui::StrokeKind::Middle,
            );
            painter.galley(bg.min + Vec2::new(6.0, 3.0), galley, Color32::WHITE);
            return;
        }

        // Idle selection transform box
        let (min_px, max_px) =
            padded_screen_rect(self.selection.bounds, &self.camera, self.scale_factor);
        let rect = Rect::from_min_max(
            Pos2::new(min_px.x as f32 / sf, min_px.y as f32 / sf),
            Pos2::new(max_px.x as f32 / sf, max_px.y as f32 / sf),
        );
        let mid_x = rect.center().x;
        let mid_y = rect.center().y;

        painter.rect_filled(rect, 2.0, Color32::from_rgba_unmultiplied(56, 189, 248, 12));
        painter.rect_stroke(rect, 2.0, Stroke::new(1.4, cyan), egui::StrokeKind::Middle);

        // Rotation stem + knob
        let top_mid = Pos2::new(mid_x, rect.min.y);
        let rot_pos = Pos2::new(mid_x, rect.min.y - ROTATE_STEM_PT as f32);
        painter.line_segment([top_mid, rot_pos], Stroke::new(1.2, cyan));
        let rot_hot = hovered == Some(TransformHandle::Rotate);
        painter.circle_filled(rot_pos, if rot_hot { 6.0 } else { 5.0 }, if rot_hot { cyan } else { handle_fill });
        painter.circle_stroke(rot_pos, if rot_hot { 6.0 } else { 5.0 }, Stroke::new(1.5, cyan));

        // 4 Corner handles (Uniform Resize)
        let corners = [
            (TransformHandle::CornerNW, rect.left_top()),
            (TransformHandle::CornerNE, rect.right_top()),
            (TransformHandle::CornerSE, rect.right_bottom()),
            (TransformHandle::CornerSW, rect.left_bottom()),
        ];
        for (h, pos) in corners {
            let hot = hovered == Some(h);
            let sz = if hot { 9.5 } else { 8.0 };
            let r = Rect::from_center_size(pos, Vec2::splat(sz));
            painter.rect_filled(r, 1.5, if hot { cyan } else { handle_fill });
            painter.rect_stroke(r, 1.5, Stroke::new(1.5, cyan), egui::StrokeKind::Middle);
        }

        // 4 Side handles (Stretch X / Y)
        let edges = [
            (TransformHandle::EdgeN, Pos2::new(mid_x, rect.min.y), Vec2::new(14.0, 5.5)),
            (TransformHandle::EdgeS, Pos2::new(mid_x, rect.max.y), Vec2::new(14.0, 5.5)),
            (TransformHandle::EdgeE, Pos2::new(rect.max.x, mid_y), Vec2::new(5.5, 14.0)),
            (TransformHandle::EdgeW, Pos2::new(rect.min.x, mid_y), Vec2::new(5.5, 14.0)),
        ];
        for (h, pos, size) in edges {
            let hot = hovered == Some(h);
            let r = Rect::from_center_size(pos, if hot { size + Vec2::splat(1.5) } else { size });
            painter.rect_filled(r, 2.5, if hot { cyan } else { handle_fill });
            painter.rect_stroke(r, 2.5, Stroke::new(1.4, cyan), egui::StrokeKind::Middle);
        }

        // 3. Floating Selection Action Bar (Recolor · Duplicate · Delete)
        let vp_pt = Vec2::new(
            self.camera.viewport.x as f32 / sf,
            self.camera.viewport.y as f32 / sf,
        );
        let bar_y = if rect.max.y + 54.0 < vp_pt.y - 34.0 {
            rect.max.y + 12.0
        } else {
            (rect.min.y - ROTATE_STEM_PT as f32 - 48.0).max(60.0)
        };

        let has_strokes = self
            .selection
            .ids
            .iter()
            .any(|&id| self.doc.stroke(id).is_some());
        let all_highlighters = has_strokes
            && self
                .selection
                .ids
                .iter()
                .filter_map(|&id| self.doc.stroke(id))
                .all(|s| s.kind == InkKind::Highlighter);
        let recolor_palette: &[[u8; 4]] = if all_highlighters {
            &HIGHLIGHTER_COLORS
        } else {
            &PEN_COLORS
        };

        let bar_w = if has_strokes { 296.0f32 } else { 116.0f32 };
        let bar_x = (mid_x - bar_w * 0.5).clamp(14.0, (vp_pt.x - bar_w - 14.0).max(14.0));

        egui::Area::new(egui::Id::unique("etch_selection_bar"))
            .fixed_pos(Pos2::new(bar_x, bar_y))
            .show(ctx, |ui| {
                hud_frame().show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing = Vec2::new(4.0, 0.0);
                        if has_strokes {
                            for &c in recolor_palette {
                                let sw = color_swatch(ui, c, false)
                                    .on_hover_text("Recolor selection");
                                if sw.clicked() {
                                    self.recolor_selected(c);
                                    sw.surrender_focus();
                                }
                            }
                            ui.separator();
                        }
                        let dup = ui
                            .add(pill_button("Dup", false))
                            .on_hover_text("Duplicate selection (Ctrl+D)");
                        if dup.clicked() {
                            self.duplicate_selected();
                            dup.surrender_focus();
                        }
                        let del = ui
                            .add(pill_button("Del", false))
                            .on_hover_text("Delete selection (Del / Backspace)");
                        if del.clicked() {
                            self.delete_selected();
                            del.surrender_focus();
                        }
                    });
                });
            });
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

        let live: Option<InkStroke> = self
            .builder
            .as_ref()
            .map(|b| b.preview())
            .or_else(|| self.shape_builder.as_ref().map(|b| b.preview()));
        let (hidden_ids, preview_strokes, preview_images): (
            &HashSet<u64>,
            &[InkStroke],
            &[CanvasImage],
        ) = if let Some(t) = &self.transform {
            (&t.hidden_ids, &t.preview, &t.preview_images)
        } else if let Some(e) = &self.eraser {
            (&e.hidden_ids, &e.preview, &[])
        } else {
            (&self.empty_hidden, &[], &[])
        };

        let scene = Scene {
            camera: &self.camera,
            scale_factor: self.scale_factor,
            grid_enabled: self.grid_enabled,
            doc: &self.doc,
            live: live.as_ref(),
            hidden_ids,
            preview_strokes,
            preview_images,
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
                if entered || (self.tool == ActiveTool::Lasso && !self.selection.is_empty()) {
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
                if let Some(raw_tp) = &mut self.raw_touchpad {
                    raw_tp.stop_inertia();
                }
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
                    } else {
                        self.begin_primary_action(current);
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
                    self.move_primary_action(current, delta);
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
                    self.end_primary_action(Some(current), event.phase == PenPhase::Cancel);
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
            self.raw_touchpad = Some(RawTouchpad::new(&window));
            self.touchpad = TouchpadController::new(&window);
        }

        self.window = Some(window);
        self.renderer = Some(renderer);
        self.egui_state = Some(egui_state);

        if self.startup.demo || self.startup.demo_m2 {
            add_demo_strokes(&mut self.doc);
        }
        if self.startup.demo_m2 {
            // Demonstrate slice-eraser cleanly splitting the top wavy stroke + lasso transform box.
            let mut slice = EraserSession::begin(
                EraserMode::Slice,
                22.0,
                DVec2::new(-220.0, -240.0),
                &self.doc,
            );
            slice.step(DVec2::new(-220.0, -110.0), &self.doc);
            slice.commit(&mut self.doc);

            let selected = select_by_box(
                &self.doc,
                Aabb::from_corners(DVec2::new(120.0, -80.0), DVec2::new(660.0, 320.0)),
            );
            self.tool = ActiveTool::Lasso;
            self.selection.set(selected, &self.doc);
        }
        if self.startup.demo_m3 {
            let selected = add_demo_m3_scene(&mut self.doc);
            self.tool = ActiveTool::Lasso;
            self.selection.set(selected, &self.doc);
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
                if let Some(touchpad) = &mut self.touchpad {
                    touchpad.resize(new_size.width, new_size.height);
                }
                self.request_redraw();
            }
            WindowEvent::ScaleFactorChanged { scale_factor, .. } => {
                self.scale_factor = scale_factor;
                self.request_redraw();
            }
            WindowEvent::Focused(false) => {
                // Never leave a half-drawn stroke, drag, or stuck spring-pan when alt-tabbing away.
                self.end_primary_action(None, true);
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
                let shift = self.modifiers.shift_key();
                if let Some(b) = &mut self.builder {
                    b.set_straight(shift);
                }
                if let Some(sb) = &mut self.shape_builder {
                    sb.constrained = shift;
                }
                self.update_cursor_icon();
                self.request_redraw();
            }
            WindowEvent::HoveredFile(_) => {
                self.hovered_file_drop = true;
                self.request_redraw();
            }
            WindowEvent::HoveredFileCancelled => {
                self.hovered_file_drop = false;
                self.request_redraw();
            }
            WindowEvent::DroppedFile(path) => {
                self.hovered_file_drop = false;
                self.drop_image_file(&path);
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
                        KeyCode::KeyV if ctrl && pressed && !event.repeat => {
                            self.paste_from_clipboard();
                        }
                        KeyCode::KeyD if ctrl && pressed && !event.repeat => {
                            self.duplicate_selected();
                        }
                        KeyCode::Delete | KeyCode::Backspace if pressed && !event.repeat => {
                            self.delete_selected();
                        }
                        KeyCode::Escape if pressed && !event.repeat => {
                            if !self.selection.is_empty() {
                                self.selection.clear();
                                self.update_cursor_icon();
                                self.request_redraw();
                            } else if self.pan_mode_toggled {
                                self.pan_mode_toggled = false;
                                self.update_cursor_icon();
                                self.request_redraw();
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
                            self.select_tool(ActiveTool::Pen);
                        }
                        KeyCode::KeyM if pressed && !event.repeat => {
                            self.select_tool(ActiveTool::Highlighter);
                        }
                        KeyCode::KeyR if pressed && !event.repeat => {
                            self.select_tool(ActiveTool::Shape);
                        }
                        KeyCode::KeyL | KeyCode::KeyS if pressed && !event.repeat => {
                            self.select_tool(ActiveTool::Lasso);
                        }
                        KeyCode::KeyE if pressed && !event.repeat => {
                            self.select_tool(ActiveTool::Eraser);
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
                        KeyCode::F9 if pressed && !event.repeat && !self.is_busy_editing() => {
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
                            self.begin_primary_action(current);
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
                            self.move_primary_action(current, delta);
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
                            self.end_primary_action(
                                Some(current),
                                touch.phase == TouchPhase::Cancelled,
                            );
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
                        if matches!(
                            self.drag_action,
                            DragAction::Ink
                                | DragAction::Shape
                                | DragAction::Lasso
                                | DragAction::Transform
                                | DragAction::Erase
                        ) {
                            return; // ignore extra buttons while an edit drag is active
                        }
                        let cursor = self.cursor_pos.unwrap_or(self.camera.viewport * 0.5);
                        self.last_cursor_pos = Some(cursor);

                        match button {
                            // Middle or Right drag always pans immediately (great for pen barrel button!).
                            MouseButton::Middle | MouseButton::Right => {
                                self.drag_action = DragAction::Pan;
                            }
                            MouseButton::Left => {
                                self.begin_primary_action(cursor);
                            }
                            _ => {}
                        }
                        self.update_cursor_icon();
                        self.request_redraw();
                    }
                    ElementState::Released => {
                        if matches!(
                            self.drag_action,
                            DragAction::Ink
                                | DragAction::Shape
                                | DragAction::Lasso
                                | DragAction::Transform
                                | DragAction::Erase
                        ) {
                            if button == MouseButton::Left {
                                self.end_primary_action(self.cursor_pos, false);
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
                if entered
                    || (self.drag_action == DragAction::None
                        && self.tool == ActiveTool::Lasso
                        && !self.selection.is_empty())
                {
                    self.update_cursor_icon();
                }

                if self.drag_action != DragAction::None {
                    self.move_primary_action(current, delta);
                } else if self.space_held {
                    // Spring-loaded hover-pan: hold Space (e.g. Huion pen barrel button)
                    // and glide the pen without even touching the tablet surface!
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
                if self
                    .raw_touchpad
                    .as_ref()
                    .is_some_and(|rt| rt.suppress_legacy_wheel())
                {
                    return;
                }

                let scale = self.scale_factor.max(1.0);
                let (dx, dy) = match delta {
                    MouseScrollDelta::LineDelta(x, y) => {
                        let px_per_line = 48.0 * scale;
                        (x as f64 * px_per_line, y as f64 * px_per_line)
                    }
                    MouseScrollDelta::PixelDelta(pos) => (pos.x, pos.y),
                };

                if self.modifiers.control_key() {
                    // Two-finger touchpad pinch (Windows reports pinch as Ctrl + MouseWheel)
                    // or Ctrl + Scroll wheel -> smooth cursor-anchored zoom.
                    if dy.abs() > 1e-6 {
                        let anchor = self.cursor_pos.unwrap_or(self.camera.viewport * 0.5);
                        let factor = (dy * 0.0032 / scale).exp();
                        self.camera.zoom_at(anchor, factor);
                        self.request_redraw();
                    }
                } else if dx.abs() > 1e-6 || dy.abs() > 1e-6 {
                    // Excalidraw/Figma-style 2D panning via two-finger touchpad swipe (or Shift+Scroll).
                    let pan_delta = if self.modifiers.shift_key() && dx.abs() <= 1e-6 {
                        DVec2::new(dy, 0.0)
                    } else {
                        DVec2::new(dx, dy)
                    };
                    self.camera.pan_by_screen_delta(pan_delta);
                    self.request_redraw();
                }
            }
            WindowEvent::PinchGesture { delta, .. } => {
                if egui_consumed {
                    return;
                }
                if delta.abs() > 1e-6 {
                    let anchor = self.cursor_pos.unwrap_or(self.camera.viewport * 0.5);
                    let factor = (delta * 1.5).exp();
                    self.camera.zoom_at(anchor, factor);
                    self.request_redraw();
                }
            }
            WindowEvent::RedrawRequested => {
                // Pump Raw HID Precision Touchpad (works even while Huion pen hovers or draws!).
                if let Some(raw_tp) = &mut self.raw_touchpad {
                    let anchor = self.cursor_pos.unwrap_or(self.camera.viewport * 0.5);
                    raw_tp.update(&mut self.camera, anchor, self.scale_factor);
                }
                // Pump Windows DirectManipulation fallback (touchscreen / non-HID touchpad).
                if let Some(touchpad) = &mut self.touchpad {
                    touchpad.update(&mut self.camera);
                }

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

                // Keep animating smoothly while a touchpad gesture or its inertia tail is active.
                let dm_active = self.touchpad.as_ref().is_some_and(|tp| tp.is_active());
                let raw_active = self.raw_touchpad.as_ref().is_some_and(|rt| rt.is_animating());
                if dm_active || raw_active {
                    self.request_redraw();
                }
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

/// Milestone 3 demo scene (`--demo-m3`): mini DBMS study section combining mipmapped pasted
/// textbook screenshots (including one rotated), quick shapes (Box / Diamond / Circle / Arrow /
/// Line), highlighter over a pasted image, handwritten notes, and a mixed image+stroke selection.
fn add_demo_m3_scene(doc: &mut Document) -> Vec<u64> {
    let mut strokes = Vec::new();
    fn push_shape(
        doc: &mut Document,
        strokes: &mut Vec<InkStroke>,
        shape: ShapeKind,
        a: DVec2,
        b: DVec2,
        color: [u8; 4],
        width: f64,
    ) -> u64 {
        let id = doc.alloc_id();
        let pts = build_shape_points(shape, a, b, width, false);
        strokes.push(InkStroke::from_positions(id, InkKind::Pen, color, width, &pts));
        id
    }

    // 1. Pasted textbook screenshot on the left (upright) + rotated card on the right.
    let card_data = Arc::new(generate_demo_textbook_card(380, 224));
    let img_left_id = doc.alloc_id();
    let img_left = CanvasImage::from_size(
        img_left_id,
        card_data.clone(),
        DVec2::new(-330.0, 45.0),
        DVec2::new(360.0, 212.0),
    );

    let img_right_id = doc.alloc_id();
    let angle = -6.0f64.to_radians();
    let (s, c) = angle.sin_cos();
    let img_right = CanvasImage::new(
        img_right_id,
        card_data,
        DVec2::new(355.0, 120.0),
        DVec2::new(c, s) * 145.0,
        DVec2::new(-s, c) * 86.0,
    );
    doc.commit_add_images(vec![img_left, img_right]);

    // 2. Translucent highlighters (including one right over a row of the left pasted screenshot!).
    let hl1 = doc.alloc_id();
    strokes.push(InkStroke::from_positions(
        hl1,
        InkKind::Highlighter,
        HIGHLIGHTER_COLORS[2], // pink heading highlight
        34.0,
        &[DVec2::new(-490.0, -215.0), DVec2::new(220.0, -215.0)],
    ));
    let hl2 = doc.alloc_id();
    strokes.push(InkStroke::from_positions(
        hl2,
        InkKind::Highlighter,
        HIGHLIGHTER_COLORS[0], // yellow highlight directly on top of pasted screenshot row
        20.0,
        &[DVec2::new(-485.0, 32.0), DVec2::new(-180.0, 32.0)],
    ));

    // 3. ER Diagram built with M3 Quick Shapes (Box, Diamond, Circle, Arrow, Line).
    push_shape(doc, &mut strokes, ShapeKind::Box, DVec2::new(-100.0, -145.0), DVec2::new(50.0, -75.0), PEN_COLORS[1], 2.5);
    push_shape(doc, &mut strokes, ShapeKind::Diamond, DVec2::new(115.0, -155.0), DVec2::new(255.0, -65.0), PEN_COLORS[2], 2.5);
    push_shape(doc, &mut strokes, ShapeKind::Box, DVec2::new(320.0, -145.0), DVec2::new(470.0, -75.0), PEN_COLORS[4], 2.5);

    // Connectors (straight lines & arrows)
    push_shape(doc, &mut strokes, ShapeKind::Arrow, DVec2::new(50.0, -110.0), DVec2::new(115.0, -110.0), PEN_COLORS[0], 2.2);
    push_shape(doc, &mut strokes, ShapeKind::Arrow, DVec2::new(255.0, -110.0), DVec2::new(320.0, -110.0), PEN_COLORS[0], 2.2);

    // Attribute ovals (Circle/Ellipse) + straight lines
    push_shape(doc, &mut strokes, ShapeKind::Circle, DVec2::new(-125.0, -250.0), DVec2::new(-25.0, -195.0), PEN_COLORS[5], 2.0);
    push_shape(doc, &mut strokes, ShapeKind::Line, DVec2::new(-65.0, -195.0), DVec2::new(-40.0, -145.0), PEN_COLORS[5], 1.8);
    push_shape(doc, &mut strokes, ShapeKind::Circle, DVec2::new(15.0, -250.0), DVec2::new(115.0, -195.0), PEN_COLORS[5], 2.0);
    push_shape(doc, &mut strokes, ShapeKind::Line, DVec2::new(55.0, -195.0), DVec2::new(20.0, -145.0), PEN_COLORS[5], 1.8);

    // Pen annotation arrow pointing from ER diagram into the pasted textbook screenshot.
    push_shape(doc, &mut strokes, ShapeKind::Arrow, DVec2::new(-80.0, -65.0), DVec2::new(-185.0, 20.0), PEN_COLORS[3], 2.4);

    // Handwritten-style notes under the left screenshot.
    let note_id = doc.alloc_id();
    let note_pts: Vec<DVec2> = (0..=110)
        .map(|i| {
            let x = -490.0 + i as f64 * 2.8;
            DVec2::new(x, 215.0 + (x * 0.06).sin() * 9.0 + (x * 0.14).cos() * 3.5)
        })
        .collect();
    strokes.push(InkStroke::from_positions(note_id, InkKind::Pen, PEN_COLORS[0], 2.0, &note_pts));

    // Quick shape + arrow grouped with the right rotated image for a MIXED selection demo!
    let sel_box = push_shape(
        doc,
        &mut strokes,
        ShapeKind::Box,
        DVec2::new(235.0, 245.0),
        DVec2::new(475.0, 305.0),
        PEN_COLORS[6],
        2.5,
    );
    let sel_arrow = push_shape(
        doc,
        &mut strokes,
        ShapeKind::Arrow,
        DVec2::new(355.0, 245.0),
        DVec2::new(355.0, 212.0),
        PEN_COLORS[2],
        2.4,
    );

    doc.commit_add(strokes);
    vec![img_right_id, sel_box, sel_arrow]
}

fn configure_egui_theme(ctx: &egui::Context) {
    let mut visuals = egui::Visuals::dark();
    visuals.panel_fill = Color32::from_rgb(14, 14, 18);
    visuals.window_fill = Color32::from_rgb(16, 16, 20);
    visuals.selection.bg_fill = Color32::from_rgb(56, 189, 248);
    ctx.set_visuals(visuals);
}
