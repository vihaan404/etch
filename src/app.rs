use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use egui::{Color32, CornerRadius, FontId, Pos2, Rect, Stroke, Vec2};
use glam::DVec2;
use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::{
    ElementState, KeyEvent, MouseButton, MouseScrollDelta, TouchPhase, WindowEvent,
};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoopProxy};
use winit::keyboard::{Key, KeyCode, ModifiersState, NamedKey, PhysicalKey};
use winit::window::{CursorIcon, ResizeDirection, Window, WindowId};

use crate::camera::Camera;
use crate::document::Document;
use crate::eraser::{EraserMode, EraserSession};
use crate::gallery::{GalleryAction, GalleryState, show_gallery};
use crate::images::{
    CanvasImage, IMAGE_VRAM_BUDGET_BYTES, ImageData, generate_demo_textbook_card,
    load_from_clipboard, load_from_path,
};
use crate::ink::{Aabb, InkKind, Stroke as InkStroke, StrokeBuilder};
use crate::raw_touchpad::{RawTouchpad, TouchpadAction};
use crate::renderer::{Renderer, Scene};
use crate::selection::{
    BOX_PAD_PT, LassoDrag, LassoHitMode, LassoMode, MultiRotateMode, ROTATE_STEM_PT, Selection,
    TransformHandle, TransformSession, WheelOp, delete_selection, duplicate_selection_chunks,
    find_enclosing_closed_shape, flip_selection_instant, hit_test_selection,
    is_closed_shape_stroke, padded_screen_rect, recolor_selection, rotate_selection_instant,
    select_at_point, select_by_box, select_by_box_mode, select_by_freeform_mode,
    select_closed_shape_contents,
};
use crate::shapes::{ShapeBuilder, ShapeKind, build_shape_points};
use crate::storage::{
    AutoSaveWorker, EtchSnapshot, LassoPrefs, LibraryState, MaxFps, SortMode, create_folder,
    create_new_canvas, default_library_root, delete_canvas, delete_folder, duplicate_canvas,
    ensure_library_root, list_canvases, list_folders, load_etch, load_lasso_prefs,
    load_library_state, load_max_fps, load_touchscreen_pad, move_canvas, rename_canvas,
    rename_folder, sanitize_name, save_etch_atomic, save_lasso_prefs, save_library_state,
    save_max_fps, save_touchscreen_pad, unix_now_secs,
};
use crate::ui::color_wheel::{PICKER_WIDTH, show_color_picker};
use crate::ui::compact_palette::{
    COMPACT_PALETTE_WIDTH, CompactPaletteView, show_compact_palette, show_gallery_window_chrome,
};
use crate::ui::presets::{
    COMPACT_PALETTE_COLORS, ERASER_WIDTH_RANGE, HIGHLIGHTER_QUICK_COLORS,
    HIGHLIGHTER_WIDTH_RANGE, PEN_WIDTH_RANGE, ToolPreset,
};
use crate::ui::radial_wheel::{
    RadialWheelView, WHEEL_DIAMETER, WHEEL_INNER_R, WHEEL_OUTER_R, show_radial_wheel,
    wedge_index_at,
};
use crate::ui::{ActiveToolKind, CanvasBg, ColorPickerAnchor, UiAction, UiState};
use crate::win_pen::{self, PenEvent, PenPhase};
use crate::win_touchpad::TouchpadController;

type ActiveTool = ActiveToolKind;

#[derive(Debug)]
pub enum AppEvent {
    Pen(PenEvent),
    PenBatch(Vec<PenEvent>),
    TouchpadInput,
    SaveCompleted,
    GalleryScanCompleted,
}

#[derive(Default)]
struct TelemetrySample {
    sampled_at: Option<Instant>,
    rss_bytes: u64,
    doc_bytes: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct HoverSelectKey {
    cursor_x: u64,
    cursor_y: u64,
    cam_x: u64,
    cam_y: u64,
    cam_zoom: u64,
    viewport_x: u64,
    viewport_y: u64,
    scale_factor: u64,
    doc_instance_id: u64,
    doc_rev: u64,
    tool: ActiveTool,
    drag_action: DragAction,
    pointer_over_ui: bool,
}

#[derive(Default)]
struct HoverSelectCache {
    key: Option<HoverSelectKey>,
    result: Option<(Vec<u64>, bool, Aabb)>,
}

#[derive(Default)]
struct SelectionGroupCache {
    doc_instance_id: u64,
    doc_rev: u64,
    chunks_hash: u64,
    ids_len: usize,
    chunk_count: usize,
    valid: bool,
    info: crate::document::SelectionGroupInfo,
    chunk_is_single_group: Vec<bool>,
}

fn hash_selection_chunks(sel: &Selection) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mix = |h: &mut u64, v: u64| {
        *h ^= v;
        *h = h.wrapping_mul(0x0000_0100_0000_01b3);
    };
    mix(&mut h, sel.chunks.len() as u64);
    for chunk in &sel.chunks {
        mix(&mut h, chunk.ids.len() as u64);
        for &id in chunk.ids.iter() {
            mix(&mut h, id);
        }
        mix(&mut h, 0xffff_ffff_ffff_ffff);
    }
    h
}

/// Command-line options used for automated verification and stress testing.
#[derive(Debug, Default, Clone)]
pub struct StartupOptions {
    pub screenshot_path: Option<std::path::PathBuf>,
    pub demo: bool,
    pub demo_m2: bool,
    pub demo_m3: bool,
    pub wheel: Option<bool>,
    pub color_picker: bool,
    pub collapsed: bool,
    pub fit: bool,
    pub bg: Option<String>,
    pub stress: usize,
    pub stress_images: usize,
    pub show_telemetry: bool,
    pub benchmark_stress: bool,
    pub bench_out: Option<PathBuf>,
    pub zoom_percent: Option<f64>,
    pub library_root: Option<PathBuf>,
    pub start_in_gallery: bool,
    pub demo_gallery: bool,
    pub open_path: Option<PathBuf>,
    pub export_png_path: Option<PathBuf>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AppView {
    Canvas,
    Gallery,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ExportScope {
    FullCanvas,
    Selection,
}

#[derive(Debug, Clone)]
struct ExportModalState {
    scope: ExportScope,
    scale: f64,
    include_grid: bool,
    filename: String,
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
    /// Drawing a freeform or box lasso (or Basic Select marquee box).
    Lasso,
    /// Pointer-down on an object or selection interior in Basic Select (waits for 4px move to drag).
    SelectPending,
    /// Dragging a transform box handle (move / resize / stretch / rotate).
    Transform,
    /// Swiping stroke or slice eraser.
    Erase,
}

#[derive(Debug, Clone)]
struct SelectPendingMove {
    start_px: DVec2,
    start_world: DVec2,
    clicked_unit: Option<Vec<u64>>,
    was_already_selected: bool,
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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BarSliderKind {
    Rotate,
    Scale,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct AutosaveKey {
    doc_rev: u64,
    canvas_bg: CanvasBg,
    grid_enabled: bool,
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct SaveMarker {
    doc_rev: u64,
    camera_center: DVec2,
    camera_zoom: f64,
    canvas_bg: CanvasBg,
    grid_enabled: bool,
}

impl SaveMarker {
    fn autosave_key(&self) -> AutosaveKey {
        AutosaveKey {
            doc_rev: self.doc_rev,
            canvas_bg: self.canvas_bg,
            grid_enabled: self.grid_enabled,
        }
    }

    fn autosave_differs_from(&self, other: &Self) -> bool {
        self.autosave_key() != other.autosave_key()
    }

    fn view_differs_from(&self, other: &Self) -> bool {
        (self.camera_center - other.camera_center).length_squared() > 1e-6
            || (self.camera_zoom - other.camera_zoom).abs() > 1e-9
            || self.canvas_bg != other.canvas_bg
            || self.grid_enabled != other.grid_enabled
    }

    fn matches(&self, other: &Self) -> bool {
        self.doc_rev == other.doc_rev && !self.view_differs_from(other)
    }
}

#[derive(Debug, Clone)]
struct PendingSave {
    path: PathBuf,
    generation: u64,
    marker: SaveMarker,
    manual: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AutosavePlan {
    Idle,
    WaitUntil(Instant),
    SaveNow,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FlushAction {
    Done,
    WaitInFlight,
    EnqueueAndWait,
}

#[derive(Debug, PartialEq, Eq)]
struct SaveOutcomeEffect {
    invalidate_thumb: bool,
    toast: Option<String>,
}

struct SaveTracker {
    confirmed: SaveMarker,
    next_generation: u64,
    pending: Vec<PendingSave>,
    dirty_since: Option<Instant>,
    last_change_at: Option<Instant>,
    last_observed_autosave_key: AutosaveKey,
    consecutive_failures: u32,
    next_retry_at: Option<Instant>,
    last_error: Option<String>,
}

impl SaveTracker {
    fn new() -> Self {
        let confirmed = SaveMarker {
            doc_rev: 0,
            camera_center: DVec2::ZERO,
            camera_zoom: 1.0,
            canvas_bg: CanvasBg::PitchBlack,
            grid_enabled: true,
        };
        Self {
            confirmed,
            next_generation: 0,
            pending: Vec::new(),
            dirty_since: None,
            last_change_at: None,
            last_observed_autosave_key: confirmed.autosave_key(),
            consecutive_failures: 0,
            next_retry_at: None,
            last_error: None,
        }
    }

    fn reset_confirmed(&mut self, marker: SaveMarker) {
        self.confirmed = marker;
        self.dirty_since = None;
        self.last_change_at = None;
        self.last_observed_autosave_key = marker.autosave_key();
        self.consecutive_failures = 0;
        self.next_retry_at = None;
        self.last_error = None;
    }

    fn is_doc_dirty(&self, current: SaveMarker) -> bool {
        current.doc_rev != self.confirmed.doc_rev
    }

    fn is_autosave_dirty(&self, current: SaveMarker) -> bool {
        current.autosave_differs_from(&self.confirmed)
    }

    fn is_view_dirty(&self, current: SaveMarker) -> bool {
        current.view_differs_from(&self.confirmed)
    }

    fn is_any_dirty(&self, has_active_path: bool, current: SaveMarker) -> bool {
        has_active_path && (self.is_doc_dirty(current) || self.is_view_dirty(current))
    }

    fn has_in_flight(&self) -> bool {
        !self.pending.is_empty()
    }

    fn last_error(&self) -> Option<&str> {
        self.last_error.as_deref()
    }

    fn latest_pending_for(&self, path: &Path) -> Option<&PendingSave> {
        self.pending.iter().rev().find(|p| p.path == path)
    }

    fn plan_blocking_flush(&self, active_path: Option<&Path>, current: SaveMarker) -> FlushAction {
        if self.is_any_dirty(active_path.is_some(), current) {
            let already_queued = active_path
                .and_then(|p| self.latest_pending_for(p))
                .is_some_and(|pending| pending.marker.matches(&current));
            if already_queued {
                FlushAction::WaitInFlight
            } else {
                FlushAction::EnqueueAndWait
            }
        } else if self.has_in_flight() {
            FlushAction::WaitInFlight
        } else {
            FlushAction::Done
        }
    }

    fn record_enqueue(&mut self, path: PathBuf, marker: SaveMarker, manual: bool) -> u64 {
        self.next_generation = self.next_generation.wrapping_add(1).max(1);
        let generation = self.next_generation;
        self.pending.push(PendingSave {
            path,
            generation,
            marker,
            manual,
        });
        self.dirty_since = None;
        self.last_change_at = None;
        self.last_observed_autosave_key = marker.autosave_key();
        self.next_retry_at = None;
        self.last_error = None;
        generation
    }

    fn on_outcome(
        &mut self,
        outcome: &crate::storage::SaveOutcome,
        active_path: Option<&Path>,
        now: Instant,
    ) -> SaveOutcomeEffect {
        let mut matched_last: Option<PendingSave> = None;
        let mut any_manual = false;
        let mut remaining = Vec::with_capacity(self.pending.len());
        for entry in self.pending.drain(..) {
            if entry.path == outcome.path && entry.generation <= outcome.revision {
                any_manual |= entry.manual;
                if matched_last
                    .as_ref()
                    .is_none_or(|prev| entry.generation >= prev.generation)
                {
                    matched_last = Some(entry);
                }
            } else {
                remaining.push(entry);
            }
        }
        self.pending = remaining;

        match &outcome.result {
            Ok(()) => {
                if active_path == Some(outcome.path.as_path())
                    && let Some(last) = matched_last
                {
                    self.confirmed = last.marker;
                    self.consecutive_failures = 0;
                    self.next_retry_at = None;
                    self.last_error = None;
                }
                SaveOutcomeEffect {
                    invalidate_thumb: true,
                    toast: any_manual.then(|| "Saved".to_owned()),
                }
            }
            Err(err) => {
                if active_path == Some(outcome.path.as_path()) {
                    self.consecutive_failures = self.consecutive_failures.saturating_add(1);
                    let shift = self.consecutive_failures.saturating_sub(1).min(4);
                    let backoff_secs = (2u64 << shift).min(30);
                    self.next_retry_at = Some(now + Duration::from_secs(backoff_secs));
                    self.last_error = Some(err.clone());
                }
                SaveOutcomeEffect {
                    invalidate_thumb: false,
                    toast: Some(format!("Auto-save failed: {err}")),
                }
            }
        }
    }

    /// Decides whether a debounced background auto-save should run now.
    /// Intentionally ignores camera-only pans (`camera_center`/`camera_zoom` without document,
    /// background, or grid changes) so panning/zooming never triggers full `.etch` rewrites,
    /// while still autosaving document edits, grid/background changes, and failed manual save retries.
    fn plan_autosave(
        &mut self,
        active_path: Option<&Path>,
        current: SaveMarker,
        busy_editing: bool,
        now: Instant,
    ) -> AutosavePlan {
        let Some(path) = active_path else {
            self.dirty_since = None;
            self.last_change_at = None;
            return AutosavePlan::Idle;
        };
        let retrying_failed_view_save = self.next_retry_at.is_some() && self.is_view_dirty(current);
        if !self.is_autosave_dirty(current) && !retrying_failed_view_save {
            self.dirty_since = None;
            self.last_change_at = None;
            return AutosavePlan::Idle;
        }
        // If an in-flight save for this path already covers the current autosave state,
        // wait for its SaveCompleted confirmation instead of re-enqueueing duplicates.
        if self.latest_pending_for(path).is_some_and(|p| {
            p.marker.autosave_key() == current.autosave_key()
                && (!retrying_failed_view_save || p.marker.matches(&current))
        }) {
            self.dirty_since = None;
            self.last_change_at = None;
            return AutosavePlan::Idle;
        }

        let cur_key = current.autosave_key();
        if cur_key != self.last_observed_autosave_key {
            self.last_observed_autosave_key = cur_key;
            self.last_change_at = Some(now);
            // A fresh edit resets failure backoff so normal debounce applies.
            self.next_retry_at = None;
        }

        let mut retry_due = false;
        if let Some(retry_at) = self.next_retry_at {
            if now < retry_at {
                return AutosavePlan::WaitUntil(retry_at);
            }
            self.next_retry_at = None;
            retry_due = true;
        }

        if busy_editing {
            self.last_change_at = Some(now);
            return AutosavePlan::WaitUntil(now + Duration::from_millis(500));
        }

        if retry_due {
            return AutosavePlan::SaveNow;
        }

        let dirty_since = *self.dirty_since.get_or_insert(now);
        let last_change = *self.last_change_at.get_or_insert(now);
        let debounce = Duration::from_millis(1500);
        let max_wait = Duration::from_secs(8);

        if now.duration_since(last_change) >= debounce
            || now.duration_since(dirty_since) >= max_wait
        {
            AutosavePlan::SaveNow
        } else {
            let next_debounce = last_change + debounce;
            let next_max = dirty_since + max_wait;
            AutosavePlan::WaitUntil(next_debounce.min(next_max))
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct TempToolKey {
    key: KeyCode,
    prev_tool: ActiveTool,
    pressed_at: Instant,
    used: bool,
}

pub struct EtchApp {
    window: Option<Arc<Window>>,
    renderer: Option<Renderer>,
    egui_ctx: egui::Context,
    egui_state: Option<egui_winit::State>,
    window_occluded: bool,
    window_size: (u32, u32),
    repaint_deadline: Option<Instant>,
    max_fps: MaxFps,
    deferred_frame_deadline: Option<Instant>,

    camera: Camera,
    scale_factor: f64,

    // Document & tools
    doc: Document,
    tool: ActiveTool,
    ui: UiState,
    builder: Option<StrokeBuilder>,
    temp_tool: Option<TempToolKey>,
    revert_tool_after_drag: Option<ActiveTool>,

    // Selection, transform & eraser state (M2 + Ahmni-style Multi-Lasso)
    lasso_mode: LassoMode,
    multi_lasso: bool,
    single_lasso_hit_mode: LassoHitMode,
    multi_lasso_hit_mode: LassoHitMode,
    multi_rotate_mode: MultiRotateMode,
    multi_subtract_mode: bool,
    multi_move_mode: bool,
    active_bar_slider: Option<BarSliderKind>,
    bar_slider_angle_deg: f32,
    bar_slider_scale: f32,
    lasso_drag: Option<LassoDrag>,
    select_pending_move: Option<SelectPendingMove>,
    selection: Selection,
    transform: Option<TransformSession>,
    wheel_transform_deadline: Option<Instant>,
    last_lasso_tap: Option<(Instant, DVec2, Option<u64>)>,
    eraser_mode: EraserMode,
    eraser_width_pt: f32,
    eraser: Option<EraserSession>,
    empty_hidden: HashSet<u64>,
    hover_select_cache: std::cell::RefCell<HoverSelectCache>,
    selection_group_cache: std::cell::RefCell<SelectionGroupCache>,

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
    zoom_locked: bool,
    touchscreen_pad: bool,
    window_focused: bool,
    canvas_bg: CanvasBg,
    natural_ink: bool,
    last_pen_pressure: f32,
    last_pen_dt_secs: Option<f64>,
    should_close: bool,
    show_hints: bool,
    show_telemetry: bool,

    // Pointer tracking (physical pixels)
    cursor_pos: Option<DVec2>,
    last_cursor_pos: Option<DVec2>,
    drag_action: DragAction,
    active_touch_id: Option<u64>,
    pen_down_on_ui: bool,
    pointer_over_ui: bool,
    cursor_hidden: bool,
    pen_proxy: EventLoopProxy<AppEvent>,
    touchpad: Option<TouchpadController>,
    raw_touchpad: Option<RawTouchpad>,

    // Frame timing for FPS/ms HUD
    last_frame_instant: Instant,
    smoothed_frame_ms: f64,
    active_frame_count: u64,
    telemetry_sample: TelemetrySample,

    // M5: Local library, Folder Gallery, atomic background auto-save & PNG export
    view: AppView,
    library_root: PathBuf,
    gallery: GalleryState,
    active_canvas_path: Option<PathBuf>,
    active_created_secs: u64,
    autosave: AutoSaveWorker,
    save_tracker: SaveTracker,
    export_modal: Option<ExportModalState>,
    pending_export_request: Option<(PathBuf, ExportScope, f64, bool)>,

    // Startup reveal & surface recovery
    startup_intro: Option<StartupIntro>,
    surface_recovery_retries: u8,

    startup: StartupOptions,
}

const INTRO_HOLD_SECS: f32 = 0.14;
const INTRO_FADE_SECS: f32 = 0.28;

struct StartupIntro {
    revealed_at: Option<Instant>,
    icon_tex: Option<egui::TextureHandle>,
}

impl StartupIntro {
    fn new_pending() -> Self {
        Self {
            revealed_at: None,
            icon_tex: None,
        }
    }

    fn mark_revealed(&mut self) {
        self.revealed_at = Some(Instant::now());
    }

    fn dismiss_early(&mut self) {
        if let Some(at) = self.revealed_at {
            let hold = Duration::from_secs_f32(INTRO_HOLD_SECS);
            if at.elapsed() < hold {
                self.revealed_at = Some(Instant::now() - hold);
            }
        }
    }
}

impl EtchApp {
    pub fn new(startup: StartupOptions, pen_proxy: EventLoopProxy<AppEvent>) -> Self {
        let egui_ctx = egui::Context::default();
        configure_egui_theme(&egui_ctx);

        let library_root = startup
            .library_root
            .clone()
            .unwrap_or_else(default_library_root);
        let gallery = GalleryState::new(library_root.clone());
        let save_proxy = pen_proxy.clone();
        let autosave = AutoSaveWorker::spawn(move || {
            let _ = save_proxy.send_event(AppEvent::SaveCompleted);
        });
        let lasso_prefs = load_lasso_prefs(&library_root);

        Self {
            window: None,
            renderer: None,
            egui_ctx,
            egui_state: None,
            window_occluded: false,
            window_size: (0, 0),
            repaint_deadline: None,
            max_fps: load_max_fps(&library_root),
            deferred_frame_deadline: None,
            camera: Camera::new(1440, 900),
            scale_factor: 1.0,
            doc: Document::new(),
            tool: ActiveTool::Pen,
            ui: {
                let mut ui = UiState::default();
                ui.palette_colors = crate::ui::load_palette_colors(&library_root);
                ui
            },
            builder: None,
            temp_tool: None,
            revert_tool_after_drag: None,
            lasso_mode: LassoMode::Freeform,
            multi_lasso: false,
            single_lasso_hit_mode: lasso_prefs.single_hit_mode,
            multi_lasso_hit_mode: lasso_prefs.multi_hit_mode,
            multi_rotate_mode: MultiRotateMode::Local,
            multi_subtract_mode: false,
            multi_move_mode: false,
            active_bar_slider: None,
            bar_slider_angle_deg: 0.0,
            bar_slider_scale: 1.0,
            lasso_drag: None,
            select_pending_move: None,
            selection: Selection::default(),
            transform: None,
            wheel_transform_deadline: None,
            last_lasso_tap: None,
            eraser_mode: EraserMode::Stroke,
            eraser_width_pt: 18.0,
            eraser: None,
            empty_hidden: HashSet::new(),
            hover_select_cache: std::cell::RefCell::new(HoverSelectCache::default()),
            selection_group_cache: std::cell::RefCell::new(SelectionGroupCache::default()),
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
            zoom_locked: false,
            touchscreen_pad: load_touchscreen_pad(&library_root),
            window_focused: true,
            canvas_bg: CanvasBg::PitchBlack,
            natural_ink: true,
            last_pen_pressure: 0.5,
            last_pen_dt_secs: None,
            should_close: false,
            show_hints: false,
            show_telemetry: startup.show_telemetry,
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
            telemetry_sample: TelemetrySample::default(),
            view: AppView::Canvas,
            library_root,
            gallery,
            active_canvas_path: None,
            active_created_secs: unix_now_secs(),
            autosave,
            save_tracker: SaveTracker::new(),
            export_modal: None,
            pending_export_request: None,
            startup_intro: None,
            surface_recovery_retries: 0,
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
            ActiveTool::Select | ActiveTool::Lasso | ActiveTool::Eraser => None,
        }
    }

    fn active_preset(&self) -> &ToolPreset {
        &self.ui.presets[self.ui.active_preset]
    }

    fn active_preset_mut(&mut self) -> &mut ToolPreset {
        &mut self.ui.presets[self.ui.active_preset]
    }

    fn select_preset(&mut self, idx: usize) {
        let idx = idx.min(self.ui.presets.len() - 1);
        self.ui.active_preset = idx;
        let kind = self.ui.presets[idx].kind;
        match kind {
            InkKind::Pen => self.ui.last_pen_preset = idx,
            InkKind::Highlighter => self.ui.last_hl_preset = idx,
        }
        self.tool = match kind {
            InkKind::Pen => ActiveTool::Pen,
            InkKind::Highlighter => ActiveTool::Highlighter,
        };
        self.selection.clear();
        self.pan_mode_toggled = false;
        self.temp_tool = None;
        self.revert_tool_after_drag = None;
        self.update_cursor_icon();
        self.request_redraw();
    }

    fn active_lasso_hit_mode(&self) -> LassoHitMode {
        if self.multi_lasso {
            self.multi_lasso_hit_mode
        } else {
            self.single_lasso_hit_mode
        }
    }

    fn set_active_lasso_hit_mode(&mut self, mode: LassoHitMode) {
        if self.multi_lasso {
            self.multi_lasso_hit_mode = mode;
        } else {
            self.single_lasso_hit_mode = mode;
        }
        let prefs = LassoPrefs {
            single_hit_mode: self.single_lasso_hit_mode,
            multi_hit_mode: self.multi_lasso_hit_mode,
        };
        let _ = save_lasso_prefs(&self.library_root, prefs);
        let prefix = if self.multi_lasso { "Multi-Lasso" } else { "Lasso" };
        self.set_toast(match mode {
            LassoHitMode::Full => format!("{prefix}: Full enclosure (skips arrows)"),
            LassoHitMode::Partial => format!("{prefix}: Partial touch"),
        });
    }

    fn is_lasso_subtracting(&self) -> bool {
        self.modifiers.alt_key() || (self.multi_lasso && self.multi_subtract_mode)
    }

    /// In Loop-First Multi-Lasso (Ahmni style), canvas drags always draw new loops
    /// unless the user explicitly enables Move/Handles (`✥`) or holds `Ctrl`.
    /// In Basic Select (`ActiveTool::Select`), handles are always enabled.
    fn multi_handles_enabled(&self) -> bool {
        self.tool == ActiveTool::Select
            || !self.multi_lasso
            || self.multi_move_mode
            || self.modifiers.control_key()
    }

    fn reset_multi_bar_state(&mut self) {
        self.multi_subtract_mode = false;
        self.multi_move_mode = false;
        self.active_bar_slider = None;
        self.bar_slider_angle_deg = 0.0;
        self.bar_slider_scale = 1.0;
    }

    fn commit_wheel_transform_if_any(&mut self) {
        let should_commit = self.wheel_transform_deadline.take().is_some()
            || self
                .transform
                .as_ref()
                .is_some_and(|s| s.handle == TransformHandle::Slider);
        if should_commit && let Some(session) = self.transform.take() {
            if session.commit(&mut self.doc) {
                self.selection.clear_step_history();
                self.selection.sync_with_doc(&self.doc);
            }
            self.bar_slider_angle_deg = 0.0;
            self.bar_slider_scale = 1.0;
            self.request_redraw();
        }
    }

    fn activate_lasso_variant(&mut self, multi: bool) {
        self.commit_wheel_transform_if_any();
        let switched_variant = self.tool == ActiveTool::Lasso && self.multi_lasso != multi;
        if switched_variant {
            // Switching Single Lasso (branch move) -> Multi-Lasso (label circling) starts clean.
            self.selection.clear();
            self.last_lasso_tap = None;
        }
        self.multi_lasso = multi;
        self.reset_multi_bar_state();
        self.select_tool(ActiveTool::Lasso);
    }

    fn select_tool(&mut self, tool: ActiveTool) {
        self.commit_wheel_transform_if_any();
        self.select_pending_move = None;
        let is_selection_tool = matches!(tool, ActiveTool::Select | ActiveTool::Lasso);
        if self.tool != tool && !is_selection_tool {
            self.selection.clear();
            self.last_lasso_tap = None;
            self.reset_multi_bar_state();
        } else if tool == ActiveTool::Select {
            // Keep existing selection when switching from Lasso -> Select, flattened into one unified box.
            if self.selection.is_multi() {
                let ids = self.selection.ids.clone();
                self.selection.set(ids, &self.doc);
            }
            self.last_lasso_tap = None;
            self.reset_multi_bar_state();
        }
        match tool {
            ActiveTool::Pen => {
                if self.active_preset().kind != InkKind::Pen {
                    self.ui.active_preset = self.ui.last_pen_preset;
                }
            }
            ActiveTool::Highlighter => {
                if self.active_preset().kind != InkKind::Highlighter {
                    self.ui.active_preset = self.ui.last_hl_preset;
                }
            }
            _ => {}
        }
        self.tool = tool;
        self.pan_mode_toggled = false;
        self.update_cursor_icon();
        self.request_redraw();
    }

    fn zoom_to_fit(&mut self) {
        let bounds = self.doc.bounds();
        if bounds.is_empty() {
            self.camera.reset();
            self.set_toast("Canvas is empty — reset to 100%");
        } else {
            self.camera.fit_bounds(bounds, 0.08);
            self.request_redraw();
        }
    }

    fn scale_width(&mut self, factor: f32) {
        match self.tool {
            ActiveTool::Pen | ActiveTool::Highlighter | ActiveTool::Shape => {
                let (lo, hi) = self.active_preset().width_range();
                let p = self.active_preset_mut();
                p.width_pt = (p.width_pt * factor).clamp(lo, hi);
                self.request_redraw();
            }
            ActiveTool::Eraser => {
                let (lo, hi) = ERASER_WIDTH_RANGE;
                self.eraser_width_pt = (self.eraser_width_pt * factor).clamp(lo, hi);
                self.request_redraw();
            }
            ActiveTool::Select | ActiveTool::Lasso => {}
        }
    }

    fn hovered_transform_handle(&self) -> Option<TransformHandle> {
        if !matches!(self.tool, ActiveTool::Select | ActiveTool::Lasso)
            || self.selection.is_empty()
            || self.is_pan_active()
            || self.is_zoom_drag_modifier_active()
            || (self.tool == ActiveTool::Lasso && self.is_lasso_subtracting())
            || !self.multi_handles_enabled()
            || self.pointer_over_ui
        {
            return None;
        }
        let cursor = self.cursor_pos?;
        // When Move/Handles is explicitly enabled in Multi-Lasso, allow dragging anywhere
        // inside the outer bounds too so thin scattered text nodes are easy to grab.
        let restrict_to_chunks =
            self.tool == ActiveTool::Lasso && self.multi_lasso && !self.multi_move_mode;
        hit_test_selection(
            &self.selection,
            restrict_to_chunks,
            &self.camera,
            self.scale_factor,
            cursor,
        )
    }

    /// Returns `(member_ids, is_grouped, world_bounds)` for the object/group under the cursor
    /// in Basic Select mode, cached by full `(cursor, camera, scale, doc_rev, tool, drag, over_ui)`.
    fn hovered_select_unit(&self) -> Option<(Vec<u64>, bool, Aabb)> {
        if self.tool != ActiveTool::Select
            || self.drag_action != DragAction::None
            || self.is_pan_active()
            || self.is_zoom_drag_modifier_active()
            || self.pointer_over_ui
        {
            return None;
        }
        let cursor = self.cursor_pos?;
        let key = HoverSelectKey {
            cursor_x: cursor.x.to_bits(),
            cursor_y: cursor.y.to_bits(),
            cam_x: self.camera.center.x.to_bits(),
            cam_y: self.camera.center.y.to_bits(),
            cam_zoom: self.camera.zoom.to_bits(),
            viewport_x: self.camera.viewport.x.to_bits(),
            viewport_y: self.camera.viewport.y.to_bits(),
            scale_factor: self.scale_factor.to_bits(),
            doc_instance_id: self.doc.instance_id(),
            doc_rev: self.doc.revision(),
            tool: self.tool,
            drag_action: self.drag_action,
            pointer_over_ui: self.pointer_over_ui,
        };
        {
            let cache = self.hover_select_cache.borrow();
            if cache.key == Some(key) {
                return cache.result.clone();
            }
        }

        let world = self.camera.screen_to_world(cursor);
        let hit_r = 10.0 * self.scale_factor / self.camera.zoom;
        let result = select_at_point(&self.doc, world, hit_r).map(|id| {
            let is_grouped = self.doc.outermost_group_of(id).is_some();
            let unit = self.doc.expand_ids_with_groups(vec![id]);
            let mut hb = Aabb::EMPTY;
            for &uid in &unit {
                if let Some(s) = self.doc.stroke(uid) {
                    hb.include(s.bounds.min);
                    hb.include(s.bounds.max);
                } else if let Some(img) = self.doc.image(uid) {
                    hb.include(img.bounds.min);
                    hb.include(img.bounds.max);
                }
            }
            (unit, is_grouped, hb)
        });
        let mut cache = self.hover_select_cache.borrow_mut();
        cache.key = Some(key);
        cache.result = result.clone();
        result
    }

    fn cached_selection_group_summary(&self) -> (crate::document::SelectionGroupInfo, Vec<bool>) {
        let doc_instance_id = self.doc.instance_id();
        let doc_rev = self.doc.revision();
        let ids_len = self.selection.ids.len();
        let chunks_hash = hash_selection_chunks(&self.selection);
        let chunk_count = self.selection.chunks.len();
        {
            let cache = self.selection_group_cache.borrow();
            if cache.valid
                && cache.doc_instance_id == doc_instance_id
                && cache.doc_rev == doc_rev
                && cache.ids_len == ids_len
                && cache.chunks_hash == chunks_hash
                && cache.chunk_count == chunk_count
            {
                return (cache.info, cache.chunk_is_single_group.clone());
            }
        }
        let info = self.doc.selection_group_info(&self.selection.ids);
        let chunk_flags: Vec<bool> = self
            .selection
            .chunks
            .iter()
            .map(|c| self.doc.selection_group_info(&c.ids).is_single_group)
            .collect();
        let mut cache = self.selection_group_cache.borrow_mut();
        cache.doc_instance_id = doc_instance_id;
        cache.doc_rev = doc_rev;
        cache.ids_len = ids_len;
        cache.chunks_hash = chunks_hash;
        cache.chunk_count = chunk_count;
        cache.valid = true;
        cache.info = info;
        cache.chunk_is_single_group = chunk_flags.clone();
        (info, chunk_flags)
    }

    /// True when our custom reticle replaces the OS cursor (pen, highlighter, eraser over canvas).
    fn reticle_hides_os_cursor(&self) -> bool {
        if self.view == AppView::Gallery || self.export_modal.is_some() {
            return false;
        }
        if self.ui.wheel_popup.is_some() {
            return false;
        }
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
        let hovered_select_object = hovered_handle.is_none()
            && self.tool == ActiveTool::Select
            && self.hovered_select_unit().is_some();
        let Some(window) = &self.window else { return };
        if self.view == AppView::Gallery || self.export_modal.is_some() {
            window.set_cursor(CursorIcon::Default);
            if self.cursor_hidden {
                window.set_cursor_visible(true);
                self.cursor_hidden = false;
            }
            return;
        }
        let handle_icon = |h: TransformHandle| match h {
            TransformHandle::Interior => CursorIcon::Move,
            TransformHandle::CornerNW | TransformHandle::CornerSE => CursorIcon::NwseResize,
            TransformHandle::CornerNE | TransformHandle::CornerSW => CursorIcon::NeswResize,
            TransformHandle::EdgeN | TransformHandle::EdgeS => CursorIcon::NsResize,
            TransformHandle::EdgeE | TransformHandle::EdgeW => CursorIcon::EwResize,
            TransformHandle::Rotate => CursorIcon::Grab,
            TransformHandle::Wheel | TransformHandle::Slider => CursorIcon::Default,
        };
        let icon = match self.drag_action {
            DragAction::Pan => CursorIcon::Grabbing,
            DragAction::Zoom { .. } => CursorIcon::NsResize,
            DragAction::SelectPending => CursorIcon::Move,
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
                } else if hovered_select_object {
                    CursorIcon::Move
                } else if self.tool == ActiveTool::Select {
                    CursorIcon::Default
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

    fn edge_resize_direction(&self, pos_px: DVec2) -> Option<ResizeDirection> {
        let window = self.window.as_ref()?;
        if window.fullscreen().is_some() || window.is_maximized() {
            return None;
        }
        let b = 6.0 * self.scale_factor.max(1.0);
        let w = self.camera.viewport.x;
        let h = self.camera.viewport.y;
        let left = pos_px.x <= b;
        let right = pos_px.x >= w - b;
        let top = pos_px.y <= b;
        let bottom = pos_px.y >= h - b;
        match (left, right, top, bottom) {
            (true, _, true, _) => Some(ResizeDirection::NorthWest),
            (_, true, true, _) => Some(ResizeDirection::NorthEast),
            (true, _, _, true) => Some(ResizeDirection::SouthWest),
            (_, true, _, true) => Some(ResizeDirection::SouthEast),
            (true, _, _, _) => Some(ResizeDirection::West),
            (_, true, _, _) => Some(ResizeDirection::East),
            (_, _, true, _) => Some(ResizeDirection::North),
            (_, _, _, true) => Some(ResizeDirection::South),
            _ => None,
        }
    }

    fn request_redraw(&self) {
        if self.deferred_frame_deadline.is_none()
            && self.can_draw()
            && let Some(window) = &self.window
        {
            window.request_redraw();
        }
    }

    fn can_draw(&self) -> bool {
        self.window.as_ref().is_some_and(|window| {
            frame_is_drawable(
                self.window_occluded,
                window.is_minimized().unwrap_or(false),
                self.window_size,
            )
        })
    }

    fn suspend_rendering(&mut self) {
        self.repaint_deadline = None;
        self.deferred_frame_deadline = None;
        self.reset_touchpad_gestures();
    }

    fn reset_touchpad_gestures(&mut self) {
        if let Some(raw_tp) = &mut self.raw_touchpad {
            raw_tp.reset();
        }
        if let Some(tp) = &mut self.touchpad {
            tp.reset();
        }
    }

    fn canvas_accepts_touchpad_gestures(&self) -> bool {
        self.view == AppView::Canvas && self.export_modal.is_none()
    }

    fn sync_touchpad_mode(&mut self) {
        let active = self.touchscreen_pad
            && self.window_focused
            && self.canvas_accepts_touchpad_gestures();
        if let Some(raw_tp) = &mut self.raw_touchpad {
            raw_tp.set_touchscreen_mode(active);
        }
    }

    fn begin_stroke(&mut self, cursor: DVec2) {
        let Some(kind) = self.active_ink_kind() else {
            return;
        };
        let world = self.camera.screen_to_world(cursor);
        let preset = *self.active_preset();
        let width = preset.width_pt as f64 * self.scale_factor / self.camera.zoom;
        let mut builder = StrokeBuilder::begin_with_dynamics(
            world,
            kind,
            preset.color,
            width,
            preset.smoothing as f64,
            1.0 / self.camera.zoom,
            self.natural_ink,
            self.last_pen_pressure,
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
        let preset = self.ui.presets[self.ui.last_pen_preset];
        let width = preset.width_pt as f64 * self.scale_factor / self.camera.zoom;
        let mut builder = ShapeBuilder::begin(
            self.shape_kind,
            world,
            InkKind::Pen,
            preset.color,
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
        self.commit_wheel_transform_if_any();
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
            ActiveTool::Select => {
                let shift = self.modifiers.shift_key();
                let hit_r = 10.0 * self.scale_factor / self.camera.zoom;

                // 1. Transform box handles (rotate, corners, edges) always take priority.
                if !self.selection.is_empty()
                    && let Some(handle) = hit_test_selection(
                        &self.selection,
                        false,
                        &self.camera,
                        self.scale_factor,
                        cursor,
                    )
                    && handle != TransformHandle::Interior
                    && let Some(session) = TransformSession::begin_with_mode(
                        &self.selection,
                        &self.doc,
                        handle,
                        world,
                        self.multi_rotate_mode,
                    )
                {
                    if let Some(t) = &mut self.temp_tool
                        && t.key == KeyCode::KeyV
                    {
                        t.used = true;
                    }
                    self.transform = Some(session);
                    self.drag_action = DragAction::Transform;
                    return;
                }

                // 2. Direct hit on a stroke, image, or group.
                if let Some(id) = select_at_point(&self.doc, world, hit_r) {
                    let unit = self.doc.expand_ids_with_groups(vec![id]);
                    let all_already_selected = !unit.is_empty()
                        && unit
                            .iter()
                            .all(|u| self.selection.ids.binary_search(u).is_ok());

                    if shift {
                        if all_already_selected {
                            self.selection.subtract(&unit, &self.doc);
                        } else {
                            self.selection.add(unit, &self.doc);
                        }
                        self.update_cursor_icon();
                        self.request_redraw();
                        return;
                    }

                    if !all_already_selected {
                        self.selection.set(unit.clone(), &self.doc);
                    }
                    self.select_pending_move = Some(SelectPendingMove {
                        start_px: cursor,
                        start_world: world,
                        clicked_unit: Some(unit),
                        was_already_selected: all_already_selected,
                    });
                    self.drag_action = DragAction::SelectPending;
                    self.update_cursor_icon();
                    self.request_redraw();
                    return;
                }

                // 3. Empty space inside the active selection box -> drag moves the whole selection.
                if !shift
                    && !self.selection.is_empty()
                    && hit_test_selection(
                        &self.selection,
                        false,
                        &self.camera,
                        self.scale_factor,
                        cursor,
                    ) == Some(TransformHandle::Interior)
                {
                    self.select_pending_move = Some(SelectPendingMove {
                        start_px: cursor,
                        start_world: world,
                        clicked_unit: None,
                        was_already_selected: true,
                    });
                    self.drag_action = DragAction::SelectPending;
                    self.update_cursor_icon();
                    return;
                }

                // 4. Empty canvas -> drag rectangular marquee box (or click to clear).
                self.lasso_drag = Some(LassoDrag::begin(LassoMode::Box, world));
                self.drag_action = DragAction::Lasso;
            }
            ActiveTool::Lasso => {
                let subtracting = self.is_lasso_subtracting();
                let shift = self.modifiers.shift_key();
                let ctrl = self.modifiers.control_key();
                let handles_enabled = self.multi_handles_enabled();

                // Double-tap a closed shape (border OR empty interior) -> select shape + all contents!
                if !subtracting
                    && !ctrl
                    && let Some((t_prev, pos_prev, prev_id_opt)) = self.last_lasso_tap
                    && t_prev.elapsed().as_millis() <= 400
                    && cursor.distance(pos_prev) <= 14.0 * self.scale_factor.max(1.0)
                {
                    let shape_id = prev_id_opt
                        .filter(|&id| self.doc.stroke(id).is_some_and(is_closed_shape_stroke))
                        .or_else(|| find_enclosing_closed_shape(&self.doc, world));
                    if let Some(shape_id) = shape_id
                        && let Some(contents) = select_closed_shape_contents(&self.doc, shape_id)
                    {
                        let contents = self.doc.expand_ids_with_groups(contents);
                        self.last_lasso_tap = None;
                        if self.multi_lasso || shift {
                            self.selection
                                .expand_chunk_for_container(shape_id, contents, &self.doc);
                        } else {
                            self.selection.set(contents, &self.doc);
                        }
                        if handles_enabled
                            && let Some(session) = TransformSession::begin_with_mode(
                                &self.selection,
                                &self.doc,
                                TransformHandle::Interior,
                                world,
                                self.multi_rotate_mode,
                            )
                        {
                            if let Some(t) = &mut self.temp_tool
                                && matches!(t.key, KeyCode::KeyA | KeyCode::KeyL)
                            {
                                t.used = true;
                            }
                            self.transform = Some(session);
                            self.drag_action = DragAction::Transform;
                        }
                        self.request_redraw();
                        return;
                    }
                }

                if !subtracting
                    && handles_enabled
                    && !self.selection.is_empty()
                    && let Some(handle) = hit_test_selection(
                        &self.selection,
                        self.multi_lasso && !self.multi_move_mode,
                        &self.camera,
                        self.scale_factor,
                        cursor,
                    )
                    && let Some(session) = TransformSession::begin_with_mode(
                        &self.selection,
                        &self.doc,
                        handle,
                        world,
                        self.multi_rotate_mode,
                    )
                {
                    if let Some(t) = &mut self.temp_tool
                        && matches!(t.key, KeyCode::KeyA | KeyCode::KeyL)
                    {
                        t.used = true;
                    }
                    self.transform = Some(session);
                    self.drag_action = DragAction::Transform;
                    return;
                }
                self.lasso_drag = Some(LassoDrag::begin(self.lasso_mode, world));
                self.drag_action = DragAction::Lasso;
            }
            ActiveTool::Eraser => {
                if let Some(t) = &mut self.temp_tool
                    && t.key == KeyCode::KeyE
                {
                    t.used = true;
                }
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
                    builder.push_with_pressure_dt(
                        world,
                        self.last_pen_pressure,
                        self.last_pen_dt_secs.take(),
                    );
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
            DragAction::SelectPending => {
                let deadzone = 4.0 * self.scale_factor.max(1.0);
                if let Some(pending) = &self.select_pending_move
                    && current.distance(pending.start_px) >= deadzone
                {
                    let start_world = pending.start_world;
                    self.select_pending_move = None;
                    if let Some(mut session) = TransformSession::begin_with_mode(
                        &self.selection,
                        &self.doc,
                        TransformHandle::Interior,
                        start_world,
                        self.multi_rotate_mode,
                    ) {
                        if let Some(t) = &mut self.temp_tool
                            && t.key == KeyCode::KeyV
                        {
                            t.used = true;
                        }
                        let world = self.camera.screen_to_world(current);
                        session.update_with_mods(
                            world,
                            self.modifiers.shift_key(),
                            self.modifiers.alt_key(),
                        );
                        self.transform = Some(session);
                        self.drag_action = DragAction::Transform;
                    } else {
                        self.drag_action = DragAction::None;
                    }
                }
            }
            DragAction::Transform => {
                let world = self.camera.screen_to_world(current);
                let shift = self.modifiers.shift_key();
                let alt = self.modifiers.alt_key();
                if let Some(session) = &mut self.transform {
                    session.update_with_mods(world, shift, alt);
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
                if !self.zoom_locked
                    && let Some(anchor) = self.drag_action.zoom_anchor()
                {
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
                    builder.push_with_pressure_dt(
                        self.camera.screen_to_world(pos),
                        self.last_pen_pressure,
                        self.last_pen_dt_secs.take(),
                    );
                } else {
                    self.last_pen_dt_secs = None;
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
            DragAction::SelectPending => {
                if let Some(pending) = self.select_pending_move.take()
                    && !cancelled
                    && pending.was_already_selected
                    && let Some(unit) = pending.clicked_unit
                    && unit.len() < self.selection.ids.len()
                {
                    // Short click on one specific item/group inside a larger selection narrows to it.
                    self.selection.set(unit, &self.doc);
                }
                self.drag_action = DragAction::None;
            }
            DragAction::Lasso => {
                if let Some(drag) = self.lasso_drag.take()
                    && !cancelled
                {
                    let shift = self.modifiers.shift_key();
                    let is_basic_select = self.tool == ActiveTool::Select;
                    let subtracting = !is_basic_select && self.is_lasso_subtracting();
                    let hit_mode = if is_basic_select {
                        LassoHitMode::Partial
                    } else {
                        self.active_lasso_hit_mode()
                    };
                    if drag.is_tap(&self.camera, self.scale_factor) {
                        if is_basic_select {
                            // Basic Select click on empty canvas clears selection unless Shift is held.
                            if !shift {
                                self.selection.clear();
                                self.reset_multi_bar_state();
                            }
                        } else {
                            let hit_r = 10.0 * self.scale_factor / self.camera.zoom;
                            let tap_px = self.camera.world_to_screen(drag.anchor_world());
                            if let Some(id) = select_at_point(&self.doc, drag.anchor_world(), hit_r)
                            {
                                let tapped = self.doc.expand_ids_with_groups(vec![id]);
                                if subtracting {
                                    self.selection.subtract(&tapped, &self.doc);
                                    self.last_lasso_tap = None;
                                } else if self.multi_lasso {
                                    self.selection.push_chunk(tapped, &self.doc);
                                    self.last_lasso_tap = Some((Instant::now(), tap_px, Some(id)));
                                } else if shift {
                                    self.selection.add(tapped, &self.doc);
                                    self.last_lasso_tap = Some((Instant::now(), tap_px, Some(id)));
                                } else {
                                    self.selection.set(tapped, &self.doc);
                                    self.last_lasso_tap = Some((Instant::now(), tap_px, Some(id)));
                                }
                            } else {
                                let enclosing =
                                    find_enclosing_closed_shape(&self.doc, drag.anchor_world());
                                self.last_lasso_tap = Some((Instant::now(), tap_px, enclosing));
                                // In Multi-Lasso (Ahmni style), never wipe circled chunks on a stray
                                // empty-canvas tap — require explicit Esc or the bar's × button.
                                if !shift && !subtracting && !self.multi_lasso {
                                    self.selection.clear();
                                    self.reset_multi_bar_state();
                                }
                            }
                        }
                    } else {
                        self.last_lasso_tap = None;
                        let raw_hits = match drag {
                            LassoDrag::Freeform(pts) => {
                                select_by_freeform_mode(&self.doc, &pts, hit_mode)
                            }
                            LassoDrag::Box { start, current } => select_by_box_mode(
                                &self.doc,
                                Aabb::from_corners(start, current),
                                hit_mode,
                            ),
                        };
                        let hits = match hit_mode {
                            LassoHitMode::Partial => self.doc.expand_ids_with_groups(raw_hits),
                            LassoHitMode::Full => self.doc.filter_ids_for_full_groups(raw_hits),
                        };
                        if subtracting {
                            self.selection.subtract(&hits, &self.doc);
                        } else if !is_basic_select && self.multi_lasso {
                            self.selection.push_chunk(hits, &self.doc);
                        } else if shift {
                            self.selection.add(hits, &self.doc);
                        } else {
                            self.selection.set(hits, &self.doc);
                        }
                    }
                    if self.selection.is_empty() {
                        self.reset_multi_bar_state();
                    }
                }
                self.drag_action = DragAction::None;
            }
            DragAction::Transform => {
                if let Some(session) = self.transform.take()
                    && !cancelled
                {
                    if session.commit(&mut self.doc) {
                        self.selection.clear_step_history();
                        self.selection.sync_with_doc(&self.doc);
                        self.last_lasso_tap = None;
                    }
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
        if let Some(prev) = self.revert_tool_after_drag.take() {
            self.select_tool(prev);
        }
    }

    fn is_busy_editing(&self) -> bool {
        self.builder.is_some()
            || self.shape_builder.is_some()
            || self.lasso_drag.is_some()
            || self.select_pending_move.is_some()
            || (self.transform.is_some()
                && self.wheel_transform_deadline.is_none()
                && self
                    .transform
                    .as_ref()
                    .is_some_and(|s| s.handle != TransformHandle::Slider))
            || self.eraser.is_some()
    }

    fn undo(&mut self) {
        self.undo_checked();
    }

    fn undo_checked(&mut self) -> bool {
        self.commit_wheel_transform_if_any();
        if self.is_busy_editing() {
            return false;
        }
        if self.tool == ActiveTool::Lasso && self.selection.can_undo_step() {
            if self.selection.undo_step(&self.doc) {
                self.update_cursor_icon();
                self.request_redraw();
                return true;
            }
            return false;
        }
        if self.doc.undo() {
            self.selection.clear_step_history();
            self.selection.normalize_groups(&self.doc);
            self.request_redraw();
            return true;
        }
        false
    }

    fn redo(&mut self) {
        self.redo_checked();
    }

    fn redo_checked(&mut self) -> bool {
        self.commit_wheel_transform_if_any();
        if self.is_busy_editing() {
            return false;
        }
        if self.tool == ActiveTool::Lasso && self.selection.can_redo_step() {
            if self.selection.redo_step(&self.doc) {
                self.update_cursor_icon();
                self.request_redraw();
                return true;
            }
            return false;
        }
        if self.doc.redo() {
            self.selection.clear_step_history();
            self.selection.normalize_groups(&self.doc);
            self.request_redraw();
            return true;
        }
        false
    }

    fn recolor_selected(&mut self, color: [u8; 4]) {
        self.commit_wheel_transform_if_any();
        if !self.selection.is_empty() && recolor_selection(&mut self.doc, &self.selection.ids, color)
        {
            self.selection.clear_step_history();
            self.request_redraw();
        }
    }

    fn duplicate_selected(&mut self) {
        self.commit_wheel_transform_if_any();
        if self.selection.is_empty() || self.is_busy_editing() {
            return;
        }
        let offset = DVec2::splat(24.0 * self.scale_factor / self.camera.zoom);
        let new_chunks = duplicate_selection_chunks(&mut self.doc, &self.selection, offset);
        if !new_chunks.is_empty() {
            self.selection.set_chunks(new_chunks, &self.doc);
            self.request_redraw();
        }
    }

    fn delete_selected(&mut self) {
        self.commit_wheel_transform_if_any();
        if self.selection.is_empty() || self.is_busy_editing() {
            return;
        }
        if delete_selection(&mut self.doc, &self.selection.ids) {
            self.selection.clear();
            self.last_lasso_tap = None;
            self.update_cursor_icon();
            self.request_redraw();
        }
    }

    fn group_selected(&mut self) {
        self.commit_wheel_transform_if_any();
        if self.is_busy_editing() || self.selection.is_empty() {
            return;
        }
        match self.doc.commit_group(&self.selection.ids) {
            Ok(gid) => {
                let members = self.doc.group_members(gid).to_vec();
                let count = members.len();
                self.selection.set(members, &self.doc);
                self.multi_subtract_mode = false;
                self.set_toast(format!("Grouped {count} items (Ctrl+F to ungroup)"));
                self.update_cursor_icon();
                self.request_redraw();
            }
            Err(reason) => {
                self.set_toast(reason);
            }
        }
    }

    fn ungroup_selected(&mut self) {
        self.commit_wheel_transform_if_any();
        if self.is_busy_editing() || self.selection.is_empty() {
            return;
        }
        let dissolved = self.doc.commit_ungroup(&self.selection.ids);
        if dissolved == 0 {
            self.set_toast("Selection is not grouped");
            return;
        }
        if self.tool == ActiveTool::Lasso && self.multi_lasso {
            // In Multi-Lasso, split newly independent child groups/items into separate chunks
            // (when count is sensible) so Local Rotate immediately acts on each child independently.
            let mut seen_groups = HashSet::new();
            let mut chunks: Vec<Vec<u64>> = Vec::new();
            for &id in &self.selection.ids {
                if let Some(gid) = self.doc.outermost_group_of(id) {
                    if seen_groups.insert(gid) {
                        chunks.push(self.doc.group_members(gid).to_vec());
                    }
                } else {
                    chunks.push(vec![id]);
                }
            }
            if chunks.len() >= 2 && chunks.len() <= 32 {
                self.selection.set_chunks(chunks, &self.doc);
            } else {
                self.selection.clear_step_history();
                self.selection.sync_with_doc(&self.doc);
            }
        } else {
            self.selection.clear_step_history();
            self.selection.sync_with_doc(&self.doc);
        }
        let remaining = self.doc.selection_group_info(&self.selection.ids);
        if remaining.can_ungroup {
            self.set_toast("Ungrouped (nested groups remain · Ctrl+F again)");
        } else if dissolved == 1 {
            self.set_toast("Ungrouped");
        } else {
            self.set_toast(format!("Ungrouped {dissolved} groups"));
        }
        self.request_redraw();
    }

    fn apply_ui_action(&mut self, action: UiAction) {
        match action {
            UiAction::SetMaxFps(limit) => {
                self.max_fps = limit;
                if let Err(err) = save_max_fps(&self.library_root, limit) {
                    self.set_toast(format!("Could not save Max FPS: {err}"));
                }
                self.request_redraw();
            }
            UiAction::SetPaletteCollapsed(c) => {
                self.ui.palette_collapsed = c;
                self.request_redraw();
            }
            UiAction::ToggleToolsExpanded => {
                self.ui.tools_expanded = !self.ui.tools_expanded;
                self.request_redraw();
            }
            UiAction::ToggleColorsExpanded => {
                self.ui.colors_expanded = !self.ui.colors_expanded;
                if !self.ui.colors_expanded {
                    self.ui.color_picker_open = false;
                }
                self.request_redraw();
            }
            UiAction::ToggleFullscreen => {
                if let Some(window) = &self.window {
                    let next = if window.fullscreen().is_some() {
                        None
                    } else {
                        Some(winit::window::Fullscreen::Borderless(None))
                    };
                    window.set_fullscreen(next);
                    self.request_redraw();
                }
            }
            UiAction::WindowDrag => {
                if let Some(window) = &self.window {
                    let _ = window.drag_window();
                }
            }
            UiAction::WindowMinimize => {
                if let Some(window) = &self.window {
                    window.set_minimized(true);
                }
            }
            UiAction::WindowToggleMaximize => {
                if let Some(window) = &self.window {
                    window.set_maximized(!window.is_maximized());
                }
            }
            UiAction::WindowClose => {
                if let Err(err) = self.flush_if_dirty_or_in_flight() {
                    self.set_toast(format!("Save failed — close cancelled: {err}"));
                } else {
                    self.should_close = true;
                }
                self.request_redraw();
            }
            UiAction::StartRenameTitle => {
                if let Some(path) = &self.active_canvas_path {
                    let cur = path
                        .file_stem()
                        .and_then(|s| s.to_str())
                        .unwrap_or("Untitled")
                        .to_owned();
                    self.ui.renaming_title = Some(cur);
                    self.request_redraw();
                }
            }
            UiAction::CancelRenameTitle => {
                self.ui.renaming_title = None;
                self.request_redraw();
            }
            UiAction::CommitRenameTitle => {
                if let Some(raw_name) = self.ui.renaming_title.take() {
                    let clean = sanitize_name(&raw_name);
                    if !clean.is_empty()
                        && let Some(old_path) = self.active_canvas_path.clone()
                    {
                        if let Err(err) = self.flush_if_dirty_or_in_flight() {
                            self.set_toast(format!("Save failed — rename cancelled: {err}"));
                        } else {
                            match rename_canvas(&old_path, &clean) {
                                Ok(new_path) => {
                                    self.active_canvas_path = Some(new_path);
                                    self.gallery.invalidate_thumb(&old_path);
                                    self.gallery.refresh();
                                    self.persist_library_state();
                                    self.update_window_title();
                                }
                                Err(err) => self.set_toast(err),
                            }
                        }
                    }
                    self.request_redraw();
                }
            }
            UiAction::SelectPaletteSlot(slot) => {
                if slot < self.ui.palette_colors.len() {
                    self.ui.active_palette_slot = Some(slot);
                    let rgb = self.ui.palette_colors[slot];
                    if self.tool == ActiveTool::Shape {
                        let idx = self.ui.last_pen_preset;
                        self.ui.presets[idx].set_rgb(rgb);
                    } else {
                        self.active_preset_mut().set_rgb(rgb);
                    }
                    self.request_redraw();
                }
            }
            UiAction::EditPaletteSlot(slot) => {
                if slot < self.ui.palette_colors.len() {
                    let same_slot = self.ui.active_palette_slot == Some(slot);
                    self.ui.active_palette_slot = Some(slot);
                    let rgb = self.ui.palette_colors[slot];
                    if self.tool == ActiveTool::Shape {
                        let idx = self.ui.last_pen_preset;
                        self.ui.presets[idx].set_rgb(rgb);
                    } else {
                        self.active_preset_mut().set_rgb(rgb);
                    }
                    if same_slot && self.ui.color_picker_open {
                        self.ui.color_picker_open = false;
                    } else {
                        self.ui.color_picker_open = true;
                        self.ui.color_picker_anchor = ColorPickerAnchor::CompactPalette;
                    }
                    self.request_redraw();
                }
            }
            UiAction::ResetPaletteSlot => {
                if let Some(slot) = self.ui.active_palette_slot {
                    let defaults = crate::ui::default_palette_colors();
                    if slot < defaults.len() {
                        let rgb = defaults[slot];
                        self.ui.palette_colors[slot] = rgb;
                        if self.tool == ActiveTool::Shape {
                            let idx = self.ui.last_pen_preset;
                            self.ui.presets[idx].set_rgb(rgb);
                        } else {
                            self.active_preset_mut().set_rgb(rgb);
                        }
                        crate::ui::save_palette_colors(
                            &self.library_root,
                            &self.ui.palette_colors,
                        );
                        self.request_redraw();
                    }
                }
            }
            UiAction::SelectTool(tool) => self.select_tool(tool),
            UiAction::SelectShape(kind) => {
                self.shape_kind = kind;
                self.select_tool(ActiveTool::Shape);
            }
            UiAction::SelectPreset(idx) => {
                self.select_preset(idx);
                self.ui.wheel_popup = None;
            }
            UiAction::TogglePresetKind(idx) => {
                if let Some(p) = self.ui.presets.get_mut(idx) {
                    p.kind = match p.kind {
                        InkKind::Pen => {
                            p.width_pt = p.width_pt.max(12.0).clamp(HIGHLIGHTER_WIDTH_RANGE.0, HIGHLIGHTER_WIDTH_RANGE.1);
                            InkKind::Highlighter
                        }
                        InkKind::Highlighter => {
                            p.width_pt = p.width_pt.min(8.0).clamp(PEN_WIDTH_RANGE.0, PEN_WIDTH_RANGE.1);
                            InkKind::Pen
                        }
                    };
                    self.select_preset(idx);
                }
            }
            UiAction::TogglePan => {
                self.pan_mode_toggled = !self.pan_mode_toggled;
                self.update_cursor_icon();
                self.request_redraw();
            }
            UiAction::ToggleLassoMode => {
                self.lasso_mode = match self.lasso_mode {
                    LassoMode::Freeform => LassoMode::Box,
                    LassoMode::Box => LassoMode::Freeform,
                };
                self.request_redraw();
            }
            UiAction::SetLassoMode(m) => {
                self.lasso_mode = m;
                self.request_redraw();
            }
            UiAction::SelectSingleLasso => {
                self.temp_tool = None;
                self.activate_lasso_variant(false);
            }
            UiAction::SelectMultiLasso => {
                self.temp_tool = None;
                self.activate_lasso_variant(true);
                let hit = match self.active_lasso_hit_mode() {
                    LassoHitMode::Full => "Full",
                    LassoHitMode::Partial => "Partial",
                };
                self.set_toast(format!(
                    "Multi-Lasso ({hit} · {} in-place)",
                    self.multi_rotate_mode.label()
                ));
            }
            UiAction::ToggleMultiLasso => {
                let next = !self.multi_lasso;
                self.activate_lasso_variant(next);
                self.set_toast(if self.multi_lasso {
                    "Multi-Lasso ON (Full · Local in-place)"
                } else {
                    "Single Lasso"
                });
            }
            UiAction::SetLassoHitMode(mode) => {
                self.set_active_lasso_hit_mode(mode);
            }
            UiAction::ToggleLassoHitMode => {
                let next = match self.active_lasso_hit_mode() {
                    LassoHitMode::Partial => LassoHitMode::Full,
                    LassoHitMode::Full => LassoHitMode::Partial,
                };
                self.set_active_lasso_hit_mode(next);
            }
            UiAction::ToggleMultiRotateMode => {
                self.commit_wheel_transform_if_any();
                self.multi_rotate_mode = self.multi_rotate_mode.next();
                self.set_toast(match self.multi_rotate_mode {
                    MultiRotateMode::Local => "Multi-Lasso: Local (rotate/scale each node in place)",
                    MultiRotateMode::Orbit => "Multi-Lasso: Orbit (move around hub, keep text upright)",
                    MultiRotateMode::Rigid => "Multi-Lasso: Rigid (locked group)",
                });
            }
            UiAction::ToggleEraserMode => {
                self.eraser_mode = match self.eraser_mode {
                    EraserMode::Stroke => EraserMode::Slice,
                    EraserMode::Slice => EraserMode::Stroke,
                };
                self.request_redraw();
            }
            UiAction::SetEraserMode(m) => {
                self.eraser_mode = m;
                self.request_redraw();
            }
            UiAction::ToggleGrid => {
                self.grid_enabled = !self.grid_enabled;
                self.request_redraw();
            }
            UiAction::ToggleZoomLock => {
                self.zoom_locked = !self.zoom_locked;
                self.set_toast(if self.zoom_locked {
                    "Zoom locked"
                } else {
                    "Zoom unlocked"
                });
            }
            UiAction::ToggleTouchscreenPad => {
                self.touchscreen_pad = !self.touchscreen_pad;
                let _ = save_touchscreen_pad(&self.library_root, self.touchscreen_pad);
                self.sync_touchpad_mode();
                self.set_toast(if self.touchscreen_pad {
                    "Touchscreen Pad ON — 1-finger pan · 2-finger tap Undo · 3-finger tap Redo (T)"
                } else {
                    "Touchscreen Pad OFF — standard touchpad"
                });
                self.request_redraw();
            }
            UiAction::CycleCanvasBg => {
                self.canvas_bg = self.canvas_bg.next();
                self.set_toast(self.canvas_bg.label());
            }
            UiAction::SetZoomPercent(pct) => {
                let target_zoom = (pct / 100.0).clamp(crate::camera::MIN_ZOOM, crate::camera::MAX_ZOOM);
                let factor = target_zoom / self.camera.zoom;
                let anchor = self.camera.viewport * 0.5;
                self.camera.zoom_at(anchor, factor);
                self.request_redraw();
            }
            UiAction::ToggleColorPicker(anchor) => {
                if self.ui.color_picker_open && self.ui.color_picker_anchor == anchor {
                    self.ui.color_picker_open = false;
                } else {
                    self.ui.color_picker_open = true;
                    self.ui.color_picker_anchor = anchor;
                }
                self.request_redraw();
            }
            UiAction::CloseColorPicker => {
                self.ui.color_picker_open = false;
                self.request_redraw();
            }
            UiAction::SetColorRgb(rgb) => {
                if self.tool == ActiveTool::Shape {
                    let idx = self.ui.last_pen_preset;
                    self.ui.presets[idx].set_rgb(rgb);
                } else {
                    self.active_preset_mut().set_rgb(rgb);
                }
                // Live-update the active customizable palette box & persist to disk!
                if let Some(slot) = self.ui.active_palette_slot
                    && slot < self.ui.palette_colors.len()
                {
                    self.ui.palette_colors[slot] = rgb;
                    crate::ui::save_palette_colors(&self.library_root, &self.ui.palette_colors);
                }
                self.request_redraw();
            }
            UiAction::SetWidthPt(w) => {
                match self.tool {
                    ActiveTool::Eraser => {
                        self.eraser_width_pt = w.clamp(ERASER_WIDTH_RANGE.0, ERASER_WIDTH_RANGE.1);
                    }
                    ActiveTool::Shape => {
                        let idx = self.ui.last_pen_preset;
                        let (lo, hi) = PEN_WIDTH_RANGE;
                        self.ui.presets[idx].width_pt = w.clamp(lo, hi);
                    }
                    _ => {
                        let (lo, hi) = self.active_preset().width_range();
                        self.active_preset_mut().width_pt = w.clamp(lo, hi);
                    }
                }
                self.request_redraw();
            }
            UiAction::ScaleActiveWidth(factor) => self.scale_width(factor),
            UiAction::SetActiveSmoothing(s) => {
                self.active_preset_mut().smoothing = s.clamp(0.0, 1.0);
                self.request_redraw();
            }
            UiAction::SetActiveOpacity(pct) => {
                self.active_preset_mut().set_opacity_percent(pct);
                self.request_redraw();
            }
            UiAction::ZoomToFit => self.zoom_to_fit(),
            UiAction::Undo => self.undo(),
            UiAction::Redo => self.redo(),
            UiAction::OpenGallery => self.enter_gallery(),
            UiAction::OpenExportModal => self.open_export_modal(),
        }
    }

    // ─────────────────────────────────────────────────────────────────────────
    // M5: Persistence, Background Auto-Save, Gallery & PNG Export
    // ─────────────────────────────────────────────────────────────────────────

    fn update_window_title(&self) {
        let Some(window) = &self.window else { return };
        let title = if self.view == AppView::Gallery {
            "Etch — Gallery".to_owned()
        } else if let Some(path) = &self.active_canvas_path {
            let name = path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("Untitled");
            let folder = path
                .parent()
                .and_then(|p| p.file_name())
                .and_then(|n| n.to_str());
            match folder {
                Some(f) => format!("{name} ({f}) — Etch"),
                None => format!("{name} — Etch"),
            }
        } else {
            "Etch".to_owned()
        };
        window.set_title(&title);
    }

    fn current_save_marker(&self) -> SaveMarker {
        SaveMarker {
            doc_rev: self.doc.revision(),
            camera_center: self.camera.center,
            camera_zoom: self.camera.zoom,
            canvas_bg: self.canvas_bg,
            grid_enabled: self.grid_enabled,
        }
    }

    fn sync_saved_markers(&mut self) {
        let marker = self.current_save_marker();
        self.save_tracker.reset_confirmed(marker);
    }

    fn is_any_dirty(&self) -> bool {
        self.save_tracker
            .is_any_dirty(self.active_canvas_path.is_some(), self.current_save_marker())
    }

    fn process_save_outcomes(&mut self) {
        let now = Instant::now();
        let active_path = self.active_canvas_path.clone();
        for outcome in self.autosave.poll_results() {
            let effect = self
                .save_tracker
                .on_outcome(&outcome, active_path.as_deref(), now);
            if effect.invalidate_thumb {
                self.gallery.invalidate_thumb(&outcome.path);
            }
            if let Some(msg) = effect.toast {
                self.set_toast(msg);
            }
        }
    }

    /// Checks for document edits and dispatches debounced non-blocking background auto-saves.
    /// Camera-only pans do not trigger full `.etch` rewrites; view state is flushed on explicit
    /// `Ctrl+S`, canvas switch, Gallery entry, or app close.
    fn tick_autosave(&mut self) -> Option<Instant> {
        self.process_save_outcomes();

        let now = Instant::now();
        let marker = self.current_save_marker();
        let busy = self.is_busy_editing();
        match self
            .save_tracker
            .plan_autosave(self.active_canvas_path.as_deref(), marker, busy, now)
        {
            AutosavePlan::Idle => None,
            AutosavePlan::WaitUntil(deadline) => Some(deadline),
            AutosavePlan::SaveNow => {
                self.flush_save_now(false, false);
                None
            }
        }
    }

    /// Immediately snapshots and enqueues a save to the background worker.
    /// Does NOT advance confirmed saved markers until `SaveCompleted` confirms `Ok(())`.
    /// If `blocking` is true, waits until the atomic rename + `sync_all` finishes on disk
    /// and processes the resulting `SaveOutcome` immediately.
    fn flush_save_now(&mut self, blocking: bool, manual: bool) {
        self.commit_wheel_transform_if_any();
        let Some(path) = self.active_canvas_path.clone() else {
            if blocking && self.save_tracker.has_in_flight() {
                self.autosave.flush_blocking();
                self.process_save_outcomes();
            }
            return;
        };
        let marker = self.current_save_marker();
        let snapshot = EtchSnapshot::capture(
            &self.doc,
            &self.camera,
            self.canvas_bg,
            self.grid_enabled,
            self.active_created_secs,
        );
        let generation = self
            .save_tracker
            .record_enqueue(path.clone(), marker, manual);
        self.autosave.enqueue(path, snapshot, generation);
        if blocking {
            self.autosave.flush_blocking();
            self.process_save_outcomes();
        }
    }

    /// Flushes any dirty document/view state and waits for all in-flight background saves
    /// to complete before switching canvases, entering Gallery, renaming, or closing.
    ///
    /// Re-checks dirty state after waiting on an in-flight save so a reverted view state
    /// (e.g. A -> B -> Ctrl+S -> A -> close while B is still in flight) is flushed cleanly
    /// instead of leaving B on disk. Returns `Err` if the save fails and unsaved changes remain.
    fn flush_if_dirty_or_in_flight(&mut self) -> Result<(), String> {
        self.commit_wheel_transform_if_any();
        for _ in 0..2 {
            let current = self.current_save_marker();
            match self
                .save_tracker
                .plan_blocking_flush(self.active_canvas_path.as_deref(), current)
            {
                FlushAction::Done => return Ok(()),
                FlushAction::WaitInFlight => {
                    self.autosave.flush_blocking();
                    self.process_save_outcomes();
                }
                FlushAction::EnqueueAndWait => {
                    self.flush_save_now(true, false);
                }
            }
            if let Some(err) = self.save_tracker.last_error().map(str::to_owned) {
                if self.is_any_dirty() {
                    return Err(err);
                }
                return Ok(());
            }
        }
        if self.is_any_dirty() {
            Err(self
                .save_tracker
                .last_error()
                .unwrap_or("Unsaved changes could not be flushed")
                .to_owned())
        } else {
            Ok(())
        }
    }

    fn persist_library_state(&self) {
        let state = LibraryState {
            last_canvas: self.active_canvas_path.clone(),
            last_folder: self.gallery.selected_folder.clone(),
        };
        save_library_state(&self.library_root, &state);
    }

    fn open_canvas_from_path(&mut self, path: &Path) -> Result<(), String> {
        if self.active_canvas_path.as_deref() == Some(path) && self.view == AppView::Gallery {
            self.view = AppView::Canvas;
            self.update_window_title();
            self.update_cursor_icon();
            self.request_redraw();
            return Ok(());
        }

        self.flush_if_dirty_or_in_flight()
            .map_err(|err| format!("Save failed — cannot switch canvas: {err}"))?;

        let loaded = load_etch(path)?;
        self.end_primary_action(None, true);
        self.selection.clear();
        self.ui.wheel_popup = None;
        self.ui.color_picker_open = false;
        self.export_modal = None;

        self.doc = loaded.doc;
        self.telemetry_sample = TelemetrySample::default();
        self.camera.center = loaded.meta.camera_center;
        self.camera.zoom = loaded
            .meta
            .camera_zoom
            .clamp(crate::camera::MIN_ZOOM, crate::camera::MAX_ZOOM);
        self.canvas_bg = loaded.meta.canvas_bg;
        self.grid_enabled = loaded.meta.grid_enabled;
        self.active_created_secs = loaded.meta.created_secs;
        self.active_canvas_path = Some(path.to_path_buf());
        if let Some(parent) = path.parent() {
            self.gallery.selected_folder = Some(parent.to_path_buf());
        }
        if let Some(renderer) = &mut self.renderer {
            renderer.reset_document();
        }
        self.sync_saved_markers();
        if loaded.recovered_from_backup {
            self.set_toast("Recovered canvas from backup");
        }
        self.view = AppView::Canvas;
        self.persist_library_state();
        self.update_window_title();
        self.update_cursor_icon();
        self.sync_touchpad_mode();
        self.request_redraw();
        Ok(())
    }

    fn refresh_gallery_async(&mut self) {
        let proxy = self.pen_proxy.clone();
        self.gallery.refresh_async(move || {
            let _ = proxy.send_event(AppEvent::GalleryScanCompleted);
        });
    }

    fn enter_gallery(&mut self) {
        self.commit_wheel_transform_if_any();
        self.end_primary_action(None, true);
        self.ui.wheel_popup = None;
        self.ui.color_picker_open = false;
        self.export_modal = None;
        let _ = self.flush_if_dirty_or_in_flight();
        self.refresh_gallery_async();
        self.view = AppView::Gallery;
        self.update_window_title();
        self.update_cursor_icon();
        self.sync_touchpad_mode();
        self.request_redraw();
    }

    fn open_export_modal(&mut self) {
        self.commit_wheel_transform_if_any();
        self.reset_touchpad_gestures();
        let default_scope = if self.selection.is_empty() {
            ExportScope::FullCanvas
        } else {
            ExportScope::Selection
        };
        let base_name = self
            .active_canvas_path
            .as_ref()
            .and_then(|p| p.file_stem())
            .and_then(|s| s.to_str())
            .unwrap_or("etch_canvas");
        let filename = match default_scope {
            ExportScope::FullCanvas => format!("{base_name}.png"),
            ExportScope::Selection => format!("{base_name}_selection.png"),
        };
        self.export_modal = Some(ExportModalState {
            scope: default_scope,
            scale: 2.0,
            include_grid: false,
            filename,
        });
        self.update_cursor_icon();
        self.request_redraw();
    }

    fn close_export_modal(&mut self) {
        // Discard any touchpad input that arrived while the dialog was open.
        self.reset_touchpad_gestures();
        self.export_modal = None;
        self.update_cursor_icon();
    }

    fn exports_dir(&self) -> PathBuf {
        self.library_root.join("Exports")
    }

    fn execute_export_png(
        &mut self,
        dest_path: &Path,
        scope: ExportScope,
        scale: f64,
        include_grid: bool,
    ) {
        let (bounds, only_ids) = match scope {
            ExportScope::FullCanvas => (self.doc.bounds(), None),
            ExportScope::Selection => {
                if self.selection.is_empty() {
                    self.set_toast("No active selection to export");
                    return;
                }
                let set: HashSet<u64> = self.selection.ids.iter().copied().collect();
                (self.selection.bounds, Some(set))
            }
        };
        let Some(renderer) = &mut self.renderer else {
            return;
        };
        match renderer.export_canvas_png(
            dest_path,
            &mut self.doc,
            bounds,
            self.canvas_bg.rgb(),
            include_grid,
            scale,
            only_ids.as_ref(),
        ) {
            Ok((w, h)) => {
                let name = dest_path
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or("export.png");
                self.set_toast(format!("Exported {name} ({w}×{h} px)"));
            }
            Err(err) => {
                self.set_toast(format!("Export failed: {err}"));
            }
        }
    }

    fn export_selection_quick_png(&mut self) {
        if self.selection.is_empty() {
            return;
        }
        let base = self
            .active_canvas_path
            .as_ref()
            .and_then(|p| p.file_stem())
            .and_then(|s| s.to_str())
            .unwrap_or("canvas");
        let dest = self
            .exports_dir()
            .join(format!("{}_sel_{}.png", sanitize_name(base), unix_now_secs()));
        self.pending_export_request = Some((dest, ExportScope::Selection, 2.0, false));
        self.request_redraw();
    }

    fn handle_gallery_action(&mut self, action: GalleryAction) {
        if matches!(
            action,
            GalleryAction::RenameFolder(..)
                | GalleryAction::DeleteFolder(..)
                | GalleryAction::RenameCanvas(..)
                | GalleryAction::MoveCanvas(..)
                | GalleryAction::DeleteCanvas(..)
        ) && self.save_tracker.has_in_flight()
        {
            self.autosave.flush_blocking();
            self.process_save_outcomes();
        }
        match action {
            GalleryAction::SelectFolder(folder) => {
                self.gallery.selected_folder = Some(folder);
                self.refresh_gallery_async();
                self.persist_library_state();
            }
            GalleryAction::CreateFolder(name) => match create_folder(&self.library_root, &name) {
                Ok(path) => {
                    self.gallery.selected_folder = Some(path);
                    self.refresh_gallery_async();
                    self.persist_library_state();
                }
                Err(err) => self.set_toast(err),
            },
            GalleryAction::RenameFolder(old, new_name) => match rename_folder(&old, &new_name) {
                Ok(new_path) => {
                    if self.gallery.selected_folder.as_deref() == Some(old.as_path()) {
                        self.gallery.selected_folder = Some(new_path.clone());
                    }
                    if let Some(active) = &self.active_canvas_path
                        && let Ok(rel) = active.strip_prefix(&old)
                    {
                        self.active_canvas_path = Some(new_path.join(rel));
                    }
                    self.refresh_gallery_async();
                    self.persist_library_state();
                }
                Err(err) => self.set_toast(err),
            },
            GalleryAction::DeleteFolder(path) => match delete_folder(&path) {
                Ok(()) => {
                    if let Some(active) = &self.active_canvas_path
                        && active.starts_with(&path)
                    {
                        self.active_canvas_path = None;
                    }
                    self.refresh_gallery_async();
                    self.persist_library_state();
                }
                Err(err) => self.set_toast(err),
            },
            GalleryAction::OpenCanvas(path) => {
                if let Err(err) = self.open_canvas_from_path(&path) {
                    self.set_toast(err);
                }
            }
            GalleryAction::CreateCanvas(folder) => {
                if let Err(err) = self.flush_if_dirty_or_in_flight() {
                    self.set_toast(format!("Save failed — cannot create new canvas: {err}"));
                } else {
                    match create_new_canvas(&folder, "Untitled", self.canvas_bg) {
                        Ok(path) => {
                            if let Err(err) = self.open_canvas_from_path(&path) {
                                self.set_toast(err);
                            }
                        }
                        Err(err) => self.set_toast(err),
                    }
                }
            }
            GalleryAction::RenameCanvas(old, new_name) => match rename_canvas(&old, &new_name) {
                Ok(new_path) => {
                    if self.active_canvas_path.as_deref() == Some(old.as_path()) {
                        self.active_canvas_path = Some(new_path);
                    }
                    self.gallery.invalidate_thumb(&old);
                    self.refresh_gallery_async();
                    self.persist_library_state();
                }
                Err(err) => self.set_toast(err),
            },
            GalleryAction::DuplicateCanvas(path) => match duplicate_canvas(&path) {
                Ok(_) => self.refresh_gallery_async(),
                Err(err) => self.set_toast(err),
            },
            GalleryAction::MoveCanvas(old, dest_folder) => match move_canvas(&old, &dest_folder) {
                Ok(new_path) => {
                    if self.active_canvas_path.as_deref() == Some(old.as_path()) {
                        self.active_canvas_path = Some(new_path);
                    }
                    self.gallery.invalidate_thumb(&old);
                    self.refresh_gallery_async();
                    self.persist_library_state();
                }
                Err(err) => self.set_toast(err),
            },
            GalleryAction::DeleteCanvas(path) => match delete_canvas(&path) {
                Ok(()) => {
                    if self.active_canvas_path.as_deref() == Some(path.as_path()) {
                        self.active_canvas_path = None;
                    }
                    self.gallery.invalidate_thumb(&path);
                    self.refresh_gallery_async();
                    self.persist_library_state();
                }
                Err(err) => self.set_toast(err),
            },
            GalleryAction::ExportCanvasPng(path) => {
                match load_etch(&path) {
                    Ok(mut loaded) => {
                        let stem = path
                            .file_stem()
                            .and_then(|s| s.to_str())
                            .unwrap_or("canvas");
                        let dest = self.exports_dir().join(format!("{}.png", sanitize_name(stem)));
                        if let Some(renderer) = &mut self.renderer {
                            let bounds = loaded.doc.bounds();
                            // The gallery canvas uses a different document's GPU buffers.
                            renderer.reset_document();
                            let result = renderer.export_canvas_png(
                                &dest,
                                &mut loaded.doc,
                                bounds,
                                loaded.meta.canvas_bg.rgb(),
                                false,
                                2.0,
                                None,
                            );
                            // The active canvas must rebuild its GPU buffers even if writing the PNG fails.
                            renderer.reset_document();
                            match result {
                                Ok((w, h)) => {
                                    self.set_toast(format!(
                                        "Exported {}.png ({w}×{h} px)",
                                        sanitize_name(stem)
                                    ));
                                }
                                Err(err) => self.set_toast(format!("Export failed: {err}")),
                            }
                        }
                    }
                    Err(err) => self.set_toast(err),
                }
            }
            GalleryAction::OpenInExplorer(path) => {
                let _ = std::fs::create_dir_all(&path);
                let _ = std::process::Command::new("explorer").arg(&path).spawn();
            }
            GalleryAction::ResumeActiveCanvas => {
                if self.active_canvas_path.is_some() {
                    self.view = AppView::Canvas;
                    self.update_window_title();
                    self.update_cursor_icon();
                }
            }
            GalleryAction::SetSort(mode) => {
                self.gallery.sort_mode = mode;
                crate::storage::sort_canvases(&mut self.gallery.canvases, mode);
            }
        }
        self.request_redraw();
    }

    fn update_wheel_popup_hover(&mut self, pos_px: DVec2) {
        let Some(popup) = &mut self.ui.wheel_popup else {
            return;
        };
        if !popup.key_held {
            return;
        }
        let sf = self.scale_factor.max(1.0) as f32;
        let pos_pt = Pos2::new(pos_px.x as f32 / sf, pos_px.y as f32 / sf);
        let slot = wedge_index_at(popup.center_pt, pos_pt, WHEEL_INNER_R, WHEEL_OUTER_R + 18.0);
        popup.hovered_slot = slot;
        if slot.is_some() {
            popup.dragged_to_slot = true;
        }
    }

    fn build_hud(&mut self, root_ui: &mut egui::Ui, gpu_label: &str) {
        let ctx = self.egui_ctx.clone();

        if self.view == AppView::Gallery {
            let active = self.active_canvas_path.clone();
            if let Some(act) = show_gallery(root_ui, &mut self.gallery, active.as_deref()) {
                self.handle_gallery_action(act);
            }
            let is_fs = self
                .window
                .as_ref()
                .is_some_and(|w| w.fullscreen().is_some());
            if let Some(win_act) = show_gallery_window_chrome(&ctx, is_fs) {
                self.apply_ui_action(win_act);
            }
            self.draw_status_toast(&ctx);
            self.draw_startup_intro(&ctx);
            return;
        }

        let sf = self.scale_factor.max(1.0) as f32;
        let vp_pt = Vec2::new(
            self.camera.viewport.x as f32 / sf,
            self.camera.viewport.y as f32 / sf,
        );
        let zoom_pct = self.camera.zoom_percent();
        let fps = if self.smoothed_frame_ms > 0.01 {
            1000.0 / self.smoothed_frame_ms
        } else {
            0.0
        };
        let stats = self.renderer.as_ref().map(|r| r.stats()).unwrap_or_default();

        // ── Top-left & Top-right: Concepts-style Top Bar + Ahmni Dock ────────
        let is_fullscreen = self
            .window
            .as_ref()
            .is_some_and(|w| w.fullscreen().is_some());
        let canvas_title = self
            .active_canvas_path
            .as_ref()
            .and_then(|p| p.file_stem())
            .and_then(|s| s.to_str())
            .unwrap_or("Untitled")
            .to_owned();
        let active_preset = *self.active_preset();
        let palette_colors = self.ui.palette_colors;
        let palette_view = CompactPaletteView {
            collapsed: self.ui.palette_collapsed,
            tools_expanded: self.ui.tools_expanded,
            colors_expanded: self.ui.colors_expanded,
            is_fullscreen,
            max_fps: self.max_fps,
            canvas_title: &canvas_title,
            can_rename_title: self.active_canvas_path.is_some(),
            tool: self.tool,
            shape_kind: self.shape_kind,
            lasso_mode: self.lasso_mode,
            multi_lasso: self.multi_lasso,
            lasso_hit_mode: self.active_lasso_hit_mode(),
            eraser_mode: self.eraser_mode,
            is_pan_active: self.is_pan_active(),
            grid_enabled: self.grid_enabled,
            zoom_locked: self.zoom_locked,
            touchscreen_pad: self.touchscreen_pad,
            canvas_bg: self.canvas_bg,
            color_picker_open: self.ui.color_picker_open,
            can_undo: self.doc.can_undo()
                || (self.tool == ActiveTool::Lasso && self.selection.can_undo_step()),
            can_redo: self.doc.can_redo()
                || (self.tool == ActiveTool::Lasso && self.selection.can_redo_step()),
            palette_colors: &palette_colors,
            active_palette_slot: self.ui.active_palette_slot,
            active_preset: &active_preset,
            eraser_width_pt: self.eraser_width_pt,
            zoom_pct,
        };
        if let Some(act) = show_compact_palette(&ctx, &palette_view, &mut self.ui.renaming_title) {
            self.apply_ui_action(act);
        }

        // Concepts radial wheel removed from active UI for a single unified Ahmni identity.
        let _ = (show_radial_wheel, RadialWheelView {
            presets: &self.ui.presets,
            active_preset: self.ui.active_preset,
            center_pt: Pos2::ZERO,
            is_popup: false,
            hovered_slot_override: None,
        });

        // ── Copic Perceptual Color Picker ─────────────────────────────────────
        if self.ui.color_picker_open {
            let anchor_pos = match self.ui.color_picker_anchor {
                ColorPickerAnchor::CompactPalette => {
                    let x = if self.ui.palette_collapsed {
                        126.0
                    } else {
                        14.0 + COMPACT_PALETTE_WIDTH + 10.0
                    };
                    Pos2::new(x.min((vp_pt.x - PICKER_WIDTH - 14.0).max(14.0)), 44.0)
                }
                ColorPickerAnchor::RadialWheel => {
                    if let Some(popup) = self.ui.wheel_popup {
                        let x = (popup.center_pt.x + WHEEL_OUTER_R + 16.0)
                            .min((vp_pt.x - PICKER_WIDTH - 14.0).max(14.0));
                        let y = (popup.center_pt.y - 140.0)
                            .clamp(14.0, (vp_pt.y - 310.0).max(14.0));
                        Pos2::new(x, y)
                    } else {
                        let x = (16.0 + WHEEL_DIAMETER + 12.0)
                            .min((vp_pt.x - PICKER_WIDTH - 14.0).max(14.0));
                        let y = (vp_pt.y - 305.0).max(14.0);
                        Pos2::new(x, y)
                    }
                }
            };
            let active_col = self.active_preset().color;
            if let Some(act) = show_color_picker(&ctx, anchor_pos, active_col) {
                self.apply_ui_action(act);
            }
        }

        // ── Top-right: hideable Dev Telemetry HUD (F3) ─────────────────────────
        if self.show_telemetry {
            // Sample only on frames already being rendered. Diagnostics must not wake an idle app.
            let now = Instant::now();
            if self
                .telemetry_sample
                .sampled_at
                .is_none_or(|at| now.duration_since(at) >= Duration::from_secs(1))
            {
                self.telemetry_sample = TelemetrySample {
                    sampled_at: Some(now),
                    rss_bytes: process_working_set_bytes(),
                    doc_bytes: self
                        .doc
                        .estimated_ram_bytes()
                        .saturating_add(self.doc.estimated_history_ram_bytes()),
                };
            }
            let rss_mb = self.telemetry_sample.rss_bytes as f64 / (1024.0 * 1024.0);
            let ink_vram_mb = stats.ink_vram_bytes as f64 / (1024.0 * 1024.0);
            let img_vram_mb = stats.image_vram_bytes as f64 / (1024.0 * 1024.0);
            let budget_mb = IMAGE_VRAM_BUDGET_BYTES as f64 / (1024.0 * 1024.0);
            let doc_ram_mb = self.telemetry_sample.doc_bytes as f64 / (1024.0 * 1024.0);

            egui::Area::new(egui::Id::unique("etch_dev_telemetry_hud"))
                .anchor(egui::Align2::RIGHT_TOP, Vec2::new(-14.0, 52.0))
                .fade_in(false)
                .show(&ctx, |ui| {
                    egui::Frame::NONE
                        .fill(Color32::from_rgba_unmultiplied(14, 14, 18, 230))
                        .stroke(Stroke::new(1.0, Color32::from_rgb(44, 44, 56)))
                        .corner_radius(CornerRadius::same(10))
                        .inner_margin(egui::Margin::symmetric(10, 7))
                        .show(ui, |ui| {
                            ui.vertical(|ui| {
                                ui.spacing_mut().item_spacing = Vec2::new(6.0, 3.0);

                                // Line 1: clickable Zoom % badge (0 resets 100%) · FPS & frame ms · GPU backend
                                ui.horizontal(|ui| {
                                    ui.spacing_mut().item_spacing = Vec2::new(8.0, 0.0);

                                    let zoom_text = if zoom_pct < 10.0 {
                                        format!("{zoom_pct:.1}%")
                                    } else {
                                        format!("{zoom_pct:.0}%")
                                    };
                                    let zoom_btn = egui::Button::new(
                                        egui::RichText::new(zoom_text)
                                            .font(FontId::monospace(12.0))
                                            .strong()
                                            .color(Color32::from_rgb(236, 240, 248)),
                                    )
                                    .fill(Color32::from_rgb(28, 28, 36))
                                    .stroke(Stroke::new(1.0, Color32::from_rgb(52, 52, 64)))
                                    .corner_radius(CornerRadius::same(6));
                                    let zoom_resp = ui.add(zoom_btn).on_hover_text(
                                        "Click or press 0 to reset view to 100% at origin",
                                    );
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
                                        .color(Color32::from_rgb(168, 214, 182)),
                                    );

                                    ui.separator();
                                    ui.label(
                                        egui::RichText::new(gpu_label)
                                            .font(FontId::monospace(11.0))
                                            .color(Color32::from_rgb(138, 150, 168)),
                                    );
                                });

                                // Line 2: total/visible strokes · total/visible images · draw calls · GPU ink points
                                ui.label(
                                    egui::RichText::new(format!(
                                        "{}/{} strokes · {}/{} imgs · {} draws · {} GPU pts",
                                        group_thousands(stats.visible_strokes),
                                        group_thousands(self.doc.len()),
                                        stats.visible_images,
                                        self.doc.image_count(),
                                        stats.draw_calls,
                                        group_thousands(stats.gpu_points),
                                    ))
                                    .font(FontId::monospace(11.0))
                                    .color(Color32::from_rgb(166, 176, 194)),
                                );

                                // Line 3: Ink VRAM · Image textures & VRAM (/ 256 MB) · Doc RAM · Process RSS
                                ui.label(
                                    egui::RichText::new(format!(
                                        "Ink VRAM {:.1} MB · {} tex {:.1}/{:.0} MB · Doc {:.1} MB · RAM {:.1} MB",
                                        ink_vram_mb,
                                        stats.cached_textures,
                                        img_vram_mb,
                                        budget_mb,
                                        doc_ram_mb,
                                        rss_mb,
                                    ))
                                    .font(FontId::monospace(10.5))
                                    .color(Color32::from_rgb(128, 140, 158)),
                                );
                            });
                        });
                });
        }

        // ── Bottom-right: shortcut strip + live world coordinates ─────────────
        if self.show_hints {
            egui::Area::new(egui::Id::unique("etch_bottom_hints"))
                .anchor(egui::Align2::RIGHT_BOTTOM, Vec2::new(-14.0, -12.0))
                .interactable(false)
                .fade_in(false)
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
                                "1-8 Presets · C Colors · \\ Palette · Space/H Pan · V Select · A Lasso · S Multi-Lasso · E Eraser · Ctrl+G Group · Ctrl+F Ungroup · F Fit · G Grid · T TouchPad · F1 Hints · F3 Stats  ·  {coords}"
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
        } else {
            self.draw_status_toast(&ctx);
        }

        // ── Export PNG Modal (if open) ────────────────────────────────────────
        self.draw_export_modal(&ctx);

        // ── Canvas overlays: active lasso + transform box + selection action bar ─
        self.draw_canvas_overlays(&ctx);

        // ── Hover reticle (exact stroke size & color for screenless tablets) ──
        let over_ui = ctx.is_pointer_over_egui() && self.drag_action == DragAction::None;
        if over_ui != self.pointer_over_ui {
            self.pointer_over_ui = over_ui;
            self.update_cursor_icon();
        }

        if !over_ui && self.ui.wheel_popup.is_none() && let Some(pos_px) = self.cursor_pos {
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
                        let p = *self.active_preset();
                        let [r, g, b, a] = p.color;
                        let radius = (p.width_pt * 0.5).max(if self.tool == ActiveTool::Pen {
                            1.25
                        } else {
                            1.5
                        });
                        if self.tool == ActiveTool::Pen {
                            painter.circle_filled(
                                pos_pt,
                                radius,
                                Color32::from_rgba_unmultiplied(r, g, b, a.min(245)),
                            );
                        } else {
                            let hl_a = ((a as f32 / 255.0) * 96.0).round() as u8;
                            painter.circle_filled(
                                pos_pt,
                                radius,
                                Color32::from_rgba_unmultiplied(r, g, b, hl_a),
                            );
                            painter.circle_stroke(
                                pos_pt,
                                radius,
                                Stroke::new(1.0, Color32::from_rgba_unmultiplied(r, g, b, 190)),
                            );
                        }
                        // Dual-tone open crosshair (+) around the center ink dot so the cursor
                        // stays unmistakable against any canvas background or existing ink.
                        let inking = self.drag_action == DragAction::Ink;
                        let gap = (radius + if inking { 2.5 } else { 3.0 }).max(if inking {
                            4.0
                        } else {
                            4.5
                        });
                        let arm = if inking { 4.5 } else { 6.5 };
                        let halo_pad = 0.8;
                        let halo_stroke = Stroke::new(
                            3.0,
                            Color32::from_rgba_unmultiplied(0, 0, 0, if inking { 125 } else { 195 }),
                        );
                        let inner_stroke = Stroke::new(
                            1.4,
                            Color32::from_rgba_unmultiplied(
                                255,
                                255,
                                255,
                                if inking { 165 } else { 240 },
                            ),
                        );
                        let dirs = [
                            egui::vec2(1.0, 0.0),
                            egui::vec2(-1.0, 0.0),
                            egui::vec2(0.0, 1.0),
                            egui::vec2(0.0, -1.0),
                        ];
                        for d in dirs {
                            let halo_start = pos_pt + d * (gap - halo_pad);
                            let halo_end = pos_pt + d * (gap + arm + halo_pad);
                            painter.line_segment([halo_start, halo_end], halo_stroke);
                            let start = pos_pt + d * gap;
                            let end = pos_pt + d * (gap + arm);
                            painter.line_segment([start, end], inner_stroke);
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
                        let [r, g, b, _] = self.ui.presets[self.ui.last_pen_preset].color;
                        painter.circle_filled(
                            pos_pt,
                            2.2,
                            Color32::from_rgba_unmultiplied(r, g, b, 235),
                        );
                    }
                    ActiveTool::Select => {}
                    ActiveTool::Lasso => {
                        if self.drag_action == DragAction::None
                            && self.hovered_transform_handle().is_none()
                        {
                            let ring_col = if self.is_lasso_subtracting() {
                                Color32::from_rgba_unmultiplied(248, 113, 113, 200)
                            } else {
                                Color32::from_rgba_unmultiplied(56, 189, 248, 170)
                            };
                            painter.circle_stroke(pos_pt, 5.5, Stroke::new(1.1, ring_col));
                        }
                    }
                }
            }
        }

        self.draw_startup_intro(&ctx);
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
        let handle_fill = Color32::from_rgb(241, 245, 249);

        // 0. Active eraser swipe trail (tapered translucent ribbon)
        if let Some(eraser) = &self.eraser
            && eraser.trail.len() >= 2
        {
            let (r, g, b) = match eraser.mode {
                EraserMode::Stroke => (251, 113, 133),
                EraserMode::Slice => (251, 146, 60),
            };
            let base_w = (self.eraser_width_pt * 0.52).clamp(3.0, 24.0);
            let segs = (eraser.trail.len() - 1) as f32;
            for (i, w) in eraser.trail.windows(2).enumerate() {
                let t = (i + 1) as f32 / segs;
                let alpha = (t * t * 56.0) as u8;
                if alpha == 0 {
                    continue;
                }
                let width = base_w * (0.20 + 0.80 * t);
                painter.line_segment(
                    [world_to_pt(w[0]), world_to_pt(w[1])],
                    Stroke::new(width, Color32::from_rgba_unmultiplied(r, g, b, alpha)),
                );
            }
        }

        // 1. In-progress lasso path / box
        if let Some(drag) = &self.lasso_drag {
            let subtracting = self.is_lasso_subtracting();
            let lasso_col = if subtracting {
                Color32::from_rgb(248, 113, 113)
            } else {
                cyan
            };
            let lasso_halo = if subtracting {
                Color32::from_rgba_unmultiplied(248, 113, 113, 38)
            } else {
                Color32::from_rgba_unmultiplied(56, 189, 248, 36)
            };
            let lasso_soft = if subtracting {
                Color32::from_rgba_unmultiplied(248, 113, 113, 28)
            } else {
                cyan_soft
            };
            let lasso_dash = if subtracting {
                Color32::from_rgba_unmultiplied(248, 113, 113, 150)
            } else {
                Color32::from_rgba_unmultiplied(56, 189, 248, 135)
            };
            match drag {
                LassoDrag::Freeform(pts) if pts.len() >= 2 => {
                    let screen_pts: Vec<Pos2> = pts.iter().map(|&p| world_to_pt(p)).collect();
                    // Soft halo + crisp stroke (works cleanly for any concave or self-crossing loop)
                    painter.add(egui::Shape::line(
                        screen_pts.clone(),
                        Stroke::new(4.5, lasso_halo),
                    ));
                    if screen_pts.len() >= 3 {
                        let closing = [*screen_pts.last().unwrap(), screen_pts[0]];
                        painter.add(egui::Shape::dashed_line(
                            &closing,
                            Stroke::new(1.2, lasso_dash),
                            5.0,
                            4.0,
                        ));
                    }
                    painter.add(egui::Shape::line(
                        screen_pts.clone(),
                        Stroke::new(1.6, lasso_col),
                    ));
                    // Start anchor dot so loop closure is visually obvious
                    painter.circle_filled(screen_pts[0], 3.2, handle_fill);
                    painter.circle_stroke(screen_pts[0], 3.2, Stroke::new(1.4, lasso_col));
                }
                LassoDrag::Box { start, current } => {
                    let a = world_to_pt(*start);
                    let b = world_to_pt(*current);
                    let rect = Rect::from_two_pos(a, b);
                    painter.rect_filled(rect, 2.0, lasso_soft);
                    painter.rect_stroke(
                        rect,
                        2.0,
                        Stroke::new(4.0, lasso_halo),
                        egui::StrokeKind::Middle,
                    );
                    painter.rect_stroke(
                        rect,
                        2.0,
                        Stroke::new(1.5, lasso_col),
                        egui::StrokeKind::Middle,
                    );
                }
                _ => {}
            }
        }

        // 1b. Subtle hover highlight in Basic Select cursor over unselected objects/groups (cached).
        if self.tool == ActiveTool::Select
            && self.drag_action == DragAction::None
            && self.hovered_transform_handle().is_none()
            && let Some((hover_ids, is_grouped, hb)) = self.hovered_select_unit()
        {
            let already_selected = !hover_ids.is_empty()
                && hover_ids
                    .iter()
                    .all(|id| self.selection.ids.binary_search(id).is_ok());
            if !already_selected && !hb.is_empty() {
                let (hmin, hmax) = padded_screen_rect(hb, &self.camera, self.scale_factor);
                let hrect = Rect::from_min_max(
                    Pos2::new(hmin.x as f32 / sf, hmin.y as f32 / sf),
                    Pos2::new(hmax.x as f32 / sf, hmax.y as f32 / sf),
                );
                let hcol = if is_grouped {
                    Color32::from_rgba_unmultiplied(167, 139, 250, 155)
                } else {
                    Color32::from_rgba_unmultiplied(148, 210, 252, 125)
                };
                painter.rect_stroke(hrect, 2.5, Stroke::new(1.1, hcol), egui::StrokeKind::Middle);
            }
        }

        // 2. Transform box around active selection
        if self.selection.is_empty() || self.selection.bounds.is_empty() {
            return;
        }

        let hovered = self.hovered_transform_handle();
        let handles_enabled = self.multi_handles_enabled();
        let is_slider_transform = self
            .transform
            .as_ref()
            .is_some_and(|s| s.handle == TransformHandle::Slider);

        if let Some(session) = &self.transform {
            // Draw individual live chunk outlines in Multi-Lasso!
            if session.is_multi() {
                let chunk_stroke = Stroke::new(1.3, Color32::from_rgba_unmultiplied(56, 189, 248, 220));
                let chunk_fill = Color32::from_rgba_unmultiplied(56, 189, 248, 16);
                for quad_w in session.chunk_quads_world() {
                    let mut qc: [Pos2; 4] = [
                        world_to_pt(quad_w[0]),
                        world_to_pt(quad_w[1]),
                        world_to_pt(quad_w[2]),
                        world_to_pt(quad_w[3]),
                    ];
                    let pad = 4.0f32;
                    let ex = (qc[1] - qc[0]).normalized();
                    let ey = (qc[3] - qc[0]).normalized();
                    if ex.length_sq() > 0.5 && ey.length_sq() > 0.5 {
                        qc[0] += (-ex - ey) * pad;
                        qc[1] += (ex - ey) * pad;
                        qc[2] += (ex + ey) * pad;
                        qc[3] += (-ex + ey) * pad;
                    }
                    painter.add(egui::Shape::convex_polygon(
                        qc.to_vec(),
                        chunk_fill,
                        chunk_stroke,
                    ));
                }
                let piv_col = Color32::from_rgba_unmultiplied(125, 211, 252, 200);
                if session.is_local_active() {
                    // Per-chunk pivot dots show every chunk rotating/scaling around its own center!
                    for cw in session.chunk_centers_world() {
                        let pt = world_to_pt(cw);
                        painter.circle_filled(pt, 2.6, piv_col);
                    }
                } else {
                    // Subtle group center pivot crosshair when orbiting / rigid rotating / spreading
                    let piv = world_to_pt(session.transform.pivot);
                    painter.line_segment(
                        [Pos2::new(piv.x - 6.0, piv.y), Pos2::new(piv.x + 6.0, piv.y)],
                        Stroke::new(1.2, piv_col),
                    );
                    painter.line_segment(
                        [Pos2::new(piv.x, piv.y - 6.0), Pos2::new(piv.x, piv.y + 6.0)],
                        Stroke::new(1.2, piv_col),
                    );
                    painter.circle_stroke(piv, 3.0, Stroke::new(1.1, piv_col));
                }
            }

            // Live transformed outer quad (supports rotation!)
            let corners_w = session.box_corners_world();
            let mut c: [Pos2; 4] = [
                world_to_pt(corners_w[0]),
                world_to_pt(corners_w[1]),
                world_to_pt(corners_w[2]),
                world_to_pt(corners_w[3]),
            ];
            let pad = BOX_PAD_PT as f32;
            let ex = (c[1] - c[0]).normalized();
            let ey = (c[3] - c[0]).normalized();
            if ex.length_sq() > 0.5 && ey.length_sq() > 0.5 {
                c[0] += (-ex - ey) * pad;
                c[1] += (ex - ey) * pad;
                c[2] += (ex + ey) * pad;
                c[3] += (-ex + ey) * pad;
            }
            if !session.is_multi() || handles_enabled {
                let outer_col = if session.is_multi() {
                    Color32::from_rgba_unmultiplied(56, 189, 248, 120)
                } else {
                    cyan
                };
                painter.add(egui::Shape::closed_line(c.to_vec(), Stroke::new(1.5, outer_col)));
                for pt in c {
                    let r = Rect::from_center_size(pt, Vec2::splat(7.5));
                    painter.rect_filled(r, 1.5, handle_fill);
                    painter.rect_stroke(r, 1.5, Stroke::new(1.5, cyan), egui::StrokeKind::Middle);
                }
                for i in 0..4 {
                    let mid = Pos2::new(
                        (c[i].x + c[(i + 1) % 4].x) * 0.5,
                        (c[i].y + c[(i + 1) % 4].y) * 0.5,
                    );
                    painter.circle_filled(mid, 3.0, handle_fill);
                    painter.circle_stroke(mid, 3.0, Stroke::new(1.3, cyan));
                }
                let top_mid = Pos2::new((c[0].x + c[1].x) * 0.5, (c[0].y + c[1].y) * 0.5);
                let up = if ey.length_sq() > 0.5 { -ey } else { Vec2::new(0.0, -1.0) };
                let rot_pos = top_mid + up * ROTATE_STEM_PT as f32;
                painter.line_segment([top_mid, rot_pos], Stroke::new(1.2, cyan));
                painter.circle_filled(rot_pos, 5.0, cyan);
                if session.is_orbit_active() || session.is_local_active() {
                    painter.circle_stroke(
                        rot_pos,
                        8.0,
                        Stroke::new(1.1, Color32::from_rgba_unmultiplied(125, 211, 252, 185)),
                    );
                }
            }

            // Tiny live readout badge
            let rot_badge = |deg: f64| {
                if session.is_local_active() {
                    format!("Local {deg:+.0}°")
                } else if session.is_orbit_active() {
                    format!("Orbit {deg:+.0}°")
                } else {
                    format!("{deg:+.0}°")
                }
            };
            let scale_badge = |s: f64| {
                if session.is_local_active() {
                    format!("Local {s:.2}×")
                } else {
                    format!("{s:.2}×")
                }
            };
            let badge = match session.handle {
                TransformHandle::Rotate => rot_badge(session.transform.angle.to_degrees()),
                TransformHandle::CornerNW
                | TransformHandle::CornerNE
                | TransformHandle::CornerSE
                | TransformHandle::CornerSW => {
                    if (session.spread - 1.0).abs() > 1e-4 {
                        format!("Spread {:.2}×", session.spread)
                    } else {
                        scale_badge(session.transform.scale.x)
                    }
                }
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
                TransformHandle::Wheel | TransformHandle::Slider => match session.last_wheel_op {
                    WheelOp::Scale => scale_badge(session.transform.scale.x),
                    WheelOp::Rotate => rot_badge(session.transform.angle.to_degrees()),
                    WheelOp::Spread => format!("Spread {:.2}×", session.spread),
                },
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
            if !is_slider_transform {
                return;
            }
        }

        // Idle selection transform box (skipped while a live Slider transform is drawing chunk quads)
        let (min_px, max_px) =
            padded_screen_rect(self.selection.bounds, &self.camera, self.scale_factor);
        let rect = Rect::from_min_max(
            Pos2::new(min_px.x as f32 / sf, min_px.y as f32 / sf),
            Pos2::new(max_px.x as f32 / sf, max_px.y as f32 / sf),
        );
        let mid_x = rect.center().x;
        let mid_y = rect.center().y;
        let is_multi = self.selection.is_multi();
        let multi_ui = self.multi_lasso || is_multi;
        let (group_info, chunk_is_single_group) = self.cached_selection_group_summary();
        let group_violet = Color32::from_rgb(167, 139, 250);
        let box_accent = if group_info.is_single_group {
            group_violet
        } else {
            cyan
        };

        if !is_slider_transform {
            if multi_ui && !self.selection.chunks.is_empty() {
                // Draw each individual chunk's own crisp padded frame (clean Ahmni look!).
                let chunk_fill_alpha = if hovered == Some(TransformHandle::Interior) {
                    26
                } else {
                    14
                };
                for (ci, chunk) in self.selection.chunks.iter().enumerate() {
                    if chunk.bounds.is_empty() {
                        continue;
                    }
                    let chunk_grouped = chunk_is_single_group.get(ci).copied().unwrap_or(false);
                    let chunk_col = if chunk_grouped { group_violet } else { cyan };
                    let chunk_fill = if chunk_grouped {
                        Color32::from_rgba_unmultiplied(167, 139, 250, chunk_fill_alpha)
                    } else {
                        Color32::from_rgba_unmultiplied(56, 189, 248, chunk_fill_alpha)
                    };
                    let (cmin, cmax) =
                        padded_screen_rect(chunk.bounds, &self.camera, self.scale_factor);
                    let crect = Rect::from_min_max(
                        Pos2::new(cmin.x as f32 / sf, cmin.y as f32 / sf),
                        Pos2::new(cmax.x as f32 / sf, cmax.y as f32 / sf),
                    );
                    painter.rect_filled(crect, 3.0, chunk_fill);
                    painter.rect_stroke(
                        crect,
                        3.0,
                        Stroke::new(1.4, chunk_col),
                        egui::StrokeKind::Middle,
                    );
                }
                if is_multi && handles_enabled {
                    let outer_col = Color32::from_rgba_unmultiplied(56, 189, 248, 105);
                    let outer_pts = [
                        rect.left_top(),
                        rect.right_top(),
                        rect.right_bottom(),
                        rect.left_bottom(),
                        rect.left_top(),
                    ];
                    painter.add(egui::Shape::dashed_line(
                        &outer_pts,
                        Stroke::new(1.1, outer_col),
                        6.0,
                        4.0,
                    ));
                }
            } else {
                let interior_alpha = if hovered == Some(TransformHandle::Interior) {
                    24
                } else {
                    11
                };
                let interior_fill = if group_info.is_single_group {
                    Color32::from_rgba_unmultiplied(167, 139, 250, interior_alpha)
                } else {
                    Color32::from_rgba_unmultiplied(56, 189, 248, interior_alpha)
                };
                painter.rect_filled(rect, 2.0, interior_fill);
                painter.rect_stroke(
                    rect,
                    2.0,
                    Stroke::new(1.4, box_accent),
                    egui::StrokeKind::Middle,
                );
            }

            if group_info.is_single_group {
                let badge_text = if group_info.max_depth > 1 {
                    format!("GROUP · L{}", group_info.max_depth)
                } else {
                    "GROUP".to_owned()
                };
                let galley = painter.layout_no_wrap(
                    badge_text,
                    FontId::proportional(10.0),
                    Color32::from_rgb(221, 214, 254),
                );
                let pad = Vec2::new(6.0, 2.0);
                let sz = galley.size() + pad * 2.0;
                let badge_y = if rect.min.y - sz.y - 6.0 >= 44.0 {
                    rect.min.y - sz.y - 6.0
                } else {
                    rect.min.y + 6.0
                };
                let badge_rect = Rect::from_min_size(Pos2::new(rect.min.x, badge_y), sz);
                painter.rect_filled(
                    badge_rect,
                    4.0,
                    Color32::from_rgba_unmultiplied(24, 20, 36, 228),
                );
                painter.rect_stroke(
                    badge_rect,
                    4.0,
                    Stroke::new(1.0, Color32::from_rgba_unmultiplied(167, 139, 250, 170)),
                    egui::StrokeKind::Inside,
                );
                painter.galley(badge_rect.min + pad, galley, Color32::WHITE);
            }

            // Show outer transform handles in Single Lasso, or in Multi-Lasso when Move/Ctrl is active
            if handles_enabled {
                let top_mid = Pos2::new(mid_x, rect.min.y);
                let rot_pos = Pos2::new(mid_x, rect.min.y - ROTATE_STEM_PT as f32);
                painter.line_segment([top_mid, rot_pos], Stroke::new(1.2, box_accent));
                let rot_hot = hovered == Some(TransformHandle::Rotate);
                painter.circle_filled(
                    rot_pos,
                    if rot_hot { 6.0 } else { 5.0 },
                    if rot_hot { box_accent } else { handle_fill },
                );
                painter.circle_stroke(
                    rot_pos,
                    if rot_hot { 6.0 } else { 5.0 },
                    Stroke::new(1.5, box_accent),
                );
                if is_multi
                    && matches!(
                        self.multi_rotate_mode,
                        MultiRotateMode::Local | MultiRotateMode::Orbit
                    )
                {
                    painter.circle_stroke(
                        rot_pos,
                        if rot_hot { 9.5 } else { 8.5 },
                        Stroke::new(1.1, Color32::from_rgba_unmultiplied(125, 211, 252, 185)),
                    );
                }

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
                    painter.rect_filled(r, 1.5, if hot { box_accent } else { handle_fill });
                    painter.rect_stroke(
                        r,
                        1.5,
                        Stroke::new(1.5, box_accent),
                        egui::StrokeKind::Middle,
                    );
                }

                let edges = [
                    (TransformHandle::EdgeN, Pos2::new(mid_x, rect.min.y), Vec2::new(14.0, 5.5)),
                    (TransformHandle::EdgeS, Pos2::new(mid_x, rect.max.y), Vec2::new(14.0, 5.5)),
                    (TransformHandle::EdgeE, Pos2::new(rect.max.x, mid_y), Vec2::new(5.5, 14.0)),
                    (TransformHandle::EdgeW, Pos2::new(rect.min.x, mid_y), Vec2::new(5.5, 14.0)),
                ];
                for (h, pos, size) in edges {
                    let hot = hovered == Some(h);
                    let r = Rect::from_center_size(
                        pos,
                        if hot { size + Vec2::splat(1.5) } else { size },
                    );
                    painter.rect_filled(r, 2.5, if hot { box_accent } else { handle_fill });
                    painter.rect_stroke(
                        r,
                        2.5,
                        Stroke::new(1.4, box_accent),
                        egui::StrokeKind::Middle,
                    );
                }
            }
        }

        // 3. Floating Selection Action Bar (+ Ahmni-style Inline Rotate / Scale Slider)
        let vp_pt = Vec2::new(
            self.camera.viewport.x as f32 / sf,
            self.camera.viewport.y as f32 / sf,
        );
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
            &HIGHLIGHTER_QUICK_COLORS
        } else if multi_ui {
            &COMPACT_PALETTE_COLORS[..5]
        } else {
            &COMPACT_PALETTE_COLORS[..7]
        };

        let mut instant_rotate_deg: Option<f64> = None;
        let mut instant_scale_factor: Option<f64> = None;
        let mut instant_flip_h = false;
        let mut instant_flip_v = false;
        let mut do_clear_sel = false;
        let mut do_undo_loop = false;
        let mut do_group = false;
        let mut do_ungroup = false;
        let mut slider_changed_angle: Option<f32> = None;
        let mut slider_changed_scale: Option<f32> = None;
        let mut slider_commit = false;

        let dock_bottom_center = multi_ui || self.active_bar_slider.is_some();
        let area = if dock_bottom_center {
            egui::Area::new(egui::Id::unique("etch_selection_bar"))
                .anchor(egui::Align2::CENTER_BOTTOM, Vec2::new(0.0, -18.0))
                .fade_in(false)
        } else {
            let bar_y = if rect.max.y + 54.0 < vp_pt.y - 34.0 {
                rect.max.y + 12.0
            } else {
                (rect.min.y - ROTATE_STEM_PT as f32 - 48.0).max(60.0)
            };
            let group_extra = (if group_info.can_group { 52.0 } else { 0.0 })
                + (if group_info.can_ungroup { 64.0 } else { 0.0 });
            let bar_w = (if has_strokes { 440.0f32 } else { 260.0f32 }) + group_extra;
            let bar_x = (mid_x - bar_w * 0.5).clamp(14.0, (vp_pt.x - bar_w - 14.0).max(14.0));
            egui::Area::new(egui::Id::unique("etch_selection_bar"))
                .fixed_pos(Pos2::new(bar_x, bar_y))
                .fade_in(false)
        };

        area.show(ctx, |ui| {
            ui.vertical_centered(|ui| {
                ui.spacing_mut().item_spacing = Vec2::new(0.0, 6.0);

                // Inline Ahmni-style Slider Strip (directly above the action bar)
                if let Some(slider_kind) = self.active_bar_slider {
                    hud_frame().show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.spacing_mut().item_spacing = Vec2::new(5.0, 0.0);
                            match slider_kind {
                                BarSliderKind::Rotate => {
                                    let m90 = ui
                                        .add(pill_button("-90°", false))
                                        .on_hover_text("Rotate -90°");
                                    if m90.clicked() {
                                        instant_rotate_deg = Some(-90.0);
                                        m90.surrender_focus();
                                    }
                                    let m15 = ui
                                        .add(pill_button("<", false))
                                        .on_hover_text("Rotate -15°");
                                    if m15.clicked() {
                                        instant_rotate_deg = Some(-15.0);
                                        m15.surrender_focus();
                                    }
                                    ui.spacing_mut().slider_width = 190.0;
                                    let resp = ui.add(
                                        egui::Slider::new(
                                            &mut self.bar_slider_angle_deg,
                                            -180.0..=180.0,
                                        )
                                        .show_value(false),
                                    );
                                    if resp.changed() || resp.dragged() {
                                        slider_changed_angle = Some(self.bar_slider_angle_deg);
                                    }
                                    if resp.drag_stopped() {
                                        slider_commit = true;
                                    }
                                    let p15 = ui
                                        .add(pill_button(">", false))
                                        .on_hover_text("Rotate +15°");
                                    if p15.clicked() {
                                        instant_rotate_deg = Some(15.0);
                                        p15.surrender_focus();
                                    }
                                    let p90 = ui
                                        .add(pill_button("+90°", false))
                                        .on_hover_text("Rotate +90°");
                                    if p90.clicked() {
                                        instant_rotate_deg = Some(90.0);
                                        p90.surrender_focus();
                                    }
                                    let r180 = ui
                                        .add(pill_button("180°", false))
                                        .on_hover_text("Flip 180° upright in place");
                                    if r180.clicked() {
                                        instant_rotate_deg = Some(180.0);
                                        r180.surrender_focus();
                                    }
                                    ui.label(
                                        egui::RichText::new(format!(
                                            "{:+.0}°",
                                            self.bar_slider_angle_deg
                                        ))
                                        .font(FontId::monospace(11.0))
                                        .color(Color32::from_rgb(125, 211, 252)),
                                    );
                                }
                                BarSliderKind::Scale => {
                                    let down = ui
                                        .add(pill_button("-", false))
                                        .on_hover_text("Shrink 0.85×");
                                    if down.clicked() {
                                        instant_scale_factor = Some(0.85);
                                        down.surrender_focus();
                                    }
                                    ui.spacing_mut().slider_width = 180.0;
                                    let resp = ui.add(
                                        egui::Slider::new(&mut self.bar_slider_scale, 0.25..=3.0)
                                            .logarithmic(true)
                                            .show_value(false),
                                    );
                                    if resp.changed() || resp.dragged() {
                                        slider_changed_scale = Some(self.bar_slider_scale);
                                    }
                                    if resp.drag_stopped() {
                                        slider_commit = true;
                                    }
                                    let up = ui
                                        .add(pill_button("+", false))
                                        .on_hover_text("Grow 1.18×");
                                    if up.clicked() {
                                        instant_scale_factor = Some(1.18);
                                        up.surrender_focus();
                                    }
                                    ui.label(
                                        egui::RichText::new(format!(
                                            "{:.2}×",
                                            self.bar_slider_scale
                                        ))
                                        .font(FontId::monospace(11.0))
                                        .color(Color32::from_rgb(125, 211, 252)),
                                    );
                                }
                            }
                        });
                    });
                }

                // Main Selection Action Bar
                hud_frame().show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing = Vec2::new(4.0, 0.0);

                        if multi_ui {
                            let clr = ui
                                .add(pill_button("×", false))
                                .on_hover_text("Clear selection (Esc · Ctrl+Z recovers)");
                            if clr.clicked() {
                                do_clear_sel = true;
                                clr.surrender_focus();
                            }
                            let undo_btn = ui
                                .add_enabled(
                                    self.selection.can_undo_step(),
                                    pill_button("Undo", false),
                                )
                                .on_hover_text("Undo last lasso loop (Ctrl+Z)");
                            if undo_btn.clicked() {
                                do_undo_loop = true;
                                undo_btn.surrender_focus();
                            }
                            let sub_btn = ui
                                .add(pill_button_danger("Sub", self.multi_subtract_mode))
                                .on_hover_text("Subtract mode: circle/tap to remove strokes (or hold Alt)");
                            if sub_btn.clicked() {
                                self.multi_subtract_mode = !self.multi_subtract_mode;
                                if self.multi_subtract_mode {
                                    self.multi_move_mode = false;
                                }
                                sub_btn.surrender_focus();
                            }
                            let mv_btn = ui
                                .add(pill_button("Move", self.multi_move_mode))
                                .on_hover_text("Show Move & Transform handles (or hold Ctrl+drag)");
                            if mv_btn.clicked() {
                                self.multi_move_mode = !self.multi_move_mode;
                                if self.multi_move_mode {
                                    self.multi_subtract_mode = false;
                                }
                                mv_btn.surrender_focus();
                            }
                            ui.separator();

                            let mode_active = self.multi_rotate_mode != MultiRotateMode::Rigid;
                            let lbl = format!(
                                "{} · {}",
                                self.multi_rotate_mode.label(),
                                self.selection.chunk_count()
                            );
                            let mode_btn = ui
                                .add(pill_button(&lbl, mode_active))
                                .on_hover_text(
                                    "Cycle mode (O): Local (in-place per node) · Orbit (keep text upright) · Rigid (locked group)",
                                );
                            if mode_btn.clicked() {
                                self.apply_ui_action(UiAction::ToggleMultiRotateMode);
                                mode_btn.surrender_focus();
                            }
                        }

                        let r180 = ui
                            .add(pill_button("180°", false))
                            .on_hover_text(if multi_ui && self.multi_rotate_mode == MultiRotateMode::Local {
                                "Flip every circled node 180° upright in place"
                            } else {
                                "Rotate selection 180°"
                            });
                        if r180.clicked() {
                            instant_rotate_deg = Some(180.0);
                            r180.surrender_focus();
                        }

                        let rot_open = self.active_bar_slider == Some(BarSliderKind::Rotate);
                        let rot_btn = ui
                            .add(pill_button("Rot", rot_open))
                            .on_hover_text("Open Rotate slider (-180°..+180° · or Shift+Scroll)");
                        if rot_btn.clicked() {
                            self.commit_wheel_transform_if_any();
                            self.active_bar_slider = if rot_open {
                                None
                            } else {
                                Some(BarSliderKind::Rotate)
                            };
                            self.bar_slider_angle_deg = 0.0;
                            rot_btn.surrender_focus();
                        }

                        if multi_ui {
                            let sz_open = self.active_bar_slider == Some(BarSliderKind::Scale);
                            let sz_btn = ui
                                .add(pill_button("Size", sz_open))
                                .on_hover_text("Open Scale slider (in-place in Local · or Scroll)");
                            if sz_btn.clicked() {
                                self.commit_wheel_transform_if_any();
                                self.active_bar_slider = if sz_open {
                                    None
                                } else {
                                    Some(BarSliderKind::Scale)
                                };
                                self.bar_slider_scale = 1.0;
                                sz_btn.surrender_focus();
                            }
                        }

                        let fh = ui
                            .add(pill_button("FlipH", false))
                            .on_hover_text("Flip Horizontal (per node in Local mode)");
                        if fh.clicked() {
                            instant_flip_h = true;
                            fh.surrender_focus();
                        }
                        let fv = ui
                            .add(pill_button("FlipV", false))
                            .on_hover_text("Flip Vertical (per node in Local mode)");
                        if fv.clicked() {
                            instant_flip_v = true;
                            fv.surrender_focus();
                        }

                        ui.separator();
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
                        if group_info.can_group {
                            let grp = ui
                                .add(pill_button("Group", false))
                                .on_hover_text("Group selection (Ctrl+G)");
                            if grp.clicked() {
                                do_group = true;
                                grp.surrender_focus();
                            }
                        }
                        if group_info.can_ungroup {
                            let ungrp_tip = if group_info.max_depth > 1 {
                                "Ungroup outer level (Ctrl+F · contains nested groups)"
                            } else {
                                "Ungroup selection (Ctrl+F)"
                            };
                            let ungrp = ui
                                .add(pill_button("Ungroup", group_info.is_single_group))
                                .on_hover_text(ungrp_tip);
                            if ungrp.clicked() {
                                do_ungroup = true;
                                ungrp.surrender_focus();
                            }
                        }
                        let dup = ui
                            .add(pill_button("Dup", false))
                            .on_hover_text("Duplicate selection (Ctrl+D)");
                        if dup.clicked() {
                            self.duplicate_selected();
                            dup.surrender_focus();
                        }
                        let png_btn = ui
                            .add(pill_button("PNG", false))
                            .on_hover_text("Export selection as high-res PNG");
                        if png_btn.clicked() {
                            self.export_selection_quick_png();
                            png_btn.surrender_focus();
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
        });

        // Apply slider & instant bar actions cleanly outside the egui closure
        if let Some(deg) = slider_changed_angle {
            if self.transform.is_none() {
                self.transform = TransformSession::begin_slider(
                    &self.selection,
                    &self.doc,
                    self.multi_rotate_mode,
                );
            }
            if let Some(session) = &mut self.transform {
                session.set_angle((deg as f64).to_radians());
                self.request_redraw();
            }
        }
        if let Some(sc) = slider_changed_scale {
            if self.transform.is_none() {
                self.transform = TransformSession::begin_slider(
                    &self.selection,
                    &self.doc,
                    self.multi_rotate_mode,
                );
            }
            if let Some(session) = &mut self.transform {
                session.set_uniform_scale(sc as f64);
                self.request_redraw();
            }
        }
        if slider_commit {
            self.commit_wheel_transform_if_any();
        }
        if let Some(deg) = instant_rotate_deg {
            self.commit_wheel_transform_if_any();
            if rotate_selection_instant(
                &self.selection,
                &mut self.doc,
                self.multi_rotate_mode,
                deg.to_radians(),
            ) {
                self.selection.clear_step_history();
                self.selection.sync_with_doc(&self.doc);
                self.request_redraw();
            }
        }
        if let Some(factor) = instant_scale_factor {
            self.commit_wheel_transform_if_any();
            if let Some(mut session) = TransformSession::begin_slider(
                &self.selection,
                &self.doc,
                self.multi_rotate_mode,
            ) {
                session.set_uniform_scale(factor);
                if session.commit(&mut self.doc) {
                    self.selection.clear_step_history();
                    self.selection.sync_with_doc(&self.doc);
                    self.request_redraw();
                }
            }
        }
        if instant_flip_h || instant_flip_v {
            self.commit_wheel_transform_if_any();
            if flip_selection_instant(
                &self.selection,
                &mut self.doc,
                self.multi_rotate_mode,
                instant_flip_h,
            ) {
                self.selection.clear_step_history();
                self.selection.sync_with_doc(&self.doc);
                self.request_redraw();
            }
        }
        if do_group {
            self.group_selected();
        }
        if do_ungroup {
            self.ungroup_selected();
        }
        if do_undo_loop {
            self.commit_wheel_transform_if_any();
            if self.selection.undo_step(&self.doc) {
                if self.selection.is_empty() {
                    self.reset_multi_bar_state();
                }
                self.update_cursor_icon();
                self.request_redraw();
            }
        }
        if do_clear_sel {
            self.commit_wheel_transform_if_any();
            self.selection.clear_undoable();
            self.reset_multi_bar_state();
            self.last_lasso_tap = None;
            self.update_cursor_icon();
            self.request_redraw();
        }
    }

    fn draw_status_toast(&mut self, ctx: &egui::Context) {
        if let Some((msg, at)) = &self.status_toast {
            let remaining = Duration::from_millis(2800).checked_sub(at.elapsed());
            if let Some(remaining) = remaining {
                ctx.request_repaint_after(remaining);
                let text = msg.clone();
                egui::Area::new(egui::Id::unique("etch_status_toast"))
                    .anchor(egui::Align2::CENTER_TOP, Vec2::new(0.0, 16.0))
                    .interactable(false)
                    .fade_in(false)
                    .show(ctx, |ui| {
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
    }

    fn draw_startup_intro(&mut self, ctx: &egui::Context) {
        let Some(intro) = &mut self.startup_intro else {
            return;
        };

        let elapsed = intro
            .revealed_at
            .map(|at| at.elapsed().as_secs_f32())
            .unwrap_or(0.0);
        let total = INTRO_HOLD_SECS + INTRO_FADE_SECS;
        if elapsed >= total {
            self.startup_intro = None;
            return;
        }

        // Cubic ease-out dissolve after a brief crisp hold.
        let (veil_alpha, mark_alpha, mark_scale) = if elapsed < INTRO_HOLD_SECS {
            let t = (elapsed / INTRO_HOLD_SECS).clamp(0.0, 1.0);
            let ease = 1.0 - (1.0 - t).powi(3);
            (1.0_f32, 1.0_f32, 0.96 + 0.04 * ease)
        } else {
            let t = ((elapsed - INTRO_HOLD_SECS) / INTRO_FADE_SECS).clamp(0.0, 1.0);
            let ease = 1.0 - (1.0 - t).powi(3);
            let inv = 1.0 - ease;
            (inv, inv, 1.0 + 0.04 * ease)
        };

        if intro.icon_tex.is_none()
            && let Some((w, h, rgba)) = crate::icon::icon_rgba()
        {
            let color_image = egui::ColorImage::from_rgba_unmultiplied([w as usize, h as usize], &rgba);
            intro.icon_tex = Some(ctx.load_texture(
                "etch_startup_intro_icon",
                color_image,
                egui::TextureOptions::LINEAR,
            ));
        }

        let sf = self.scale_factor.max(1.0) as f32;
        let screen_rect = Rect::from_min_size(
            Pos2::ZERO,
            Vec2::new(
                (self.camera.viewport.x as f32 / sf).max(1.0),
                (self.camera.viewport.y as f32 / sf).max(1.0),
            ),
        );
        let painter = ctx.layer_painter(egui::LayerId::new(
            egui::Order::Tooltip,
            egui::Id::unique("etch_startup_intro"),
        ));

        let [br, bg, bb] = self.canvas_bg.rgb();
        let veil_color = Color32::from_rgba_unmultiplied(
            br,
            bg,
            bb,
            (veil_alpha * 255.0).round().clamp(0.0, 255.0) as u8,
        );
        painter.rect_filled(screen_rect, 0.0, veil_color);

        let center = screen_rect.center();
        let mark_a = (mark_alpha * 255.0).round().clamp(0.0, 255.0) as u8;
        if let Some(tex) = &intro.icon_tex {
            let icon_side = 68.0 * mark_scale;
            let icon_rect = Rect::from_center_size(
                Pos2::new(center.x, center.y - 14.0),
                Vec2::splat(icon_side),
            );
            let tint = Color32::from_rgba_unmultiplied(255, 255, 255, mark_a);
            painter.image(
                tex.id(),
                icon_rect,
                Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                tint,
            );
        }

        let wordmark_color = Color32::from_rgba_unmultiplied(226, 232, 240, (mark_alpha * 195.0).round() as u8);
        painter.text(
            Pos2::new(center.x, center.y + 38.0),
            egui::Align2::CENTER_CENTER,
            "E T C H",
            FontId::proportional(13.0 * mark_scale),
            wordmark_color,
        );

        if intro.revealed_at.is_some() {
            ctx.request_repaint();
        }
    }

    fn draw_export_modal(&mut self, ctx: &egui::Context) {
        let Some(mut modal) = self.export_modal.clone() else {
            return;
        };
        let has_selection = !self.selection.is_empty();
        let exports_dir = self.exports_dir();
        let mut close = false;
        let mut do_export = false;
        let mut open_folder = false;

        egui::Window::new("Export PNG")
            .collapsible(false)
            .resizable(false)
            .anchor(egui::Align2::CENTER_CENTER, Vec2::ZERO)
            .default_width(340.0)
            .show(ctx, |ui| {
                ui.add_space(4.0);
                ui.horizontal(|ui| {
                    ui.label("Area:");
                    let full_btn = ui.add(pill_button(
                        "Full Canvas",
                        modal.scope == ExportScope::FullCanvas,
                    ));
                    if full_btn.clicked() {
                        modal.scope = ExportScope::FullCanvas;
                        full_btn.surrender_focus();
                    }
                    let sel_btn = ui.add_enabled(
                        has_selection,
                        pill_button("Selection", modal.scope == ExportScope::Selection),
                    );
                    if sel_btn.clicked() {
                        modal.scope = ExportScope::Selection;
                        sel_btn.surrender_focus();
                    }
                });

                ui.add_space(6.0);
                ui.horizontal(|ui| {
                    ui.label("Resolution:");
                    for (label, s) in [("1×", 1.0), ("2× (Hi-Res)", 2.0), ("3×", 3.0)] {
                        let b = ui.add(pill_button(label, (modal.scale - s).abs() < 0.05));
                        if b.clicked() {
                            modal.scale = s;
                            b.surrender_focus();
                        }
                    }
                });

                ui.add_space(6.0);
                ui.checkbox(&mut modal.include_grid, "Include dot grid");

                ui.add_space(6.0);
                ui.label(
                    egui::RichText::new("Filename:")
                        .font(FontId::proportional(11.5))
                        .color(Color32::from_rgb(148, 160, 180)),
                );
                ui.add(
                    egui::TextEdit::singleline(&mut modal.filename).desired_width(f32::INFINITY),
                );
                ui.label(
                    egui::RichText::new(format!("Saves to: {}", exports_dir.display()))
                        .font(FontId::monospace(10.0))
                        .color(Color32::from_rgb(100, 112, 132)),
                );

                ui.add_space(10.0);
                ui.horizontal(|ui| {
                    let cancel = ui.add(pill_button("Cancel", false));
                    if cancel.clicked() {
                        close = true;
                        cancel.surrender_focus();
                    }
                    let open_btn = ui.add(pill_button("Open Folder", false));
                    if open_btn.clicked() {
                        open_folder = true;
                        open_btn.surrender_focus();
                    }
                    let exp = ui.add(pill_button("Export PNG", true));
                    if exp.clicked() || ui.input(|i| i.key_pressed(egui::Key::Enter)) {
                        do_export = true;
                        close = true;
                        exp.surrender_focus();
                    }
                });
            });

        if open_folder {
            let _ = std::fs::create_dir_all(&exports_dir);
            let _ = std::process::Command::new("explorer")
                .arg(&exports_dir)
                .spawn();
        }
        if do_export {
            let stem = modal
                .filename
                .trim()
                .strip_suffix(".png")
                .or_else(|| modal.filename.trim().strip_suffix(".PNG"))
                .unwrap_or(modal.filename.trim());
            let clean = sanitize_name(stem);
            let dest = exports_dir.join(format!("{clean}.png"));
            self.pending_export_request = Some((dest, modal.scope, modal.scale, modal.include_grid));
        }
        if close {
            self.close_export_modal();
        } else {
            self.export_modal = Some(modal);
        }
    }

    /// Builds the HUD, syncs ink to the GPU, and renders either to the swapchain or a PNG.
    fn draw_frame(&mut self, png_path: Option<&std::path::Path>) {
        // Skip UI construction, stroke previews and GPU synchronization while hidden.
        // Offscreen verification is intentionally allowed for an invisible window.
        if png_path.is_none() && !self.can_draw() {
            self.suspend_rendering();
            return;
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
        let full_output = self.egui_ctx.clone().run_ui(raw_input, |ui| {
            self.build_hud(ui, &gpu_label);
        });
        if png_path.is_none() {
            let delay = full_output
                .viewport_output
                .get(&egui::ViewportId::ROOT)
                .map_or(Duration::MAX, |output| output.repaint_delay);
            self.repaint_deadline = repaint_deadline(Instant::now(), delay);
        }

        if png_path.is_none()
            && let (Some(window), Some(egui_state)) = (&self.window, &mut self.egui_state)
        {
            egui_state.handle_platform_output(window, full_output.platform_output.clone());
        }

        if let Some((dest, scope, scale, include_grid)) = self.pending_export_request.take() {
            self.execute_export_png(&dest, scope, scale, include_grid);
        }

        let Some(renderer) = &mut self.renderer else { return };
        if self.view == AppView::Gallery && png_path.is_none() {
            match renderer.render_ui_only(
                self.scale_factor,
                [9.0 / 255.0, 9.0 / 255.0, 11.0 / 255.0],
                &self.egui_ctx,
                full_output,
            ) {
                Ok(()) => {
                    self.surface_recovery_retries = 0;
                }
                Err(wgpu::CurrentSurfaceTexture::Lost | wgpu::CurrentSurfaceTexture::Outdated) => {
                    if let Some(window) = &self.window {
                        let s = window.inner_size();
                        renderer.resize(s.width, s.height);
                    }
                    if self.surface_recovery_retries < 3 && self.can_draw() {
                        self.surface_recovery_retries += 1;
                        self.request_redraw();
                    }
                }
                Err(wgpu::CurrentSurfaceTexture::Timeout) => {}
                Err(wgpu::CurrentSurfaceTexture::Occluded) => {}
                Err(err) => eprintln!("surface error: {err:?}"),
            }
            return;
        }
        if self.view == AppView::Canvas {
            renderer.sync_document(&mut self.doc, &self.camera);
        }

        let live: Option<InkStroke> = self
            .builder
            .as_ref()
            .map(|b| b.preview())
            .or_else(|| self.shape_builder.as_ref().map(|b| b.preview()));
        if let Some(t) = &mut self.transform {
            t.ensure_preview();
        }
        if let Some(e) = &mut self.eraser {
            e.ensure_preview();
        }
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
            bg_rgb: self.canvas_bg.rgb(),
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
            Ok(()) => {
                self.surface_recovery_retries = 0;
            }
            Err(wgpu::CurrentSurfaceTexture::Lost | wgpu::CurrentSurfaceTexture::Outdated) => {
                if let Some(window) = &self.window {
                    let s = window.inner_size();
                    renderer.resize(s.width, s.height);
                }
                if self.surface_recovery_retries < 3 && self.can_draw() {
                    self.surface_recovery_retries += 1;
                    self.request_redraw();
                }
            }
            Err(wgpu::CurrentSurfaceTexture::Timeout) => {}
            Err(wgpu::CurrentSurfaceTexture::Occluded) => {}
            Err(err) => eprintln!("surface error: {err:?}"),
        }
    }

    fn run_stress_benchmark(&mut self, stress_strokes: usize, stress_images: usize) {
        let mut lines = Vec::new();
        lines.push(format!(
            "Etch M6 Stress Benchmark ({} strokes + {} 800x500 images)",
            group_thousands(stress_strokes),
            stress_images
        ));
        lines.push("=".repeat(68));

        // 1. Measure stroke + image generation & R-tree build time.
        let gen_t0 = Instant::now();
        self.doc.generate_stress(DVec2::ZERO, stress_strokes);
        let side = ((stress_strokes.max(10_000)) as f64).sqrt() * 40.0;
        self.doc
            .generate_stress_images(DVec2::ZERO, stress_images, side);
        let gen_ms = gen_t0.elapsed().as_secs_f64() * 1000.0;
        let doc_ram_mb = self.doc.estimated_ram_bytes() as f64 / (1024.0 * 1024.0);
        lines.push(format!(
            "Generation + R-tree build: {gen_ms:.1} ms | Doc RAM: {doc_ram_mb:.1} MB"
        ));

        let Some(renderer) = self.renderer.as_mut() else {
            return;
        };

        let mut measure_zoom = |zoom: f64, label: &str| {
            self.camera.zoom = zoom;
            self.camera.center = DVec2::ZERO;
            let sync_t0 = Instant::now();
            renderer.sync_document(&mut self.doc, &self.camera);
            let sync_ms = sync_t0.elapsed().as_secs_f64() * 1000.0;

            let scene = Scene {
                camera: &self.camera,
                scale_factor: self.scale_factor,
                grid_enabled: self.grid_enabled,
                bg_rgb: self.canvas_bg.rgb(),
                doc: &self.doc,
                live: None,
                hidden_ids: &self.empty_hidden,
                preview_strokes: &[],
                preview_images: &[],
            };

            // Warmup frames
            for _ in 0..2 {
                let _ = renderer.benchmark_frame(&scene);
            }

            let mut samples_ms = Vec::with_capacity(30);
            for _ in 0..30 {
                let dt = renderer.benchmark_frame(&scene);
                samples_ms.push(dt.as_secs_f64() * 1000.0);
            }
            samples_ms.sort_by(|a, b| a.total_cmp(b));
            let avg_ms = samples_ms.iter().sum::<f64>() / samples_ms.len() as f64;
            let p50_ms = samples_ms[samples_ms.len() / 2];
            let p95_idx = ((samples_ms.len() as f64 * 0.95).ceil() as usize).saturating_sub(1);
            let p95_ms = samples_ms[p95_idx.min(samples_ms.len() - 1)];

            let stats = renderer.stats();
            let rss_mb = process_working_set_bytes() as f64 / (1024.0 * 1024.0);
            let ink_vram_mb = stats.ink_vram_bytes as f64 / (1024.0 * 1024.0);
            let img_vram_mb = stats.image_vram_bytes as f64 / (1024.0 * 1024.0);

            lines.push(format!(
                "[{label}] sync {sync_ms:.1} ms | avg {avg_ms:.2} ms | p50 {p50_ms:.2} ms | p95 {p95_ms:.2} ms"
            ));
            lines.push(format!(
                "  visible: {}/{} strokes, {}/{} imgs | draws: {} | GPU pts: {}",
                group_thousands(stats.visible_strokes),
                group_thousands(self.doc.len()),
                stats.visible_images,
                self.doc.image_count(),
                stats.draw_calls,
                group_thousands(stats.gpu_points),
            ));
            lines.push(format!(
                "  VRAM: ink {ink_vram_mb:.1} MB, {} img tex ({img_vram_mb:.1} MB) | Process RSS: {rss_mb:.1} MB",
                stats.cached_textures
            ));
        };

        // 2. 100% zoom
        measure_zoom(1.0, "100% zoom");
        // 3. 15% zoom
        measure_zoom(0.15, "15% zoom");

        // 4. .etch v2 cold save, warm save, full load
        let tmp_path =
            std::env::temp_dir().join(format!("etch_m6_bench_{}.etch", std::process::id()));
        let snap = EtchSnapshot::capture(
            &self.doc,
            &self.camera,
            self.canvas_bg,
            self.grid_enabled,
            unix_now_secs(),
        );
        let t_cold = Instant::now();
        let cold_res = save_etch_atomic(&tmp_path, &snap);
        let cold_ms = t_cold.elapsed().as_secs_f64() * 1000.0;
        let file_mb = std::fs::metadata(&tmp_path)
            .map(|m| m.len() as f64 / (1024.0 * 1024.0))
            .unwrap_or(0.0);

        let t_warm = Instant::now();
        let warm_res = save_etch_atomic(&tmp_path, &snap);
        let warm_ms = t_warm.elapsed().as_secs_f64() * 1000.0;

        let t_load = Instant::now();
        let load_res = load_etch(&tmp_path);
        let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;

        let _ = std::fs::remove_file(&tmp_path);

        match (cold_res, warm_res, load_res) {
            (Ok(()), Ok(()), Ok(loaded)) => {
                lines.push(format!(
                    ".etch v2: cold save {cold_ms:.1} ms | warm save {warm_ms:.1} ms | load {load_ms:.1} ms | size {file_mb:.2} MB ({} strokes, {} imgs)",
                    group_thousands(loaded.doc.len()),
                    loaded.doc.image_count()
                ));
            }
            (c, w, l) => {
                lines.push(format!(
                    ".etch v2 error: cold={c:?} warm={w:?} load={}",
                    l.err().unwrap_or_default()
                ));
            }
        }

        let report = lines.join("\n");
        eprintln!("{report}");
        if let Some(out_path) = &self.startup.bench_out {
            if let Some(parent) = out_path.parent() {
                let _ = std::fs::create_dir_all(parent);
            }
            if let Err(err) = std::fs::write(out_path, &report) {
                eprintln!("Failed to write benchmark output to {}: {err}", out_path.display());
            }
        }
    }
}

impl EtchApp {
    /// Pumps queued Raw HID touchpad snapshots and applies any pan/zoom/tap actions.
    /// Returns `true` if the camera moved, an action fired, or inertia is animating.
    fn pump_raw_touchpad(&mut self) -> bool {
        if !self.canvas_accepts_touchpad_gestures() {
            self.reset_touchpad_gestures();
            return false;
        }
        let allow_zoom = !self.zoom_locked;
        let anchor = self.cursor_pos.unwrap_or(self.camera.viewport * 0.5);
        let mut moved = false;
        let mut tp_actions = Vec::new();
        let mut animating = false;
        if let Some(raw_tp) = &mut self.raw_touchpad {
            let upd = raw_tp.update(&mut self.camera, anchor, self.scale_factor, allow_zoom);
            moved = upd.moved;
            tp_actions = upd.actions;
            animating = raw_tp.is_animating();
        }
        let had_actions = !tp_actions.is_empty();
        for action in tp_actions {
            match action {
                TouchpadAction::Undo => {
                    if self.undo_checked() {
                        self.set_toast("Undo");
                    }
                }
                TouchpadAction::Redo => {
                    if self.redo_checked() {
                        self.set_toast("Redo");
                    }
                }
            }
        }
        moved || had_actions || animating
    }

    fn handle_pen_event(&mut self, event: PenEvent) {
        if !self.can_draw() {
            return;
        }
        self.last_pen_dt_secs = event.dt_secs;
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

        // In Gallery or modal view, forward all pen events directly to egui.
        if self.view == AppView::Gallery || self.export_modal.is_some() {
            if event.phase == PenPhase::Hover
                && let Some(prev) = self.last_cursor_pos
                && (current - prev).length_squared() < 0.25
            {
                return;
            }
            self.cursor_pos = Some(current);
            self.last_cursor_pos = Some(current);
            match event.phase {
                PenPhase::Hover | PenPhase::Move => forward_move_to_egui(&mut self.egui_state),
                PenPhase::Down => {
                    forward_move_to_egui(&mut self.egui_state);
                    forward_btn_to_egui(&mut self.egui_state, true);
                }
                PenPhase::Up | PenPhase::Cancel => {
                    forward_move_to_egui(&mut self.egui_state);
                    forward_btn_to_egui(&mut self.egui_state, false);
                }
            }
            self.request_redraw();
            return;
        }

        match event.phase {
            PenPhase::Hover => {
                let entered = self.cursor_pos.is_none();
                let prev = self.last_cursor_pos.unwrap_or(current);
                let delta = current - prev;
                if !entered && delta.length_squared() < 0.25 {
                    return;
                }
                self.cursor_pos = Some(current);
                self.last_cursor_pos = Some(current);
                forward_move_to_egui(&mut self.egui_state);
                self.update_wheel_popup_hover(current);
                if entered
                    || (self.tool == ActiveTool::Lasso && !self.selection.is_empty())
                    || self.tool == ActiveTool::Select
                {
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
                self.last_pen_pressure = event.pressure;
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

                if self.ui.wheel_popup.is_some() {
                    self.ui.wheel_popup = None;
                    self.update_cursor_icon();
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
                self.last_pen_pressure = event.pressure;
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
                self.last_pen_pressure = event.pressure;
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
}

impl ApplicationHandler<AppEvent> for EtchApp {
    fn user_event(&mut self, _event_loop: &ActiveEventLoop, event: AppEvent) {
        match event {
            AppEvent::SaveCompleted => {
                self.tick_autosave();
            }
            AppEvent::GalleryScanCompleted => {
                if self.gallery.poll_async_refresh() && self.view == AppView::Gallery {
                    self.request_redraw();
                }
            }
            AppEvent::TouchpadInput => {
                if self.pump_raw_touchpad() && self.can_draw() {
                    self.request_redraw();
                }
            }
            AppEvent::Pen(e) => {
                self.handle_pen_event(e);
            }
            AppEvent::PenBatch(batch) => {
                for e in batch {
                    self.handle_pen_event(e);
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
            .with_decorations(false)
            .with_theme(Some(winit::window::Theme::Dark))
            // Always start hidden and defer maximization until the first dark GPU frame is
            // presented. In winit 0.30 on Windows, `with_maximized(true)` calls ShowWindow
            // during creation and reveals a blank white surface before wgpu finishes init.
            .with_visible(false)
            .with_inner_size(LogicalSize::new(1440.0, 900.0))
            .with_min_inner_size(LogicalSize::new(640.0, 400.0));
        if let Some(icon) = crate::icon::window_icon() {
            attrs = attrs.with_window_icon(Some(icon.clone()));
            #[cfg(windows)]
            {
                use winit::platform::windows::WindowAttributesExtWindows;
                attrs = attrs.with_taskbar_icon(Some(icon));
            }
        }
        let headless = self.startup.screenshot_path.is_some()
            || self.startup.benchmark_stress
            || self.startup.export_png_path.is_some();

        let window = Arc::new(
            event_loop
                .create_window(attrs)
                .expect("failed to create window"),
        );
        win_pen::prepare_dark_window(&window);

        self.scale_factor = window.scale_factor();
        let inner = window.inner_size();
        self.window_size = (inner.width, inner.height);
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

        if !headless {
            win_pen::install(&window, self.pen_proxy.clone());
            self.raw_touchpad = Some(RawTouchpad::new(&window));
            self.touchpad = TouchpadController::new(&window);
        }

        self.window = Some(window);
        self.renderer = Some(renderer);
        self.egui_state = Some(egui_state);

        if self.startup.benchmark_stress {
            let stress_strokes = if self.startup.stress > 0 {
                self.startup.stress
            } else {
                100_000
            };
            let stress_images = if self.startup.stress_images > 0 {
                self.startup.stress_images
            } else {
                50
            };
            self.run_stress_benchmark(stress_strokes, stress_images);
            event_loop.exit();
            return;
        }

        let is_transient_demo = self.startup.demo
            || self.startup.demo_m2
            || self.startup.demo_m3
            || self.startup.stress > 0
            || self.startup.stress_images > 0;

        if self.startup.demo_gallery {
            // Never wipe an existing user library root; always populate a fresh subdirectory.
            let base = self
                .startup
                .library_root
                .clone()
                .unwrap_or_else(std::env::temp_dir);
            let root = base.join(format!("etch_demo_gallery_{}", std::process::id()));
            if let Err(err) = populate_demo_gallery(&root) {
                eprintln!("[etch] demo gallery skipped: {err}");
            }
            self.library_root = root.clone();
            self.gallery = GalleryState::new(root.clone());
            self.gallery.selected_folder = Some(root.join("Gate CSE"));
            self.gallery.refresh();
            self.view = AppView::Gallery;
        } else if let Some(open_path) = self.startup.open_path.clone() {
            if let Err(err) = self.open_canvas_from_path(&open_path) {
                self.gallery.refresh();
                self.view = AppView::Gallery;
                self.set_toast(err);
            }
        } else if is_transient_demo {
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
            if self.startup.stress_images > 0 {
                let side = ((self.startup.stress.max(10_000)) as f64).sqrt() * 40.0;
                self.doc
                    .generate_stress_images(DVec2::ZERO, self.startup.stress_images, side);
            }
        } else {
            // Normal local-first library startup
            let _ = ensure_library_root(&self.library_root);
            let lib_state = load_library_state(&self.library_root);
            if let Some(last_folder) = lib_state.last_folder {
                self.gallery.selected_folder = Some(last_folder);
            }

            if self.startup.start_in_gallery {
                self.gallery.refresh();
                self.view = AppView::Gallery;
            } else if let Some(last_canvas) = lib_state.last_canvas
                && self.open_canvas_from_path(&last_canvas).is_ok()
            {
                // Restored last canvas + exact camera + background directly; defer Gallery scan.
            } else {
                // Find most recently updated canvas across folders, or create default General/Untitled.etch.
                let mut most_recent: Option<(u64, PathBuf)> = None;
                for folder in list_folders(&self.library_root) {
                    if let Some(first) = list_canvases(&folder.path, SortMode::UpdatedDesc).first()
                        && most_recent
                            .as_ref()
                            .is_none_or(|(ts, _)| first.meta.modified_secs > *ts)
                    {
                        most_recent = Some((first.meta.modified_secs, first.path.clone()));
                    }
                }
                let mut open_err: Option<String> = None;
                if let Some((_, path)) = most_recent {
                    if let Err(err) = self.open_canvas_from_path(&path) {
                        open_err = Some(err);
                    }
                } else {
                    let default_folder = self.library_root.join("General");
                    match create_new_canvas(&default_folder, "Untitled", self.canvas_bg) {
                        Ok(path) => {
                            if let Err(err) = self.open_canvas_from_path(&path) {
                                open_err = Some(err);
                            }
                        }
                        Err(err) => {
                            open_err = Some(err);
                        }
                    }
                }
                if self.active_canvas_path.is_none() {
                    self.gallery.refresh();
                    self.view = AppView::Gallery;
                    if let Some(err) = open_err {
                        self.set_toast(format!("Could not open canvas: {err}"));
                    }
                }
            }
        }

        if let Some(wheel) = self.startup.wheel {
            self.ui.wheel_pinned = wheel;
        }
        if self.startup.color_picker {
            self.ui.color_picker_open = true;
        }
        if self.startup.collapsed {
            self.ui.palette_collapsed = true;
        }
        if let Some(bg) = self.startup.bg.as_deref() {
            self.canvas_bg = match bg.to_ascii_lowercase().as_str() {
                "slate" | "ahmni" => CanvasBg::AhmniSlate,
                "charcoal" | "gray" => CanvasBg::Charcoal,
                _ => CanvasBg::PitchBlack,
            };
        }
        if let Some(pct) = self.startup.zoom_percent {
            let center = self.camera.viewport * 0.5;
            self.camera.zoom_at(center, pct / 100.0);
        }
        if self.startup.fit {
            self.zoom_to_fit();
        }
        self.update_window_title();
        self.update_cursor_icon();
        self.sync_touchpad_mode();

        // `--export-png <path>`: export clean high-res PNG of canvas and exit.
        if let Some(exp_path) = self.startup.export_png_path.clone() {
            self.execute_export_png(&exp_path, ExportScope::FullCanvas, 2.0, false);
            if self.startup.screenshot_path.is_none() {
                event_loop.exit();
                return;
            }
        }

        // `--screenshot <path>`: render two frames offscreen (egui finishes font/layout init on
        // frame 1) and write the exact GPU output to PNG.
        if let Some(path) = self.startup.screenshot_path.clone() {
            for _ in 0..2 {
                self.draw_frame(Some(&path));
            }
            event_loop.exit();
            return;
        }

        // Interactive reveal: present our dark intro frame onto the swapchain while the window
        // is still hidden, then maximize and show it so Windows never flashes white.
        if !headless {
            self.startup_intro = Some(StartupIntro::new_pending());
            self.draw_frame(None);
            if let Some(window) = &self.window {
                window.set_maximized(true);
                window.set_visible(true);
                window.focus_window();
            }
            if let Some(intro) = &mut self.startup_intro {
                intro.mark_revealed();
            }
        }

        self.request_redraw();
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        _window_id: WindowId,
        event: WindowEvent,
    ) {
        if let Some(intro) = &mut self.startup_intro
            && matches!(
                event,
                WindowEvent::MouseInput {
                    state: ElementState::Pressed,
                    ..
                } | WindowEvent::KeyboardInput { .. }
            )
        {
            intro.dismiss_early();
        }
        self.sync_touchpad_mode();

        // In Touchscreen Pad mode, swallow Windows-synthesized mouse cursor moves and
        // tap-clicks / right-clicks emitted by the touchpad while a raw finger is down (or
        // within the brief post-lift grace window). Huion pen (`AppEvent::Pen`) and external
        // mouse drags remain completely unaffected.
        if self.canvas_accepts_touchpad_gestures()
            && self.touchscreen_pad
            && self
                .raw_touchpad
                .as_ref()
                .is_some_and(|rt| rt.suppress_mouse_events())
        {
            let active_mouse_drag =
                self.drag_action != DragAction::None && self.active_touch_id.is_none();
            let swallow = match &event {
                WindowEvent::CursorMoved { .. } => !active_mouse_drag,
                WindowEvent::MouseInput { state, .. } => {
                    !active_mouse_drag || *state == ElementState::Pressed
                }
                _ => false,
            };
            if swallow {
                return;
            }
        }

        // Forward events to egui first so HUD clicks never leak to the canvas.
        // Never forward Space or Tab to egui when it isn't editing text, so egui cannot steal focus.
        let skip_egui_key = matches!(
            &event,
            WindowEvent::KeyboardInput { event: ke, .. }
                if !self.egui_ctx.egui_wants_keyboard_input()
                    && (is_space_key(ke)
                        || matches!(ke.physical_key, PhysicalKey::Code(KeyCode::Tab))
                        || matches!(ke.logical_key, Key::Named(NamedKey::Tab)))
        );
        let mut egui_consumed = false;
        let mut egui_repaint = false;
        if !skip_egui_key
            && let (Some(window), Some(egui_state)) = (&self.window, &mut self.egui_state)
        {
            let response = egui_state.on_window_event(window, &event);
            egui_consumed = response.consumed;
            egui_repaint = should_redraw_after_event(&event, response.repaint);
        }
        if egui_repaint {
            self.request_redraw();
        }

        if self.should_close {
            self.persist_library_state();
            event_loop.exit();
            return;
        }

        match event {
            WindowEvent::CloseRequested => {
                if let Err(err) = self.flush_if_dirty_or_in_flight() {
                    self.set_toast(format!("Save failed — close cancelled: {err}"));
                    self.request_redraw();
                } else {
                    self.persist_library_state();
                    event_loop.exit();
                }
            }
            WindowEvent::Resized(new_size) => {
                self.window_size = (new_size.width, new_size.height);
                self.camera.set_viewport(new_size.width, new_size.height);
                if let Some(renderer) = &mut self.renderer {
                    renderer.resize(new_size.width, new_size.height);
                }
                if let Some(touchpad) = &mut self.touchpad {
                    touchpad.resize(new_size.width, new_size.height);
                }
                if self.can_draw() {
                    self.request_redraw();
                } else {
                    self.suspend_rendering();
                }
            }
            WindowEvent::Occluded(occluded) => {
                self.window_occluded = occluded;
                if self.can_draw() {
                    self.request_redraw();
                } else {
                    self.suspend_rendering();
                }
            }
            WindowEvent::ScaleFactorChanged { scale_factor, .. } => {
                self.scale_factor = scale_factor;
                self.request_redraw();
            }
            WindowEvent::Focused(true) => {
                self.window_focused = true;
                self.sync_touchpad_mode();
            }
            WindowEvent::Focused(false) => {
                // Never leave a half-drawn stroke, drag, stuck spring-pan, or touchpad gesture when alt-tabbing away.
                self.window_focused = false;
                self.sync_touchpad_mode();
                self.end_primary_action(None, true);
                self.reset_touchpad_gestures();
                self.active_touch_id = None;
                self.pen_down_on_ui = false;
                self.space_held = false;
                self.space_panned = false;
                self.zoom_key_held = false;
                if let Some(prev) = self
                    .revert_tool_after_drag
                    .take()
                    .or_else(|| self.temp_tool.take().map(|t| t.prev_tool))
                {
                    self.select_tool(prev);
                }
                self.temp_tool = None;
                self.ui.wheel_popup = None;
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
                if self.view == AppView::Canvas && self.export_modal.is_none() {
                    if path
                        .extension()
                        .and_then(|e| e.to_str())
                        .is_some_and(|e| e.eq_ignore_ascii_case("etch"))
                    {
                        if let Err(err) = self.open_canvas_from_path(&path) {
                            self.set_toast(err);
                        }
                    } else {
                        self.drop_image_file(&path);
                    }
                }
                self.request_redraw();
            }
            WindowEvent::KeyboardInput { event, .. } => {
                let pressed = event.state == ElementState::Pressed;

                // In Gallery or Export modal, let egui handle text input; only intercept Escape.
                if self.view == AppView::Gallery {
                    if pressed
                        && !event.repeat
                        && resolve_key_code(&event) == Some(KeyCode::Escape)
                    {
                        if self.gallery.has_modal_open() {
                            self.gallery.close_modal();
                        } else if self.active_canvas_path.is_some() {
                            self.view = AppView::Canvas;
                            self.update_window_title();
                            self.update_cursor_icon();
                        }
                        self.request_redraw();
                    }
                    return;
                }
                if self.ui.renaming_title.is_some() {
                    return;
                }
                if self.export_modal.is_some() {
                    if pressed
                        && !event.repeat
                        && resolve_key_code(&event) == Some(KeyCode::Escape)
                    {
                        self.close_export_modal();
                        self.request_redraw();
                    }
                    return;
                }

                // Match Space via BOTH physical_key and logical_key: tablet drivers (like Huion)
                // inject synthetic keys with scancode 0, which winit exposes only via logical_key.
                if is_space_key(&event) {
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
                let alt = self.modifiers.alt_key();
                if alt && pressed {
                    return;
                }

                if let Some(code) = resolve_key_code(&event) {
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
                        KeyCode::KeyG if ctrl && pressed && !event.repeat => {
                            if shift {
                                self.ungroup_selected();
                            } else {
                                self.group_selected();
                            }
                        }
                        KeyCode::KeyF if ctrl && pressed && !event.repeat => {
                            self.ungroup_selected();
                        }
                        KeyCode::KeyS if ctrl && pressed && !event.repeat => {
                            if self.active_canvas_path.is_some() {
                                self.flush_save_now(false, true);
                            }
                        }
                        KeyCode::KeyE if ctrl && shift && pressed && !event.repeat => {
                            self.open_export_modal();
                        }
                        KeyCode::Delete | KeyCode::Backspace if pressed && !event.repeat => {
                            self.delete_selected();
                        }
                        KeyCode::Escape if pressed && !event.repeat => {
                            if self.ui.wheel_popup.take().is_some() {
                                self.update_cursor_icon();
                                self.request_redraw();
                            } else if self.ui.color_picker_open {
                                self.ui.color_picker_open = false;
                                self.request_redraw();
                            } else if !self.selection.is_empty() {
                                self.commit_wheel_transform_if_any();
                                if self.multi_lasso {
                                    self.selection.clear_undoable();
                                } else {
                                    self.selection.clear();
                                }
                                self.reset_multi_bar_state();
                                self.last_lasso_tap = None;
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
                        // 1–8: Instant preset slots
                        KeyCode::Digit1
                        | KeyCode::Digit2
                        | KeyCode::Digit3
                        | KeyCode::Digit4
                        | KeyCode::Digit5
                        | KeyCode::Digit6
                        | KeyCode::Digit7
                        | KeyCode::Digit8
                            if !ctrl && pressed && !event.repeat =>
                        {
                            let idx = match code {
                                KeyCode::Digit1 => 0,
                                KeyCode::Digit2 => 1,
                                KeyCode::Digit3 => 2,
                                KeyCode::Digit4 => 3,
                                KeyCode::Digit5 => 4,
                                KeyCode::Digit6 => 5,
                                KeyCode::Digit7 => 6,
                                _ => 7,
                            };
                            self.ui.wheel_popup = None;
                            self.select_preset(idx);
                        }
                        // C: Toggle Copic perceptual color wheel
                        KeyCode::KeyC if !ctrl && pressed && !event.repeat => {
                            self.ui.color_picker_open = !self.ui.color_picker_open;
                            self.request_redraw();
                        }
                        // \: Collapse / expand Justin Sung compact palette
                        KeyCode::Backslash if !ctrl && !alt && pressed && !event.repeat => {
                            self.ui.palette_collapsed = !self.ui.palette_collapsed;
                            self.request_redraw();
                        }
                        // X: Context mode toggle (Eraser Stroke<->Slice, Lasso Free<->Box; Shift+X: Partial<->Full)
                        KeyCode::KeyX if !ctrl && pressed && !event.repeat => {
                            match self.tool {
                                ActiveTool::Eraser => self.apply_ui_action(UiAction::ToggleEraserMode),
                                ActiveTool::Lasso => {
                                    if shift {
                                        self.apply_ui_action(UiAction::ToggleLassoHitMode);
                                    } else {
                                        self.apply_ui_action(UiAction::ToggleLassoMode);
                                    }
                                }
                                ActiveTool::Shape => {
                                    self.shape_kind = match self.shape_kind {
                                        ShapeKind::Line => ShapeKind::Arrow,
                                        ShapeKind::Arrow => ShapeKind::Box,
                                        ShapeKind::Box => ShapeKind::Diamond,
                                        ShapeKind::Diamond => ShapeKind::Circle,
                                        ShapeKind::Circle => ShapeKind::Line,
                                    };
                                    self.request_redraw();
                                }
                                _ => {}
                            }
                        }
                        // O: Cycle Multi-Lasso transform mode (Local -> Orbit -> Rigid)
                        KeyCode::KeyO if !ctrl && pressed && !event.repeat => {
                            if self.tool == ActiveTool::Lasso
                                && (self.multi_lasso || self.selection.is_multi())
                            {
                                self.apply_ui_action(UiAction::ToggleMultiRotateMode);
                            }
                        }
                        KeyCode::KeyP if !ctrl && pressed && !event.repeat => {
                            self.temp_tool = None;
                            self.select_tool(ActiveTool::Pen);
                        }
                        KeyCode::KeyM if !ctrl && pressed && !event.repeat => {
                            self.temp_tool = None;
                            self.select_tool(ActiveTool::Highlighter);
                        }
                        KeyCode::KeyR if !ctrl && pressed && !event.repeat => {
                            self.temp_tool = None;
                            self.select_tool(ActiveTool::Shape);
                        }
                        // E: Smart tap-vs-hold Eraser
                        KeyCode::KeyE if !ctrl => {
                            if pressed && !event.repeat {
                                if self.tool != ActiveTool::Eraser {
                                    self.temp_tool = Some(TempToolKey {
                                        key: KeyCode::KeyE,
                                        prev_tool: self.tool,
                                        pressed_at: Instant::now(),
                                        used: false,
                                    });
                                    self.select_tool(ActiveTool::Eraser);
                                } else {
                                    // Tap E again while in Eraser: toggle back to Pen
                                    self.temp_tool = None;
                                    self.select_tool(ActiveTool::Pen);
                                }
                            } else if !pressed
                                && let Some(t) = self.temp_tool
                                && t.key == KeyCode::KeyE
                            {
                                self.temp_tool = None;
                                if t.used || t.pressed_at.elapsed().as_millis() >= 260 {
                                    if self.drag_action == DragAction::Erase {
                                        self.revert_tool_after_drag = Some(t.prev_tool);
                                    } else {
                                        self.select_tool(t.prev_tool);
                                    }
                                }
                            }
                        }
                        // V: Smart tap-vs-hold Basic Select pointer cursor (Ctrl+V still pastes images)
                        KeyCode::KeyV if !ctrl => {
                            if pressed && !event.repeat {
                                if self.tool != ActiveTool::Select {
                                    self.temp_tool = Some(TempToolKey {
                                        key: KeyCode::KeyV,
                                        prev_tool: self.tool,
                                        pressed_at: Instant::now(),
                                        used: false,
                                    });
                                    self.select_tool(ActiveTool::Select);
                                } else {
                                    // Tap V again while in Select: toggle back to Pen
                                    self.temp_tool = None;
                                    self.select_tool(ActiveTool::Pen);
                                }
                            } else if !pressed
                                && let Some(t) = self.temp_tool
                                && t.key == KeyCode::KeyV
                            {
                                self.temp_tool = None;
                                if t.used
                                    || (t.pressed_at.elapsed().as_millis() >= 260
                                        && self.selection.is_empty())
                                {
                                    if matches!(
                                        self.drag_action,
                                        DragAction::Lasso
                                            | DragAction::Transform
                                            | DragAction::SelectPending
                                    ) {
                                        self.revert_tool_after_drag = Some(t.prev_tool);
                                    } else {
                                        self.select_tool(t.prev_tool);
                                    }
                                }
                            }
                        }
                        // A (primary) / L (alias): Smart tap-vs-hold Single Lasso; Shift+A / Shift+L -> Multi-Lasso
                        KeyCode::KeyA | KeyCode::KeyL if !ctrl => {
                            if pressed && !event.repeat {
                                if shift {
                                    self.temp_tool = None;
                                    if self.tool == ActiveTool::Lasso && self.multi_lasso {
                                        self.select_tool(ActiveTool::Pen);
                                    } else {
                                        self.apply_ui_action(UiAction::SelectMultiLasso);
                                    }
                                } else if self.tool != ActiveTool::Lasso || self.multi_lasso {
                                    self.temp_tool = Some(TempToolKey {
                                        key: code,
                                        prev_tool: self.tool,
                                        pressed_at: Instant::now(),
                                        used: false,
                                    });
                                    self.activate_lasso_variant(false);
                                } else {
                                    // Tap A again while in Single Lasso: toggle back to Pen
                                    self.temp_tool = None;
                                    self.select_tool(ActiveTool::Pen);
                                }
                            } else if !pressed
                                && let Some(t) = self.temp_tool
                                && t.key == code
                            {
                                self.temp_tool = None;
                                if t.used
                                    || (t.pressed_at.elapsed().as_millis() >= 260
                                        && self.selection.is_empty())
                                {
                                    if matches!(
                                        self.drag_action,
                                        DragAction::Lasso | DragAction::Transform
                                    ) {
                                        self.revert_tool_after_drag = Some(t.prev_tool);
                                    } else {
                                        self.select_tool(t.prev_tool);
                                    }
                                }
                            }
                        }
                        // S: Dedicated Multi-Lasso shortcut (right next to A; tap again -> back to Pen)
                        KeyCode::KeyS if !ctrl && pressed && !event.repeat => {
                            self.temp_tool = None;
                            if self.tool == ActiveTool::Lasso && self.multi_lasso {
                                self.select_tool(ActiveTool::Pen);
                            } else {
                                self.apply_ui_action(UiAction::SelectMultiLasso);
                            }
                        }
                        KeyCode::BracketLeft if pressed => self.scale_width(1.0 / 1.15),
                        KeyCode::BracketRight if pressed => self.scale_width(1.15),
                        KeyCode::KeyH if !ctrl && pressed && !event.repeat => {
                            self.pan_mode_toggled = !self.pan_mode_toggled;
                            self.update_cursor_icon();
                            self.request_redraw();
                        }
                        KeyCode::KeyG if !ctrl && pressed && !event.repeat => {
                            self.grid_enabled = !self.grid_enabled;
                            self.request_redraw();
                        }
                        KeyCode::KeyT if !ctrl && pressed && !event.repeat => {
                            self.apply_ui_action(UiAction::ToggleTouchscreenPad);
                        }
                        KeyCode::KeyB if !ctrl && pressed && !event.repeat => {
                            self.apply_ui_action(UiAction::CycleCanvasBg);
                        }
                        // F: Zoom-to-fit whole map
                        KeyCode::KeyF if !ctrl && pressed && !event.repeat => {
                            self.zoom_to_fit();
                        }
                        KeyCode::Digit0 | KeyCode::Numpad0 | KeyCode::Home
                            if pressed && !event.repeat =>
                        {
                            self.camera.reset();
                            self.request_redraw();
                        }
                        KeyCode::Equal | KeyCode::NumpadAdd if pressed => {
                            if !self.zoom_locked {
                                let anchor = self.cursor_pos.unwrap_or(self.camera.viewport * 0.5);
                                self.camera.zoom_at(anchor, 1.2);
                                self.request_redraw();
                            }
                        }
                        KeyCode::Minus | KeyCode::NumpadSubtract if pressed => {
                            if !self.zoom_locked {
                                let anchor = self.cursor_pos.unwrap_or(self.camera.viewport * 0.5);
                                self.camera.zoom_at(anchor, 1.0 / 1.2);
                                self.request_redraw();
                            }
                        }
                        KeyCode::KeyN if pressed && !event.repeat && !ctrl => {
                            self.natural_ink = !self.natural_ink;
                            let label = if self.natural_ink {
                                "Natural Ink ON (subtle taper + pressure hint)"
                            } else {
                                "Pure Monoline ON (uniform width)"
                            };
                            self.set_toast(label);
                            self.request_redraw();
                        }
                        KeyCode::F1 if pressed && !event.repeat => {
                            self.show_hints = !self.show_hints;
                            self.request_redraw();
                        }
                        KeyCode::F3 if pressed && !event.repeat => {
                            self.show_telemetry = !self.show_telemetry;
                            self.request_redraw();
                        }
                        KeyCode::F11 if pressed && !event.repeat => {
                            self.apply_ui_action(UiAction::ToggleFullscreen);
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
                if self.view == AppView::Gallery || self.export_modal.is_some() {
                    return;
                }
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
                if state == ElementState::Pressed
                    && button == MouseButton::Left
                    && let Some(cp) = self.cursor_pos
                    && let Some(dir) = self.edge_resize_direction(cp)
                {
                    if let Some(window) = &self.window {
                        let _ = window.drag_resize_window(dir);
                    }
                    return;
                }
                if self.view == AppView::Gallery || self.export_modal.is_some() {
                    return;
                }
                if self.active_touch_id.is_some() {
                    return;
                }
                if egui_consumed && state == ElementState::Pressed {
                    return;
                }
                if state == ElementState::Pressed {
                    // Mouse input uses neutral pressure (0.5) so velocity taper still feels natural.
                    self.last_pen_pressure = 0.5;
                }

                match state {
                    ElementState::Pressed => {
                        if self.ui.wheel_popup.is_some() {
                            self.ui.wheel_popup = None;
                            self.update_cursor_icon();
                            self.request_redraw();
                            return;
                        }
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
                if self.view == AppView::Gallery || self.export_modal.is_some() {
                    self.cursor_pos = Some(DVec2::new(position.x, position.y));
                    self.last_cursor_pos = self.cursor_pos;
                    return;
                }
                if self.active_touch_id.is_some() {
                    return;
                }
                let current = DVec2::new(position.x, position.y);
                let entered = self.cursor_pos.is_none();
                let prev = self.last_cursor_pos.unwrap_or(current);
                let delta = current - prev;
                if !entered
                    && self.drag_action == DragAction::None
                    && !self.space_held
                    && delta.length_squared() < 0.25
                {
                    return;
                }

                let prev_hover_handle = if self.drag_action == DragAction::None {
                    self.hovered_transform_handle()
                } else {
                    None
                };
                let prev_hover_unit_head = if self.drag_action == DragAction::None
                    && self.tool == ActiveTool::Select
                {
                    self.hovered_select_unit()
                        .and_then(|(ids, _, _)| ids.first().copied())
                } else {
                    None
                };

                self.cursor_pos = Some(current);
                self.last_cursor_pos = Some(current);
                self.update_wheel_popup_hover(current);
                if entered
                    || (self.drag_action == DragAction::None
                        && (self.tool == ActiveTool::Select
                            || (self.tool == ActiveTool::Lasso && !self.selection.is_empty())))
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

                let hover_changed = self.drag_action == DragAction::None
                    && (self.hovered_transform_handle() != prev_hover_handle
                        || (self.tool == ActiveTool::Select
                            && self
                                .hovered_select_unit()
                                .and_then(|(ids, _, _)| ids.first().copied())
                                != prev_hover_unit_head));
                let draws_canvas_reticle = !self.pointer_over_ui
                    && (self.reticle_hides_os_cursor()
                        || matches!(self.tool, ActiveTool::Shape | ActiveTool::Lasso));
                let cursor_triggers_canvas_visuals = entered
                    || self.drag_action != DragAction::None
                    || self.space_held
                    || self.show_hints
                    || self.ui.wheel_popup.is_some()
                    || draws_canvas_reticle
                    || hover_changed
                    || self.is_pan_active()
                    || self.is_zoom_drag_modifier_active();
                if cursor_triggers_canvas_visuals {
                    self.request_redraw();
                }
            }
            WindowEvent::CursorLeft { .. } => {
                self.cursor_pos = None;
                self.update_cursor_icon();
                self.request_redraw();
            }
            WindowEvent::MouseWheel { delta, .. } => {
                if self.view == AppView::Gallery || self.export_modal.is_some() {
                    return;
                }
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
                    if !self.zoom_locked && dy.abs() > 1e-6 {
                        let anchor = self.cursor_pos.unwrap_or(self.camera.viewport * 0.5);
                        let factor = (dy * 0.0032 / scale).exp();
                        self.camera.zoom_at(anchor, factor);
                        self.request_redraw();
                    }
                } else if !self.selection.is_empty()
                    && self.drag_action == DragAction::None
                    && dy.abs() > 1e-6
                {
                    // Scroll wheel on an active selection:
                    // - Scroll         -> smooth uniform resize (bigger/smaller)
                    // - Shift + Scroll -> rotate (or Orbit upright in Multi-Lasso!)
                    // - Alt + Scroll   -> Spread / Condense spacing between Multi-Lasso chunks
                    let ticks = dy / (48.0 * scale);
                    if self.transform.is_none() {
                        self.transform = TransformSession::begin_wheel(
                            &self.selection,
                            &self.doc,
                            self.multi_rotate_mode,
                        );
                    }
                    if let Some(session) = &mut self.transform {
                        if self.modifiers.shift_key() {
                            session.apply_wheel_rotate(ticks * 7.5f64.to_radians());
                        } else if self.modifiers.alt_key() && session.is_multi() {
                            session.apply_wheel_spread((ticks * 0.08).exp());
                        } else {
                            session.apply_wheel_scale((ticks * 0.08).exp());
                        }
                        self.wheel_transform_deadline =
                            Some(Instant::now() + Duration::from_millis(380));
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
                if self.view == AppView::Gallery || self.export_modal.is_some() {
                    return;
                }
                if egui_consumed || self.zoom_locked {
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
                if !self.can_draw() {
                    self.suspend_rendering();
                    return;
                }
                let now = Instant::now();
                if let Some(deadline) =
                    frame_limit_deadline(self.max_fps, self.last_frame_instant, now)
                {
                    // Keep one pending redraw while input events continue to update the app.
                    self.deferred_frame_deadline = Some(deadline);
                    return;
                }
                self.deferred_frame_deadline = None;
                self.repaint_deadline = None;
                if let Some(deadline) = self.wheel_transform_deadline
                    && Instant::now() >= deadline
                {
                    self.commit_wheel_transform_if_any();
                }
                if self.canvas_accepts_touchpad_gestures() {
                    let allow_zoom = !self.zoom_locked;
                    let anchor = self.cursor_pos.unwrap_or(self.camera.viewport * 0.5);
                    // Pump Raw HID Precision Touchpad (works even while Huion pen hovers or draws!).
                    let mut tp_actions = Vec::new();
                    if let Some(raw_tp) = &mut self.raw_touchpad {
                        let upd = raw_tp.update(&mut self.camera, anchor, self.scale_factor, allow_zoom);
                        tp_actions = upd.actions;
                    }
                    for action in tp_actions {
                        match action {
                            TouchpadAction::Undo => {
                                if self.undo_checked() {
                                    self.set_toast("Undo");
                                }
                            }
                            TouchpadAction::Redo => {
                                if self.redo_checked() {
                                    self.set_toast("Redo");
                                }
                            }
                        }
                    }
                    // Pump Windows DirectManipulation fallback (touchscreen / non-HID touchpad).
                    if let Some(touchpad) = &mut self.touchpad {
                        touchpad.update(&mut self.camera, anchor, allow_zoom);
                    }
                } else {
                    // Discard any HID/DM touchpad snapshots accumulated while in Gallery or modals
                    // so stale pan/pinch/tap gestures never replay when returning to Canvas.
                    self.reset_touchpad_gestures();
                }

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
                if self.canvas_accepts_touchpad_gestures() && (dm_active || raw_active) {
                    self.request_redraw();
                }
            }
            _ => {}
        }
    }

    fn about_to_wait(&mut self, event_loop: &ActiveEventLoop) {
        if let Some(deadline) = self.wheel_transform_deadline
            && Instant::now() >= deadline
        {
            self.commit_wheel_transform_if_any();
        }
        if !self.can_draw() {
            self.suspend_rendering();
        } else {
            let now = Instant::now();
            let frame_due = self
                .deferred_frame_deadline
                .is_some_and(|deadline| now >= deadline);
            let repaint_due = self
                .repaint_deadline
                .is_some_and(|deadline| now >= deadline);
            if frame_due {
                self.deferred_frame_deadline = None;
            }
            if repaint_due {
                self.repaint_deadline = None;
            }
            if frame_due || repaint_due {
                self.request_redraw();
            }
        }
        let tp_expiry = if self.canvas_accepts_touchpad_gestures() {
            let dl = self
                .raw_touchpad
                .as_ref()
                .and_then(|rt| rt.next_expiry_deadline());
            if let Some(d) = dl
                && Instant::now() >= d
            {
                if self.pump_raw_touchpad() && self.can_draw() {
                    self.request_redraw();
                }
                self.raw_touchpad
                    .as_ref()
                    .and_then(|rt| rt.next_expiry_deadline())
            } else {
                dl
            }
        } else {
            None
        };
        let next_deadline = [
            self.tick_autosave(),
            self.wheel_transform_deadline,
            self.repaint_deadline,
            self.deferred_frame_deadline,
            tp_expiry,
        ]
        .into_iter()
        .flatten()
        .min();
        if let Some(deadline) = next_deadline {
            event_loop.set_control_flow(ControlFlow::WaitUntil(deadline));
        } else {
            event_loop.set_control_flow(ControlFlow::Wait);
        }
    }
}

fn frame_limit_deadline(limit: MaxFps, last_frame: Instant, now: Instant) -> Option<Instant> {
    let fps = limit.fps()?;
    let deadline = last_frame + Duration::from_secs_f64(1.0 / f64::from(fps));
    (now < deadline).then_some(deadline)
}

fn frame_is_drawable(occluded: bool, minimized: bool, size: (u32, u32)) -> bool {
    !occluded && !minimized && size.0 > 0 && size.1 > 0
}

fn should_redraw_after_event(event: &WindowEvent, repaint: bool) -> bool {
    // egui-winit reports `repaint: true` for RedrawRequested itself. Forwarding that
    // request back to winit creates a permanent render loop, even with ControlFlow::Wait.
    repaint && !matches!(event, WindowEvent::RedrawRequested)
}

fn repaint_deadline(now: Instant, delay: Duration) -> Option<Instant> {
    if delay == Duration::MAX {
        None
    } else {
        now.checked_add(delay)
    }
}

#[cfg(test)]
mod save_tracker_tests {
    use super::*;
    use crate::storage::SaveOutcome;

    fn marker(doc_rev: u64, cam_x: f64) -> SaveMarker {
        SaveMarker {
            doc_rev,
            camera_center: DVec2::new(cam_x, 0.0),
            camera_zoom: 1.0,
            canvas_bg: CanvasBg::PitchBlack,
            grid_enabled: true,
        }
    }

    #[test]
    fn enqueue_does_not_mark_clean_until_confirmed_and_failure_retries_with_backoff() {
        let mut tracker = SaveTracker::new();
        let path = PathBuf::from("test.etch");
        let t0 = Instant::now();
        tracker.reset_confirmed(marker(0, 0.0));

        // Document edit makes doc dirty; debounce schedules save.
        let m1 = marker(1, 0.0);
        assert!(tracker.is_doc_dirty(m1));
        assert!(matches!(
            tracker.plan_autosave(Some(&path), m1, false, t0),
            AutosavePlan::WaitUntil(_)
        ));
        assert_eq!(
            tracker.plan_autosave(Some(&path), m1, false, t0 + Duration::from_secs(2)),
            AutosavePlan::SaveNow
        );

        // Enqueueing must NOT advance confirmed markers!
        let gen1 = tracker.record_enqueue(path.clone(), m1, false);
        assert!(tracker.is_doc_dirty(m1));
        assert!(tracker.has_in_flight());
        // While gen1 is in flight for doc_rev=1, don't enqueue duplicate saves.
        assert_eq!(
            tracker.plan_autosave(Some(&path), m1, false, t0 + Duration::from_secs(3)),
            AutosavePlan::Idle
        );

        // Failure keeps doc dirty, clears in-flight, returns toast, and sets retry backoff.
        let t_fail = t0 + Duration::from_secs(3);
        let eff = tracker.on_outcome(
            &SaveOutcome {
                path: path.clone(),
                revision: gen1,
                result: Err("disk full".to_owned()),
            },
            Some(&path),
            t_fail,
        );
        assert!(!eff.invalidate_thumb);
        assert!(eff.toast.as_deref().is_some_and(|s| s.contains("disk full")));
        assert!(tracker.is_doc_dirty(m1));
        assert!(!tracker.has_in_flight());

        // Backoff waits ~2s before retrying, then immediately triggers SaveNow.
        assert!(matches!(
            tracker.plan_autosave(Some(&path), m1, false, t_fail + Duration::from_millis(500)),
            AutosavePlan::WaitUntil(_)
        ));
        assert_eq!(
            tracker.plan_autosave(Some(&path), m1, false, t_fail + Duration::from_secs(2)),
            AutosavePlan::SaveNow
        );

        // Second attempt succeeds -> confirmed advances and doc is now clean.
        let gen2 = tracker.record_enqueue(path.clone(), m1, true);
        let eff_ok = tracker.on_outcome(
            &SaveOutcome {
                path: path.clone(),
                revision: gen2,
                result: Ok(()),
            },
            Some(&path),
            t_fail + Duration::from_secs(3),
        );
        assert!(eff_ok.invalidate_thumb);
        assert_eq!(eff_ok.toast.as_deref(), Some("Saved"));
        assert!(!tracker.is_doc_dirty(m1));
        assert!(!tracker.is_any_dirty(true, m1));
        assert!(!tracker.has_in_flight());
    }

    #[test]
    fn camera_only_pan_does_not_trigger_background_autosave_but_remains_view_dirty() {
        let mut tracker = SaveTracker::new();
        let path = PathBuf::from("pan.etch");
        let t0 = Instant::now();
        tracker.reset_confirmed(marker(5, 0.0));

        // Panning camera changes view, NOT doc revision.
        let panned = marker(5, 420.0);
        assert!(!tracker.is_doc_dirty(panned));
        assert!(tracker.is_view_dirty(panned));
        assert!(tracker.is_any_dirty(true, panned));

        // Background autosave stays Idle even after long wait (no full `.etch` rewrite on pan).
        assert_eq!(
            tracker.plan_autosave(Some(&path), panned, false, t0),
            AutosavePlan::Idle
        );
        assert_eq!(
            tracker.plan_autosave(Some(&path), panned, false, t0 + Duration::from_secs(30)),
            AutosavePlan::Idle
        );
    }

    #[test]
    fn coalesced_save_outcome_retires_earlier_generations() {
        let mut tracker = SaveTracker::new();
        let path = PathBuf::from("coalesce.etch");
        let t0 = Instant::now();
        tracker.reset_confirmed(marker(0, 0.0));

        let m1 = marker(1, 0.0);
        let m2 = marker(2, 50.0);
        let _gen1 = tracker.record_enqueue(path.clone(), m1, false);
        let gen2 = tracker.record_enqueue(path.clone(), m2, false);

        // Worker coalesced gen1 + gen2 and only emits outcome for gen2.
        let eff = tracker.on_outcome(
            &SaveOutcome {
                path: path.clone(),
                revision: gen2,
                result: Ok(()),
            },
            Some(&path),
            t0,
        );
        assert!(eff.invalidate_thumb);
        assert!(!tracker.has_in_flight());
        assert!(!tracker.is_any_dirty(true, m2));
    }

    #[test]
    fn blocking_flush_reports_failure_when_dirty_save_fails() {
        let mut tracker = SaveTracker::new();
        let path = PathBuf::from("fail_close.etch");
        let t0 = Instant::now();
        tracker.reset_confirmed(marker(0, 0.0));

        let dirty = marker(1, 0.0);
        assert_eq!(
            tracker.plan_blocking_flush(Some(&path), dirty),
            FlushAction::EnqueueAndWait
        );
        let gen1 = tracker.record_enqueue(path.clone(), dirty, false);
        tracker.on_outcome(
            &SaveOutcome {
                path: path.clone(),
                revision: gen1,
                result: Err("permission denied".to_owned()),
            },
            Some(&path),
            t0,
        );

        // Save failed: document is still dirty and last_error is populated so close/switch aborts.
        assert!(tracker.is_any_dirty(true, dirty));
        assert_eq!(tracker.last_error(), Some("permission denied"));
    }

    #[test]
    fn pending_manual_save_reverted_view_state_flushes_reverted_state() {
        let mut tracker = SaveTracker::new();
        let path = PathBuf::from("revert_pan.etch");
        let t0 = Instant::now();
        let state_a = marker(1, 0.0);
        let state_b = marker(1, 500.0);
        tracker.reset_confirmed(state_a);

        // User pans A -> B, presses Ctrl+S (gen1 for B is in flight), then pans back to A.
        let gen1 = tracker.record_enqueue(path.clone(), state_b, true);

        // Phase 1 of blocking flush: current == A == old confirmed, but gen1 (B) is in flight -> WaitInFlight.
        assert_eq!(
            tracker.plan_blocking_flush(Some(&path), state_a),
            FlushAction::WaitInFlight
        );
        // gen1 finishes writing B to disk -> confirmed advances to B.
        tracker.on_outcome(
            &SaveOutcome {
                path: path.clone(),
                revision: gen1,
                result: Ok(()),
            },
            Some(&path),
            t0,
        );
        assert!(tracker.last_error().is_none());

        // Phase 2 re-check: current (A) now differs from newly confirmed (B) -> EnqueueAndWait!
        assert!(tracker.is_any_dirty(true, state_a));
        assert_eq!(
            tracker.plan_blocking_flush(Some(&path), state_a),
            FlushAction::EnqueueAndWait
        );
        let gen2 = tracker.record_enqueue(path.clone(), state_a, false);
        tracker.on_outcome(
            &SaveOutcome {
                path: path.clone(),
                revision: gen2,
                result: Ok(()),
            },
            Some(&path),
            t0 + Duration::from_millis(50),
        );

        assert!(!tracker.is_any_dirty(true, state_a));
        assert_eq!(
            tracker.plan_blocking_flush(Some(&path), state_a),
            FlushAction::Done
        );
    }

    #[test]
    fn grid_and_background_changes_trigger_autosave_unlike_camera_pan() {
        let mut tracker = SaveTracker::new();
        let path = PathBuf::from("bg_grid.etch");
        let t0 = Instant::now();
        let base = marker(2, 0.0);
        tracker.reset_confirmed(base);

        // Background change triggers debounced autosave.
        let mut bg_changed = base;
        bg_changed.canvas_bg = CanvasBg::AhmniSlate;
        assert!(matches!(
            tracker.plan_autosave(Some(&path), bg_changed, false, t0),
            AutosavePlan::WaitUntil(_)
        ));
        assert_eq!(
            tracker.plan_autosave(Some(&path), bg_changed, false, t0 + Duration::from_secs(2)),
            AutosavePlan::SaveNow
        );

        // Confirm bg change, then toggle grid -> also triggers debounced autosave.
        let gen1 = tracker.record_enqueue(path.clone(), bg_changed, false);
        tracker.on_outcome(
            &SaveOutcome {
                path: path.clone(),
                revision: gen1,
                result: Ok(()),
            },
            Some(&path),
            t0 + Duration::from_secs(2),
        );

        let mut grid_changed = bg_changed;
        grid_changed.grid_enabled = false;
        let t1 = t0 + Duration::from_secs(3);
        assert!(matches!(
            tracker.plan_autosave(Some(&path), grid_changed, false, t1),
            AutosavePlan::WaitUntil(_)
        ));
        assert_eq!(
            tracker.plan_autosave(Some(&path), grid_changed, false, t1 + Duration::from_secs(2)),
            AutosavePlan::SaveNow
        );
    }

    #[test]
    fn failed_manual_ctrl_s_before_autosave_tick_preserves_retry_backoff() {
        let mut tracker = SaveTracker::new();
        let path = PathBuf::from("manual_retry.etch");
        let t0 = Instant::now();
        tracker.reset_confirmed(marker(0, 0.0));

        // User edits to doc_rev=1 and immediately presses Ctrl+S BEFORE plan_autosave observes doc_rev=1.
        let m1 = marker(1, 0.0);
        let gen1 = tracker.record_enqueue(path.clone(), m1, true);
        let t_fail = t0 + Duration::from_millis(100);
        tracker.on_outcome(
            &SaveOutcome {
                path: path.clone(),
                revision: gen1,
                result: Err("io busy".to_owned()),
            },
            Some(&path),
            t_fail,
        );

        // First post-failure tick must NOT clear next_retry_at (should wait for the ~2s backoff deadline,
        // not reset to 1.5s debounce!).
        let expected_retry = t_fail + Duration::from_secs(2);
        assert_eq!(
            tracker.plan_autosave(Some(&path), m1, false, t_fail + Duration::from_millis(200)),
            AutosavePlan::WaitUntil(expected_retry)
        );
        // At 1.6s (past normal 1.5s debounce, before 2s backoff), must still wait!
        assert_eq!(
            tracker.plan_autosave(Some(&path), m1, false, t_fail + Duration::from_millis(1600)),
            AutosavePlan::WaitUntil(expected_retry)
        );
        // At 2.0s (backoff elapsed), retries immediately!
        assert_eq!(
            tracker.plan_autosave(Some(&path), m1, false, expected_retry),
            AutosavePlan::SaveNow
        );

        // Also test failed manual Ctrl+S on a camera-only change retries with backoff.
        let m_cam = marker(1, 300.0);
        let gen2 = tracker.record_enqueue(path.clone(), m1, false);
        tracker.on_outcome(
            &SaveOutcome {
                path: path.clone(),
                revision: gen2,
                result: Ok(()),
            },
            Some(&path),
            expected_retry,
        );
        let gen3 = tracker.record_enqueue(path.clone(), m_cam, true);
        let t_fail2 = expected_retry + Duration::from_millis(100);
        tracker.on_outcome(
            &SaveOutcome {
                path: path.clone(),
                revision: gen3,
                result: Err("io busy".to_owned()),
            },
            Some(&path),
            t_fail2,
        );
        let expected_retry2 = t_fail2 + Duration::from_secs(2);
        assert_eq!(
            tracker.plan_autosave(Some(&path), m_cam, false, t_fail2 + Duration::from_millis(100)),
            AutosavePlan::WaitUntil(expected_retry2)
        );
        assert_eq!(
            tracker.plan_autosave(Some(&path), m_cam, false, expected_retry2),
            AutosavePlan::SaveNow
        );
    }
}

#[cfg(test)]
mod scheduling_tests {
    use super::*;

    #[test]
    fn redraw_event_does_not_request_another_frame() {
        assert!(!should_redraw_after_event(
            &WindowEvent::RedrawRequested,
            true
        ));
        assert!(should_redraw_after_event(&WindowEvent::Focused(true), true));
        assert!(!should_redraw_after_event(&WindowEvent::Focused(true), false));
    }

    #[test]
    fn hidden_and_zero_sized_windows_do_not_render() {
        assert!(frame_is_drawable(false, false, (1440, 900)));
        assert!(!frame_is_drawable(true, false, (1440, 900)));
        // Windows can report a nonzero client size while minimized.
        assert!(!frame_is_drawable(false, true, (1440, 900)));
        assert!(!frame_is_drawable(false, false, (0, 900)));
        assert!(!frame_is_drawable(false, false, (1440, 0)));
    }

    #[test]
    fn ui_deadlines_allow_immediate_delayed_and_no_repaint() {
        let now = Instant::now();
        assert_eq!(repaint_deadline(now, Duration::ZERO), Some(now));
        assert_eq!(
            repaint_deadline(now, Duration::from_secs(1)),
            Some(now + Duration::from_secs(1))
        );
        assert_eq!(repaint_deadline(now, Duration::MAX), None);
    }

    #[test]
    fn capped_frames_wait_until_their_next_interval() {
        let last_frame = Instant::now();
        assert_eq!(
            frame_limit_deadline(MaxFps::MatchDisplay, last_frame, last_frame),
            None
        );
        for (limit, interval_ns) in [
            (MaxFps::Fps120, 8_333_333),
            (MaxFps::Fps100, 10_000_000),
            (MaxFps::Fps60, 16_666_667),
        ] {
            let deadline = last_frame + Duration::from_nanos(interval_ns);
            assert_eq!(
                frame_limit_deadline(limit, last_frame, deadline - Duration::from_nanos(1)),
                Some(deadline),
            );
            assert_eq!(frame_limit_deadline(limit, last_frame, deadline), None);
        }
    }

    #[test]
    fn idle_egui_stops_requesting_frames_after_layout_settles() {
        let ctx = egui::Context::default();
        let mut last_deadline = None;
        for frame in 0..8 {
            let mut output = ctx.run_ui(
                egui::RawInput {
                    time: Some(frame as f64 / 60.0),
                    ..Default::default()
                },
                |ui| {
                    ui.label("Etch");
                },
            );
            let delay = output.viewport_output[&egui::ViewportId::ROOT].repaint_delay;
            last_deadline = repaint_deadline(Instant::now(), delay);
            // No renderer is attached to this headless scheduling test.
            output.textures_delta.clear();
        }
        assert_eq!(
            last_deadline, None,
            "idle UI must let ControlFlow::Wait sleep"
        );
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

fn pill_button_danger(text: &str, active: bool) -> egui::Button<'static> {
    egui::Button::new(
        egui::RichText::new(text.to_owned())
            .font(FontId::proportional(12.0))
            .color(if active {
                Color32::from_rgb(28, 10, 12)
            } else {
                Color32::from_rgb(210, 215, 224)
            }),
    )
    .fill(if active {
        Color32::from_rgb(248, 113, 113)
    } else {
        Color32::from_rgb(28, 28, 35)
    })
    .stroke(Stroke::new(
        1.0,
        if active {
            Color32::from_rgb(252, 165, 165)
        } else {
            Color32::from_rgb(52, 52, 64)
        },
    ))
    .corner_radius(CornerRadius::same(7))
}

fn is_space_key(event: &KeyEvent) -> bool {
    matches!(event.physical_key, PhysicalKey::Code(KeyCode::Space))
        || matches!(event.logical_key, Key::Named(NamedKey::Space))
        || matches!(&event.logical_key, Key::Character(s) if s.as_str() == " ")
}

/// Resolves both hardware keycodes and synthetic driver keys (e.g. Huion pen buttons with scancode 0).
fn resolve_key_code(event: &KeyEvent) -> Option<KeyCode> {
    if let PhysicalKey::Code(code) = event.physical_key {
        return Some(code);
    }
    match &event.logical_key {
        Key::Named(NamedKey::Tab) => Some(KeyCode::Tab),
        Key::Named(NamedKey::Escape) => Some(KeyCode::Escape),
        Key::Named(NamedKey::F1) => Some(KeyCode::F1),
        Key::Named(NamedKey::F3) => Some(KeyCode::F3),
        Key::Named(NamedKey::F9) => Some(KeyCode::F9),
        Key::Named(NamedKey::F11) => Some(KeyCode::F11),
        Key::Character(s) => match s.to_ascii_lowercase().as_str() {
            "1" => Some(KeyCode::Digit1),
            "2" => Some(KeyCode::Digit2),
            "3" => Some(KeyCode::Digit3),
            "4" => Some(KeyCode::Digit4),
            "5" => Some(KeyCode::Digit5),
            "6" => Some(KeyCode::Digit6),
            "7" => Some(KeyCode::Digit7),
            "8" => Some(KeyCode::Digit8),
            "0" => Some(KeyCode::Digit0),
            "a" => Some(KeyCode::KeyA),
            "h" => Some(KeyCode::KeyH),
            "e" => Some(KeyCode::KeyE),
            "l" => Some(KeyCode::KeyL),
            "s" => Some(KeyCode::KeyS),
            "f" => Some(KeyCode::KeyF),
            "q" => Some(KeyCode::KeyQ),
            "w" => Some(KeyCode::KeyW),
            "c" => Some(KeyCode::KeyC),
            "n" => Some(KeyCode::KeyN),
            "o" => Some(KeyCode::KeyO),
            "p" => Some(KeyCode::KeyP),
            "m" => Some(KeyCode::KeyM),
            "r" => Some(KeyCode::KeyR),
            "g" => Some(KeyCode::KeyG),
            "t" => Some(KeyCode::KeyT),
            "b" => Some(KeyCode::KeyB),
            "v" => Some(KeyCode::KeyV),
            "x" => Some(KeyCode::KeyX),
            "z" => Some(KeyCode::KeyZ),
            "\\" => Some(KeyCode::Backslash),
            _ => None,
        },
        _ => None,
    }
}

fn process_working_set_bytes() -> u64 {
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::ProcessStatus::{
            K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS,
        };
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        let mut counters: PROCESS_MEMORY_COUNTERS = unsafe { std::mem::zeroed() };
        counters.cb = std::mem::size_of::<PROCESS_MEMORY_COUNTERS>() as u32;
        let ok = unsafe {
            K32GetProcessMemoryInfo(GetCurrentProcess(), &mut counters, counters.cb)
        };
        if ok != 0 {
            counters.WorkingSetSize as u64
        } else {
            0
        }
    }
    #[cfg(not(windows))]
    {
        0
    }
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
    add(doc, InkKind::Highlighter, HIGHLIGHTER_QUICK_COLORS[0], 28.0,
        vec![DVec2::new(-520.0, -175.0), DVec2::new(260.0, -175.0)]);
    add(doc, InkKind::Highlighter, HIGHLIGHTER_QUICK_COLORS[0], 28.0,
        (0..=40).map(|i| {
            let t = i as f64 / 40.0;
            DVec2::new(-480.0 + t * 520.0, -40.0 + ((t * 18.0).sin() * 14.0))
        }).collect());
    add(doc, InkKind::Highlighter, HIGHLIGHTER_QUICK_COLORS[1], 34.0,
        vec![DVec2::new(-120.0, -260.0), DVec2::new(-60.0, 220.0)]);
    add(doc, InkKind::Highlighter, HIGHLIGHTER_QUICK_COLORS[2], 24.0,
        vec![DVec2::new(-520.0, 95.0), DVec2::new(120.0, 95.0)]);

    // Wavy handwriting-like lines.
    for (row, &color) in COMPACT_PALETTE_COLORS.iter().enumerate().take(5) {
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
    add(doc, InkKind::Pen, COMPACT_PALETTE_COLORS[1], 1.6, spiral);

    // Dots of increasing size + a hairline (tests min-radius fade).
    for i in 0..6 {
        let p = DVec2::new(-520.0 + i as f64 * 34.0, 260.0);
        add(doc, InkKind::Pen, COMPACT_PALETTE_COLORS[5], 2.0 + i as f64 * 2.5, vec![p]);
    }
    add(doc, InkKind::Pen, COMPACT_PALETTE_COLORS[0], 0.4,
        vec![DVec2::new(-520.0, 320.0), DVec2::new(200.0, 300.0)]);

    // Bold arrow (round joins).
    add(doc, InkKind::Pen, COMPACT_PALETTE_COLORS[3], 5.0,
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
        HIGHLIGHTER_QUICK_COLORS[2], // pink heading highlight
        34.0,
        &[DVec2::new(-490.0, -215.0), DVec2::new(220.0, -215.0)],
    ));
    let hl2 = doc.alloc_id();
    strokes.push(InkStroke::from_positions(
        hl2,
        InkKind::Highlighter,
        HIGHLIGHTER_QUICK_COLORS[0], // yellow highlight directly on top of pasted screenshot row
        20.0,
        &[DVec2::new(-485.0, 32.0), DVec2::new(-180.0, 32.0)],
    ));

    // 3. ER Diagram built with M3 Quick Shapes (Box, Diamond, Circle, Arrow, Line).
    push_shape(doc, &mut strokes, ShapeKind::Box, DVec2::new(-100.0, -145.0), DVec2::new(50.0, -75.0), COMPACT_PALETTE_COLORS[1], 2.5);
    push_shape(doc, &mut strokes, ShapeKind::Diamond, DVec2::new(115.0, -155.0), DVec2::new(255.0, -65.0), COMPACT_PALETTE_COLORS[2], 2.5);
    push_shape(doc, &mut strokes, ShapeKind::Box, DVec2::new(320.0, -145.0), DVec2::new(470.0, -75.0), COMPACT_PALETTE_COLORS[4], 2.5);

    // Connectors (straight lines & arrows)
    push_shape(doc, &mut strokes, ShapeKind::Arrow, DVec2::new(50.0, -110.0), DVec2::new(115.0, -110.0), COMPACT_PALETTE_COLORS[0], 2.2);
    push_shape(doc, &mut strokes, ShapeKind::Arrow, DVec2::new(255.0, -110.0), DVec2::new(320.0, -110.0), COMPACT_PALETTE_COLORS[0], 2.2);

    // Attribute ovals (Circle/Ellipse) + straight lines
    push_shape(doc, &mut strokes, ShapeKind::Circle, DVec2::new(-125.0, -250.0), DVec2::new(-25.0, -195.0), COMPACT_PALETTE_COLORS[6], 2.0);
    push_shape(doc, &mut strokes, ShapeKind::Line, DVec2::new(-65.0, -195.0), DVec2::new(-40.0, -145.0), COMPACT_PALETTE_COLORS[6], 1.8);
    push_shape(doc, &mut strokes, ShapeKind::Circle, DVec2::new(15.0, -250.0), DVec2::new(115.0, -195.0), COMPACT_PALETTE_COLORS[6], 2.0);
    push_shape(doc, &mut strokes, ShapeKind::Line, DVec2::new(55.0, -195.0), DVec2::new(20.0, -145.0), COMPACT_PALETTE_COLORS[6], 1.8);

    // Pen annotation arrow pointing from ER diagram into the pasted textbook screenshot.
    push_shape(doc, &mut strokes, ShapeKind::Arrow, DVec2::new(-80.0, -65.0), DVec2::new(-185.0, 20.0), COMPACT_PALETTE_COLORS[3], 2.4);

    // Handwritten-style notes under the left screenshot.
    let note_id = doc.alloc_id();
    let note_pts: Vec<DVec2> = (0..=110)
        .map(|i| {
            let x = -490.0 + i as f64 * 2.8;
            DVec2::new(x, 215.0 + (x * 0.06).sin() * 9.0 + (x * 0.14).cos() * 3.5)
        })
        .collect();
    strokes.push(InkStroke::from_positions(note_id, InkKind::Pen, COMPACT_PALETTE_COLORS[0], 2.0, &note_pts));

    // Quick shape + arrow grouped with the right rotated image for a MIXED selection demo!
    let sel_box = push_shape(
        doc,
        &mut strokes,
        ShapeKind::Box,
        DVec2::new(235.0, 245.0),
        DVec2::new(475.0, 305.0),
        COMPACT_PALETTE_COLORS[5],
        2.5,
    );
    let sel_arrow = push_shape(
        doc,
        &mut strokes,
        ShapeKind::Arrow,
        DVec2::new(355.0, 245.0),
        DVec2::new(355.0, 212.0),
        COMPACT_PALETTE_COLORS[2],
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

/// Populates a realistic local folder library (`Gate CSE/`, `nptel/`, `Algorithms/`) with real
/// `.etch` files and rendered thumbnails for `--demo-gallery` verification screenshots.
/// Refuses to overwrite or delete an existing directory.
fn populate_demo_gallery(root: &Path) -> Result<(), String> {
    if root.exists() {
        return Err(format!(
            "Demo gallery directory already exists: {}",
            root.display()
        ));
    }
    let gate = root.join("Gate CSE");
    let nptel = root.join("nptel");
    let algo = root.join("Algorithms");
    std::fs::create_dir_all(&gate).map_err(|e| format!("create demo dir: {e}"))?;
    std::fs::create_dir_all(&nptel).map_err(|e| format!("create demo dir: {e}"))?;
    std::fs::create_dir_all(&algo).map_err(|e| format!("create demo dir: {e}"))?;

    let now = unix_now_secs();
    let cam = Camera::new(1440, 900);

    // 1. Gate CSE / DBMS Normalization & ER (full M3 scene with pasted screenshots!)
    {
        let mut doc = Document::new();
        add_demo_m3_scene(&mut doc);
        let mut snap = EtchSnapshot::capture(&doc, &cam, CanvasBg::PitchBlack, true, now - 86_400 * 2);
        snap.meta.modified_secs = now - 3600;
        let _ = save_etch_atomic(&gate.join("DBMS Normalization & ER.etch"), &snap);
    }

    // 2. Gate CSE / Concurrency Control (demo strokes + highlighters)
    {
        let mut doc = Document::new();
        add_demo_strokes(&mut doc);
        let mut snap = EtchSnapshot::capture(&doc, &cam, CanvasBg::PitchBlack, true, now - 86_400 * 5);
        snap.meta.modified_secs = now - 86_400;
        let _ = save_etch_atomic(&gate.join("Concurrency Control.etch"), &snap);
    }

    // 3. Gate CSE / Theory of Computation (Ahmni Slate background!)
    {
        let mut doc = Document::new();
        let mut strokes = Vec::new();
        for (i, &c) in [COMPACT_PALETTE_COLORS[1], COMPACT_PALETTE_COLORS[2], COMPACT_PALETTE_COLORS[4]]
            .iter()
            .enumerate()
        {
            let x = -220.0 + i as f64 * 220.0;
            let id = doc.alloc_id();
            let pts = build_shape_points(
                ShapeKind::Circle,
                DVec2::new(x - 55.0, -55.0),
                DVec2::new(x + 55.0, 55.0),
                3.0,
                true,
            );
            strokes.push(InkStroke::from_positions(id, InkKind::Pen, c, 3.0, &pts));
        }
        let id = doc.alloc_id();
        let pts = build_shape_points(ShapeKind::Arrow, DVec2::new(-165.0, 0.0), DVec2::new(-55.0, 0.0), 2.5, false);
        strokes.push(InkStroke::from_positions(id, InkKind::Pen, COMPACT_PALETTE_COLORS[0], 2.5, &pts));
        let id = doc.alloc_id();
        let pts = build_shape_points(ShapeKind::Arrow, DVec2::new(55.0, 0.0), DVec2::new(165.0, 0.0), 2.5, false);
        strokes.push(InkStroke::from_positions(id, InkKind::Pen, COMPACT_PALETTE_COLORS[0], 2.5, &pts));
        let hl = doc.alloc_id();
        strokes.push(InkStroke::from_positions(
            hl,
            InkKind::Highlighter,
            HIGHLIGHTER_QUICK_COLORS[2],
            34.0,
            &[DVec2::new(-240.0, -120.0), DVec2::new(240.0, -120.0)],
        ));
        doc.commit_add(strokes);
        let mut snap = EtchSnapshot::capture(&doc, &cam, CanvasBg::AhmniSlate, true, now - 86_400 * 9);
        snap.meta.modified_secs = now - 86_400 * 3;
        let _ = save_etch_atomic(&gate.join("Theory of Computation.etch"), &snap);
    }

    // 4. Gate CSE / Computer Networks (branching mindmap style)
    {
        let mut doc = Document::new();
        let mut strokes = Vec::new();
        let id = doc.alloc_id();
        let pts = build_shape_points(ShapeKind::Box, DVec2::new(-90.0, -40.0), DVec2::new(90.0, 40.0), 3.0, false);
        strokes.push(InkStroke::from_positions(id, InkKind::Pen, COMPACT_PALETTE_COLORS[2], 3.0, &pts));
        for (i, &(dx, dy, c)) in [
            (-260.0, -140.0, COMPACT_PALETTE_COLORS[1]),
            (260.0, -140.0, COMPACT_PALETTE_COLORS[3]),
            (-260.0, 140.0, COMPACT_PALETTE_COLORS[4]),
            (260.0, 140.0, COMPACT_PALETTE_COLORS[5]),
        ]
        .iter()
        .enumerate()
        {
            let aid = doc.alloc_id();
            let apts = build_shape_points(ShapeKind::Arrow, DVec2::ZERO, DVec2::new(dx * 0.72, dy * 0.72), 2.2, false);
            strokes.push(InkStroke::from_positions(aid, InkKind::Pen, c, 2.2, &apts));
            let bid = doc.alloc_id();
            let bpts = build_shape_points(
                if i % 2 == 0 { ShapeKind::Box } else { ShapeKind::Diamond },
                DVec2::new(dx - 70.0, dy - 35.0),
                DVec2::new(dx + 70.0, dy + 35.0),
                2.4,
                false,
            );
            strokes.push(InkStroke::from_positions(bid, InkKind::Pen, c, 2.4, &bpts));
        }
        doc.commit_add(strokes);
        let mut snap = EtchSnapshot::capture(&doc, &cam, CanvasBg::Charcoal, true, now - 86_400 * 12);
        snap.meta.modified_secs = now - 86_400 * 6;
        let _ = save_etch_atomic(&gate.join("Computer Networks.etch"), &snap);
    }

    // 5. Gate CSE / OS Scheduling & Deadlocks
    {
        let mut doc = Document::new();
        let mut strokes = Vec::new();
        for row in 0..4 {
            let y = -120.0 + row as f64 * 75.0;
            let hl = doc.alloc_id();
            strokes.push(InkStroke::from_positions(
                hl,
                InkKind::Highlighter,
                HIGHLIGHTER_QUICK_COLORS[row % HIGHLIGHTER_QUICK_COLORS.len()],
                26.0,
                &[DVec2::new(-280.0, y), DVec2::new(-80.0, y)],
            ));
            let pid = doc.alloc_id();
            let pts: Vec<DVec2> = (0..=90)
                .map(|k| DVec2::new(-280.0 + k as f64 * 6.2, y + (k as f64 * 0.28).sin() * 10.0))
                .collect();
            strokes.push(InkStroke::from_positions(pid, InkKind::Pen, COMPACT_PALETTE_COLORS[row % 6], 2.2, &pts));
        }
        doc.commit_add(strokes);
        let mut snap = EtchSnapshot::capture(&doc, &cam, CanvasBg::PitchBlack, true, now - 86_400 * 14);
        snap.meta.modified_secs = now - 86_400 * 8;
        let _ = save_etch_atomic(&gate.join("OS Scheduling & Deadlocks.etch"), &snap);
    }

    // 6. Gate CSE / Digital Logic
    {
        let mut doc = Document::new();
        add_demo_m3_scene(&mut doc);
        let mut snap = EtchSnapshot::capture(&doc, &cam, CanvasBg::Charcoal, false, now - 86_400 * 20);
        snap.meta.modified_secs = now - 86_400 * 11;
        let _ = save_etch_atomic(&gate.join("Digital Logic.etch"), &snap);
    }

    // Populate nptel & Algorithms folders too so sidebar shows real folder counts & mini thumbs!
    {
        let mut doc = Document::new();
        add_demo_strokes(&mut doc);
        let snap = EtchSnapshot::capture(&doc, &cam, CanvasBg::PitchBlack, true, now - 86_400 * 4);
        let _ = save_etch_atomic(&nptel.join("Compiler Design Week 4.etch"), &snap);
        let _ = save_etch_atomic(&nptel.join("Linear Algebra.etch"), &snap);
    }
    {
        let mut doc = Document::new();
        add_demo_m3_scene(&mut doc);
        let snap = EtchSnapshot::capture(&doc, &cam, CanvasBg::AhmniSlate, true, now - 86_400 * 7);
        let _ = save_etch_atomic(&algo.join("Dynamic Programming.etch"), &snap);
    }
    Ok(())
}
