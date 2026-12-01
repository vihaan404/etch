//! Full Ahmni-inspired frameless flush dock (top-left) + compact utility pill (top-right).
//!
//! Modeled directly on `references/ahmni_ui_clean.png` and `references/justin_sung_palette_closeup.png`:
//! - Top-left micro pill: `[< Gallery | Eye Hide/Show]`
//! - Top-right utility pill: `[Grid | Canvas BG (Black/Ahmni/Charcoal) | Export PNG | Fullscreen]`
//! - Main 4-row Ahmni dock (228px wide, crisp larger keycaps, `v` expanders):
//!   - Row 1 (Zoom): `[Fit | live % | Lock | 50% | 100% | 200%]`
//!   - Row 2 (Tools): `[v | Lasso | Stroke Eraser | Slice Eraser | Highlighter | Pen]`
//!     - Expanded Row 2b: `[Undo | Redo | Arrow | Box | Diamond | Circle]`
//!   - Row 3 (Widths): `[1 | 2 | 4 | 8 | 12 | 20]` (or Highlighter/Eraser presets)
//!   - Row 4 (Vivid Colors): `[v | Hot Pink | Yellow | Neon Green | Electric Blue | Pure White]`
//!     - Expanded Row 4b: `[Cyan | Orange | Violet | Crimson | Teal | Color Wheel]`

use egui::{Color32, CornerRadius, FontId, Pos2, Rect, Sense, Stroke, Vec2};

use crate::eraser::EraserMode;
use crate::ink::InkKind;
use crate::selection::{LassoHitMode, LassoMode};
use crate::shapes::ShapeKind;
use crate::storage::MaxFps;

use super::icons::{ToolIcon, draw_icon};
use super::presets::{
    ERASER_WIDTH_PRESETS, HIGHLIGHTER_WIDTH_PRESETS, PEN_WIDTH_PRESETS, ToolPreset,
};
use super::{ActiveToolKind, CanvasBg, ColorPickerAnchor, PALETTE_SLOT_COUNT, UiAction};

pub const COMPACT_PALETTE_WIDTH: f32 = 240.0;

/// Adaptive borderless glass palette matched to the active canvas background.
#[derive(Clone, Copy)]
struct DockTheme {
    bg: Color32,
    hover: Color32,
    active: Color32,
    divider: Color32,
    fg_normal: Color32,
    fg_active: Color32,
    fg_disabled: Color32,
}

impl DockTheme {
    fn for_bg(canvas_bg: CanvasBg) -> Self {
        match canvas_bg {
            CanvasBg::AhmniSlate => Self {
                bg: Color32::from_rgba_unmultiplied(33, 41, 53, 232),
                hover: Color32::from_rgba_unmultiplied(45, 55, 71, 244),
                active: Color32::from_rgba_unmultiplied(61, 75, 96, 252),
                divider: Color32::from_rgba_unmultiplied(255, 255, 255, 16),
                fg_normal: Color32::from_rgb(208, 216, 228),
                fg_active: Color32::from_rgb(255, 255, 255),
                fg_disabled: Color32::from_rgb(90, 100, 115),
            },
            // Neutral modern dark charcoal for Pitch Black & Justin Charcoal (zero blueish cast).
            CanvasBg::PitchBlack | CanvasBg::Charcoal => Self {
                bg: Color32::from_rgba_unmultiplied(27, 28, 32, 234),
                hover: Color32::from_rgba_unmultiplied(40, 42, 48, 244),
                active: Color32::from_rgba_unmultiplied(58, 60, 68, 252),
                divider: Color32::from_rgba_unmultiplied(255, 255, 255, 16),
                fg_normal: Color32::from_rgb(208, 210, 216),
                fg_active: Color32::from_rgb(255, 255, 255),
                fg_disabled: Color32::from_rgb(88, 90, 98),
            },
        }
    }
}

pub struct CompactPaletteView<'a> {
    pub collapsed: bool,
    pub tools_expanded: bool,
    pub colors_expanded: bool,
    pub is_fullscreen: bool,
    pub max_fps: MaxFps,
    pub canvas_title: &'a str,
    pub can_rename_title: bool,
    pub tool: ActiveToolKind,
    pub shape_kind: ShapeKind,
    pub lasso_mode: LassoMode,
    pub multi_lasso: bool,
    pub lasso_hit_mode: LassoHitMode,
    pub eraser_mode: EraserMode,
    pub is_pan_active: bool,
    pub grid_enabled: bool,
    pub zoom_locked: bool,
    pub touchscreen_pad: bool,
    pub canvas_bg: CanvasBg,
    pub color_picker_open: bool,
    pub can_undo: bool,
    pub can_redo: bool,
    pub palette_colors: &'a [[u8; 3]; PALETTE_SLOT_COUNT],
    pub active_palette_slot: Option<usize>,
    pub active_preset: &'a ToolPreset,
    pub eraser_width_pt: f32,
    pub zoom_pct: f64,
}

enum SegContent<'a> {
    Icon(ToolIcon),
    Text(&'a str, f32),
    BgDot([u8; 3]),
}

fn max_fps_label(limit: MaxFps) -> &'static str {
    match limit {
        MaxFps::MatchDisplay => "Match display",
        MaxFps::Fps120 => "120 FPS",
        MaxFps::Fps100 => "100 FPS",
        MaxFps::Fps60 => "60 FPS",
    }
}

struct SegSpec<'a> {
    content: SegContent<'a>,
    active: bool,
    enabled: bool,
    tooltip: &'a str,
    action: UiAction,
}

pub fn show_compact_palette(
    ctx: &egui::Context,
    view: &CompactPaletteView<'_>,
    renaming_title: &mut Option<String>,
) -> Option<UiAction> {
    let mut action: Option<UiAction> = None;
    let theme = DockTheme::for_bg(view.canvas_bg);

    // ── Invisible Top Window-Drag Strip (drag empty top bar to move, double-click to maximize)
    if !view.is_fullscreen {
        let vp_w = ctx.content_rect().width();
        egui::Area::new(egui::Id::unique("etch_top_drag_strip"))
            .order(egui::Order::Background)
            .fixed_pos(Pos2::ZERO)
            .fade_in(false)
            .show(ctx, |ui| {
                let (rect, resp) =
                    ui.allocate_exact_size(Vec2::new(vp_w, 38.0), Sense::click_and_drag());
                let _ = rect;
                if resp.double_clicked() {
                    action = Some(UiAction::WindowToggleMaximize);
                } else if resp.drag_started_by(egui::PointerButton::Primary) {
                    action = Some(UiAction::WindowDrag);
                }
            });
    }

    // ── Top-Right Utility Controls + Minimal Window Chrome [Grid|BG|Export|FS  — □ ×]
    egui::Area::new(egui::Id::unique("etch_top_right_pill"))
        .anchor(egui::Align2::RIGHT_TOP, Vec2::new(-12.0, 8.0))
        .fade_in(false)
        .show(ctx, |ui| {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing = Vec2::new(8.0, 0.0);

                ui.label("Max FPS");
                let mut max_fps = view.max_fps;
                let selector = egui::ComboBox::from_id_salt("max_fps")
                    .selected_text(max_fps_label(max_fps))
                    .width(112.0)
                    .show_ui(ui, |ui| {
                        for limit in MaxFps::OPTIONS {
                            ui.selectable_value(&mut max_fps, limit, max_fps_label(limit));
                        }
                    });
                let changed = max_fps != view.max_fps;
                if selector.response.clicked() || changed {
                    selector.response.surrender_focus();
                }
                if changed {
                    action = Some(UiAction::SetMaxFps(max_fps));
                }

                let bg_tip = format!("Canvas background: {} (B)", view.canvas_bg.label());
                let tp_tip = if view.touchscreen_pad {
                    "Touchscreen Pad ON (T · 1-finger pan, 2-finger pinch/tap Undo, 3-finger tap Redo)"
                } else {
                    "Touchscreen Pad OFF (T · turn touchpad into 1-finger iPad pan + tap gestures)"
                };
                let fs_tip = if view.is_fullscreen {
                    "Exit fullscreen (F11)"
                } else {
                    "Borderless fullscreen (F11)"
                };
                let right_items = [
                    SegSpec {
                        content: SegContent::Icon(ToolIcon::TouchPad),
                        active: view.touchscreen_pad,
                        enabled: true,
                        tooltip: tp_tip,
                        action: UiAction::ToggleTouchscreenPad,
                    },
                    SegSpec {
                        content: SegContent::Icon(ToolIcon::Grid),
                        active: view.grid_enabled,
                        enabled: true,
                        tooltip: "Toggle dot grid (G)",
                        action: UiAction::ToggleGrid,
                    },
                    SegSpec {
                        content: SegContent::BgDot(view.canvas_bg.rgb()),
                        active: false,
                        enabled: true,
                        tooltip: &bg_tip,
                        action: UiAction::CycleCanvasBg,
                    },
                    SegSpec {
                        content: SegContent::Icon(ToolIcon::Export),
                        active: false,
                        enabled: true,
                        tooltip: "Export high-res PNG (Ctrl+Shift+E)",
                        action: UiAction::OpenExportModal,
                    },
                    SegSpec {
                        content: SegContent::Icon(if view.is_fullscreen {
                            ToolIcon::FullscreenExit
                        } else {
                            ToolIcon::Fullscreen
                        }),
                        active: view.is_fullscreen,
                        enabled: true,
                        tooltip: fs_tip,
                        action: UiAction::ToggleFullscreen,
                    },
                ];
                if let Some(a) =
                    draw_segmented_bar(ui, "top_right", 180.0, 28.0, 7.0, theme, &right_items)
                {
                    action = Some(a);
                }

                if !view.is_fullscreen {
                    if let Some(a) = draw_window_buttons(ui, "canvas_win", theme) {
                        action = Some(a);
                    }
                }
            });
        });

    // ── Top-Left Concepts-Style Header: [⊞ Gallery]  Canvas Name  [👁] ────────
    egui::Area::new(egui::Id::unique("etch_top_left_header"))
        .anchor(egui::Align2::LEFT_TOP, Vec2::new(14.0, 8.0))
        .fade_in(false)
        .show(ctx, |ui| {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing = Vec2::new(8.0, 0.0);

                // Concepts 4-square Gallery button
                let (gal_rect, gal_resp) =
                    ui.allocate_exact_size(Vec2::new(30.0, 28.0), Sense::click());
                let gal_resp = gal_resp.on_hover_text("Back to Folder Gallery");
                if gal_resp.hovered() {
                    ui.painter().rect_filled(gal_rect, 6.0, theme.hover);
                }
                draw_icon(
                    ui.painter(),
                    gal_rect.shrink(4.5),
                    ToolIcon::GalleryGrid,
                    if gal_resp.hovered() {
                        theme.fg_active
                    } else {
                        theme.fg_normal
                    },
                );
                if gal_resp.clicked() {
                    action = Some(UiAction::OpenGallery);
                    gal_resp.surrender_focus();
                }

                // Inline editable Canvas Name (Concepts style!)
                if let Some(buf) = renaming_title.as_mut() {
                    let te = ui.add(
                        egui::TextEdit::singleline(buf)
                            .font(FontId::proportional(13.5))
                            .desired_width(210.0),
                    );
                    te.request_focus();
                    let enter = ui.input(|i| i.key_pressed(egui::Key::Enter));
                    let esc = ui.input(|i| i.key_pressed(egui::Key::Escape));
                    if esc {
                        action = Some(UiAction::CancelRenameTitle);
                    } else if enter || te.lost_focus() {
                        action = Some(UiAction::CommitRenameTitle);
                    }
                } else {
                    let display_title = if view.canvas_title.chars().count() > 28 {
                        let clipped: String = view.canvas_title.chars().take(27).collect();
                        format!("{clipped}…")
                    } else {
                        view.canvas_title.to_owned()
                    };
                    let title_resp = ui
                        .add(
                            egui::Button::new(
                                egui::RichText::new(display_title)
                                    .font(FontId::proportional(13.5))
                                    .strong()
                                    .color(theme.fg_active),
                            )
                            .fill(Color32::TRANSPARENT)
                            .stroke(Stroke::NONE)
                            .corner_radius(CornerRadius::same(6)),
                        )
                        .on_hover_text(if view.can_rename_title {
                            "Click to rename drawing"
                        } else {
                            "Current drawing"
                        });
                    if view.can_rename_title && title_resp.clicked() {
                        action = Some(UiAction::StartRenameTitle);
                    }
                }

                // Subtle Eye button to hide/show the Ahmni dock
                let (eye_rect, eye_resp) =
                    ui.allocate_exact_size(Vec2::new(28.0, 28.0), Sense::click());
                let eye_resp = eye_resp.on_hover_text("Hide / show dock (Tab)");
                let eye_fill = if !view.collapsed {
                    theme.bg
                } else if eye_resp.hovered() {
                    theme.hover
                } else {
                    Color32::TRANSPARENT
                };
                if eye_fill != Color32::TRANSPARENT {
                    ui.painter().rect_filled(eye_rect, 6.0, eye_fill);
                }
                draw_icon(
                    ui.painter(),
                    eye_rect.shrink(4.0),
                    if view.collapsed {
                        ToolIcon::EyeOff
                    } else {
                        ToolIcon::Eye
                    },
                    if !view.collapsed || eye_resp.hovered() {
                        theme.fg_active
                    } else {
                        theme.fg_normal
                    },
                );
                if eye_resp.clicked() {
                    action = Some(UiAction::SetPaletteCollapsed(!view.collapsed));
                    eye_resp.surrender_focus();
                }
            });
        });

    if view.collapsed {
        return action;
    }

    // ── Top-Left Ahmni Dock (cleanly below the 38px Concepts-style top bar) ──
    egui::Area::new(egui::Id::unique("etch_compact_palette"))
        .anchor(egui::Align2::LEFT_TOP, Vec2::new(14.0, 46.0))
        .fade_in(false)
        .show(ctx, |ui| {
            ui.spacing_mut().item_spacing = Vec2::new(0.0, 4.0);

            let w = COMPACT_PALETTE_WIDTH;

            // ── Row 1: Ahmni Zoom Strip [Fit | live % | Lock | 50% | 100% | 200%]
            let z_txt = if view.zoom_pct < 10.0 {
                format!("{:.1}%", view.zoom_pct)
            } else {
                format!("{:.0}%", view.zoom_pct)
            };
            let zoom_items = [
                SegSpec {
                    content: SegContent::Icon(ToolIcon::Fit),
                    active: false,
                    enabled: true,
                    tooltip: "Zoom to fit whole map (F)",
                    action: UiAction::ZoomToFit,
                },
                SegSpec {
                    content: SegContent::Text(&z_txt, 10.5),
                    active: false,
                    enabled: true,
                    tooltip: "Current zoom — click to fit map (F)",
                    action: UiAction::ZoomToFit,
                },
                SegSpec {
                    content: SegContent::Icon(if view.zoom_locked {
                        ToolIcon::Lock
                    } else {
                        ToolIcon::Unlock
                    }),
                    active: view.zoom_locked,
                    enabled: true,
                    tooltip: if view.zoom_locked {
                        "Zoom locked — click to unlock"
                    } else {
                        "Lock zoom level while panning"
                    },
                    action: UiAction::ToggleZoomLock,
                },
                SegSpec {
                    content: SegContent::Text("50%", 10.5),
                    active: (view.zoom_pct - 50.0).abs() < 1.5,
                    enabled: true,
                    tooltip: "Jump to 50% zoom",
                    action: UiAction::SetZoomPercent(50.0),
                },
                SegSpec {
                    content: SegContent::Text("100%", 10.5),
                    active: (view.zoom_pct - 100.0).abs() < 1.5,
                    enabled: true,
                    tooltip: "Jump to 100% zoom",
                    action: UiAction::SetZoomPercent(100.0),
                },
                SegSpec {
                    content: SegContent::Text("200%", 10.5),
                    active: (view.zoom_pct - 200.0).abs() < 1.5,
                    enabled: true,
                    tooltip: "Jump to 200% zoom",
                    action: UiAction::SetZoomPercent(200.0),
                },
            ];
            if let Some(a) = draw_segmented_bar(ui, "zoom", w, 28.0, 7.0, theme, &zoom_items) {
                action = Some(a);
            }

            // ── Row 2: Core Tools [v | Lasso | Stroke Eraser | Slice Eraser | Highlighter | Pen]
            let is_stroke_eraser = !view.is_pan_active
                && view.tool == ActiveToolKind::Eraser
                && view.eraser_mode == EraserMode::Stroke;
            let is_slice_eraser = !view.is_pan_active
                && view.tool == ActiveToolKind::Eraser
                && view.eraser_mode == EraserMode::Slice;

            let tool_items = [
                SegSpec {
                    content: SegContent::Icon(if view.tools_expanded {
                        ToolIcon::ChevronUp
                    } else {
                        ToolIcon::ChevronDown
                    }),
                    active: view.tools_expanded || view.tool == ActiveToolKind::Shape,
                    enabled: true,
                    tooltip: if view.tools_expanded {
                        "Collapse shapes & undo row"
                    } else {
                        "Expand Undo / Redo & Quick Shapes"
                    },
                    action: UiAction::ToggleToolsExpanded,
                },
                SegSpec {
                    content: SegContent::Icon(ToolIcon::Select),
                    active: !view.is_pan_active && view.tool == ActiveToolKind::Select,
                    enabled: true,
                    tooltip: "Select cursor (V · click/drag objects & groups, drag empty space for box)",
                    action: UiAction::SelectTool(ActiveToolKind::Select),
                },
                SegSpec {
                    content: SegContent::Icon(ToolIcon::Lasso),
                    active: !view.is_pan_active
                        && view.tool == ActiveToolKind::Lasso
                        && !view.multi_lasso,
                    enabled: true,
                    tooltip: "Lasso select (A · click again for Free / Box)",
                    action: if view.tool == ActiveToolKind::Lasso && !view.multi_lasso {
                        UiAction::ToggleLassoMode
                    } else {
                        UiAction::SelectSingleLasso
                    },
                },
                SegSpec {
                    content: SegContent::Icon(ToolIcon::MultiLasso),
                    active: !view.is_pan_active
                        && view.tool == ActiveToolKind::Lasso
                        && view.multi_lasso,
                    enabled: true,
                    tooltip: "Multi-Lasso (S · circle multiple nodes · rotates in place)",
                    action: if view.tool == ActiveToolKind::Lasso && view.multi_lasso {
                        UiAction::ToggleLassoMode
                    } else {
                        UiAction::SelectMultiLasso
                    },
                },
                SegSpec {
                    content: SegContent::Icon(ToolIcon::Eraser),
                    active: is_stroke_eraser,
                    enabled: true,
                    tooltip: "Whole-stroke eraser (E)",
                    action: UiAction::SetEraserMode(EraserMode::Stroke),
                },
                SegSpec {
                    content: SegContent::Icon(ToolIcon::SliceEraser),
                    active: is_slice_eraser,
                    enabled: true,
                    tooltip: "Slice eraser — cut stroke segments (X)",
                    action: UiAction::SetEraserMode(EraserMode::Slice),
                },
                SegSpec {
                    content: SegContent::Icon(ToolIcon::Highlighter),
                    active: !view.is_pan_active && view.tool == ActiveToolKind::Highlighter,
                    enabled: true,
                    tooltip: "Highlighter (M)",
                    action: UiAction::SelectTool(ActiveToolKind::Highlighter),
                },
                SegSpec {
                    content: SegContent::Icon(ToolIcon::Pen),
                    active: !view.is_pan_active && view.tool == ActiveToolKind::Pen,
                    enabled: true,
                    tooltip: "Pen (P · Hold Shift for straight line)",
                    action: UiAction::SelectTool(ActiveToolKind::Pen),
                },
            ];
            if let Some(a) = draw_segmented_bar(ui, "tools", w, 32.0, 7.0, theme, &tool_items) {
                action = Some(a);
            }

            // ── Optional Row 2b: Undo / Redo & Quick Shapes (when expanded) ──
            if view.tools_expanded {
                let is_shape = !view.is_pan_active && view.tool == ActiveToolKind::Shape;
                let extra_items = [
                    SegSpec {
                        content: SegContent::Icon(ToolIcon::Undo),
                        active: false,
                        enabled: view.can_undo,
                        tooltip: "Undo (Ctrl+Z)",
                        action: UiAction::Undo,
                    },
                    SegSpec {
                        content: SegContent::Icon(ToolIcon::Redo),
                        active: false,
                        enabled: view.can_redo,
                        tooltip: "Redo (Ctrl+Y)",
                        action: UiAction::Redo,
                    },
                    SegSpec {
                        content: SegContent::Icon(ToolIcon::Arrow),
                        active: is_shape && view.shape_kind == ShapeKind::Arrow,
                        enabled: true,
                        tooltip: "Arrow shape",
                        action: UiAction::SelectShape(ShapeKind::Arrow),
                    },
                    SegSpec {
                        content: SegContent::Icon(ToolIcon::Box),
                        active: is_shape && view.shape_kind == ShapeKind::Box,
                        enabled: true,
                        tooltip: "Box / Rectangle (ER entity)",
                        action: UiAction::SelectShape(ShapeKind::Box),
                    },
                    SegSpec {
                        content: SegContent::Icon(ToolIcon::Diamond),
                        active: is_shape && view.shape_kind == ShapeKind::Diamond,
                        enabled: true,
                        tooltip: "Diamond (ER relationship / decision)",
                        action: UiAction::SelectShape(ShapeKind::Diamond),
                    },
                    SegSpec {
                        content: SegContent::Icon(ToolIcon::Circle),
                        active: is_shape && view.shape_kind == ShapeKind::Circle,
                        enabled: true,
                        tooltip: "Circle / Ellipse (FSM state / attribute)",
                        action: UiAction::SelectShape(ShapeKind::Circle),
                    },
                ];
                if let Some(a) = draw_segmented_bar(ui, "actions", w, 32.0, 7.0, theme, &extra_items) {
                    action = Some(a);
                }
            }

            // ── Contextual Lasso Mode Sub-Bar [Free | Box | Partial | Full] ──
            if !view.is_pan_active && view.tool == ActiveToolKind::Lasso {
                let ctx_items = [
                    SegSpec {
                        content: SegContent::Text("Free", 10.5),
                        active: view.lasso_mode == LassoMode::Freeform,
                        enabled: true,
                        tooltip: "Freeform lasso (X)",
                        action: UiAction::SetLassoMode(LassoMode::Freeform),
                    },
                    SegSpec {
                        content: SegContent::Text("Box", 10.5),
                        active: view.lasso_mode == LassoMode::Box,
                        enabled: true,
                        tooltip: "Box marquee lasso (X)",
                        action: UiAction::SetLassoMode(LassoMode::Box),
                    },
                    SegSpec {
                        content: SegContent::Text("Partial", 10.5),
                        active: view.lasso_hit_mode == LassoHitMode::Partial,
                        enabled: true,
                        tooltip: "Partial touch: select any stroke touched by loop (Shift+X)",
                        action: UiAction::SetLassoHitMode(LassoHitMode::Partial),
                    },
                    SegSpec {
                        content: SegContent::Text("Full", 10.5),
                        active: view.lasso_hit_mode == LassoHitMode::Full,
                        enabled: true,
                        tooltip: "Full enclosure: only fully circled strokes — skips arrows (Shift+X)",
                        action: UiAction::SetLassoHitMode(LassoHitMode::Full),
                    },
                ];
                if let Some(a) = draw_segmented_bar(ui, "lasso_ctx", w, 24.0, 6.0, theme, &ctx_items) {
                    action = Some(a);
                }
            }

            // ── Row 3: Stroke Width Presets [1 | 1.5 | 2 | 2.5 | 3 | 4] ────
            let (widths, current_w): (&[f32; 6], f32) = match view.tool {
                ActiveToolKind::Eraser => (&ERASER_WIDTH_PRESETS, view.eraser_width_pt),
                ActiveToolKind::Highlighter => (&HIGHLIGHTER_WIDTH_PRESETS, view.active_preset.width_pt),
                _ => match view.active_preset.kind {
                    InkKind::Highlighter => (&HIGHLIGHTER_WIDTH_PRESETS, view.active_preset.width_pt),
                    InkKind::Pen => (&PEN_WIDTH_PRESETS, view.active_preset.width_pt),
                },
            };
            let labels: Vec<String> = widths
                .iter()
                .map(|v| {
                    if (v - v.round()).abs() < 0.05 {
                        format!("{v:.0}")
                    } else {
                        format!("{v:.1}")
                    }
                })
                .collect();
            let width_items: Vec<SegSpec<'_>> = widths
                .iter()
                .zip(labels.iter())
                .map(|(&val, txt)| SegSpec {
                    content: SegContent::Text(txt.as_str(), 10.5),
                    active: (current_w - val).abs() < 0.25,
                    enabled: true,
                    tooltip: "Stroke width preset ([ / ] to nudge)",
                    action: UiAction::SetWidthPt(val),
                })
                .collect();
            if let Some(a) = draw_segmented_bar(ui, "widths", w, 28.0, 7.0, theme, &width_items) {
                action = Some(a);
            }

            // ── Row 4: Flush Ahmni Vivid Color Tiles (1 row collapsed, 3 rows expanded = 16 slots!)
            let active_rgb = [
                view.active_preset.color[0],
                view.active_preset.color[1],
                view.active_preset.color[2],
            ];
            let rows = if view.colors_expanded { 3 } else { 1 };
            let tile_w = w / 6.0;
            let tile_h = 30.0;
            let (grid_rect, _) =
                ui.allocate_exact_size(Vec2::new(w, tile_h * rows as f32), Sense::hover());
            let painter = ui.painter();
            let r = 7u8;

            // Cell (0, 0): Expand/Collapse 2nd color row chevron (`v` / `^`)
            let toggle_rect = Rect::from_min_size(grid_rect.min, Vec2::new(tile_w, tile_h));
            let toggle_resp = ui
                .interact(
                    toggle_rect,
                    egui::Id::unique("etch_colors_expand"),
                    Sense::click(),
                )
                .on_hover_text(if view.colors_expanded {
                    "Collapse extra colors"
                } else {
                    "Expand more colors & color wheel"
                });
            let toggle_cr = CornerRadius {
                nw: r,
                ne: 0,
                sw: if rows == 1 { r } else { 0 },
                se: 0,
            };
            let toggle_fill = if view.colors_expanded {
                theme.active
            } else if toggle_resp.hovered() {
                theme.hover
            } else {
                theme.bg
            };
            painter.rect_filled(toggle_rect, toggle_cr, toggle_fill);
            draw_icon(
                painter,
                toggle_rect.shrink(4.0),
                if view.colors_expanded {
                    ToolIcon::ChevronUp
                } else {
                    ToolIcon::ChevronDown
                },
                if view.colors_expanded {
                    theme.fg_active
                } else {
                    theme.fg_normal
                },
            );
            if toggle_resp.clicked() {
                action = Some(UiAction::ToggleColorsExpanded);
                toggle_resp.surrender_focus();
            }

            let mut selected_rect: Option<Rect> = None;

            // Row 0, cols 1..=5: 5 primary customizable color boxes
            for idx in 0..5 {
                let slot = idx;
                let col = idx + 1;
                let rgb = view.palette_colors[slot];
                let rect = Rect::from_min_size(
                    Pos2::new(grid_rect.min.x + col as f32 * tile_w, grid_rect.min.y),
                    Vec2::new(tile_w, tile_h),
                );
                let resp = ui
                    .interact(
                        rect,
                        egui::Id::unique(("etch_color_primary", idx)),
                        Sense::click(),
                    )
                    .on_hover_text("Click to use · Click again or right-click to customize");
                let cr = CornerRadius {
                    nw: 0,
                    ne: if col == 5 { r } else { 0 },
                    sw: 0,
                    se: if rows == 1 && col == 5 { r } else { 0 },
                };
                painter.rect_filled(rect, cr, Color32::from_rgb(rgb[0], rgb[1], rgb[2]));
                let is_selected = view.active_palette_slot == Some(slot)
                    || (view.active_palette_slot.is_none() && rgb == active_rgb);
                if is_selected {
                    selected_rect = Some(rect);
                } else if resp.hovered() {
                    painter.rect_stroke(
                        rect.shrink(0.5),
                        cr,
                        Stroke::new(1.5, Color32::WHITE),
                        egui::StrokeKind::Inside,
                    );
                }
                if resp.secondary_clicked() {
                    action = Some(UiAction::EditPaletteSlot(slot));
                    resp.surrender_focus();
                } else if resp.clicked() {
                    action = Some(if is_selected {
                        UiAction::EditPaletteSlot(slot)
                    } else {
                        UiAction::SelectPaletteSlot(slot)
                    });
                    resp.surrender_focus();
                }
            }

            // Optional Row 1 (6 rich accents, slots 5..11) & Row 2 (5 soft tones, slots 11..16 + Color Wheel)
            if view.colors_expanded {
                for col in 0..6 {
                    let slot = 5 + col;
                    let rgb = view.palette_colors[slot];
                    let rect = Rect::from_min_size(
                        Pos2::new(grid_rect.min.x + col as f32 * tile_w, grid_rect.min.y + tile_h),
                        Vec2::new(tile_w, tile_h),
                    );
                    let resp = ui
                        .interact(
                            rect,
                            egui::Id::unique(("etch_color_secondary", col)),
                            Sense::click(),
                        )
                        .on_hover_text("Click to use · Click again or right-click to customize");
                    let cr = CornerRadius::ZERO;
                    painter.rect_filled(rect, cr, Color32::from_rgb(rgb[0], rgb[1], rgb[2]));
                    let is_selected = view.active_palette_slot == Some(slot)
                        || (view.active_palette_slot.is_none() && rgb == active_rgb);
                    if is_selected {
                        selected_rect = Some(rect);
                    } else if resp.hovered() {
                        painter.rect_stroke(
                            rect.shrink(0.5),
                            cr,
                            Stroke::new(1.5, Color32::WHITE),
                            egui::StrokeKind::Inside,
                        );
                    }
                    if resp.secondary_clicked() {
                        action = Some(UiAction::EditPaletteSlot(slot));
                        resp.surrender_focus();
                    } else if resp.clicked() {
                        action = Some(if is_selected {
                            UiAction::EditPaletteSlot(slot)
                        } else {
                            UiAction::SelectPaletteSlot(slot)
                        });
                        resp.surrender_focus();
                    }
                }

                for col in 0..5 {
                    let slot = 11 + col;
                    let rgb = view.palette_colors[slot];
                    let rect = Rect::from_min_size(
                        Pos2::new(
                            grid_rect.min.x + col as f32 * tile_w,
                            grid_rect.min.y + 2.0 * tile_h,
                        ),
                        Vec2::new(tile_w, tile_h),
                    );
                    let resp = ui
                        .interact(
                            rect,
                            egui::Id::unique(("etch_color_tertiary", col)),
                            Sense::click(),
                        )
                        .on_hover_text("Click to use · Click again or right-click to customize");
                    let cr = CornerRadius {
                        nw: 0,
                        ne: 0,
                        sw: if col == 0 { r } else { 0 },
                        se: 0,
                    };
                    painter.rect_filled(rect, cr, Color32::from_rgb(rgb[0], rgb[1], rgb[2]));
                    let is_selected = view.active_palette_slot == Some(slot)
                        || (view.active_palette_slot.is_none() && rgb == active_rgb);
                    if is_selected {
                        selected_rect = Some(rect);
                    } else if resp.hovered() {
                        painter.rect_stroke(
                            rect.shrink(0.5),
                            cr,
                            Stroke::new(1.5, Color32::WHITE),
                            egui::StrokeKind::Inside,
                        );
                    }
                    if resp.secondary_clicked() {
                        action = Some(UiAction::EditPaletteSlot(slot));
                        resp.surrender_focus();
                    } else if resp.clicked() {
                        action = Some(if is_selected {
                            UiAction::EditPaletteSlot(slot)
                        } else {
                            UiAction::SelectPaletteSlot(slot)
                        });
                        resp.surrender_focus();
                    }
                }

                // Cell (2, 5): Custom Copic / OKLCH Color Wheel button
                let wheel_rect = Rect::from_min_size(
                    Pos2::new(
                        grid_rect.min.x + 5.0 * tile_w,
                        grid_rect.min.y + 2.0 * tile_h,
                    ),
                    Vec2::new(tile_w, tile_h),
                );
                let wheel_resp = ui
                    .interact(
                        wheel_rect,
                        egui::Id::unique("etch_color_wheel_btn"),
                        Sense::click(),
                    )
                    .on_hover_text("Custom perceptual color picker (C)");
                let wheel_cr = CornerRadius {
                    nw: 0,
                    ne: 0,
                    sw: 0,
                    se: r,
                };
                let wheel_fill = if view.color_picker_open {
                    theme.active
                } else if wheel_resp.hovered() {
                    theme.hover
                } else {
                    theme.bg
                };
                painter.rect_filled(wheel_rect, wheel_cr, wheel_fill);
                draw_icon(
                    painter,
                    wheel_rect.shrink(4.0),
                    ToolIcon::ColorWheel,
                    theme.fg_active,
                );
                if wheel_resp.clicked() {
                    action = Some(UiAction::ToggleColorPicker(ColorPickerAnchor::CompactPalette));
                    wheel_resp.surrender_focus();
                }
            }

            // Signature Ahmni double-framed active color indicator (white outer + dark inner)
            if let Some(sr) = selected_rect {
                painter.rect_stroke(
                    sr.shrink(1.5),
                    3.0,
                    Stroke::new(2.0, Color32::from_rgb(16, 17, 20)),
                    egui::StrokeKind::Inside,
                );
                painter.rect_stroke(
                    sr,
                    4.0,
                    Stroke::new(2.0, Color32::WHITE),
                    egui::StrokeKind::Inside,
                );
            }
        });

    action
}

/// Draws a sleek, borderless modern segmented glass bar with whisper-thin internal hairlines.
fn draw_segmented_bar(
    ui: &mut egui::Ui,
    id_salt: &str,
    total_w: f32,
    height: f32,
    radius: f32,
    theme: DockTheme,
    items: &[SegSpec<'_>],
) -> Option<UiAction> {
    if items.is_empty() {
        return None;
    }
    let mut fired = None;
    let (bar_rect, _) = ui.allocate_exact_size(Vec2::new(total_w, height), Sense::hover());
    let painter = ui.painter();
    let n = items.len();
    let seg_w = total_w / n as f32;
    let r = radius.round() as u8;

    for (i, item) in items.iter().enumerate() {
        let seg_rect = Rect::from_min_size(
            Pos2::new(bar_rect.min.x + i as f32 * seg_w, bar_rect.min.y),
            Vec2::new(seg_w, height),
        );
        let sense = if item.enabled {
            Sense::click()
        } else {
            Sense::hover()
        };
        let resp = ui
            .interact(seg_rect, egui::Id::unique(("etch_seg", id_salt, i)), sense)
            .on_hover_text(item.tooltip);

        let cr = CornerRadius {
            nw: if i == 0 { r } else { 0 },
            sw: if i == 0 { r } else { 0 },
            ne: if i + 1 == n { r } else { 0 },
            se: if i + 1 == n { r } else { 0 },
        };
        let fill = if item.active {
            theme.active
        } else if item.enabled && resp.hovered() {
            theme.hover
        } else {
            theme.bg
        };
        painter.rect_filled(seg_rect, cr, fill);

        let fg = if !item.enabled {
            theme.fg_disabled
        } else if item.active {
            theme.fg_active
        } else {
            theme.fg_normal
        };

        match item.content {
            SegContent::Icon(icon) => {
                draw_icon(painter, seg_rect.shrink(4.0), icon, fg);
            }
            SegContent::Text(txt, sz) => {
                painter.text(
                    seg_rect.center(),
                    egui::Align2::CENTER_CENTER,
                    txt,
                    FontId::monospace(sz),
                    fg,
                );
            }
            SegContent::BgDot(rgb) => {
                let c = seg_rect.center();
                painter.circle_filled(c, 6.5, Color32::from_rgb(rgb[0], rgb[1], rgb[2]));
                painter.circle_stroke(c, 6.8, Stroke::new(1.3, fg));
            }
        }

        if i > 0 {
            painter.line_segment(
                [
                    Pos2::new(seg_rect.min.x, bar_rect.min.y + 5.0),
                    Pos2::new(seg_rect.min.x, bar_rect.max.y - 5.0),
                ],
                Stroke::new(1.0, theme.divider),
            );
        }

        if item.enabled && resp.clicked() {
            fired = Some(item.action);
            resp.surrender_focus();
        }
    }

    fired
}

/// Renders minimal custom borderless window controls (`—`, `□`, `×`) with subtle red hover on `×`.
fn draw_window_buttons(ui: &mut egui::Ui, id_salt: &str, theme: DockTheme) -> Option<UiAction> {
    let mut fired = None;
    let specs = [
        (ToolIcon::WinMin, "Minimize", UiAction::WindowMinimize, false),
        (
            ToolIcon::WinMax,
            "Maximize / Restore",
            UiAction::WindowToggleMaximize,
            false,
        ),
        (ToolIcon::WinClose, "Close Etch", UiAction::WindowClose, true),
    ];

    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing = Vec2::new(2.0, 0.0);
        for (i, (icon, tip, act, is_close)) in specs.into_iter().enumerate() {
            let (rect, resp) = ui.allocate_exact_size(Vec2::new(30.0, 28.0), Sense::click());
            let resp = resp.on_hover_text(tip);
            if resp.hovered() {
                let fill = if is_close {
                    Color32::from_rgb(200, 48, 60)
                } else {
                    theme.hover
                };
                ui.painter().rect_filled(rect, 6.0, fill);
            }
            let fg = if resp.hovered() {
                Color32::WHITE
            } else {
                theme.fg_normal
            };
            draw_icon(ui.painter(), rect.shrink(5.5), icon, fg);
            if resp.clicked() {
                fired = Some(act);
                resp.surrender_focus();
            }
            let _ = (id_salt, i);
        }
    });

    fired
}

/// Top-right window drag strip + minimal `— □ ×` controls for the borderless Gallery view.
pub fn show_gallery_window_chrome(ctx: &egui::Context, is_fullscreen: bool) -> Option<UiAction> {
    if is_fullscreen {
        return None;
    }
    let mut action = None;
    let theme = DockTheme::for_bg(CanvasBg::PitchBlack);

    let vp_w = ctx.content_rect().width();
    egui::Area::new(egui::Id::unique("etch_gallery_drag_strip"))
        .order(egui::Order::Foreground)
        .fixed_pos(Pos2::new(240.0, 0.0))
        .fade_in(false)
        .show(ctx, |ui| {
            let drag_w = (vp_w - 240.0 - 120.0).max(40.0);
            let (_, resp) =
                ui.allocate_exact_size(Vec2::new(drag_w, 26.0), Sense::click_and_drag());
            if resp.double_clicked() {
                action = Some(UiAction::WindowToggleMaximize);
            } else if resp.drag_started_by(egui::PointerButton::Primary) {
                action = Some(UiAction::WindowDrag);
            }
        });

    egui::Area::new(egui::Id::unique("etch_gallery_win_btns"))
        .order(egui::Order::Foreground)
        .anchor(egui::Align2::RIGHT_TOP, Vec2::new(-10.0, 8.0))
        .fade_in(false)
        .show(ctx, |ui| {
            if let Some(a) = draw_window_buttons(ui, "gallery_win", theme) {
                action = Some(a);
            }
        });

    action
}
