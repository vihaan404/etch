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
use crate::selection::LassoMode;
use crate::shapes::ShapeKind;

use super::icons::{ToolIcon, draw_icon};
use super::presets::{
    AHMNI_PRIMARY_COLORS, AHMNI_SECONDARY_COLORS, ERASER_WIDTH_PRESETS, HIGHLIGHTER_WIDTH_PRESETS,
    PEN_WIDTH_PRESETS, ToolPreset,
};
use super::{ActiveToolKind, CanvasBg, ColorPickerAnchor, UiAction};

pub const COMPACT_PALETTE_WIDTH: f32 = 228.0;

// Rich Ahmni slate-blue glass keycap palette (high contrast, tactile, zero muddy graying).
const BAR_BG: Color32 = Color32::from_rgba_premultiplied(36, 45, 59, 236);
const BAR_HOVER: Color32 = Color32::from_rgba_premultiplied(50, 63, 82, 244);
const BAR_ACTIVE: Color32 = Color32::from_rgba_premultiplied(68, 86, 114, 252);
const BAR_DIVIDER: Color32 = Color32::from_rgba_premultiplied(74, 88, 112, 175);
const BAR_OUTLINE: Color32 = Color32::from_rgba_premultiplied(88, 104, 130, 180);
const FG_NORMAL: Color32 = Color32::from_rgb(220, 229, 242);
const FG_ACTIVE: Color32 = Color32::from_rgb(255, 255, 255);
const FG_DISABLED: Color32 = Color32::from_rgb(92, 102, 118);

pub struct CompactPaletteView<'a> {
    pub collapsed: bool,
    pub tools_expanded: bool,
    pub colors_expanded: bool,
    pub is_fullscreen: bool,
    pub tool: ActiveToolKind,
    pub shape_kind: ShapeKind,
    pub lasso_mode: LassoMode,
    pub eraser_mode: EraserMode,
    pub selection_len: usize,
    pub is_pan_active: bool,
    pub grid_enabled: bool,
    pub zoom_locked: bool,
    pub canvas_bg: CanvasBg,
    pub color_picker_open: bool,
    pub can_undo: bool,
    pub can_redo: bool,
    pub active_preset: &'a ToolPreset,
    pub eraser_width_pt: f32,
    pub zoom_pct: f64,
}

enum SegContent<'a> {
    Icon(ToolIcon),
    Text(&'a str, f32),
    BgDot([u8; 3]),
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
) -> Option<UiAction> {
    let mut action: Option<UiAction> = None;

    // ── Top-Right Ahmni Utility Pill: [Grid | BG | Export | Fullscreen] ──────
    egui::Area::new(egui::Id::unique("etch_top_right_pill"))
        .anchor(egui::Align2::RIGHT_TOP, Vec2::new(-14.0, 14.0))
        .fade_in(false)
        .show(ctx, |ui| {
            let bg_tip = format!("Canvas background: {} (B)", view.canvas_bg.label());
            let fs_tip = if view.is_fullscreen {
                "Exit fullscreen (F11)"
            } else {
                "Borderless fullscreen (F11)"
            };
            let right_items = [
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
            if let Some(a) = draw_segmented_bar(ui, "top_right", 152.0, 30.0, 7.0, &right_items) {
                action = Some(a);
            }
        });

    // ── Top-Left Ahmni Dock ──────────────────────────────────────────────────
    egui::Area::new(egui::Id::unique("etch_compact_palette"))
        .anchor(egui::Align2::LEFT_TOP, Vec2::new(14.0, 14.0))
        .fade_in(false)
        .show(ctx, |ui| {
            ui.spacing_mut().item_spacing = Vec2::new(0.0, 6.0);

            // Top-left micro pill: [< Gallery | Eye Hide/Show]
            let top_left_items = [
                SegSpec {
                    content: SegContent::Icon(ToolIcon::CollapseLeft),
                    active: false,
                    enabled: true,
                    tooltip: "Back to Folder Gallery",
                    action: UiAction::OpenGallery,
                },
                SegSpec {
                    content: SegContent::Icon(if view.collapsed {
                        ToolIcon::EyeOff
                    } else {
                        ToolIcon::Eye
                    }),
                    active: !view.collapsed,
                    enabled: true,
                    tooltip: "Hide / show dock (Tab)",
                    action: UiAction::SetPaletteCollapsed(!view.collapsed),
                },
            ];
            if let Some(a) = draw_segmented_bar(ui, "top_left", 76.0, 30.0, 7.0, &top_left_items) {
                action = Some(a);
            }

            if view.collapsed {
                return;
            }

            ui.add_space(4.0);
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
            if let Some(a) = draw_segmented_bar(ui, "zoom", w, 28.0, 7.0, &zoom_items) {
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
                    content: SegContent::Icon(ToolIcon::Lasso),
                    active: !view.is_pan_active && view.tool == ActiveToolKind::Lasso,
                    enabled: true,
                    tooltip: "Lasso select (L · click again to toggle Free / Box)",
                    action: if view.tool == ActiveToolKind::Lasso {
                        UiAction::ToggleLassoMode
                    } else {
                        UiAction::SelectTool(ActiveToolKind::Lasso)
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
            if let Some(a) = draw_segmented_bar(ui, "tools", w, 32.0, 7.0, &tool_items) {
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
                if let Some(a) = draw_segmented_bar(ui, "actions", w, 32.0, 7.0, &extra_items) {
                    action = Some(a);
                }
            }

            // ── Contextual Lasso Mode Sub-Bar (full dock width — clean alignment!)
            if !view.is_pan_active && view.tool == ActiveToolKind::Lasso {
                let sel_label = if view.selection_len > 0 {
                    format!("{} sel", view.selection_len)
                } else {
                    "Lasso".to_string()
                };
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
                        content: SegContent::Text(&sel_label, 10.0),
                        active: false,
                        enabled: false,
                        tooltip: "Selected items count",
                        action: UiAction::ToggleLassoMode,
                    },
                ];
                if let Some(a) = draw_segmented_bar(ui, "lasso_ctx", w, 24.0, 6.0, &ctx_items) {
                    action = Some(a);
                }
            }

            // ── Row 3: Stroke Width Presets [1 | 2 | 4 | 8 | 12 | 20] ────────
            let (widths, current_w): (&[f32; 6], f32) = match view.tool {
                ActiveToolKind::Eraser => (&ERASER_WIDTH_PRESETS, view.eraser_width_pt),
                ActiveToolKind::Highlighter => (&HIGHLIGHTER_WIDTH_PRESETS, view.active_preset.width_pt),
                _ => match view.active_preset.kind {
                    InkKind::Highlighter => (&HIGHLIGHTER_WIDTH_PRESETS, view.active_preset.width_pt),
                    InkKind::Pen => (&PEN_WIDTH_PRESETS, view.active_preset.width_pt),
                },
            };
            let labels: Vec<String> = widths.iter().map(|v| format!("{v:.0}")).collect();
            let width_items: Vec<SegSpec<'_>> = widths
                .iter()
                .zip(labels.iter())
                .map(|(&val, txt)| SegSpec {
                    content: SegContent::Text(txt.as_str(), 11.0),
                    active: (current_w - val).abs() < 0.55,
                    enabled: true,
                    tooltip: "Stroke width preset ([ / ] to nudge)",
                    action: UiAction::SetWidthPt(val),
                })
                .collect();
            if let Some(a) = draw_segmented_bar(ui, "widths", w, 28.0, 7.0, &width_items) {
                action = Some(a);
            }

            // ── Row 4: Flush Ahmni Vivid Color Tiles ─────────────────────────
            let active_rgb = [
                view.active_preset.color[0],
                view.active_preset.color[1],
                view.active_preset.color[2],
            ];
            let rows = if view.colors_expanded { 2 } else { 1 };
            let tile_w = w / 6.0;
            let tile_h = 32.0;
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
                BAR_ACTIVE
            } else if toggle_resp.hovered() {
                BAR_HOVER
            } else {
                BAR_BG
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
                    FG_ACTIVE
                } else {
                    FG_NORMAL
                },
            );
            if toggle_resp.clicked() {
                action = Some(UiAction::ToggleColorsExpanded);
                toggle_resp.surrender_focus();
            }

            let mut selected_rect: Option<Rect> = None;

            // Row 0, cols 1..=5: Ahmni's 5 signature vivid colors
            for (idx, c) in AHMNI_PRIMARY_COLORS.iter().enumerate() {
                let col = idx + 1;
                let rgb = [c[0], c[1], c[2]];
                let rect = Rect::from_min_size(
                    Pos2::new(grid_rect.min.x + col as f32 * tile_w, grid_rect.min.y),
                    Vec2::new(tile_w, tile_h),
                );
                let resp = ui.interact(
                    rect,
                    egui::Id::unique(("etch_color_primary", idx)),
                    Sense::click(),
                );
                let cr = CornerRadius {
                    nw: 0,
                    ne: if col == 5 { r } else { 0 },
                    sw: 0,
                    se: if rows == 1 && col == 5 { r } else { 0 },
                };
                painter.rect_filled(rect, cr, Color32::from_rgb(c[0], c[1], c[2]));
                if rgb == active_rgb {
                    selected_rect = Some(rect);
                } else if resp.hovered() {
                    painter.rect_stroke(
                        rect.shrink(0.5),
                        cr,
                        Stroke::new(1.5, Color32::WHITE),
                        egui::StrokeKind::Inside,
                    );
                }
                if resp.clicked() {
                    action = Some(UiAction::SetColorRgb(rgb));
                    resp.surrender_focus();
                }
            }

            // Optional Row 1 (when expanded): 5 extra vivid colors + Copic Color Wheel button
            if view.colors_expanded {
                for (idx, c) in AHMNI_SECONDARY_COLORS.iter().enumerate() {
                    let rgb = [c[0], c[1], c[2]];
                    let rect = Rect::from_min_size(
                        Pos2::new(grid_rect.min.x + idx as f32 * tile_w, grid_rect.min.y + tile_h),
                        Vec2::new(tile_w, tile_h),
                    );
                    let resp = ui.interact(
                        rect,
                        egui::Id::unique(("etch_color_secondary", idx)),
                        Sense::click(),
                    );
                    let cr = CornerRadius {
                        nw: 0,
                        ne: 0,
                        sw: if idx == 0 { r } else { 0 },
                        se: 0,
                    };
                    painter.rect_filled(rect, cr, Color32::from_rgb(c[0], c[1], c[2]));
                    if rgb == active_rgb {
                        selected_rect = Some(rect);
                    } else if resp.hovered() {
                        painter.rect_stroke(
                            rect.shrink(0.5),
                            cr,
                            Stroke::new(1.5, Color32::WHITE),
                            egui::StrokeKind::Inside,
                        );
                    }
                    if resp.clicked() {
                        action = Some(UiAction::SetColorRgb(rgb));
                        resp.surrender_focus();
                    }
                }

                // Cell (1, 5): Custom Copic / OKLCH Color Wheel button
                let wheel_rect = Rect::from_min_size(
                    Pos2::new(grid_rect.min.x + 5.0 * tile_w, grid_rect.min.y + tile_h),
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
                    BAR_ACTIVE
                } else if wheel_resp.hovered() {
                    BAR_HOVER
                } else {
                    BAR_BG
                };
                painter.rect_filled(wheel_rect, wheel_cr, wheel_fill);
                draw_icon(painter, wheel_rect.shrink(4.0), ToolIcon::ColorWheel, FG_ACTIVE);
                if wheel_resp.clicked() {
                    action = Some(UiAction::ToggleColorPicker(ColorPickerAnchor::CompactPalette));
                    wheel_resp.surrender_focus();
                }
            }

            // Outer frame around color block
            painter.rect_stroke(
                grid_rect,
                7.0,
                Stroke::new(1.0, BAR_OUTLINE),
                egui::StrokeKind::Outside,
            );

            // Signature Ahmni double-framed active color indicator (white outer + dark inner)
            if let Some(sr) = selected_rect {
                painter.rect_stroke(
                    sr.shrink(1.5),
                    3.0,
                    Stroke::new(2.2, Color32::from_rgb(16, 20, 28)),
                    egui::StrokeKind::Inside,
                );
                painter.rect_stroke(
                    sr,
                    4.0,
                    Stroke::new(2.2, Color32::WHITE),
                    egui::StrokeKind::Inside,
                );
            }
        });

    action
}

/// Draws a single flush rounded Ahmni segmented bar with crisp 1px hairline dividers.
fn draw_segmented_bar(
    ui: &mut egui::Ui,
    id_salt: &str,
    total_w: f32,
    height: f32,
    radius: f32,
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
            BAR_ACTIVE
        } else if item.enabled && resp.hovered() {
            BAR_HOVER
        } else {
            BAR_BG
        };
        painter.rect_filled(seg_rect, cr, fill);

        // Subtle bright top highlight line on active keycaps so active state reads in 0.1s.
        if item.active {
            painter.line_segment(
                [
                    Pos2::new(seg_rect.min.x + 3.0, seg_rect.min.y + 1.5),
                    Pos2::new(seg_rect.max.x - 3.0, seg_rect.min.y + 1.5),
                ],
                Stroke::new(1.5, Color32::from_rgba_unmultiplied(186, 230, 253, 190)),
            );
        }

        let fg = if !item.enabled {
            FG_DISABLED
        } else if item.active {
            FG_ACTIVE
        } else {
            FG_NORMAL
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
                    Pos2::new(seg_rect.min.x, bar_rect.min.y + 4.0),
                    Pos2::new(seg_rect.min.x, bar_rect.max.y - 4.0),
                ],
                Stroke::new(1.0, BAR_DIVIDER),
            );
        }

        if item.enabled && resp.clicked() {
            fired = Some(item.action);
            resp.surrender_focus();
        }
    }

    painter.rect_stroke(
        bar_rect,
        radius,
        Stroke::new(1.0, BAR_OUTLINE),
        egui::StrokeKind::Inside,
    );

    fired
}
