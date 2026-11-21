//! Ahmni-inspired frameless flush segmented-bar dock (top-left).
//!
//! No outer container box around boxed buttons — each row is a single rounded segmented bar
//! with subtle 1px hairline dividers:
//! - Top pill: `[< | Eye | Grid | Bg]`
//! - Bar 1 (Zoom): `[Fit | live % | Lock | 50% | 100% | 200%]`
//! - Bar 2 (Tools): `[Pan | Lasso | Eraser | Pen | Highlight | Line]`
//! - Bar 3 (Actions/Shapes): `[Undo | Redo | Arrow | Box | Diamond | Circle]`
//! - Bar 4 (Widths): `[2 | 3 | 4 | 8 | 12 | 20]`
//! - Bar 5 (Colors): flush 2×6 high-contrast color tile block with `^` for Copic color wheel

use egui::{Color32, CornerRadius, FontId, Pos2, Rect, Sense, Stroke, Vec2};

use crate::eraser::EraserMode;
use crate::ink::InkKind;
use crate::selection::LassoMode;
use crate::shapes::ShapeKind;

use super::icons::{ToolIcon, draw_icon};
use super::presets::{
    COMPACT_PALETTE_COLORS, ERASER_WIDTH_PRESETS, HIGHLIGHTER_WIDTH_PRESETS, PEN_WIDTH_PRESETS,
    ToolPreset,
};
use super::{ActiveToolKind, CanvasBg, ColorPickerAnchor, UiAction};

pub const COMPACT_PALETTE_WIDTH: f32 = 186.0;

// Quiet Ahmni-style slate tones (hairline dividers, no double box-in-box borders).
const BAR_BG: Color32 = Color32::from_rgba_premultiplied(30, 35, 45, 224);
const BAR_HOVER: Color32 = Color32::from_rgba_premultiplied(44, 51, 65, 236);
const BAR_ACTIVE: Color32 = Color32::from_rgba_premultiplied(58, 68, 86, 244);
const BAR_DIVIDER: Color32 = Color32::from_rgba_premultiplied(54, 62, 78, 170);
const BAR_OUTLINE: Color32 = Color32::from_rgba_premultiplied(58, 66, 82, 165);
const FG_NORMAL: Color32 = Color32::from_rgb(196, 206, 220);
const FG_ACTIVE: Color32 = Color32::from_rgb(248, 250, 255);
const FG_DISABLED: Color32 = Color32::from_rgb(80, 88, 102);

pub struct CompactPaletteView<'a> {
    pub collapsed: bool,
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

    egui::Area::new(egui::Id::unique("etch_compact_palette"))
        .anchor(egui::Align2::LEFT_TOP, Vec2::new(14.0, 14.0))
        .show(ctx, |ui| {
            ui.spacing_mut().item_spacing = Vec2::new(0.0, 5.0);

            // ── Top mini segmented pill: [< | Eye | Grid | Bg] ────────────────
            let bg_tip = format!("Canvas background: {} (B)", view.canvas_bg.label());
            let top_items = [
                SegSpec {
                    content: SegContent::Icon(if view.collapsed {
                        ToolIcon::ExpandRight
                    } else {
                        ToolIcon::CollapseLeft
                    }),
                    active: false,
                    enabled: true,
                    tooltip: if view.collapsed {
                        "Show toolbar (Tab)"
                    } else {
                        "Hide toolbar (Tab)"
                    },
                    action: UiAction::SetPaletteCollapsed(!view.collapsed),
                },
                SegSpec {
                    content: SegContent::Icon(if view.collapsed {
                        ToolIcon::EyeOff
                    } else {
                        ToolIcon::Eye
                    }),
                    active: !view.collapsed,
                    enabled: true,
                    tooltip: "Toggle toolbar visibility (Tab)",
                    action: UiAction::SetPaletteCollapsed(!view.collapsed),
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
            ];
            if let Some(a) = draw_segmented_bar(ui, "top_pill", 104.0, 24.0, 6.0, &top_items) {
                action = Some(a);
            }

            if view.collapsed {
                return;
            }

            ui.add_space(2.0);
            let w = COMPACT_PALETTE_WIDTH;

            // ── Bar 1: Ahmni Zoom Row [Fit | live % | Lock | 50% | 100% | 200%] ─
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
                    content: SegContent::Text(&z_txt, 9.5),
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
                    content: SegContent::Text("50%", 9.5),
                    active: (view.zoom_pct - 50.0).abs() < 1.5,
                    enabled: true,
                    tooltip: "Jump to 50% zoom",
                    action: UiAction::SetZoomPercent(50.0),
                },
                SegSpec {
                    content: SegContent::Text("100%", 9.5),
                    active: (view.zoom_pct - 100.0).abs() < 1.5,
                    enabled: true,
                    tooltip: "Reset to 100% zoom (0)",
                    action: UiAction::SetZoomPercent(100.0),
                },
                SegSpec {
                    content: SegContent::Text("200%", 9.5),
                    active: (view.zoom_pct - 200.0).abs() < 1.5,
                    enabled: true,
                    tooltip: "Jump to 200% zoom",
                    action: UiAction::SetZoomPercent(200.0),
                },
            ];
            if let Some(a) = draw_segmented_bar(ui, "zoom_bar", w, 24.0, 6.0, &zoom_items) {
                action = Some(a);
            }

            let tool_active = !view.is_pan_active;

            // ── Bar 2: Primary Tools [Pan | Lasso | Eraser | Pen | Hl | Line] ──
            let tools_row1 = [
                SegSpec {
                    content: SegContent::Icon(ToolIcon::Pan),
                    active: view.is_pan_active,
                    enabled: true,
                    tooltip: "Pan canvas (H or tap/hold Space)",
                    action: UiAction::TogglePan,
                },
                SegSpec {
                    content: SegContent::Icon(ToolIcon::Lasso),
                    active: tool_active && view.tool == ActiveToolKind::Lasso,
                    enabled: true,
                    tooltip: "Lasso select (L) · Click again for Freeform/Box",
                    action: if tool_active && view.tool == ActiveToolKind::Lasso {
                        UiAction::ToggleLassoMode
                    } else {
                        UiAction::SelectTool(ActiveToolKind::Lasso)
                    },
                },
                SegSpec {
                    content: SegContent::Icon(ToolIcon::Eraser),
                    active: tool_active && view.tool == ActiveToolKind::Eraser,
                    enabled: true,
                    tooltip: "Eraser (E) · Click again for Stroke/Slice",
                    action: if tool_active && view.tool == ActiveToolKind::Eraser {
                        UiAction::ToggleEraserMode
                    } else {
                        UiAction::SelectTool(ActiveToolKind::Eraser)
                    },
                },
                SegSpec {
                    content: SegContent::Icon(ToolIcon::Pen),
                    active: tool_active && view.tool == ActiveToolKind::Pen,
                    enabled: true,
                    tooltip: "Monoline Pen (P · 1–6 presets)",
                    action: UiAction::SelectTool(ActiveToolKind::Pen),
                },
                SegSpec {
                    content: SegContent::Icon(ToolIcon::Highlighter),
                    active: tool_active && view.tool == ActiveToolKind::Highlighter,
                    enabled: true,
                    tooltip: "Highlighter behind ink (M · 7–8 presets)",
                    action: UiAction::SelectTool(ActiveToolKind::Highlighter),
                },
                SegSpec {
                    content: SegContent::Icon(ToolIcon::Line),
                    active: tool_active
                        && view.tool == ActiveToolKind::Shape
                        && view.shape_kind == ShapeKind::Line,
                    enabled: true,
                    tooltip: "Straight Line (R · Shift snaps 15°)",
                    action: UiAction::SelectShape(ShapeKind::Line),
                },
            ];
            if let Some(a) = draw_segmented_bar(ui, "tools_r1", w, 28.0, 6.0, &tools_row1) {
                action = Some(a);
            }

            // ── Bar 3: Undo/Redo + Quick Shapes [Undo | Redo | Arrow | Box | ◇ | ○] ─
            let tools_row2 = [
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
                    active: tool_active
                        && view.tool == ActiveToolKind::Shape
                        && view.shape_kind == ShapeKind::Arrow,
                    enabled: true,
                    tooltip: "Arrow connector",
                    action: UiAction::SelectShape(ShapeKind::Arrow),
                },
                SegSpec {
                    content: SegContent::Icon(ToolIcon::Box),
                    active: tool_active
                        && view.tool == ActiveToolKind::Shape
                        && view.shape_kind == ShapeKind::Box,
                    enabled: true,
                    tooltip: "Rectangle / Entity box",
                    action: UiAction::SelectShape(ShapeKind::Box),
                },
                SegSpec {
                    content: SegContent::Icon(ToolIcon::Diamond),
                    active: tool_active
                        && view.tool == ActiveToolKind::Shape
                        && view.shape_kind == ShapeKind::Diamond,
                    enabled: true,
                    tooltip: "Diamond / Decision",
                    action: UiAction::SelectShape(ShapeKind::Diamond),
                },
                SegSpec {
                    content: SegContent::Icon(ToolIcon::Circle),
                    active: tool_active
                        && view.tool == ActiveToolKind::Shape
                        && view.shape_kind == ShapeKind::Circle,
                    enabled: true,
                    tooltip: "Circle / Attribute oval",
                    action: UiAction::SelectShape(ShapeKind::Circle),
                },
            ];
            if let Some(a) = draw_segmented_bar(ui, "tools_r2", w, 28.0, 6.0, &tools_row2) {
                action = Some(a);
            }

            // ── Contextual flush mini-bar (Lasso Free/Box or Eraser Stroke/Slice) ──
            if tool_active && view.tool == ActiveToolKind::Lasso {
                let sel_txt = format!("{} sel", view.selection_len);
                let mut modes = vec![
                    SegSpec {
                        content: SegContent::Text("Free", 10.0),
                        active: view.lasso_mode == LassoMode::Freeform,
                        enabled: true,
                        tooltip: "Freeform lasso (X)",
                        action: UiAction::SetLassoMode(LassoMode::Freeform),
                    },
                    SegSpec {
                        content: SegContent::Text("Box", 10.0),
                        active: view.lasso_mode == LassoMode::Box,
                        enabled: true,
                        tooltip: "Box marquee (X)",
                        action: UiAction::SetLassoMode(LassoMode::Box),
                    },
                ];
                let bar_w = if view.selection_len > 0 {
                    modes.push(SegSpec {
                        content: SegContent::Text(&sel_txt, 9.5),
                        active: false,
                        enabled: false,
                        tooltip: "Selected items",
                        action: UiAction::ToggleLassoMode,
                    });
                    144.0
                } else {
                    96.0
                };
                if let Some(a) = draw_segmented_bar(ui, "lasso_mode", bar_w, 20.0, 5.0, &modes) {
                    action = Some(a);
                }
            } else if tool_active && view.tool == ActiveToolKind::Eraser {
                let modes = [
                    SegSpec {
                        content: SegContent::Text("Stroke", 10.0),
                        active: view.eraser_mode == EraserMode::Stroke,
                        enabled: true,
                        tooltip: "Delete whole touched stroke (X)",
                        action: UiAction::SetEraserMode(EraserMode::Stroke),
                    },
                    SegSpec {
                        content: SegContent::Text("Slice", 10.0),
                        active: view.eraser_mode == EraserMode::Slice,
                        enabled: true,
                        tooltip: "Split/cut stroke segments (X)",
                        action: UiAction::SetEraserMode(EraserMode::Slice),
                    },
                ];
                if let Some(a) = draw_segmented_bar(ui, "eraser_mode", 108.0, 20.0, 5.0, &modes) {
                    action = Some(a);
                }
            }

            // ── Bar 4: 6 One-Click Width Presets (`2 / 3 / 4 / 8 / 12 / 20`) ──
            let (widths, current_w): ([f32; 6], f32) = match view.tool {
                ActiveToolKind::Highlighter => {
                    (HIGHLIGHTER_WIDTH_PRESETS, view.active_preset.width_pt)
                }
                ActiveToolKind::Eraser => (ERASER_WIDTH_PRESETS, view.eraser_width_pt),
                _ if view.active_preset.kind == InkKind::Highlighter
                    && view.tool == ActiveToolKind::Pen =>
                {
                    (HIGHLIGHTER_WIDTH_PRESETS, view.active_preset.width_pt)
                }
                _ => (PEN_WIDTH_PRESETS, view.active_preset.width_pt),
            };
            let w_labels: [String; 6] = widths.map(|v| format!("{v:.0}"));
            let width_items: Vec<SegSpec<'_>> = widths
                .iter()
                .enumerate()
                .map(|(i, &val)| SegSpec {
                    content: SegContent::Text(&w_labels[i], 10.0),
                    active: (current_w - val).abs() < 0.4,
                    enabled: true,
                    tooltip: "Stroke width preset ([ / ])",
                    action: UiAction::SetWidthPt(val),
                })
                .collect();
            if let Some(a) = draw_segmented_bar(ui, "width_bar", w, 23.0, 6.0, &width_items) {
                action = Some(a);
            }

            // ── Bar 5: Flush 2×6 high-contrast color tile block (unchanged!) ──
            let active_rgb = [
                view.active_preset.color[0],
                view.active_preset.color[1],
                view.active_preset.color[2],
            ];
            let tile_w = w / 6.0;
            let tile_h = 21.0;
            let (grid_rect, _) =
                ui.allocate_exact_size(Vec2::new(w, tile_h * 2.0), Sense::hover());
            let painter = ui.painter();

            // Top-left tile (0, 0): `^` toggle for Copic Perceptual Color Picker
            let picker_rect = Rect::from_min_size(grid_rect.min, Vec2::new(tile_w, tile_h));
            let picker_resp = ui
                .interact(
                    picker_rect,
                    egui::Id::unique("etch_palette_copic_tile"),
                    Sense::click(),
                )
                .on_hover_text("Open Copic perceptual color wheel (C)");
            let picker_bg = if view.color_picker_open {
                BAR_ACTIVE
            } else if picker_resp.hovered() {
                BAR_HOVER
            } else {
                BAR_BG
            };
            painter.rect_filled(
                picker_rect,
                CornerRadius {
                    nw: 6,
                    ne: 0,
                    sw: 0,
                    se: 0,
                },
                picker_bg,
            );
            draw_icon(
                painter,
                picker_rect.shrink(4.0),
                ToolIcon::ChevronUp,
                if view.color_picker_open {
                    FG_ACTIVE
                } else {
                    FG_NORMAL
                },
            );
            if picker_resp.clicked() {
                action = Some(UiAction::ToggleColorPicker(
                    ColorPickerAnchor::CompactPalette,
                ));
                picker_resp.surrender_focus();
            }

            // Remaining 11 flush color tiles
            let mut selected_rect: Option<Rect> = None;
            for slot in 1..12 {
                let row = slot / 6;
                let col = slot % 6;
                let c = COMPACT_PALETTE_COLORS[slot - 1];
                let rgb = [c[0], c[1], c[2]];
                let rect = Rect::from_min_size(
                    Pos2::new(
                        grid_rect.min.x + col as f32 * tile_w,
                        grid_rect.min.y + row as f32 * tile_h,
                    ),
                    Vec2::new(tile_w, tile_h),
                );
                let resp = ui.interact(
                    rect,
                    egui::Id::unique(("etch_color_tile", slot)),
                    Sense::click(),
                );
                let cr = CornerRadius {
                    nw: 0,
                    ne: if row == 0 && col == 5 { 6 } else { 0 },
                    sw: if row == 1 && col == 0 { 6 } else { 0 },
                    se: if row == 1 && col == 5 { 6 } else { 0 },
                };
                painter.rect_filled(rect, cr, Color32::from_rgb(c[0], c[1], c[2]));
                if rgb == active_rgb {
                    selected_rect = Some(rect);
                } else if resp.hovered() {
                    painter.rect_stroke(
                        rect.shrink(0.5),
                        cr,
                        Stroke::new(1.2, Color32::WHITE),
                        egui::StrokeKind::Inside,
                    );
                }
                if resp.clicked() {
                    action = Some(UiAction::SetColorRgb(rgb));
                    resp.surrender_focus();
                }
            }

            painter.rect_stroke(
                grid_rect,
                6.0,
                Stroke::new(1.0, BAR_OUTLINE),
                egui::StrokeKind::Outside,
            );
            if let Some(sr) = selected_rect {
                painter.rect_stroke(
                    sr.shrink(1.0),
                    2.0,
                    Stroke::new(2.0, Color32::from_rgb(16, 18, 24)),
                    egui::StrokeKind::Inside,
                );
                painter.rect_stroke(
                    sr,
                    2.5,
                    Stroke::new(1.8, Color32::WHITE),
                    egui::StrokeKind::Inside,
                );
            }
        });

    action
}

/// Draws a single flush rounded segmented bar with 1px hairline dividers between items.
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

        let fg = if !item.enabled {
            FG_DISABLED
        } else if item.active {
            FG_ACTIVE
        } else {
            FG_NORMAL
        };

        match item.content {
            SegContent::Icon(icon) => {
                draw_icon(painter, seg_rect.shrink(3.5), icon, fg);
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
                painter.circle_filled(c, 5.5, Color32::from_rgb(rgb[0], rgb[1], rgb[2]));
                painter.circle_stroke(c, 5.8, Stroke::new(1.1, fg));
            }
        }

        if i > 0 {
            painter.line_segment(
                [
                    Pos2::new(seg_rect.min.x, bar_rect.min.y + 3.0),
                    Pos2::new(seg_rect.min.x, bar_rect.max.y - 3.0),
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
