//! Ahmni-inspired collapsible compact floating dock (top-left).
//!
//! Quiet dark-slate chrome with zero nested menus:
//! - Minimal `[< | Eye]` visibility pill above the dock
//! - Utility mini-row: `LOST` (zoom-to-fit), Grid, Zoom Lock, `100%`, live zoom `%`
//! - 2×6 muted vector tool/shape/undo grid
//! - 6 one-click stroke-width presets (`2/3/4/8/12/20` for pens)
//! - Flush 2×6 high-contrast color tile block with `^` tile to open the Copic color wheel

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
use super::{ActiveToolKind, ColorPickerAnchor, UiAction};

pub const COMPACT_PALETTE_WIDTH: f32 = 190.0;

// Quiet Ahmni-style dark slate palette tokens (keeps focus on canvas ink, not UI chrome).
const DOCK_BG: Color32 = Color32::from_rgba_premultiplied(20, 22, 28, 232);
const DOCK_BORDER: Color32 = Color32::from_rgb(44, 48, 58);
const CELL_BG: Color32 = Color32::from_rgb(29, 32, 40);
const CELL_HOVER: Color32 = Color32::from_rgb(40, 44, 55);
const CELL_ACTIVE_BG: Color32 = Color32::from_rgb(54, 61, 76);
const CELL_ACTIVE_BORDER: Color32 = Color32::from_rgb(138, 158, 190);
const CELL_BORDER: Color32 = Color32::from_rgb(40, 44, 54);
const FG_NORMAL: Color32 = Color32::from_rgb(194, 202, 214);
const FG_ACTIVE: Color32 = Color32::from_rgb(245, 248, 255);
const FG_MUTED: Color32 = Color32::from_rgb(132, 142, 158);
const FG_DISABLED: Color32 = Color32::from_rgb(76, 82, 94);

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
    pub color_picker_open: bool,
    pub can_undo: bool,
    pub can_redo: bool,
    pub active_preset: &'a ToolPreset,
    pub eraser_width_pt: f32,
    pub zoom_pct: f64,
}

pub fn show_compact_palette(
    ctx: &egui::Context,
    view: &CompactPaletteView<'_>,
) -> Option<UiAction> {
    let mut action: Option<UiAction> = None;

    // ── Top-left mini pill: [< | Eye] (always visible, mirrors Ahmni's top pill) ──
    egui::Area::new(egui::Id::unique("etch_palette_header_pill"))
        .anchor(egui::Align2::LEFT_TOP, Vec2::new(14.0, 14.0))
        .show(ctx, |ui| {
            egui::Frame::NONE
                .fill(DOCK_BG)
                .stroke(Stroke::new(1.0, DOCK_BORDER))
                .corner_radius(CornerRadius::same(7))
                .inner_margin(egui::Margin::symmetric(4, 3))
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing = Vec2::new(3.0, 0.0);
                        if icon_cell(
                            ui,
                            Vec2::new(22.0, 19.0),
                            if view.collapsed {
                                ToolIcon::ExpandRight
                            } else {
                                ToolIcon::CollapseLeft
                            },
                            false,
                            true,
                            if view.collapsed {
                                "Show dock (Tab)"
                            } else {
                                "Hide dock (Tab)"
                            },
                        ) {
                            action = Some(UiAction::SetPaletteCollapsed(!view.collapsed));
                        }
                        if icon_cell(
                            ui,
                            Vec2::new(22.0, 19.0),
                            if view.collapsed {
                                ToolIcon::EyeOff
                            } else {
                                ToolIcon::Eye
                            },
                            !view.collapsed,
                            true,
                            "Toggle toolbar visibility (Tab)",
                        ) {
                            action = Some(UiAction::SetPaletteCollapsed(!view.collapsed));
                        }

                        if view.collapsed {
                            // Subtle active swatch + width indicator when dock is hidden
                            let [r, g, b, _] = view.active_preset.color;
                            let (pill_rect, pill_resp) =
                                ui.allocate_exact_size(Vec2::new(42.0, 19.0), Sense::click());
                            paint_cell_bg(ui.painter(), pill_rect, CELL_BG, CELL_BORDER);
                            ui.painter().circle_filled(
                                pill_rect.left_center() + Vec2::new(9.0, 0.0),
                                4.5,
                                Color32::from_rgb(r, g, b),
                            );
                            let label = match view.tool {
                                ActiveToolKind::Pen => view.active_preset.format_width(),
                                ActiveToolKind::Highlighter => {
                                    format!("H{}", view.active_preset.format_width())
                                }
                                ActiveToolKind::Eraser => format!("E{:.0}", view.eraser_width_pt),
                                ActiveToolKind::Lasso => "Las".to_owned(),
                                ActiveToolKind::Shape => view.shape_kind.label()[..2].to_owned(),
                            };
                            ui.painter().text(
                                pill_rect.right_center() - Vec2::new(6.0, 0.0),
                                egui::Align2::RIGHT_CENTER,
                                label,
                                FontId::monospace(10.0),
                                FG_NORMAL,
                            );
                            let pill_resp = pill_resp.on_hover_text("Expand toolbar (Tab)");
                            if pill_resp.clicked() {
                                action = Some(UiAction::SetPaletteCollapsed(false));
                                pill_resp.surrender_focus();
                            }
                        }
                    });
                });
        });

    if view.collapsed {
        return action;
    }

    // ── Main Ahmni-style compact floating dock ────────────────────────────────
    egui::Area::new(egui::Id::unique("etch_compact_palette"))
        .anchor(egui::Align2::LEFT_TOP, Vec2::new(14.0, 44.0))
        .show(ctx, |ui| {
            egui::Frame::NONE
                .fill(DOCK_BG)
                .stroke(Stroke::new(1.0, DOCK_BORDER))
                .corner_radius(CornerRadius::same(8))
                .inner_margin(egui::Margin::same(5))
                .show(ui, |ui| {
                    ui.set_width(COMPACT_PALETTE_WIDTH - 10.0);
                    ui.spacing_mut().item_spacing = Vec2::new(2.0, 3.0);

                    // Row 0: LOST | Grid | Zoom Lock | 100% | Live %
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing = Vec2::new(2.0, 0.0);
                        if text_cell(
                            ui,
                            Vec2::new(36.0, 20.0),
                            "LOST",
                            false,
                            "Zoom to fit whole map (F)",
                            9.5,
                        ) {
                            action = Some(UiAction::ZoomToFit);
                        }
                        if icon_cell(
                            ui,
                            Vec2::new(26.0, 20.0),
                            ToolIcon::Grid,
                            view.grid_enabled,
                            true,
                            "Toggle dot grid (G)",
                        ) {
                            action = Some(UiAction::ToggleGrid);
                        }
                        if icon_cell(
                            ui,
                            Vec2::new(26.0, 20.0),
                            if view.zoom_locked {
                                ToolIcon::Lock
                            } else {
                                ToolIcon::Unlock
                            },
                            view.zoom_locked,
                            true,
                            if view.zoom_locked {
                                "Zoom locked — click to unlock"
                            } else {
                                "Lock zoom level while panning"
                            },
                        ) {
                            action = Some(UiAction::ToggleZoomLock);
                        }
                        if text_cell(
                            ui,
                            Vec2::new(40.0, 20.0),
                            "100%",
                            (view.zoom_pct - 100.0).abs() < 1.0,
                            "Reset view to 100% at origin (0)",
                            9.5,
                        ) {
                            action = Some(UiAction::ResetCamera);
                        }
                        let z_txt = if view.zoom_pct < 10.0 {
                            format!("{:.1}%", view.zoom_pct)
                        } else {
                            format!("{:.0}%", view.zoom_pct)
                        };
                        if text_cell(
                            ui,
                            Vec2::new(42.0, 20.0),
                            &z_txt,
                            false,
                            "Current zoom — click to fit map (F)",
                            9.5,
                        ) {
                            action = Some(UiAction::ZoomToFit);
                        }
                    });

                    let tool_cell = Vec2::new(28.0, 25.0);
                    let tool_active = !view.is_pan_active;

                    // Row 1: Pan, Lasso, Eraser, Pen, Highlighter, Line
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing = Vec2::new(2.0, 0.0);
                        if icon_cell(
                            ui,
                            tool_cell,
                            ToolIcon::Pan,
                            view.is_pan_active,
                            true,
                            "Pan canvas (H or tap/hold Space)",
                        ) {
                            action = Some(UiAction::TogglePan);
                        }
                        if icon_cell(
                            ui,
                            tool_cell,
                            ToolIcon::Lasso,
                            tool_active && view.tool == ActiveToolKind::Lasso,
                            true,
                            "Lasso select (L) · Click again for Freeform/Box",
                        ) {
                            action = Some(if tool_active && view.tool == ActiveToolKind::Lasso {
                                UiAction::ToggleLassoMode
                            } else {
                                UiAction::SelectTool(ActiveToolKind::Lasso)
                            });
                        }
                        if icon_cell(
                            ui,
                            tool_cell,
                            ToolIcon::Eraser,
                            tool_active && view.tool == ActiveToolKind::Eraser,
                            true,
                            "Eraser (E) · Click again for Stroke/Slice",
                        ) {
                            action = Some(if tool_active && view.tool == ActiveToolKind::Eraser {
                                UiAction::ToggleEraserMode
                            } else {
                                UiAction::SelectTool(ActiveToolKind::Eraser)
                            });
                        }
                        if icon_cell(
                            ui,
                            tool_cell,
                            ToolIcon::Pen,
                            tool_active && view.tool == ActiveToolKind::Pen,
                            true,
                            "Monoline Pen (P · 1–6 presets)",
                        ) {
                            action = Some(UiAction::SelectTool(ActiveToolKind::Pen));
                        }
                        if icon_cell(
                            ui,
                            tool_cell,
                            ToolIcon::Highlighter,
                            tool_active && view.tool == ActiveToolKind::Highlighter,
                            true,
                            "Highlighter behind ink (M · 7–8 presets)",
                        ) {
                            action = Some(UiAction::SelectTool(ActiveToolKind::Highlighter));
                        }
                        if icon_cell(
                            ui,
                            tool_cell,
                            ToolIcon::Line,
                            tool_active
                                && view.tool == ActiveToolKind::Shape
                                && view.shape_kind == ShapeKind::Line,
                            true,
                            "Straight Line (R · Shift snaps 15°)",
                        ) {
                            action = Some(UiAction::SelectShape(ShapeKind::Line));
                        }
                    });

                    // Row 2: Undo, Redo, Arrow, Box, Diamond, Circle
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing = Vec2::new(2.0, 0.0);
                        if icon_cell(
                            ui,
                            tool_cell,
                            ToolIcon::Undo,
                            false,
                            view.can_undo,
                            "Undo (Ctrl+Z)",
                        ) {
                            action = Some(UiAction::Undo);
                        }
                        if icon_cell(
                            ui,
                            tool_cell,
                            ToolIcon::Redo,
                            false,
                            view.can_redo,
                            "Redo (Ctrl+Y)",
                        ) {
                            action = Some(UiAction::Redo);
                        }
                        for (icon, kind, tip) in [
                            (ToolIcon::Arrow, ShapeKind::Arrow, "Arrow connector"),
                            (ToolIcon::Box, ShapeKind::Box, "Rectangle / Entity box"),
                            (ToolIcon::Diamond, ShapeKind::Diamond, "Diamond / Decision"),
                            (ToolIcon::Circle, ShapeKind::Circle, "Circle / Attribute oval"),
                        ] {
                            if icon_cell(
                                ui,
                                tool_cell,
                                icon,
                                tool_active
                                    && view.tool == ActiveToolKind::Shape
                                    && view.shape_kind == kind,
                                true,
                                tip,
                            ) {
                                action = Some(UiAction::SelectShape(kind));
                            }
                        }
                    });

                    // Contextual quiet mode strip (only for Lasso / Eraser)
                    if tool_active && view.tool == ActiveToolKind::Lasso {
                        ui.horizontal(|ui| {
                            ui.spacing_mut().item_spacing = Vec2::new(3.0, 0.0);
                            if mini_mode_pill(
                                ui,
                                "Free",
                                view.lasso_mode == LassoMode::Freeform,
                                "Freeform lasso (X)",
                            ) {
                                action = Some(UiAction::SetLassoMode(LassoMode::Freeform));
                            }
                            if mini_mode_pill(
                                ui,
                                "Box",
                                view.lasso_mode == LassoMode::Box,
                                "Box marquee (X)",
                            ) {
                                action = Some(UiAction::SetLassoMode(LassoMode::Box));
                            }
                            if view.selection_len > 0 {
                                ui.label(
                                    egui::RichText::new(format!("{} sel", view.selection_len))
                                        .font(FontId::monospace(9.5))
                                        .color(FG_MUTED),
                                );
                            }
                        });
                    } else if tool_active && view.tool == ActiveToolKind::Eraser {
                        ui.horizontal(|ui| {
                            ui.spacing_mut().item_spacing = Vec2::new(3.0, 0.0);
                            if mini_mode_pill(
                                ui,
                                "Stroke",
                                view.eraser_mode == EraserMode::Stroke,
                                "Delete whole touched stroke (X)",
                            ) {
                                action = Some(UiAction::SetEraserMode(EraserMode::Stroke));
                            }
                            if mini_mode_pill(
                                ui,
                                "Slice",
                                view.eraser_mode == EraserMode::Slice,
                                "Split/cut stroke segments (X)",
                            ) {
                                action = Some(UiAction::SetEraserMode(EraserMode::Slice));
                            }
                        });
                    }

                    // Row 3: 6 one-click width presets (`2, 3, 4, 8, 12, 20`)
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

                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing = Vec2::new(2.0, 0.0);
                        let w_cell = Vec2::new(28.0, 20.0);
                        for w in widths {
                            let selected = (current_w - w).abs() < 0.4;
                            let label = format!("{w:.0}");
                            if text_cell(
                                ui,
                                w_cell,
                                &label,
                                selected,
                                "Stroke width preset ([ / ])",
                                10.0,
                            ) {
                                action = Some(UiAction::SetWidthPt(w));
                            }
                        }
                    });

                    // Rows 4–5: Flush 2×6 color tile grid (zero gap, `^` in top-left for Copic picker)
                    let active_rgb = [
                        view.active_preset.color[0],
                        view.active_preset.color[1],
                        view.active_preset.color[2],
                    ];
                    let tile_w = 29.6;
                    let tile_h = 20.0;
                    let (grid_rect, _) = ui.allocate_exact_size(
                        Vec2::new(tile_w * 6.0, tile_h * 2.0),
                        Sense::hover(),
                    );
                    let painter = ui.painter();

                    // First tile (0, 0): `^` toggle for Copic Perceptual Color Picker
                    let picker_rect = Rect::from_min_size(grid_rect.min, Vec2::new(tile_w, tile_h));
                    let picker_resp = ui
                        .interact(
                            picker_rect,
                            egui::Id::unique("etch_palette_copic_tile"),
                            Sense::click(),
                        )
                        .on_hover_text("Open Copic perceptual color wheel (C)");
                    let picker_bg = if view.color_picker_open {
                        CELL_ACTIVE_BG
                    } else if picker_resp.hovered() {
                        CELL_HOVER
                    } else {
                        CELL_BG
                    };
                    painter.rect_filled(picker_rect, CornerRadius { nw: 4, ne: 0, sw: 0, se: 0 }, picker_bg);
                    draw_icon(
                        painter,
                        picker_rect.shrink(3.5),
                        ToolIcon::ChevronUp,
                        if view.color_picker_open { FG_ACTIVE } else { FG_NORMAL },
                    );
                    if picker_resp.clicked() {
                        action = Some(UiAction::ToggleColorPicker(
                            ColorPickerAnchor::CompactPalette,
                        ));
                        picker_resp.surrender_focus();
                    }

                    // Remaining 11 flush color tiles (indices 0..11 of COMPACT_PALETTE_COLORS)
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
                            ne: if row == 0 && col == 5 { 4 } else { 0 },
                            sw: if row == 1 && col == 0 { 4 } else { 0 },
                            se: if row == 1 && col == 5 { 4 } else { 0 },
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

                    // Crisp outer border around the flush color block + active swatch frame on top
                    painter.rect_stroke(
                        grid_rect,
                        4.0,
                        Stroke::new(1.0, DOCK_BORDER),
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
        });

    action
}

fn icon_cell(
    ui: &mut egui::Ui,
    size: Vec2,
    icon: ToolIcon,
    active: bool,
    enabled: bool,
    tooltip: &str,
) -> bool {
    let sense = if enabled {
        Sense::click()
    } else {
        Sense::hover()
    };
    let (rect, resp) = ui.allocate_exact_size(size, sense);
    let fill = if active {
        CELL_ACTIVE_BG
    } else if enabled && resp.hovered() {
        CELL_HOVER
    } else {
        CELL_BG
    };
    let border = if active {
        CELL_ACTIVE_BORDER
    } else {
        CELL_BORDER
    };
    let fg = if !enabled {
        FG_DISABLED
    } else if active {
        FG_ACTIVE
    } else {
        FG_NORMAL
    };

    paint_cell_bg(ui.painter(), rect, fill, border);
    draw_icon(ui.painter(), rect.shrink(3.0), icon, fg);

    let resp = resp.on_hover_text(tooltip);
    if enabled && resp.clicked() {
        resp.surrender_focus();
        return true;
    }
    false
}

fn text_cell(
    ui: &mut egui::Ui,
    size: Vec2,
    label: &str,
    active: bool,
    tooltip: &str,
    font_size: f32,
) -> bool {
    let (rect, resp) = ui.allocate_exact_size(size, Sense::click());
    let fill = if active {
        CELL_ACTIVE_BG
    } else if resp.hovered() {
        CELL_HOVER
    } else {
        CELL_BG
    };
    let border = if active {
        CELL_ACTIVE_BORDER
    } else {
        CELL_BORDER
    };
    let fg = if active { FG_ACTIVE } else { FG_NORMAL };

    paint_cell_bg(ui.painter(), rect, fill, border);
    ui.painter().text(
        rect.center(),
        egui::Align2::CENTER_CENTER,
        label,
        FontId::monospace(font_size),
        fg,
    );

    let resp = resp.on_hover_text(tooltip);
    if resp.clicked() {
        resp.surrender_focus();
        return true;
    }
    false
}

fn mini_mode_pill(ui: &mut egui::Ui, label: &str, active: bool, tooltip: &str) -> bool {
    let (rect, resp) = ui.allocate_exact_size(Vec2::new(48.0, 17.0), Sense::click());
    let fill = if active {
        CELL_ACTIVE_BG
    } else if resp.hovered() {
        CELL_HOVER
    } else {
        CELL_BG
    };
    paint_cell_bg(
        ui.painter(),
        rect,
        fill,
        if active {
            CELL_ACTIVE_BORDER
        } else {
            CELL_BORDER
        },
    );
    ui.painter().text(
        rect.center(),
        egui::Align2::CENTER_CENTER,
        label,
        FontId::proportional(10.0),
        if active { FG_ACTIVE } else { FG_MUTED },
    );
    let resp = resp.on_hover_text(tooltip);
    if resp.clicked() {
        resp.surrender_focus();
        return true;
    }
    false
}

fn paint_cell_bg(painter: &egui::Painter, rect: Rect, fill: Color32, border: Color32) {
    painter.rect_filled(rect, 4.0, fill);
    painter.rect_stroke(rect, 4.0, Stroke::new(1.0, border), egui::StrokeKind::Inside);
}
