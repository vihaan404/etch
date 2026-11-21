//! Justin Sung–style collapsible compact floating palette (top-left).
//!
//! Zero nested menus: utility row, 2×6 crisp vector tool/shape/undo grid,
//! 6 one-click stroke-width presets (`2/3/4/8/12/20` for pens), and 2×6 high-contrast color grid.

use egui::{Color32, CornerRadius, FontId, Rect, Sense, Stroke, Vec2};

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

pub const COMPACT_PALETTE_WIDTH: f32 = 198.0;

pub struct CompactPaletteView<'a> {
    pub collapsed: bool,
    pub tool: ActiveToolKind,
    pub shape_kind: ShapeKind,
    pub lasso_mode: LassoMode,
    pub eraser_mode: EraserMode,
    pub selection_len: usize,
    pub is_pan_active: bool,
    pub grid_enabled: bool,
    pub wheel_pinned: bool,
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

    egui::Area::new(egui::Id::unique("etch_compact_palette"))
        .anchor(egui::Align2::LEFT_TOP, Vec2::new(14.0, 14.0))
        .show(ctx, |ui| {
            let frame = egui::Frame::NONE
                .fill(Color32::from_rgba_unmultiplied(16, 16, 22, 234))
                .stroke(Stroke::new(1.0, Color32::from_rgb(44, 44, 56)))
                .corner_radius(CornerRadius::same(9))
                .inner_margin(if view.collapsed {
                    egui::Margin::symmetric(6, 5)
                } else {
                    egui::Margin::same(7)
                });

            frame.show(ui, |ui| {
                if view.collapsed {
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing = Vec2::new(4.0, 0.0);
                        if icon_cell(
                            ui,
                            Vec2::new(24.0, 22.0),
                            ToolIcon::ExpandRight,
                            false,
                            true,
                            "Expand palette (Tab)",
                        ) {
                            action = Some(UiAction::SetPaletteCollapsed(false));
                        }

                        // Active color dot + width readout pill
                        let [r, g, b, _] = view.active_preset.color;
                        let (pill_rect, pill_resp) =
                            ui.allocate_exact_size(Vec2::new(48.0, 22.0), Sense::click());
                        ui.painter().rect_filled(
                            pill_rect,
                            5.0,
                            Color32::from_rgb(26, 26, 36),
                        );
                        ui.painter().rect_stroke(
                            pill_rect,
                            5.0,
                            Stroke::new(1.0, Color32::from_rgb(48, 48, 62)),
                            egui::StrokeKind::Inside,
                        );
                        let dot_c = pill_rect.left_center() + Vec2::new(11.0, 0.0);
                        ui.painter()
                            .circle_filled(dot_c, 5.5, Color32::from_rgb(r, g, b));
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
                            pill_rect.right_center() - Vec2::new(7.0, 0.0),
                            egui::Align2::RIGHT_CENTER,
                            label,
                            FontId::monospace(10.5),
                            Color32::from_rgb(228, 234, 244),
                        );
                        let pill_resp = pill_resp.on_hover_text("Expand palette (Tab)");
                        if pill_resp.clicked() {
                            action = Some(UiAction::SetPaletteCollapsed(false));
                            pill_resp.surrender_focus();
                        }

                        if icon_cell(
                            ui,
                            Vec2::new(24.0, 22.0),
                            ToolIcon::Wheel,
                            view.wheel_pinned,
                            true,
                            "Toggle pinned radial wheel (W)",
                        ) {
                            action = Some(UiAction::ToggleWheelPinned);
                        }
                        if icon_cell(
                            ui,
                            Vec2::new(24.0, 22.0),
                            ToolIcon::Fit,
                            false,
                            true,
                            "Zoom to fit whole map (F)",
                        ) {
                            action = Some(UiAction::ZoomToFit);
                        }
                    });
                    return;
                }

                ui.set_width(COMPACT_PALETTE_WIDTH - 14.0);
                ui.spacing_mut().item_spacing = Vec2::new(3.0, 4.0);

                // Row 0: Utility mini-row (6 × 28×20)
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing = Vec2::new(3.0, 0.0);
                    let cell = Vec2::new(28.0, 20.0);
                    if icon_cell(
                        ui,
                        cell,
                        ToolIcon::CollapseLeft,
                        false,
                        true,
                        "Collapse palette (Tab)",
                    ) {
                        action = Some(UiAction::SetPaletteCollapsed(true));
                    }
                    if icon_cell(
                        ui,
                        cell,
                        ToolIcon::Fit,
                        false,
                        true,
                        "Zoom to fit whole map (F)",
                    ) {
                        action = Some(UiAction::ZoomToFit);
                    }
                    let z_txt = if (view.zoom_pct - 100.0).abs() < 1.0 {
                        "100".to_owned()
                    } else if view.zoom_pct < 10.0 {
                        format!("{:.0}%", view.zoom_pct)
                    } else {
                        format!("{:.0}%", view.zoom_pct)
                    };
                    if text_cell(
                        ui,
                        cell,
                        &z_txt,
                        false,
                        "Reset view to 100% at origin (0)",
                    ) {
                        action = Some(UiAction::ResetCamera);
                    }
                    if icon_cell(
                        ui,
                        cell,
                        ToolIcon::Grid,
                        view.grid_enabled,
                        true,
                        "Toggle dot grid (G)",
                    ) {
                        action = Some(UiAction::ToggleGrid);
                    }
                    if icon_cell(
                        ui,
                        cell,
                        ToolIcon::Wheel,
                        view.wheel_pinned,
                        true,
                        "Toggle Concepts radial wheel (W · Q at cursor)",
                    ) {
                        action = Some(UiAction::ToggleWheelPinned);
                    }
                    if icon_cell(
                        ui,
                        cell,
                        ToolIcon::ColorWheel,
                        view.color_picker_open,
                        true,
                        "Perceptual Copic color wheel (C)",
                    ) {
                        action = Some(UiAction::ToggleColorPicker(
                            ColorPickerAnchor::CompactPalette,
                        ));
                    }
                });

                let tool_cell = Vec2::new(28.0, 26.0);
                let tool_active = !view.is_pan_active;

                // Row 1: Primary tools (Pan, Lasso, Eraser, Pen, Highlighter, Line)
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing = Vec2::new(3.0, 0.0);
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
                        "Monoline Pen (P)",
                    ) {
                        action = Some(UiAction::SelectTool(ActiveToolKind::Pen));
                    }
                    if icon_cell(
                        ui,
                        tool_cell,
                        ToolIcon::Highlighter,
                        tool_active && view.tool == ActiveToolKind::Highlighter,
                        true,
                        "Highlighter behind ink (M)",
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

                // Row 2: Undo / Redo + Quick Shapes (Arrow, Box, Diamond, Circle)
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing = Vec2::new(3.0, 0.0);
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

                // Contextual 1-line micro-strip for Lasso / Eraser mode
                if tool_active && view.tool == ActiveToolKind::Lasso {
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing = Vec2::new(4.0, 0.0);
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
                                    .font(FontId::monospace(10.0))
                                    .color(Color32::from_rgb(125, 211, 252)),
                            );
                        }
                    });
                } else if tool_active && view.tool == ActiveToolKind::Eraser {
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing = Vec2::new(4.0, 0.0);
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

                // Row 3: 6 one-click width presets (`2, 3, 4, 8, 12, 20` for pens)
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
                    ui.spacing_mut().item_spacing = Vec2::new(3.0, 0.0);
                    let w_cell = Vec2::new(28.0, 22.0);
                    for w in widths {
                        let selected = (current_w - w).abs() < 0.4;
                        let label = format!("{w:.0}");
                        if text_cell(ui, w_cell, &label, selected, "Stroke width preset ([ / ])") {
                            action = Some(UiAction::SetWidthPt(w));
                        }
                    }
                });

                // Rows 4–5: 2-row × 6-column high-contrast color grid
                let active_rgb = [
                    view.active_preset.color[0],
                    view.active_preset.color[1],
                    view.active_preset.color[2],
                ];
                for row in 0..2 {
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing = Vec2::new(3.0, 0.0);
                        for col in 0..6 {
                            let c = COMPACT_PALETTE_COLORS[row * 6 + col];
                            let rgb = [c[0], c[1], c[2]];
                            let selected = rgb == active_rgb;
                            let (rect, resp) =
                                ui.allocate_exact_size(Vec2::new(28.0, 20.0), Sense::click());
                            ui.painter().rect_filled(
                                rect,
                                3.5,
                                Color32::from_rgb(c[0], c[1], c[2]),
                            );
                            if selected {
                                ui.painter().rect_stroke(
                                    rect.shrink(1.0),
                                    3.0,
                                    Stroke::new(2.0, Color32::from_rgb(12, 12, 18)),
                                    egui::StrokeKind::Inside,
                                );
                                ui.painter().rect_stroke(
                                    rect,
                                    3.5,
                                    Stroke::new(1.8, Color32::WHITE),
                                    egui::StrokeKind::Inside,
                                );
                            } else if resp.hovered() {
                                ui.painter().rect_stroke(
                                    rect,
                                    3.5,
                                    Stroke::new(1.2, Color32::from_rgb(220, 228, 240)),
                                    egui::StrokeKind::Inside,
                                );
                            }
                            if resp.clicked() {
                                action = Some(UiAction::SetColorRgb(rgb));
                                resp.surrender_focus();
                            }
                        }
                    });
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
        Color32::from_rgb(56, 189, 248)
    } else if enabled && resp.hovered() {
        Color32::from_rgb(40, 42, 56)
    } else {
        Color32::from_rgb(26, 26, 35)
    };
    let border = if active {
        Color32::from_rgb(125, 211, 252)
    } else {
        Color32::from_rgb(44, 44, 58)
    };
    let fg = if !enabled {
        Color32::from_rgb(80, 86, 98)
    } else if active {
        Color32::from_rgb(10, 16, 24)
    } else {
        Color32::from_rgb(214, 220, 232)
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
) -> bool {
    let (rect, resp) = ui.allocate_exact_size(size, Sense::click());
    let fill = if active {
        Color32::from_rgb(56, 189, 248)
    } else if resp.hovered() {
        Color32::from_rgb(40, 42, 56)
    } else {
        Color32::from_rgb(26, 26, 35)
    };
    let border = if active {
        Color32::from_rgb(125, 211, 252)
    } else {
        Color32::from_rgb(44, 44, 58)
    };
    let fg = if active {
        Color32::from_rgb(10, 16, 24)
    } else {
        Color32::from_rgb(212, 218, 230)
    };

    paint_cell_bg(ui.painter(), rect, fill, border);
    ui.painter().text(
        rect.center(),
        egui::Align2::CENTER_CENTER,
        label,
        FontId::monospace(10.5),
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
    let (rect, resp) = ui.allocate_exact_size(Vec2::new(50.0, 18.0), Sense::click());
    let fill = if active {
        Color32::from_rgb(56, 189, 248)
    } else if resp.hovered() {
        Color32::from_rgb(38, 40, 52)
    } else {
        Color32::from_rgb(26, 26, 35)
    };
    paint_cell_bg(
        ui.painter(),
        rect,
        fill,
        if active {
            Color32::from_rgb(125, 211, 252)
        } else {
            Color32::from_rgb(44, 44, 58)
        },
    );
    ui.painter().text(
        rect.center(),
        egui::Align2::CENTER_CENTER,
        label,
        FontId::proportional(10.5),
        if active {
            Color32::from_rgb(10, 16, 24)
        } else {
            Color32::from_rgb(200, 208, 220)
        },
    );
    let resp = resp.on_hover_text(tooltip);
    if resp.clicked() {
        resp.surrender_focus();
        return true;
    }
    false
}

fn paint_cell_bg(painter: &egui::Painter, rect: Rect, fill: Color32, border: Color32) {
    painter.rect_filled(rect, 4.5, fill);
    painter.rect_stroke(rect, 4.5, Stroke::new(1.0, border), egui::StrokeKind::Inside);
}
