//! Concepts-style Radial Tool Wheel: 8 customizable pen/highlighter slots + interactive center hub.
//!
//! Supports both corner-pinned mode (`W`) and cursor-popped mode (`Q` tap or hold-drag-release).

use egui::{Color32, FontId, Pos2, Rect, Sense, Shape, Stroke, Vec2};

use crate::ink::InkKind;

use super::icons::{ToolIcon, draw_icon};
use super::presets::ToolPreset;
use super::{ColorPickerAnchor, UiAction};

pub const WHEEL_OUTER_R: f32 = 92.0;
pub const WHEEL_INNER_R: f32 = 43.0;
pub const WHEEL_DIAMETER: f32 = WHEEL_OUTER_R * 2.0 + 12.0;
const SLOTS: usize = 8;

/// Clamps a radial wheel center so the full wheel stays inside `viewport_pt`.
#[allow(dead_code)]
pub fn clamp_wheel_center(pos: Pos2, viewport_pt: Vec2) -> Pos2 {
    let margin = WHEEL_OUTER_R + 14.0;
    let max_x = (viewport_pt.x - margin).max(margin);
    let max_y = (viewport_pt.y - margin).max(margin);
    Pos2::new(pos.x.clamp(margin, max_x), pos.y.clamp(margin, max_y))
}

/// Returns the wedge index `0..8` (clockwise starting from 12 o'clock) if `pos` lies inside
/// `[inner_r, outer_r]` around `center`.
pub fn wedge_index_at(center: Pos2, pos: Pos2, inner_r: f32, outer_r: f32) -> Option<usize> {
    let d = pos - center;
    let r = d.length();
    if r < inner_r || r > outer_r {
        return None;
    }
    // Screen coordinates: +x right, +y down. 12 o'clock is -PI/2.
    let step = std::f32::consts::TAU / SLOTS as f32;
    let mut angle = d.y.atan2(d.x) + std::f32::consts::FRAC_PI_2 + step * 0.5;
    angle = angle.rem_euclid(std::f32::consts::TAU);
    Some(((angle / step).floor() as usize) % SLOTS)
}

pub struct RadialWheelView<'a> {
    pub presets: &'a [ToolPreset; 8],
    pub active_preset: usize,
    pub center_pt: Pos2,
    pub is_popup: bool,
    pub hovered_slot_override: Option<usize>,
}

pub fn show_radial_wheel(ctx: &egui::Context, view: &RadialWheelView<'_>) -> Option<UiAction> {
    let mut action: Option<UiAction> = None;
    let area_origin = view.center_pt - Vec2::splat(WHEEL_DIAMETER * 0.5);
    let order = if view.is_popup {
        egui::Order::Foreground
    } else {
        egui::Order::Middle
    };

    egui::Area::new(egui::Id::unique(if view.is_popup {
        "etch_radial_wheel_popup"
    } else {
        "etch_radial_wheel_pinned"
    }))
    .order(order)
    .fixed_pos(area_origin)
    .show(ctx, |ui| {
        let (rect, _) = ui.allocate_exact_size(Vec2::splat(WHEEL_DIAMETER), Sense::hover());
        let center = rect.center();
        let painter = ui.painter();

        if view.is_popup {
            painter.circle_stroke(
                center,
                WHEEL_OUTER_R + 4.0,
                Stroke::new(1.5, Color32::from_rgba_unmultiplied(56, 189, 248, 120)),
            );
        }

        // Subtle outer backdrop disc
        painter.circle_filled(
            center,
            WHEEL_OUTER_R + 1.5,
            Color32::from_rgba_unmultiplied(10, 10, 14, 210),
        );

        let step = std::f32::consts::TAU / SLOTS as f32;
        let half_gap = 0.018;

        for i in 0..SLOTS {
            let preset = &view.presets[i];
            let active = i == view.active_preset;
            let [pr, pg, pb, _] = preset.color;
            let preset_col = Color32::from_rgb(pr, pg, pb);

            let a_mid = -std::f32::consts::FRAC_PI_2 + i as f32 * step;
            let a0 = a_mid - step * 0.5 + half_gap;
            let a1 = a_mid + step * 0.5 - half_gap;

            // Interactive hit-box at wedge centroid
            let icon_r = (WHEEL_INNER_R + WHEEL_OUTER_R) * 0.5;
            let wedge_c = Pos2::new(center.x + a_mid.cos() * icon_r, center.y + a_mid.sin() * icon_r);
            let hit_rect = Rect::from_center_size(wedge_c, Vec2::splat(36.0));
            let resp = ui.interact(
                hit_rect,
                egui::Id::unique(("etch_wedge", view.is_popup, i)),
                Sense::click(),
            );
            let hovered =
                resp.hovered() || view.hovered_slot_override == Some(i);

            let fill = if active {
                Color32::from_rgba_unmultiplied(pr, pg, pb, 232)
            } else if hovered {
                Color32::from_rgba_unmultiplied(38, 40, 54, 242)
            } else {
                Color32::from_rgba_unmultiplied(20, 20, 28, 236)
            };
            let border = if active {
                Stroke::new(1.5, Color32::WHITE)
            } else if hovered {
                Stroke::new(1.5, preset_col)
            } else {
                Stroke::new(1.0, Color32::from_rgb(44, 44, 58))
            };

            draw_annular_wedge(painter, center, WHEEL_INNER_R + 2.0, WHEEL_OUTER_R, a0, a1, fill, border);

            // Colored outer rim accent on inactive wedges so each slot's ink color is obvious at a glance
            if !active {
                draw_arc_stroke(
                    painter,
                    center,
                    WHEEL_OUTER_R - 2.0,
                    a0 + 0.02,
                    a1 - 0.02,
                    Stroke::new(2.8, preset_col),
                );
            }

            // Contrast foreground color for active vs inactive wedge
            let lum = 0.2126 * pr as f32 + 0.7152 * pg as f32 + 0.0722 * pb as f32;
            let fg = if active {
                if lum > 140.0 {
                    Color32::from_rgb(12, 14, 20)
                } else {
                    Color32::WHITE
                }
            } else {
                preset_col
            };
            let text_fg = if active {
                fg
            } else {
                Color32::from_rgb(220, 226, 236)
            };

            // Mini nib / highlighter stroke icon + width label + slot number
            let icon_pos = Pos2::new(
                center.x + a_mid.cos() * (icon_r + 5.0),
                center.y + a_mid.sin() * (icon_r + 5.0) - 5.0,
            );
            draw_icon(
                painter,
                Rect::from_center_size(icon_pos, Vec2::splat(16.0)),
                match preset.kind {
                    InkKind::Pen => ToolIcon::Pen,
                    InkKind::Highlighter => ToolIcon::Highlighter,
                },
                fg,
            );
            let label_pos = Pos2::new(
                center.x + a_mid.cos() * (icon_r - 7.0),
                center.y + a_mid.sin() * (icon_r - 7.0) + 7.0,
            );
            painter.text(
                label_pos,
                egui::Align2::CENTER_CENTER,
                preset.format_width(),
                FontId::monospace(10.0),
                text_fg,
            );

            let resp = resp.on_hover_text(format!(
                "Slot {} · {} {}pt",
                i + 1,
                match preset.kind {
                    InkKind::Pen => "Pen",
                    InkKind::Highlighter => "Highlighter",
                },
                preset.format_width()
            ));
            if resp.clicked() {
                action = Some(UiAction::SelectPreset(i));
                resp.surrender_focus();
            }
        }

        // ── Center Hub ────────────────────────────────────────────────────────
        painter.circle_filled(center, WHEEL_INNER_R - 1.0, Color32::from_rgb(16, 16, 22));
        painter.circle_stroke(
            center,
            WHEEL_INNER_R - 1.0,
            Stroke::new(1.5, Color32::from_rgb(52, 52, 68)),
        );

        let active_p = &view.presets[view.active_preset];
        let [ar, ag, ab, _] = active_p.color;

        // Top of hub: width readout (click/drag horizontally to tune width)
        let w_rect = Rect::from_center_size(center + Vec2::new(0.0, -24.0), Vec2::new(56.0, 16.0));
        let w_resp = ui
            .interact(
                w_rect,
                egui::Id::unique(("etch_hub_width", view.is_popup)),
                Sense::click_and_drag(),
            )
            .on_hover_text("Drag horizontally to adjust stroke width");
        painter.text(
            w_rect.center(),
            egui::Align2::CENTER_CENTER,
            format!("{} px", active_p.format_width()),
            FontId::monospace(10.5),
            Color32::from_rgb(232, 238, 248),
        );
        if w_resp.dragged() && w_resp.drag_delta().x.abs() > 0.1 {
            let factor = (w_resp.drag_delta().x * 0.015).exp();
            action = Some(UiAction::ScaleActiveWidth(factor));
        }
        if w_resp.clicked() {
            w_resp.surrender_focus();
        }

        // Center color circle (click opens Copic perceptual color picker)
        let color_rect = Rect::from_center_size(center, Vec2::splat(26.0));
        let color_resp = ui
            .interact(
                color_rect,
                egui::Id::unique(("etch_hub_color", view.is_popup)),
                Sense::click(),
            )
            .on_hover_text("Open Copic perceptual color wheel (C)");
        painter.circle_filled(center, 12.5, Color32::from_rgb(ar, ag, ab));
        painter.circle_stroke(
            center,
            13.0,
            Stroke::new(
                if color_resp.hovered() { 2.0 } else { 1.2 },
                Color32::from_rgb(225, 232, 244),
            ),
        );
        if color_resp.clicked() {
            action = Some(UiAction::ToggleColorPicker(ColorPickerAnchor::RadialWheel));
            color_resp.surrender_focus();
        }

        // Left of center circle: Pen <-> Highlighter toggle for active slot
        let kind_rect = Rect::from_center_size(center + Vec2::new(-24.0, 0.0), Vec2::splat(16.0));
        let kind_resp = ui
            .interact(
                kind_rect,
                egui::Id::unique(("etch_hub_kind", view.is_popup)),
                Sense::click(),
            )
            .on_hover_text("Switch this slot between Pen and Highlighter");
        draw_icon(
            painter,
            kind_rect,
            match active_p.kind {
                InkKind::Pen => ToolIcon::Pen,
                InkKind::Highlighter => ToolIcon::Highlighter,
            },
            if kind_resp.hovered() {
                Color32::from_rgb(56, 189, 248)
            } else {
                Color32::from_rgb(170, 180, 196)
            },
        );
        if kind_resp.clicked() {
            action = Some(UiAction::TogglePresetKind(view.active_preset));
            kind_resp.surrender_focus();
        }

        // Bottom-left of hub: Smoothing % (click cycles, drag adjusts)
        let sm_rect = Rect::from_center_size(center + Vec2::new(-18.0, 22.0), Vec2::new(34.0, 14.0));
        let sm_resp = ui
            .interact(
                sm_rect,
                egui::Id::unique(("etch_hub_smooth", view.is_popup)),
                Sense::click_and_drag(),
            )
            .on_hover_text("Smoothing % (click to cycle or drag)");
        let sm_pct = (active_p.smoothing * 100.0).round() as u8;
        painter.text(
            sm_rect.center(),
            egui::Align2::CENTER_CENTER,
            format!("{sm_pct}%"),
            FontId::monospace(9.5),
            if sm_resp.hovered() {
                Color32::from_rgb(56, 189, 248)
            } else {
                Color32::from_rgb(156, 166, 184)
            },
        );
        if sm_resp.dragged() && sm_resp.drag_delta().x.abs() > 0.2 {
            let next = (active_p.smoothing + sm_resp.drag_delta().x * 0.006).clamp(0.0, 1.0);
            action = Some(UiAction::SetActiveSmoothing(next));
        } else if sm_resp.clicked() {
            let next = match sm_pct {
                0..=15 => 0.25,
                16..=40 => 0.50,
                41..=65 => 0.75,
                _ => 0.0,
            };
            action = Some(UiAction::SetActiveSmoothing(next));
            sm_resp.surrender_focus();
        }

        // Bottom-right of hub: Opacity % (click cycles, drag adjusts)
        let op_rect = Rect::from_center_size(center + Vec2::new(18.0, 22.0), Vec2::new(36.0, 14.0));
        let op_resp = ui
            .interact(
                op_rect,
                egui::Id::unique(("etch_hub_opacity", view.is_popup)),
                Sense::click_and_drag(),
            )
            .on_hover_text("Opacity % (click to cycle or drag)");
        let op_pct = active_p.opacity_percent();
        painter.text(
            op_rect.center(),
            egui::Align2::CENTER_CENTER,
            format!("{op_pct}%"),
            FontId::monospace(9.5),
            if op_resp.hovered() {
                Color32::from_rgb(56, 189, 248)
            } else {
                Color32::from_rgb(156, 166, 184)
            },
        );
        if op_resp.dragged() && op_resp.drag_delta().x.abs() > 0.2 {
            let next = (op_pct as f32 + op_resp.drag_delta().x * 0.6).round().clamp(15.0, 100.0) as u8;
            action = Some(UiAction::SetActiveOpacity(next));
        } else if op_resp.clicked() {
            let next = match op_pct {
                88..=100 => 75,
                63..=87 => 50,
                38..=62 => 30,
                _ => 100,
            };
            action = Some(UiAction::SetActiveOpacity(next));
            op_resp.surrender_focus();
        }
    });

    action
}

#[allow(clippy::too_many_arguments)]
fn draw_annular_wedge(
    painter: &egui::Painter,
    center: Pos2,
    r0: f32,
    r1: f32,
    a0: f32,
    a1: f32,
    fill: Color32,
    border: Stroke,
) {
    const STEPS: usize = 8;
    let mut pts = Vec::with_capacity((STEPS + 1) * 2);
    for s in 0..=STEPS {
        let a = a0 + (a1 - a0) * (s as f32 / STEPS as f32);
        pts.push(Pos2::new(center.x + a.cos() * r1, center.y + a.sin() * r1));
    }
    for s in (0..=STEPS).rev() {
        let a = a0 + (a1 - a0) * (s as f32 / STEPS as f32);
        pts.push(Pos2::new(center.x + a.cos() * r0, center.y + a.sin() * r0));
    }
    painter.add(Shape::convex_polygon(pts.clone(), fill, Stroke::NONE));
    painter.add(Shape::closed_line(pts, border));
}

fn draw_arc_stroke(
    painter: &egui::Painter,
    center: Pos2,
    r: f32,
    a0: f32,
    a1: f32,
    stroke: Stroke,
) {
    const STEPS: usize = 8;
    let pts: Vec<Pos2> = (0..=STEPS)
        .map(|s| {
            let a = a0 + (a1 - a0) * (s as f32 / STEPS as f32);
            Pos2::new(center.x + a.cos() * r, center.y + a.sin() * r)
        })
        .collect();
    painter.add(Shape::line(pts, stroke));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wedge_index_at_covers_all_eight_slots_clockwise_from_top() {
        let center = Pos2::new(300.0, 300.0);
        let r = (WHEEL_INNER_R + WHEEL_OUTER_R) * 0.5;
        for slot in 0..8 {
            let angle = -std::f32::consts::FRAC_PI_2 + slot as f32 * (std::f32::consts::TAU / 8.0);
            let p = Pos2::new(center.x + angle.cos() * r, center.y + angle.sin() * r);
            assert_eq!(wedge_index_at(center, p, WHEEL_INNER_R, WHEEL_OUTER_R), Some(slot));
        }
    }

    #[test]
    fn wedge_index_at_respects_inner_and_outer_bounds() {
        let center = Pos2::new(300.0, 300.0);
        assert_eq!(wedge_index_at(center, center, WHEEL_INNER_R, WHEEL_OUTER_R), None);
        assert_eq!(
            wedge_index_at(center, Pos2::new(300.0, 300.0 - WHEEL_INNER_R + 2.0), WHEEL_INNER_R, WHEEL_OUTER_R),
            None
        );
        assert_eq!(
            wedge_index_at(center, Pos2::new(300.0, 300.0 - WHEEL_OUTER_R - 2.0), WHEEL_INNER_R, WHEEL_OUTER_R),
            None
        );
    }

    #[test]
    fn clamp_wheel_center_keeps_wheel_inside_viewport() {
        let vp = Vec2::new(1440.0, 900.0);
        let tl = clamp_wheel_center(Pos2::new(0.0, 0.0), vp);
        assert!(tl.x >= WHEEL_OUTER_R + 14.0);
        assert!(tl.y >= WHEEL_OUTER_R + 14.0);
        let br = clamp_wheel_center(Pos2::new(1440.0, 900.0), vp);
        assert!(br.x <= vp.x - WHEEL_OUTER_R - 14.0);
        assert!(br.y <= vp.y - WHEEL_OUTER_R - 14.0);
    }
}
