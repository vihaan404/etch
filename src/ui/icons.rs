//! Crisp vector icons drawn directly via `egui::Painter` (zero font-glyph dependency).

use egui::{Color32, Pos2, Rect, Shape, Stroke, Vec2};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ToolIcon {
    Pan,
    Lasso,
    Eraser,
    Pen,
    Highlighter,
    Line,
    Arrow,
    Box,
    Diamond,
    Circle,
    Undo,
    Redo,
    Fit,
    Grid,
    Wheel,
    ColorWheel,
    CollapseLeft,
    ExpandRight,
}

pub fn draw_icon(painter: &egui::Painter, rect: Rect, icon: ToolIcon, color: Color32) {
    let c = rect.center();
    let s = rect.size().min_elem() * 0.36;
    let stroke = Stroke::new(1.5, color);
    let thin = Stroke::new(1.2, color);

    match icon {
        ToolIcon::Pan => {
            // 4-way pan arrows
            painter.line_segment([Pos2::new(c.x - s, c.y), Pos2::new(c.x + s, c.y)], thin);
            painter.line_segment([Pos2::new(c.x, c.y - s), Pos2::new(c.x, c.y + s)], thin);
            let h = s * 0.32;
            painter.line_segment([Pos2::new(c.x - s, c.y), Pos2::new(c.x - s + h, c.y - h)], thin);
            painter.line_segment([Pos2::new(c.x - s, c.y), Pos2::new(c.x - s + h, c.y + h)], thin);
            painter.line_segment([Pos2::new(c.x + s, c.y), Pos2::new(c.x + s - h, c.y - h)], thin);
            painter.line_segment([Pos2::new(c.x + s, c.y), Pos2::new(c.x + s - h, c.y + h)], thin);
            painter.line_segment([Pos2::new(c.x, c.y - s), Pos2::new(c.x - h, c.y - s + h)], thin);
            painter.line_segment([Pos2::new(c.x, c.y - s), Pos2::new(c.x + h, c.y - s + h)], thin);
            painter.line_segment([Pos2::new(c.x, c.y + s), Pos2::new(c.x - h, c.y + s - h)], thin);
            painter.line_segment([Pos2::new(c.x, c.y + s), Pos2::new(c.x + h, c.y + s - h)], thin);
        }
        ToolIcon::Lasso => {
            // Dashed-feel open loop + small knot at bottom-right
            let pts: Vec<Pos2> = (0..=14)
                .map(|i| {
                    let a = (i as f32 / 14.0) * std::f32::consts::TAU * 0.86 + 0.4;
                    Pos2::new(c.x + a.cos() * s * 0.9, c.y - s * 0.1 + a.sin() * s * 0.68)
                })
                .collect();
            painter.add(Shape::line(pts, stroke));
            painter.circle_stroke(Pos2::new(c.x + s * 0.55, c.y + s * 0.65), s * 0.24, thin);
        }
        ToolIcon::Eraser => {
            // Angled eraser block
            let poly = vec![
                Pos2::new(c.x - s * 0.2, c.y - s * 0.7),
                Pos2::new(c.x + s * 0.85, c.y - s * 0.15),
                Pos2::new(c.x + s * 0.2, c.y + s * 0.75),
                Pos2::new(c.x - s * 0.85, c.y + s * 0.2),
            ];
            painter.add(Shape::closed_line(poly, stroke));
            painter.line_segment(
                [Pos2::new(c.x - s * 0.45, c.y - s * 0.15), Pos2::new(c.x + s * 0.35, c.y + s * 0.3)],
                thin,
            );
        }
        ToolIcon::Pen => {
            // Sleek angled pen nib
            let tip = Pos2::new(c.x - s * 0.75, c.y + s * 0.75);
            let top = Pos2::new(c.x + s * 0.75, c.y - s * 0.75);
            let left = Pos2::new(c.x - s * 0.45, c.y + s * 0.15);
            let right = Pos2::new(c.x - s * 0.15, c.y + s * 0.45);
            painter.add(Shape::line(vec![left, tip, right, top, left], stroke));
            painter.line_segment(
                [Pos2::new(c.x + s * 0.35, c.y - s * 0.35), Pos2::new(c.x + s * 0.65, c.y - s * 0.05)],
                thin,
            );
        }
        ToolIcon::Highlighter => {
            // Chisel-tip marker + swipe bar underneath
            let body = vec![
                Pos2::new(c.x - s * 0.55, c.y + s * 0.25),
                Pos2::new(c.x + s * 0.45, c.y - s * 0.75),
                Pos2::new(c.x + s * 0.85, c.y - s * 0.35),
                Pos2::new(c.x - s * 0.15, c.y + s * 0.65),
            ];
            painter.add(Shape::closed_line(body, stroke));
            painter.line_segment(
                [Pos2::new(c.x - s * 0.85, c.y + s * 0.75), Pos2::new(c.x + s * 0.65, c.y + s * 0.75)],
                Stroke::new(2.2, color),
            );
        }
        ToolIcon::Line => {
            painter.line_segment(
                [Pos2::new(c.x - s * 0.8, c.y + s * 0.8), Pos2::new(c.x + s * 0.8, c.y - s * 0.8)],
                stroke,
            );
            painter.circle_filled(Pos2::new(c.x - s * 0.8, c.y + s * 0.8), 1.8, color);
            painter.circle_filled(Pos2::new(c.x + s * 0.8, c.y - s * 0.8), 1.8, color);
        }
        ToolIcon::Arrow => {
            let a = Pos2::new(c.x - s * 0.8, c.y + s * 0.75);
            let b = Pos2::new(c.x + s * 0.75, c.y - s * 0.75);
            painter.line_segment([a, b], stroke);
            painter.line_segment([b, Pos2::new(b.x - s * 0.65, b.y + s * 0.08)], stroke);
            painter.line_segment([b, Pos2::new(b.x - s * 0.08, b.y + s * 0.65)], stroke);
        }
        ToolIcon::Box => {
            painter.rect_stroke(
                Rect::from_center_size(c, Vec2::splat(s * 1.55)),
                1.5,
                stroke,
                egui::StrokeKind::Middle,
            );
        }
        ToolIcon::Diamond => {
            let pts = vec![
                Pos2::new(c.x, c.y - s * 0.9),
                Pos2::new(c.x + s * 0.9, c.y),
                Pos2::new(c.x, c.y + s * 0.9),
                Pos2::new(c.x - s * 0.9, c.y),
            ];
            painter.add(Shape::closed_line(pts, stroke));
        }
        ToolIcon::Circle => {
            painter.circle_stroke(c, s * 0.82, stroke);
        }
        ToolIcon::Undo => {
            let pts = vec![
                Pos2::new(c.x - s * 0.7, c.y - s * 0.1),
                Pos2::new(c.x + s * 0.25, c.y - s * 0.1),
                Pos2::new(c.x + s * 0.7, c.y + s * 0.25),
                Pos2::new(c.x + s * 0.45, c.y + s * 0.65),
                Pos2::new(c.x - s * 0.25, c.y + s * 0.65),
            ];
            painter.add(Shape::line(pts, stroke));
            let tip = Pos2::new(c.x - s * 0.75, c.y - s * 0.1);
            painter.line_segment([tip, Pos2::new(tip.x + s * 0.42, tip.y - s * 0.42)], stroke);
            painter.line_segment([tip, Pos2::new(tip.x + s * 0.42, tip.y + s * 0.42)], stroke);
        }
        ToolIcon::Redo => {
            let pts = vec![
                Pos2::new(c.x + s * 0.7, c.y - s * 0.1),
                Pos2::new(c.x - s * 0.25, c.y - s * 0.1),
                Pos2::new(c.x - s * 0.7, c.y + s * 0.25),
                Pos2::new(c.x - s * 0.45, c.y + s * 0.65),
                Pos2::new(c.x + s * 0.25, c.y + s * 0.65),
            ];
            painter.add(Shape::line(pts, stroke));
            let tip = Pos2::new(c.x + s * 0.75, c.y - s * 0.1);
            painter.line_segment([tip, Pos2::new(tip.x - s * 0.42, tip.y - s * 0.42)], stroke);
            painter.line_segment([tip, Pos2::new(tip.x - s * 0.42, tip.y + s * 0.42)], stroke);
        }
        ToolIcon::Fit => {
            // Four corner brackets
            let r = s * 0.85;
            let l = s * 0.42;
            for (sx, sy) in [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
                let corner = Pos2::new(c.x + sx * r, c.y + sy * r);
                painter.line_segment([corner, Pos2::new(corner.x - sx * l, corner.y)], thin);
                painter.line_segment([corner, Pos2::new(corner.x, corner.y - sy * l)], thin);
            }
        }
        ToolIcon::Grid => {
            // 3x3 dot grid
            let step = s * 0.65;
            for dy in [-1.0, 0.0, 1.0] {
                for dx in [-1.0, 0.0, 1.0] {
                    painter.circle_filled(Pos2::new(c.x + dx * step, c.y + dy * step), 1.35, color);
                }
            }
        }
        ToolIcon::Wheel => {
            // Concentric radial wheel icon
            painter.circle_stroke(c, s * 0.85, thin);
            painter.circle_stroke(c, s * 0.34, thin);
            for k in 0..4 {
                let a = k as f32 * std::f32::consts::FRAC_PI_2;
                painter.line_segment(
                    [
                        Pos2::new(c.x + a.cos() * s * 0.34, c.y + a.sin() * s * 0.34),
                        Pos2::new(c.x + a.cos() * s * 0.85, c.y + a.sin() * s * 0.85),
                    ],
                    thin,
                );
            }
        }
        ToolIcon::ColorWheel => {
            // Mini 6-segment chromatic ring
            const COLORS: [Color32; 6] = [
                Color32::from_rgb(251, 113, 133),
                Color32::from_rgb(250, 204, 21),
                Color32::from_rgb(74, 222, 128),
                Color32::from_rgb(56, 189, 248),
                Color32::from_rgb(192, 132, 252),
                Color32::from_rgb(251, 146, 60),
            ];
            let r = s * 0.72;
            for (i, &col) in COLORS.iter().enumerate() {
                let a0 = (i as f32 / 6.0) * std::f32::consts::TAU;
                let a1 = ((i + 1) as f32 / 6.0) * std::f32::consts::TAU;
                painter.line_segment(
                    [
                        Pos2::new(c.x + a0.cos() * r, c.y + a0.sin() * r),
                        Pos2::new(c.x + a1.cos() * r, c.y + a1.sin() * r),
                    ],
                    Stroke::new(2.3, col),
                );
            }
        }
        ToolIcon::CollapseLeft => {
            let pts = vec![
                Pos2::new(c.x + s * 0.35, c.y - s * 0.65),
                Pos2::new(c.x - s * 0.4, c.y),
                Pos2::new(c.x + s * 0.35, c.y + s * 0.65),
            ];
            painter.add(Shape::line(pts, stroke));
        }
        ToolIcon::ExpandRight => {
            let pts = vec![
                Pos2::new(c.x - s * 0.35, c.y - s * 0.65),
                Pos2::new(c.x + s * 0.4, c.y),
                Pos2::new(c.x - s * 0.35, c.y + s * 0.65),
            ];
            painter.add(Shape::line(pts, stroke));
        }
    }
}
