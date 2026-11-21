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
    Grid,
    CollapseLeft,
    ExpandRight,
    Eye,
    EyeOff,
    Lock,
    Unlock,
    ChevronUp,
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
        ToolIcon::Grid => {
            // 3x3 dot grid
            let step = s * 0.65;
            for dy in [-1.0, 0.0, 1.0] {
                for dx in [-1.0, 0.0, 1.0] {
                    painter.circle_filled(Pos2::new(c.x + dx * step, c.y + dy * step), 1.35, color);
                }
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
        ToolIcon::Eye => {
            let pts_top: Vec<Pos2> = (0..=8)
                .map(|i| {
                    let t = i as f32 / 8.0;
                    let x = c.x - s * 0.95 + t * s * 1.9;
                    let y = c.y - (t * std::f32::consts::PI).sin() * s * 0.55;
                    Pos2::new(x, y)
                })
                .collect();
            let pts_bot: Vec<Pos2> = (0..=8)
                .map(|i| {
                    let t = i as f32 / 8.0;
                    let x = c.x - s * 0.95 + t * s * 1.9;
                    let y = c.y + (t * std::f32::consts::PI).sin() * s * 0.55;
                    Pos2::new(x, y)
                })
                .collect();
            painter.add(Shape::line(pts_top, thin));
            painter.add(Shape::line(pts_bot, thin));
            painter.circle_filled(c, s * 0.28, color);
        }
        ToolIcon::EyeOff => {
            let pts_top: Vec<Pos2> = (0..=8)
                .map(|i| {
                    let t = i as f32 / 8.0;
                    let x = c.x - s * 0.95 + t * s * 1.9;
                    let y = c.y - (t * std::f32::consts::PI).sin() * s * 0.5;
                    Pos2::new(x, y)
                })
                .collect();
            painter.add(Shape::line(pts_top, thin));
            painter.line_segment(
                [Pos2::new(c.x - s * 0.75, c.y + s * 0.7), Pos2::new(c.x + s * 0.75, c.y - s * 0.7)],
                thin,
            );
        }
        ToolIcon::Lock => {
            let body = Rect::from_center_size(
                Pos2::new(c.x, c.y + s * 0.25),
                Vec2::new(s * 1.25, s * 0.95),
            );
            painter.rect_stroke(body, 1.5, thin, egui::StrokeKind::Middle);
            let arch: Vec<Pos2> = (0..=8)
                .map(|i| {
                    let a = std::f32::consts::PI + (i as f32 / 8.0) * std::f32::consts::PI;
                    Pos2::new(c.x + a.cos() * s * 0.38, c.y - s * 0.2 + a.sin() * s * 0.45)
                })
                .collect();
            painter.add(Shape::line(arch, thin));
        }
        ToolIcon::Unlock => {
            let body = Rect::from_center_size(
                Pos2::new(c.x, c.y + s * 0.25),
                Vec2::new(s * 1.25, s * 0.95),
            );
            painter.rect_stroke(body, 1.5, thin, egui::StrokeKind::Middle);
            let arch: Vec<Pos2> = (0..=6)
                .map(|i| {
                    let a = std::f32::consts::PI + (i as f32 / 8.0) * std::f32::consts::PI;
                    Pos2::new(c.x + a.cos() * s * 0.38, c.y - s * 0.25 + a.sin() * s * 0.45)
                })
                .collect();
            painter.add(Shape::line(arch, thin));
        }
        ToolIcon::ChevronUp => {
            let pts = vec![
                Pos2::new(c.x - s * 0.65, c.y + s * 0.3),
                Pos2::new(c.x, c.y - s * 0.35),
                Pos2::new(c.x + s * 0.65, c.y + s * 0.3),
            ];
            painter.add(Shape::line(pts, stroke));
        }
    }
}
