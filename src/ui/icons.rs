//! Crisp minimalist vector icons drawn directly via `egui::Painter`.

use egui::{Color32, Pos2, Rect, Shape, Stroke, Vec2};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ToolIcon {
    #[allow(dead_code)]
    Pan,
    Select,
    Lasso,
    MultiLasso,
    Eraser,
    SliceEraser,
    Pen,
    Highlighter,
    #[allow(dead_code)]
    Line,
    Arrow,
    Box,
    Diamond,
    Circle,
    Undo,
    Redo,
    Fit,
    Grid,
    TouchPad,
    #[allow(dead_code)]
    CollapseLeft,
    #[allow(dead_code)]
    ExpandRight,
    Eye,
    EyeOff,
    Lock,
    Unlock,
    ChevronUp,
    ChevronDown,
    Export,
    Fullscreen,
    FullscreenExit,
    ColorWheel,
    GalleryGrid,
    WinMin,
    WinMax,
    WinClose,
}

pub fn draw_icon(painter: &egui::Painter, rect: Rect, icon: ToolIcon, color: Color32) {
    let c = rect.center();
    let s = rect.size().min_elem() * 0.36;
    let stroke = Stroke::new(1.55, color);
    let thin = Stroke::new(1.3, color);

    match icon {
        ToolIcon::Pan => {
            // Minimal 4-way crosshair arrows
            let arm = s * 0.9;
            let h = s * 0.28;
            painter.line_segment([Pos2::new(c.x - arm, c.y), Pos2::new(c.x + arm, c.y)], thin);
            painter.line_segment([Pos2::new(c.x, c.y - arm), Pos2::new(c.x, c.y + arm)], thin);
            for (dx, dy) in [(-1.0, 0.0), (1.0, 0.0), (0.0, -1.0), (0.0, 1.0)] {
                let tip = Pos2::new(c.x + dx * arm, c.y + dy * arm);
                let back = Pos2::new(tip.x - dx * h, tip.y - dy * h);
                let perp = Vec2::new(-dy * h, dx * h);
                painter.line_segment([tip, back + perp], thin);
                painter.line_segment([tip, back - perp], thin);
            }
        }
        ToolIcon::Select => {
            // Classic crisp pointer arrow cursor (tilted slightly like OS pointer)
            let pts = vec![
                Pos2::new(c.x - s * 0.56, c.y - s * 0.78),
                Pos2::new(c.x - s * 0.56, c.y + s * 0.62),
                Pos2::new(c.x - s * 0.14, c.y + s * 0.28),
                Pos2::new(c.x + s * 0.16, c.y + s * 0.82),
                Pos2::new(c.x + s * 0.36, c.y + s * 0.72),
                Pos2::new(c.x + s * 0.08, c.y + s * 0.18),
                Pos2::new(c.x + s * 0.60, c.y + s * 0.18),
            ];
            painter.add(Shape::closed_line(pts, stroke));
        }
        ToolIcon::Lasso => {
            // Smooth Ahmni-style oval lasso loop + knot
            let pts: Vec<Pos2> = (0..=18)
                .map(|i| {
                    let a = (i as f32 / 18.0) * std::f32::consts::TAU * 0.90 + 0.55;
                    Pos2::new(c.x + a.cos() * s * 0.92, c.y - s * 0.12 + a.sin() * s * 0.65)
                })
                .collect();
            painter.add(Shape::line(pts, stroke));
            painter.circle_stroke(Pos2::new(c.x + s * 0.38, c.y + s * 0.68), s * 0.22, thin);
        }
        ToolIcon::MultiLasso => {
            // Ahmni-style lasso loop with a crisp 4-point sparkle star on top-left
            let pts: Vec<Pos2> = (0..=16)
                .map(|i| {
                    // Leave a clean gap in the top-left quadrant for the star
                    let a = (i as f32 / 16.0) * std::f32::consts::TAU * 0.72 + 0.55;
                    Pos2::new(
                        c.x + s * 0.08 + a.cos() * s * 0.86,
                        c.y - s * 0.04 + a.sin() * s * 0.62,
                    )
                })
                .collect();
            painter.add(Shape::line(pts, stroke));
            painter.circle_stroke(Pos2::new(c.x + s * 0.44, c.y + s * 0.68), s * 0.20, thin);

            // 4-point sparkle star in the upper-left corner (two overlapping convex diamonds)
            let sc = Pos2::new(c.x - s * 0.56, c.y - s * 0.50);
            let outer = s * 0.52;
            let inner = s * 0.17;
            let vert_diamond = vec![
                Pos2::new(sc.x, sc.y - outer),
                Pos2::new(sc.x + inner, sc.y),
                Pos2::new(sc.x, sc.y + outer),
                Pos2::new(sc.x - inner, sc.y),
            ];
            let horiz_diamond = vec![
                Pos2::new(sc.x - outer, sc.y),
                Pos2::new(sc.x, sc.y - inner),
                Pos2::new(sc.x + outer, sc.y),
                Pos2::new(sc.x, sc.y + inner),
            ];
            painter.add(Shape::convex_polygon(vert_diamond, color, Stroke::NONE));
            painter.add(Shape::convex_polygon(horiz_diamond, color, Stroke::NONE));
        }
        ToolIcon::Eraser => {
            // Clean Ahmni-style tilted eraser + baseline
            let poly = vec![
                Pos2::new(c.x - s * 0.15, c.y - s * 0.72),
                Pos2::new(c.x + s * 0.82, c.y - s * 0.12),
                Pos2::new(c.x + s * 0.18, c.y + s * 0.72),
                Pos2::new(c.x - s * 0.78, c.y + s * 0.15),
            ];
            painter.add(Shape::closed_line(poly, stroke));
            painter.line_segment(
                [Pos2::new(c.x - s * 0.45, c.y - s * 0.2), Pos2::new(c.x + s * 0.4, c.y + s * 0.32)],
                thin,
            );
            painter.line_segment(
                [Pos2::new(c.x - s * 0.3, c.y + s * 0.78), Pos2::new(c.x + s * 0.85, c.y + s * 0.78)],
                thin,
            );
        }
        ToolIcon::Pen => {
            // Sleek diagonal pencil/pen body + sharp tip
            let tip = Pos2::new(c.x - s * 0.78, c.y + s * 0.78);
            let p1 = Pos2::new(c.x - s * 0.48, c.y + s * 0.14);
            let p2 = Pos2::new(c.x + s * 0.44, c.y - s * 0.78);
            let p3 = Pos2::new(c.x + s * 0.78, c.y - s * 0.44);
            let p4 = Pos2::new(c.x - s * 0.14, c.y + s * 0.48);
            painter.add(Shape::closed_line(vec![tip, p1, p2, p3, p4], stroke));
            painter.line_segment([p1, p4], thin);
            painter.line_segment(
                [Pos2::new(c.x + s * 0.24, c.y - s * 0.58), Pos2::new(c.x + s * 0.58, c.y - s * 0.24)],
                thin,
            );
        }
        ToolIcon::Highlighter => {
            // Clean chisel-tip marker + underline bar
            let body = vec![
                Pos2::new(c.x - s * 0.52, c.y + s * 0.24),
                Pos2::new(c.x + s * 0.42, c.y - s * 0.72),
                Pos2::new(c.x + s * 0.78, c.y - s * 0.36),
                Pos2::new(c.x - s * 0.16, c.y + s * 0.60),
            ];
            painter.add(Shape::closed_line(body, stroke));
            painter.line_segment(
                [Pos2::new(c.x - s * 0.82, c.y + s * 0.76), Pos2::new(c.x + s * 0.72, c.y + s * 0.76)],
                Stroke::new(2.0, color),
            );
        }
        ToolIcon::Line => {
            painter.line_segment(
                [Pos2::new(c.x - s * 0.78, c.y + s * 0.78), Pos2::new(c.x + s * 0.78, c.y - s * 0.78)],
                stroke,
            );
        }
        ToolIcon::Arrow => {
            let a = Pos2::new(c.x - s * 0.78, c.y + s * 0.74);
            let b = Pos2::new(c.x + s * 0.74, c.y - s * 0.74);
            painter.line_segment([a, b], stroke);
            painter.line_segment([b, Pos2::new(b.x - s * 0.62, b.y + s * 0.06)], stroke);
            painter.line_segment([b, Pos2::new(b.x - s * 0.06, b.y + s * 0.62)], stroke);
        }
        ToolIcon::Box => {
            painter.rect_stroke(
                Rect::from_center_size(c, Vec2::splat(s * 1.5)),
                1.5,
                stroke,
                egui::StrokeKind::Middle,
            );
        }
        ToolIcon::Diamond => {
            let pts = vec![
                Pos2::new(c.x, c.y - s * 0.88),
                Pos2::new(c.x + s * 0.88, c.y),
                Pos2::new(c.x, c.y + s * 0.88),
                Pos2::new(c.x - s * 0.88, c.y),
            ];
            painter.add(Shape::closed_line(pts, stroke));
        }
        ToolIcon::Circle => {
            painter.circle_stroke(c, s * 0.78, stroke);
        }
        ToolIcon::Undo => {
            let pts = vec![
                Pos2::new(c.x - s * 0.68, c.y - s * 0.14),
                Pos2::new(c.x + s * 0.24, c.y - s * 0.14),
                Pos2::new(c.x + s * 0.68, c.y + s * 0.24),
                Pos2::new(c.x + s * 0.42, c.y + s * 0.64),
                Pos2::new(c.x - s * 0.22, c.y + s * 0.64),
            ];
            painter.add(Shape::line(pts, stroke));
            let tip = Pos2::new(c.x - s * 0.72, c.y - s * 0.14);
            painter.line_segment([tip, Pos2::new(tip.x + s * 0.38, tip.y - s * 0.36)], stroke);
            painter.line_segment([tip, Pos2::new(tip.x + s * 0.38, tip.y + s * 0.36)], stroke);
        }
        ToolIcon::Redo => {
            let pts = vec![
                Pos2::new(c.x + s * 0.68, c.y - s * 0.14),
                Pos2::new(c.x - s * 0.24, c.y - s * 0.14),
                Pos2::new(c.x - s * 0.68, c.y + s * 0.24),
                Pos2::new(c.x - s * 0.42, c.y + s * 0.64),
                Pos2::new(c.x + s * 0.22, c.y + s * 0.64),
            ];
            painter.add(Shape::line(pts, stroke));
            let tip = Pos2::new(c.x + s * 0.72, c.y - s * 0.14);
            painter.line_segment([tip, Pos2::new(tip.x - s * 0.38, tip.y - s * 0.36)], stroke);
            painter.line_segment([tip, Pos2::new(tip.x - s * 0.38, tip.y + s * 0.36)], stroke);
        }
        ToolIcon::Fit => {
            // Diagonal expand-to-fit arrows (matches Ahmni's top-left zoom-fit icon)
            let a = Pos2::new(c.x - s * 0.72, c.y - s * 0.72);
            let b = Pos2::new(c.x + s * 0.72, c.y + s * 0.72);
            let h = s * 0.46;
            painter.line_segment([a, b], thin);
            painter.line_segment([a, Pos2::new(a.x + h, a.y)], thin);
            painter.line_segment([a, Pos2::new(a.x, a.y + h)], thin);
            painter.line_segment([b, Pos2::new(b.x - h, b.y)], thin);
            painter.line_segment([b, Pos2::new(b.x, b.y - h)], thin);
        }
        ToolIcon::Grid => {
            let step = s * 0.62;
            for dy in [-1.0, 0.0, 1.0] {
                for dx in [-1.0, 0.0, 1.0] {
                    painter.circle_filled(Pos2::new(c.x + dx * step, c.y + dy * step), 1.2, color);
                }
            }
        }
        ToolIcon::TouchPad => {
            // Minimalist touchpad frame with a centered touch-ripple ring + fingertip dot
            let pad = Rect::from_center_size(c, Vec2::new(s * 1.72, s * 1.32));
            painter.rect_stroke(pad, 2.2, thin, egui::StrokeKind::Middle);
            painter.circle_stroke(c, s * 0.36, thin);
            painter.circle_filled(c, s * 0.14, color);
        }
        ToolIcon::CollapseLeft => {
            let pts = vec![
                Pos2::new(c.x + s * 0.3, c.y - s * 0.58),
                Pos2::new(c.x - s * 0.35, c.y),
                Pos2::new(c.x + s * 0.3, c.y + s * 0.58),
            ];
            painter.add(Shape::line(pts, stroke));
        }
        ToolIcon::ExpandRight => {
            let pts = vec![
                Pos2::new(c.x - s * 0.3, c.y - s * 0.58),
                Pos2::new(c.x + s * 0.35, c.y),
                Pos2::new(c.x - s * 0.3, c.y + s * 0.58),
            ];
            painter.add(Shape::line(pts, stroke));
        }
        ToolIcon::Eye => {
            let pts_top: Vec<Pos2> = (0..=10)
                .map(|i| {
                    let t = i as f32 / 10.0;
                    let x = c.x - s * 0.92 + t * s * 1.84;
                    let y = c.y - (t * std::f32::consts::PI).sin() * s * 0.52;
                    Pos2::new(x, y)
                })
                .collect();
            let pts_bot: Vec<Pos2> = (0..=10)
                .map(|i| {
                    let t = i as f32 / 10.0;
                    let x = c.x - s * 0.92 + t * s * 1.84;
                    let y = c.y + (t * std::f32::consts::PI).sin() * s * 0.52;
                    Pos2::new(x, y)
                })
                .collect();
            painter.add(Shape::line(pts_top, thin));
            painter.add(Shape::line(pts_bot, thin));
            painter.circle_filled(c, s * 0.25, color);
        }
        ToolIcon::EyeOff => {
            let pts_top: Vec<Pos2> = (0..=10)
                .map(|i| {
                    let t = i as f32 / 10.0;
                    let x = c.x - s * 0.92 + t * s * 1.84;
                    let y = c.y - (t * std::f32::consts::PI).sin() * s * 0.48;
                    Pos2::new(x, y)
                })
                .collect();
            painter.add(Shape::line(pts_top, thin));
            painter.line_segment(
                [Pos2::new(c.x - s * 0.72, c.y + s * 0.68), Pos2::new(c.x + s * 0.72, c.y - s * 0.68)],
                thin,
            );
        }
        ToolIcon::Lock => {
            let body = Rect::from_center_size(
                Pos2::new(c.x, c.y + s * 0.26),
                Vec2::new(s * 1.15, s * 0.88),
            );
            painter.rect_stroke(body, 1.5, thin, egui::StrokeKind::Middle);
            let arch: Vec<Pos2> = (0..=8)
                .map(|i| {
                    let a = std::f32::consts::PI + (i as f32 / 8.0) * std::f32::consts::PI;
                    Pos2::new(c.x + a.cos() * s * 0.34, c.y - s * 0.18 + a.sin() * s * 0.42)
                })
                .collect();
            painter.add(Shape::line(arch, thin));
        }
        ToolIcon::Unlock => {
            let body = Rect::from_center_size(
                Pos2::new(c.x, c.y + s * 0.26),
                Vec2::new(s * 1.15, s * 0.88),
            );
            painter.rect_stroke(body, 1.5, thin, egui::StrokeKind::Middle);
            let arch: Vec<Pos2> = (0..=6)
                .map(|i| {
                    let a = std::f32::consts::PI + (i as f32 / 8.0) * std::f32::consts::PI;
                    Pos2::new(c.x + a.cos() * s * 0.34, c.y - s * 0.24 + a.sin() * s * 0.42)
                })
                .collect();
            painter.add(Shape::line(arch, thin));
        }
        ToolIcon::ChevronUp => {
            let pts = vec![
                Pos2::new(c.x - s * 0.58, c.y + s * 0.24),
                Pos2::new(c.x, c.y - s * 0.30),
                Pos2::new(c.x + s * 0.58, c.y + s * 0.24),
            ];
            painter.add(Shape::line(pts, stroke));
        }
        ToolIcon::ChevronDown => {
            let pts = vec![
                Pos2::new(c.x - s * 0.58, c.y - s * 0.24),
                Pos2::new(c.x, c.y + s * 0.30),
                Pos2::new(c.x + s * 0.58, c.y - s * 0.24),
            ];
            painter.add(Shape::line(pts, stroke));
        }
        ToolIcon::SliceEraser => {
            // Ahmni-style eraser with dashed slice line underneath
            let poly = vec![
                Pos2::new(c.x - s * 0.14, c.y - s * 0.72),
                Pos2::new(c.x + s * 0.80, c.y - s * 0.14),
                Pos2::new(c.x + s * 0.18, c.y + s * 0.66),
                Pos2::new(c.x - s * 0.76, c.y + s * 0.10),
            ];
            painter.add(Shape::closed_line(poly, stroke));
            painter.line_segment(
                [Pos2::new(c.x - s * 0.44, c.y - s * 0.22), Pos2::new(c.x + s * 0.38, c.y + s * 0.28)],
                thin,
            );
            // Dashed baseline distinguishes Slice from Whole-Stroke Eraser
            painter.line_segment(
                [Pos2::new(c.x - s * 0.74, c.y + s * 0.80), Pos2::new(c.x - s * 0.22, c.y + s * 0.80)],
                thin,
            );
            painter.line_segment(
                [Pos2::new(c.x + s * 0.10, c.y + s * 0.80), Pos2::new(c.x + s * 0.82, c.y + s * 0.80)],
                thin,
            );
        }
        ToolIcon::Export => {
            // Clean upward share/export arrow out of a subtle tray
            let tip = Pos2::new(c.x, c.y - s * 0.78);
            painter.line_segment([Pos2::new(c.x, c.y + s * 0.28), tip], stroke);
            painter.line_segment([tip, Pos2::new(c.x - s * 0.42, tip.y + s * 0.42)], stroke);
            painter.line_segment([tip, Pos2::new(c.x + s * 0.42, tip.y + s * 0.42)], stroke);
            let tray = vec![
                Pos2::new(c.x - s * 0.72, c.y + s * 0.18),
                Pos2::new(c.x - s * 0.72, c.y + s * 0.74),
                Pos2::new(c.x + s * 0.72, c.y + s * 0.74),
                Pos2::new(c.x + s * 0.72, c.y + s * 0.18),
            ];
            painter.add(Shape::line(tray, thin));
        }
        ToolIcon::Fullscreen => {
            // Crisp 4 outward corner brackets
            let e = s * 0.78;
            let k = s * 0.34;
            for (sx, sy) in [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
                let corner = Pos2::new(c.x + sx * e, c.y + sy * e);
                painter.line_segment([corner, Pos2::new(corner.x - sx * k, corner.y)], stroke);
                painter.line_segment([corner, Pos2::new(corner.x, corner.y - sy * k)], stroke);
            }
        }
        ToolIcon::FullscreenExit => {
            // Crisp 4 inward corner brackets
            let e = s * 0.36;
            let k = s * 0.42;
            for (sx, sy) in [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
                let corner = Pos2::new(c.x + sx * e, c.y + sy * e);
                painter.line_segment([corner, Pos2::new(corner.x + sx * k, corner.y)], stroke);
                painter.line_segment([corner, Pos2::new(corner.x, corner.y + sy * k)], stroke);
            }
        }
        ToolIcon::ColorWheel => {
            // Mini vibrant 6-hue ring icon for opening the Copic/OKLCH color picker
            let hues = [
                Color32::from_rgb(255, 79, 139),
                Color32::from_rgb(255, 212, 0),
                Color32::from_rgb(56, 229, 27),
                Color32::from_rgb(56, 189, 248),
                Color32::from_rgb(0, 136, 255),
                Color32::from_rgb(192, 132, 252),
            ];
            let r = s * 0.72;
            for (i, &col) in hues.iter().enumerate() {
                let a0 = (i as f32 / 6.0) * std::f32::consts::TAU;
                let a1 = ((i + 1) as f32 / 6.0) * std::f32::consts::TAU;
                let am = (a0 + a1) * 0.5;
                let p0 = Pos2::new(c.x + a0.cos() * r, c.y + a0.sin() * r);
                let pm = Pos2::new(c.x + am.cos() * r, c.y + am.sin() * r);
                let p1 = Pos2::new(c.x + a1.cos() * r, c.y + a1.sin() * r);
                painter.add(Shape::line(vec![p0, pm, p1], Stroke::new(2.2, col)));
            }
        }
        ToolIcon::GalleryGrid => {
            // Concepts-style crisp 2x2 filled square grid icon
            let gap = s * 0.16;
            let sq = s * 0.56;
            for gx in [-1.0f32, 1.0] {
                for gy in [-1.0f32, 1.0] {
                    let center = Pos2::new(c.x + gx * (sq * 0.5 + gap), c.y + gy * (sq * 0.5 + gap));
                    let r = Rect::from_center_size(center, Vec2::splat(sq));
                    painter.rect_filled(r, 1.5, color);
                }
            }
        }
        ToolIcon::WinMin => {
            painter.line_segment(
                [Pos2::new(c.x - s * 0.65, c.y), Pos2::new(c.x + s * 0.65, c.y)],
                thin,
            );
        }
        ToolIcon::WinMax => {
            let r = Rect::from_center_size(c, Vec2::splat(s * 1.15));
            painter.rect_stroke(r, 1.5, thin, egui::StrokeKind::Middle);
        }
        ToolIcon::WinClose => {
            let d = s * 0.58;
            painter.line_segment([Pos2::new(c.x - d, c.y - d), Pos2::new(c.x + d, c.y + d)], thin);
            painter.line_segment([Pos2::new(c.x + d, c.y - d), Pos2::new(c.x - d, c.y + d)], thin);
        }
    }
}
