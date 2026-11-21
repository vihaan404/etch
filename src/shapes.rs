//! Quick shape primitives (Line, Arrow, Box, Diamond, Circle) + Shift straight-line snap.
//!
//! All shapes are emitted as standard monoline `Stroke`s so they automatically participate in
//! `rstar` culling, analytic SDF rendering, stroke/slice erasing, lasso transform, and recolor.

use glam::DVec2;

use crate::ink::{InkKind, Stroke};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShapeKind {
    Line,
    Arrow,
    Box,
    Diamond,
    Circle,
}

impl ShapeKind {
    #[allow(dead_code)]
    pub fn label(self) -> &'static str {
        match self {
            Self::Line => "Line",
            Self::Arrow => "Arrow",
            Self::Box => "Box",
            Self::Diamond => "Diamond",
            Self::Circle => "Circle",
        }
    }
}

/// Interactive drag builder for quick geometric shapes.
#[derive(Debug, Clone)]
pub struct ShapeBuilder {
    pub shape: ShapeKind,
    pub kind: InkKind,
    pub color: [u8; 4],
    pub width: f64,
    pub start: DVec2,
    pub current: DVec2,
    pub constrained: bool,
}

impl ShapeBuilder {
    pub fn begin(
        shape: ShapeKind,
        start: DVec2,
        kind: InkKind,
        color: [u8; 4],
        width: f64,
    ) -> Self {
        Self {
            shape,
            kind,
            color,
            width,
            start,
            current: start,
            constrained: false,
        }
    }

    pub fn update(&mut self, current: DVec2, constrained: bool) {
        self.current = current;
        self.constrained = constrained;
    }

    pub fn preview(&self) -> Stroke {
        let pts = build_shape_points(self.shape, self.start, self.current, self.width, self.constrained);
        Stroke::from_positions(0, self.kind, self.color, self.width, &pts)
    }

    pub fn finish(self, id: u64) -> Stroke {
        let mut s = self.preview();
        s.id = id;
        s
    }
}

/// Snaps `end` relative to `start`:
/// - When `hard_15deg` is true, snaps to the nearest 15° increment.
/// - Otherwise applies gentle magnetic snapping within 4° of 0°/45°/90° axes so drawing
///   clean horizontal/vertical/diagonal connectors feels effortless while still allowing any angle.
pub fn snap_line_end(start: DVec2, end: DVec2, hard_15deg: bool) -> DVec2 {
    let d = end - start;
    let len = d.length();
    if len < 1e-6 {
        return end;
    }
    let angle = d.y.atan2(d.x);
    let snapped = if hard_15deg {
        let step = std::f64::consts::FRAC_PI_6 * 0.5; // 15°
        (angle / step).round() * step
    } else {
        let step = std::f64::consts::FRAC_PI_4; // 45°
        let nearest = (angle / step).round() * step;
        let diff = (angle - nearest).abs();
        if diff < 4.0f64.to_radians() {
            nearest
        } else {
            angle
        }
    };
    let (s, c) = snapped.sin_cos();
    start + DVec2::new(c, s) * len
}

/// Generates clean world-space polyline points for `shape` dragged from `start` to `end`.
pub fn build_shape_points(
    shape: ShapeKind,
    start: DVec2,
    end: DVec2,
    width: f64,
    constrained: bool,
) -> Vec<DVec2> {
    match shape {
        ShapeKind::Line => {
            let b = snap_line_end(start, end, constrained);
            if start.distance(b) < 1e-6 {
                vec![start]
            } else {
                vec![start, b]
            }
        }
        ShapeKind::Arrow => {
            let b = snap_line_end(start, end, constrained);
            let d = b - start;
            let len = d.length();
            if len < 1e-6 {
                return vec![start];
            }
            let dir = d / len;
            let nrm = DVec2::new(-dir.y, dir.x);
            // Crisp proportional chevron arrowhead (scales nicely with stroke width & length).
            let head_len = (width * 5.0).max(len * 0.14).min(len * 0.45);
            let head_w = head_len * 0.55;
            let left = b - dir * head_len + nrm * head_w;
            let right = b - dir * head_len - nrm * head_w;
            vec![start, b, left, b, right]
        }
        ShapeKind::Box => {
            let (min, max) = rect_corners(start, end, constrained);
            vec![
                DVec2::new(min.x, min.y),
                DVec2::new(max.x, min.y),
                DVec2::new(max.x, max.y),
                DVec2::new(min.x, max.y),
                DVec2::new(min.x, min.y),
            ]
        }
        ShapeKind::Diamond => {
            let (min, max) = rect_corners(start, end, constrained);
            let cx = (min.x + max.x) * 0.5;
            let cy = (min.y + max.y) * 0.5;
            vec![
                DVec2::new(cx, min.y),
                DVec2::new(max.x, cy),
                DVec2::new(cx, max.y),
                DVec2::new(min.x, cy),
                DVec2::new(cx, min.y),
            ]
        }
        ShapeKind::Circle => {
            let (min, max) = rect_corners(start, end, constrained);
            let center = (min + max) * 0.5;
            let rx = (max.x - min.x) * 0.5;
            let ry = (max.y - min.y) * 0.5;
            if rx < 1e-6 && ry < 1e-6 {
                return vec![start];
            }
            const SEGMENTS: usize = 64;
            (0..=SEGMENTS)
                .map(|i| {
                    let a = (i as f64 / SEGMENTS as f64) * std::f64::consts::TAU;
                    center + DVec2::new(a.cos() * rx, a.sin() * ry)
                })
                .collect()
        }
    }
}

fn rect_corners(start: DVec2, end: DVec2, square: bool) -> (DVec2, DVec2) {
    let end = if square {
        let d = end - start;
        let side = d.x.abs().max(d.y.abs());
        DVec2::new(
            start.x + side * if d.x >= 0.0 { 1.0 } else { -1.0 },
            start.y + side * if d.y >= 0.0 { 1.0 } else { -1.0 },
        )
    } else {
        end
    };
    (start.min(end), start.max(end))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn box_and_diamond_are_closed_polylines() {
        let bx = build_shape_points(ShapeKind::Box, DVec2::ZERO, DVec2::new(100.0, 60.0), 2.0, false);
        assert_eq!(bx.len(), 5);
        assert_eq!(bx.first(), bx.last());

        let dm = build_shape_points(ShapeKind::Diamond, DVec2::ZERO, DVec2::new(100.0, 60.0), 2.0, false);
        assert_eq!(dm.len(), 5);
        assert_eq!(dm.first(), dm.last());
        assert_eq!(dm[0], DVec2::new(50.0, 0.0));
        assert_eq!(dm[1], DVec2::new(100.0, 30.0));
    }

    #[test]
    fn constrained_circle_has_equal_radii() {
        let pts = build_shape_points(ShapeKind::Circle, DVec2::ZERO, DVec2::new(100.0, 40.0), 2.0, true);
        assert_eq!(pts.len(), 65);
        assert!((pts.first().unwrap().distance(*pts.last().unwrap())) < 1e-9);
        let center = DVec2::new(50.0, 50.0);
        for p in &pts {
            assert!((p.distance(center) - 50.0).abs() < 1e-6);
        }
    }

    #[test]
    fn arrow_has_five_vertices_and_tip_at_end() {
        let pts = build_shape_points(ShapeKind::Arrow, DVec2::ZERO, DVec2::new(100.0, 0.0), 2.0, false);
        assert_eq!(pts.len(), 5);
        assert_eq!(pts[0], DVec2::ZERO);
        assert_eq!(pts[1], DVec2::new(100.0, 0.0));
        assert_eq!(pts[3], DVec2::new(100.0, 0.0));
        assert!(pts[2].x < 100.0 && pts[2].y > 0.0);
        assert!(pts[4].x < 100.0 && pts[4].y < 0.0);
    }

    #[test]
    fn straight_line_snaps_near_horizontal() {
        let end = snap_line_end(DVec2::ZERO, DVec2::new(100.0, 2.0), false);
        assert!(end.y.abs() < 1e-9, "nearly horizontal line should snap to 0 deg: {end:?}");
    }
}
