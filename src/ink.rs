//! Ink data model + input smoothing for Etch's monoline strokes.
//!
//! All geometry lives in 64-bit world space. Strokes are uniform width by default;
//! `StrokePoint::pressure` is stored (always `1.0` for now) so an optional pressure
//! toggle can be added later without changing the data model / file format.

use glam::DVec2;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum InkKind {
    Pen,
    Highlighter,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StrokePoint {
    pub pos: DVec2,
    pub pressure: f32,
}

/// Axis-aligned bounding box in world space.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Aabb {
    pub min: DVec2,
    pub max: DVec2,
}

impl Aabb {
    pub const EMPTY: Self = Self {
        min: DVec2::splat(f64::INFINITY),
        max: DVec2::splat(f64::NEG_INFINITY),
    };

    pub fn from_corners(a: DVec2, b: DVec2) -> Self {
        Self {
            min: a.min(b),
            max: a.max(b),
        }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.min.x > self.max.x || self.min.y > self.max.y
    }

    #[inline]
    pub fn include(&mut self, p: DVec2) {
        self.min = self.min.min(p);
        self.max = self.max.max(p);
    }

    pub fn expand(self, r: f64) -> Self {
        Self {
            min: self.min - DVec2::splat(r),
            max: self.max + DVec2::splat(r),
        }
    }

    /// True when `other` lies completely inside `self`.
    pub fn contains(&self, other: &Aabb) -> bool {
        other.min.x >= self.min.x
            && other.min.y >= self.min.y
            && other.max.x <= self.max.x
            && other.max.y <= self.max.y
    }
}

#[derive(Debug, Clone)]
pub struct Stroke {
    pub id: u64,
    pub kind: InkKind,
    /// Straight (non-premultiplied) RGBA8 color.
    pub color: [u8; 4],
    /// Full stroke width in world units.
    pub width: f64,
    pub points: std::sync::Arc<[StrokePoint]>,
    /// World-space bounds including the stroke radius.
    pub bounds: Aabb,
}

impl Stroke {
    pub fn new(
        id: u64,
        kind: InkKind,
        color: [u8; 4],
        width: f64,
        points: impl Into<std::sync::Arc<[StrokePoint]>>,
    ) -> Self {
        let points = points.into();
        let mut bounds = Aabb::EMPTY;
        for p in points.iter() {
            bounds.include(p.pos);
        }
        let bounds = bounds.expand(width * 0.5);
        Self {
            id,
            kind,
            color,
            width,
            points,
            bounds,
        }
    }

    pub fn from_positions(
        id: u64,
        kind: InkKind,
        color: [u8; 4],
        width: f64,
        positions: &[DVec2],
    ) -> Self {
        let points: Vec<StrokePoint> = positions
            .iter()
            .map(|&pos| StrokePoint { pos, pressure: 1.0 })
            .collect();
        Self::new(id, kind, color, width, points)
    }
}

/// Live stroke capture with adjustable stabilization.
///
/// Pipeline: raw pen samples → exponential stabilizer (strength = `smoothing`) →
/// distance-decimated samples → centripetal Catmull-Rom subdivision → RDP simplification.
/// The preview and the committed stroke use the exact same pipeline, so ink never
/// "jumps" when the pen lifts.
#[derive(Debug, Clone)]
pub struct StrokeBuilder {
    pub kind: InkKind,
    pub color: [u8; 4],
    pub width: f64,
    smoothing: f64,
    /// World units per physical screen pixel at the moment the stroke began.
    px_world: f64,
    filtered: DVec2,
    raw_last: DVec2,
    samples: Vec<DVec2>,
    /// When true (Shift held while drawing), snaps the stroke to a crisp straight line.
    straight: bool,
}

impl StrokeBuilder {
    pub fn begin(
        start: DVec2,
        kind: InkKind,
        color: [u8; 4],
        width: f64,
        smoothing: f64,
        px_world: f64,
    ) -> Self {
        Self {
            kind,
            color,
            width,
            smoothing: smoothing.clamp(0.0, 1.0),
            px_world: px_world.max(1e-12),
            filtered: start,
            raw_last: start,
            samples: vec![start],
            straight: false,
        }
    }

    pub fn set_straight(&mut self, straight: bool) {
        self.straight = straight;
    }

    pub fn push(&mut self, raw: DVec2) {
        self.raw_last = raw;
        // smoothing 0 → follow pen exactly; smoothing 1 → heavy (but still responsive) lag.
        let follow = 1.0 - 0.85 * self.smoothing;
        self.filtered += (raw - self.filtered) * follow;
        let min_step = 0.75 * self.px_world;
        if let Some(last) = self.samples.last()
            && self.filtered.distance(*last) >= min_step
        {
            self.samples.push(self.filtered);
        }
    }

    /// Stabilized samples plus a catch-up tail that lands exactly on the last raw pen position.
    fn samples_with_tail(&self) -> Vec<DVec2> {
        let mut pts = self.samples.clone();
        let last = *pts.last().unwrap_or(&self.raw_last);
        let gap = last.distance(self.raw_last);
        if gap > 0.5 * self.px_world {
            pts.push(self.raw_last);
        }
        pts
    }

    pub fn preview(&self) -> Stroke {
        if self.straight {
            let start = self.samples[0];
            let end = crate::shapes::snap_line_end(start, self.raw_last, false);
            let pts = if start.distance(end) < 1e-6 {
                vec![start]
            } else {
                vec![start, end]
            };
            return Stroke::from_positions(0, self.kind, self.color, self.width, &pts);
        }
        let pts = smooth_polyline(&self.samples_with_tail(), self.px_world);
        Stroke::from_positions(0, self.kind, self.color, self.width, &pts)
    }

    pub fn finish(self, id: u64) -> Stroke {
        let mut stroke = self.preview();
        stroke.id = id;
        stroke
    }
}

/// Centripetal Catmull-Rom subdivision (no overshoot / cusps on uneven sampling)
/// followed by Ramer–Douglas–Peucker simplification at a sub-pixel tolerance.
pub fn smooth_polyline(pts: &[DVec2], px_world: f64) -> Vec<DVec2> {
    if pts.len() <= 2 {
        return pts.to_vec();
    }

    let step = 1.5 * px_world;
    let mut out = Vec::with_capacity(pts.len() * 3);
    out.push(pts[0]);

    let n = pts.len();
    for i in 0..n - 1 {
        let p1 = pts[i];
        let p2 = pts[i + 1];
        let p0 = if i == 0 { p1 * 2.0 - p2 } else { pts[i - 1] };
        let p3 = if i + 2 < n { pts[i + 2] } else { p2 * 2.0 - p1 };

        let seg_len = p1.distance(p2);
        let divisions = ((seg_len / step).ceil() as usize).clamp(1, 24);
        for k in 1..=divisions {
            let u = k as f64 / divisions as f64;
            out.push(if k == divisions {
                p2
            } else {
                catmull_rom_centripetal(p0, p1, p2, p3, u)
            });
        }
    }

    rdp_simplify(&out, 0.12 * px_world)
}

fn catmull_rom_centripetal(p0: DVec2, p1: DVec2, p2: DVec2, p3: DVec2, u: f64) -> DVec2 {
    fn knot(a: DVec2, b: DVec2) -> f64 {
        a.distance(b).sqrt().max(1e-9)
    }
    let t0 = 0.0;
    let t1 = t0 + knot(p0, p1);
    let t2 = t1 + knot(p1, p2);
    let t3 = t2 + knot(p2, p3);
    let t = t1 + (t2 - t1) * u;

    let a1 = p0 * ((t1 - t) / (t1 - t0)) + p1 * ((t - t0) / (t1 - t0));
    let a2 = p1 * ((t2 - t) / (t2 - t1)) + p2 * ((t - t1) / (t2 - t1));
    let a3 = p2 * ((t3 - t) / (t3 - t2)) + p3 * ((t - t2) / (t3 - t2));
    let b1 = a1 * ((t2 - t) / (t2 - t0)) + a2 * ((t - t0) / (t2 - t0));
    let b2 = a2 * ((t3 - t) / (t3 - t1)) + a3 * ((t - t1) / (t3 - t1));
    b1 * ((t2 - t) / (t2 - t1)) + b2 * ((t - t1) / (t2 - t1))
}

/// Iterative Ramer–Douglas–Peucker. Always keeps first and last points.
pub fn rdp_simplify(pts: &[DVec2], eps: f64) -> Vec<DVec2> {
    if pts.len() <= 2 {
        return pts.to_vec();
    }
    let mut keep = vec![false; pts.len()];
    keep[0] = true;
    keep[pts.len() - 1] = true;
    let mut stack = vec![(0usize, pts.len() - 1)];

    while let Some((a, b)) = stack.pop() {
        if b <= a + 1 {
            continue;
        }
        let (pa, pb) = (pts[a], pts[b]);
        let mut max_d = 0.0;
        let mut max_i = a;
        for (i, &p) in pts.iter().enumerate().take(b).skip(a + 1) {
            let d = point_segment_distance(p, pa, pb);
            if d > max_d {
                max_d = d;
                max_i = i;
            }
        }
        if max_d > eps {
            keep[max_i] = true;
            stack.push((a, max_i));
            stack.push((max_i, b));
        }
    }

    pts.iter()
        .zip(keep)
        .filter_map(|(&p, k)| k.then_some(p))
        .collect()
}

pub fn point_segment_distance(p: DVec2, a: DVec2, b: DVec2) -> f64 {
    let ab = b - a;
    let len2 = ab.length_squared();
    if len2 <= f64::EPSILON {
        return p.distance(a);
    }
    let t = ((p - a).dot(ab) / len2).clamp(0.0, 1.0);
    p.distance(a + ab * t)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn smoothing_preserves_endpoints() {
        let pts: Vec<DVec2> = (0..40)
            .map(|i| {
                let t = i as f64 * 0.2;
                DVec2::new(t * 30.0, (t * 1.7).sin() * 25.0)
            })
            .collect();
        let out = smooth_polyline(&pts, 1.0);
        assert_eq!(out.first(), pts.first());
        assert_eq!(out.last(), pts.last());
    }

    #[test]
    fn straight_line_collapses_to_two_points() {
        let pts: Vec<DVec2> = (0..100).map(|i| DVec2::new(i as f64, 2.0 * i as f64)).collect();
        let out = smooth_polyline(&pts, 1.0);
        assert_eq!(out.len(), 2, "collinear samples should simplify away: {out:?}");
    }

    #[test]
    fn smoothed_curve_stays_close_to_input() {
        let pts: Vec<DVec2> = (0..60)
            .map(|i| {
                let a = i as f64 / 60.0 * std::f64::consts::TAU;
                DVec2::new(a.cos(), a.sin()) * 100.0
            })
            .collect();
        let out = smooth_polyline(&pts, 1.0);
        for p in &out {
            assert!((p.length() - 100.0).abs() < 0.5, "drifted off circle: {p:?}");
        }
    }

    #[test]
    fn builder_tap_produces_dot_and_bounds_include_radius() {
        let b = StrokeBuilder::begin(DVec2::new(10.0, 20.0), InkKind::Pen, [255; 4], 4.0, 0.4, 1.0);
        let s = b.finish(7);
        assert_eq!(s.id, 7);
        assert_eq!(s.points.len(), 1);
        assert_eq!(s.bounds.min, DVec2::new(8.0, 18.0));
        assert_eq!(s.bounds.max, DVec2::new(12.0, 22.0));
    }

    #[test]
    fn builder_lands_exactly_on_last_pen_position() {
        let mut b = StrokeBuilder::begin(DVec2::ZERO, InkKind::Pen, [255; 4], 2.0, 0.9, 1.0);
        for i in 1..=50 {
            b.push(DVec2::new(i as f64 * 3.0, 0.0));
        }
        let s = b.finish(1);
        assert_eq!(s.points.last().unwrap().pos, DVec2::new(150.0, 0.0));
        assert!(s.points.iter().all(|p| p.pressure == 1.0));
    }
}
