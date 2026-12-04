//! Ink data model + input smoothing for Etch's monoline strokes.
//!
//! All geometry lives in 64-bit world space. Strokes are uniform width by default;
//! `StrokePoint::pressure` is stored (always `1.0` for now) so an optional pressure
//! toggle can be added later without changing the data model / file format.

use std::time::Instant;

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

    /// True when `self` and `other` overlap (including touching edges).
    #[inline]
    pub fn intersects(self, other: Aabb) -> bool {
        self.min.x <= other.max.x
            && self.max.x >= other.min.x
            && self.min.y <= other.max.y
            && self.max.y >= other.min.y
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
        let mut max_mult = 1.0f64;
        for p in points.iter() {
            bounds.include(p.pos);
            if kind == InkKind::Pen {
                max_mult = max_mult.max((p.pressure as f64).clamp(0.45, 1.40));
            }
        }
        let bounds = bounds.expand(width * 0.5 * max_mult);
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
    /// Per-sample natural ink width multiplier (`1.0` for pure monoline).
    weights: Vec<f32>,
    /// Subtle velocity taper + tightly clamped smoothed pressure hint (`0.86..=1.14`).
    natural_ink: bool,
    smoothed_pressure: f32,
    smoothed_speed_px: f64,
    last_time: Instant,
    /// Cumulative raw sample arc-length (used to gate prefix freezing once start taper settles).
    total_arc_len: f64,
    /// Number of settled raw segments `[0..frozen_raw_end]` already subdivided into `frozen_pts`.
    frozen_raw_end: usize,
    /// Cumulative arc-length along `frozen_pts` (for exact start-taper placement).
    frozen_arc_len: f64,
    /// Cached smoothed + weight-interpolated prefix points (start-taper already applied).
    frozen_pts: Vec<StrokePoint>,
    /// When true (Shift held while drawing), snaps the stroke to a crisp straight line.
    straight: bool,
}

impl StrokeBuilder {
    #[allow(dead_code)]
    pub fn begin(
        start: DVec2,
        kind: InkKind,
        color: [u8; 4],
        width: f64,
        smoothing: f64,
        px_world: f64,
    ) -> Self {
        Self::begin_with_dynamics(start, kind, color, width, smoothing, px_world, false, 0.5)
    }

    pub fn begin_with_dynamics(
        start: DVec2,
        kind: InkKind,
        color: [u8; 4],
        width: f64,
        smoothing: f64,
        px_world: f64,
        natural_ink: bool,
        initial_pressure: f32,
    ) -> Self {
        let natural = natural_ink && kind == InkKind::Pen;
        let p = initial_pressure.clamp(0.0, 1.0);
        let init_w = if natural {
            natural_weight_multiplier(p, 0.0)
        } else {
            1.0
        };
        Self {
            kind,
            color,
            width,
            smoothing: smoothing.clamp(0.0, 1.0),
            px_world: px_world.max(1e-12),
            filtered: start,
            raw_last: start,
            samples: vec![start],
            weights: vec![init_w],
            natural_ink: natural,
            smoothed_pressure: p,
            smoothed_speed_px: 0.0,
            last_time: Instant::now(),
            total_arc_len: 0.0,
            frozen_raw_end: 0,
            frozen_arc_len: 0.0,
            frozen_pts: Vec::new(),
            straight: false,
        }
    }

    pub fn set_straight(&mut self, straight: bool) {
        self.straight = straight;
    }

    #[allow(dead_code)]
    pub fn push(&mut self, raw: DVec2) {
        self.push_with_pressure(raw, 0.5);
    }

    pub fn push_with_pressure(&mut self, raw: DVec2, raw_pressure: f32) {
        self.push_with_pressure_dt(raw, raw_pressure, None);
    }

    /// Appends a raw pointer/pen sample with an optional hardware timestamp delta (`dt_secs`).
    /// Falls back to wall-clock `Instant::now()` when `dt_override` is absent or invalid.
    pub fn push_with_pressure_dt(
        &mut self,
        raw: DVec2,
        raw_pressure: f32,
        dt_override: Option<f64>,
    ) {
        let now = Instant::now();
        let dt = dt_override
            .filter(|&d| d.is_finite() && d > 0.0)
            .unwrap_or_else(|| now.duration_since(self.last_time).as_secs_f64());
        let raw_step_px = raw.distance(self.raw_last) / self.px_world;
        if dt > 0.0004 && dt < 0.2 {
            let inst_speed = raw_step_px / dt;
            self.smoothed_speed_px = self.smoothed_speed_px * 0.72 + inst_speed * 0.28;
        }
        self.last_time = now;

        // Smooth hardware Huion pressure over ~3-4 packets so nib jitter never creates beads.
        let p = raw_pressure.clamp(0.0, 1.0);
        self.smoothed_pressure = self.smoothed_pressure * 0.65 + p * 0.35;

        self.raw_last = raw;
        // smoothing 0 → follow pen exactly; smoothing 1 → heavy (but still responsive) lag.
        let follow = 1.0 - 0.85 * self.smoothing;
        self.filtered += (raw - self.filtered) * follow;
        let min_step = 0.75 * self.px_world;
        if let Some(last) = self.samples.last().copied() {
            let dist = self.filtered.distance(last);
            if dist >= min_step {
                self.total_arc_len += dist;
                self.samples.push(self.filtered);
                let w = if self.natural_ink {
                    natural_weight_multiplier(self.smoothed_pressure, self.smoothed_speed_px)
                } else {
                    1.0
                };
                self.weights.push(w);
                self.advance_frozen_prefix();
            }
        }
    }

    /// Incrementally subdivides settled Catmull-Rom segments into `frozen_pts` once the stroke is
    /// long enough that the start taper (`5 * px_world`) has finalized and at least 4 trailing
    /// samples remain mutable (preserving exact Catmull-Rom tangent continuity).
    fn advance_frozen_prefix(&mut self) {
        if self.total_arc_len < 25.0 * self.px_world || self.samples.len() < 6 {
            return;
        }
        let target_end = self.samples.len() - 4;
        if target_end <= self.frozen_raw_end {
            return;
        }
        let step = 1.5 * self.px_world;
        let start_len = 5.0 * self.px_world;
        let n = self.samples.len();

        if self.frozen_pts.is_empty() {
            let mut w0 = if self.natural_ink { self.weights[0] } else { 1.0 };
            if self.natural_ink {
                w0 = (w0 * 0.85).clamp(0.50, 1.18);
            }
            self.frozen_pts.push(StrokePoint {
                pos: self.samples[0],
                pressure: w0,
            });
            self.frozen_arc_len = 0.0;
        }

        for i in self.frozen_raw_end..target_end {
            let p1 = self.samples[i];
            let p2 = self.samples[i + 1];
            let p0 = if i == 0 { p1 * 2.0 - p2 } else { self.samples[i - 1] };
            let p3 = if i + 2 < n { self.samples[i + 2] } else { p2 * 2.0 - p1 };
            let w1 = self.weights[i];
            let w2 = self.weights[i + 1];
            let seg_len = p1.distance(p2);
            let divisions = ((seg_len / step).ceil() as usize).clamp(1, 24);
            for k in 1..=divisions {
                let u = k as f64 / divisions as f64;
                let pos = if k == divisions {
                    p2
                } else {
                    catmull_rom_centripetal(p0, p1, p2, p3, u)
                };
                if let Some(prev) = self.frozen_pts.last() {
                    self.frozen_arc_len += prev.pos.distance(pos);
                }
                let pressure = if self.natural_ink {
                    let base_w = w1 + (w2 - w1) * u as f32;
                    let mult = if self.frozen_arc_len < start_len {
                        let t = (self.frozen_arc_len / start_len).clamp(0.0, 1.0) as f32;
                        0.85 + 0.15 * t
                    } else {
                        1.0
                    };
                    (base_w * mult).clamp(0.50, 1.18)
                } else {
                    1.0
                };
                self.frozen_pts.push(StrokePoint { pos, pressure });
            }
        }
        self.frozen_raw_end = target_end;
    }

    /// Stabilized samples plus a catch-up tail that lands exactly on the last raw pen position.
    fn samples_with_tail(&self) -> (Vec<DVec2>, Vec<f32>) {
        let mut pts = self.samples.clone();
        let mut wts = self.weights.clone();
        let last = *pts.last().unwrap_or(&self.raw_last);
        let gap = last.distance(self.raw_last);
        if gap > 0.5 * self.px_world {
            pts.push(self.raw_last);
            let tail_w = *wts.last().unwrap_or(&1.0);
            wts.push(tail_w);
        }
        (pts, wts)
    }

    /// Fast O(tail) live preview for in-progress strokes: reuses `frozen_pts` and only subdivides
    /// the bounded trailing window without running full-stroke RDP on every frame.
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

        if self.frozen_raw_end == 0 || self.frozen_pts.is_empty() {
            let (raw_pts, raw_wts) = self.samples_with_tail();
            let pts = smooth_polyline(&raw_pts, self.px_world);
            if !self.natural_ink || pts.len() <= 1 {
                return Stroke::from_positions(0, self.kind, self.color, self.width, &pts);
            }
            let mut stroke_pts = interpolate_weights_by_arclen(&raw_pts, &raw_wts, &pts);
            apply_subtle_end_taper(&mut stroke_pts, self.px_world, self.smoothed_speed_px);
            return Stroke::new(0, self.kind, self.color, self.width, stroke_pts);
        }

        // Build only the mutable trailing slice `[frozen_raw_end - 1 ..]` + catch-up raw tail.
        let tail_base = self.frozen_raw_end - 1;
        let mut tail_pts: Vec<DVec2> = self.samples[tail_base..].to_vec();
        let mut tail_wts: Vec<f32> = self.weights[tail_base..].to_vec();
        let last = *tail_pts.last().unwrap_or(&self.raw_last);
        if last.distance(self.raw_last) > 0.5 * self.px_world {
            tail_pts.push(self.raw_last);
            tail_wts.push(*tail_wts.last().unwrap_or(&1.0));
        }

        let step = 1.5 * self.px_world;
        let mut out = Vec::with_capacity(self.frozen_pts.len() + tail_pts.len() * 4);
        out.extend_from_slice(&self.frozen_pts);

        let tn = tail_pts.len();
        // Segment 0 in `tail_pts` is `frozen_raw_end - 1 .. frozen_raw_end` (already in `frozen_pts`),
        // so start subdividing from `i = 1` (which corresponds to `self.frozen_raw_end`).
        for i in 1..tn - 1 {
            let p1 = tail_pts[i];
            let p2 = tail_pts[i + 1];
            let p0 = tail_pts[i - 1];
            let p3 = if i + 2 < tn {
                tail_pts[i + 2]
            } else {
                p2 * 2.0 - p1
            };
            let w1 = tail_wts[i];
            let w2 = tail_wts[i + 1];
            let seg_len = p1.distance(p2);
            let divisions = ((seg_len / step).ceil() as usize).clamp(1, 24);
            for k in 1..=divisions {
                let u = k as f64 / divisions as f64;
                let pos = if k == divisions {
                    p2
                } else {
                    catmull_rom_centripetal(p0, p1, p2, p3, u)
                };
                let pressure = if self.natural_ink {
                    (w1 + (w2 - w1) * u as f32).clamp(0.50, 1.18)
                } else {
                    1.0
                };
                out.push(StrokePoint { pos, pressure });
            }
        }

        if self.natural_ink && out.len() >= 3 {
            // Apply end taper only over the trailing `end_len` window (walking backwards).
            let flick_t = ((self.smoothed_speed_px - 150.0) / 900.0).clamp(0.0, 1.0);
            let end_len = (7.0 + 6.0 * flick_t) * self.px_world;
            let end_min = (0.76 - 0.16 * flick_t) as f32;
            let mut rem = 0.0f64;
            let last_idx = out.len() - 1;
            out[last_idx].pressure = (out[last_idx].pressure * end_min).clamp(0.50, 1.18);
            for i in (0..last_idx).rev() {
                rem += out[i].pos.distance(out[i + 1].pos);
                if rem >= end_len {
                    break;
                }
                let t = (rem / end_len).clamp(0.0, 1.0) as f32;
                let mult = end_min + (1.0 - end_min) * t;
                out[i].pressure = (out[i].pressure * mult).clamp(0.50, 1.18);
            }
        }

        Stroke::new(0, self.kind, self.color, self.width, out)
    }

    /// Runs full Catmull-Rom + RDP simplification once on pen-up for compact committed geometry.
    pub fn finish(self, id: u64) -> Stroke {
        if self.straight {
            let mut stroke = self.preview();
            stroke.id = id;
            return stroke;
        }
        let (raw_pts, raw_wts) = self.samples_with_tail();
        let pts = smooth_polyline(&raw_pts, self.px_world);
        if !self.natural_ink || pts.len() <= 1 {
            return Stroke::from_positions(id, self.kind, self.color, self.width, &pts);
        }
        let mut stroke_pts = interpolate_weights_by_arclen(&raw_pts, &raw_wts, &pts);
        apply_subtle_end_taper(&mut stroke_pts, self.px_world, self.smoothed_speed_px);
        Stroke::new(id, self.kind, self.color, self.width, stroke_pts)
    }
}

/// Computes the subtle Natural Ink width multiplier from smoothed pressure (`0..=1`) and
/// screen-space writing speed (`px/sec`).
/// - Pressure is tightly clamped to `0.86..=1.14` (centered around normal writing pressure `0.5`)
///   so light strokes never disappear and heavy strokes never blob.
/// - Speed gently narrows fast flicks from `1.04×` (slow) down to `0.78×` (fast flick).
pub fn natural_weight_multiplier(pressure: f32, speed_px_s: f64) -> f32 {
    let p = pressure.clamp(0.0, 1.0);
    // Gentle S-curve centered at 0.5 -> [0.86, 1.14]
    let p_smooth = p * p * (3.0 - 2.0 * p);
    let press_mult = 0.86 + 0.28 * p_smooth;

    // Velocity taper: smoothstep over [120, 1400] px/s -> [1.04, 0.78]
    let v_t = ((speed_px_s - 120.0) / 1280.0).clamp(0.0, 1.0);
    let v_smooth = (v_t * v_t * (3.0 - 2.0 * v_t)) as f32;
    let vel_mult = 1.04 - 0.26 * v_smooth;

    (press_mult * vel_mult).clamp(0.70, 1.18)
}

fn cumulative_lengths(pts: &[DVec2]) -> Vec<f64> {
    let mut cum = Vec::with_capacity(pts.len());
    let mut total = 0.0;
    cum.push(0.0);
    for w in pts.windows(2) {
        total += w[0].distance(w[1]);
        cum.push(total);
    }
    cum
}

fn interpolate_weights_by_arclen(
    src_pts: &[DVec2],
    src_wts: &[f32],
    dst_pts: &[DVec2],
) -> Vec<StrokePoint> {
    if src_pts.is_empty() || src_wts.is_empty() {
        return dst_pts
            .iter()
            .map(|&pos| StrokePoint { pos, pressure: 1.0 })
            .collect();
    }
    let src_cum = cumulative_lengths(src_pts);
    let src_total = *src_cum.last().unwrap_or(&0.0);
    let dst_cum = cumulative_lengths(dst_pts);
    let dst_total = *dst_cum.last().unwrap_or(&0.0);

    if src_total < 1e-9 || dst_total < 1e-9 {
        let w = src_wts[0];
        return dst_pts
            .iter()
            .map(|&pos| StrokePoint { pos, pressure: w })
            .collect();
    }

    let mut j = 0usize;
    let mut out = Vec::with_capacity(dst_pts.len());
    for (i, &pos) in dst_pts.iter().enumerate() {
        let target_s = (dst_cum[i] / dst_total) * src_total;
        while j + 1 < src_cum.len() && src_cum[j + 1] < target_s {
            j += 1;
        }
        let w = if j + 1 < src_wts.len() {
            let span = (src_cum[j + 1] - src_cum[j]).max(1e-9);
            let frac = ((target_s - src_cum[j]) / span).clamp(0.0, 1.0) as f32;
            src_wts[j] + (src_wts[j + 1] - src_wts[j]) * frac
        } else {
            *src_wts.last().unwrap_or(&1.0)
        };
        out.push(StrokePoint { pos, pressure: w });
    }
    out
}

/// Applies a crisp, subtle fountain-pen taper at the very start (~5px) and flicked tail (~10px)
/// of a stroke so handwritten letters and arrows finish organically.
fn apply_subtle_end_taper(pts: &mut [StrokePoint], px_world: f64, exit_speed_px: f64) {
    if pts.len() < 3 {
        return;
    }
    let positions: Vec<DVec2> = pts.iter().map(|p| p.pos).collect();
    let cum = cumulative_lengths(&positions);
    let total = *cum.last().unwrap_or(&0.0);
    if total < 4.0 * px_world {
        return;
    }

    let start_len = (5.0 * px_world).min(total * 0.25);
    // Faster exit flicks get a slightly sharper, longer tail; slow deliberate strokes stay fuller.
    let flick_t = ((exit_speed_px - 150.0) / 900.0).clamp(0.0, 1.0);
    let end_len = ((7.0 + 6.0 * flick_t) * px_world).min(total * 0.35);
    let end_min = (0.76 - 0.16 * flick_t) as f32; // 0.76 (slow) down to 0.60 (fast flick)

    for (i, pt) in pts.iter_mut().enumerate() {
        let s = cum[i];
        let mut mult = 1.0f32;
        if s < start_len {
            let t = (s / start_len).clamp(0.0, 1.0) as f32;
            mult *= 0.85 + 0.15 * t;
        }
        let rem = total - s;
        if rem < end_len {
            let t = (rem / end_len).clamp(0.0, 1.0) as f32;
            mult *= end_min + (1.0 - end_min) * t;
        }
        pt.pressure = (pt.pressure * mult).clamp(0.50, 1.18);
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

    #[test]
    fn natural_weight_is_tightly_clamped_and_tapers_with_speed() {
        let light_slow = natural_weight_multiplier(0.0, 0.0);
        let mid_slow = natural_weight_multiplier(0.5, 0.0);
        let heavy_slow = natural_weight_multiplier(1.0, 0.0);
        let mid_fast = natural_weight_multiplier(0.5, 2000.0);

        assert!(light_slow >= 0.70 && heavy_slow <= 1.18);
        assert!(heavy_slow > mid_slow && mid_slow > light_slow);
        assert!(mid_fast < mid_slow, "fast strokes should gently narrow");
    }

    #[test]
    fn natural_ink_tapers_ends_and_highlighters_stay_uniform() {
        let mut pen = StrokeBuilder::begin_with_dynamics(
            DVec2::ZERO,
            InkKind::Pen,
            [255; 4],
            2.5,
            0.25,
            1.0,
            true,
            0.5,
        );
        for i in 1..=40 {
            pen.push_with_pressure(DVec2::new(i as f64 * 4.0, (i as f64 * 0.2).sin() * 6.0), 0.6);
        }
        let s = pen.finish(10);
        let mid = s.points[s.points.len() / 2].pressure;
        let tail = s.points.last().unwrap().pressure;
        assert!(tail < mid, "expected tapered tail ({tail}) < mid ({mid})");

        let mut hl = StrokeBuilder::begin_with_dynamics(
            DVec2::ZERO,
            InkKind::Highlighter,
            [255; 4],
            32.0,
            0.35,
            1.0,
            true,
            0.2,
        );
        for i in 1..=20 {
            hl.push_with_pressure(DVec2::new(i as f64 * 5.0, 0.0), 0.9);
        }
        let hs = hl.finish(11);
        assert!(hs.points.iter().all(|p| p.pressure == 1.0));
    }
}
