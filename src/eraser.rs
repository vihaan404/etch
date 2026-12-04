//! Stroke Eraser (whole stroke delete) and Slice Eraser (clean segment splitting).
//!
//! Both modes run interactively during a pointer drag (using `rstar` spatial queries)
//! and commit all edits from one drag as a single atomic undoable document operation.

use std::collections::{HashMap, HashSet};

use glam::DVec2;

use crate::document::Document;
use crate::ink::{Aabb, Stroke, StrokePoint, point_segment_distance};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EraserMode {
    /// Deletes any whole stroke touched by the eraser path.
    Stroke,
    /// Cuts/splits stroke geometry cleanly where the eraser passes through.
    Slice,
}

/// Active interactive eraser drag.
pub struct EraserSession {
    pub mode: EraserMode,
    pub radius: f64,
    prev_world: DVec2,
    /// Original document stroke IDs hidden from normal rendering because they have been
    /// erased or sliced during this drag.
    pub hidden_ids: HashSet<u64>,
    /// For `EraserMode::Slice`: original stroke ID → `(aggregate expanded AABB, surviving fragments)`.
    sliced: HashMap<u64, (Aabb, Vec<Stroke>)>,
    /// Flattened live preview of all surviving fragments (rendered in place of `hidden_ids`).
    pub preview: Vec<Stroke>,
    preview_dirty: bool,
    /// Recent world-space points along the active eraser swipe (for subtle visual trail).
    pub trail: Vec<DVec2>,
    candidates: Vec<u64>,
}

fn aggregate_fragment_bounds(fragments: &[Stroke]) -> Aabb {
    let mut agg = Aabb::EMPTY;
    for frag in fragments {
        let b = frag.bounds.expand(frag.width * 0.5);
        if !b.is_empty() {
            agg.include(b.min);
            agg.include(b.max);
        }
    }
    agg
}

const MAX_TRAIL_POINTS: usize = 20;

impl EraserSession {
    pub fn begin(mode: EraserMode, radius: f64, start_world: DVec2, doc: &Document) -> Self {
        let mut session = Self {
            mode,
            radius: radius.max(1e-3),
            prev_world: start_world,
            hidden_ids: HashSet::new(),
            sliced: HashMap::new(),
            preview: Vec::new(),
            preview_dirty: false,
            trail: vec![start_world],
            candidates: Vec::new(),
        };
        session.step(start_world, doc);
        session
    }

    /// Advances the eraser from its previous position to `curr_world`, updating `hidden_ids`
    /// and `preview` in real time.
    pub fn step(&mut self, curr_world: DVec2, doc: &Document) {
        let e0 = self.prev_world;
        let e1 = curr_world;
        self.prev_world = curr_world;

        if self
            .trail
            .last()
            .is_none_or(|last| last.distance(curr_world) >= self.radius * 0.12)
        {
            self.trail.push(curr_world);
            if self.trail.len() > MAX_TRAIL_POINTS {
                let overflow = self.trail.len() - MAX_TRAIL_POINTS;
                self.trail.drain(0..overflow);
            }
        }

        let query = Aabb::from_corners(e0, e1).expand(self.radius);
        doc.query_visible(query, &mut self.candidates);

        match self.mode {
            EraserMode::Stroke => {
                for &id in &self.candidates {
                    if self.hidden_ids.contains(&id) {
                        continue;
                    }
                    if let Some(stroke) = doc.stroke(id)
                        && stroke_hits_capsule(stroke, e0, e1, self.radius)
                    {
                        self.hidden_ids.insert(id);
                    }
                }
            }
            EraserMode::Slice => {
                let mut changed = false;

                // 1. Slice any already-tracked fragments whose aggregate bounds intersect the sweep.
                for (agg_bounds, fragments) in self.sliced.values_mut() {
                    if fragments.is_empty() || !agg_bounds.intersects(query) {
                        continue;
                    }
                    let mut next: Option<Vec<Stroke>> = None;
                    for (idx, frag) in fragments.iter().enumerate() {
                        if frag.bounds.expand(frag.width * 0.5).intersects(query)
                            && let Some(cut) = slice_stroke(frag, e0, e1, self.radius)
                        {
                            let out = next.get_or_insert_with(|| {
                                let mut v = Vec::with_capacity(fragments.len() + 1);
                                v.extend(fragments[..idx].iter().cloned());
                                v
                            });
                            out.extend(cut);
                        } else if let Some(out) = next.as_mut() {
                            out.push(frag.clone());
                        }
                    }
                    if let Some(updated) = next {
                        *agg_bounds = aggregate_fragment_bounds(&updated);
                        *fragments = updated;
                        changed = true;
                    }
                }

                // 2. Check newly hit original strokes from the document R-tree.
                for &id in &self.candidates {
                    if self.hidden_ids.contains(&id) {
                        continue;
                    }
                    if let Some(stroke) = doc.stroke(id)
                        && let Some(cut) = slice_stroke(stroke, e0, e1, self.radius)
                    {
                        self.hidden_ids.insert(id);
                        let agg = aggregate_fragment_bounds(&cut);
                        self.sliced.insert(id, (agg, cut));
                        changed = true;
                    }
                }

                if changed {
                    self.preview_dirty = true;
                }
            }
        }
    }

    /// Materializes the flattened slice preview at most once per rendered frame.
    pub fn ensure_preview(&mut self) {
        if !self.preview_dirty {
            return;
        }
        self.preview_dirty = false;
        self.preview.clear();
        let mut keys: Vec<u64> = self.sliced.keys().copied().collect();
        keys.sort_unstable();
        for id in keys {
            if let Some((_, frags)) = self.sliced.get(&id) {
                self.preview.extend(frags.iter().cloned());
            }
        }
    }

    /// Commits all erasures / slices from this drag as a single atomic undoable step.
    /// Returns `true` if any stroke was modified or removed.
    pub fn commit(self, doc: &mut Document) -> bool {
        if self.hidden_ids.is_empty() {
            return false;
        }
        let mut removed: Vec<u64> = self.hidden_ids.into_iter().collect();
        removed.sort_unstable();

        match self.mode {
            EraserMode::Stroke => {
                doc.commit_remove(removed);
            }
            EraserMode::Slice => {
                let mut fragments = Vec::new();
                let mut inherited_groups = Vec::new();
                for id in &removed {
                    let parent_chain = doc.element_groups(*id).to_vec();
                    if let Some((_, frags)) = self.sliced.get(id) {
                        for f in frags {
                            let new_id = doc.alloc_id();
                            if !parent_chain.is_empty() {
                                inherited_groups.push((new_id, parent_chain.clone()));
                            }
                            fragments.push(Stroke::new(
                                new_id,
                                f.kind,
                                f.color,
                                f.width,
                                f.points.clone(),
                            ));
                        }
                    }
                }
                doc.commit_replace_with_groups(removed, fragments, inherited_groups);
            }
        }
        true
    }
}

/// True if any point or segment of `stroke` comes within `radius + stroke.width * 0.5`
/// of the eraser segment `e0..e1`.
pub fn stroke_hits_capsule(stroke: &Stroke, e0: DVec2, e1: DVec2, radius: f64) -> bool {
    let r = radius + stroke.width * 0.5;
    match stroke.points.as_ref() {
        [] => false,
        [only] => point_segment_distance(only.pos, e0, e1) <= r,
        pts => pts
            .windows(2)
            .any(|w| segment_capsule_intersection(w[0].pos, w[1].pos, e0, e1, r).is_some()),
    }
}

/// Slices `stroke` with the eraser capsule `(e0..e1, radius)`.
/// Returns `None` if the stroke was completely untouched, or `Some(fragments)` (possibly empty)
/// if any part of the stroke was erased.
pub fn slice_stroke(stroke: &Stroke, e0: DVec2, e1: DVec2, radius: f64) -> Option<Vec<Stroke>> {
    // Use at least half the stroke width for thick highlighters/brushes so slicing feels effortless
    // whenever the eraser ring touches the ink, while keeping thin pen cuts tightly matched to the
    // visible eraser ring.
    let eff_r = radius.max(stroke.width * 0.5);

    match stroke.points.as_ref() {
        [] => None,
        [only] => {
            if point_segment_distance(only.pos, e0, e1) <= radius + stroke.width * 0.5 {
                Some(Vec::new())
            } else {
                None
            }
        }
        pts => {
            // Fast zero-allocation miss scan: most spatial candidates don't intersect the capsule.
            let Some((first_hit, first_interval)) = pts.windows(2).enumerate().find_map(|(i, seg)| {
                segment_capsule_intersection(seg[0].pos, seg[1].pos, e0, e1, eff_r)
                    .map(|interval| (i, interval))
            }) else {
                return None;
            };

            let mut pieces: Vec<Vec<StrokePoint>> = Vec::new();
            let mut current: Vec<StrokePoint> = if first_hit > 0 {
                pts[..=first_hit].to_vec()
            } else {
                Vec::new()
            };

            for (i, seg) in pts.windows(2).enumerate().skip(first_hit) {
                let p0 = seg[0];
                let p1 = seg[1];
                let interval = if i == first_hit {
                    Some(first_interval)
                } else {
                    segment_capsule_intersection(p0.pos, p1.pos, e0, e1, eff_r)
                };
                let Some((t0, t1)) = interval else {
                    // Segment completely outside eraser.
                    if current.is_empty() {
                        current.push(p0);
                    }
                    current.push(p1);
                    continue;
                };

                let eps = 1e-6;

                // Surviving prefix [0, t0]
                if t0 > eps {
                    if current.is_empty() {
                        current.push(p0);
                    }
                    let enter_pt = lerp_point(p0, p1, t0);
                    if current
                        .last()
                        .is_none_or(|last| last.pos.distance(enter_pt.pos) > 1e-4)
                    {
                        current.push(enter_pt);
                    }
                }
                if !current.is_empty() {
                    pieces.push(std::mem::take(&mut current));
                }

                // Surviving suffix [t1, 1]
                if t1 < 1.0 - eps {
                    let exit_pt = lerp_point(p0, p1, t1);
                    current.push(exit_pt);
                    if exit_pt.pos.distance(p1.pos) > 1e-4 {
                        current.push(p1);
                    }
                }
            }

            if !current.is_empty() {
                pieces.push(current);
            }

            // Drop degenerate sub-fragments that are tiny leftover dust.
            let min_frag_len = (stroke.width * 0.25).min(0.5);
            let fragments = pieces
                .into_iter()
                .filter(|p| polyline_length(p) >= min_frag_len)
                .map(|p| Stroke::new(0, stroke.kind, stroke.color, stroke.width, p))
                .collect();
            Some(fragments)
        }
    }
}

fn lerp_point(a: StrokePoint, b: StrokePoint, t: f64) -> StrokePoint {
    StrokePoint {
        pos: a.pos.lerp(b.pos, t),
        pressure: a.pressure + (b.pressure - a.pressure) * t as f32,
    }
}

fn polyline_length(pts: &[StrokePoint]) -> f64 {
    pts.windows(2)
        .map(|w| w[0].pos.distance(w[1].pos))
        .sum()
}

/// Computes the exact parameter interval `[t0, t1] ⊆ [0, 1]` where the segment `p0..p1`
/// lies inside the capsule (Minkowski sum of segment `e0..e1` and disk of radius `r`).
pub fn segment_capsule_intersection(
    p0: DVec2,
    p1: DVec2,
    e0: DVec2,
    e1: DVec2,
    r: f64,
) -> Option<(f64, f64)> {
    let mut best: Option<(f64, f64)> = None;
    let mut merge = |iv: Option<(f64, f64)>| {
        if let Some((a, b)) = iv {
            best = Some(match best {
                Some((ba, bb)) => (ba.min(a), bb.max(b)),
                None => (a, b),
            });
        }
    };

    merge(segment_disk_intersection(p0, p1, e0, r));
    if e0.distance_squared(e1) > 1e-18 {
        merge(segment_disk_intersection(p0, p1, e1, r));
        merge(segment_slab_intersection(p0, p1, e0, e1, r));
    }

    best
}

fn segment_disk_intersection(p0: DVec2, p1: DVec2, center: DVec2, r: f64) -> Option<(f64, f64)> {
    let d = p1 - p0;
    let m = p0 - center;
    let a = d.length_squared();
    let c = m.length_squared() - r * r;
    if a <= 1e-18 {
        return (c <= 0.0).then_some((0.0, 1.0));
    }
    let b = 2.0 * m.dot(d);
    let disc = b * b - 4.0 * a * c;
    if disc < 0.0 {
        return None;
    }
    let sq = disc.sqrt();
    let inv = 0.5 / a;
    let t0 = (-b - sq) * inv;
    let t1 = (-b + sq) * inv;
    if t1 < 0.0 || t0 > 1.0 {
        return None;
    }
    Some((t0.clamp(0.0, 1.0), t1.clamp(0.0, 1.0)))
}

fn segment_slab_intersection(
    p0: DVec2,
    p1: DVec2,
    e0: DVec2,
    e1: DVec2,
    r: f64,
) -> Option<(f64, f64)> {
    let axis = e1 - e0;
    let len = axis.length();
    if len <= 1e-12 {
        return None;
    }
    let u = axis / len;
    let n = DVec2::new(-u.y, u.x);

    let m = p0 - e0;
    let d = p1 - p0;

    let mut t0 = 0.0;
    let mut t1 = 1.0;

    // 0 <= (m + t*d) · u <= len
    clip_1d(&mut t0, &mut t1, m.dot(u), d.dot(u), 0.0, len)?;
    // -r <= (m + t*d) · n <= r
    clip_1d(&mut t0, &mut t1, m.dot(n), d.dot(n), -r, r)?;

    Some((t0, t1))
}

/// Clips `[t0, t1]` to the interval where `lo <= origin + t * slope <= hi`.
fn clip_1d(t0: &mut f64, t1: &mut f64, origin: f64, slope: f64, lo: f64, hi: f64) -> Option<()> {
    if slope.abs() <= 1e-15 {
        return (origin >= lo && origin <= hi).then_some(());
    }
    let a = (lo - origin) / slope;
    let b = (hi - origin) / slope;
    let (enter, exit) = if a <= b { (a, b) } else { (b, a) };
    *t0 = t0.max(enter);
    *t1 = t1.min(exit);
    (*t0 <= *t1).then_some(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ink::InkKind;

    #[test]
    fn capsule_intersection_cuts_middle_of_line() {
        let iv = segment_capsule_intersection(
            DVec2::new(0.0, 0.0),
            DVec2::new(100.0, 0.0),
            DVec2::new(50.0, -20.0),
            DVec2::new(50.0, 20.0),
            10.0,
        )
        .expect("should intersect");
        assert!((iv.0 - 0.4).abs() < 1e-6, "got {:?}", iv);
        assert!((iv.1 - 0.6).abs() < 1e-6, "got {:?}", iv);
    }

    #[test]
    fn slice_stroke_splits_into_two_clean_halves() {
        let stroke = Stroke::from_positions(
            1,
            InkKind::Pen,
            [255; 4],
            2.0,
            &[DVec2::new(0.0, 0.0), DVec2::new(100.0, 0.0)],
        );
        let frags = slice_stroke(
            &stroke,
            DVec2::new(50.0, -20.0),
            DVec2::new(50.0, 20.0),
            10.0,
        )
        .expect("stroke should be sliced");
        assert_eq!(frags.len(), 2);
        assert!((frags[0].points.first().unwrap().pos - DVec2::new(0.0, 0.0)).length() < 1e-6);
        assert!((frags[0].points.last().unwrap().pos - DVec2::new(40.0, 0.0)).length() < 1e-6);
        assert!((frags[1].points.first().unwrap().pos - DVec2::new(60.0, 0.0)).length() < 1e-6);
        assert!((frags[1].points.last().unwrap().pos - DVec2::new(100.0, 0.0)).length() < 1e-6);
    }

    #[test]
    fn stroke_and_slice_eraser_sessions_are_atomic_undoable() {
        let mut doc = Document::new();
        let id = doc.alloc_id();
        doc.commit_add(vec![Stroke::from_positions(
            id,
            InkKind::Pen,
            [255; 4],
            2.0,
            &[DVec2::new(0.0, 0.0), DVec2::new(100.0, 0.0)],
        )]);

        // Slice across the middle → 2 strokes in 1 undo step.
        let mut slice = EraserSession::begin(EraserMode::Slice, 10.0, DVec2::new(50.0, -20.0), &doc);
        slice.step(DVec2::new(50.0, 20.0), &doc);
        slice.ensure_preview();
        assert_eq!(slice.preview.len(), 2);
        assert!(slice.commit(&mut doc));
        assert_eq!(doc.len(), 2);
        assert!(doc.stroke(id).is_none());

        // Single undo restores the original intact stroke.
        assert!(doc.undo());
        assert_eq!(doc.len(), 1);
        assert!(doc.stroke(id).is_some());

        // Stroke eraser deletes the whole stroke in 1 undo step.
        let mut erase = EraserSession::begin(EraserMode::Stroke, 8.0, DVec2::new(50.0, -15.0), &doc);
        erase.step(DVec2::new(50.0, 15.0), &doc);
        assert!(erase.commit(&mut doc));
        assert_eq!(doc.len(), 0);

        assert!(doc.undo());
        assert_eq!(doc.len(), 1);
    }

    #[test]
    fn slice_eraser_preserves_group_membership_and_undoes_cleanly() {
        let mut doc = Document::new();
        let a = doc.alloc_id();
        let b = doc.alloc_id();
        doc.commit_add(vec![
            Stroke::from_positions(a, InkKind::Pen, [255; 4], 2.0, &[DVec2::new(0.0, 0.0), DVec2::new(100.0, 0.0)]),
            Stroke::from_positions(b, InkKind::Pen, [255; 4], 2.0, &[DVec2::new(0.0, 40.0), DVec2::new(100.0, 40.0)]),
        ]);
        let g = doc.commit_group(&[a, b]).unwrap();

        let mut slice = EraserSession::begin(EraserMode::Slice, 10.0, DVec2::new(50.0, -20.0), &doc);
        slice.step(DVec2::new(50.0, 20.0), &doc);
        assert!(slice.commit(&mut doc));

        // Original `a` was split into 2 fragments, both staying inside group `g` with `b`.
        assert_eq!(doc.len(), 3);
        assert_eq!(doc.group_members(g).len(), 3);
        assert!(doc.group_members(g).contains(&b));
        assert!(!doc.group_members(g).contains(&a));

        // Undo restores `a` back into group `g` cleanly.
        assert!(doc.undo());
        assert_eq!(doc.group_members(g), &[a, b]);
    }
}
