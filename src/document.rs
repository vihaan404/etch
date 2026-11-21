//! Canvas document: stroke storage, `rstar` R-tree spatial index, and command-pattern undo/redo.

use std::collections::BTreeMap;

use glam::DVec2;
use rstar::{AABB, RTree, RTreeObject};

use crate::images::CanvasImage;
use crate::ink::{Aabb, InkKind, Stroke};

/// Maximum number of undo steps kept in history.
const HISTORY_LIMIT: usize = 1000;

#[derive(Debug, Clone, Copy, PartialEq)]
struct SpatialEntry {
    id: u64,
    min: [f64; 2],
    max: [f64; 2],
}

impl SpatialEntry {
    fn of_stroke(stroke: &Stroke) -> Self {
        Self {
            id: stroke.id,
            min: stroke.bounds.min.to_array(),
            max: stroke.bounds.max.to_array(),
        }
    }

    fn of_image(image: &CanvasImage) -> Self {
        Self {
            id: image.id,
            min: image.bounds.min.to_array(),
            max: image.bounds.max.to_array(),
        }
    }
}

impl RTreeObject for SpatialEntry {
    type Envelope = AABB<[f64; 2]>;
    fn envelope(&self) -> Self::Envelope {
        AABB::from_corners(self.min, self.max)
    }
}

/// Change notifications consumed by the renderer to keep GPU buffers in sync.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DocChange {
    Added(u64),
    Removed(u64),
    ImageAdded(u64),
    ImageRemoved(u64),
}

/// A reversible operation. Applying an op returns its exact inverse, so strokes and images are
/// only ever stored once — either live in the document or parked inside an op on a history stack.
#[derive(Debug, Clone)]
enum Op {
    Remove(Vec<u64>),
    Insert(Vec<Stroke>),
    Replace {
        remove: Vec<u64>,
        insert: Vec<Stroke>,
    },
    MixedReplace {
        remove_strokes: Vec<u64>,
        insert_strokes: Vec<Stroke>,
        remove_images: Vec<u64>,
        insert_images: Vec<CanvasImage>,
    },
}

#[derive(Default)]
pub struct Document {
    strokes: BTreeMap<u64, Stroke>,
    rtree: RTree<SpatialEntry>,
    images: BTreeMap<u64, CanvasImage>,
    image_rtree: RTree<SpatialEntry>,
    next_id: u64,
    revision: u64,
    changes: Vec<DocChange>,
    undo_stack: Vec<Op>,
    redo_stack: Vec<Op>,
}

impl Document {
    pub fn new() -> Self {
        Self {
            next_id: 1,
            ..Default::default()
        }
    }

    /// Reconstructs a document directly from deserialized strokes and images (empty undo history).
    pub fn from_parts(mut strokes: Vec<Stroke>, mut images: Vec<CanvasImage>) -> Self {
        let mut doc = Self::new();
        strokes.sort_unstable_by_key(|s| s.id);
        images.sort_unstable_by_key(|i| i.id);

        if !strokes.is_empty() {
            doc.rtree = RTree::bulk_load(strokes.iter().map(SpatialEntry::of_stroke).collect());
        }
        for s in strokes {
            doc.next_id = doc.next_id.max(s.id + 1);
            doc.changes.push(DocChange::Added(s.id));
            doc.strokes.insert(s.id, s);
        }

        if !images.is_empty() {
            doc.image_rtree =
                RTree::bulk_load(images.iter().map(SpatialEntry::of_image).collect());
        }
        for img in images {
            doc.next_id = doc.next_id.max(img.id + 1);
            doc.changes.push(DocChange::ImageAdded(img.id));
            doc.images.insert(img.id, img);
        }
        doc
    }

    /// Monotonically increasing counter bumped on every document edit (including undo/redo).
    pub fn revision(&self) -> u64 {
        self.revision
    }

    pub fn alloc_id(&mut self) -> u64 {
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    pub fn len(&self) -> usize {
        self.strokes.len()
    }

    pub fn image_count(&self) -> usize {
        self.images.len()
    }

    pub fn stroke(&self, id: u64) -> Option<&Stroke> {
        self.strokes.get(&id)
    }

    pub fn image(&self, id: u64) -> Option<&CanvasImage> {
        self.images.get(&id)
    }

    /// All strokes in creation (z) order.
    pub fn strokes(&self) -> impl Iterator<Item = &Stroke> {
        self.strokes.values()
    }

    /// All pasted images in creation (z) order.
    pub fn images(&self) -> impl Iterator<Item = &CanvasImage> {
        self.images.values()
    }

    pub fn can_undo(&self) -> bool {
        !self.undo_stack.is_empty()
    }

    pub fn can_redo(&self) -> bool {
        !self.redo_stack.is_empty()
    }

    pub fn take_changes(&mut self) -> Vec<DocChange> {
        std::mem::take(&mut self.changes)
    }

    /// Discards pending change notifications (used after a full GPU rebuild).
    pub fn clear_changes(&mut self) {
        self.changes.clear();
    }

    /// Bounds of all strokes and images (empty when the document is empty).
    pub fn bounds(&self) -> Aabb {
        let mut b = Aabb::EMPTY;
        if self.rtree.size() > 0 {
            let env = self.rtree.root().envelope();
            b.include(DVec2::from_array(env.lower()));
            b.include(DVec2::from_array(env.upper()));
        }
        if self.image_rtree.size() > 0 {
            let env = self.image_rtree.root().envelope();
            b.include(DVec2::from_array(env.lower()));
            b.include(DVec2::from_array(env.upper()));
        }
        b
    }

    /// Collects ids of all strokes whose bounds intersect `view`.
    pub fn query_visible(&self, view: Aabb, out: &mut Vec<u64>) {
        out.clear();
        if view.is_empty() {
            return;
        }
        let env = AABB::from_corners(view.min.to_array(), view.max.to_array());
        out.extend(self.rtree.locate_in_envelope_intersecting(env).map(|e| e.id));
    }

    /// Collects ids of all pasted images whose bounds intersect `view` (sorted in z-order).
    pub fn query_visible_images(&self, view: Aabb, out: &mut Vec<u64>) {
        out.clear();
        if view.is_empty() || self.image_rtree.size() == 0 {
            return;
        }
        let env = AABB::from_corners(view.min.to_array(), view.max.to_array());
        out.extend(
            self.image_rtree
                .locate_in_envelope_intersecting(env)
                .map(|e| e.id),
        );
        out.sort_unstable();
    }

    /// Adds strokes as a single undoable step.
    pub fn commit_add(&mut self, strokes: Vec<Stroke>) {
        if strokes.is_empty() {
            return;
        }
        let inverse = self.apply(Op::Insert(strokes));
        self.push_undo(inverse);
        self.redo_stack.clear();
    }

    /// Adds pasted images as a single undoable step.
    pub fn commit_add_images(&mut self, images: Vec<CanvasImage>) {
        if images.is_empty() {
            return;
        }
        self.commit_replace_mixed(Vec::new(), Vec::new(), Vec::new(), images);
    }

    /// Removes strokes as a single undoable step.
    pub fn commit_remove(&mut self, ids: Vec<u64>) {
        if ids.is_empty() {
            return;
        }
        let inverse = self.apply(Op::Remove(ids));
        if matches!(&inverse, Op::Insert(s) if s.is_empty()) {
            return;
        }
        self.push_undo(inverse);
        self.redo_stack.clear();
    }

    /// Atomically removes `remove` ids and inserts `insert` strokes as a single undoable step
    /// (used by transform, recolor, and slice-eraser).
    pub fn commit_replace(&mut self, remove: Vec<u64>, insert: Vec<Stroke>) {
        if remove.is_empty() && insert.is_empty() {
            return;
        }
        let inverse = self.apply(Op::Replace { remove, insert });
        if let Op::Replace { remove, insert } = &inverse
            && remove.is_empty()
            && insert.is_empty()
        {
            return;
        }
        self.push_undo(inverse);
        self.redo_stack.clear();
    }

    /// Atomically updates any combination of strokes and pasted images as a single undoable step
    /// (used by mixed lasso transform, duplicate, delete, and image paste).
    pub fn commit_replace_mixed(
        &mut self,
        remove_strokes: Vec<u64>,
        insert_strokes: Vec<Stroke>,
        remove_images: Vec<u64>,
        insert_images: Vec<CanvasImage>,
    ) {
        if remove_strokes.is_empty()
            && insert_strokes.is_empty()
            && remove_images.is_empty()
            && insert_images.is_empty()
        {
            return;
        }
        let inverse = self.apply(Op::MixedReplace {
            remove_strokes,
            insert_strokes,
            remove_images,
            insert_images,
        });
        if let Op::MixedReplace {
            remove_strokes,
            insert_strokes,
            remove_images,
            insert_images,
        } = &inverse
            && remove_strokes.is_empty()
            && insert_strokes.is_empty()
            && remove_images.is_empty()
            && insert_images.is_empty()
        {
            return;
        }
        self.push_undo(inverse);
        self.redo_stack.clear();
    }

    pub fn undo(&mut self) -> bool {
        let Some(op) = self.undo_stack.pop() else {
            return false;
        };
        let inverse = self.apply(op);
        self.redo_stack.push(inverse);
        true
    }

    pub fn redo(&mut self) -> bool {
        let Some(op) = self.redo_stack.pop() else {
            return false;
        };
        let inverse = self.apply(op);
        self.push_undo(inverse);
        true
    }

    fn push_undo(&mut self, op: Op) {
        if self.undo_stack.len() >= HISTORY_LIMIT {
            self.undo_stack.remove(0);
        }
        self.undo_stack.push(op);
    }

    fn apply(&mut self, op: Op) -> Op {
        self.revision = self.revision.wrapping_add(1);
        match op {
            Op::Remove(ids) => Op::Insert(self.remove_ids(ids)),
            Op::Insert(strokes) => Op::Remove(self.insert_strokes(strokes)),
            Op::Replace { remove, insert } => {
                let removed = self.remove_ids(remove);
                let inserted_ids = self.insert_strokes(insert);
                Op::Replace {
                    remove: inserted_ids,
                    insert: removed,
                }
            }
            Op::MixedReplace {
                remove_strokes,
                insert_strokes,
                remove_images,
                insert_images,
            } => {
                let removed_strokes = self.remove_ids(remove_strokes);
                let inserted_stroke_ids = self.insert_strokes(insert_strokes);
                let removed_images = self.remove_image_ids(remove_images);
                let inserted_image_ids = self.insert_images(insert_images);
                Op::MixedReplace {
                    remove_strokes: inserted_stroke_ids,
                    insert_strokes: removed_strokes,
                    remove_images: inserted_image_ids,
                    insert_images: removed_images,
                }
            }
        }
    }

    fn remove_ids(&mut self, ids: Vec<u64>) -> Vec<Stroke> {
        let mut removed = Vec::with_capacity(ids.len());
        for id in ids {
            if let Some(stroke) = self.strokes.remove(&id) {
                self.rtree.remove(&SpatialEntry::of_stroke(&stroke));
                self.changes.push(DocChange::Removed(id));
                removed.push(stroke);
            }
        }
        removed
    }

    fn insert_strokes(&mut self, mut strokes: Vec<Stroke>) -> Vec<u64> {
        // Re-insert in id order so GPU append order == original z-order.
        strokes.sort_unstable_by_key(|s| s.id);
        let ids: Vec<u64> = strokes.iter().map(|s| s.id).collect();
        let bulk = self.rtree.size() == 0 && strokes.len() > 1024;
        if bulk {
            self.rtree = RTree::bulk_load(strokes.iter().map(SpatialEntry::of_stroke).collect());
        }
        for stroke in strokes {
            if !bulk {
                self.rtree.insert(SpatialEntry::of_stroke(&stroke));
            }
            self.changes.push(DocChange::Added(stroke.id));
            self.next_id = self.next_id.max(stroke.id + 1);
            self.strokes.insert(stroke.id, stroke);
        }
        ids
    }

    fn remove_image_ids(&mut self, ids: Vec<u64>) -> Vec<CanvasImage> {
        let mut removed = Vec::with_capacity(ids.len());
        for id in ids {
            if let Some(img) = self.images.remove(&id) {
                self.image_rtree.remove(&SpatialEntry::of_image(&img));
                self.changes.push(DocChange::ImageRemoved(id));
                removed.push(img);
            }
        }
        removed
    }

    fn insert_images(&mut self, mut images: Vec<CanvasImage>) -> Vec<u64> {
        images.sort_unstable_by_key(|i| i.id);
        let ids: Vec<u64> = images.iter().map(|i| i.id).collect();
        for img in images {
            self.image_rtree.insert(SpatialEntry::of_image(&img));
            self.changes.push(DocChange::ImageAdded(img.id));
            self.next_id = self.next_id.max(img.id + 1);
            self.images.insert(img.id, img);
        }
        ids
    }

    /// Generates `count` handwriting-like strokes around `center` (one undoable step).
    /// Used for the 50k+ stroke stress test (F9) and the `--stress` CLI flag.
    pub fn generate_stress(&mut self, center: DVec2, count: usize) {
        let strokes = generate_stress_strokes(self.next_id, center, count);
        self.next_id += count as u64;
        self.commit_add(strokes);
    }

    /// Generates `count` distinct `800x500` stress textbook screenshots placed evenly
    /// across a `spread_side x spread_side` region centered at `center` (one undoable step).
    pub fn generate_stress_images(&mut self, center: DVec2, count: usize, spread_side: f64) {
        if count == 0 {
            return;
        }
        let cols = (count as f64).sqrt().ceil().max(1.0) as usize;
        let rows = count.div_ceil(cols).max(1);
        let mut images = Vec::with_capacity(count);
        for i in 0..count {
            let col = i % cols;
            let row = i / cols;
            let fx = if cols > 1 {
                (col as f64 / (cols - 1) as f64) - 0.5
            } else {
                0.0
            };
            let fy = if rows > 1 {
                (row as f64 / (rows - 1) as f64) - 0.5
            } else {
                0.0
            };
            let pos = center + DVec2::new(fx * spread_side, fy * spread_side);
            let data = std::sync::Arc::new(crate::images::generate_stress_image(i, 800, 500));
            let id = self.alloc_id();
            images.push(CanvasImage::from_size(
                id,
                data,
                pos,
                DVec2::new(800.0, 500.0),
            ));
        }
        self.commit_add_images(images);
    }

    /// Estimates CPU RAM used by strokes, point buffers, deduplicated image assets, and R-trees.
    #[allow(dead_code)]
    pub fn estimated_ram_bytes(&self) -> usize {
        let stroke_structs = self.strokes.len() * std::mem::size_of::<Stroke>();
        let stroke_points: usize = self
            .strokes
            .values()
            .map(|s| s.points.len() * std::mem::size_of::<crate::ink::StrokePoint>())
            .sum();

        let image_structs = self.images.len() * std::mem::size_of::<CanvasImage>();
        let mut seen_assets = std::collections::HashSet::new();
        let mut image_assets = 0usize;
        for img in self.images.values() {
            if seen_assets.insert(img.data.asset_id) {
                image_assets += std::mem::size_of::<crate::images::ImageData>()
                    + img.data.estimated_ram_bytes();
            }
        }

        let rtree_bytes = (self.rtree.size() + self.image_rtree.size())
            * (std::mem::size_of::<SpatialEntry>() + 8);

        stroke_structs + stroke_points + image_structs + image_assets + rtree_bytes
    }
}

pub fn generate_stress_strokes(first_id: u64, center: DVec2, count: usize) -> Vec<Stroke> {
    const PEN_COLORS: [[u8; 4]; 5] = [
        [245, 247, 250, 255],
        [56, 189, 248, 255],
        [250, 204, 21, 255],
        [251, 113, 133, 255],
        [74, 222, 128, 255],
    ];
    let mut rng = XorShift(0x9E37_79B9_7F4A_7C15 ^ count as u64);

    // Lay strokes out like lines of handwriting in a big square region.
    let side = (count as f64).sqrt() * 40.0;
    let origin = center - DVec2::splat(side * 0.5);
    let per_row = (side / 26.0).max(1.0) as usize;
    let rows = count.div_ceil(per_row).max(1);
    let row_step = side / rows as f64;

    (0..count)
        .map(|i| {
            let row = i / per_row;
            let col = i % per_row;
            let base = origin + DVec2::new(col as f64 * 26.0, row as f64 * row_step);
            let highlighter = rng.next_f64() < 0.04;
            let n = 12 + (rng.next_u64() % 28) as usize;
            let mut heading = rng.next_f64() * std::f64::consts::TAU;
            let mut p = base;
            let step = if highlighter { 9.0 } else { 1.6 };
            let mut pts = Vec::with_capacity(n);
            for _ in 0..n {
                pts.push(p);
                heading += (rng.next_f64() - 0.5) * 1.3;
                p += DVec2::new(heading.cos(), heading.sin()) * step;
            }
            let (kind, color, width) = if highlighter {
                (InkKind::Highlighter, [253, 224, 71, 255], 18.0)
            } else {
                (
                    InkKind::Pen,
                    PEN_COLORS[(rng.next_u64() % PEN_COLORS.len() as u64) as usize],
                    1.5 + rng.next_f64() * 1.5,
                )
            };
            Stroke::from_positions(first_id + i as u64, kind, color, width, &pts)
        })
        .collect()
}

struct XorShift(u64);

impl XorShift {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    fn line(doc: &mut Document, a: DVec2, b: DVec2) -> u64 {
        let id = doc.alloc_id();
        doc.commit_add(vec![Stroke::from_positions(id, InkKind::Pen, [255; 4], 2.0, &[a, b])]);
        id
    }

    #[test]
    fn undo_redo_roundtrip_restores_strokes_and_index() {
        let mut doc = Document::new();
        let a = line(&mut doc, DVec2::ZERO, DVec2::new(10.0, 0.0));
        let b = line(&mut doc, DVec2::new(100.0, 100.0), DVec2::new(110.0, 100.0));
        assert_eq!(doc.len(), 2);

        assert!(doc.undo());
        assert_eq!(doc.len(), 1);
        assert!(doc.stroke(b).is_none());
        let mut vis = Vec::new();
        doc.query_visible(Aabb::from_corners(DVec2::splat(90.0), DVec2::splat(120.0)), &mut vis);
        assert!(vis.is_empty(), "undone stroke must leave the R-tree");

        assert!(doc.redo());
        assert_eq!(doc.len(), 2);
        doc.query_visible(Aabb::from_corners(DVec2::splat(90.0), DVec2::splat(120.0)), &mut vis);
        assert_eq!(vis, vec![b]);

        // New action clears redo.
        assert!(doc.undo());
        line(&mut doc, DVec2::new(-50.0, 0.0), DVec2::new(-40.0, 0.0));
        assert!(!doc.can_redo());
        assert!(doc.stroke(a).is_some());
    }

    #[test]
    fn remove_is_undoable() {
        let mut doc = Document::new();
        let a = line(&mut doc, DVec2::ZERO, DVec2::new(10.0, 0.0));
        doc.commit_remove(vec![a]);
        assert_eq!(doc.len(), 0);
        doc.undo();
        assert!(doc.stroke(a).is_some());
    }

    #[test]
    fn replace_is_atomic_and_updates_rtree() {
        let mut doc = Document::new();
        let a = line(&mut doc, DVec2::ZERO, DVec2::new(10.0, 0.0));
        let moved = Stroke::from_positions(
            a,
            InkKind::Pen,
            [56, 189, 248, 255],
            2.0,
            &[DVec2::new(500.0, 500.0), DVec2::new(510.0, 500.0)],
        );
        doc.commit_replace(vec![a], vec![moved]);
        assert_eq!(doc.len(), 1);
        assert_eq!(doc.stroke(a).unwrap().color, [56, 189, 248, 255]);

        let mut vis = Vec::new();
        doc.query_visible(Aabb::from_corners(DVec2::splat(-20.0), DVec2::splat(20.0)), &mut vis);
        assert!(vis.is_empty(), "old position should be gone from R-tree");
        doc.query_visible(Aabb::from_corners(DVec2::splat(490.0), DVec2::splat(520.0)), &mut vis);
        assert_eq!(vis, vec![a]);

        assert!(doc.undo());
        assert_eq!(doc.stroke(a).unwrap().color, [255; 4]);
        doc.query_visible(Aabb::from_corners(DVec2::splat(-20.0), DVec2::splat(20.0)), &mut vis);
        assert_eq!(vis, vec![a]);
        doc.query_visible(Aabb::from_corners(DVec2::splat(490.0), DVec2::splat(520.0)), &mut vis);
        assert!(vis.is_empty());

        assert!(doc.redo());
        assert_eq!(doc.stroke(a).unwrap().color, [56, 189, 248, 255]);
    }

    #[test]
    fn changes_are_reported_in_order() {
        let mut doc = Document::new();
        let a = line(&mut doc, DVec2::ZERO, DVec2::ONE);
        doc.undo();
        assert_eq!(doc.take_changes(), vec![DocChange::Added(a), DocChange::Removed(a)]);
        assert!(doc.take_changes().is_empty());
    }

    #[test]
    fn rtree_culling_benchmark_50k() {
        let mut doc = Document::new();
        let t0 = Instant::now();
        doc.generate_stress(DVec2::ZERO, 50_000);
        let build = t0.elapsed();
        assert_eq!(doc.len(), 50_000);

        // Typical 1440x900 viewport at 100% zoom somewhere inside the map.
        let view = Aabb::from_corners(DVec2::new(-720.0, -450.0), DVec2::new(720.0, 450.0));
        let mut vis = Vec::new();
        let t1 = Instant::now();
        const QUERIES: u32 = 200;
        for _ in 0..QUERIES {
            doc.query_visible(view, &mut vis);
        }
        let per_query = t1.elapsed() / QUERIES;

        // Verify culling correctness against brute force.
        let brute = doc
            .strokes()
            .filter(|s| {
                s.bounds.max.x >= view.min.x
                    && s.bounds.min.x <= view.max.x
                    && s.bounds.max.y >= view.min.y
                    && s.bounds.min.y <= view.max.y
            })
            .count();
        assert_eq!(vis.len(), brute);
        assert!(vis.len() < 5_000, "viewport should cull most strokes, got {}", vis.len());
        eprintln!(
            "[bench] 50k strokes: build {build:?}, viewport query {per_query:?} ({} visible)",
            vis.len()
        );
    }
}
