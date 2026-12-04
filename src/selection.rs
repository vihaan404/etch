//! Lasso selection (freeform + box, single + multi-chunk, partial + full enclosure),
//! closed-shape "lite container" selection, and 2D transform box (move, uniform resize,
//! stretch, rigid/orbit rotate, spread/condense, and scroll-wheel transforms).

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::Arc;

use glam::DVec2;

use crate::camera::Camera;
use crate::document::Document;
use crate::images::CanvasImage;
use crate::ink::{Aabb, InkKind, Stroke, StrokePoint, point_segment_distance};

/// Minimum scale factor when resizing/stretching so strokes never collapse to zero or invert.
const MIN_SCALE: f64 = 0.05;
/// Maximum scale factor for wheel/drag scaling.
const MAX_SCALE: f64 = 64.0;
/// Minimum spread factor for multi-chunk spread/condense.
const MIN_SPREAD: f64 = 0.15;
/// Maximum spread factor for multi-chunk spread/condense.
const MAX_SPREAD: f64 = 16.0;
/// Screen-space logical padding around the selection AABB so thin strokes are easy to grab.
pub const BOX_PAD_PT: f64 = 6.0;
/// Distance in logical points from top-center edge to the rotation handle knob.
pub const ROTATE_STEM_PT: f64 = 26.0;
/// Generous hit radius in logical points for handles (friendly for screenless Huion tablets).
const HANDLE_HIT_PT: f64 = 11.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LassoMode {
    Freeform,
    Box,
}

/// Whether the lasso selects strokes touched by the boundary (`Partial`) or only fully enclosed (`Full`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LassoHitMode {
    Partial,
    Full,
}

/// How multi-chunk selections transform:
/// - `Local`: rotates, scales, and flips each chunk in place around its own center (Ahmni style).
/// - `Orbit`: rotates each chunk's position around the shared pivot while keeping handwriting upright.
/// - `Rigid`: rotates/scales all strokes and images rigidly as one locked unit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MultiRotateMode {
    Local,
    Orbit,
    Rigid,
}

impl MultiRotateMode {
    pub fn next(self) -> Self {
        match self {
            Self::Local => Self::Orbit,
            Self::Orbit => Self::Rigid,
            Self::Rigid => Self::Local,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Local => "Local",
            Self::Orbit => "Orbit",
            Self::Rigid => "Rigid",
        }
    }
}

/// Which scroll-wheel transform operation was performed most recently (for HUD readout badge).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WheelOp {
    Scale,
    Rotate,
    Spread,
}

/// Active lasso drag gesture before pointer-up.
#[derive(Debug, Clone)]
pub enum LassoDrag {
    Freeform(Vec<DVec2>),
    Box { start: DVec2, current: DVec2 },
}

impl LassoDrag {
    pub fn begin(mode: LassoMode, start_world: DVec2) -> Self {
        match mode {
            LassoMode::Freeform => Self::Freeform(vec![start_world]),
            LassoMode::Box => Self::Box {
                start: start_world,
                current: start_world,
            },
        }
    }

    pub fn push(&mut self, world: DVec2, min_step_world: f64) {
        match self {
            Self::Freeform(pts) => {
                if pts
                    .last()
                    .is_none_or(|last| last.distance(world) >= min_step_world)
                {
                    pts.push(world);
                }
            }
            Self::Box { current, .. } => {
                *current = world;
            }
        }
    }

    /// True if the drag barely moved (treat as a point click/tap to select or deselect).
    pub fn is_tap(&self, camera: &Camera, scale_factor: f64) -> bool {
        let thresh_px = 5.0 * scale_factor.max(1.0);
        match self {
            Self::Freeform(pts) => {
                let Some(&first) = pts.first() else {
                    return true;
                };
                let p0 = camera.world_to_screen(first);
                pts.iter()
                    .all(|&p| camera.world_to_screen(p).distance(p0) < thresh_px)
            }
            Self::Box { start, current } => {
                camera
                    .world_to_screen(*start)
                    .distance(camera.world_to_screen(*current))
                    < thresh_px
            }
        }
    }

    pub fn anchor_world(&self) -> DVec2 {
        match self {
            Self::Freeform(pts) => pts.last().copied().unwrap_or(DVec2::ZERO),
            Self::Box { current, .. } => *current,
        }
    }
}

/// Maximum incremental selection undo steps retained in memory.
const SELECTION_HISTORY_LIMIT: usize = 100;

/// One independently tracked chunk in a Multi-Lasso selection.
#[derive(Debug, Clone)]
pub struct SelectionChunk {
    pub ids: Arc<Vec<u64>>,
    pub bounds: Aabb,
}

impl SelectionChunk {
    pub fn center(&self) -> DVec2 {
        (self.bounds.min + self.bounds.max) * 0.5
    }
}

#[derive(Debug, Clone)]
pub struct Selection {
    /// Sorted, deduplicated union of all selected stroke/image IDs across all chunks.
    pub ids: Vec<u64>,
    /// Overall world bounding box across all chunks.
    pub bounds: Aabb,
    /// Individual chunks (1 chunk for single-lasso; N chunks for Multi-Lasso).
    pub chunks: Vec<SelectionChunk>,
    /// Incremental selection undo snapshots (shared immutable chunk ID lists).
    undo_stack: VecDeque<Vec<Arc<Vec<u64>>>>,
    /// Incremental selection redo snapshots.
    redo_stack: Vec<Vec<Arc<Vec<u64>>>>,
}

impl Default for Selection {
    fn default() -> Self {
        Self {
            ids: Vec::new(),
            bounds: Aabb::EMPTY,
            chunks: Vec::new(),
            undo_stack: VecDeque::new(),
            redo_stack: Vec::new(),
        }
    }
}

impl Selection {
    pub fn is_empty(&self) -> bool {
        self.ids.is_empty()
    }

    #[allow(dead_code)]
    pub fn len(&self) -> usize {
        self.ids.len()
    }

    pub fn chunk_count(&self) -> usize {
        self.chunks.len()
    }

    pub fn is_multi(&self) -> bool {
        self.chunks.len() >= 2
    }

    pub fn can_undo_step(&self) -> bool {
        !self.undo_stack.is_empty()
    }

    pub fn can_redo_step(&self) -> bool {
        !self.redo_stack.is_empty()
    }

    pub fn clear_step_history(&mut self) {
        self.undo_stack.clear();
        self.redo_stack.clear();
    }

    fn snapshot_chunks(&self) -> Vec<Arc<Vec<u64>>> {
        self.chunks.iter().map(|c| Arc::clone(&c.ids)).collect()
    }

    fn push_undo_snapshot(&mut self, snap: Vec<Arc<Vec<u64>>>) {
        if self.undo_stack.len() >= SELECTION_HISTORY_LIMIT {
            self.undo_stack.pop_front();
        }
        self.undo_stack.push_back(snap);
    }

    fn restore_snapshot(&mut self, snap: Vec<Arc<Vec<u64>>>, doc: &Document) {
        self.chunks = snap
            .into_iter()
            .filter(|ids| !ids.is_empty())
            .map(|ids| SelectionChunk {
                ids,
                bounds: Aabb::EMPTY,
            })
            .collect();
        self.sync_with_doc(doc);
    }

    pub fn clear(&mut self) {
        self.ids.clear();
        self.bounds = Aabb::EMPTY;
        self.chunks.clear();
        self.undo_stack.clear();
        self.redo_stack.clear();
    }

    /// Clears the selection while keeping a snapshot on `undo_stack` so `Ctrl+Z`
    /// can restore an accidentally cleared Multi-Lasso selection.
    pub fn clear_undoable(&mut self) {
        if self.chunks.is_empty() {
            return;
        }
        let snap = self.snapshot_chunks();
        self.push_undo_snapshot(snap);
        self.redo_stack.clear();
        self.ids.clear();
        self.bounds = Aabb::EMPTY;
        self.chunks.clear();
    }

    /// Replaces the entire selection with a single chunk.
    pub fn set(&mut self, mut ids: Vec<u64>, doc: &Document) {
        ids.sort_unstable();
        ids.dedup();
        self.undo_stack.clear();
        self.redo_stack.clear();
        self.chunks.clear();
        if !ids.is_empty() {
            self.chunks.push(SelectionChunk {
                ids: Arc::new(ids),
                bounds: Aabb::EMPTY,
            });
        }
        self.sync_with_doc(doc);
    }

    /// Merges extra IDs into the active selection (classic Shift+lasso in single-lasso mode).
    pub fn add(&mut self, extra: Vec<u64>, doc: &Document) {
        if extra.is_empty() {
            return;
        }
        if self.chunks.is_empty() {
            self.set(extra, doc);
            return;
        }
        let existing: HashSet<u64> = self.ids.iter().copied().collect();
        let fresh: Vec<u64> = extra
            .into_iter()
            .filter(|id| !existing.contains(id))
            .collect();
        if fresh.is_empty() {
            return;
        }
        let snap = self.snapshot_chunks();
        self.push_undo_snapshot(snap);
        self.redo_stack.clear();
        let ids = Arc::make_mut(&mut self.chunks[0].ids);
        ids.extend(fresh);
        ids.sort_unstable();
        ids.dedup();
        self.sync_with_doc(doc);
    }

    /// Appends a new distinct chunk (Multi-Lasso additive loop).
    /// IDs already belonging to earlier chunks are excluded so no item is transformed twice.
    /// Returns `true` if a non-empty chunk was added.
    pub fn push_chunk(&mut self, extra: Vec<u64>, doc: &Document) -> bool {
        let existing: HashSet<u64> = self.ids.iter().copied().collect();
        let mut fresh: Vec<u64> = extra
            .into_iter()
            .filter(|id| !existing.contains(id))
            .collect();
        fresh.sort_unstable();
        fresh.dedup();
        if fresh.is_empty() {
            return false;
        }
        let snap = self.snapshot_chunks();
        self.push_undo_snapshot(snap);
        self.redo_stack.clear();
        self.chunks.push(SelectionChunk {
            ids: Arc::new(fresh),
            bounds: Aabb::EMPTY,
        });
        self.sync_with_doc(doc);
        true
    }

    /// Upgrades the chunk containing `anchor_id` (e.g. after double-tapping a closed shape
    /// whose first tap selected only `anchor_id`) so `anchor_id` + all `contents` live in
    /// that single chunk cleanly, without duplicating IDs from other chunks.
    pub fn expand_chunk_for_container(
        &mut self,
        anchor_id: u64,
        contents: Vec<u64>,
        doc: &Document,
    ) -> bool {
        if contents.is_empty() {
            return false;
        }
        let target_idx = self
            .chunks
            .iter()
            .position(|c| c.ids.binary_search(&anchor_id).is_ok());

        let Some(idx) = target_idx else {
            return self.push_chunk(contents, doc);
        };

        let content_set: HashSet<u64> = contents.iter().copied().collect();
        // Check if target chunk already contains every ID in `contents`.
        let already_complete = contents
            .iter()
            .all(|id| self.chunks[idx].ids.binary_search(id).is_ok());
        if already_complete {
            return false;
        }

        let snap = self.snapshot_chunks();
        self.push_undo_snapshot(snap);
        self.redo_stack.clear();

        // Remove any of these IDs from other chunks so each item belongs to exactly one chunk.
        for (i, chunk) in self.chunks.iter_mut().enumerate() {
            if i != idx && chunk.ids.iter().any(|id| content_set.contains(id)) {
                Arc::make_mut(&mut chunk.ids).retain(|id| !content_set.contains(id));
            }
        }
        let target_ids = Arc::make_mut(&mut self.chunks[idx].ids);
        target_ids.extend(contents);
        target_ids.sort_unstable();
        target_ids.dedup();
        self.sync_with_doc(doc);
        true
    }

    /// Removes `remove_ids` from any chunks containing them (Alt+lasso/tap subtract).
    /// Returns `true` if any item was removed.
    pub fn subtract(&mut self, remove_ids: &[u64], doc: &Document) -> bool {
        if remove_ids.is_empty() || self.ids.is_empty() {
            return false;
        }
        let remove_set: HashSet<u64> = remove_ids.iter().copied().collect();
        if !self.ids.iter().any(|id| remove_set.contains(id)) {
            return false;
        }
        let snap = self.snapshot_chunks();
        self.push_undo_snapshot(snap);
        self.redo_stack.clear();
        for chunk in &mut self.chunks {
            if chunk.ids.iter().any(|id| remove_set.contains(id)) {
                Arc::make_mut(&mut chunk.ids).retain(|id| !remove_set.contains(id));
            }
        }
        self.sync_with_doc(doc);
        true
    }

    /// Undoes the last additive/subtractive selection step without touching `Document` history.
    pub fn undo_step(&mut self, doc: &Document) -> bool {
        let Some(prev) = self.undo_stack.pop_back() else {
            return false;
        };
        self.redo_stack.push(self.snapshot_chunks());
        self.restore_snapshot(prev, doc);
        true
    }

    /// Redoes a selection step undone by `undo_step`.
    pub fn redo_step(&mut self, doc: &Document) -> bool {
        let Some(next) = self.redo_stack.pop() else {
            return false;
        };
        let snap = self.snapshot_chunks();
        self.push_undo_snapshot(snap);
        self.restore_snapshot(next, doc);
        true
    }

    /// Replaces chunk IDs after duplication while preserving multi-chunk grouping!
    pub fn set_chunks(&mut self, chunks: Vec<Vec<u64>>, doc: &Document) {
        self.undo_stack.clear();
        self.redo_stack.clear();
        let snap = chunks
            .into_iter()
            .filter(|ids| !ids.is_empty())
            .map(|mut ids| {
                ids.sort_unstable();
                ids.dedup();
                Arc::new(ids)
            })
            .collect();
        self.restore_snapshot(snap, doc);
    }

    /// Expands any partially selected outermost groups after a document undo/redo so a
    /// selection never holds half of a group (and deduplicates across multi-lasso chunks).
    pub fn normalize_groups(&mut self, doc: &Document) {
        self.sync_with_doc(doc);
        if self.chunks.is_empty() || doc.all_element_groups().is_empty() {
            return;
        }
        let mut claimed: HashSet<u64> = HashSet::new();
        for chunk in &mut self.chunks {
            let expanded = doc.expand_ids_with_groups((*chunk.ids).clone());
            let filtered: Vec<u64> = expanded
                .into_iter()
                .filter(|id| claimed.insert(*id))
                .collect();
            chunk.ids = Arc::new(filtered);
        }
        self.sync_with_doc(doc);
    }

    /// Drops any IDs that no longer exist in `doc` and recomputes per-chunk & overall world bounds.
    pub fn sync_with_doc(&mut self, doc: &Document) {
        let mut all_ids = Vec::new();
        let mut total_bounds = Aabb::EMPTY;

        for chunk in &mut self.chunks {
            let needs_prune = chunk
                .ids
                .iter()
                .any(|id| doc.stroke(*id).is_none() && doc.image(*id).is_none());
            let needs_sort = chunk.ids.windows(2).any(|w| w[0] >= w[1]);
            if needs_prune || needs_sort {
                let ids = Arc::make_mut(&mut chunk.ids);
                if needs_prune {
                    ids.retain(|id| doc.stroke(*id).is_some() || doc.image(*id).is_some());
                }
                if needs_sort {
                    ids.sort_unstable();
                    ids.dedup();
                }
            }
            let mut cb = Aabb::EMPTY;
            for &id in chunk.ids.iter() {
                if let Some(s) = doc.stroke(id) {
                    cb.include(s.bounds.min);
                    cb.include(s.bounds.max);
                } else if let Some(img) = doc.image(id) {
                    cb.include(img.bounds.min);
                    cb.include(img.bounds.max);
                }
            }
            chunk.bounds = cb;
            if !cb.is_empty() {
                total_bounds.include(cb.min);
                total_bounds.include(cb.max);
            }
            all_ids.extend_from_slice(&chunk.ids);
        }
        self.chunks.retain(|c| !c.ids.is_empty());
        all_ids.sort_unstable();
        all_ids.dedup();
        self.ids = all_ids;
        self.bounds = total_bounds;
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TransformHandle {
    Interior,
    CornerNW,
    CornerNE,
    CornerSE,
    CornerSW,
    EdgeN,
    EdgeS,
    EdgeE,
    EdgeW,
    Rotate,
    Wheel,
    Slider,
}

#[derive(Debug, Clone, Copy)]
pub struct Transform2D {
    pub pivot: DVec2,
    pub translation: DVec2,
    pub scale: DVec2,
    pub angle: f64,
    /// Uniform resize scales stroke width; 1D stretch / rotate / move preserves stroke width.
    pub scale_width: bool,
}

impl Transform2D {
    pub fn identity(pivot: DVec2) -> Self {
        Self {
            pivot,
            translation: DVec2::ZERO,
            scale: DVec2::ONE,
            angle: 0.0,
            scale_width: false,
        }
    }

    pub fn is_noop(&self) -> bool {
        self.translation.length_squared() < 1e-12
            && (self.scale - DVec2::ONE).length_squared() < 1e-12
            && self.angle.abs() < 1e-9
    }

    #[inline]
    pub fn apply_point(&self, p: DVec2) -> DVec2 {
        self.pivot + self.apply_vector(p - self.pivot) + self.translation
    }

    #[inline]
    pub fn apply_vector(&self, v: DVec2) -> DVec2 {
        let local = v * self.scale;
        rotate_vec(local, self.angle)
    }

    #[allow(dead_code)]
    pub fn apply_stroke(&self, stroke: &Stroke) -> Stroke {
        let width = if self.scale_width {
            (stroke.width * self.scale.x.abs()).max(0.2)
        } else {
            stroke.width
        };
        let points: Vec<StrokePoint> = stroke
            .points
            .iter()
            .map(|pt| StrokePoint {
                pos: self.apply_point(pt.pos),
                pressure: pt.pressure,
            })
            .collect();
        Stroke::new(stroke.id, stroke.kind, stroke.color, width, points)
    }

    #[allow(dead_code)]
    pub fn apply_image(&self, img: &CanvasImage) -> CanvasImage {
        CanvasImage::new(
            img.id,
            img.data.clone(),
            self.apply_point(img.center),
            self.apply_vector(img.half_u),
            self.apply_vector(img.half_v),
        )
    }
}

#[inline]
fn rotate_vec(v: DVec2, angle: f64) -> DVec2 {
    if angle.abs() < 1e-12 {
        return v;
    }
    let (sin, cos) = angle.sin_cos();
    DVec2::new(v.x * cos - v.y * sin, v.x * sin + v.y * cos)
}

/// Precomputed 2D affine matrix `p' = [m00 m01; m10 m11] * p + (tx, ty)` for fast per-point transforms.
#[derive(Debug, Clone, Copy)]
struct Affine2D {
    m00: f64,
    m01: f64,
    tx: f64,
    m10: f64,
    m11: f64,
    ty: f64,
}

impl Affine2D {
    #[inline]
    fn apply(self, p: DVec2) -> DVec2 {
        DVec2::new(
            self.m00 * p.x + self.m01 * p.y + self.tx,
            self.m10 * p.x + self.m11 * p.y + self.ty,
        )
    }
}

/// Live interactive transform drag (or debounced scroll-wheel transform) over the current selection.
pub struct TransformSession {
    pub handle: TransformHandle,
    pub orig_bounds: Aabb,
    pub multi_rotate_mode: MultiRotateMode,
    pub spread: f64,
    pub is_wheel: bool,
    pub last_wheel_op: WheelOp,
    orig_chunk_bounds: Vec<Aabb>,
    chunk_centers: Vec<DVec2>,
    orig_strokes: Vec<(Stroke, usize)>,
    orig_images: Vec<(CanvasImage, usize)>,
    start_world: DVec2,
    start_angle: f64,
    pub transform: Transform2D,
    pub preview: Vec<Stroke>,
    pub preview_images: Vec<CanvasImage>,
    preview_dirty: bool,
    chunk_matrices_scratch: Vec<Affine2D>,
    pub hidden_ids: HashSet<u64>,
}

impl TransformSession {
    #[allow(dead_code)]
    pub fn begin(
        selection: &Selection,
        doc: &Document,
        handle: TransformHandle,
        start_world: DVec2,
    ) -> Option<Self> {
        Self::begin_with_mode(selection, doc, handle, start_world, MultiRotateMode::Orbit)
    }

    pub fn begin_with_mode(
        selection: &Selection,
        doc: &Document,
        handle: TransformHandle,
        start_world: DVec2,
        multi_rotate_mode: MultiRotateMode,
    ) -> Option<Self> {
        if selection.is_empty() || selection.bounds.is_empty() {
            return None;
        }
        let mut id_to_chunk: HashMap<u64, usize> = HashMap::with_capacity(selection.ids.len());
        let mut orig_chunk_bounds = Vec::with_capacity(selection.chunks.len().max(1));
        let mut chunk_centers = Vec::with_capacity(selection.chunks.len().max(1));

        if selection.chunks.is_empty() {
            orig_chunk_bounds.push(selection.bounds);
            chunk_centers.push((selection.bounds.min + selection.bounds.max) * 0.5);
            for &id in &selection.ids {
                id_to_chunk.insert(id, 0);
            }
        } else {
            for (ci, chunk) in selection.chunks.iter().enumerate() {
                orig_chunk_bounds.push(chunk.bounds);
                chunk_centers.push(chunk.center());
                for &id in chunk.ids.iter() {
                    id_to_chunk.entry(id).or_insert(ci);
                }
            }
        }

        let orig_strokes: Vec<(Stroke, usize)> = selection
            .ids
            .iter()
            .filter_map(|&id| {
                let s = doc.stroke(id)?.clone();
                let ci = id_to_chunk.get(&id).copied().unwrap_or(0);
                Some((s, ci))
            })
            .collect();
        let orig_images: Vec<(CanvasImage, usize)> = selection
            .ids
            .iter()
            .filter_map(|&id| {
                let img = doc.image(id)?.clone();
                let ci = id_to_chunk.get(&id).copied().unwrap_or(0);
                Some((img, ci))
            })
            .collect();
        if orig_strokes.is_empty() && orig_images.is_empty() {
            return None;
        }

        let b = selection.bounds;
        let center = (b.min + b.max) * 0.5;
        let pivot = match handle {
            TransformHandle::CornerNW => DVec2::new(b.max.x, b.max.y),
            TransformHandle::CornerNE => DVec2::new(b.min.x, b.max.y),
            TransformHandle::CornerSE => DVec2::new(b.min.x, b.min.y),
            TransformHandle::CornerSW => DVec2::new(b.max.x, b.min.y),
            TransformHandle::EdgeN => DVec2::new(center.x, b.max.y),
            TransformHandle::EdgeS => DVec2::new(center.x, b.min.y),
            TransformHandle::EdgeE => DVec2::new(b.min.x, center.y),
            TransformHandle::EdgeW => DVec2::new(b.max.x, center.y),
            TransformHandle::Interior
            | TransformHandle::Rotate
            | TransformHandle::Wheel
            | TransformHandle::Slider => center,
        };
        let start_angle = (start_world - center).y.atan2((start_world - center).x);
        let mut hidden_ids: HashSet<u64> = orig_strokes.iter().map(|(s, _)| s.id).collect();
        hidden_ids.extend(orig_images.iter().map(|(img, _)| img.id));
        let preview: Vec<Stroke> = orig_strokes.iter().map(|(s, _)| s.clone()).collect();
        let preview_images: Vec<CanvasImage> =
            orig_images.iter().map(|(img, _)| img.clone()).collect();

        Some(Self {
            handle,
            orig_bounds: b,
            multi_rotate_mode,
            spread: 1.0,
            is_wheel: handle == TransformHandle::Wheel,
            last_wheel_op: WheelOp::Scale,
            orig_chunk_bounds,
            chunk_centers,
            orig_strokes,
            orig_images,
            start_world,
            start_angle,
            transform: Transform2D::identity(pivot),
            preview,
            preview_images,
            preview_dirty: false,
            chunk_matrices_scratch: Vec::new(),
            hidden_ids,
        })
    }

    pub fn begin_wheel(
        selection: &Selection,
        doc: &Document,
        multi_rotate_mode: MultiRotateMode,
    ) -> Option<Self> {
        let center = (selection.bounds.min + selection.bounds.max) * 0.5;
        let mut session = Self::begin_with_mode(
            selection,
            doc,
            TransformHandle::Wheel,
            center,
            multi_rotate_mode,
        )?;
        session.is_wheel = true;
        session.transform.scale_width = true;
        Some(session)
    }

    pub fn begin_slider(
        selection: &Selection,
        doc: &Document,
        multi_rotate_mode: MultiRotateMode,
    ) -> Option<Self> {
        let center = (selection.bounds.min + selection.bounds.max) * 0.5;
        Self::begin_with_mode(
            selection,
            doc,
            TransformHandle::Slider,
            center,
            multi_rotate_mode,
        )
    }

    pub fn is_local_active(&self) -> bool {
        self.chunk_centers.len() >= 2 && self.multi_rotate_mode == MultiRotateMode::Local
    }

    pub fn is_orbit_active(&self) -> bool {
        self.chunk_centers.len() >= 2 && self.multi_rotate_mode == MultiRotateMode::Orbit
    }

    pub fn is_multi(&self) -> bool {
        self.chunk_centers.len() >= 2
    }

    pub fn is_noop(&self) -> bool {
        self.transform.is_noop() && (self.spread - 1.0).abs() < 1e-9
    }

    /// Standard drag update (backwards-compatible wrapper with `alt_held = false`).
    #[allow(dead_code)]
    pub fn update(&mut self, curr_world: DVec2, shift_held: bool) {
        self.update_with_mods(curr_world, shift_held, false);
    }

    /// Drag update with `Shift` (constrain axis / snap 15°) and `Alt` (multi-chunk Spread/Condense on corners).
    pub fn update_with_mods(&mut self, curr_world: DVec2, shift_held: bool, alt_held: bool) {
        let b = self.orig_bounds;
        let size = (b.max - b.min).max(DVec2::splat(1e-3));
        let pivot = self.transform.pivot;

        match self.handle {
            TransformHandle::Interior => {
                let mut delta = curr_world - self.start_world;
                if shift_held {
                    if delta.x.abs() >= delta.y.abs() {
                        delta.y = 0.0;
                    } else {
                        delta.x = 0.0;
                    }
                }
                self.transform.translation = delta;
            }
            TransformHandle::CornerNW
            | TransformHandle::CornerNE
            | TransformHandle::CornerSE
            | TransformHandle::CornerSW => {
                if alt_held && self.chunk_centers.len() >= 2 {
                    // Alt + Corner Drag in Multi-Lasso -> Spread / Condense spacing around group center!
                    let center = (b.min + b.max) * 0.5;
                    let start_vec = self.start_world - center;
                    let curr_vec = curr_world - center;
                    let denom = start_vec.length_squared();
                    let sp = if denom > 1e-6 {
                        (curr_vec.dot(start_vec) / denom).clamp(MIN_SPREAD, MAX_SPREAD)
                    } else {
                        1.0
                    };
                    self.transform.pivot = center;
                    self.transform.scale = DVec2::ONE;
                    self.transform.scale_width = false;
                    self.spread = sp;
                } else {
                    let orig_pivot = match self.handle {
                        TransformHandle::CornerNW => DVec2::new(b.max.x, b.max.y),
                        TransformHandle::CornerNE => DVec2::new(b.min.x, b.max.y),
                        TransformHandle::CornerSE => DVec2::new(b.min.x, b.min.y),
                        TransformHandle::CornerSW => DVec2::new(b.max.x, b.min.y),
                        _ => pivot,
                    };
                    self.transform.pivot = orig_pivot;
                    self.spread = 1.0;
                    let start_vec = self.start_world - orig_pivot;
                    let curr_vec = curr_world - orig_pivot;
                    let denom = start_vec.length_squared();
                    let s = if denom > 1e-6 {
                        (curr_vec.dot(start_vec) / denom).clamp(MIN_SCALE, MAX_SCALE)
                    } else {
                        1.0
                    };
                    self.transform.scale = DVec2::splat(s);
                    self.transform.scale_width = true;
                }
            }
            TransformHandle::EdgeE => {
                let sx = ((curr_world.x - pivot.x) / size.x).clamp(MIN_SCALE, MAX_SCALE);
                self.transform.scale = DVec2::new(sx, 1.0);
                self.transform.scale_width = false;
            }
            TransformHandle::EdgeW => {
                let sx = ((pivot.x - curr_world.x) / size.x).clamp(MIN_SCALE, MAX_SCALE);
                self.transform.scale = DVec2::new(sx, 1.0);
                self.transform.scale_width = false;
            }
            TransformHandle::EdgeS => {
                let sy = ((curr_world.y - pivot.y) / size.y).clamp(MIN_SCALE, MAX_SCALE);
                self.transform.scale = DVec2::new(1.0, sy);
                self.transform.scale_width = false;
            }
            TransformHandle::EdgeN => {
                let sy = ((pivot.y - curr_world.y) / size.y).clamp(MIN_SCALE, MAX_SCALE);
                self.transform.scale = DVec2::new(1.0, sy);
                self.transform.scale_width = false;
            }
            TransformHandle::Rotate => {
                let v = curr_world - pivot;
                if v.length_squared() > 1e-6 {
                    let mut angle = v.y.atan2(v.x) - self.start_angle;
                    if shift_held {
                        let step = std::f64::consts::FRAC_PI_6 * 0.5; // 15 degrees
                        angle = (angle / step).round() * step;
                    }
                    self.transform.angle = angle;
                }
            }
            TransformHandle::Wheel | TransformHandle::Slider => {}
        }

        self.preview_dirty = true;
    }

    /// Sets the live rotation angle (used by the Ahmni-style selection bar Rotate slider).
    pub fn set_angle(&mut self, angle_rad: f64) {
        self.transform.angle = angle_rad;
        self.last_wheel_op = WheelOp::Rotate;
        self.preview_dirty = true;
    }

    /// Sets the live uniform scale factor (used by the selection bar Scale slider).
    pub fn set_uniform_scale(&mut self, scale: f64) {
        let s = scale.clamp(MIN_SCALE, MAX_SCALE);
        self.transform.scale = DVec2::splat(s);
        self.transform.scale_width = true;
        self.last_wheel_op = WheelOp::Scale;
        self.preview_dirty = true;
    }

    /// Sets horizontal or vertical mirror flip (per-chunk in `Local` mode, whole group otherwise).
    pub fn set_flip(&mut self, horizontal: bool) {
        self.transform.scale = if horizontal {
            DVec2::new(-1.0, 1.0)
        } else {
            DVec2::new(1.0, -1.0)
        };
        self.transform.scale_width = false;
        self.preview_dirty = true;
    }

    /// Scroll-wheel uniform scale around selection center (scales stroke widths cleanly).
    pub fn apply_wheel_scale(&mut self, factor: f64) {
        let next = (self.transform.scale.x * factor).clamp(MIN_SCALE, MAX_SCALE);
        self.transform.scale = DVec2::splat(next);
        self.transform.scale_width = true;
        self.last_wheel_op = WheelOp::Scale;
        self.preview_dirty = true;
    }

    /// `Shift + Scroll` rotation (or upright Orbit in Multi-Lasso Orbit mode).
    pub fn apply_wheel_rotate(&mut self, delta_rad: f64) {
        self.transform.angle += delta_rad;
        self.last_wheel_op = WheelOp::Rotate;
        self.preview_dirty = true;
    }

    /// `Alt + Scroll` multi-chunk Spread / Condense (moves chunks apart/closer without scaling handwriting).
    pub fn apply_wheel_spread(&mut self, factor: f64) {
        self.spread = (self.spread * factor).clamp(MIN_SPREAD, MAX_SPREAD);
        self.last_wheel_op = WheelOp::Spread;
        self.preview_dirty = true;
    }

    #[inline]
    fn chunk_affine(&self, chunk_idx: usize, sin: f64, cos: f64) -> Affine2D {
        let t = &self.transform;
        let sx = t.scale.x;
        let sy = t.scale.y;
        if self.is_local_active() {
            let c = self.chunk_centers[chunk_idx];
            let c_new = c + (c - t.pivot) * (self.spread - 1.0) + t.translation;
            let m00 = cos * sx;
            let m01 = -sin * sy;
            let m10 = sin * sx;
            let m11 = cos * sy;
            Affine2D {
                m00,
                m01,
                tx: c_new.x - (m00 * c.x + m01 * c.y),
                m10,
                m11,
                ty: c_new.y - (m10 * c.x + m11 * c.y),
            }
        } else if self.is_orbit_active() {
            let c = self.chunk_centers[chunk_idx];
            let d = (c - t.pivot) * (t.scale * self.spread);
            let rot_d = DVec2::new(d.x * cos - d.y * sin, d.x * sin + d.y * cos);
            let c_new = t.pivot + rot_d + t.translation;
            Affine2D {
                m00: sx,
                m01: 0.0,
                tx: c_new.x - sx * c.x,
                m10: 0.0,
                m11: sy,
                ty: c_new.y - sy * c.y,
            }
        } else {
            let shift = if self.chunk_centers.len() >= 2 && (self.spread - 1.0).abs() > 1e-9 {
                (self.chunk_centers[chunk_idx] - t.pivot) * (self.spread - 1.0)
            } else {
                DVec2::ZERO
            };
            let o = t.pivot - shift;
            let dest = t.pivot + t.translation;
            let m00 = cos * sx;
            let m01 = -sin * sy;
            let m10 = sin * sx;
            let m11 = cos * sy;
            Affine2D {
                m00,
                m01,
                tx: dest.x - (m00 * o.x + m01 * o.y),
                m10,
                m11,
                ty: dest.y - (m10 * o.x + m11 * o.y),
            }
        }
    }

    #[inline]
    fn apply_point_for_chunk(&self, chunk_idx: usize, p: DVec2) -> DVec2 {
        let (sin, cos) = if self.transform.angle.abs() < 1e-12 {
            (0.0, 1.0)
        } else {
            self.transform.angle.sin_cos()
        };
        self.chunk_affine(chunk_idx, sin, cos).apply(p)
    }

    fn apply_image_for_chunk(&self, img: &CanvasImage, mat: Affine2D) -> CanvasImage {
        let new_center = mat.apply(img.center);
        let (half_u, half_v) = if self.is_orbit_active() {
            (
                img.half_u * self.transform.scale,
                img.half_v * self.transform.scale,
            )
        } else {
            (
                DVec2::new(
                    mat.m00 * img.half_u.x + mat.m01 * img.half_u.y,
                    mat.m10 * img.half_u.x + mat.m11 * img.half_u.y,
                ),
                DVec2::new(
                    mat.m00 * img.half_v.x + mat.m01 * img.half_v.y,
                    mat.m10 * img.half_v.x + mat.m11 * img.half_v.y,
                ),
            )
        };
        CanvasImage::new(img.id, img.data.clone(), new_center, half_u, half_v)
    }

    /// Materializes `preview` and `preview_images` at most once per frame (and on `commit()`).
    pub fn ensure_preview(&mut self) {
        if !self.preview_dirty {
            return;
        }
        self.preview_dirty = false;
        self.rebuild_preview();
    }

    fn rebuild_preview(&mut self) {
        let (sin, cos) = if self.transform.angle.abs() < 1e-12 {
            (0.0, 1.0)
        } else {
            self.transform.angle.sin_cos()
        };
        self.chunk_matrices_scratch.clear();
        for ci in 0..self.chunk_centers.len() {
            self.chunk_matrices_scratch
                .push(self.chunk_affine(ci, sin, cos));
        }

        let scale_width = self.transform.scale_width;
        let width_scale = self.transform.scale.x.abs();
        let reuse_strokes = self.preview.len() == self.orig_strokes.len();
        if !reuse_strokes {
            self.preview.clear();
            self.preview.reserve(self.orig_strokes.len());
        }

        for (i, (orig, ci)) in self.orig_strokes.iter().enumerate() {
            let mat = self.chunk_matrices_scratch[*ci];
            let width = if scale_width {
                (orig.width * width_scale).max(0.2)
            } else {
                orig.width
            };
            let radius = width * 0.5;
            if reuse_strokes {
                let dst = &mut self.preview[i];
                dst.width = width;
                let mut bounds = Aabb::EMPTY;
                let mut max_mult = 1.0f64;
                let is_pen = orig.kind == InkKind::Pen;
                if let Some(dst_pts) = Arc::get_mut(&mut dst.points)
                    && dst_pts.len() == orig.points.len()
                {
                    for (dst_pt, src_pt) in dst_pts.iter_mut().zip(orig.points.iter()) {
                        let pos = mat.apply(src_pt.pos);
                        dst_pt.pos = pos;
                        dst_pt.pressure = src_pt.pressure;
                        bounds.include(pos);
                        if is_pen {
                            max_mult = max_mult.max((src_pt.pressure as f64).clamp(0.45, 1.40));
                        }
                    }
                    dst.bounds = if bounds.is_empty() {
                        Aabb::EMPTY
                    } else {
                        bounds.expand(radius * max_mult)
                    };
                } else {
                    let points: Vec<StrokePoint> = orig
                        .points
                        .iter()
                        .map(|pt| {
                            let pos = mat.apply(pt.pos);
                            bounds.include(pos);
                            if is_pen {
                                max_mult = max_mult.max((pt.pressure as f64).clamp(0.45, 1.40));
                            }
                            StrokePoint {
                                pos,
                                pressure: pt.pressure,
                            }
                        })
                        .collect();
                    dst.points = points.into();
                    dst.bounds = if bounds.is_empty() {
                        Aabb::EMPTY
                    } else {
                        bounds.expand(radius * max_mult)
                    };
                }
            } else {
                let points: Vec<StrokePoint> = orig
                    .points
                    .iter()
                    .map(|pt| StrokePoint {
                        pos: mat.apply(pt.pos),
                        pressure: pt.pressure,
                    })
                    .collect();
                self.preview
                    .push(Stroke::new(orig.id, orig.kind, orig.color, width, points));
            }
        }

        self.preview_images.clear();
        for (img, ci) in &self.orig_images {
            let mat = self.chunk_matrices_scratch[*ci];
            self.preview_images.push(self.apply_image_for_chunk(img, mat));
        }
    }

    /// Four corners of the overall transform box in world space (NW, NE, SE, SW).
    pub fn box_corners_world(&self) -> [DVec2; 4] {
        let b = self.orig_bounds;
        let corners = [
            DVec2::new(b.min.x, b.min.y),
            DVec2::new(b.max.x, b.min.y),
            DVec2::new(b.max.x, b.max.y),
            DVec2::new(b.min.x, b.max.y),
        ];
        if self.is_local_active() || (self.is_multi() && (self.spread - 1.0).abs() > 1e-9) {
            // Recompute tight world AABB around transformed chunk boxes when rotating/scaling
            // in place or spreading chunks.
            let mut total = Aabb::EMPTY;
            for quad in self.chunk_quads_world() {
                for p in quad {
                    total.include(p);
                }
            }
            if !total.is_empty() {
                return aabb_corners(total);
            }
        }
        [
            self.transform.apply_point(corners[0]),
            self.transform.apply_point(corners[1]),
            self.transform.apply_point(corners[2]),
            self.transform.apply_point(corners[3]),
        ]
    }

    /// Live transformed world-space quads (NW, NE, SE, SW) for every individual chunk.
    pub fn chunk_quads_world(&self) -> Vec<[DVec2; 4]> {
        self.orig_chunk_bounds
            .iter()
            .enumerate()
            .map(|(ci, &b)| {
                let c = aabb_corners(b);
                [
                    self.apply_point_for_chunk(ci, c[0]),
                    self.apply_point_for_chunk(ci, c[1]),
                    self.apply_point_for_chunk(ci, c[2]),
                    self.apply_point_for_chunk(ci, c[3]),
                ]
            })
            .collect()
    }

    /// Live transformed world-space centers for every individual chunk (for Local pivot markers).
    pub fn chunk_centers_world(&self) -> Vec<DVec2> {
        self.chunk_centers
            .iter()
            .enumerate()
            .map(|(ci, &c)| self.apply_point_for_chunk(ci, c))
            .collect()
    }

    /// Commits the transformed strokes and images to `doc` as a single undoable step.
    /// Returns `true` if any change was committed.
    pub fn commit(mut self, doc: &mut Document) -> bool {
        if self.is_noop() {
            return false;
        }
        self.ensure_preview();
        let stroke_ids: Vec<u64> = self.orig_strokes.iter().map(|(s, _)| s.id).collect();
        let image_ids: Vec<u64> = self.orig_images.iter().map(|(img, _)| img.id).collect();
        if image_ids.is_empty() {
            doc.commit_replace(stroke_ids, self.preview);
        } else {
            doc.commit_replace_mixed(stroke_ids, self.preview, image_ids, self.preview_images);
        }
        true
    }
}

/// Returns the four world-space corners (NW, NE, SE, SW) of an axis-aligned box.
pub fn aabb_corners(b: Aabb) -> [DVec2; 4] {
    [
        DVec2::new(b.min.x, b.min.y),
        DVec2::new(b.max.x, b.min.y),
        DVec2::new(b.max.x, b.max.y),
        DVec2::new(b.min.x, b.max.y),
    ]
}

/// Computes the padded screen-space box corners (in physical pixels) for a world AABB.
pub fn padded_screen_rect(
    bounds: Aabb,
    camera: &Camera,
    scale_factor: f64,
) -> (DVec2, DVec2) {
    let pad = BOX_PAD_PT * scale_factor.max(1.0);
    let min_px = camera.world_to_screen(bounds.min) - DVec2::splat(pad);
    let max_px = camera.world_to_screen(bounds.max) + DVec2::splat(pad);
    (min_px, max_px)
}

/// Hit-tests all transform box handles + interior in physical screen pixels (single AABB).
#[allow(dead_code)]
pub fn hit_test_handles(
    bounds: Aabb,
    camera: &Camera,
    scale_factor: f64,
    cursor_px: DVec2,
) -> Option<TransformHandle> {
    if bounds.is_empty() {
        return None;
    }
    if let Some(h) = hit_test_outer_handles_only(bounds, camera, scale_factor, cursor_px) {
        return Some(h);
    }
    let (min_px, max_px) = padded_screen_rect(bounds, camera, scale_factor);
    if cursor_px.x >= min_px.x
        && cursor_px.x <= max_px.x
        && cursor_px.y >= min_px.y
        && cursor_px.y <= max_px.y
    {
        return Some(TransformHandle::Interior);
    }
    None
}

/// Hit-tests selection handles, keeping empty space between Multi-Lasso chunks open
/// so the user can circle additional chunks right inside the overall bounding box.
pub fn hit_test_selection(
    selection: &Selection,
    multi_lasso: bool,
    camera: &Camera,
    scale_factor: f64,
    cursor_px: DVec2,
) -> Option<TransformHandle> {
    if selection.is_empty() || selection.bounds.is_empty() {
        return None;
    }
    // 1. Transform handles (Rotate, Corners, Edges) always take priority.
    if let Some(h) =
        hit_test_outer_handles_only(selection.bounds, camera, scale_factor, cursor_px)
    {
        return Some(h);
    }
    // 2. Interior hit: in Multi-Lasso (or multi-chunk), only inside an actual chunk's box!
    if (multi_lasso || selection.is_multi()) && !selection.chunks.is_empty() {
        for chunk in &selection.chunks {
            if chunk.bounds.is_empty() {
                continue;
            }
            let (min_px, max_px) = padded_screen_rect(chunk.bounds, camera, scale_factor);
            if cursor_px.x >= min_px.x
                && cursor_px.x <= max_px.x
                && cursor_px.y >= min_px.y
                && cursor_px.y <= max_px.y
            {
                return Some(TransformHandle::Interior);
            }
        }
        return None;
    }

    let (min_px, max_px) = padded_screen_rect(selection.bounds, camera, scale_factor);
    if cursor_px.x >= min_px.x
        && cursor_px.x <= max_px.x
        && cursor_px.y >= min_px.y
        && cursor_px.y <= max_px.y
    {
        return Some(TransformHandle::Interior);
    }
    None
}

fn hit_test_outer_handles_only(
    bounds: Aabb,
    camera: &Camera,
    scale_factor: f64,
    cursor_px: DVec2,
) -> Option<TransformHandle> {
    let sf = scale_factor.max(1.0);
    let hit_r = HANDLE_HIT_PT * sf;
    let stem = ROTATE_STEM_PT * sf;
    let (min_px, max_px) = padded_screen_rect(bounds, camera, scale_factor);
    let mid_x = (min_px.x + max_px.x) * 0.5;
    let mid_y = (min_px.y + max_px.y) * 0.5;

    let handles = [
        (TransformHandle::Rotate, DVec2::new(mid_x, min_px.y - stem)),
        (TransformHandle::CornerNW, DVec2::new(min_px.x, min_px.y)),
        (TransformHandle::CornerNE, DVec2::new(max_px.x, min_px.y)),
        (TransformHandle::CornerSE, DVec2::new(max_px.x, max_px.y)),
        (TransformHandle::CornerSW, DVec2::new(min_px.x, max_px.y)),
        (TransformHandle::EdgeN, DVec2::new(mid_x, min_px.y)),
        (TransformHandle::EdgeS, DVec2::new(mid_x, max_px.y)),
        (TransformHandle::EdgeE, DVec2::new(max_px.x, mid_y)),
        (TransformHandle::EdgeW, DVec2::new(min_px.x, mid_y)),
    ];

    for (handle, pos) in handles {
        if cursor_px.distance(pos) <= hit_r {
            return Some(handle);
        }
    }
    None
}

// ── Selection Actions (Atomic Undo) ──────────────────────────────────────────

/// Rotates the active selection immediately by `angle_rad` as a single undoable step,
/// respecting `multi_rotate_mode` (`Local` spins each chunk in place around its own center).
pub fn rotate_selection_instant(
    selection: &Selection,
    doc: &mut Document,
    mode: MultiRotateMode,
    angle_rad: f64,
) -> bool {
    let Some(mut session) = TransformSession::begin_slider(selection, doc, mode) else {
        return false;
    };
    session.set_angle(angle_rad);
    session.commit(doc)
}

/// Flips the active selection horizontally or vertically as a single undoable step
/// (each chunk flips around its own center in `Local` mode).
pub fn flip_selection_instant(
    selection: &Selection,
    doc: &mut Document,
    mode: MultiRotateMode,
    horizontal: bool,
) -> bool {
    let Some(mut session) = TransformSession::begin_slider(selection, doc, mode) else {
        return false;
    };
    session.set_flip(horizontal);
    session.commit(doc)
}

pub fn recolor_selection(doc: &mut Document, ids: &[u64], color: [u8; 4]) -> bool {
    let mut remove = Vec::new();
    let mut insert = Vec::new();
    for &id in ids {
        if let Some(stroke) = doc.stroke(id)
            && stroke.color != color
        {
            let mut updated = stroke.clone();
            updated.color = color;
            remove.push(id);
            insert.push(updated);
        }
    }
    if remove.is_empty() {
        return false;
    }
    doc.commit_replace(remove, insert);
    true
}

/// Builds freshly allocated group chains for duplicated `(old_id, new_id)` pairs so
/// cloned groups remain independent of the originals (while preserving nested hierarchies).
fn remap_duplicated_groups(doc: &mut Document, id_pairs: &[(u64, u64)]) -> Vec<(u64, Vec<u64>)> {
    let mut group_counts: HashMap<u64, usize> = HashMap::new();
    for &(old_id, _) in id_pairs {
        for &gid in doc.element_groups(old_id) {
            *group_counts.entry(gid).or_insert(0) += 1;
        }
    }
    if group_counts.is_empty() {
        return Vec::new();
    }
    let mut old_to_new: HashMap<u64, u64> = HashMap::new();
    let mut sorted_gids: Vec<u64> = group_counts
        .into_iter()
        .filter_map(|(gid, count)| (count >= 2).then_some(gid))
        .collect();
    sorted_gids.sort_unstable();
    for old_gid in sorted_gids {
        old_to_new.insert(old_gid, doc.alloc_group_id());
    }
    if old_to_new.is_empty() {
        return Vec::new();
    }

    let mut inherited = Vec::new();
    let mut added_refs: usize = 0;
    for &(old_id, new_id) in id_pairs {
        let new_chain: Vec<u64> = doc
            .element_groups(old_id)
            .iter()
            .filter_map(|old_gid| old_to_new.get(old_gid).copied())
            .collect();
        if !new_chain.is_empty() {
            added_refs = added_refs.saturating_add(new_chain.len());
            inherited.push((new_id, new_chain));
        }
    }
    if doc.total_group_refs().saturating_add(added_refs) > crate::document::MAX_TOTAL_GROUP_REFS {
        return Vec::new();
    }
    inherited
}

#[allow(dead_code)]
pub fn duplicate_selection(doc: &mut Document, ids: &[u64], offset: DVec2) -> Vec<u64> {
    let orig_strokes: Vec<Stroke> = ids
        .iter()
        .filter_map(|&id| doc.stroke(id).cloned())
        .collect();
    let orig_images: Vec<CanvasImage> = ids
        .iter()
        .filter_map(|&id| doc.image(id).cloned())
        .collect();
    let mut clones = Vec::with_capacity(orig_strokes.len());
    let mut img_clones = Vec::with_capacity(orig_images.len());
    let mut new_ids = Vec::with_capacity(orig_strokes.len() + orig_images.len());
    let mut id_pairs = Vec::with_capacity(orig_strokes.len() + orig_images.len());
    for stroke in orig_strokes {
        let old_id = stroke.id;
        let new_id = doc.alloc_id();
        let points: Vec<StrokePoint> = stroke
            .points
            .into_iter()
            .map(|pt| StrokePoint {
                pos: pt.pos + offset,
                pressure: pt.pressure,
            })
            .collect();
        clones.push(Stroke::new(
            new_id,
            stroke.kind,
            stroke.color,
            stroke.width,
            points,
        ));
        new_ids.push(new_id);
        id_pairs.push((old_id, new_id));
    }
    for img in orig_images {
        let old_id = img.id;
        let new_id = doc.alloc_id();
        img_clones.push(CanvasImage::new(
            new_id,
            img.data,
            img.center + offset,
            img.half_u,
            img.half_v,
        ));
        new_ids.push(new_id);
        id_pairs.push((old_id, new_id));
    }
    let inherited_groups = remap_duplicated_groups(doc, &id_pairs);
    if !clones.is_empty() || !img_clones.is_empty() {
        doc.commit_replace_mixed_with_groups(
            Vec::new(),
            clones,
            Vec::new(),
            img_clones,
            inherited_groups,
        );
    }
    new_ids
}

/// Duplicates a selection while preserving both its multi-chunk grouping and document groups!
pub fn duplicate_selection_chunks(
    doc: &mut Document,
    selection: &Selection,
    offset: DVec2,
) -> Vec<Vec<u64>> {
    let mut clones = Vec::new();
    let mut img_clones = Vec::new();
    let mut id_pairs = Vec::new();
    let mut new_chunks = Vec::with_capacity(selection.chunks.len());

    for chunk in &selection.chunks {
        let mut chunk_new_ids = Vec::with_capacity(chunk.ids.len());
        for &id in chunk.ids.iter() {
            if let Some(stroke) = doc.stroke(id).cloned() {
                let new_id = doc.alloc_id();
                let points: Vec<StrokePoint> = stroke
                    .points
                    .into_iter()
                    .map(|pt| StrokePoint {
                        pos: pt.pos + offset,
                        pressure: pt.pressure,
                    })
                    .collect();
                clones.push(Stroke::new(
                    new_id,
                    stroke.kind,
                    stroke.color,
                    stroke.width,
                    points,
                ));
                chunk_new_ids.push(new_id);
                id_pairs.push((id, new_id));
            } else if let Some(img) = doc.image(id).cloned() {
                let new_id = doc.alloc_id();
                img_clones.push(CanvasImage::new(
                    new_id,
                    img.data,
                    img.center + offset,
                    img.half_u,
                    img.half_v,
                ));
                chunk_new_ids.push(new_id);
                id_pairs.push((id, new_id));
            }
        }
        if !chunk_new_ids.is_empty() {
            new_chunks.push(chunk_new_ids);
        }
    }

    let inherited_groups = remap_duplicated_groups(doc, &id_pairs);
    if !clones.is_empty() || !img_clones.is_empty() {
        doc.commit_replace_mixed_with_groups(
            Vec::new(),
            clones,
            Vec::new(),
            img_clones,
            inherited_groups,
        );
    }
    new_chunks
}

pub fn delete_selection(doc: &mut Document, ids: &[u64]) -> bool {
    if ids.is_empty() {
        return false;
    }
    let mut stroke_ids = Vec::new();
    let mut image_ids = Vec::new();
    for &id in ids {
        if doc.stroke(id).is_some() {
            stroke_ids.push(id);
        } else if doc.image(id).is_some() {
            image_ids.push(id);
        }
    }
    if stroke_ids.is_empty() && image_ids.is_empty() {
        return false;
    }
    if image_ids.is_empty() {
        doc.commit_remove(stroke_ids);
    } else {
        doc.commit_replace_mixed(stroke_ids, Vec::new(), image_ids, Vec::new());
    }
    true
}

// ── R-Tree Powered Lasso Hit-Testing ─────────────────────────────────────────

#[allow(dead_code)]
pub fn select_by_freeform(doc: &Document, poly: &[DVec2]) -> Vec<u64> {
    select_by_freeform_mode(doc, poly, LassoHitMode::Partial)
}

struct PolyEdge {
    a: DVec2,
    b: DVec2,
    min_x: f64,
    max_x: f64,
    min_y: f64,
    max_y: f64,
}

/// Exact horizontal y-strip index over a freeform lasso polygon's edges.
/// Gives bit-for-bit identical ray-casting and segment-intersection results to the brute-force
/// O(E) scan while cutting per-point / per-segment work to O(E / buckets).
struct LassoPolygon<'a> {
    poly: &'a [DVec2],
    bounds: Aabb,
    edges: Vec<PolyEdge>,
    buckets: Vec<Vec<usize>>,
    inv_strip_h: f64,
}

impl<'a> LassoPolygon<'a> {
    fn new(poly: &'a [DVec2]) -> Self {
        let mut bounds = Aabb::EMPTY;
        for &p in poly {
            bounds.include(p);
        }
        let n = poly.len();
        let mut edges = Vec::with_capacity(n);
        for i in 0..n {
            let a = poly[i];
            let b = poly[(i + 1) % n];
            edges.push(PolyEdge {
                a,
                b,
                min_x: a.x.min(b.x),
                max_x: a.x.max(b.x),
                min_y: a.y.min(b.y),
                max_y: a.y.max(b.y),
            });
        }
        let height = bounds.max.y - bounds.min.y;
        let num_buckets = if height > 1e-9 {
            (n / 4).clamp(1, 64)
        } else {
            1
        };
        let inv_strip_h = if num_buckets > 1 {
            num_buckets as f64 / height
        } else {
            0.0
        };
        let mut buckets = vec![Vec::new(); num_buckets];
        let max_b = num_buckets - 1;
        for (idx, e) in edges.iter().enumerate() {
            let b0 = (((e.min_y - bounds.min.y) * inv_strip_h).floor() as isize).clamp(0, max_b as isize) as usize;
            let b1 = (((e.max_y - bounds.min.y) * inv_strip_h).floor() as isize).clamp(0, max_b as isize) as usize;
            for bucket in &mut buckets[b0..=b1] {
                bucket.push(idx);
            }
        }
        Self {
            poly,
            bounds,
            edges,
            buckets,
            inv_strip_h,
        }
    }

    #[inline]
    fn bucket_for_y(&self, y: f64) -> usize {
        if self.buckets.len() == 1 {
            return 0;
        }
        (((y - self.bounds.min.y) * self.inv_strip_h).floor() as isize)
            .clamp(0, (self.buckets.len() - 1) as isize) as usize
    }

    #[inline]
    fn contains_point(&self, p: DVec2) -> bool {
        if p.x < self.bounds.min.x
            || p.x > self.bounds.max.x
            || p.y < self.bounds.min.y
            || p.y > self.bounds.max.y
        {
            return false;
        }
        let mut inside = false;
        for &ei in &self.buckets[self.bucket_for_y(p.y)] {
            let e = &self.edges[ei];
            if (e.a.y > p.y) != (e.b.y > p.y) {
                let x_cross = e.a.x + (p.y - e.a.y) * (e.b.x - e.a.x) / (e.b.y - e.a.y);
                if p.x < x_cross {
                    inside = !inside;
                }
            }
        }
        inside
    }

    #[inline]
    fn intersects_segment(&self, a1: DVec2, a2: DVec2) -> bool {
        let min_x = a1.x.min(a2.x);
        let max_x = a1.x.max(a2.x);
        let min_y = a1.y.min(a2.y);
        let max_y = a1.y.max(a2.y);
        if max_x < self.bounds.min.x
            || min_x > self.bounds.max.x
            || max_y < self.bounds.min.y
            || min_y > self.bounds.max.y
        {
            return false;
        }
        let b0 = self.bucket_for_y(min_y);
        let b1 = self.bucket_for_y(max_y);
        for bucket in &self.buckets[b0..=b1] {
            for &ei in bucket {
                let e = &self.edges[ei];
                if e.max_x >= min_x
                    && e.min_x <= max_x
                    && e.max_y >= min_y
                    && e.min_y <= max_y
                    && segments_intersect(a1, a2, e.a, e.b)
                {
                    return true;
                }
            }
        }
        false
    }

    fn hits_stroke(&self, stroke: &Stroke, mode: LassoHitMode) -> bool {
        if self.poly.len() < 3 || stroke.points.is_empty() {
            return false;
        }
        if mode == LassoHitMode::Full {
            if !stroke.points.iter().all(|pt| self.contains_point(pt.pos)) {
                return false;
            }
            for seg in stroke.points.windows(2) {
                if self.intersects_segment(seg[0].pos, seg[1].pos) {
                    return false;
                }
            }
            return true;
        }
        if stroke.points.iter().any(|pt| self.contains_point(pt.pos)) {
            return true;
        }
        for seg in stroke.points.windows(2) {
            if self.intersects_segment(seg[0].pos, seg[1].pos) {
                return true;
            }
        }
        false
    }

    fn hits_image(&self, img: &CanvasImage, mode: LassoHitMode) -> bool {
        if self.poly.len() < 3 {
            return false;
        }
        let corners = img.corners();
        if mode == LassoHitMode::Full {
            if !corners.iter().all(|&c| self.contains_point(c)) {
                return false;
            }
            for i in 0..4 {
                if self.intersects_segment(corners[i], corners[(i + 1) % 4]) {
                    return false;
                }
            }
            return true;
        }
        if corners.iter().any(|&c| self.contains_point(c)) {
            return true;
        }
        if self.poly.iter().any(|&p| img.contains_point(p)) {
            return true;
        }
        for i in 0..4 {
            if self.intersects_segment(corners[i], corners[(i + 1) % 4]) {
                return true;
            }
        }
        false
    }
}

pub fn select_by_freeform_mode(doc: &Document, poly: &[DVec2], mode: LassoHitMode) -> Vec<u64> {
    if poly.len() < 3 {
        return Vec::new();
    }
    let indexed = LassoPolygon::new(poly);
    let mut candidates = Vec::new();
    doc.query_visible(indexed.bounds, &mut candidates);
    candidates.retain(|&id| {
        doc.stroke(id)
            .is_some_and(|s| indexed.hits_stroke(s, mode))
    });

    let mut img_candidates = Vec::new();
    doc.query_visible_images(indexed.bounds, &mut img_candidates);
    img_candidates.retain(|&id| {
        doc.image(id)
            .is_some_and(|img| indexed.hits_image(img, mode))
    });

    candidates.extend(img_candidates);
    candidates.sort_unstable();
    candidates
}

pub fn select_by_box(doc: &Document, rect: Aabb) -> Vec<u64> {
    select_by_box_mode(doc, rect, LassoHitMode::Partial)
}

pub fn select_by_box_mode(doc: &Document, rect: Aabb, mode: LassoHitMode) -> Vec<u64> {
    if rect.is_empty() {
        return Vec::new();
    }
    let mut candidates = Vec::new();
    doc.query_visible(rect, &mut candidates);
    candidates.retain(|&id| {
        doc.stroke(id)
            .is_some_and(|s| stroke_hits_box_mode(s, rect, mode))
    });

    let mut img_candidates = Vec::new();
    doc.query_visible_images(rect, &mut img_candidates);
    img_candidates.retain(|&id| {
        doc.image(id)
            .is_some_and(|img| image_hits_box_mode(img, rect, mode))
    });

    candidates.extend(img_candidates);
    candidates.sort_unstable();
    candidates
}

/// Picks the topmost stroke within `hit_radius` of `world_pt` (preferring Pen over Highlighter
/// to match the renderer's layer stacking, then descending ID), or if no stroke was hit, the
/// topmost pasted image containing `world_pt`.
pub fn select_at_point(doc: &Document, world_pt: DVec2, hit_radius: f64) -> Option<u64> {
    let query = Aabb::from_corners(world_pt, world_pt).expand(hit_radius);
    let mut candidates = Vec::new();
    doc.query_visible(query, &mut candidates);
    candidates.sort_unstable_by(|a, b| {
        let rank = |id: u64| match doc.stroke(id).map(|s| s.kind) {
            Some(InkKind::Pen) => 1u8,
            _ => 0u8,
        };
        rank(*b).cmp(&rank(*a)).then_with(|| b.cmp(a))
    });
    if let Some(id) = candidates.into_iter().find(|&id| {
        doc.stroke(id)
            .is_some_and(|s| stroke_near_point(s, world_pt, hit_radius))
    }) {
        return Some(id);
    }
    let mut img_candidates = Vec::new();
    doc.query_visible_images(query, &mut img_candidates);
    img_candidates.sort_unstable_by(|a, b| b.cmp(a)); // topmost first
    img_candidates
        .into_iter()
        .find(|&id| doc.image(id).is_some_and(|img| img.contains_point(world_pt)))
}

// ── Closed-Shape "Lite Container" Selection (Double-Tap Helper) ──────────────

fn stroke_closed_polygon(stroke: &Stroke) -> Option<Vec<DVec2>> {
    if stroke.points.len() < 4 {
        return None;
    }
    let size = stroke.bounds.max - stroke.bounds.min;
    let min_dim = stroke.width * 2.5;
    if size.x <= min_dim || size.y <= min_dim {
        return None;
    }
    let diag = size.length();
    let first = stroke.points.first()?.pos;
    let last = stroke.points.last()?.pos;
    let max_gap = (diag * 0.25).max(stroke.width * 3.0);
    if first.distance(last) > max_gap {
        return None;
    }

    let mut poly: Vec<DVec2> = stroke.points.iter().map(|pt| pt.pos).collect();
    if poly.len() >= 4 && first.distance(last) < 1e-6 {
        poly.pop();
    }
    if poly.len() < 3 {
        return None;
    }

    let area = polygon_area(&poly).abs();
    let bbox_area = size.x * size.y;
    if area < bbox_area * 0.15 {
        return None;
    }
    Some(poly)
}

/// Returns true when `stroke` forms a closed shape (Quick Shape Box/Diamond/Circle, or a
/// hand-drawn closed loop enclosing meaningful area).
pub fn is_closed_shape_stroke(stroke: &Stroke) -> bool {
    stroke_closed_polygon(stroke).is_some()
}

/// Given a closed shape stroke `shape_id`, returns `shape_id` plus every stroke and image
/// enclosed inside it (using a ≥65% inside-point heuristic so slightly border-grazing
/// handwriting is captured while outgoing connector arrows are ignored).
pub fn select_closed_shape_contents(doc: &Document, shape_id: u64) -> Option<Vec<u64>> {
    let shape = doc.stroke(shape_id)?;
    let poly = stroke_closed_polygon(shape)?;
    let shape_area = polygon_area(&poly).abs();

    let mut candidates = Vec::new();
    doc.query_visible(shape.bounds, &mut candidates);

    let mut result = vec![shape_id];
    for id in candidates {
        if id == shape_id {
            continue;
        }
        let Some(s) = doc.stroke(id) else {
            continue;
        };
        if s.points.is_empty() {
            continue;
        }
        let inside_count = s
            .points
            .iter()
            .filter(|pt| point_in_polygon(pt.pos, &poly))
            .count();
        // Capture strokes mostly inside the shape (handles border-grazing handwriting,
        // while rejecting arrows/connectors running outside the box).
        if inside_count * 100 >= s.points.len() * 65 {
            result.push(id);
        }
    }

    let mut img_candidates = Vec::new();
    doc.query_visible_images(shape.bounds, &mut img_candidates);
    for id in img_candidates {
        let Some(img) = doc.image(id) else {
            continue;
        };
        let img_size = img.bounds.max - img.bounds.min;
        let img_area = img_size.x * img_size.y;
        if point_in_polygon(img.center, &poly) && img_area <= shape_area * 1.15 {
            result.push(id);
        }
    }

    result.sort_unstable();
    result.dedup();
    Some(result)
}

/// Finds the smallest closed shape enclosing `world_pt` (so double-tapping empty space
/// *inside* a box/circle also selects that shape + all its contents).
pub fn find_enclosing_closed_shape(doc: &Document, world_pt: DVec2) -> Option<u64> {
    let query = Aabb::from_corners(world_pt, world_pt);
    let mut candidates = Vec::new();
    doc.query_visible(query, &mut candidates);

    let mut best: Option<(u64, f64)> = None;
    for id in candidates {
        let Some(s) = doc.stroke(id) else {
            continue;
        };
        let Some(poly) = stroke_closed_polygon(s) else {
            continue;
        };
        if point_in_polygon(world_pt, &poly) {
            let area = polygon_area(&poly).abs();
            if best.is_none_or(|(_, best_area)| area < best_area) {
                best = Some((id, area));
            }
        }
    }
    best.map(|(id, _)| id)
}

fn polygon_area(poly: &[DVec2]) -> f64 {
    if poly.len() < 3 {
        return 0.0;
    }
    let mut sum = 0.0;
    let n = poly.len();
    for i in 0..n {
        let a = poly[i];
        let b = poly[(i + 1) % n];
        sum += a.x * b.y - b.x * a.y;
    }
    0.5 * sum
}

#[allow(dead_code)]
pub fn image_hits_polygon(img: &CanvasImage, poly: &[DVec2]) -> bool {
    image_hits_polygon_mode(img, poly, LassoHitMode::Partial)
}

pub fn image_hits_polygon_mode(img: &CanvasImage, poly: &[DVec2], mode: LassoHitMode) -> bool {
    if poly.len() < 3 {
        return false;
    }
    let corners = img.corners();
    if mode == LassoHitMode::Full {
        if !corners.iter().all(|&c| point_in_polygon(c, poly)) {
            return false;
        }
        let n = poly.len();
        for i in 0..4 {
            let a1 = corners[i];
            let a2 = corners[(i + 1) % 4];
            for j in 0..n {
                if segments_intersect(a1, a2, poly[j], poly[(j + 1) % n]) {
                    return false;
                }
            }
        }
        return true;
    }
    if corners.iter().any(|&c| point_in_polygon(c, poly)) {
        return true;
    }
    if poly.iter().any(|&p| img.contains_point(p)) {
        return true;
    }
    let n = poly.len();
    for i in 0..4 {
        let a1 = corners[i];
        let a2 = corners[(i + 1) % 4];
        for j in 0..n {
            if segments_intersect(a1, a2, poly[j], poly[(j + 1) % n]) {
                return true;
            }
        }
    }
    false
}

#[allow(dead_code)]
pub fn image_hits_box(img: &CanvasImage, rect: Aabb) -> bool {
    image_hits_box_mode(img, rect, LassoHitMode::Partial)
}

pub fn image_hits_box_mode(img: &CanvasImage, rect: Aabb, mode: LassoHitMode) -> bool {
    let rect_corners = aabb_corners(rect);
    let img_corners = img.corners();
    let in_rect = |p: DVec2| {
        p.x >= rect.min.x && p.x <= rect.max.x && p.y >= rect.min.y && p.y <= rect.max.y
    };
    if mode == LassoHitMode::Full {
        return img_corners.iter().all(|&c| in_rect(c));
    }
    if img_corners.iter().any(|&c| in_rect(c)) {
        return true;
    }
    if rect_corners.iter().any(|&c| img.contains_point(c)) {
        return true;
    }
    for i in 0..4 {
        let a1 = img_corners[i];
        let a2 = img_corners[(i + 1) % 4];
        for j in 0..4 {
            if segments_intersect(a1, a2, rect_corners[j], rect_corners[(j + 1) % 4]) {
                return true;
            }
        }
    }
    false
}

pub fn stroke_near_point(stroke: &Stroke, p: DVec2, hit_radius: f64) -> bool {
    let thresh = hit_radius + stroke.width * 0.5;
    match stroke.points.as_ref() {
        [] => false,
        [only] => only.pos.distance(p) <= thresh,
        pts => pts
            .windows(2)
            .any(|w| point_segment_distance(p, w[0].pos, w[1].pos) <= thresh),
    }
}

#[allow(dead_code)]
pub fn stroke_hits_polygon(stroke: &Stroke, poly: &[DVec2]) -> bool {
    stroke_hits_polygon_mode(stroke, poly, LassoHitMode::Partial)
}

pub fn stroke_hits_polygon_mode(stroke: &Stroke, poly: &[DVec2], mode: LassoHitMode) -> bool {
    if poly.len() < 3 || stroke.points.is_empty() {
        return false;
    }
    if mode == LassoHitMode::Full {
        if !stroke.points.iter().all(|pt| point_in_polygon(pt.pos, poly)) {
            return false;
        }
        // Reject if any stroke segment exits a concave polygon even when its vertices lie inside.
        let n = poly.len();
        for seg in stroke.points.windows(2) {
            let (a1, a2) = (seg[0].pos, seg[1].pos);
            for i in 0..n {
                if segments_intersect(a1, a2, poly[i], poly[(i + 1) % n]) {
                    return false;
                }
            }
        }
        return true;
    }
    if stroke.points.iter().any(|pt| point_in_polygon(pt.pos, poly)) {
        return true;
    }
    // Also select if any stroke segment crosses any polygon edge.
    let n = poly.len();
    for seg in stroke.points.windows(2) {
        let (a1, a2) = (seg[0].pos, seg[1].pos);
        for i in 0..n {
            let b1 = poly[i];
            let b2 = poly[(i + 1) % n];
            if segments_intersect(a1, a2, b1, b2) {
                return true;
            }
        }
    }
    false
}

#[allow(dead_code)]
pub fn stroke_hits_box(stroke: &Stroke, rect: Aabb) -> bool {
    stroke_hits_box_mode(stroke, rect, LassoHitMode::Partial)
}

pub fn stroke_hits_box_mode(stroke: &Stroke, rect: Aabb, mode: LassoHitMode) -> bool {
    if stroke.points.is_empty() {
        return false;
    }
    let in_rect = |p: DVec2| {
        p.x >= rect.min.x && p.x <= rect.max.x && p.y >= rect.min.y && p.y <= rect.max.y
    };
    if mode == LassoHitMode::Full {
        return stroke.points.iter().all(|pt| in_rect(pt.pos));
    }
    if stroke.points.iter().any(|pt| in_rect(pt.pos)) {
        return true;
    }
    let corners = aabb_corners(rect);
    for seg in stroke.points.windows(2) {
        let (a1, a2) = (seg[0].pos, seg[1].pos);
        for i in 0..4 {
            if segments_intersect(a1, a2, corners[i], corners[(i + 1) % 4]) {
                return true;
            }
        }
    }
    false
}

/// Even-odd ray-casting point-in-polygon test.
pub fn point_in_polygon(p: DVec2, poly: &[DVec2]) -> bool {
    let mut inside = false;
    let n = poly.len();
    if n < 3 {
        return false;
    }
    let mut j = n - 1;
    for i in 0..n {
        let pi = poly[i];
        let pj = poly[j];
        let crosses_y = (pi.y > p.y) != (pj.y > p.y);
        if crosses_y {
            let x_intersect = pi.x + (p.y - pi.y) * (pj.x - pi.x) / (pj.y - pi.y);
            if p.x < x_intersect {
                inside = !inside;
            }
        }
        j = i;
    }
    inside
}

/// True when closed segments `a1..a2` and `b1..b2` intersect.
pub fn segments_intersect(a1: DVec2, a2: DVec2, b1: DVec2, b2: DVec2) -> bool {
    fn orient(a: DVec2, b: DVec2, c: DVec2) -> f64 {
        (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x)
    }
    fn on_seg(a: DVec2, b: DVec2, p: DVec2) -> bool {
        p.x >= a.x.min(b.x) - 1e-9
            && p.x <= a.x.max(b.x) + 1e-9
            && p.y >= a.y.min(b.y) - 1e-9
            && p.y <= a.y.max(b.y) + 1e-9
    }

    let o1 = orient(a1, a2, b1);
    let o2 = orient(a1, a2, b2);
    let o3 = orient(b1, b2, a1);
    let o4 = orient(b1, b2, a2);

    if (o1 > 0.0) != (o2 > 0.0) && (o3 > 0.0) != (o4 > 0.0) {
        return true;
    }
    if o1.abs() < 1e-9 && on_seg(a1, a2, b1) {
        return true;
    }
    if o2.abs() < 1e-9 && on_seg(a1, a2, b2) {
        return true;
    }
    if o3.abs() < 1e-9 && on_seg(b1, b2, a1) {
        return true;
    }
    if o4.abs() < 1e-9 && on_seg(b1, b2, a2) {
        return true;
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ink::InkKind;
    use crate::shapes::{ShapeKind, build_shape_points};

    fn add_line(doc: &mut Document, a: DVec2, b: DVec2) -> u64 {
        let id = doc.alloc_id();
        doc.commit_add(vec![Stroke::from_positions(
            id,
            InkKind::Pen,
            [255; 4],
            2.0,
            &[a, b],
        )]);
        id
    }

    #[test]
    fn freeform_lasso_partial_vs_full_enclosure() {
        let mut doc = Document::new();
        let inside = add_line(&mut doc, DVec2::new(20.0, 20.0), DVec2::new(40.0, 40.0));
        let crossing = add_line(&mut doc, DVec2::new(-50.0, 50.0), DVec2::new(150.0, 50.0));
        let outside = add_line(&mut doc, DVec2::new(200.0, 200.0), DVec2::new(250.0, 250.0));

        let square = vec![
            DVec2::new(0.0, 0.0),
            DVec2::new(100.0, 0.0),
            DVec2::new(100.0, 100.0),
            DVec2::new(0.0, 100.0),
        ];
        let partial = select_by_freeform_mode(&doc, &square, LassoHitMode::Partial);
        assert_eq!(partial, vec![inside, crossing]);
        assert!(!partial.contains(&outside));

        let full = select_by_freeform_mode(&doc, &square, LassoHitMode::Full);
        assert_eq!(full, vec![inside], "Full mode must skip crossing connector arrows");
    }

    #[test]
    fn box_lasso_selects_correctly() {
        let mut doc = Document::new();
        let a = add_line(&mut doc, DVec2::new(10.0, 10.0), DVec2::new(20.0, 20.0));
        let crossing = add_line(&mut doc, DVec2::new(30.0, 30.0), DVec2::new(120.0, 30.0));
        let _b = add_line(&mut doc, DVec2::new(300.0, 300.0), DVec2::new(320.0, 320.0));

        let rect = Aabb::from_corners(DVec2::ZERO, DVec2::splat(50.0));
        assert_eq!(select_by_box(&doc, rect), vec![a, crossing]);
        assert_eq!(select_by_box_mode(&doc, rect, LassoHitMode::Full), vec![a]);
    }

    #[test]
    fn multi_lasso_chunks_incremental_undo_redo_and_subtract() {
        let mut doc = Document::new();
        let a = add_line(&mut doc, DVec2::new(0.0, 0.0), DVec2::new(20.0, 0.0));
        let b = add_line(&mut doc, DVec2::new(100.0, 0.0), DVec2::new(120.0, 0.0));
        let c = add_line(&mut doc, DVec2::new(200.0, 0.0), DVec2::new(220.0, 0.0));

        let mut sel = Selection::default();
        assert!(sel.push_chunk(vec![a], &doc));
        assert!(sel.push_chunk(vec![b], &doc));
        assert!(sel.push_chunk(vec![c], &doc));
        assert_eq!(sel.chunk_count(), 3);
        assert_eq!(sel.ids, vec![a, b, c]);

        // Undo last loop drops only chunk C.
        assert!(sel.undo_step(&doc));
        assert_eq!(sel.chunk_count(), 2);
        assert_eq!(sel.ids, vec![a, b]);

        // Redo restores chunk C.
        assert!(sel.redo_step(&doc));
        assert_eq!(sel.chunk_count(), 3);
        assert_eq!(sel.ids, vec![a, b, c]);

        // Alt-subtract removes B cleanly and is itself undoable.
        assert!(sel.subtract(&[b], &doc));
        assert_eq!(sel.chunk_count(), 2);
        assert_eq!(sel.ids, vec![a, c]);
        assert!(sel.undo_step(&doc));
        assert_eq!(sel.chunk_count(), 3);

        // Undoable clear lets Ctrl+Z recover all circled chunks cleanly.
        sel.clear_undoable();
        assert!(sel.is_empty());
        assert!(sel.undo_step(&doc));
        assert_eq!(sel.chunk_count(), 3);
        assert_eq!(sel.ids, vec![a, b, c]);
    }

    #[test]
    fn concave_full_enclosure_rejects_crossing_straight_arrow() {
        let mut doc = Document::new();
        // C-shaped concave polygon opening to the right:
        // top arm x:[0..100], y:[0..20]; spine x:[0..20], y:[0..100]; bottom arm x:[0..100], y:[80..100].
        let c_poly = vec![
            DVec2::new(0.0, 0.0),
            DVec2::new(100.0, 0.0),
            DVec2::new(100.0, 20.0),
            DVec2::new(20.0, 20.0),
            DVec2::new(20.0, 80.0),
            DVec2::new(100.0, 80.0),
            DVec2::new(100.0, 100.0),
            DVec2::new(0.0, 100.0),
        ];
        // Straight 2-point arrow bridging top arm (80,10) to bottom arm (80,90):
        // both endpoints are inside, but the segment cuts across empty exterior x=80, y=20..80!
        let bridging_arrow = add_line(&mut doc, DVec2::new(80.0, 10.0), DVec2::new(80.0, 90.0));
        // Label fully inside the top arm.
        let inside_label = add_line(&mut doc, DVec2::new(30.0, 10.0), DVec2::new(70.0, 10.0));

        let full = select_by_freeform_mode(&doc, &c_poly, LassoHitMode::Full);
        assert_eq!(
            full,
            vec![inside_label],
            "Full mode must reject straight strokes that cut outside a concave loop"
        );
        let partial = select_by_freeform_mode(&doc, &c_poly, LassoHitMode::Partial);
        assert!(partial.contains(&bridging_arrow));
        assert!(partial.contains(&inside_label));
    }

    #[test]
    fn multi_lasso_local_in_place_rotate_scale_flip_keeps_chunk_centers_fixed() {
        let mut doc = Document::new();
        // Two asymmetric L-shaped labels placed far apart at (-200, 0) and (+200, 50),
        // plus an unselected connector arrow between them.
        let label_a = doc.alloc_id();
        doc.commit_add(vec![Stroke::from_positions(
            label_a,
            InkKind::Pen,
            [255; 4],
            2.0,
            &[
                DVec2::new(-220.0, -10.0),
                DVec2::new(-180.0, -10.0),
                DVec2::new(-180.0, 10.0),
            ],
        )]);
        let label_b = doc.alloc_id();
        doc.commit_add(vec![Stroke::from_positions(
            label_b,
            InkKind::Pen,
            [255; 4],
            2.0,
            &[
                DVec2::new(180.0, 40.0),
                DVec2::new(220.0, 40.0),
                DVec2::new(220.0, 60.0),
            ],
        )]);
        let arrow = add_line(&mut doc, DVec2::new(-160.0, 0.0), DVec2::new(160.0, 50.0));

        let mut sel = Selection::default();
        sel.push_chunk(vec![label_a], &doc);
        sel.push_chunk(vec![label_b], &doc);
        let orig_center_a = sel.chunks[0].center();
        let orig_center_b = sel.chunks[1].center();

        // 1. Rotate 180 deg in place (Ahmni's signature branch-label fix):
        assert!(rotate_selection_instant(
            &sel,
            &mut doc,
            MultiRotateMode::Local,
            std::f64::consts::PI,
        ));
        sel.sync_with_doc(&doc);
        assert!(
            (sel.chunks[0].center() - orig_center_a).length() < 1e-6,
            "Label A center must stay fixed during Local 180° rotate"
        );
        assert!(
            (sel.chunks[1].center() - orig_center_b).length() < 1e-6,
            "Label B center must stay fixed during Local 180° rotate"
        );
        // First point of label_a (-220, -10) should now be at (-180, +10) around center (-200, 0).
        let sa = doc.stroke(label_a).unwrap();
        assert!((sa.points[0].pos - DVec2::new(-180.0, 10.0)).length() < 1e-6);
        // Unselected arrow is untouched.
        assert_eq!(doc.stroke(arrow).unwrap().points[0].pos, DVec2::new(-160.0, 0.0));

        // Single undo restores both labels atomically!
        assert!(doc.undo());
        assert!((doc.stroke(label_a).unwrap().points[0].pos - DVec2::new(-220.0, -10.0)).length() < 1e-6);

        // 2. Scale 2x in place around each chunk's own center:
        sel.sync_with_doc(&doc);
        let mut s_sess = TransformSession::begin_slider(&sel, &doc, MultiRotateMode::Local).unwrap();
        s_sess.set_uniform_scale(2.0);
        assert!(s_sess.commit(&mut doc));
        sel.sync_with_doc(&doc);
        assert!((sel.chunks[0].center() - orig_center_a).length() < 1e-6);
        assert!((sel.chunks[1].center() - orig_center_b).length() < 1e-6);
        assert!((doc.stroke(label_a).unwrap().width - 4.0).abs() < 1e-6);

        // 3. Flip H in place preserves centers and stroke width:
        assert!(flip_selection_instant(&sel, &mut doc, MultiRotateMode::Local, true));
        sel.sync_with_doc(&doc);
        assert!((sel.chunks[0].center() - orig_center_a).length() < 1e-6);
        assert!((sel.chunks[1].center() - orig_center_b).length() < 1e-6);
        assert!((doc.stroke(label_a).unwrap().width - 4.0).abs() < 1e-6);
    }

    #[test]
    fn multi_lasso_orbit_keeps_chunks_upright_and_spread_preserves_size() {
        let mut doc = Document::new();
        // Two horizontal strokes symmetrically placed at x=-100 and x=+100, y=0.
        let left = add_line(&mut doc, DVec2::new(-110.0, 0.0), DVec2::new(-90.0, 0.0));
        let right = add_line(&mut doc, DVec2::new(90.0, 0.0), DVec2::new(110.0, 0.0));

        let mut sel = Selection::default();
        sel.push_chunk(vec![left], &doc);
        sel.push_chunk(vec![right], &doc);

        // Orbit by +90 degrees around origin:
        // left chunk center (-100, 0) -> (0, -100), right chunk center (100, 0) -> (0, 100),
        // while BOTH strokes stay horizontal (dy == 0)!
        let mut session =
            TransformSession::begin_wheel(&sel, &doc, MultiRotateMode::Orbit).unwrap();
        session.apply_wheel_rotate(std::f64::consts::FRAC_PI_2);
        assert!(session.commit(&mut doc));

        let s_left = doc.stroke(left).unwrap();
        let s_right = doc.stroke(right).unwrap();
        let left_dir = s_left.points[1].pos - s_left.points[0].pos;
        let right_dir = s_right.points[1].pos - s_right.points[0].pos;
        assert!(left_dir.y.abs() < 1e-6, "Orbit must keep left chunk horizontal");
        assert!(right_dir.y.abs() < 1e-6, "Orbit must keep right chunk horizontal");
        assert!((left_dir.x - 20.0).abs() < 1e-6);
        let left_mid = (s_left.points[0].pos + s_left.points[1].pos) * 0.5;
        let right_mid = (s_right.points[0].pos + s_right.points[1].pos) * 0.5;
        assert!((left_mid - DVec2::new(0.0, -100.0)).length() < 1e-6);
        assert!((right_mid - DVec2::new(0.0, 100.0)).length() < 1e-6);

        // Spread by 2x moves chunks to y=-200 and y=+200 without changing stroke length (20.0) or width (2.0).
        sel.sync_with_doc(&doc);
        let mut sp_session =
            TransformSession::begin_wheel(&sel, &doc, MultiRotateMode::Orbit).unwrap();
        sp_session.apply_wheel_spread(2.0);
        assert!(sp_session.commit(&mut doc));

        let s_left = doc.stroke(left).unwrap();
        let left_mid = (s_left.points[0].pos + s_left.points[1].pos) * 0.5;
        assert!((left_mid - DVec2::new(0.0, -200.0)).length() < 1e-6);
        assert!(((s_left.points[1].pos - s_left.points[0].pos).length() - 20.0).abs() < 1e-6);
        assert!((s_left.width - 2.0).abs() < 1e-6);
    }

    #[test]
    fn closed_shape_double_tap_selects_contents_and_skips_outgoing_arrows() {
        let mut doc = Document::new();
        let box_pts = build_shape_points(
            ShapeKind::Box,
            DVec2::new(0.0, 0.0),
            DVec2::new(100.0, 80.0),
            2.0,
            false,
        );
        let box_id = doc.alloc_id();
        doc.commit_add(vec![Stroke::from_positions(
            box_id,
            InkKind::Pen,
            [255; 4],
            2.0,
            &box_pts,
        )]);

        let note_inside = add_line(&mut doc, DVec2::new(20.0, 30.0), DVec2::new(80.0, 30.0));
        // Outgoing arrow starting on box edge and pointing far outside
        let arrow_pts = build_shape_points(
            ShapeKind::Arrow,
            DVec2::new(98.0, 40.0),
            DVec2::new(260.0, 40.0),
            2.0,
            false,
        );
        let arrow_id = doc.alloc_id();
        doc.commit_add(vec![Stroke::from_positions(
            arrow_id,
            InkKind::Pen,
            [255; 4],
            2.0,
            &arrow_pts,
        )]);

        assert!(is_closed_shape_stroke(doc.stroke(box_id).unwrap()));
        assert!(!is_closed_shape_stroke(doc.stroke(arrow_id).unwrap()));
        assert!(!is_closed_shape_stroke(doc.stroke(note_inside).unwrap()));

        let contents = select_closed_shape_contents(&doc, box_id).unwrap();
        assert_eq!(contents, vec![box_id, note_inside]);
        assert!(!contents.contains(&arrow_id));

        // Double-tapping empty space inside the box finds it too.
        assert_eq!(
            find_enclosing_closed_shape(&doc, DVec2::new(50.0, 60.0)),
            Some(box_id)
        );
    }

    #[test]
    fn transform_move_resize_stretch_rotate_and_undo() {
        let mut doc = Document::new();
        let id = add_line(&mut doc, DVec2::new(0.0, 0.0), DVec2::new(100.0, 100.0));
        let mut sel = Selection::default();
        sel.set(vec![id], &doc);

        // Move by (+50, -25)
        let mut session =
            TransformSession::begin(&sel, &doc, TransformHandle::Interior, DVec2::new(50.0, 50.0))
                .unwrap();
        session.update(DVec2::new(100.0, 25.0), false);
        assert!(session.commit(&mut doc));
        let moved = doc.stroke(id).unwrap();
        assert!((moved.points[0].pos - DVec2::new(50.0, -25.0)).length() < 1e-6);
        assert!((moved.points[1].pos - DVec2::new(150.0, 75.0)).length() < 1e-6);

        // Undo brings it right back.
        assert!(doc.undo());
        let restored = doc.stroke(id).unwrap();
        assert!((restored.points[0].pos - DVec2::ZERO).length() < 1e-6);
        assert!((restored.points[1].pos - DVec2::new(100.0, 100.0)).length() < 1e-6);

        // Uniform resize 2x from SE corner (anchored at NW = (-1, -1) due to stroke radius 1.0)
        sel.sync_with_doc(&doc);
        let se = sel.bounds.max;
        let nw = sel.bounds.min;
        let mut session =
            TransformSession::begin(&sel, &doc, TransformHandle::CornerSE, se).unwrap();
        session.update(nw + (se - nw) * 2.0, false);
        assert!(session.commit(&mut doc));
        let scaled = doc.stroke(id).unwrap();
        assert!(
            (scaled.width - 4.0).abs() < 1e-6,
            "uniform resize should scale width"
        );
    }

    #[test]
    fn recolor_and_duplicate_are_undoable() {
        let mut doc = Document::new();
        let id = add_line(&mut doc, DVec2::ZERO, DVec2::new(40.0, 0.0));

        assert!(recolor_selection(&mut doc, &[id], [250, 204, 21, 255]));
        assert_eq!(doc.stroke(id).unwrap().color, [250, 204, 21, 255]);

        let dup = duplicate_selection(&mut doc, &[id], DVec2::new(20.0, 20.0));
        assert_eq!(dup.len(), 1);
        assert_eq!(doc.len(), 2);
        assert_eq!(
            doc.stroke(dup[0]).unwrap().points[0].pos,
            DVec2::new(20.0, 20.0)
        );

        doc.undo(); // undoes duplicate
        assert_eq!(doc.len(), 1);
        doc.undo(); // undoes recolor
        assert_eq!(doc.stroke(id).unwrap().color, [255; 4]);
    }

    #[test]
    fn mixed_stroke_and_image_lasso_transform_duplicate_delete_undo() {
        use crate::images::{CanvasImage, ImageData};
        use std::sync::Arc;

        let mut doc = Document::new();
        let stroke_id = add_line(&mut doc, DVec2::new(10.0, 10.0), DVec2::new(40.0, 10.0));
        let img_id = doc.alloc_id();
        let data = Arc::new(ImageData::new(4, 4, vec![255; 64]).unwrap());
        doc.commit_add_images(vec![CanvasImage::from_size(
            img_id,
            data,
            DVec2::new(60.0, 60.0),
            DVec2::new(40.0, 20.0),
        )]);

        // Box lasso grabs both stroke and image together.
        let hits = select_by_box(&doc, Aabb::from_corners(DVec2::ZERO, DVec2::splat(100.0)));
        assert_eq!(hits, vec![stroke_id, img_id]);

        let mut sel = Selection::default();
        sel.set(hits, &doc);

        // Move both together by (+100, +50).
        let mut session = TransformSession::begin(
            &sel,
            &doc,
            TransformHandle::Interior,
            DVec2::new(50.0, 50.0),
        )
        .unwrap();
        session.update(DVec2::new(150.0, 100.0), false);
        assert!(session.commit(&mut doc));
        assert!(
            (doc.stroke(stroke_id).unwrap().points[0].pos - DVec2::new(110.0, 60.0)).length()
                < 1e-6
        );
        assert!((doc.image(img_id).unwrap().center - DVec2::new(160.0, 110.0)).length() < 1e-6);

        // Single undo restores both stroke and image atomically.
        assert!(doc.undo());
        assert!(
            (doc.stroke(stroke_id).unwrap().points[0].pos - DVec2::new(10.0, 10.0)).length() < 1e-6
        );
        assert!((doc.image(img_id).unwrap().center - DVec2::new(60.0, 60.0)).length() < 1e-6);

        // Duplicate both together in one undoable step.
        let dups = duplicate_selection(&mut doc, &[stroke_id, img_id], DVec2::new(20.0, 0.0));
        assert_eq!(dups.len(), 2);
        assert_eq!(doc.len(), 2);
        assert_eq!(doc.image_count(), 2);

        // Delete both duplicates atomically.
        assert!(delete_selection(&mut doc, &dups));
        assert_eq!(doc.len(), 1);
        assert_eq!(doc.image_count(), 1);
        assert!(doc.undo());
        assert_eq!(doc.len(), 2);
        assert_eq!(doc.image_count(), 2);
    }

    #[test]
    fn duplicating_grouped_selection_creates_independent_cloned_groups() {
        let mut doc = Document::new();
        let a = add_line(&mut doc, DVec2::new(0.0, 0.0), DVec2::new(20.0, 0.0));
        let b = add_line(&mut doc, DVec2::new(0.0, 10.0), DVec2::new(20.0, 10.0));
        let c = add_line(&mut doc, DVec2::new(0.0, 20.0), DVec2::new(20.0, 20.0));

        let inner = doc.commit_group(&[a, b]).unwrap();
        let outer = doc.commit_group(&[a, b, c]).unwrap();

        let mut sel = Selection::default();
        sel.set(vec![a, b, c], &doc);
        let dup_chunks = duplicate_selection_chunks(&mut doc, &sel, DVec2::new(50.0, 0.0));
        assert_eq!(dup_chunks.len(), 1);
        let dups = &dup_chunks[0];
        assert_eq!(dups.len(), 3);

        // Cloned elements belong to fresh groups completely independent of originals.
        let dup_outer = doc.outermost_group_of(dups[0]).expect("cloned outer group");
        assert_ne!(dup_outer, outer);
        assert_eq!(doc.group_members(dup_outer), dups.as_slice());
        assert_eq!(doc.group_members(outer), &[a, b, c]);
        assert_eq!(doc.element_groups(dups[0]).len(), 2);
        assert_ne!(doc.element_groups(dups[0])[0], inner);
        assert_eq!(doc.element_groups(dups[0])[0], doc.element_groups(dups[1])[0]);
        assert_eq!(doc.element_groups(dups[2]).len(), 1);

        // Single undo removes cloned strokes AND cloned groups.
        assert!(doc.undo());
        assert_eq!(doc.len(), 3);
        assert_eq!(doc.group_count(), 2);
        assert_eq!(doc.group_members(outer), &[a, b, c]);
    }

    #[test]
    fn normalize_groups_expands_partial_selection_after_undo() {
        let mut doc = Document::new();
        let a = add_line(&mut doc, DVec2::new(0.0, 0.0), DVec2::new(20.0, 0.0));
        let b = add_line(&mut doc, DVec2::new(0.0, 20.0), DVec2::new(20.0, 20.0));
        doc.commit_group(&[a, b]).unwrap();
        assert_eq!(doc.commit_ungroup(&[a, b]), 1);

        // User clears, taps only `a`, then presses Ctrl+Z (restoring the group {a, b}).
        let mut sel = Selection::default();
        sel.set(vec![a], &doc);
        assert!(doc.undo());
        sel.normalize_groups(&doc);
        assert_eq!(sel.ids, vec![a, b]);
        assert_eq!(sel.chunk_count(), 1);
    }
}
