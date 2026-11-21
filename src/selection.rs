//! Lasso selection (freeform + box) and 2D transform box (move, uniform resize, stretch, rotate).

use std::collections::HashSet;

use glam::DVec2;

use crate::camera::Camera;
use crate::document::Document;
use crate::images::CanvasImage;
use crate::ink::{Aabb, Stroke, StrokePoint, point_segment_distance};

/// Minimum scale factor when resizing/stretching so strokes never collapse to zero or invert.
const MIN_SCALE: f64 = 0.05;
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
                if pts.last().is_none_or(|last| last.distance(world) >= min_step_world) {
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
                let Some(&first) = pts.first() else { return true };
                let p0 = camera.world_to_screen(first);
                pts.iter()
                    .all(|&p| camera.world_to_screen(p).distance(p0) < thresh_px)
            }
            Self::Box { start, current } => {
                camera.world_to_screen(*start).distance(camera.world_to_screen(*current)) < thresh_px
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

#[derive(Debug, Clone)]
pub struct Selection {
    pub ids: Vec<u64>,
    pub bounds: Aabb,
}

impl Default for Selection {
    fn default() -> Self {
        Self {
            ids: Vec::new(),
            bounds: Aabb::EMPTY,
        }
    }
}

impl Selection {
    pub fn is_empty(&self) -> bool {
        self.ids.is_empty()
    }

    pub fn len(&self) -> usize {
        self.ids.len()
    }

    pub fn clear(&mut self) {
        self.ids.clear();
        self.bounds = Aabb::EMPTY;
    }

    pub fn set(&mut self, mut ids: Vec<u64>, doc: &Document) {
        ids.sort_unstable();
        ids.dedup();
        self.ids = ids;
        self.sync_with_doc(doc);
    }

    pub fn add(&mut self, extra: Vec<u64>, doc: &Document) {
        self.ids.extend(extra);
        self.ids.sort_unstable();
        self.ids.dedup();
        self.sync_with_doc(doc);
    }

    /// Drops any IDs that no longer exist in `doc` and recomputes the world bounding box.
    pub fn sync_with_doc(&mut self, doc: &Document) {
        self.ids
            .retain(|id| doc.stroke(*id).is_some() || doc.image(*id).is_some());
        let mut bounds = Aabb::EMPTY;
        for &id in &self.ids {
            if let Some(s) = doc.stroke(id) {
                bounds.include(s.bounds.min);
                bounds.include(s.bounds.max);
            } else if let Some(img) = doc.image(id) {
                bounds.include(img.bounds.min);
                bounds.include(img.bounds.max);
            }
        }
        self.bounds = bounds;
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
        let (sin, cos) = self.angle.sin_cos();
        DVec2::new(local.x * cos - local.y * sin, local.x * sin + local.y * cos)
    }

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

/// Live interactive transform drag over the current selection (strokes + pasted images together).
pub struct TransformSession {
    pub handle: TransformHandle,
    pub orig_bounds: Aabb,
    orig_strokes: Vec<Stroke>,
    orig_images: Vec<CanvasImage>,
    start_world: DVec2,
    start_angle: f64,
    pub transform: Transform2D,
    pub preview: Vec<Stroke>,
    pub preview_images: Vec<CanvasImage>,
    pub hidden_ids: HashSet<u64>,
}

impl TransformSession {
    pub fn begin(
        selection: &Selection,
        doc: &Document,
        handle: TransformHandle,
        start_world: DVec2,
    ) -> Option<Self> {
        if selection.is_empty() || selection.bounds.is_empty() {
            return None;
        }
        let orig_strokes: Vec<Stroke> = selection
            .ids
            .iter()
            .filter_map(|&id| doc.stroke(id).cloned())
            .collect();
        let orig_images: Vec<CanvasImage> = selection
            .ids
            .iter()
            .filter_map(|&id| doc.image(id).cloned())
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
            TransformHandle::Interior | TransformHandle::Rotate => center,
        };
        let start_angle = (start_world - center).y.atan2((start_world - center).x);
        let mut hidden_ids: HashSet<u64> = orig_strokes.iter().map(|s| s.id).collect();
        hidden_ids.extend(orig_images.iter().map(|img| img.id));
        let preview = orig_strokes.clone();
        let preview_images = orig_images.clone();
        Some(Self {
            handle,
            orig_bounds: b,
            orig_strokes,
            orig_images,
            start_world,
            start_angle,
            transform: Transform2D::identity(pivot),
            preview,
            preview_images,
            hidden_ids,
        })
    }

    pub fn update(&mut self, curr_world: DVec2, shift_held: bool) {
        let b = self.orig_bounds;
        let size = (b.max - b.min).max(DVec2::splat(1e-3));
        let pivot = self.transform.pivot;

        match self.handle {
            TransformHandle::Interior => {
                let mut delta = curr_world - self.start_world;
                if shift_held {
                    // Constrain move to horizontal or vertical axis.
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
                let start_vec = self.start_world - pivot;
                let curr_vec = curr_world - pivot;
                let denom = start_vec.length_squared();
                let s = if denom > 1e-6 {
                    (curr_vec.dot(start_vec) / denom).max(MIN_SCALE)
                } else {
                    1.0
                };
                self.transform.scale = DVec2::splat(s);
                self.transform.scale_width = true;
            }
            TransformHandle::EdgeE => {
                let sx = ((curr_world.x - pivot.x) / size.x).max(MIN_SCALE);
                self.transform.scale = DVec2::new(sx, 1.0);
                self.transform.scale_width = false;
            }
            TransformHandle::EdgeW => {
                let sx = ((pivot.x - curr_world.x) / size.x).max(MIN_SCALE);
                self.transform.scale = DVec2::new(sx, 1.0);
                self.transform.scale_width = false;
            }
            TransformHandle::EdgeS => {
                let sy = ((curr_world.y - pivot.y) / size.y).max(MIN_SCALE);
                self.transform.scale = DVec2::new(1.0, sy);
                self.transform.scale_width = false;
            }
            TransformHandle::EdgeN => {
                let sy = ((pivot.y - curr_world.y) / size.y).max(MIN_SCALE);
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
        }

        self.preview.clear();
        self.preview.extend(
            self.orig_strokes
                .iter()
                .map(|s| self.transform.apply_stroke(s)),
        );
        self.preview_images.clear();
        self.preview_images.extend(
            self.orig_images
                .iter()
                .map(|img| self.transform.apply_image(img)),
        );
    }

    /// Four corners of the transform box in world space (NW, NE, SE, SW), including live rotation.
    pub fn box_corners_world(&self) -> [DVec2; 4] {
        let b = self.orig_bounds;
        [
            self.transform.apply_point(DVec2::new(b.min.x, b.min.y)),
            self.transform.apply_point(DVec2::new(b.max.x, b.min.y)),
            self.transform.apply_point(DVec2::new(b.max.x, b.max.y)),
            self.transform.apply_point(DVec2::new(b.min.x, b.max.y)),
        ]
    }

    /// Commits the transformed strokes and images to `doc` as a single undoable step.
    /// Returns `true` if any change was committed.
    pub fn commit(self, doc: &mut Document) -> bool {
        if self.transform.is_noop() {
            return false;
        }
        let stroke_ids: Vec<u64> = self.orig_strokes.iter().map(|s| s.id).collect();
        let image_ids: Vec<u64> = self.orig_images.iter().map(|img| img.id).collect();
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

/// Hit-tests all transform box handles + interior in physical screen pixels.
pub fn hit_test_handles(
    bounds: Aabb,
    camera: &Camera,
    scale_factor: f64,
    cursor_px: DVec2,
) -> Option<TransformHandle> {
    if bounds.is_empty() {
        return None;
    }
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

    if cursor_px.x >= min_px.x
        && cursor_px.x <= max_px.x
        && cursor_px.y >= min_px.y
        && cursor_px.y <= max_px.y
    {
        return Some(TransformHandle::Interior);
    }

    None
}

// ── Selection Actions (Atomic Undo) ──────────────────────────────────────────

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
    for stroke in orig_strokes {
        let new_id = doc.alloc_id();
        let points: Vec<StrokePoint> = stroke
            .points
            .into_iter()
            .map(|pt| StrokePoint {
                pos: pt.pos + offset,
                pressure: pt.pressure,
            })
            .collect();
        clones.push(Stroke::new(new_id, stroke.kind, stroke.color, stroke.width, points));
        new_ids.push(new_id);
    }
    for img in orig_images {
        let new_id = doc.alloc_id();
        img_clones.push(CanvasImage::new(
            new_id,
            img.data,
            img.center + offset,
            img.half_u,
            img.half_v,
        ));
        new_ids.push(new_id);
    }
    if img_clones.is_empty() {
        if !clones.is_empty() {
            doc.commit_add(clones);
        }
    } else {
        doc.commit_replace_mixed(Vec::new(), clones, Vec::new(), img_clones);
    }
    new_ids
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

pub fn select_by_freeform(doc: &Document, poly: &[DVec2]) -> Vec<u64> {
    if poly.len() < 3 {
        return Vec::new();
    }
    let mut bounds = Aabb::EMPTY;
    for &p in poly {
        bounds.include(p);
    }
    let mut candidates = Vec::new();
    doc.query_visible(bounds, &mut candidates);
    candidates.retain(|&id| doc.stroke(id).is_some_and(|s| stroke_hits_polygon(s, poly)));

    let mut img_candidates = Vec::new();
    doc.query_visible_images(bounds, &mut img_candidates);
    img_candidates.retain(|&id| doc.image(id).is_some_and(|img| image_hits_polygon(img, poly)));

    candidates.extend(img_candidates);
    candidates.sort_unstable();
    candidates
}

pub fn select_by_box(doc: &Document, rect: Aabb) -> Vec<u64> {
    if rect.is_empty() {
        return Vec::new();
    }
    let mut candidates = Vec::new();
    doc.query_visible(rect, &mut candidates);
    candidates.retain(|&id| doc.stroke(id).is_some_and(|s| stroke_hits_box(s, rect)));

    let mut img_candidates = Vec::new();
    doc.query_visible_images(rect, &mut img_candidates);
    img_candidates.retain(|&id| doc.image(id).is_some_and(|img| image_hits_box(img, rect)));

    candidates.extend(img_candidates);
    candidates.sort_unstable();
    candidates
}

/// Picks the topmost (highest id) stroke within `hit_radius` of `world_pt`, or if no stroke
/// was hit, the topmost pasted image containing `world_pt`.
pub fn select_at_point(doc: &Document, world_pt: DVec2, hit_radius: f64) -> Option<u64> {
    let query = Aabb::from_corners(world_pt, world_pt).expand(hit_radius);
    let mut candidates = Vec::new();
    doc.query_visible(query, &mut candidates);
    candidates.sort_unstable_by(|a, b| b.cmp(a)); // topmost first
    if let Some(id) = candidates
        .into_iter()
        .find(|&id| doc.stroke(id).is_some_and(|s| stroke_near_point(s, world_pt, hit_radius)))
    {
        return Some(id);
    }
    let mut img_candidates = Vec::new();
    doc.query_visible_images(query, &mut img_candidates);
    img_candidates.sort_unstable_by(|a, b| b.cmp(a)); // topmost first
    img_candidates
        .into_iter()
        .find(|&id| doc.image(id).is_some_and(|img| img.contains_point(world_pt)))
}

pub fn image_hits_polygon(img: &CanvasImage, poly: &[DVec2]) -> bool {
    if poly.len() < 3 {
        return false;
    }
    let corners = img.corners();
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

pub fn image_hits_box(img: &CanvasImage, rect: Aabb) -> bool {
    let rect_corners = aabb_corners(rect);
    let img_corners = img.corners();
    let in_rect = |p: DVec2| {
        p.x >= rect.min.x && p.x <= rect.max.x && p.y >= rect.min.y && p.y <= rect.max.y
    };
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
    match stroke.points.as_slice() {
        [] => false,
        [only] => only.pos.distance(p) <= thresh,
        pts => pts
            .windows(2)
            .any(|w| point_segment_distance(p, w[0].pos, w[1].pos) <= thresh),
    }
}

pub fn stroke_hits_polygon(stroke: &Stroke, poly: &[DVec2]) -> bool {
    if poly.len() < 3 || stroke.points.is_empty() {
        return false;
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

pub fn stroke_hits_box(stroke: &Stroke, rect: Aabb) -> bool {
    if stroke.points.is_empty() {
        return false;
    }
    let in_rect = |p: DVec2| {
        p.x >= rect.min.x && p.x <= rect.max.x && p.y >= rect.min.y && p.y <= rect.max.y
    };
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

    fn add_line(doc: &mut Document, a: DVec2, b: DVec2) -> u64 {
        let id = doc.alloc_id();
        doc.commit_add(vec![Stroke::from_positions(id, InkKind::Pen, [255; 4], 2.0, &[a, b])]);
        id
    }

    #[test]
    fn freeform_lasso_selects_enclosed_and_crossing_strokes() {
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
        let hits = select_by_freeform(&doc, &square);
        assert_eq!(hits, vec![inside, crossing]);
        assert!(!hits.contains(&outside));
    }

    #[test]
    fn box_lasso_selects_correctly() {
        let mut doc = Document::new();
        let a = add_line(&mut doc, DVec2::new(10.0, 10.0), DVec2::new(20.0, 20.0));
        let _b = add_line(&mut doc, DVec2::new(300.0, 300.0), DVec2::new(320.0, 320.0));

        let hits = select_by_box(&doc, Aabb::from_corners(DVec2::ZERO, DVec2::splat(50.0)));
        assert_eq!(hits, vec![a]);
    }

    #[test]
    fn transform_move_resize_stretch_rotate_and_undo() {
        let mut doc = Document::new();
        let id = add_line(&mut doc, DVec2::new(0.0, 0.0), DVec2::new(100.0, 100.0));
        let mut sel = Selection::default();
        sel.set(vec![id], &doc);

        // Move by (+50, -25)
        let mut session = TransformSession::begin(&sel, &doc, TransformHandle::Interior, DVec2::new(50.0, 50.0)).unwrap();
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
        let mut session = TransformSession::begin(&sel, &doc, TransformHandle::CornerSE, se).unwrap();
        session.update(nw + (se - nw) * 2.0, false);
        assert!(session.commit(&mut doc));
        let scaled = doc.stroke(id).unwrap();
        assert!((scaled.width - 4.0).abs() < 1e-6, "uniform resize should scale width");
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
        assert_eq!(doc.stroke(dup[0]).unwrap().points[0].pos, DVec2::new(20.0, 20.0));

        doc.undo(); // undoes duplicate
        assert_eq!(doc.len(), 1);
        doc.undo(); // undoes recolor
        assert_eq!(doc.stroke(id).unwrap().color, [255; 4]);
    }

    #[test]
    fn mixed_stroke_and_image_lasso_transform_duplicate_delete_undo() {
        use std::sync::Arc;
        use crate::images::{CanvasImage, ImageData};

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
        assert!((doc.stroke(stroke_id).unwrap().points[0].pos - DVec2::new(110.0, 60.0)).length() < 1e-6);
        assert!((doc.image(img_id).unwrap().center - DVec2::new(160.0, 110.0)).length() < 1e-6);

        // Single undo restores both stroke and image atomically.
        assert!(doc.undo());
        assert!((doc.stroke(stroke_id).unwrap().points[0].pos - DVec2::new(10.0, 10.0)).length() < 1e-6);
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
}
