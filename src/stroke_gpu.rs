//! GPU-cached stroke storage.
//!
//! Each ink layer keeps one append-only storage buffer of `GpuPoint`s plus a CPU mirror.
//! New strokes upload only their own range; deleted strokes are zeroed in place (they collapse
//! to nothing in the vertex shader) and the buffer is compacted when garbage piles up.
//! Visible strokes are drawn as a handful of merged instance ranges, so even 100k strokes cost
//! only a few draw calls.

use std::ops::Range;

use bytemuck::{Pod, Zeroable};
use glam::DVec2;
use rustc_hash::FxHashMap;

use crate::ink::{InkKind, Stroke};

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable, PartialEq)]
pub struct GpuPoint {
    pub pos: [f32; 2],
    pub radius: f32,
    pub color: u32,
}

const POINT_SIZE: u64 = std::mem::size_of::<GpuPoint>() as u64;
const MIN_CAPACITY: usize = 4096;
/// Gaps (in points) between visible ranges that are cheaper to draw through than to split.
pub const MERGE_GAP: u32 = 512;

pub fn pack_color(c: [u8; 4]) -> u32 {
    u32::from_le_bytes(c)
}

/// Encodes a stroke into GPU points relative to `origin`. Last point carries a negative radius
/// to terminate the stroke while preserving its tapered end radius via `abs(p1.radius)`.
/// Single-point taps are duplicated so they render as round dots.
pub fn encode_stroke(stroke: &Stroke, origin: DVec2, out: &mut Vec<GpuPoint>) {
    let base_r = stroke.width * 0.5;
    let color = pack_color(stroke.color);
    let to_gpu = |p: DVec2| {
        let rel = p - origin;
        [rel.x as f32, rel.y as f32]
    };
    let point_radius = |pressure: f32| -> f32 {
        let mult = match stroke.kind {
            InkKind::Highlighter => 1.0,
            InkKind::Pen => (pressure as f64).clamp(0.45, 1.40),
        };
        (base_r * mult).max(1e-5) as f32
    };
    match stroke.points.as_ref() {
        [] => {}
        [only] => {
            let pos = to_gpu(only.pos);
            let r = point_radius(only.pressure);
            out.push(GpuPoint { pos, radius: r, color });
            out.push(GpuPoint { pos, radius: -r, color });
        }
        pts => {
            let last = pts.len() - 1;
            out.extend(pts.iter().enumerate().map(|(i, p)| {
                let r = point_radius(p.pressure);
                GpuPoint {
                    pos: to_gpu(p.pos),
                    radius: if i == last { -r } else { r },
                    color,
                }
            }));
        }
    }
}

/// Merges sorted segment ranges whose gaps are small enough to draw straight through.
#[allow(dead_code)]
pub fn merge_ranges(mut ranges: Vec<Range<u32>>) -> Vec<Range<u32>> {
    let mut merged = Vec::with_capacity(ranges.len().min(64));
    merge_ranges_into(&mut ranges, &mut merged);
    merged
}

/// Sorts `ranges` in-place and appends merged ranges into `out` (reusing both buffers).
#[allow(dead_code)]
pub fn merge_ranges_into(ranges: &mut [Range<u32>], out: &mut Vec<Range<u32>>) {
    merge_ranges_with_gap(ranges, MERGE_GAP, out);
}

/// Sorts `ranges` in-place and merges ranges separated by at most `max_gap` points.
///
/// Pass `max_gap = 1` whenever `hidden_ids` is non-empty: adjacent strokes in the GPU buffer are
/// separated by a single negative-radius terminator point (skipped by the vertex shader), whereas
/// any hidden stroke occupies at least 2 points, so `max_gap = 1` coalesces contiguous visible
/// strokes while **never** bridging over a hidden stroke.
pub fn merge_ranges_with_gap(ranges: &mut [Range<u32>], max_gap: u32, out: &mut Vec<Range<u32>>) {
    out.clear();
    ranges.sort_unstable_by_key(|r| r.start);
    for r in ranges.iter() {
        if let Some(last) = out.last_mut()
            && r.start <= last.end + max_gap
        {
            last.end = last.end.max(r.end);
            continue;
        }
        out.push(r.clone());
    }
}

/// Punches sorted/unsorted `excluded` intervals out of sorted, disjoint `base` intervals.
/// Used to hide strokes (during transform/eraser drags) directly from cached draw ranges
/// without re-querying the R-tree or breaking merged ranges for untouched strokes.
pub fn subtract_ranges(
    base: &[Range<u32>],
    excluded: &mut Vec<Range<u32>>,
    out: &mut Vec<Range<u32>>,
) {
    out.clear();
    if base.is_empty() {
        return;
    }
    if excluded.is_empty() {
        out.extend_from_slice(base);
        return;
    }
    excluded.retain(|r| r.start < r.end);
    if excluded.is_empty() {
        out.extend_from_slice(base);
        return;
    }
    excluded.sort_unstable_by_key(|r| r.start);
    let mut w = 0usize;
    for r in 1..excluded.len() {
        if excluded[r].start <= excluded[w].end {
            excluded[w].end = excluded[w].end.max(excluded[r].end);
        } else {
            w += 1;
            excluded[w] = excluded[r].clone();
        }
    }
    excluded.truncate(w + 1);

    let mut ei = 0usize;
    for b in base {
        let mut cur_start = b.start;
        let cur_end = b.end;
        while ei < excluded.len() && excluded[ei].end <= cur_start {
            ei += 1;
        }
        let mut j = ei;
        while j < excluded.len() && excluded[j].start < cur_end {
            let ex = &excluded[j];
            if ex.start > cur_start {
                out.push(cur_start..ex.start);
            }
            cur_start = cur_start.max(ex.end);
            if cur_start >= cur_end {
                break;
            }
            j += 1;
        }
        if cur_start < cur_end {
            out.push(cur_start..cur_end);
        }
    }
}

pub struct InkBuffer {
    label: &'static str,
    cpu: Vec<GpuPoint>,
    /// stroke id → (first point, point count)
    ranges: FxHashMap<u64, (u32, u32)>,
    dead_points: usize,
    buffer: wgpu::Buffer,
    capacity: usize,
    max_points: usize,
    bind_group: wgpu::BindGroup,
    dirty_ranges: Vec<Range<usize>>,
    realloc: bool,
    warned_full: bool,
}

const DIRTY_COALESCE_GAP: usize = 256;

fn coalesce_dirty_ranges(ranges: &mut Vec<Range<usize>>, max_len: usize) {
    ranges.retain_mut(|r| {
        r.end = r.end.min(max_len);
        r.start < r.end
    });
    if ranges.len() <= 1 {
        return;
    }
    ranges.sort_unstable_by_key(|r| r.start);
    let mut write = 0usize;
    for read in 1..ranges.len() {
        let next = ranges[read].clone();
        if next.start <= ranges[write].end.saturating_add(DIRTY_COALESCE_GAP) {
            ranges[write].end = ranges[write].end.max(next.end);
        } else {
            write += 1;
            ranges[write] = next;
        }
    }
    ranges.truncate(write + 1);
}

impl InkBuffer {
    pub fn new(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        label: &'static str,
        max_binding_bytes: u64,
    ) -> Self {
        let capacity = MIN_CAPACITY;
        let (buffer, bind_group) = Self::create(device, layout, label, capacity);
        Self {
            label,
            cpu: Vec::new(),
            ranges: FxHashMap::default(),
            dead_points: 0,
            buffer,
            capacity,
            max_points: (max_binding_bytes / POINT_SIZE) as usize,
            bind_group,
            dirty_ranges: Vec::new(),
            realloc: false,
            warned_full: false,
        }
    }

    fn create(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        label: &'static str,
        capacity: usize,
    ) -> (wgpu::Buffer, wgpu::BindGroup) {
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: capacity as u64 * POINT_SIZE,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(label),
            layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: buffer.as_entire_binding(),
            }],
        });
        (buffer, bind_group)
    }

    pub fn bind_group(&self) -> &wgpu::BindGroup {
        &self.bind_group
    }

    pub fn point_count(&self) -> usize {
        self.cpu.len()
    }

    pub fn vram_bytes(&self) -> u64 {
        self.capacity as u64 * POINT_SIZE
    }

    #[allow(dead_code)]
    pub fn cpu_bytes(&self) -> usize {
        self.cpu.capacity() * std::mem::size_of::<GpuPoint>()
    }

    pub fn reserve(&mut self, extra_strokes: usize, extra_points: usize) {
        self.ranges.reserve(extra_strokes);
        self.cpu.reserve(extra_points);
    }

    pub fn clear(&mut self) {
        self.cpu.clear();
        self.ranges.clear();
        self.dead_points = 0;
        self.dirty_ranges.clear();
    }

    pub fn reset_and_shrink(&mut self, device: &wgpu::Device, layout: &wgpu::BindGroupLayout) {
        self.clear();
        self.warned_full = false;
        self.realloc = false;
        if self.capacity > MIN_CAPACITY * 16 {
            let (buffer, bind_group) = Self::create(device, layout, self.label, MIN_CAPACITY);
            self.buffer = buffer;
            self.bind_group = bind_group;
            self.capacity = MIN_CAPACITY;
            self.cpu.shrink_to(MIN_CAPACITY);
            self.ranges.shrink_to(1024);
        }
    }

    fn mark_dirty(&mut self, r: Range<usize>) {
        if r.is_empty() {
            return;
        }
        if let Some(last) = self.dirty_ranges.last_mut()
            && r.start <= last.end.saturating_add(DIRTY_COALESCE_GAP)
            && last.start <= r.end.saturating_add(DIRTY_COALESCE_GAP)
        {
            last.start = last.start.min(r.start);
            last.end = last.end.max(r.end);
            return;
        }
        self.dirty_ranges.push(r);
    }

    pub fn push_stroke(&mut self, stroke: &Stroke, origin: DVec2) {
        if self.ranges.contains_key(&stroke.id) {
            return;
        }
        let mut start = self.cpu.len();
        encode_stroke(stroke, origin, &mut self.cpu);
        let mut count = self.cpu.len() - start;
        if count == 0 {
            return;
        }
        if self.cpu.len() > self.max_points {
            self.cpu.truncate(start);
            // Reclaim dead points immediately before giving up so deleted strokes never starve inserts.
            if self.dead_points > 0 {
                self.compact_now();
                start = self.cpu.len();
                encode_stroke(stroke, origin, &mut self.cpu);
                count = self.cpu.len() - start;
            }
            if count == 0 || self.cpu.len() > self.max_points {
                self.cpu.truncate(start);
                if !self.warned_full {
                    eprintln!(
                        "[etch] {} is full ({} points); stroke skipped",
                        self.label, self.max_points
                    );
                    self.warned_full = true;
                }
                return;
            }
        }
        self.ranges.insert(stroke.id, (start as u32, count as u32));
        self.mark_dirty(start..self.cpu.len());
    }

    /// Appends a stroke to a transient per-frame buffer without deduplicating by `stroke.id`.
    pub fn push_ephemeral(&mut self, stroke: &Stroke, origin: DVec2) {
        let start = self.cpu.len();
        encode_stroke(stroke, origin, &mut self.cpu);
        let count = self.cpu.len() - start;
        if count == 0 {
            return;
        }
        if self.cpu.len() > self.max_points {
            self.cpu.truncate(start);
            return;
        }
        let synth_id = self.ranges.len() as u64 + 1;
        self.ranges.insert(synth_id, (start as u32, count as u32));
        self.mark_dirty(start..self.cpu.len());
    }

    pub fn remove(&mut self, id: u64) -> bool {
        let Some((start, count)) = self.ranges.remove(&id) else {
            return false;
        };
        let r = start as usize..(start + count) as usize;
        self.cpu[r.clone()].fill(GpuPoint::zeroed());
        self.dead_points += count as usize;
        self.mark_dirty(r);
        true
    }

    /// Segment-instance range for a stroke (one instance per segment start point).
    pub fn segment_range(&self, id: u64) -> Option<Range<u32>> {
        self.ranges
            .get(&id)
            .map(|&(start, count)| start..start + count - 1)
    }

    /// Single range covering every segment in the buffer.
    pub fn full_range(&self) -> Option<Range<u32>> {
        (self.cpu.len() >= 2 && !self.ranges.is_empty()).then(|| 0..self.cpu.len() as u32 - 1)
    }

    fn compact_if_needed(&mut self) {
        if self.dead_points < 65_536 || self.dead_points * 2 < self.cpu.len() {
            return;
        }
        self.compact_now();
    }

    fn compact_now(&mut self) {
        if self.dead_points == 0 {
            return;
        }
        let mut order: Vec<(u64, u32, u32)> =
            self.ranges.iter().map(|(&id, &(s, c))| (id, s, c)).collect();
        order.sort_unstable_by_key(|&(_, s, _)| s);
        let mut cpu = Vec::with_capacity(self.cpu.len() - self.dead_points);
        for (id, s, c) in order {
            let new_start = cpu.len() as u32;
            cpu.extend_from_slice(&self.cpu[s as usize..(s + c) as usize]);
            self.ranges.insert(id, (new_start, c));
        }
        self.cpu = cpu;
        self.dead_points = 0;
        self.dirty_ranges.clear();
        if !self.cpu.is_empty() {
            self.dirty_ranges.push(0..self.cpu.len());
        }
    }

    /// Uploads pending changes to the GPU (growing the buffer when needed).
    pub fn flush(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, layout: &wgpu::BindGroupLayout) {
        self.compact_if_needed();

        if self.cpu.len() > self.capacity || self.realloc {
            let mut cap = self.capacity.max(MIN_CAPACITY);
            while cap < self.cpu.len() {
                cap *= 2;
            }
            cap = cap.min(self.max_points.max(MIN_CAPACITY));
            let (buffer, bind_group) = Self::create(device, layout, self.label, cap);
            self.buffer = buffer;
            self.bind_group = bind_group;
            self.capacity = cap;
            self.realloc = false;
            self.dirty_ranges.clear();
            if !self.cpu.is_empty() {
                self.dirty_ranges.push(0..self.cpu.len());
            }
        }

        if !self.dirty_ranges.is_empty() {
            coalesce_dirty_ranges(&mut self.dirty_ranges, self.cpu.len());
            for r in self.dirty_ranges.drain(..) {
                queue.write_buffer(
                    &self.buffer,
                    r.start as u64 * POINT_SIZE,
                    bytemuck::cast_slice(&self.cpu[r.start..r.end]),
                );
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ink::InkKind;

    #[test]
    fn encode_terminates_and_duplicates_taps() {
        let mut out = Vec::new();
        let tap = Stroke::from_positions(1, InkKind::Pen, [1, 2, 3, 4], 4.0, &[DVec2::new(5.0, 5.0)]);
        encode_stroke(&tap, DVec2::ZERO, &mut out);
        assert_eq!(out.len(), 2);
        assert_eq!(out[0].radius, 2.0);
        assert_eq!(out[1].radius, -2.0);
        assert_eq!(out[0].color, 0x0403_0201);

        out.clear();
        let line = Stroke::from_positions(
            2,
            InkKind::Pen,
            [255; 4],
            2.0,
            &[DVec2::new(1000.0, 0.0), DVec2::new(1010.0, 0.0), DVec2::new(1020.0, 5.0)],
        );
        encode_stroke(&line, DVec2::new(1000.0, 0.0), &mut out);
        assert_eq!(out[0].pos, [0.0, 0.0]);
        assert!(out[0].radius > 0.0 && out[1].radius > 0.0 && out[2].radius < 0.0);
    }

    #[test]
    fn merge_ranges_coalesces_nearby() {
        let merged = merge_ranges(vec![2000..2010, 0..10, 20..30, 100_000..100_005]);
        assert_eq!(merged, vec![0..30, 2000..2010, 100_000..100_005]);
    }

    #[test]
    fn merge_ranges_exact_never_bridges_hidden_stroke() {
        // Adjacent strokes: A=[0,1] (seg 0..1), B=[2,3] (seg 2..3), C=[4,5] (seg 4..5).
        // With B hidden, A and C must NOT merge (gap is 3 > 1).
        let mut ranges = vec![0..1, 4..5];
        let mut out = Vec::new();
        merge_ranges_with_gap(&mut ranges, 1, &mut out);
        assert_eq!(out, vec![0..1, 4..5]);

        // Contiguous visible strokes A and B (separated only by A's 1 terminator point) DO merge.
        let mut adj = vec![2..3, 0..1];
        merge_ranges_with_gap(&mut adj, 1, &mut out);
        assert_eq!(out, vec![0..3]);
    }

    #[test]
    fn coalesce_dirty_ranges_keeps_distant_intervals_separate() {
        let mut ranges = vec![50_000..50_040, 0..20, 100..150, 50_100..50_200, 100_000..100_500];
        coalesce_dirty_ranges(&mut ranges, 60_000);
        assert_eq!(ranges, vec![0..150, 50_000..50_200]);
    }

    #[test]
    fn subtract_ranges_punches_hidden_strokes_out_of_merged_ranges() {
        let base = vec![0..100, 200..250];
        let mut out = Vec::new();

        // Hidden stroke inside a MERGE_GAP bridge (e.g. segments 30..45) + adjacent hidden strokes (45..50).
        let mut ex = vec![45..50, 30..45, 200..250];
        subtract_ranges(&base, &mut ex, &mut out);
        assert_eq!(out, vec![0..30, 50..100]);

        // Hidden strokes at start and end boundaries.
        let mut ex2 = vec![0..10, 90..120, 220..230];
        subtract_ranges(&base, &mut ex2, &mut out);
        assert_eq!(out, vec![10..90, 200..220, 230..250]);
    }
}
