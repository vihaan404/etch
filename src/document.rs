//! Canvas document: stroke storage, `rstar` R-tree spatial index, and command-pattern undo/redo.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};

static NEXT_DOC_INSTANCE_ID: AtomicU64 = AtomicU64::new(1);

use glam::DVec2;
use rstar::{AABB, RTree, RTreeObject};

use crate::images::CanvasImage;
use crate::ink::{Aabb, InkKind, Stroke};

/// Maximum number of undo steps kept in history.
const HISTORY_LIMIT: usize = 1000;
/// Minimum undo steps always retained regardless of byte budget so a single large op is never evicted.
const MIN_UNDO_STEPS: usize = 8;
/// Soft RAM budget for undo history (256 MiB).
const HISTORY_RAM_BUDGET_BYTES: usize = 256 * 1024 * 1024;
/// Threshold above which batch stroke R-tree mutations use `RTree::bulk_load`.
const RTREE_BULK_REBUILD_THRESHOLD: usize = 2048;
/// Maximum nesting depth of groups on any single element (matches `.etch` v3 format cap).
pub const MAX_GROUP_CHAIN_LEN: usize = 256;
/// Maximum total element-to-group references across a document (matches `.etch` v3 format cap).
pub const MAX_TOTAL_GROUP_REFS: usize = 20_000_000;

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

/// Summary of group state for an active selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct SelectionGroupInfo {
    /// True if all selected elements (2+) are the exact members of one single outermost group.
    pub is_single_group: bool,
    /// Number of distinct outermost groups present in the selection.
    pub outermost_group_count: usize,
    /// Maximum nesting depth among selected elements (0 if none are grouped).
    pub max_depth: usize,
    /// True if `Ctrl+G` would create a new group (`ids.len() >= 2 && !is_single_group`).
    pub can_group: bool,
    /// True if `Ctrl+F` would dissolve at least one group (`outermost_group_count > 0`).
    pub can_ungroup: bool,
}

/// Immediate child inside a group (either a leaf element or an immediately nested subgroup).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum GroupChild {
    Element(u64),
    Group(u64),
}

/// Atomic, exact-involution update to element group chains.
/// Each `(element_id, new_chain)` replaces `element_groups[element_id]` (empty `Vec` removes it).
#[derive(Debug, Clone, Default)]
struct GroupDelta {
    entries: Vec<(u64, Vec<u64>)>,
}

impl GroupDelta {
    fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

/// A reversible operation. Applying an op returns its exact inverse, so strokes and images are
/// only ever stored once — either live in the document or parked inside an op on a history stack.
#[derive(Debug, Clone)]
enum Op {
    Remove {
        ids: Vec<u64>,
        groups: GroupDelta,
    },
    Insert {
        strokes: Vec<Stroke>,
        groups: GroupDelta,
    },
    Replace {
        remove: Vec<u64>,
        insert: Vec<Stroke>,
        groups: GroupDelta,
    },
    MixedReplace {
        remove_strokes: Vec<u64>,
        insert_strokes: Vec<Stroke>,
        remove_images: Vec<u64>,
        insert_images: Vec<CanvasImage>,
        groups: GroupDelta,
    },
    Groups(GroupDelta),
}

impl Op {
    fn estimated_ram_bytes(&self) -> usize {
        let group_bytes = |g: &GroupDelta| -> usize {
            g.entries
                .iter()
                .map(|(_, chain)| {
                    std::mem::size_of::<(u64, Vec<u64>)>()
                        + chain.len() * std::mem::size_of::<u64>()
                })
                .sum()
        };
        let strokes_bytes = |strokes: &[Stroke]| -> usize {
            strokes.len() * std::mem::size_of::<Stroke>()
                + strokes
                    .iter()
                    .map(|s| s.points.len() * std::mem::size_of::<crate::ink::StrokePoint>())
                    .sum::<usize>()
        };
        let images_bytes = |images: &[CanvasImage]| -> usize {
            let mut seen = HashSet::new();
            let mut assets = 0usize;
            for img in images {
                if seen.insert(img.data.asset_id) {
                    assets += std::mem::size_of::<crate::images::ImageData>()
                        + img.data.estimated_ram_bytes();
                }
            }
            images.len() * std::mem::size_of::<CanvasImage>() + assets
        };
        match self {
            Op::Remove { ids, groups } => ids.len() * std::mem::size_of::<u64>() + group_bytes(groups),
            Op::Insert { strokes, groups } => strokes_bytes(strokes) + group_bytes(groups),
            Op::Replace {
                remove,
                insert,
                groups,
            } => remove.len() * std::mem::size_of::<u64>() + strokes_bytes(insert) + group_bytes(groups),
            Op::MixedReplace {
                remove_strokes,
                insert_strokes,
                remove_images,
                insert_images,
                groups,
            } => {
                (remove_strokes.len() + remove_images.len()) * std::mem::size_of::<u64>()
                    + strokes_bytes(insert_strokes)
                    + images_bytes(insert_images)
                    + group_bytes(groups)
            }
            Op::Groups(groups) => group_bytes(groups),
        }
    }
}

#[derive(Default)]
pub struct Document {
    strokes: BTreeMap<u64, Stroke>,
    rtree: RTree<SpatialEntry>,
    images: BTreeMap<u64, CanvasImage>,
    image_rtree: RTree<SpatialEntry>,
    /// Element ID (stroke or image) -> group chain from innermost to outermost.
    /// Ungrouped elements are omitted (zero overhead when no groups exist).
    element_groups: BTreeMap<u64, Vec<u64>>,
    /// Reverse index: group ID -> sorted list of member element IDs.
    group_members: BTreeMap<u64, Vec<u64>>,
    next_id: u64,
    next_group_id: u64,
    instance_id: u64,
    revision: u64,
    changes: Vec<DocChange>,
    undo_stack: VecDeque<Op>,
    undo_ram_bytes: usize,
    redo_stack: Vec<Op>,
}

impl Document {
    pub fn new() -> Self {
        Self {
            next_id: 1,
            next_group_id: 1,
            instance_id: NEXT_DOC_INSTANCE_ID.fetch_add(1, Ordering::Relaxed),
            ..Default::default()
        }
    }

    pub fn instance_id(&self) -> u64 {
        self.instance_id
    }

    #[inline]
    fn note_existing_id(&mut self, id: u64) {
        if id < u64::MAX - 1 {
            if self.next_id <= id {
                self.next_id = id + 1;
            }
        } else if self.next_id >= u64::MAX - 1 || self.next_id == 0 {
            self.next_id = 1;
        }
    }

    /// Reconstructs a document directly from deserialized strokes and images (empty undo history).
    /// Rejects non-finite geometry, empty strokes, and duplicate stroke/image IDs before building
    /// the R-trees and ID maps.
    #[allow(dead_code)]
    pub fn from_parts(strokes: Vec<Stroke>, images: Vec<CanvasImage>) -> Result<Self, String> {
        Self::from_parts_with_groups(strokes, images, BTreeMap::new())
    }

    /// Reconstructs a document from deserialized strokes, images, and element group chains.
    pub fn from_parts_with_groups(
        mut strokes: Vec<Stroke>,
        mut images: Vec<CanvasImage>,
        element_groups: BTreeMap<u64, Vec<u64>>,
    ) -> Result<Self, String> {
        for s in &strokes {
            if s.id == u64::MAX {
                return Err("Stroke ID u64::MAX is reserved".to_owned());
            }
            if !s.width.is_finite() || s.width < 0.0 {
                return Err(format!("Invalid stroke {} width: {}", s.id, s.width));
            }
            if s.points.is_empty() {
                return Err(format!("Stroke {} has no points", s.id));
            }
            for pt in s.points.iter() {
                if !pt.pos.is_finite() || !pt.pressure.is_finite() {
                    return Err(format!("Stroke {} contains non-finite point data", s.id));
                }
            }
            if !s.bounds.min.is_finite() || !s.bounds.max.is_finite() || s.bounds.is_empty() {
                return Err(format!("Stroke {} has invalid bounds", s.id));
            }
        }
        for img in &images {
            if img.id == u64::MAX {
                return Err("Image ID u64::MAX is reserved".to_owned());
            }
            if !img.center.is_finite() || !img.half_u.is_finite() || !img.half_v.is_finite() {
                return Err(format!("Image {} contains non-finite transform", img.id));
            }
            if !img.bounds.min.is_finite() || !img.bounds.max.is_finite() || img.bounds.is_empty() {
                return Err(format!("Image {} has invalid bounds", img.id));
            }
        }

        strokes.sort_unstable_by_key(|s| s.id);
        for w in strokes.windows(2) {
            if w[0].id == w[1].id {
                return Err(format!("Duplicate stroke ID {}", w[0].id));
            }
        }
        images.sort_unstable_by_key(|i| i.id);
        for w in images.windows(2) {
            if w[0].id == w[1].id {
                return Err(format!("Duplicate image ID {}", w[0].id));
            }
        }
        // Reject ID collisions across strokes and images (they share a single ID space).
        let (mut si, mut ii) = (0usize, 0usize);
        while si < strokes.len() && ii < images.len() {
            match strokes[si].id.cmp(&images[ii].id) {
                std::cmp::Ordering::Equal => {
                    return Err(format!(
                        "Duplicate element ID {} shared by stroke and image",
                        strokes[si].id
                    ));
                }
                std::cmp::Ordering::Less => si += 1,
                std::cmp::Ordering::Greater => ii += 1,
            }
        }

        let mut doc = Self::new();
        if !strokes.is_empty() {
            doc.rtree = RTree::bulk_load(strokes.iter().map(SpatialEntry::of_stroke).collect());
        }
        for s in strokes {
            doc.note_existing_id(s.id);
            doc.changes.push(DocChange::Added(s.id));
            doc.strokes.insert(s.id, s);
        }

        if !images.is_empty() {
            doc.image_rtree =
                RTree::bulk_load(images.iter().map(SpatialEntry::of_image).collect());
        }
        for img in images {
            doc.note_existing_id(img.id);
            doc.changes.push(DocChange::ImageAdded(img.id));
            doc.images.insert(img.id, img);
        }

        // Validate and populate element groups (strict tree invariant + collapsing <2-child wrappers).
        if !element_groups.is_empty() {
            let mut max_gid = 0u64;
            let mut total_refs: usize = 0;
            for (&elem_id, chain) in &element_groups {
                if !doc.strokes.contains_key(&elem_id) && !doc.images.contains_key(&elem_id) {
                    return Err(format!(
                        "Group entry references missing element ID {elem_id}"
                    ));
                }
                if chain.is_empty() || chain.len() > MAX_GROUP_CHAIN_LEN {
                    return Err(format!(
                        "Element {elem_id} has invalid group chain length {}",
                        chain.len()
                    ));
                }
                total_refs = total_refs
                    .checked_add(chain.len())
                    .ok_or_else(|| "Total group ref count overflows budget".to_owned())?;
                if total_refs > MAX_TOTAL_GROUP_REFS {
                    return Err(format!(
                        "Total group ref count {total_refs} exceeds limit {MAX_TOTAL_GROUP_REFS}"
                    ));
                }
                let mut seen = HashSet::with_capacity(chain.len());
                for &gid in chain {
                    if gid == 0 || gid == u64::MAX {
                        return Err(format!("Invalid group ID {gid} on element {elem_id}"));
                    }
                    if !seen.insert(gid) {
                        return Err(format!(
                            "Duplicate group ID {gid} in group chain of element {elem_id}"
                        ));
                    }
                    max_gid = max_gid.max(gid);
                }
            }

            // Validate strict forest invariant: every group ID must have one consistent
            // immediate parent (Some(parent_gid) or None for root) across all element chains.
            // Because chains contain no duplicate IDs and have finite length, a consistent
            // parent map guarantees both single-parent hierarchy and acyclicity.
            let mut parent_of: HashMap<u64, Option<u64>> = HashMap::new();
            for (&elem_id, chain) in &element_groups {
                for (i, &gid) in chain.iter().enumerate() {
                    let expected_parent = chain.get(i + 1).copied();
                    match parent_of.get(&gid) {
                        Some(&prev_parent) if prev_parent != expected_parent => {
                            return Err(format!(
                                "Inconsistent group hierarchy for group {gid} on element {elem_id}"
                            ));
                        }
                        None => {
                            parent_of.insert(gid, expected_parent);
                        }
                        _ => {}
                    }
                }
            }

            // Iteratively collapse any groups with fewer than 2 distinct immediate children.
            let mut chains = element_groups;
            loop {
                let mut child_sets: HashMap<u64, HashSet<GroupChild>> = HashMap::new();
                for (&elem_id, chain) in &chains {
                    for (i, &gid) in chain.iter().enumerate() {
                        let child = if i == 0 {
                            GroupChild::Element(elem_id)
                        } else {
                            GroupChild::Group(chain[i - 1])
                        };
                        let set = child_sets.entry(gid).or_default();
                        if set.len() < 2 {
                            set.insert(child);
                        }
                    }
                }
                let collapsed: HashSet<u64> = child_sets
                    .into_iter()
                    .filter_map(|(gid, set)| (set.len() < 2).then_some(gid))
                    .collect();
                if collapsed.is_empty() {
                    break;
                }
                chains.retain(|_, chain| {
                    chain.retain(|gid| !collapsed.contains(gid));
                    !chain.is_empty()
                });
            }

            doc.next_group_id = if max_gid < u64::MAX - 1 {
                doc.next_group_id.max(max_gid + 1)
            } else {
                1
            };
            let entries: Vec<(u64, Vec<u64>)> = chains.into_iter().collect();
            let _ = doc.apply_group_delta(GroupDelta { entries });
        }

        Ok(doc)
    }

    /// Monotonically increasing counter bumped on every document edit (including undo/redo).
    pub fn revision(&self) -> u64 {
        self.revision
    }

    /// Allocates a fresh, valid, unoccupied element ID in `1..u64::MAX`, safely wrapping
    /// past `u64::MAX - 1` if a loaded file used high element IDs.
    pub fn alloc_id(&mut self) -> u64 {
        let mut candidate = self.next_id;
        if candidate == 0 || candidate == u64::MAX {
            candidate = 1;
        }
        while self.strokes.contains_key(&candidate) || self.images.contains_key(&candidate) {
            candidate = if candidate < u64::MAX - 1 {
                candidate + 1
            } else {
                1
            };
        }
        self.next_id = if candidate < u64::MAX - 1 {
            candidate + 1
        } else {
            1
        };
        candidate
    }

    /// Allocates a fresh, valid, unoccupied group ID in `1..u64::MAX`, safely wrapping
    /// past `u64::MAX - 1` if a loaded file used high group IDs.
    pub fn alloc_group_id(&mut self) -> u64 {
        let mut candidate = self.next_group_id;
        if candidate == 0 || candidate == u64::MAX {
            candidate = 1;
        }
        while self.group_members.contains_key(&candidate) {
            candidate = if candidate < u64::MAX - 1 {
                candidate + 1
            } else {
                1
            };
        }
        self.next_group_id = if candidate < u64::MAX - 1 {
            candidate + 1
        } else {
            1
        };
        candidate
    }

    pub fn total_group_refs(&self) -> usize {
        self.element_groups.values().map(Vec::len).sum()
    }

    pub fn element_groups(&self, id: u64) -> &[u64] {
        self.element_groups
            .get(&id)
            .map(Vec::as_slice)
            .unwrap_or(&[])
    }

    pub fn outermost_group_of(&self, id: u64) -> Option<u64> {
        self.element_groups.get(&id).and_then(|v| v.last().copied())
    }

    pub fn group_members(&self, group_id: u64) -> &[u64] {
        self.group_members
            .get(&group_id)
            .map(Vec::as_slice)
            .unwrap_or(&[])
    }

    pub fn all_element_groups(&self) -> &BTreeMap<u64, Vec<u64>> {
        &self.element_groups
    }

    #[allow(dead_code)]
    pub fn group_count(&self) -> usize {
        self.group_members.len()
    }

    /// Expands a set of element IDs so that whenever any member of a group is included,
    /// every member of its outermost group is included too (sorted & deduplicated).
    pub fn expand_ids_with_groups(&self, ids: Vec<u64>) -> Vec<u64> {
        if self.element_groups.is_empty() || ids.is_empty() {
            let mut out = ids;
            out.sort_unstable();
            out.dedup();
            return out;
        }
        let mut seen_groups = HashSet::new();
        let mut out = Vec::with_capacity(ids.len());
        for id in ids {
            if let Some(gid) = self.outermost_group_of(id) {
                if seen_groups.insert(gid) {
                    out.extend_from_slice(self.group_members(gid));
                }
            } else {
                out.push(id);
            }
        }
        out.sort_unstable();
        out.dedup();
        out
    }

    /// Filters a set of fully-enclosed element IDs (Full Lasso mode) so that ungrouped elements
    /// pass through, while a grouped element is included ONLY when every member of its outermost
    /// group was enclosed (never pulling in distant strokes outside the loop and never splitting a group).
    pub fn filter_ids_for_full_groups(&self, ids: Vec<u64>) -> Vec<u64> {
        if self.element_groups.is_empty() || ids.is_empty() {
            let mut out = ids;
            out.sort_unstable();
            out.dedup();
            return out;
        }
        let hit_set: HashSet<u64> = ids.iter().copied().collect();
        let mut checked_groups: HashMap<u64, bool> = HashMap::new();
        let mut out = Vec::with_capacity(ids.len());
        for id in ids {
            if let Some(gid) = self.outermost_group_of(id) {
                let all_hit = *checked_groups.entry(gid).or_insert_with(|| {
                    self.group_members(gid)
                        .iter()
                        .all(|member| hit_set.contains(member))
                });
                if all_hit {
                    out.push(id);
                }
            } else {
                out.push(id);
            }
        }
        out.sort_unstable();
        out.dedup();
        out
    }

    /// Summarizes the group membership state of the given selection IDs.
    pub fn selection_group_info(&self, ids: &[u64]) -> SelectionGroupInfo {
        if ids.is_empty() {
            return SelectionGroupInfo::default();
        }
        let mut outermost: BTreeSet<u64> = BTreeSet::new();
        let mut max_depth = 0usize;
        let mut any_ungrouped = false;
        let mut valid_count = 0usize;

        for &id in ids {
            if !self.strokes.contains_key(&id) && !self.images.contains_key(&id) {
                continue;
            }
            valid_count += 1;
            let chain = self.element_groups(id);
            if let Some(&top) = chain.last() {
                outermost.insert(top);
                max_depth = max_depth.max(chain.len());
            } else {
                any_ungrouped = true;
            }
        }

        let is_single_group = valid_count >= 2
            && !any_ungrouped
            && outermost.len() == 1
            && outermost
                .iter()
                .next()
                .is_some_and(|&gid| self.group_members(gid).len() == valid_count);

        let outermost_group_count = outermost.len();
        SelectionGroupInfo {
            is_single_group,
            outermost_group_count,
            max_depth,
            can_group: valid_count >= 2 && !is_single_group,
            can_ungroup: outermost_group_count > 0,
        }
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

    /// Groups the given strokes/images (expanding any partially included outermost groups
    /// to preserve a strict tree hierarchy) as a single undoable step.
    /// Returns `Ok(new_group_id)` or `Err(reason)` if grouping is not possible or would exceed
    /// `.etch` save limits.
    pub fn commit_group(&mut self, ids: &[u64]) -> Result<u64, &'static str> {
        let existing: Vec<u64> = ids
            .iter()
            .copied()
            .filter(|id| self.strokes.contains_key(id) || self.images.contains_key(id))
            .collect();
        let members = self.expand_ids_with_groups(existing);
        if members.len() < 2 {
            return Err("Select 2+ items to group");
        }
        let info = self.selection_group_info(&members);
        if info.is_single_group {
            return Err("Already grouped (Ctrl+F to ungroup)");
        }
        if members
            .iter()
            .any(|&id| self.element_groups(id).len() >= MAX_GROUP_CHAIN_LEN)
        {
            return Err("Maximum group nesting depth (256) reached");
        }
        if self.total_group_refs().saturating_add(members.len()) > MAX_TOTAL_GROUP_REFS {
            return Err("Document group reference limit reached");
        }
        let gid = self.alloc_group_id();
        let entries: Vec<(u64, Vec<u64>)> = members
            .into_iter()
            .map(|id| {
                let mut chain = self.element_groups(id).to_vec();
                chain.push(gid);
                (id, chain)
            })
            .collect();
        let inverse = self.apply(Op::Groups(GroupDelta { entries }));
        self.push_undo(inverse);
        self.redo_stack.clear();
        Ok(gid)
    }

    /// Dissolves the outermost group(s) among `ids` as a single undoable step.
    /// Nested inner groups inside dissolved groups remain intact.
    /// Returns the number of groups dissolved.
    pub fn commit_ungroup(&mut self, ids: &[u64]) -> usize {
        let mut to_dissolve: BTreeSet<u64> = BTreeSet::new();
        for &id in ids {
            if let Some(gid) = self.outermost_group_of(id) {
                to_dissolve.insert(gid);
            }
        }
        if to_dissolve.is_empty() {
            return 0;
        }
        let mut updated: BTreeMap<u64, Vec<u64>> = BTreeMap::new();
        for &gid in &to_dissolve {
            for &member_id in self.group_members(gid) {
                let chain = updated
                    .entry(member_id)
                    .or_insert_with(|| self.element_groups(member_id).to_vec());
                chain.retain(|g| !to_dissolve.contains(g));
            }
        }
        let entries: Vec<(u64, Vec<u64>)> = updated.into_iter().collect();
        if entries.is_empty() {
            return 0;
        }
        let dissolved_count = to_dissolve.len();
        let inverse = self.apply(Op::Groups(GroupDelta { entries }));
        self.push_undo(inverse);
        self.redo_stack.clear();
        dissolved_count
    }

    /// Adds strokes as a single undoable step.
    pub fn commit_add(&mut self, strokes: Vec<Stroke>) {
        if strokes.is_empty() {
            return;
        }
        let inverse = self.apply(Op::Insert {
            strokes,
            groups: GroupDelta::default(),
        });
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
        let existing_ids: Vec<u64> = ids
            .iter()
            .copied()
            .filter(|id| self.strokes.contains_key(id))
            .collect();
        let groups = self.compute_removal_group_delta(&existing_ids, &[]);
        let inverse = self.apply(Op::Remove { ids, groups });
        if matches!(&inverse, Op::Insert { strokes, groups } if strokes.is_empty() && groups.is_empty())
        {
            return;
        }
        self.push_undo(inverse);
        self.redo_stack.clear();
    }

    /// Atomically removes `remove` ids and inserts `insert` strokes as a single undoable step
    /// (used by transform, recolor, and slice-eraser).
    pub fn commit_replace(&mut self, remove: Vec<u64>, insert: Vec<Stroke>) {
        self.commit_replace_with_groups(remove, insert, Vec::new());
    }

    /// Atomically removes `remove` ids, inserts `insert` strokes, and assigns group chains
    /// `inherited` to newly created IDs (used by slice-eraser to keep fragments grouped).
    pub fn commit_replace_with_groups(
        &mut self,
        remove: Vec<u64>,
        insert: Vec<Stroke>,
        inherited: Vec<(u64, Vec<u64>)>,
    ) {
        if remove.is_empty() && insert.is_empty() && inherited.is_empty() {
            return;
        }
        let inserted_set: HashSet<u64> = insert.iter().map(|s| s.id).collect();
        let truly_removed: Vec<u64> = remove
            .iter()
            .copied()
            .filter(|id| !inserted_set.contains(id) && self.strokes.contains_key(id))
            .collect();
        let groups = self.compute_removal_group_delta(&truly_removed, &inherited);
        let inverse = self.apply(Op::Replace {
            remove,
            insert,
            groups,
        });
        if let Op::Replace {
            remove,
            insert,
            groups,
        } = &inverse
            && remove.is_empty()
            && insert.is_empty()
            && groups.is_empty()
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
        self.commit_replace_mixed_with_groups(
            remove_strokes,
            insert_strokes,
            remove_images,
            insert_images,
            Vec::new(),
        );
    }

    /// Atomically updates strokes, images, and group assignments as a single undoable step
    /// (used by duplicating grouped selections and deleting grouped mixed selections).
    pub fn commit_replace_mixed_with_groups(
        &mut self,
        remove_strokes: Vec<u64>,
        insert_strokes: Vec<Stroke>,
        remove_images: Vec<u64>,
        insert_images: Vec<CanvasImage>,
        inherited: Vec<(u64, Vec<u64>)>,
    ) {
        if remove_strokes.is_empty()
            && insert_strokes.is_empty()
            && remove_images.is_empty()
            && insert_images.is_empty()
            && inherited.is_empty()
        {
            return;
        }
        let inserted_strokes: HashSet<u64> = insert_strokes.iter().map(|s| s.id).collect();
        let inserted_images: HashSet<u64> = insert_images.iter().map(|i| i.id).collect();
        let mut truly_removed: Vec<u64> = remove_strokes
            .iter()
            .copied()
            .filter(|id| !inserted_strokes.contains(id) && self.strokes.contains_key(id))
            .collect();
        truly_removed.extend(
            remove_images
                .iter()
                .copied()
                .filter(|id| !inserted_images.contains(id) && self.images.contains_key(id)),
        );
        let groups = self.compute_removal_group_delta(&truly_removed, &inherited);
        let inverse = self.apply(Op::MixedReplace {
            remove_strokes,
            insert_strokes,
            remove_images,
            insert_images,
            groups,
        });
        if let Op::MixedReplace {
            remove_strokes,
            insert_strokes,
            remove_images,
            insert_images,
            groups,
        } = &inverse
            && remove_strokes.is_empty()
            && insert_strokes.is_empty()
            && remove_images.is_empty()
            && insert_images.is_empty()
            && groups.is_empty()
        {
            return;
        }
        self.push_undo(inverse);
        self.redo_stack.clear();
    }

    pub fn undo(&mut self) -> bool {
        let Some(op) = self.undo_stack.pop_back() else {
            return false;
        };
        self.undo_ram_bytes = self.undo_ram_bytes.saturating_sub(op.estimated_ram_bytes());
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
        self.undo_ram_bytes = self.undo_ram_bytes.saturating_add(op.estimated_ram_bytes());
        self.undo_stack.push_back(op);
        while self.undo_stack.len() > HISTORY_LIMIT
            || (self.undo_stack.len() > MIN_UNDO_STEPS
                && self.undo_ram_bytes > HISTORY_RAM_BUDGET_BYTES)
        {
            if let Some(evicted) = self.undo_stack.pop_front() {
                self.undo_ram_bytes = self
                    .undo_ram_bytes
                    .saturating_sub(evicted.estimated_ram_bytes());
            } else {
                break;
            }
        }
    }

    fn apply(&mut self, op: Op) -> Op {
        self.revision = self.revision.wrapping_add(1);
        match op {
            Op::Remove { ids, groups } => {
                let removed = self.remove_ids(ids);
                let inv_groups = self.apply_group_delta(groups);
                Op::Insert {
                    strokes: removed,
                    groups: inv_groups,
                }
            }
            Op::Insert { strokes, groups } => {
                let inserted = self.insert_strokes(strokes);
                let inv_groups = self.apply_group_delta(groups);
                Op::Remove {
                    ids: inserted,
                    groups: inv_groups,
                }
            }
            Op::Replace {
                remove,
                insert,
                groups,
            } => {
                let removed = self.remove_ids(remove);
                let inserted_ids = self.insert_strokes(insert);
                let inv_groups = self.apply_group_delta(groups);
                Op::Replace {
                    remove: inserted_ids,
                    insert: removed,
                    groups: inv_groups,
                }
            }
            Op::MixedReplace {
                remove_strokes,
                insert_strokes,
                remove_images,
                insert_images,
                groups,
            } => {
                let removed_strokes = self.remove_ids(remove_strokes);
                let inserted_stroke_ids = self.insert_strokes(insert_strokes);
                let removed_images = self.remove_image_ids(remove_images);
                let inserted_image_ids = self.insert_images(insert_images);
                let inv_groups = self.apply_group_delta(groups);
                Op::MixedReplace {
                    remove_strokes: inserted_stroke_ids,
                    insert_strokes: removed_strokes,
                    remove_images: inserted_image_ids,
                    insert_images: removed_images,
                    groups: inv_groups,
                }
            }
            Op::Groups(groups) => Op::Groups(self.apply_group_delta(groups)),
        }
    }

    /// Computes the exact `GroupDelta` needed when `removed_ids` leave the document and
    /// `inherited` `(new_id, chain)` pairs enter the document, collapsing any affected group
    /// whose distinct immediate child count drops below 2 (so undo restores everything atomically).
    fn compute_removal_group_delta(
        &self,
        removed_ids: &[u64],
        inherited: &[(u64, Vec<u64>)],
    ) -> GroupDelta {
        if self.element_groups.is_empty() && inherited.is_empty() {
            return GroupDelta::default();
        }
        let removed_set: HashSet<u64> = removed_ids.iter().copied().collect();
        let mut changes: BTreeMap<u64, Vec<u64>> = BTreeMap::new();
        let mut affected_groups: BTreeSet<u64> = BTreeSet::new();
        let mut inherited_by_group: HashMap<u64, Vec<(u64, &[u64])>> = HashMap::new();

        for &id in removed_ids {
            if let Some(chain) = self.element_groups.get(&id) {
                affected_groups.extend(chain.iter().copied());
                changes.insert(id, Vec::new());
            }
        }
        for (new_id, chain) in inherited {
            if !chain.is_empty() {
                for &gid in chain {
                    affected_groups.insert(gid);
                    inherited_by_group
                        .entry(gid)
                        .or_default()
                        .push((*new_id, chain.as_slice()));
                }
                changes.insert(*new_id, chain.clone());
            }
        }

        // Iteratively collapse any affected group with < 2 distinct immediate children
        // (handles both singleton leaf groups AND redundant outer wrappers around a single subgroup).
        let mut collapsed: HashSet<u64> = HashSet::new();
        let mut check_queue: BTreeSet<u64> = affected_groups;
        while !check_queue.is_empty() {
            let mut newly_collapsed = Vec::new();
            for &gid in &check_queue {
                if collapsed.contains(&gid) {
                    continue;
                }
                let mut children: HashSet<GroupChild> = HashSet::new();
                let mut inspect_member = |member_id: u64, chain: &[u64]| -> bool {
                    if children.len() >= 2 {
                        return true;
                    }
                    let mut prev_live: Option<u64> = None;
                    for &g in chain {
                        if collapsed.contains(&g) {
                            continue;
                        }
                        if g == gid {
                            let child = match prev_live {
                                Some(sub_g) => GroupChild::Group(sub_g),
                                None => GroupChild::Element(member_id),
                            };
                            children.insert(child);
                            return children.len() >= 2;
                        }
                        prev_live = Some(g);
                    }
                    children.len() >= 2
                };

                let mut has_two = false;
                if let Some(existing) = self.group_members.get(&gid) {
                    for &m in existing {
                        if !removed_set.contains(&m)
                            && inspect_member(m, self.element_groups(m))
                        {
                            has_two = true;
                            break;
                        }
                    }
                }
                if !has_two
                    && let Some(new_members) = inherited_by_group.get(&gid)
                {
                    for &(new_id, chain) in new_members {
                        if inspect_member(new_id, chain) {
                            has_two = true;
                            break;
                        }
                    }
                }
                if !has_two {
                    newly_collapsed.push(gid);
                }
            }
            if newly_collapsed.is_empty() {
                break;
            }
            check_queue.clear();
            for gid in newly_collapsed {
                collapsed.insert(gid);
                // Collapsing `gid` can change the immediate children of any parent group above `gid`.
                if let Some(existing) = self.group_members.get(&gid) {
                    for &m in existing {
                        if !removed_set.contains(&m) {
                            for &g in self.element_groups(m) {
                                if !collapsed.contains(&g) {
                                    check_queue.insert(g);
                                }
                            }
                        }
                    }
                }
                if let Some(new_members) = inherited_by_group.get(&gid) {
                    for &(_, chain) in new_members {
                        for &g in chain {
                            if !collapsed.contains(&g) {
                                check_queue.insert(g);
                            }
                        }
                    }
                }
            }
        }

        if !collapsed.is_empty() {
            let mut survivors_to_strip: HashSet<u64> = HashSet::new();
            for &gid in &collapsed {
                if let Some(existing) = self.group_members.get(&gid) {
                    for &m in existing {
                        if !removed_set.contains(&m) {
                            survivors_to_strip.insert(m);
                        }
                    }
                }
                if let Some(new_members) = inherited_by_group.get(&gid) {
                    for &(new_id, _) in new_members {
                        survivors_to_strip.insert(new_id);
                    }
                }
            }
            for id in survivors_to_strip {
                let chain = changes
                    .entry(id)
                    .or_insert_with(|| self.element_groups(id).to_vec());
                chain.retain(|g| !collapsed.contains(g));
            }
        }

        // Drop no-op entries where the chain didn't actually change.
        changes.retain(|id, new_chain| {
            let old_chain = self.element_groups(*id);
            old_chain != new_chain.as_slice()
        });

        GroupDelta {
            entries: changes.into_iter().collect(),
        }
    }

    fn apply_group_delta(&mut self, delta: GroupDelta) -> GroupDelta {
        if delta.entries.is_empty() {
            return GroupDelta::default();
        }
        let mut inverse = Vec::with_capacity(delta.entries.len());
        let mut removals_by_group: HashMap<u64, HashSet<u64>> = HashMap::new();
        let mut additions_by_group: HashMap<u64, Vec<u64>> = HashMap::new();

        for (id, new_chain) in delta.entries {
            let old_chain = self.element_groups.remove(&id).unwrap_or_default();
            for &gid in &old_chain {
                removals_by_group.entry(gid).or_default().insert(id);
            }
            if !new_chain.is_empty() {
                for &gid in &new_chain {
                    if gid < u64::MAX - 1 {
                        self.next_group_id = self.next_group_id.max(gid + 1);
                    }
                    additions_by_group.entry(gid).or_default().push(id);
                }
                self.element_groups.insert(id, new_chain);
            }
            inverse.push((id, old_chain));
        }

        for (gid, removed_set) in removals_by_group {
            if let Some(members) = self.group_members.get_mut(&gid) {
                members.retain(|m| !removed_set.contains(m));
                if members.is_empty() {
                    self.group_members.remove(&gid);
                }
            }
        }
        for (gid, mut added) in additions_by_group {
            let members = self.group_members.entry(gid).or_default();
            members.append(&mut added);
            members.sort_unstable();
            members.dedup();
        }

        GroupDelta { entries: inverse }
    }

    fn remove_ids(&mut self, ids: Vec<u64>) -> Vec<Stroke> {
        let bulk_rebuild = ids.len() >= RTREE_BULK_REBUILD_THRESHOLD
            || (self.rtree.size() > 256 && ids.len().saturating_mul(4) >= self.rtree.size());
        let mut removed = Vec::with_capacity(ids.len());
        for id in ids {
            if let Some(stroke) = self.strokes.remove(&id) {
                if !bulk_rebuild {
                    self.rtree.remove(&SpatialEntry::of_stroke(&stroke));
                }
                self.changes.push(DocChange::Removed(id));
                removed.push(stroke);
            }
        }
        if bulk_rebuild && !removed.is_empty() {
            self.rtree = RTree::bulk_load(
                self.strokes
                    .values()
                    .map(SpatialEntry::of_stroke)
                    .collect(),
            );
        }
        removed
    }

    fn insert_strokes(&mut self, mut strokes: Vec<Stroke>) -> Vec<u64> {
        // Re-insert in id order so GPU append order == original z-order.
        strokes.sort_unstable_by_key(|s| s.id);
        let ids: Vec<u64> = strokes.iter().map(|s| s.id).collect();
        let bulk_from_empty = self.rtree.size() == 0 && strokes.len() > 1024;
        let bulk_rebuild = !bulk_from_empty
            && (strokes.len() >= RTREE_BULK_REBUILD_THRESHOLD
                || (self.rtree.size() > 256 && strokes.len().saturating_mul(4) >= self.rtree.size()));
        if bulk_from_empty {
            self.rtree = RTree::bulk_load(strokes.iter().map(SpatialEntry::of_stroke).collect());
        }
        for stroke in strokes {
            if !bulk_from_empty && !bulk_rebuild {
                self.rtree.insert(SpatialEntry::of_stroke(&stroke));
            }
            self.changes.push(DocChange::Added(stroke.id));
            self.note_existing_id(stroke.id);
            self.strokes.insert(stroke.id, stroke);
        }
        if bulk_rebuild {
            self.rtree = RTree::bulk_load(
                self.strokes
                    .values()
                    .map(SpatialEntry::of_stroke)
                    .collect(),
            );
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
            self.note_existing_id(img.id);
            self.images.insert(img.id, img);
        }
        ids
    }

    /// Generates `count` handwriting-like strokes around `center` (one undoable step).
    /// Used for the 50k+ stroke stress test (F9) and the `--stress` CLI flag.
    pub fn generate_stress(&mut self, center: DVec2, count: usize) {
        let mut strokes = generate_stress_strokes(1, center, count);
        for s in &mut strokes {
            s.id = self.alloc_id();
        }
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

        let group_bytes: usize = self
            .element_groups
            .values()
            .map(|v| std::mem::size_of::<u64>() + std::mem::size_of::<Vec<u64>>() + v.len() * 8)
            .sum::<usize>()
            + self
                .group_members
                .values()
                .map(|v| std::mem::size_of::<u64>() + std::mem::size_of::<Vec<u64>>() + v.len() * 8)
                .sum::<usize>();

        stroke_structs + stroke_points + image_structs + image_assets + rtree_bytes + group_bytes
    }

    /// Estimates CPU RAM retained by the undo and redo history stacks.
    #[allow(dead_code)]
    pub fn estimated_history_ram_bytes(&self) -> usize {
        let redo_bytes: usize = self.redo_stack.iter().map(Op::estimated_ram_bytes).sum();
        self.undo_ram_bytes.saturating_add(redo_bytes)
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

    #[test]
    fn from_parts_rejects_non_finite_geometry_and_duplicate_ids() {
        // Non-finite stroke point
        let bad_pt = Stroke::from_positions(
            1,
            InkKind::Pen,
            [255; 4],
            2.0,
            &[DVec2::new(f64::NAN, 0.0), DVec2::new(10.0, 0.0)],
        );
        assert!(Document::from_parts(vec![bad_pt], vec![]).is_err());

        // Non-finite stroke width
        let bad_w = Stroke::from_positions(
            1,
            InkKind::Pen,
            [255; 4],
            f64::INFINITY,
            &[DVec2::ZERO, DVec2::ONE],
        );
        assert!(Document::from_parts(vec![bad_w], vec![]).is_err());

        // Duplicate stroke IDs
        let s1 = Stroke::from_positions(7, InkKind::Pen, [255; 4], 2.0, &[DVec2::ZERO, DVec2::ONE]);
        let s2 = Stroke::from_positions(7, InkKind::Pen, [255; 4], 2.0, &[DVec2::ONE, DVec2::splat(2.0)]);
        assert!(Document::from_parts(vec![s1.clone(), s2], vec![]).is_err());

        // Duplicate image IDs & cross stroke/image ID collision
        let data = std::sync::Arc::new(
            crate::images::ImageData::new(1, 1, vec![255, 255, 255, 255]).unwrap(),
        );
        let img_a = CanvasImage::from_size(7, data.clone(), DVec2::ZERO, DVec2::splat(10.0));
        let img_b = CanvasImage::from_size(7, data.clone(), DVec2::splat(20.0), DVec2::splat(10.0));
        assert!(Document::from_parts(vec![], vec![img_a.clone(), img_b]).is_err());
        assert!(Document::from_parts(vec![s1], vec![img_a]).is_err());

        // Non-finite image transform
        let bad_img = CanvasImage::new(
            9,
            data.clone(),
            DVec2::new(f64::INFINITY, 0.0),
            DVec2::new(5.0, 0.0),
            DVec2::new(0.0, 5.0),
        );
        assert!(Document::from_parts(vec![], vec![bad_img]).is_err());

        // u64::MAX stroke or image ID must be rejected so next_id cannot overflow on alloc_id()
        let max_stroke = Stroke::from_positions(
            u64::MAX,
            InkKind::Pen,
            [255; 4],
            2.0,
            &[DVec2::ZERO, DVec2::ONE],
        );
        assert!(Document::from_parts(vec![max_stroke], vec![]).is_err());

        let max_img = CanvasImage::from_size(u64::MAX, data, DVec2::ZERO, DVec2::splat(10.0));
        assert!(Document::from_parts(vec![], vec![max_img]).is_err());
    }

    #[test]
    fn group_ungroup_nested_undo_redo_and_pruning() {
        let mut doc = Document::new();
        let a = line(&mut doc, DVec2::new(0.0, 0.0), DVec2::new(10.0, 0.0));
        let b = line(&mut doc, DVec2::new(20.0, 0.0), DVec2::new(30.0, 0.0));
        let c = line(&mut doc, DVec2::new(40.0, 0.0), DVec2::new(50.0, 0.0));
        let d = line(&mut doc, DVec2::new(60.0, 0.0), DVec2::new(70.0, 0.0));

        // Fewer than 2 items cannot be grouped.
        assert!(doc.commit_group(&[a]).is_err());

        // Group {a, b} -> g1, Group {c, d} -> g2.
        let g1 = doc.commit_group(&[a, b]).expect("g1");
        let g2 = doc.commit_group(&[c, d]).expect("g2");
        assert_eq!(doc.group_members(g1), &[a, b]);
        assert_eq!(doc.expand_ids_with_groups(vec![a]), vec![a, b]);

        // Full-mode filtering requires every member of an outermost group to be enclosed.
        assert!(doc.filter_ids_for_full_groups(vec![a]).is_empty());
        assert_eq!(doc.filter_ids_for_full_groups(vec![a, b]), vec![a, b]);

        // Re-grouping an already-exact single group is rejected cleanly.
        assert!(doc.commit_group(&[a, b]).is_err());

        let info_g1 = doc.selection_group_info(&[a, b]);
        assert!(info_g1.is_single_group);
        assert!(!info_g1.can_group);
        assert!(info_g1.can_ungroup);

        // Nested group: wrap g1 + g2 into g3 (passing just [a, c] auto-expands to [a, b, c, d]).
        let g3 = doc.commit_group(&[a, c]).expect("g3");
        assert_eq!(doc.group_members(g3), &[a, b, c, d]);
        assert_eq!(doc.element_groups(a), &[g1, g3]);
        assert_eq!(doc.expand_ids_with_groups(vec![d]), vec![a, b, c, d]);
        let info_g3 = doc.selection_group_info(&[a, b, c, d]);
        assert!(info_g3.is_single_group);
        assert_eq!(info_g3.max_depth, 2);

        // Ungroup once dissolves only g3, leaving g1 and g2 intact!
        assert_eq!(doc.commit_ungroup(&[a, b, c, d]), 1);
        assert_eq!(doc.element_groups(a), &[g1]);
        assert_eq!(doc.element_groups(c), &[g2]);
        assert_eq!(doc.expand_ids_with_groups(vec![a]), vec![a, b]);
        assert_eq!(doc.expand_ids_with_groups(vec![c]), vec![c, d]);

        // Ungroup again dissolves g1 and g2.
        assert_eq!(doc.commit_ungroup(&[a, b, c, d]), 2);
        assert_eq!(doc.group_count(), 0);
        assert!(doc.element_groups(a).is_empty());

        // Undo restores g1 and g2, then undo again restores g3!
        assert!(doc.undo());
        assert_eq!(doc.element_groups(a), &[g1]);
        assert_eq!(doc.element_groups(c), &[g2]);
        assert!(doc.undo());
        assert_eq!(doc.element_groups(a), &[g1, g3]);
        assert_eq!(doc.group_members(g3), &[a, b, c, d]);

        // In-place replace (move/recolor) preserves groups untouched.
        let moved_a = Stroke::from_positions(
            a,
            InkKind::Pen,
            [56, 189, 248, 255],
            2.0,
            &[DVec2::new(100.0, 0.0), DVec2::new(110.0, 0.0)],
        );
        doc.commit_replace(vec![a], vec![moved_a]);
        assert_eq!(doc.element_groups(a), &[g1, g3]);

        // Deleting `a` prunes singleton g1 (only `b` left) while keeping g3 ({b, c, d}),
        // and Undo restores BOTH `a` and g1!
        doc.commit_remove(vec![a]);
        assert!(doc.stroke(a).is_none());
        assert!(doc.group_members(g1).is_empty());
        assert_eq!(doc.element_groups(b), &[g3]);
        assert_eq!(doc.group_members(g3), &[b, c, d]);

        assert!(doc.undo());
        assert!(doc.stroke(a).is_some());
        assert_eq!(doc.element_groups(a), &[g1, g3]);
        assert_eq!(doc.element_groups(b), &[g1, g3]);
        assert_eq!(doc.group_members(g1), &[a, b]);
    }

    #[test]
    fn deleting_last_sibling_collapses_redundant_outer_wrapper_and_restores_on_undo() {
        let mut doc = Document::new();
        let a = line(&mut doc, DVec2::new(0.0, 0.0), DVec2::new(10.0, 0.0));
        let b = line(&mut doc, DVec2::new(20.0, 0.0), DVec2::new(30.0, 0.0));
        let c = line(&mut doc, DVec2::new(40.0, 0.0), DVec2::new(50.0, 0.0));

        let g1 = doc.commit_group(&[a, b]).unwrap();
        let g2 = doc.commit_group(&[a, c]).unwrap();
        assert_eq!(doc.element_groups(a), &[g1, g2]);

        // Deleting `c` leaves `g2` with only ONE immediate child (`g1`) — `g2` must collapse!
        doc.commit_remove(vec![c]);
        assert_eq!(doc.element_groups(a), &[g1]);
        assert_eq!(doc.element_groups(b), &[g1]);
        assert!(doc.group_members(g2).is_empty());

        // Single undo restores both `c` and the outer wrapper `g2`!
        assert!(doc.undo());
        assert_eq!(doc.element_groups(a), &[g1, g2]);
        assert_eq!(doc.element_groups(b), &[g1, g2]);
        assert_eq!(doc.element_groups(c), &[g2]);
    }

    #[test]
    fn from_parts_rejects_inconsistent_dag_and_handles_high_group_id_allocation() {
        let s1 = Stroke::from_positions(1, InkKind::Pen, [255; 4], 2.0, &[DVec2::ZERO, DVec2::ONE]);
        let s2 = Stroke::from_positions(2, InkKind::Pen, [255; 4], 2.0, &[DVec2::ZERO, DVec2::ONE]);
        let s3 = Stroke::from_positions(3, InkKind::Pen, [255; 4], 2.0, &[DVec2::ZERO, DVec2::ONE]);
        let s4 = Stroke::from_positions(4, InkKind::Pen, [255; 4], 2.0, &[DVec2::ZERO, DVec2::ONE]);

        // Non-tree DAG: group 10 claims parent 20 on s1 and parent 30 on s2.
        let mut dag = BTreeMap::new();
        dag.insert(1, vec![10, 20]);
        dag.insert(2, vec![10, 30]);
        dag.insert(3, vec![20]);
        dag.insert(4, vec![30]);
        assert!(Document::from_parts_with_groups(
            vec![s1.clone(), s2.clone(), s3.clone(), s4.clone()],
            vec![],
            dag
        )
        .is_err());

        // High group ID (u64::MAX - 1) loads cleanly and subsequent group allocation wraps safely.
        let mut high = BTreeMap::new();
        high.insert(1, vec![u64::MAX - 1]);
        high.insert(2, vec![u64::MAX - 1]);
        let mut doc = Document::from_parts_with_groups(vec![s1, s2, s3, s4], vec![], high).unwrap();
        let next_gid = doc.commit_group(&[3, 4]).expect("safe wrap allocation");
        assert!(next_gid != 0 && next_gid != u64::MAX && next_gid != u64::MAX - 1);
    }
}
